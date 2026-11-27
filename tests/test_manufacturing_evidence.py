from __future__ import annotations

import io
import unittest

from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.crediens_ai.api.app import app
from src.crediens_ai.manufacturing_evidence import analyze_manufacturing_uploads


def _xlsx(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    for row in rows:
        worksheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def _png() -> bytes:
    import struct
    import zlib

    def chunk(name: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(name + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", b"\x00")
        + chunk(b"IEND", b"")
    )


def _docx(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _pdf(text: str) -> bytes:
    output = io.BytesIO()
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_reference = pdf._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference}),
    })
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = pdf._add_object(content)
    pdf.write(output)
    return output.getvalue()


class ManufacturingEvidenceTests(unittest.TestCase):
    def test_equipment_extracts_only_labelled_model_values_with_source_locations(self) -> None:
        report = analyze_manufacturing_uploads("EQUIPMENT", [
            (
                "maintenance.txt",
                b"Machine age: 12 years\nMaintenance status: Overdue\n"
                b"Vibration: 2.4 mm/s\nTemperature: 86 C\nOperating hours: 4300\n",
            ),
        ])

        self.assertEqual(report["analysis_status"], "EXTRACTED_NOT_ASSESSED")
        self.assertEqual(report["metrics"]["machine_age"]["value"], 12)
        self.assertEqual(report["metrics"]["maintenance_history"]["value"], "Overdue")
        self.assertEqual(report["metrics"]["vibration"]["value"], 2.4)
        self.assertEqual(report["metrics"]["temperature"]["value"], 86)
        self.assertEqual(report["metrics"]["operating_hours"]["value"], 4300)
        self.assertTrue(report["human_review_required"])
        self.assertIn("line:1", report["metrics"]["machine_age"]["evidence"][0]["source_location"])
        self.assertNotIn("risk_probability", report)

    def test_extracts_supported_values_from_docx_and_text_pdf(self) -> None:
        report = analyze_manufacturing_uploads("SUPPLY_CHAIN", [
            ("supplier-report.docx", _docx("Supplier reliability: 94%")),
            ("delivery-report.pdf", _pdf("Delivery delay: 3 days")),
        ])

        self.assertEqual(report["metrics"]["supplier_reliability"]["value"], 94)
        self.assertEqual(report["metrics"]["delivery_delay"]["value"], 3)
        self.assertTrue(report["metrics"]["supplier_reliability"]["evidence"][0]["source_location"].startswith("paragraph:"))
        self.assertTrue(report["metrics"]["delivery_delay"]["evidence"][0]["source_location"].startswith("page:"))

    def test_supply_chain_extracts_exact_spreadsheet_columns_and_conflicts_stay_unknown(self) -> None:
        report = analyze_manufacturing_uploads("SUPPLY_CHAIN", [
            (
                "supplier-records.xlsx",
                _xlsx([
                    ["supplier_reliability_percent", "delivery_delay_days", "inventory_level_percent", "supplier_concentration_percent"],
                    [91, 4, 58, 63],
                    [88, 6, 58, 63],
                ]),
            ),
        ])

        self.assertIsNone(report["metrics"]["supplier_reliability"]["value"])
        self.assertEqual(report["metrics"]["supplier_reliability"]["status"], "conflicting_evidence")
        self.assertIsNone(report["metrics"]["delivery_delay"]["value"])
        self.assertEqual(report["metrics"]["delivery_delay"]["status"], "conflicting_evidence")
        self.assertEqual(report["metrics"]["inventory_level"]["value"], 58)
        self.assertEqual(report["metrics"]["supplier_concentration"]["value"], 63)
        self.assertTrue(all(
            evidence["validation_status"] == "review_required"
            for metric in report["metrics"].values()
            for evidence in metric["evidence"]
        ))

    def test_extracts_supported_metric_value_rows_from_csv_records(self) -> None:
        report = analyze_manufacturing_uploads("SUPPLY_CHAIN", [
            (
                "delivery-record.csv",
                b"metric,value\nSupplier reliability,94%\nDelivery delay days,3 days\n",
            ),
        ])

        self.assertEqual(report["metrics"]["supplier_reliability"]["value"], 94)
        self.assertEqual(report["metrics"]["delivery_delay"]["value"], 3)
        self.assertEqual(
            report["metrics"]["supplier_reliability"]["evidence"][0]["extraction_method"],
            "explicit metric/value record in supplied table",
        )

    def test_unknown_values_are_not_zero_or_normal_and_images_are_not_read(self) -> None:
        report = analyze_manufacturing_uploads("EQUIPMENT", [
            ("inspection.png", _png()),
            ("notes.txt", b"Machine seems fine"),
        ])

        self.assertTrue(all(metric["value"] is None for metric in report["metrics"].values()))
        self.assertIn("vibration", report["missing_information"])
        self.assertTrue(any("not configured" in item["reason"] for item in report["files_skipped"]))
        self.assertIn("No supported", report["files_skipped"][1]["reason"])

    def test_supply_chain_does_not_accept_inspection_images_or_archives(self) -> None:
        for filename, content in (
            ("supplier.png", _png()),
            ("records.zip", b"not a zip"),
        ):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                analyze_manufacturing_uploads("SUPPLY_CHAIN", [(filename, content)])


class ManufacturingEvidenceApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()

    def test_equipment_endpoint_returns_reviewable_values_not_an_assessment(self) -> None:
        response = self.client.post(
            "/api/demo/manufacturing-evidence/EQUIPMENT",
            files=[
                ("files", ("history.csv", (
                    b"machine_age_years,maintenance_status,operating_hours\n"
                    b"9,Current,7200\n"
                ), "text/csv")),
                ("files", ("log.log", b"Vibration: 1.8\nTemperature: 72 C\n", "text/plain")),
            ],
        )

        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["risk_type"], "EQUIPMENT")
        self.assertEqual(report["metrics"]["machine_age"]["value"], 9)
        self.assertEqual(report["metrics"]["maintenance_history"]["value"], "Current")
        self.assertEqual(report["metrics"]["vibration"]["value"], 1.8)
        self.assertNotIn("risk_probability", report)
        self.assertIn("review_required", response.text)

    def test_supply_chain_endpoint_rejects_mismatched_content_and_unknown_services(self) -> None:
        mismatched = self.client.post(
            "/api/demo/manufacturing-evidence/SUPPLY_CHAIN",
            files={"files": ("records.csv", b"\x89PNG invalid", "text/csv")},
        )
        unknown = self.client.post(
            "/api/demo/manufacturing-evidence/CYBER",
            files={"files": ("notes.txt", b"data", "text/plain")},
        )

        self.assertEqual(mismatched.status_code, 400)
        self.assertIn("contents do not match", mismatched.json()["detail"])
        self.assertEqual(unknown.status_code, 404)


if __name__ == "__main__":
    unittest.main()
