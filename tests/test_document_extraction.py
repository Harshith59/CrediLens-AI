import io
import sys
import unittest
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from PIL import Image
from pypdf import PdfReader, PdfWriter

from credilens_ai.api.app import app, engine
from credilens_ai.document_extraction import extract_service_documents
from credilens_ai.file_uploads import ScanError, list_upload_policies


_SERVICE_EXAMPLES = {
    ("BANKING", "CREDIT"): ("Income: 50000", "income", 50000),
    ("BANKING", "FRAUD"): ("Transaction amount: 125", "transaction_amount", 125),
    ("IT", "PROJECT"): ("Team size: 5", "team_size", 5),
    ("IT", "CYBER"): ("Failed login attempts: 12", "failed_logins", 12),
    ("IT", "OPERATIONAL"): ("failed_deployments\n2\n", "failed_deployments", 2),
    ("MANUFACTURING", "EQUIPMENT"): ("Machine age: 7", "machine_age", 7),
    ("MANUFACTURING", "SUPPLY_CHAIN"): ("Delivery delay: 3", "delivery_delay", 3),
}


def _docx(content):
    document = Document()
    document.add_paragraph(content)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _pdf(content):
    stream = f"BT /F1 12 Tf 72 720 Td ({content}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + content + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(output)


def _mixed_pdf():
    writer = PdfWriter()
    writer.append_pages_from_reader(PdfReader(io.BytesIO(_pdf("Income: 50000"))))
    writer.add_blank_page(width=612, height=792)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _scanned_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _xlsx(headers, values):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(headers)
    sheet.append(values)
    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def _png():
    image = Image.new("RGB", (4, 4), "white")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class DocumentExtractionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_all_service_routes_extract_existing_model_fields_without_inference(self):
        original_evaluate = engine.evaluate
        with patch.object(engine, "evaluate", wraps=original_evaluate) as evaluate:
            for service, (content, feature, expected) in _SERVICE_EXAMPLES.items():
                industry, risk_type = service
                filename = "evidence.csv" if risk_type == "OPERATIONAL" else "evidence.txt"
                response = self.client.post(
                    f"/api/demo/document-extraction/{industry}/{risk_type}",
                    files={"files": (filename, content.encode(), "text/plain")},
                )
                with self.subTest(service=service):
                    self.assertEqual(response.status_code, 200, response.text)
                    report = response.json()
                    self.assertEqual(report["analysis_status"], "EXTRACTED_NOT_ASSESSED")
                    self.assertFalse(report["automatic_assessment"])
                    self.assertTrue(report["human_review_required"])
                    self.assertEqual(report["metrics"][feature]["value"], expected)
                    evidence = report["metrics"][feature]["evidence"][0]
                    self.assertEqual(evidence["source_document"], filename)
                    self.assertEqual(evidence["validation_status"], "review_required")
                    self.assertIn("confidence", evidence)
                    self.assertIn("source_location", evidence)
            evaluate.assert_not_called()

    def test_pdf_docx_csv_and_xlsx_keep_values_and_source_references(self):
        files = (
            ("statement.pdf", _pdf("Income: 50000")),
            ("statement.docx", _docx("Income: 50000")),
            ("statement.csv", b"income\n50000\n"),
            ("statement.xlsx", _xlsx(["income"], [50000])),
        )
        for filename, content in files:
            report = extract_service_documents("BANKING", "CREDIT", [(filename, content)])
            with self.subTest(filename=filename):
                metric = report["metrics"]["income"]
                self.assertEqual(metric["value"], 50000)
                self.assertEqual(metric["evidence"][0]["source_document"], filename)
                self.assertEqual(metric["evidence"][0]["validation_status"], "review_required")
                self.assertNotEqual(report["analysis_status"], "ASSESSED")

    def test_conflicting_source_values_remain_blank(self):
        report = extract_service_documents(
            "BANKING",
            "CREDIT",
            [("statement.txt", b"Income: 50000\nIncome: 60000")],
        )
        self.assertIsNone(report["metrics"]["income"]["value"])
        self.assertEqual(report["metrics"]["income"]["status"], "conflicting_evidence")
        self.assertEqual(len(report["metrics"]["income"]["evidence"]), 2)

    def test_local_ocr_preserves_recognition_confidence_and_reports_unavailable_engine(self):
        recognized_lines = [("page:1:line:1:bbox:1,2,30,10", "Income: 75000", 92.4)]
        with patch(
            "credilens_ai.document_extraction._ocr_file",
            return_value=recognized_lines,
        ):
            report = extract_service_documents("BANKING", "CREDIT", [("scan.png", _png())])
        evidence = report["metrics"]["income"]["evidence"][0]
        self.assertEqual(report["metrics"]["income"]["value"], 75000)
        self.assertEqual(evidence["source_location"], recognized_lines[0][0])
        self.assertEqual(evidence["extraction_method"], "OCR exact-label match")
        self.assertEqual(evidence["confidence"]["ocr_score"], 92.4)
        self.assertEqual(report["ocr"]["status"], "OCR_USED")

        with patch(
            "credilens_ai.document_extraction._ocr_file",
            side_effect=ScanError("Local Tesseract OCR is not installed or is not on PATH."),
        ):
            unavailable = extract_service_documents("BANKING", "CREDIT", [("scan.png", _png())])
        self.assertEqual(unavailable["ocr"]["status"], "UNAVAILABLE")
        self.assertIsNone(unavailable["metrics"]["income"]["value"])
        self.assertIn("Tesseract", unavailable["files_skipped"][0]["reason"])

    def test_scanned_pages_in_mixed_text_pdfs_are_sent_to_local_ocr(self):
        recognized_lines = [("page:2:line:1:bbox:1,2,30,10", "Loan amount: 10000", 83.0)]
        with patch(
            "credilens_ai.document_extraction._ocr_file",
            return_value=recognized_lines,
        ) as ocr_file:
            report = extract_service_documents(
                "BANKING",
                "CREDIT",
                [("mixed.pdf", _mixed_pdf())],
            )
        ocr_file.assert_called_once()
        self.assertEqual(report["metrics"]["income"]["value"], 50000)
        self.assertEqual(report["metrics"]["loan_amount"]["value"], 10000)
        self.assertEqual(report["metrics"]["loan_amount"]["evidence"][0]["source_location"], recognized_lines[0][0])

    def test_scanned_pdf_success_does_not_leave_a_stale_parse_failure(self):
        recognized_lines = [("page:1:line:1:bbox:1,2,30,10", "Income: 50000", 92.0)]
        with patch(
            "credilens_ai.document_extraction._ocr_file",
            return_value=recognized_lines,
        ):
            report = extract_service_documents(
                "BANKING",
                "CREDIT",
                [("scan.pdf", _scanned_pdf())],
            )
        self.assertEqual(report["metrics"]["income"]["value"], 50000)
        self.assertFalse(any("no extractable text" in item["reason"] for item in report["files_skipped"]))

    def test_scanned_pdf_reports_a_missing_local_renderer_without_failing_the_request(self):
        with patch.dict(sys.modules, {"fitz": None}):
            report = extract_service_documents(
                "BANKING",
                "CREDIT",
                [("mixed.pdf", _mixed_pdf())],
            )
        self.assertEqual(report["analysis_status"], "EXTRACTED_NOT_ASSESSED")
        self.assertEqual(report["ocr"]["status"], "UNAVAILABLE")
        self.assertEqual(report["metrics"]["income"]["value"], 50000)
        self.assertTrue(any("PyMuPDF" in item["reason"] for item in report["files_skipped"]))

    def test_all_upload_policies_remain_valid_for_extraction(self):
        self.assertEqual(len(list_upload_policies()), 7)
        for industry, risk_type in _SERVICE_EXAMPLES:
            with self.subTest(service=(industry, risk_type)):
                response = self.client.post(
                    f"/api/demo/document-extraction/{industry}/UNKNOWN",
                    files={"files": ("evidence.txt", b"sample", "text/plain")},
                )
                self.assertEqual(response.status_code, 404)

    def test_oversized_images_are_rejected_before_decode(self):
        large_png = io.BytesIO()
        Image.new("RGB", (5000, 5000), "white").save(large_png, format="PNG")
        report = extract_service_documents("BANKING", "CREDIT", [("large.png", large_png.getvalue())])
        self.assertIn("pixel limit", report["files_skipped"][0]["reason"])
