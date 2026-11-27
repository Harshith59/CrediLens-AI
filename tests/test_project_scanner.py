from __future__ import annotations

import io
import json
import stat
import sys
import unittest
import zipfile
from unittest.mock import patch

from docx import Document
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject

from src.crediens_ai.project_scanner import ScanError, scan_uploads
from src.crediens_ai.project_scanner.scanner import ScanLimits


def make_zip(entries: list[tuple[str, bytes | zipfile.ZipInfo]]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries:
            if isinstance(value, zipfile.ZipInfo):
                archive.writestr(value, b"link-target")
            else:
                archive.writestr(name, value)
    return output.getvalue()


def make_pdf(text: str) -> bytes:
    stream = io.BytesIO()
    from pypdf.generic import DecodedStreamObject

    pdf = PdfWriter()
    page = pdf.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = pdf._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})
    })
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = pdf._add_object(content)
    pdf.write(stream)
    return stream.getvalue()


def make_docx(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def make_xlsx(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    for row in rows:
        worksheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


class ProjectScannerTests(unittest.TestCase):
    def test_extracts_supported_evidence_and_redacts_secret_values(self) -> None:
        project = make_zip([
            ("README.md", (
                b"Team size: 5\nBug count: 2\nCritical bugs: 1\n"
                b"Technical debt: High\n"
            )),
            ("src/app.py", b"# TODO: follow up\nAPI_KEY = 'sk_live_secret_value_12345'\n"),
            ("tests/test_app.py", b"def test_example():\n    pass\n"),
            ("requirements.txt", b"fastapi>=0.115\npydantic>=2\n"),
            ("tasks.csv", b"title,status\nFinish API,in progress\nRelease,done\n"),
            ("defects.csv", b"type,severity\nbug,critical\ndefect,high\nfeature,low\n"),
            ("coverage.json", json.dumps({"totals": {"percent_covered": 83.5}}).encode()),
        ])

        report = scan_uploads([("project.zip", project)])

        self.assertEqual(report["report_type"], "PROJECT_SCAN")
        self.assertEqual(report["languages"], ["Python"])
        self.assertEqual(report["project_type"], ["FastAPI"])
        self.assertTrue(report["project_structure"]["has_source_code"])
        self.assertTrue(report["project_structure"]["has_tests"])
        self.assertTrue(report["project_structure"]["has_dependency_manifest"])
        self.assertEqual(report["project_structure"]["source_file_count"], 2)
        self.assertEqual(report["metrics"]["team_size"]["value"], 5)
        self.assertEqual(report["metrics"]["bug_count"]["value"], 2)
        self.assertEqual(report["metrics"]["critical_bugs"]["value"], 1)
        self.assertEqual(report["metrics"]["pending_tasks"]["value"], 1)
        self.assertEqual(report["metrics"]["test_coverage"]["value"], 83.5)
        self.assertEqual(report["metrics"]["technical_debt"]["value"], "High")
        self.assertEqual(report["metrics"]["pending_tasks"]["evidence"][0]["source_location"], "rows:2")
        self.assertTrue(any(finding["category"] == "unfinished_work" for finding in report["findings"]))
        self.assertTrue(any(finding["category"] == "possible_secret" for finding in report["findings"]))
        self.assertNotIn("sk_live_secret_value_12345", json.dumps(report))
        self.assertEqual(report["dependency_vulnerability_analysis"]["status"], "UNAVAILABLE")
        self.assertIn("must be verified", report["disclaimer"])

    def test_conflicting_values_remain_unknown_and_missing_values_are_not_zero(self) -> None:
        report = scan_uploads([
            ("facts.txt", b"Team size: 4\nTeam size: 7\n"),
        ])

        self.assertIsNone(report["metrics"]["team_size"]["value"])
        self.assertEqual(report["metrics"]["team_size"]["status"], "conflicting_evidence")
        self.assertIsNone(report["metrics"]["bug_count"]["value"])
        self.assertEqual(report["metrics"]["bug_count"]["status"], "unknown")

    def test_unknown_task_statuses_do_not_become_pending_count(self) -> None:
        report = scan_uploads([
            ("tasks.csv", b"title,status\nDeploy,unknown\n"),
        ])
        self.assertIsNone(report["metrics"]["pending_tasks"]["value"])

    def test_missing_csv_columns_and_unclassified_bug_severity_stay_unknown(self) -> None:
        report = scan_uploads([
            ("tasks.csv", b"name,owner\nImplement API,team\n"),
            ("defects.csv", b"type\nbug\ndefect\n"),
        ])
        self.assertIsNone(report["metrics"]["pending_tasks"]["value"])
        self.assertEqual(report["metrics"]["bug_count"]["value"], 2)
        self.assertIsNone(report["metrics"]["critical_bugs"]["value"])

    def test_parses_supplied_coverage_and_junit_reports_without_claiming_execution(self) -> None:
        project = make_zip([
            ("coverage.xml", b'<coverage line-rate="0.742"/>'),
            ("junit.xml", b'<testsuites tests="10" failures="1" errors="0" skipped="2"/>'),
        ])
        report = scan_uploads([("project.zip", project)])
        self.assertEqual(report["metrics"]["test_coverage"]["value"], 74.2)
        self.assertEqual(report["test_reports"][0]["status"], "REPORTED_NOT_EXECUTED")
        self.assertEqual(report["test_reports"][0]["counts"]["tests"], 10)
        self.assertIn("junit.xml", report["files_analyzed"])

    def test_coverage_xml_entity_declarations_are_rejected(self) -> None:
        archive = make_zip([
            ("coverage.xml", b'<!DOCTYPE coverage [<!ENTITY x "boom">]><coverage line-rate="0.5"/>'),
        ])
        report = scan_uploads([("project.zip", archive)])
        self.assertIsNone(report["metrics"]["test_coverage"]["value"])
        self.assertIn("entity declarations", report["files_skipped"][0]["reason"])

    def test_uploaded_source_is_scanned_as_data_not_executed(self) -> None:
        project = make_zip([
            ("src/do_not_run.py", b"raise RuntimeError('must never run')\n"),
        ])
        report = scan_uploads([("project.zip", project)])
        self.assertIn("src/do_not_run.py", report["files_analyzed"])
        self.assertEqual(report["findings"], [])

    def test_parses_textual_pdf_with_page_reference(self) -> None:
        report = scan_uploads([("plan.pdf", make_pdf("Team size: 3"))])
        evidence = report["metrics"]["team_size"]["evidence"][0]
        self.assertEqual(evidence["value"], 3)
        self.assertTrue(evidence["source_location"].startswith("page:1:"))
        self.assertIn("plan.pdf", report["files_analyzed"])

    def test_parses_docx_with_paragraph_reference(self) -> None:
        report = scan_uploads([("plan.docx", make_docx("Team size: 3"))])
        evidence = report["metrics"]["team_size"]["evidence"][0]
        self.assertEqual(evidence["value"], 3)
        self.assertTrue(evidence["source_location"].startswith("paragraph:1:"))

    def test_extracts_labeled_project_metrics_from_excel_without_running_macros(self) -> None:
        workbook = make_xlsx([
            ["Metric", "Value"],
            ["Team size", 6],
            ["Test coverage", 88.5],
        ])
        report = scan_uploads([("project-metrics.xlsx", workbook)])
        self.assertEqual(report["metrics"]["team_size"]["value"], 6)
        self.assertEqual(report["metrics"]["test_coverage"]["value"], 88.5)
        self.assertTrue(
            report["metrics"]["team_size"]["evidence"][0]["source_location"].startswith(
                "sheet:Sheet:row:2"
            )
        )
        self.assertIn("project-metrics.xlsx", report["files_analyzed"])

    def test_missing_pdf_parser_is_reported_as_skipped(self) -> None:
        pdf = b"%PDF-1.4\nnot-analyzed"
        with patch.dict(sys.modules, {"pypdf": None}):
            report = scan_uploads([("plan.pdf", pdf)])
        self.assertEqual(report["files_skipped"][0]["reason"], "PDF text parser unavailable; OCR is not configured")
        self.assertEqual(report["files_analyzed"], [])

    def test_missing_docx_parser_is_reported_as_skipped(self) -> None:
        with patch.dict(sys.modules, {"docx": None}):
            report = scan_uploads([("plan.docx", make_docx("Goals"))])
        self.assertEqual(report["files_skipped"][0]["reason"], "DOCX text parser unavailable")

    def test_scanned_pdf_without_extractable_text_reports_ocr_limitation(self) -> None:
        from pypdf import PdfWriter

        output = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.write(output)
        report = scan_uploads([("scan.pdf", output.getvalue())])
        self.assertIn("PDF contains no extractable text; OCR is unavailable", report["files_skipped"][0]["reason"])
        self.assertTrue(any("OCR" in note for note in report["analysis_limitations"]))

    def test_rejects_unsupported_extension_and_mismatched_document_content(self) -> None:
        with self.assertRaisesRegex(ScanError, "Unsupported file type"):
            scan_uploads([("installer.exe", b"not run")])
        with self.assertRaisesRegex(ScanError, "PDF signature"):
            scan_uploads([("fake.pdf", b"not a PDF")])
        with self.assertRaisesRegex(ScanError, "DOCX"):
            scan_uploads([("fake.docx", b"not an Office archive")])

    def test_rejects_malformed_zip(self) -> None:
        with self.assertRaisesRegex(ScanError, "Malformed or unsupported ZIP"):
            scan_uploads([("broken.zip", b"PK\x03\x04truncated")])

    def test_rejects_zip_traversal_and_absolute_paths(self) -> None:
        for path in ("../outside.txt", "C:/outside.txt", "/outside.txt", r"..\outside.txt"):
            with self.subTest(path=path), self.assertRaisesRegex(ScanError, "unsafe path"):
                scan_uploads([("project.zip", make_zip([(path, b"data")]))])

    def test_rejects_zip_symlink(self) -> None:
        symlink = zipfile.ZipInfo("src/link.py")
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaisesRegex(ScanError, "symbolic link"):
            scan_uploads([("project.zip", make_zip([("src/link.py", symlink)]))])

    def test_rejects_compression_bomb_by_ratio(self) -> None:
        limits = ScanLimits(max_compression_ratio=2, max_archive_member_bytes=10000)
        archive = make_zip([("src/data.py", b"A" * 1000)])
        with self.assertRaisesRegex(ScanError, "compression-ratio"):
            scan_uploads([("project.zip", archive)], limits)

    def test_rejects_oversized_upload_and_archive_entry_count(self) -> None:
        with self.assertRaisesRegex(ScanError, "per-file upload limit"):
            scan_uploads([("notes.txt", b"a" * 11)], ScanLimits(max_file_bytes=10))
        archive = make_zip([("one.py", b"x"), ("two.py", b"y")])
        with self.assertRaisesRegex(ScanError, "too many entries"):
            scan_uploads([("project.zip", archive)], ScanLimits(max_archive_entries=1))
        with self.assertRaisesRegex(ScanError, "per-file analysis limit"):
            scan_uploads(
                [("project.zip", make_zip([("src/a.py", b"x" * 20)]))],
                ScanLimits(max_archive_member_bytes=10),
            )

    def test_rejects_encrypted_and_excessively_nested_zip_entries(self) -> None:
        encrypted = bytearray(make_zip([("src/app.py", b"safe text")]))
        directory_offset = encrypted.find(b"PK\x01\x02")
        flags = int.from_bytes(encrypted[directory_offset + 8:directory_offset + 10], "little")
        encrypted[directory_offset + 8:directory_offset + 10] = (flags | 1).to_bytes(2, "little")
        with self.assertRaisesRegex(ScanError, "Encrypted ZIP"):
            scan_uploads([("project.zip", bytes(encrypted))])

        deeply_nested = make_zip([("one/two/three/app.py", b"safe text")])
        with self.assertRaisesRegex(ScanError, "excessive directory nesting"):
            scan_uploads([("project.zip", deeply_nested)], ScanLimits(max_archive_depth=3))

    def test_limits_unbounded_metric_evidence(self) -> None:
        evidence = "\n".join("Team size: 2" for _ in range(1001)).encode()
        with self.assertRaisesRegex(ScanError, "Too many source records"):
            scan_uploads([("facts.txt", evidence)])

    def test_rejects_invalid_coverage_and_leaves_field_unknown(self) -> None:
        coverage_archive = make_zip([
            ("coverage.json", b'{"totals":{"percent_covered":101}}'),
        ])
        report = scan_uploads([
            ("coverage.zip", coverage_archive),
        ])
        self.assertIsNone(report["metrics"]["test_coverage"]["value"])
        self.assertEqual(report["metrics"]["test_coverage"]["status"], "unknown")
        self.assertIn("coverage value is outside", report["files_skipped"][0]["reason"].lower())

    def test_scan_budget_is_enforced_between_files(self) -> None:
        with patch("src.crediens_ai.project_scanner.scanner.time.monotonic", side_effect=[10.0, 12.0, 12.0]):
            with self.assertRaisesRegex(ScanError, "analysis time limit"):
                scan_uploads([("notes.txt", b"content")], ScanLimits(max_analysis_seconds=1))

    def test_no_uploaded_source_content_is_included_in_report(self) -> None:
        private_content = "internal customer delivery plan"
        report = scan_uploads([("readme.md", private_content.encode())])
        self.assertNotIn(private_content, json.dumps(report))
        self.assertNotIn("file_contents", report)

    def test_extracts_labeled_document_facts_but_not_code_comment_metrics(self) -> None:
        project = make_zip([("src/metrics.py", b"# Team size: 99\n")])
        report = scan_uploads([
            ("plan.md", b"Objective: complete rollout\nSecurity requirements: contact ops@example.com\n"),
            ("project.zip", project),
        ])
        self.assertEqual([fact["fact_type"] for fact in report["documented_facts"]], ["objective", "security_requirements"])
        self.assertEqual(report["documented_facts"][0]["source_location"], "line:1")
        self.assertEqual(report["documented_facts"][1]["value"], "contact [email redacted]")
        self.assertIsNone(report["metrics"]["team_size"]["value"])


class UploadCleanupTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.crediens_ai.api.app import _read_project_uploads

        cls.read_uploads = staticmethod(_read_project_uploads)

    async def test_uploads_are_closed_after_success_and_size_failure(self) -> None:
        class MemoryUpload:
            filename = "notes.txt"

            def __init__(self, chunks: list[bytes]) -> None:
                self.chunks = iter(chunks)
                self.closed = False

            async def read(self, size: int) -> bytes:
                return next(self.chunks, b"")

            async def close(self) -> None:
                self.closed = True

        successful = MemoryUpload([b"evidence"])
        self.assertEqual(
            await self.read_uploads([successful], ScanLimits()),
            [("notes.txt", b"evidence")],
        )
        self.assertTrue(successful.closed)

        oversized = MemoryUpload([b"too-large"])
        with self.assertRaisesRegex(ScanError, "per-file upload limit"):
            await self.read_uploads([oversized], ScanLimits(max_file_bytes=2))
        self.assertTrue(oversized.closed)


if __name__ == "__main__":
    unittest.main()
