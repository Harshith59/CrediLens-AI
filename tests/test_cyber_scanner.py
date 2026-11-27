from __future__ import annotations

import io
import json
import unittest
import zipfile

from fastapi.testclient import TestClient
from openpyxl import Workbook

from src.crediens_ai.api.app import app
from src.crediens_ai.project_scanner import ScanError
from src.crediens_ai.project_scanner.cyber import scan_cyber_uploads


def make_xlsx(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    for row in rows:
        worksheet.append(row)
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return output.getvalue()


class CyberScannerTests(unittest.TestCase):
    def test_extracts_labeled_report_values_and_log_events_without_returning_raw_text(self) -> None:
        private_event = "failed login for private-user@company.example from 192.0.2.1"
        report = scan_cyber_uploads([
            (
                "assessment.txt",
                b"Vulnerabilities: 4\nCritical vulnerabilities: 1\n"
                b"Patch age: 20 days\nMFA coverage: 75%\n",
            ),
            ("auth.log", f"2026-01-01 {private_event}\n".encode()),
        ])

        self.assertEqual(report["analysis_status"], "EXTRACTED_NOT_ASSESSED")
        self.assertEqual(report["metrics"]["vulnerabilities"]["value"], 4)
        self.assertEqual(report["metrics"]["critical_vulnerabilities"]["value"], 1)
        self.assertEqual(report["metrics"]["patch_age"]["value"], 20)
        self.assertEqual(report["metrics"]["mfa_coverage"]["value"], 75)
        self.assertEqual(report["metrics"]["failed_logins"]["value"], 1)
        self.assertIn("line:1", report["metrics"]["failed_logins"]["evidence"][0]["source_location"])
        self.assertNotIn(private_event, json.dumps(report))
        self.assertNotIn("risk_probability", report)
        self.assertIn("does not establish", report["disclaimer"])

    def test_extracts_explicit_columns_and_cve_severity_from_csv_and_xlsx(self) -> None:
        vulnerability_table = (
            b"cve_id,severity,status\n"
            b"CVE-2026-0001,Critical,Open\n"
            b"CVE-2026-0002,High,Open\n"
        )
        login_table = make_xlsx([
            ["event_type", "outcome"],
            ["login", "failed"],
            ["login", "success"],
        ])

        report = scan_cyber_uploads([
            ("vulnerability-report.csv", vulnerability_table),
            ("authentication.xlsx", login_table),
        ])

        self.assertEqual(report["metrics"]["vulnerabilities"]["value"], 2)
        self.assertEqual(report["metrics"]["critical_vulnerabilities"]["value"], 1)
        self.assertEqual(report["metrics"]["failed_logins"]["value"], 1)
        self.assertTrue(any("row:2" in item["source_location"] for item in report["metrics"]["failed_logins"]["evidence"]))

    def test_conflicting_or_unavailable_values_remain_unknown(self) -> None:
        report = scan_cyber_uploads([
            ("patch-report.txt", b"Patch age: 10 days\nPatch age: 20 days\n"),
            ("empty.log", b"service started\n"),
        ])

        self.assertIsNone(report["metrics"]["patch_age"]["value"])
        self.assertEqual(report["metrics"]["patch_age"]["status"], "conflicting_evidence")
        self.assertIsNone(report["metrics"]["failed_logins"]["value"])
        self.assertEqual(report["metrics"]["failed_logins"]["status"], "unknown")
        self.assertIn("failed_logins", report["missing_information"])

    def test_reads_logs_from_safe_zip_without_executing_or_exposing_contents(self) -> None:
        secret_like = "failed login API_KEY='sk_private_value_123456'"
        report = scan_cyber_uploads([
            ("security-logs.zip", make_zip([("logs/auth.log", secret_like.encode())])),
        ])

        self.assertEqual(report["metrics"]["failed_logins"]["value"], 1)
        self.assertNotIn(secret_like, json.dumps(report))
        with self.assertRaises(ScanError):
            scan_cyber_uploads([
                ("unsafe.zip", make_zip([("../outside.log", b"failed login")]))
            ])

    def test_nested_zip_is_reported_as_unsupported_and_not_scanned(self) -> None:
        nested_archive = make_zip([("auth.log", b"failed login")])
        report = scan_cyber_uploads([
            ("security-logs.zip", make_zip([("nested.zip", nested_archive)])),
        ])

        self.assertIsNone(report["metrics"]["failed_logins"]["value"])
        self.assertEqual(report["files_skipped"][0]["file"], "nested.zip")
        self.assertEqual(report["files_skipped"][0]["reason"], "unsupported file type")


class CyberAnalysisApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()

    def test_cyber_api_returns_preview_only_and_rejects_unsupported_uploads(self) -> None:
        response = self.client.post(
            "/api/demo/cyber-analysis",
            files=[
                ("files", ("summary.txt", b"Vulnerabilities: 3\n", "text/plain")),
                ("files", ("auth.log", b"failed login user=private\n", "text/plain")),
            ],
        )
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()["report"]
        self.assertEqual(report["metrics"]["vulnerabilities"]["value"], 3)
        self.assertEqual(report["metrics"]["failed_logins"]["value"], 1)
        self.assertNotIn("risk_probability", report)
        self.assertNotIn("user=private", json.dumps(report))

        assessment = self.client.post(
            "/api/demo/assessments",
            json={
                "industry": "IT",
                "risk_type": "CYBER",
                "data": {
                    "failed_logins": 1,
                    "vulnerabilities": 3,
                    "critical_vulnerabilities": 0,
                    "patch_age": 14,
                    "mfa_coverage": 90,
                },
            },
        )
        self.assertEqual(assessment.status_code, 200, assessment.text)
        self.assertEqual(assessment.json()["risk_type"], "CYBER")
        self.assertIn("risk_probability", assessment.json())

        unsupported = self.client.post(
            "/api/demo/cyber-analysis",
            files={"files": ("payload.exe", b"not executed", "application/octet-stream")},
        )
        self.assertEqual(unsupported.status_code, 400)
        self.assertIn("not supported", unsupported.json()["detail"])

    def test_project_analysis_records_but_never_fetches_allowed_repository_reference(self) -> None:
        response = self.client.post(
            "/api/demo/file-analysis",
            data={"repository_url": "https://github.com/example/project.git"},
            files=[
                ("files", ("README.md", b"Objective: document the service", "text/markdown")),
                ("files", ("metrics.xlsx", make_xlsx([["Team size", 5]]), "application/octet-stream")),
            ],
        )
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()["report"]
        reference = report["repository_reference"]
        self.assertEqual(reference["url"], "https://github.com/example/project")
        self.assertEqual(reference["access_status"], "NOT_FETCHED")
        self.assertEqual(report["metrics"]["team_size"]["value"], 5)
        self.assertEqual(report["project_structure"]["source_file_count"], 0)

        invalid = self.client.post(
            "/api/demo/file-analysis",
            data={"repository_url": "http://127.0.0.1/private"},
            files={"files": ("README.md", b"Objective: document the service", "text/markdown")},
        )
        self.assertEqual(invalid.status_code, 400)


if __name__ == "__main__":
    unittest.main()
