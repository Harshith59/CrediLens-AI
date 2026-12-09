import io
import struct
import unittest
import zipfile
import zlib

from fastapi.testclient import TestClient

from credilens_ai.api.app import app
from credilens_ai.file_uploads import (
    ScanError,
    get_upload_policy,
    list_upload_policies,
    validate_service_uploads,
)


def _zip_file(entries):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return output.getvalue()


def _xls_header():
    header = bytearray(512)
    header[:8] = bytes.fromhex("D0CF11E0A1B11AE1")
    header[28:30] = b"\xfe\xff"
    header[30:32] = b"\x09\x00"
    return bytes(header)


def _png_chunk(kind, content):
    checksum = zlib.crc32(kind + content) & 0xFFFFFFFF
    return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", checksum)


def _valid_png():
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", b"\x00")
        + _png_chunk(b"IEND", b"")
    )


def _valid_bmp():
    image = bytearray(b"BM")
    image.extend(struct.pack("<IHHI", 58, 0, 0, 54))
    image.extend(struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 24, 0, 4, 0, 0, 0, 0))
    image.extend(b"\x00\x00\x00\x00")
    return bytes(image)


def _valid_gif():
    return (
        b"GIF89a"
        + b"\x01\x00\x01\x00\x00\x00\x00"
        + b"\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00"
        + b"\x02\x01\x00\x00\x3b"
    )


_FIXTURES = {
    ".pdf": b"%PDF-1.7\nsample document\n%%EOF",
    ".csv": b"date,amount\n2025-01-01,10\n",
    ".xlsx": _zip_file([
        ("[Content_Types].xml", b"<Types/>"),
        ("xl/workbook.xml", b"<workbook/>"),
    ]),
    ".xls": _xls_header(),
    ".docx": _zip_file([
        ("[Content_Types].xml", b"<Types/>"),
        ("word/document.xml", b"<document/>"),
    ]),
    ".txt": b"maintenance notes\n",
    ".log": b"2025-01-01 failed login\n",
    ".md": b"# Project notes\n",
    ".markdown": b"# Project notes\n",
    ".jpg": b"\xff\xd8\xff\xda\x00\x02\x00\x00\xff\xd9",
    ".jpeg": b"\xff\xd8\xff\xda\x00\x02\x00\x00\xff\xd9",
    ".png": _valid_png(),
    ".gif": _valid_gif(),
    ".bmp": _valid_bmp(),
    ".tif": b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    ".tiff": b"MM\x00*\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00",
    ".webp": b"RIFF\x0e\x00\x00\x00WEBPVP8L\x01\x00\x00\x00\x00\x00",
    ".zip": _zip_file([("logs/events.txt", b"event")]),
}


class ServiceUploadValidationTests(unittest.TestCase):
    def test_allowed_and_rejected_format_matrix_for_all_services(self):
        policies = list_upload_policies()
        self.assertEqual(len(policies), 7)
        extensions = set(_FIXTURES)

        for policy in policies:
            service = (policy["industry"], policy["risk_type"])
            allowed = set(policy["allowed_extensions"])
            self.assertTrue(allowed)
            for extension in extensions:
                with self.subTest(service=service, extension=extension):
                    upload = [(f"sample{extension}", _FIXTURES[extension])]
                    if extension in allowed:
                        result = validate_service_uploads(*service, upload)
                        self.assertEqual(result["analysis_status"], "VALIDATION_ONLY")
                        self.assertEqual(result["files"][0]["status"], "VALIDATED_NOT_ANALYZED")
                        self.assertEqual(result["files"][0]["size_bytes"], len(_FIXTURES[extension]))
                    else:
                        with self.assertRaises(ScanError):
                            validate_service_uploads(*service, upload)

    def test_disallowed_services_do_not_receive_upload_policies(self):
        for service in (("UNKNOWN", "CREDIT"), ("IT", "UNKNOWN")):
            with self.subTest(service=service):
                with self.assertRaises(ScanError):
                    get_upload_policy(*service)
        self.assertIn(".log", get_upload_policy("IT", "CYBER")["allowed_extensions"])
        self.assertNotIn(".log", get_upload_policy("IT", "PROJECT")["allowed_extensions"])

    def test_rejects_mismatched_content_empty_files_and_size_limits(self):
        for filename, content in (
            ("report.pdf", b"plain text, not a PDF"),
            ("statement.xlsx", _FIXTURES[".zip"]),
            ("scan.png", b"\xff\xd8\xff\xd9"),
            ("empty.txt", b""),
        ):
            with self.subTest(filename=filename):
                with self.assertRaises(ScanError):
                    validate_service_uploads("BANKING", "CREDIT", [(filename, content)])

        with self.assertRaises(ScanError) as too_large:
            validate_service_uploads("BANKING", "CREDIT", [("large.txt", b"a" * (4 * 1024 * 1024 + 1))])
        self.assertEqual(too_large.exception.status_code, 413)

        with self.assertRaises(ScanError) as too_many:
            validate_service_uploads(
                "BANKING",
                "CREDIT",
                [(f"{index}.txt", b"valid") for index in range(9)],
            )
        self.assertEqual(too_many.exception.status_code, 413)

    def test_rejects_unsafe_zip_paths_and_expansion_limits(self):
        for entry_name in ("../escape.txt", "/absolute.txt", "C:/drive.txt", "..\\escape.txt"):
            archive = _zip_file([(entry_name, b"unsafe")])
            with self.subTest(entry_name=entry_name):
                with self.assertRaises(ScanError):
                    validate_service_uploads("IT", "PROJECT", [("project.zip", archive)])

        compressed_bomb = io.BytesIO()
        with zipfile.ZipFile(compressed_bomb, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("logs/repeated.txt", b"a" * 200_000)
        with self.assertRaises(ScanError):
            validate_service_uploads("IT", "CYBER", [("logs.zip", compressed_bomb.getvalue())])


class ServiceUploadApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_policy_api_lists_all_configured_upload_services(self):
        response = self.client.get("/api/upload-policies")
        self.assertEqual(response.status_code, 200, response.text)
        services = {
            (service["industry"], service["risk_type"])
            for service in response.json()["services"]
        }
        self.assertEqual(services, {
            ("BANKING", "CREDIT"),
            ("BANKING", "FRAUD"),
            ("IT", "PROJECT"),
            ("IT", "CYBER"),
            ("IT", "OPERATIONAL"),
            ("MANUFACTURING", "EQUIPMENT"),
            ("MANUFACTURING", "SUPPLY_CHAIN"),
        })

    def test_each_service_accepts_validated_files_without_auth_or_assessment(self):
        for policy in list_upload_policies():
            path = f"/api/demo/uploads/{policy['industry']}/{policy['risk_type']}"
            response = self.client.post(
                path,
                files={"files": ("evidence.pdf", _FIXTURES[".pdf"], "application/octet-stream")},
            )
            with self.subTest(service=(policy["industry"], policy["risk_type"])):
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["analysis_status"], "VALIDATION_ONLY")
                self.assertEqual(result["files"][0]["detected_type"], "application/pdf")
                self.assertIn("No extraction", result["message"])

    def test_multiple_uploads_are_validated_without_returning_file_contents(self):
        response = self.client.post(
            "/api/demo/uploads/MANUFACTURING/EQUIPMENT",
            files=[
                ("files", ("maintenance.txt", b"maintenance record", "application/octet-stream")),
                ("files", ("inspection.pdf", _FIXTURES[".pdf"], "text/plain")),
            ],
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual([item["filename"] for item in body["files"]], ["maintenance.txt", "inspection.pdf"])
        self.assertNotIn("maintenance record", response.text)
        self.assertNotIn("sample document", response.text)

    def test_upload_api_rejects_invalid_services_and_oversized_requests(self):
        unsupported = self.client.post(
            "/api/demo/uploads/UNKNOWN/CREDIT",
            files={"files": ("notes.txt", b"sample", "text/plain")},
        )
        oversized = self.client.post(
            "/api/demo/uploads/BANKING/CREDIT",
            files={"files": ("large.txt", b"a" * (4 * 1024 * 1024 + 1), "text/plain")},
        )
        self.assertEqual(unsupported.status_code, 404)
        self.assertEqual(oversized.status_code, 413)

    def test_dashboard_exposes_reusable_upload_component_and_limitation(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn("service-upload-dropzone", response.text)
        self.assertIn("service-upload-files", response.text)
        self.assertIn("service-upload-submit", response.text)
        self.assertIn("service-upload-processing-note", response.text)
        self.assertIn("/api/demo/document-extraction/", response.text)
        self.assertIn("reviewed the source references", response.text)
        self.assertIn("renderUniversalDocumentEvidence", response.text)
        self.assertIn("Local OCR", response.text)
        self.assertIn("intake-progress-bar", response.text)
        self.assertIn("intake-dont-know", response.text)
        self.assertIn("intake-previous", response.text)
        self.assertIn("guided-feature-answer", response.text)
        self.assertIn(".intake-actions[hidden] { display: none; }", response.text)
        self.assertIn("Don't know", response.text)
