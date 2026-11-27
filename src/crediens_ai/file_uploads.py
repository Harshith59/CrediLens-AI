from __future__ import annotations

import io
import re
import stat
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from src.crediens_ai.project_scanner.scanner import ScanError, safe_filename


_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_TOTAL_BYTES = 8 * 1024 * 1024
_MAX_FILES = 8
_MAX_ARCHIVE_ENTRIES = 500
_MAX_ARCHIVE_MEMBER_BYTES = 8 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 32 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 100
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
_DOCUMENT_EXTENSIONS = {".pdf", ".csv", ".xlsx", ".xls", ".docx", ".txt"}
_CYBER_LOG_EXTENSIONS = {".log"}
_EQUIPMENT_LOG_EXTENSIONS = {".log"}


@dataclass(frozen=True)
class UploadPolicy:
    extensions: frozenset[str]
    guidance: str


_POLICIES: dict[tuple[str, str], UploadPolicy] = {
    ("BANKING", "CREDIT"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | _IMAGE_EXTENSIONS),
        "Upload statements, credit documents, spreadsheets, or clear page images. Supported images and scanned PDFs are read with local Tesseract OCR when available.",
    ),
    ("BANKING", "FRAUD"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | {".zip"}),
        "Upload transaction tables or a ZIP of relevant log files. Images are not accepted.",
    ),
    ("IT", "PROJECT"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | _IMAGE_EXTENSIONS | {".md", ".markdown", ".zip", ".xml", ".lcov", ".info"}),
        "Upload project documents, spreadsheets, screenshots, Markdown, coverage reports (.xml, .lcov, .info), or a ZIP of project files. Supported images and scanned PDFs are read with local Tesseract OCR when available.",
    ),
    ("IT", "CYBER"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | _IMAGE_EXTENSIONS | {".zip", ".sarif"} | _CYBER_LOG_EXTENSIONS),
        "Upload security reports (.sarif, PDF), CSV/Excel vulnerability tables, TXT/LOG events, or a ZIP of relevant logs. Supported images and scanned PDFs are read with local Tesseract OCR when available.",
    ),
    ("IT", "OPERATIONAL"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | _IMAGE_EXTENSIONS | {".md", ".markdown", ".zip", ".xml", ".lcov", ".info"}),
        "Upload operational metrics, SonarQube/CI reports, coverage reports (.xml, .lcov, .info), or issue CSVs.",
    ),
    ("MANUFACTURING", "EQUIPMENT"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS | _IMAGE_EXTENSIONS | _EQUIPMENT_LOG_EXTENSIONS),
        "Upload maintenance records, inspection reports, equipment history, CSV/Excel records, machine logs, or inspection images. Supported images and scanned PDFs are read with local Tesseract OCR when available.",
    ),
    ("MANUFACTURING", "SUPPLY_CHAIN"): UploadPolicy(
        frozenset(_DOCUMENT_EXTENSIONS),
        "Upload supplier lists, inventory or purchase records, delivery history, CSV/Excel sheets, or PDF reports. Images and ZIP archives are not accepted.",
    ),
}

def _validate_zip(data: bytes, *, office_type: str | None = None) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if not entries or len(entries) > _MAX_ARCHIVE_ENTRIES:
                raise ScanError("ZIP archive has no entries or exceeds the entry limit.")

            names: set[str] = set()
            total_uncompressed = 0
            for entry in entries:
                name = entry.filename
                path = PurePosixPath(name)
                path_parts = name.split("/")
                if entry.is_dir() and path_parts[-1] == "":
                    path_parts.pop()
                if (
                    not name
                    or "\\" in name
                    or "" in path_parts
                    or name.startswith("/")
                    or re.match(r"^[A-Za-z]:", name)
                    or any(part in {".", ".."} for part in path_parts)
                    or not path.parts
                ):
                    raise ScanError("ZIP archive contains an unsafe path.")
                if name in names:
                    raise ScanError("ZIP archive contains duplicate paths.")
                names.add(name)
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ScanError("ZIP archive contains a symbolic link.")
                if entry.flag_bits & 0x1:
                    raise ScanError("Encrypted ZIP entries are not supported.")
                if entry.file_size > _MAX_ARCHIVE_MEMBER_BYTES:
                    raise ScanError("ZIP archive contains an oversized file.")
                total_uncompressed += entry.file_size
                if total_uncompressed > _MAX_ARCHIVE_TOTAL_BYTES:
                    raise ScanError("ZIP archive exceeds the expanded-size limit.")
                if entry.file_size and (
                    not entry.compress_size
                    or entry.file_size / entry.compress_size > _MAX_COMPRESSION_RATIO
                ):
                    raise ScanError("ZIP archive exceeds the compression-ratio limit.")

            if office_type is None:
                return

            required = (
                {"[Content_Types].xml", "word/document.xml"}
                if office_type == "docx"
                else {"[Content_Types].xml", "xl/workbook.xml"}
            )
            if not required.issubset(names):
                raise ScanError(f"File contents do not match the .{office_type} format.")
            for name in required:
                with archive.open(name) as member:
                    sample = member.read(512 * 1024 + 1)
                if len(sample) > 512 * 1024 or not sample.lstrip().startswith(b"<"):
                    raise ScanError(f"File contents do not match the .{office_type} format.")
    except ScanError:
        raise
    except (
        EOFError,
        NotImplementedError,
        OSError,
        RuntimeError,
        ValueError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
    ) as error:
        raise ScanError("File is not a valid, readable ZIP-based document.") from error


def _is_text_file(data: bytes) -> bool:
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
        else:
            text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    return bool(text.strip()) and "\x00" not in text


def _valid_png(data: bytes) -> bool:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    saw_header = False
    saw_image_data = False
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        end = offset + 12 + length
        if end > len(data):
            return False
        chunk_type = data[offset + 4:offset + 8]
        chunk_data = data[offset + 8:offset + 8 + length]
        expected_crc = struct.unpack(">I", data[offset + 8 + length:end])[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            return False
        if chunk_type == b"IHDR":
            if saw_header or length != 13:
                return False
            width, height = struct.unpack(">II", chunk_data[:8])
            if not width or not height or width > 100_000 or height > 100_000:
                return False
            saw_header = True
        elif chunk_type == b"IDAT":
            saw_image_data = True
        elif chunk_type == b"IEND":
            return saw_header and saw_image_data and length == 0 and end == len(data)
        offset = end
    return False


def _valid_image(extension: str, data: bytes) -> bool:
    if extension in {".jpg", ".jpeg"}:
        return (
            len(data) >= 8
            and data.startswith(b"\xff\xd8")
            and b"\xff\xda" in data[2:-2]
            and data.endswith(b"\xff\xd9")
        )
    if extension == ".png":
        return _valid_png(data)
    if extension == ".gif":
        return (
            len(data) >= 14
            and data[:6] in {b"GIF87a", b"GIF89a"}
            and b"\x2c" in data[13:-1]
            and data.endswith(b"\x3b")
        )
    if extension == ".bmp":
        if len(data) < 26 or not data.startswith(b"BM"):
            return False
        declared_size = struct.unpack("<I", data[2:6])[0]
        pixel_offset = struct.unpack("<I", data[10:14])[0]
        dib_size = struct.unpack("<I", data[14:18])[0]
        if dib_size == 12:
            width, height = struct.unpack("<HH", data[18:22])
        elif dib_size >= 40 and len(data) >= 26:
            if dib_size > len(data) - 14:
                return False
            width, height = struct.unpack("<ii", data[18:26])
        else:
            return False
        return (
            0 < declared_size <= len(data)
            and 0 < pixel_offset < declared_size
            and width > 0
            and height != 0
        )
    if extension in {".tif", ".tiff"}:
        if len(data) < 14:
            return False
        endian = "little" if data.startswith(b"II*\x00") else "big" if data.startswith(b"MM\x00*") else ""
        if not endian:
            return False
        ifd_offset = int.from_bytes(data[4:8], endian)
        if ifd_offset < 8 or ifd_offset + 2 > len(data):
            return False
        entry_count = int.from_bytes(data[ifd_offset:ifd_offset + 2], endian)
        return ifd_offset + 2 + entry_count * 12 + 4 <= len(data)
    if extension == ".webp":
        if len(data) < 21 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            return False
        riff_size = struct.unpack("<I", data[4:8])[0]
        chunk_size = struct.unpack("<I", data[16:20])[0]
        return (
            riff_size == len(data) - 8
            and data[12:16] in {b"VP8 ", b"VP8L", b"VP8X"}
            and chunk_size > 0
            and 20 + chunk_size + (chunk_size % 2) == len(data)
        )
    return False


def _detected_type(extension: str, data: bytes) -> str:
    if extension == ".pdf" and data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]:
        return "application/pdf"
    if extension in {".txt", ".md", ".markdown", ".log", ".lcov", ".info"} and _is_text_file(data):
        return "text/plain"
    if extension == ".sarif" and _is_text_file(data):
        return "application/sarif+json"
    if extension == ".xml" and _is_text_file(data) and data.lstrip().startswith(b"<"):
        return "application/xml"
    if extension == ".csv" and _is_text_file(data):
        return "text/csv"
    if extension == ".zip" and zipfile.is_zipfile(io.BytesIO(data)):
        _validate_zip(data)
        return "application/zip"
    if extension == ".docx" and zipfile.is_zipfile(io.BytesIO(data)):
        _validate_zip(data, office_type="docx")
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if extension == ".xlsx" and zipfile.is_zipfile(io.BytesIO(data)):
        _validate_zip(data, office_type="xlsx")
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if extension == ".xls" and data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        if len(data) < 512 or data[28:30] != b"\xfe\xff" or data[30:32] not in {b"\x09\x00", b"\x0c\x00"}:
            raise ScanError("File does not contain a valid Excel binary document header.")
        return "application/vnd.ms-excel"
    if extension in _IMAGE_EXTENSIONS:
        if _valid_image(extension, data):
            return {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".bmp": "image/bmp",
                ".tif": "image/tiff",
                ".tiff": "image/tiff",
                ".webp": "image/webp",
            }[extension]
    raise ScanError(f"File contents do not match the .{extension.lstrip('.')} extension.")


def get_upload_policy(industry: str, risk_type: str) -> dict[str, Any]:
    key = (industry.upper(), risk_type.upper())
    policy = _POLICIES.get(key)
    if policy is None:
        raise ScanError("File uploads are not configured for this risk service.", 404)
    return {
        "industry": key[0],
        "risk_type": key[1],
        "allowed_extensions": sorted(policy.extensions),
        "max_file_bytes": _MAX_FILE_BYTES,
        "max_total_bytes": _MAX_TOTAL_BYTES,
        "max_files": _MAX_FILES,
        "guidance": policy.guidance,
        "analysis_status": "VALIDATION_ONLY",
    }


def list_upload_policies() -> list[dict[str, Any]]:
    return [
        get_upload_policy(industry, risk_type)
        for industry, risk_type in sorted(_POLICIES)
    ]


def validate_service_uploads(
    industry: str,
    risk_type: str,
    uploads: list[tuple[str, bytes]],
) -> dict[str, Any]:
    policy_data = get_upload_policy(industry, risk_type)
    policy = _POLICIES[(policy_data["industry"], policy_data["risk_type"])]
    if not uploads:
        raise ScanError("Upload at least one file.")
    if len(uploads) > _MAX_FILES:
        raise ScanError(f"Upload no more than {_MAX_FILES} files.", 413)

    total_size = 0
    files: list[dict[str, Any]] = []
    for original_name, content in uploads:
        filename = safe_filename(original_name)
        extension = PurePosixPath(filename).suffix.lower()
        if extension not in policy.extensions:
            raise ScanError(
                f"{filename}: this file format is not supported for "
                f"{policy_data['industry']} / {policy_data['risk_type']}."
            )
        if not content:
            raise ScanError(f"{filename}: empty files are not supported.")
        if len(content) > _MAX_FILE_BYTES:
            raise ScanError(f"{filename}: file exceeds the 4 MiB per-file limit.", 413)
        total_size += len(content)
        if total_size > _MAX_TOTAL_BYTES:
            raise ScanError("Combined uploads exceed the 8 MiB limit.", 413)
        detected_type = _detected_type(extension, content)
        files.append({
            "filename": filename,
            "size_bytes": len(content),
            "detected_type": detected_type,
            "status": "VALIDATED_NOT_ANALYZED",
        })

    return {
        "status": "SUCCESS",
        "industry": policy_data["industry"],
        "risk_type": policy_data["risk_type"],
        "analysis_status": "VALIDATION_ONLY",
        "message": "Files passed intake validation. No extraction, analysis, or risk assessment was performed.",
        "files": files,
    }
