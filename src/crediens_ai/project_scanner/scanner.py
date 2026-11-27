from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import re
import stat
import tomllib
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Iterable
from uuid import uuid4
from xml.etree import ElementTree


SUPPORTED_UPLOADS = {
    ".zip", ".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx", ".xls",
}
TEXT_PROJECT_EXTENSIONS = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".kt": "Kotlin",
    ".go": "Go",
    ".rs": "Rust",
    ".cs": "C#",
    ".cpp": "C++",
    ".c": "C",
    ".h": "C/C++",
    ".hpp": "C++",
    ".rb": "Ruby",
    ".php": "PHP",
    ".swift": "Swift",
    ".sh": "Shell",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
}
TEXT_ANALYSIS_EXTENSIONS = set(TEXT_PROJECT_EXTENSIONS) | {
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml",
}

_TASK_STATUSES = {
    "todo", "to do", "open", "in progress", "in-progress", "pending",
    "blocked", "not started", "backlog",
}
_DONE_STATUSES = {"done", "complete", "completed", "closed", "resolved", "cancelled"}
_TODO_PATTERN = re.compile(r"\b(TODO|FIXME|XXX)\b", re.IGNORECASE)
_SECRET_PATTERNS = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"""(?i)\b(?:api[_-]?key|secret|password|token)\b\s*[:=]\s*['"]?([A-Za-z0-9_./+=:-]{8,})"""
    ),
)
_SECRET_PLACEHOLDERS = ("example", "sample", "placeholder", "your_", "change_me", "changeme", "xxxx")
_EXPLICIT_METRIC_PATTERNS = {
    "team_size": re.compile(r"\bteam\s+size\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    "bug_count": re.compile(r"\b(?:bug|defect)\s+count\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    "critical_bugs": re.compile(r"\bcritical\s+(?:bug|defect)s?\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    "pending_tasks": re.compile(r"\bpending\s+tasks?\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    "test_coverage": re.compile(
        r"\b(?:test\s+)?coverage(?:\s+percent(?:age)?)?\s*[:=]\s*(\d+(?:\.\d+)?)\s*%?\b",
        re.IGNORECASE,
    ),
    "technical_debt": re.compile(r"\btechnical\s+debt\s*[:=]\s*(Low|Medium|High|Critical)\b", re.IGNORECASE),
}
_DOCUMENT_FACT_PATTERN = re.compile(
    r"^\s*(objective|scope|requirements?|deliverables?|milestones?|deadline|due date|"
    r"blockers?|dependencies|defects?|test results?|budget|resource risks?|staffing risks?|"
    r"compliance requirements?|security requirements?|assumptions?|limitations?)\s*[:=-]\s*(.{1,500})$",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_MAX_METRIC_EVIDENCE_PER_FIELD = 1000


class ScanError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ScanLimits:
    max_upload_bytes: int = 8 * 1024 * 1024
    max_file_bytes: int = 4 * 1024 * 1024
    max_archive_member_bytes: int = 2 * 1024 * 1024
    max_archive_total_bytes: int = 16 * 1024 * 1024
    max_files: int = 8
    max_archive_entries: int = 300
    max_archive_depth: int = 12
    max_compression_ratio: int = 100
    max_analysis_seconds: int = 10

    @classmethod
    def from_environment(cls) -> ScanLimits:
        limits = cls()
        maximums = {
            "CREDILENS_SCAN_MAX_UPLOAD_BYTES": ("max_upload_bytes", 32 * 1024 * 1024),
            "CREDILENS_SCAN_MAX_FILE_BYTES": ("max_file_bytes", 16 * 1024 * 1024),
            "CREDILENS_SCAN_MAX_ARCHIVE_MEMBER_BYTES": ("max_archive_member_bytes", 8 * 1024 * 1024),
            "CREDILENS_SCAN_MAX_ARCHIVE_TOTAL_BYTES": ("max_archive_total_bytes", 64 * 1024 * 1024),
            "CREDILENS_SCAN_MAX_FILES": ("max_files", 16),
            "CREDILENS_SCAN_MAX_ARCHIVE_ENTRIES": ("max_archive_entries", 1000),
            "CREDILENS_SCAN_MAX_ARCHIVE_DEPTH": ("max_archive_depth", 20),
            "CREDILENS_SCAN_MAX_COMPRESSION_RATIO": ("max_compression_ratio", 500),
            "CREDILENS_SCAN_MAX_ANALYSIS_SECONDS": ("max_analysis_seconds", 60),
        }
        values = vars(limits).copy()
        for environment_name, (field_name, hard_maximum) in maximums.items():
            raw_value = os.environ.get(environment_name)
            if raw_value is None:
                continue
            try:
                value = int(raw_value)
            except ValueError as error:
                raise ScanError(f"Invalid scanner limit configuration: {environment_name}", 503) from error
            if value < 1 or value > hard_maximum:
                raise ScanError(f"Scanner limit configuration is out of range: {environment_name}", 503)
            values[field_name] = value
        return cls(**values)


def safe_filename(filename: str) -> str:
    normalized = filename.replace("\\", "/").split("/")[-1]
    normalized = "".join(character for character in normalized if character.isprintable())
    normalized = normalized.strip(" .")
    if not normalized or normalized in {".", ".."}:
        raise ScanError("Each upload must have a valid filename")
    return normalized[:160]


def _extension(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


def _new_finding(
    *,
    title: str,
    description: str,
    category: str,
    severity: str,
    confidence: str,
    source_file: str,
    source_location: str | None,
    detection_method: str,
    next_action: str,
) -> dict[str, Any]:
    identifier = hashlib.sha256(
        f"{category}:{source_file}:{source_location}:{title}".encode("utf-8")
    ).hexdigest()[:16]
    return {
        "finding_id": identifier,
        "title": title,
        "description": description,
        "category": category,
        "severity": severity,
        "confidence": confidence,
        "source_file": source_file,
        "source_location": source_location,
        "detection_method": detection_method,
        "next_action": next_action,
    }


def _add_metric_evidence(
    candidates: dict[str, list[dict[str, Any]]],
    metric: str,
    value: Any,
    source_file: str,
    source_location: str,
    method: str,
    evidence_type: str = "directly_observed",
) -> None:
    if metric in {"team_size", "bug_count", "critical_bugs", "pending_tasks"}:
        if isinstance(value, bool):
            return
        try:
            parsed: int | float = int(value)
        except (TypeError, ValueError, OverflowError):
            return
        if parsed < 0 or str(parsed) != str(value).strip():
            return
    elif metric == "technical_debt":
        if not isinstance(value, str) or value.casefold() not in {"low", "medium", "high", "critical"}:
            return
        parsed = value.title()
    elif metric == "test_coverage":
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(parsed) or parsed < 0 or parsed > 100:
            return
    else:
        return

    if len(candidates[metric]) >= _MAX_METRIC_EVIDENCE_PER_FIELD:
        raise ScanError("Too many source records for a single assessment metric", 413)
    candidates[metric].append({
        "value": parsed,
        "source_file": source_file,
        "source_location": source_location,
        "extraction_method": method,
        "evidence_type": evidence_type,
        "validation_status": "validated",
    })


def _extract_explicit_metrics(
    lines: Iterable[tuple[str, str]],
    source_file: str,
    candidates: dict[str, list[dict[str, Any]]],
    deadline: float | None = None,
) -> None:
    for index, (location, line) in enumerate(lines, start=1):
        if index % 128 == 0 and deadline is not None and time.monotonic() > deadline:
            raise ScanError("Project scan exceeded the configured analysis time limit", 413)
        for metric, pattern in _EXPLICIT_METRIC_PATTERNS.items():
            for match in pattern.finditer(line):
                raw = match.group(1)
                if metric != "technical_debt" and len(raw) > 9:
                    continue
                value: Any = (
                    raw.title()
                    if metric == "technical_debt"
                    else float(raw) if metric == "test_coverage"
                    else int(raw)
                )
                _add_metric_evidence(
                    candidates, metric, value, source_file, location,
                    "explicit labeled value in supplied document",
                )


def _scan_text(
    text: str,
    source_file: str,
    findings: list[dict[str, Any]],
    candidates: dict[str, list[dict[str, Any]]],
    documented_facts: list[dict[str, Any]],
    location_prefix: str = "line",
    deadline: float | None = None,
    extract_metrics: bool = True,
    extract_document_facts: bool = False,
) -> None:
    if extract_metrics:
        _extract_explicit_metrics(
            (
                (f"{location_prefix}:{number}", line.rstrip("\r\n"))
                for number, line in enumerate(io.StringIO(text), start=1)
            ),
            source_file,
            candidates,
            deadline,
        )
    for line_number, line in enumerate(io.StringIO(text), start=1):
        if line_number % 128 == 0 and deadline is not None and time.monotonic() > deadline:
            raise ScanError("Project scan exceeded the configured analysis time limit", 413)
        line = line.rstrip("\r\n")
        location = f"{location_prefix}:{line_number}"
        if extract_document_facts and len(documented_facts) < 100:
            fact_match = _DOCUMENT_FACT_PATTERN.match(line)
            if fact_match:
                value = fact_match.group(2).strip()
                for pattern in _SECRET_PATTERNS:
                    value = pattern.sub("[credential-like value redacted]", value)
                value = _EMAIL_PATTERN.sub("[email redacted]", value)[:320]
                documented_facts.append({
                    "fact_type": fact_match.group(1).casefold().replace(" ", "_"),
                    "value": value,
                    "source_file": source_file,
                    "source_location": location,
                    "extraction_method": "explicit field label in supplied document",
                    "evidence_type": "directly_documented",
                    "validation_status": "documented_unverified",
                })
        for match in _TODO_PATTERN.finditer(line):
            if len(findings) < 500:
                findings.append(_new_finding(
                    title=f"{match.group(1).upper()} note requires review",
                    description="An unfinished-work marker was found; this is not a confirmed defect.",
                    category="unfinished_work",
                    severity="LOW",
                    confidence="HIGH",
                    source_file=source_file,
                    source_location=location,
                    detection_method="literal TODO/FIXME/XXX text search",
                    next_action="Ask the owner whether the note is still relevant and create a tracked task if needed.",
                ))
        for pattern in _SECRET_PATTERNS:
            match = pattern.search(line)
            if match:
                candidate = match.group(1) if match.lastindex else ""
                if candidate and any(marker in candidate.casefold() for marker in _SECRET_PLACEHOLDERS):
                    continue
                if len(findings) < 500:
                    findings.append(_new_finding(
                        title="Possible hard-coded secret pattern",
                        description="A credential-like pattern was detected; matched values are deliberately omitted.",
                        category="possible_secret",
                        severity="MEDIUM",
                        confidence="LOW",
                        source_file=source_file,
                        source_location=location,
                        detection_method="local pattern matching; not a verified secret scanner",
                        next_action="Verify privately and rotate the credential if it is active; do not include it in reports.",
                    ))
                break


def _parse_csv(
    data: bytes,
    source_file: str,
    findings: list[dict[str, Any]],
    candidates: dict[str, list[dict[str, Any]]],
    deadline: float | None = None,
) -> tuple[bool, str | None]:
    try:
        text = data.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        headers = [str(header or "").strip().casefold() for header in (reader.fieldnames or [])]
        if not headers:
            return False, "CSV has no header row"
        rows: list[tuple[int, dict[str, str | None]]] = []
        for index, row in enumerate(reader, start=2):
            if index % 128 == 0 and deadline is not None and time.monotonic() > deadline:
                raise ScanError("Project scan exceeded the configured analysis time limit", 413)
            if index > 1002:
                return False, "CSV exceeds the 1,000-row analysis limit"
            rows.append((index, {
                str(key or "").strip().casefold(): value.strip() if isinstance(value, str) else value
                for key, value in row.items()
            }))
    except (UnicodeDecodeError, csv.Error) as error:
        return False, f"CSV could not be parsed ({type(error).__name__})"

    if "coverage" in PurePosixPath(source_file).name.casefold():
        for index, row in rows:
            raw = (
                row.get("line-rate")
                or row.get("coverage")
                or row.get("percent_covered")
                or row.get("test_coverage")
            )
            if raw is not None:
                try:
                    value = float(raw.rstrip("%"))
                    if value <= 1 and "line-rate" in row:
                        value *= 100
                except (ValueError, AttributeError):
                    continue
                _add_metric_evidence(
                    candidates, "test_coverage", value, source_file, f"row:{index}",
                    "parsed coverage CSV field",
                )

    task_column = next((name for name in ("task", "task_name", "title", "work_item") if name in headers), None)
    status_column = next((name for name in ("status", "state", "task_status") if name in headers), None)
    if task_column and status_column:
        recognized_statuses = 0
        pending = 0
        pending_rows: list[int] = []
        for index, row in rows:
            task = row.get(task_column)
            status = (row.get(status_column) or "").casefold()
            if not task or not status:
                continue
            if status in _TASK_STATUSES:
                pending += 1
                recognized_statuses += 1
                pending_rows.append(index)
            elif status in _DONE_STATUSES:
                recognized_statuses += 1
        if recognized_statuses:
            _add_metric_evidence(
                candidates, "pending_tasks", pending, source_file,
                "rows:" + ",".join(str(row) for row in pending_rows) if pending_rows else "rows:2-",
                "count of task rows with recognized pending/completed statuses",
                "derived_from_records",
            )

    kind_column = next((name for name in ("type", "kind", "issue_type", "record_type") if name in headers), None)
    defect_column = next((name for name in ("defect", "bug", "issue") if name in headers), None)
    severity_column = next((name for name in ("severity", "priority") if name in headers), None)
    if kind_column or defect_column:
        defects: list[tuple[int, dict[str, str | None]]] = []
        for index, row in rows:
            kind = (row.get(kind_column) or "").casefold() if kind_column else ""
            defect_value = (row.get(defect_column) or "").casefold() if defect_column else ""
            if kind in {"bug", "defect"} or (defect_column and defect_value not in {"", "no", "false", "0", "n/a"}):
                defects.append((index, row))
        if defects:
            _add_metric_evidence(
                candidates, "bug_count", len(defects), source_file,
                "rows:" + ",".join(str(index) for index, _ in defects),
                "count of CSV records explicitly classified as bugs/defects",
                "derived_from_records",
            )
            recognized_severities = {"critical", "blocker", "high", "medium", "low", "major", "minor", "p0", "p1", "p2", "p3"}
            severities = [
                (index, (row.get(severity_column) or "").casefold())
                for index, row in defects
            ] if severity_column else []
            if severities and all(value in recognized_severities for _, value in severities):
                critical_rows = [index for index, value in severities if value == "critical"]
                _add_metric_evidence(
                    candidates, "critical_bugs", len(critical_rows), source_file,
                    "rows:" + ",".join(str(index) for index in critical_rows) if critical_rows else "defect rows with explicit non-critical severity",
                    "count of defect rows explicitly marked critical",
                    "derived_from_records",
                )

    for row_index, row in rows:
        for metric in ("team_size", "bug_count", "critical_bugs", "pending_tasks", "technical_debt"):
            if metric in row and row[metric] not in (None, ""):
                _add_metric_evidence(
                    candidates, metric, row[metric], source_file, f"row:{row_index}",
                    f"explicit {metric} CSV column",
                )
    return True, None


def _parse_coverage_report(
    source_file: str,
    data: bytes,
    candidates: dict[str, list[dict[str, Any]]],
) -> tuple[bool, str | None]:
    try:
        if source_file.lower().endswith(".xml"):
            if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
                return False, "Coverage XML with entity declarations is not supported"
            root = ElementTree.fromstring(data)
            raw_value = root.attrib.get("line-rate")
            if raw_value is None:
                return False, "Coverage XML does not contain a line-rate attribute"
            value = float(raw_value) * 100
            location = "document:line-rate"
        else:
            report = json.loads(data.decode("utf-8"))
            raw_value = report.get("totals", {}).get("percent_covered")
            if raw_value is None:
                return False, "Coverage JSON does not contain totals.percent_covered"
            value = float(raw_value)
            location = "document:totals.percent_covered"
    except (UnicodeDecodeError, ValueError, TypeError, ElementTree.ParseError, AttributeError) as error:
        return False, f"Coverage report could not be parsed ({type(error).__name__})"
    _add_metric_evidence(
        candidates, "test_coverage", value, source_file, location,
        "parsed machine-generated coverage report",
    )
    if not candidates["test_coverage"] or candidates["test_coverage"][-1]["source_file"] != source_file:
        return False, "Coverage value is outside the valid 0–100% range"
    return True, None


def _parse_test_report(source_file: str, data: bytes) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
            return None, "Test report with entity declarations is not supported"
        root = ElementTree.fromstring(data)
        values = {}
        for field in ("tests", "failures", "errors", "skipped"):
            try:
                values[field] = int(root.attrib.get(field, "0"))
            except ValueError:
                return None, f"Test report has an invalid {field} count"
        if any(value < 0 for value in values.values()):
            return None, "Test report contains negative counts"
    except (ValueError, ElementTree.ParseError) as error:
        return None, f"Test report could not be parsed ({type(error).__name__})"
    return {
        "file": source_file,
        "status": "REPORTED_NOT_EXECUTED",
        "counts": values,
        "source_location": "document:root attributes",
    }, None


def _parse_pdf(data: bytes, source_file: str) -> tuple[list[tuple[str, str]], str | None]:
    if not data.lstrip().startswith(b"%PDF-"):
        return [], "File extension is PDF but PDF signature is invalid"
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError, PdfStreamError
    except ImportError:
        return [], "PDF text parser unavailable; OCR is not configured"
    try:
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            return [], "Encrypted PDF is not supported"
        if len(reader.pages) > 100:
            return [], "PDF exceeds the 100-page analysis limit"
        pages = [(f"page:{index}", page.extract_text() or "") for index, page in enumerate(reader.pages, start=1)]
        if not any(text.strip() for _, text in pages):
            return [], "PDF contains no extractable text; OCR is unavailable"
        return pages, None
    except (PdfReadError, PdfStreamError, OSError, ValueError, EOFError, KeyError, TypeError) as error:
        return [], f"PDF parsing failed ({type(error).__name__})"


def _parse_docx(
    data: bytes,
    source_file: str,
    limits: ScanLimits,
) -> tuple[list[tuple[str, str]], str | None]:
    try:
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
        from lxml.etree import XMLSyntaxError
    except ImportError:
        return [], "DOCX text parser unavailable"
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return [], "File extension is DOCX but content is not a valid Office archive"
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as document_archive:
            entries = document_archive.infolist()
            if len(entries) > limits.max_archive_entries:
                return [], "DOCX contains too many archive entries"
            total_size = 0
            names = set()
            for info in entries:
                safe_path = _validate_archive_entry(info, limits)
                names.add(safe_path)
                if not info.is_dir():
                    total_size += info.file_size
                    if total_size > limits.max_archive_total_bytes:
                        return [], "DOCX expanded size exceeds the analysis limit"
            if "word/document.xml" not in names or "[Content_Types].xml" not in names:
                return [], "Office archive is not a DOCX document"
        document = Document(io.BytesIO(data))
        content = [(f"paragraph:{index}", paragraph.text) for index, paragraph in enumerate(document.paragraphs, start=1)]
        for table_number, table in enumerate(document.tables, start=1):
            for row_number, row in enumerate(table.rows, start=1):
                content.append((f"table:{table_number}:row:{row_number}", " | ".join(cell.text for cell in row.cells)))
        if not any(text.strip() for _, text in content):
            return [], "DOCX contains no extractable text"
        return content, None
    except (
        OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile,
        PackageNotFoundError, XMLSyntaxError,
    ) as error:
        return [], f"DOCX parsing failed ({type(error).__name__})"


def parse_spreadsheet_rows(
    source_file: str,
    data: bytes,
) -> tuple[list[tuple[str, list[str]]], str | None]:
    extension = _extension(source_file)
    rows: list[tuple[str, list[str]]] = []
    try:
        if extension == ".xlsx":
            if not zipfile.is_zipfile(io.BytesIO(data)):
                return [], "File extension is XLSX but content is not a valid Office archive"
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > ScanLimits().max_archive_entries:
                    return [], "XLSX contains too many archive entries"
                names: set[str] = set()
                total_size = 0
                limits = ScanLimits()
                for entry in entries:
                    name = _validate_archive_entry(entry, limits)
                    if name in names:
                        return [], "XLSX contains duplicate archive paths"
                    names.add(name)
                    if not entry.is_dir():
                        total_size += entry.file_size
                        if total_size > limits.max_archive_total_bytes:
                            return [], "XLSX expanded size exceeds the analysis limit"
                if not {"[Content_Types].xml", "xl/workbook.xml"}.issubset(names):
                    return [], "Office archive is not an XLSX workbook"

            from openpyxl import load_workbook
            from openpyxl.utils.exceptions import InvalidFileException

            try:
                workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            except InvalidFileException as error:
                return [], f"Spreadsheet parsing failed ({type(error).__name__})"
            try:
                if len(workbook.worksheets) > 20:
                    return [], "XLSX contains too many worksheets"
                for worksheet in workbook.worksheets:
                    if (
                        worksheet.max_row is not None
                        and worksheet.max_row > 1000
                    ) or (
                        worksheet.max_column is not None
                        and worksheet.max_column > 100
                    ):
                        return [], "Spreadsheet exceeds the 1,000-row or 100-column analysis limit"
                    column_limit = min(worksheet.max_column or 101, 101)
                    for row_number, cells in enumerate(
                        worksheet.iter_rows(max_row=1001, max_col=column_limit),
                        start=1,
                    ):
                        if row_number > 1000 or len(cells) > 100:
                            return [], "Spreadsheet exceeds the 1,000-row or 100-column analysis limit"
                        values = [
                            "" if cell.value is None else str(cell.value).strip()[:512]
                            for cell in cells
                        ]
                        if any(values):
                            rows.append((f"sheet:{worksheet.title}:row:{row_number}", values))
            finally:
                workbook.close()
        elif extension == ".xls":
            if not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
                return [], "File extension is XLS but the binary Excel signature is invalid"
            import xlrd

            try:
                workbook = xlrd.open_workbook(file_contents=data, on_demand=True)
            except xlrd.biffh.XLRDError as error:
                return [], f"Spreadsheet parsing failed ({type(error).__name__})"
            try:
                if workbook.nsheets > 20:
                    return [], "XLS contains too many worksheets"
                for worksheet in workbook.sheets():
                    if worksheet.nrows > 1000 or worksheet.ncols > 100:
                        return [], "Spreadsheet exceeds the 1,000-row or 100-column analysis limit"
                    for row_number in range(worksheet.nrows):
                        values = [
                            str(worksheet.cell_value(row_number, column)).strip()[:512]
                            for column in range(worksheet.ncols)
                        ]
                        if any(values):
                            rows.append((
                                f"sheet:{worksheet.name}:row:{row_number + 1}",
                                values,
                            ))
            finally:
                workbook.release_resources()
        else:
            return [], "File is not a supported Excel workbook"
    except ImportError:
        parser = "openpyxl" if extension == ".xlsx" else "xlrd"
        return [], f"Excel parser unavailable ({parser})"
    except ScanError as error:
        return [], str(error)
    except (
        EOFError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
    ) as error:
        return [], f"Spreadsheet parsing failed ({type(error).__name__})"
    return rows, None if rows else "Spreadsheet contains no extractable cell values"


def _validate_archive_entry(info: zipfile.ZipInfo, limits: ScanLimits) -> str:
    original = info.filename
    normalized = original.replace("\\", "/")
    parts = normalized.split("/")
    file_type = stat.S_IFMT(info.external_attr >> 16)
    if (
        not normalized
        or normalized.startswith("/")
        or re.match(r"^[A-Za-z]:", normalized)
        or "\x00" in normalized
        or len(normalized) > 512
        or any(not character.isprintable() for character in normalized)
        or any(part == ".." for part in parts)
        or len(parts) > limits.max_archive_depth
    ):
        raise ScanError("ZIP contains an unsafe path or excessive directory nesting")
    if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
        raise ScanError("ZIP contains a symbolic link or unsupported special-file entry")
    if info.flag_bits & 0x1:
        raise ScanError("Encrypted ZIP entries are not supported")
    if info.file_size > limits.max_archive_member_bytes:
        raise ScanError("ZIP entry exceeds the per-file analysis limit", 413)
    if info.file_size and info.file_size / max(info.compress_size, 1) > limits.max_compression_ratio:
        raise ScanError("ZIP entry exceeds the compression-ratio limit", 413)
    return normalized


def _extract_upload_files(
    filename: str,
    data: bytes,
    limits: ScanLimits,
    deadline: float | None = None,
    supported_extensions: set[str] | None = None,
) -> tuple[list[tuple[str, bytes, str]], list[dict[str, str]]]:
    extension = _extension(filename)
    allowed_extensions = supported_extensions or SUPPORTED_UPLOADS
    if extension != ".zip":
        if extension not in allowed_extensions:
            raise ScanError(f"Unsupported file type: {extension or '(no extension)'}")
        if extension == ".docx" and not zipfile.is_zipfile(io.BytesIO(data)):
            raise ScanError("File extension is DOCX but content is not a valid Office archive")
        if extension == ".pdf" and not data.lstrip().startswith(b"%PDF-"):
            raise ScanError("File extension is PDF but PDF signature is invalid")
        if extension in {".xlsx", ".xls"}:
            _, reason = parse_spreadsheet_rows(filename, data)
            if reason and not reason.startswith("Spreadsheet contains no extractable"):
                raise ScanError(reason)
        if extension in {".txt", ".md", ".markdown", ".csv"}:
            try:
                data.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ScanError("Text uploads must use UTF-8 encoding") from error
        return [(filename, data, extension)], []

    extracted: list[tuple[str, bytes, str]] = []
    skipped: list[dict[str, str]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
            entries = archive.infolist()
            if len(entries) > limits.max_archive_entries:
                raise ScanError("ZIP contains too many entries", 413)
            total_size = 0
            safe_entries: list[tuple[zipfile.ZipInfo, str]] = []
            for index, info in enumerate(entries, start=1):
                if index % 128 == 0 and deadline is not None and time.monotonic() > deadline:
                    raise ScanError("Project scan exceeded the configured analysis time limit", 413)
                safe_path = _validate_archive_entry(info, limits)
                if info.is_dir():
                    continue
                total_size += info.file_size
                if total_size > limits.max_archive_total_bytes:
                    raise ScanError("ZIP uncompressed size exceeds the analysis limit", 413)
                safe_entries.append((info, safe_path))
            for info, safe_path in safe_entries:
                if deadline is not None and time.monotonic() > deadline:
                    raise ScanError("Project scan exceeded the configured analysis time limit", 413)
                extension = _extension(safe_path)
                try:
                    content = archive.read(info)
                except (OSError, RuntimeError, zipfile.BadZipFile) as error:
                    raise ScanError("ZIP contains a malformed or unreadable entry") from error
                if len(content) != info.file_size:
                    raise ScanError("ZIP entry size does not match its directory record")
                if (
                    extension not in TEXT_ANALYSIS_EXTENSIONS
                    and extension not in allowed_extensions - {".zip"}
                    and not (extension == ".xml" and PurePosixPath(safe_path).name.casefold() == "coverage.xml")
                    and not (
                        extension == ".xml"
                        and PurePosixPath(safe_path).name.casefold() in {"junit.xml", "test-results.xml"}
                    )
                ):
                    skipped.append({"file": safe_path, "reason": "unsupported file type"})
                    continue
                extracted.append((safe_path, content, extension))
    except ScanError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError) as error:
        raise ScanError("Malformed or unsupported ZIP archive") from error
    return extracted, skipped


def _metric_results(candidates: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for name in ("team_size", "bug_count", "critical_bugs", "pending_tasks", "test_coverage", "technical_debt"):
        evidence = candidates[name]
        distinct = {str(item["value"]).casefold() for item in evidence}
        conflict = len(distinct) > 1
        metrics[name] = {
            "value": None if conflict or not evidence else evidence[0]["value"],
            "status": "conflicting_evidence" if conflict else "evidence_found" if evidence else "unknown",
            "evidence": evidence,
        }
    return metrics


def _parse_dependency_manifest(filename: str, data: bytes) -> dict[str, Any] | None:
    basename = PurePosixPath(filename).name.casefold()
    dependencies: set[str] = set()
    kind: str | None = None
    try:
        if basename == "requirements.txt":
            kind = "pip_requirements"
            text = data.decode("utf-8-sig")
            for line in text.splitlines():
                match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)\s*(?:[<>=!~;\[]|$)", line)
                if match and not line.lstrip().startswith("#"):
                    dependencies.add(match.group(1).lower())
        elif basename == "package.json":
            kind = "npm_package_json"
            document = json.loads(data.decode("utf-8"))
            for field in ("dependencies", "devDependencies", "optionalDependencies"):
                value = document.get(field, {})
                if isinstance(value, dict):
                    dependencies.update(str(name)[:120] for name in value)
        elif basename == "pyproject.toml":
            kind = "python_pyproject"
            document = tomllib.loads(data.decode("utf-8"))
            project = document.get("project", {})
            for requirement in project.get("dependencies", []):
                match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", requirement)
                if match:
                    dependencies.add(match.group(1).lower())
        else:
            return None
    except (UnicodeDecodeError, json.JSONDecodeError, tomllib.TOMLDecodeError, AttributeError, TypeError):
        return {"file": filename, "kind": kind or "unknown", "status": "malformed", "dependency_count": None}
    return {
        "file": filename,
        "kind": kind,
        "status": "parsed",
        "dependency_count": len(dependencies),
        "dependencies": sorted(dependencies),
    }


def scan_uploads(
    uploads: list[tuple[str, bytes]],
    limits: ScanLimits | None = None,
) -> dict[str, Any]:
    """Inspect supplied data without extracting to disk or executing project files."""
    limits = limits or ScanLimits.from_environment()
    deadline = time.monotonic() + limits.max_analysis_seconds
    if not uploads:
        raise ScanError("Upload at least one supported project file")
    if len(uploads) > limits.max_files:
        raise ScanError(f"Upload no more than {limits.max_files} files", 413)

    safe_uploads: list[tuple[str, bytes]] = []
    total_upload_size = 0
    for original_name, data in uploads:
        if not isinstance(data, bytes):
            raise ScanError("Uploaded file content is invalid")
        filename = safe_filename(original_name)
        total_upload_size += len(data)
        if len(data) > limits.max_file_bytes:
            raise ScanError(f"File {filename} exceeds the per-file upload limit", 413)
        if total_upload_size > limits.max_upload_bytes:
            raise ScanError("Combined upload size exceeds the upload limit", 413)
        safe_uploads.append((filename, data))

    findings: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    candidates: dict[str, list[dict[str, Any]]] = {name: [] for name in (
        "team_size", "bug_count", "critical_bugs", "pending_tasks", "test_coverage", "technical_debt"
    )}
    analyzed: list[str] = []
    languages: set[str] = set()
    dependency_manifests: list[dict[str, Any]] = []
    test_reports: list[dict[str, Any]] = []
    documented_facts: list[dict[str, Any]] = []
    detected_test_files: list[str] = []
    detected_test_frameworks: set[str] = set()
    project_files: list[tuple[str, bytes, str]] = []
    uploaded_names: list[str] = []

    for filename, data in safe_uploads:
        if time.monotonic() > deadline:
            raise ScanError("Project scan exceeded the configured analysis time limit", 413)
        uploaded_names.append(filename)
        files, archive_skipped = _extract_upload_files(filename, data, limits, deadline)
        project_files.extend(files)
        skipped.extend(archive_skipped)

    if len(project_files) > limits.max_archive_entries + limits.max_files:
        raise ScanError("Combined upload contains too many files to analyze", 413)

    for filename, data, extension in project_files:
        if time.monotonic() > deadline:
            raise ScanError("Project scan exceeded the configured analysis time limit", 413)
        if extension in TEXT_PROJECT_EXTENSIONS:
            languages.add(TEXT_PROJECT_EXTENSIONS[extension])
        basename = PurePosixPath(filename).name.casefold()
        if (
            "test" in filename.casefold().split("/")
            or basename.startswith(("test_", "test."))
        ):
            detected_test_files.append(filename)

        manifest = _parse_dependency_manifest(filename, data)
        if manifest is not None:
            dependency_manifests.append(manifest)
            if manifest.get("status") == "malformed":
                skipped.append({"file": filename, "reason": "dependency manifest could not be parsed"})
            continue

        if extension in {".xlsx", ".xls"}:
            spreadsheet_rows, reason = parse_spreadsheet_rows(filename, data)
            if reason:
                skipped.append({"file": filename, "reason": reason})
            else:
                sheet_headers: dict[str, list[str]] = {}
                for location, cells in spreadsheet_rows:
                    sheet_name, _, row_number = location.partition(":row:")
                    if row_number == "1":
                        sheet_headers[sheet_name] = cells
                        if len(cells) == 2 and any(
                            pattern.match(f"{cells[0]}: {cells[1]}")
                            for pattern in _EXPLICIT_METRIC_PATTERNS.values()
                        ):
                            _scan_text(
                                f"{cells[0]}: {cells[1]}",
                                filename,
                                findings,
                                candidates,
                                documented_facts,
                                location_prefix=location,
                                deadline=deadline,
                                extract_document_facts=True,
                            )
                        continue
                    headers = sheet_headers.get(sheet_name, [])
                    labeled_cells = [
                        f"{header.replace('_', ' ')}: {value}"
                        for header, value in zip(headers, cells)
                        if header.strip() and value.strip()
                    ]
                    explicit_pair = (
                        f"{cells[0]}: {cells[1]}"
                        if len(cells) == 2
                        and any(pattern.match(f"{cells[0]}: {cells[1]}") for pattern in _EXPLICIT_METRIC_PATTERNS.values())
                        else ""
                    )
                    _scan_text(
                        explicit_pair or "\n".join(labeled_cells) or " | ".join(cells),
                        filename,
                        findings,
                        candidates,
                        documented_facts,
                        location_prefix=location,
                        deadline=deadline,
                        extract_document_facts=True,
                    )
                analyzed.append(filename)
            continue

        if extension == ".csv":
            success, reason = _parse_csv(data, filename, findings, candidates, deadline)
            if success:
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": reason or "CSV parsing failed"})
            continue

        if extension in {".pdf", ".docx"}:
            parsed, reason = _parse_pdf(data, filename) if extension == ".pdf" else _parse_docx(data, filename, limits)
            if reason:
                skipped.append({"file": filename, "reason": reason})
                continue
            for location, text in parsed:
                _scan_text(
                    text, filename, findings, candidates,
                    documented_facts,
                    location_prefix=location, deadline=deadline,
                    extract_document_facts=True,
                )
            analyzed.append(filename)
            continue

        if PurePosixPath(filename).name.casefold() in {"coverage.xml", "coverage.json"}:
            success, reason = _parse_coverage_report(filename, data, candidates)
            if success:
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": reason or "coverage report could not be parsed"})
            continue

        if PurePosixPath(filename).name.casefold() in {"junit.xml", "test-results.xml"}:
            test_report, reason = _parse_test_report(filename, data)
            if test_report:
                test_reports.append(test_report)
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": reason or "test report could not be parsed"})
            continue

        if extension in {".txt", ".md", ".markdown"} | TEXT_ANALYSIS_EXTENSIONS:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                skipped.append({"file": filename, "reason": "file is not valid UTF-8 text"})
                continue
            _scan_text(
                text, filename, findings, candidates, documented_facts,
                deadline=deadline,
                extract_metrics=extension in {".txt", ".md", ".markdown"},
                extract_document_facts=extension in {".txt", ".md", ".markdown"},
            )
            if basename.startswith(("test_", "test.")) or "test" in filename.casefold().split("/"):
                if re.search(r"\b(?:import\s+pytest|from\s+pytest\s+import)\b", text):
                    detected_test_frameworks.add("pytest")
                if re.search(r"\b(?:import\s+unittest|from\s+unittest\s+import)\b", text):
                    detected_test_frameworks.add("unittest")
            analyzed.append(filename)
            continue

        skipped.append({"file": filename, "reason": "unsupported file type"})

    deduplicated: dict[str, dict[str, Any]] = {}
    for finding in findings:
        deduplicated.setdefault(finding["finding_id"], finding)
    findings = list(deduplicated.values())
    if time.monotonic() > deadline:
        raise ScanError("Project scan exceeded the configured analysis time limit", 413)

    frameworks: set[str] = set()
    dependency_names = {
        dependency
        for manifest in dependency_manifests
        for dependency in manifest.get("dependencies", [])
    }
    if "pytest" in dependency_names:
        detected_test_frameworks.add("pytest")
    for package, framework in {
        "fastapi": "FastAPI", "django": "Django", "flask": "Flask",
        "react": "React", "next": "Next.js", "express": "Express",
        "pytest": "pytest",
    }.items():
        if package in dependency_names:
            frameworks.add(framework)

    metrics = _metric_results(candidates)
    limitations = [
        "This static evidence scan does not execute source code, tests, installers, or build commands.",
        "No dependency vulnerability database or dedicated static-analysis tool is configured; dependency safety is not established.",
        "Findings are preliminary and require human verification; an empty findings list does not mean the project is secure or defect-free.",
        "Uploaded bytes and extracted text are not persisted by the scanner; audit history is not created.",
        "The analysis time budget is checked between operations but cannot interrupt an individual third-party parser call.",
        "At most 500 literal pattern findings are returned.",
    ]
    if any(item["reason"].startswith("PDF") or "OCR" in item["reason"] for item in skipped):
        limitations.append("Scanned-image OCR is not configured; non-extractable PDF pages may contain unanalyzed evidence.")
    parser_versions: dict[str, str] = {}
    for package in ("pypdf", "python-docx", "openpyxl", "xlrd"):
        try:
            parser_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "report_type": "PROJECT_SCAN",
        "schema_version": "1.0",
        "scan_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "demo": False,
        "project_type": sorted(frameworks) or (["Software project"] if languages else ["Unknown"]),
        "languages": sorted(languages),
        "project_structure": {
            "file_count": len(project_files),
            "source_file_count": sum(
                _extension(name) in TEXT_PROJECT_EXTENSIONS
                for name, _, _ in project_files
            ),
            "has_source_code": any(_extension(name) in TEXT_PROJECT_EXTENSIONS for name, _, _ in project_files),
            "has_tests": any(
                "test" in name.casefold().split("/")
                or PurePosixPath(name).name.casefold().startswith(("test_", "test."))
                for name, _, _ in project_files
            ),
            "has_documentation": any(_extension(name) in {".md", ".markdown", ".txt", ".pdf", ".docx"} for name, _, _ in project_files),
            "has_dependency_manifest": bool(dependency_manifests),
            "top_level_paths": sorted({name.split("/")[0] for name, _, _ in project_files})[:100],
        },
        "tests": {
            "files_detected": sorted(set(detected_test_files)),
            "frameworks_detected": sorted(detected_test_frameworks),
            "test_configuration_files": sorted(
                name for name, _, _ in project_files
                if PurePosixPath(name).name.casefold() in {"pytest.ini", "tox.ini", "noxfile.py", ".coveragerc"}
            ),
            "execution_status": "NOT_RUN",
        },
        "uploaded_filenames": uploaded_names,
        "supported_upload_types": sorted(SUPPORTED_UPLOADS),
        "files_analyzed": sorted(set(analyzed)),
        "files_skipped": skipped,
        "manifests": dependency_manifests,
        "test_reports": test_reports,
        "scanner_tools": {
            "built_in_scanner": "CrediLens Project Scanner 1.0",
            "document_parser_versions": parser_versions,
            "dependency_vulnerability_scanner": None,
            "static_analysis_tool": None,
        },
        "dependency_vulnerability_analysis": {
            "status": "UNAVAILABLE",
            "reason": "No vulnerability scanner and trusted vulnerability database are configured.",
        },
        "static_analysis": {
            "status": "NOT_CONFIGURED",
            "tools": [],
            "todo_detection": "local literal search",
            "secret_detection": "limited local patterns; not a verified secret scanner",
        },
        "metrics": metrics,
        "documented_facts": documented_facts,
        "findings": findings,
        "severity_criteria": {
            "LOW": "An explicit TODO/FIXME/XXX marker; informational and not a confirmed defect.",
            "MEDIUM": "A limited credential-like pattern; unverified, with matched secret values omitted.",
            "HIGH": "Not assigned; no configured analyzer can substantiate this level.",
            "CRITICAL": "Not assigned; no configured analyzer can substantiate this level.",
        },
        "analysis_limitations": limitations,
        "analysis_budget_seconds": limits.max_analysis_seconds,
        "human_review_recommended": True,
        "disclaimer": (
            "Automated evidence extraction is preliminary and must be verified. "
            "This report does not establish software security, quality, compliance, or readiness."
        ),
    }
