from __future__ import annotations

import csv
import io
import math
import re
import time
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

from src.crediens_ai.project_scanner.scanner import (
    ScanError,
    ScanLimits,
    _extract_upload_files,
    _parse_docx,
    _parse_pdf,
    parse_spreadsheet_rows,
    safe_filename,
)


_CYBER_EXTENSIONS = {
    ".zip", ".pdf", ".docx", ".txt", ".log", ".csv", ".xlsx", ".xls",
}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
_FIELD_ALIASES = {
    "failed_logins": {
        "failed_logins", "failed_login_count", "failed_login_attempts",
        "failed_sign_in_attempts", "unsuccessful_logins",
    },
    "vulnerabilities": {
        "vulnerabilities", "vulnerability_count", "open_vulnerabilities",
        "open_vulnerability_count", "vuln_count",
    },
    "critical_vulnerabilities": {
        "critical_vulnerabilities", "critical_vulnerability_count",
        "critical_vuln_count",
    },
    "patch_age": {"patch_age", "patch_age_days", "days_since_last_patch"},
    "mfa_coverage": {"mfa_coverage", "mfa_coverage_percent", "mfa_coverage_percentage"},
}
_LABEL_PATTERNS = {
    "failed_logins": re.compile(
        r"^\s*(?:failed[_ ](?:login|logon|sign[ -]?in)(?:[_ ](?:attempts?|count))?"
        r"|unsuccessful[_ ]logins?)\s*[:=]\s*(\d{1,9})\b",
        re.IGNORECASE,
    ),
    "vulnerabilities": re.compile(
        r"^\s*(?:(?:open|reported)[_ ])?(?:vulnerabilities?|vulns?)"
        r"(?:[_ ](?:count|total))?\s*[:=]\s*(\d{1,9})\b",
        re.IGNORECASE,
    ),
    "critical_vulnerabilities": re.compile(
        r"^\s*critical[_ ](?:vulnerabilities?|vulns?)"
        r"(?:[_ ](?:count|total))?\s*[:=]\s*(\d{1,9})\b",
        re.IGNORECASE,
    ),
    "patch_age": re.compile(
        r"^\s*(?:patch[_ ]age(?:[_ ]days)?|days[_ ]since[_ ]last[_ ]patch)"
        r"\s*[:=]\s*(\d{1,6})\b",
        re.IGNORECASE,
    ),
    "mfa_coverage": re.compile(
        r"^\s*(?:mfa|multi[_ -]?factor[_ ]authentication)[_ ]coverage"
        r"(?:[_ ](?:percent|percentage))?\s*[:=]\s*(\d{1,3}(?:\.\d+)?)\s*(?:%|\b)",
        re.IGNORECASE,
    ),
}
_FAILED_LOGIN_EVENT = re.compile(
    r"\b(?:failed|failure|unsuccessful|denied)\s+(?:user\s+)?"
    r"(?:login|logon|sign[- ]?in)\b",
    re.IGNORECASE,
)
_VULNERABILITY_ID_COLUMNS = {"cve", "cve_id", "vulnerability_id", "finding_id"}
_SEVERITY_COLUMNS = {"severity", "risk", "risk_level", "priority"}


def _normalize_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().casefold()).strip("_")


def _add_evidence(
    evidence: dict[str, list[dict[str, Any]]],
    metric: str,
    raw_value: Any,
    source_file: str,
    source_location: str,
    extraction_method: str,
) -> None:
    try:
        numeric_value = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return
    if not math.isfinite(numeric_value) or numeric_value < 0:
        return
    if metric != "mfa_coverage" and not numeric_value.is_integer():
        return
    if metric == "mfa_coverage" and numeric_value > 100:
        return
    value: int | float = (
        numeric_value if metric == "mfa_coverage" else int(numeric_value)
    )
    if len(evidence[metric]) >= 1000:
        raise ScanError("Too many security evidence records for a single field", 413)
    evidence[metric].append({
        "value": value,
        "source_file": source_file,
        "source_location": source_location,
        "extraction_method": extraction_method,
        "evidence_type": "directly_documented",
        "validation_status": "review_required",
    })


def _read_csv_rows(data: bytes) -> tuple[list[tuple[int, list[str]]], str | None]:
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        rows: list[tuple[int, list[str]]] = []
        for row_number, row in enumerate(reader, start=1):
            if row_number > 1001:
                return [], "CSV exceeds the 1,000-row analysis limit"
            if len(row) > 100:
                return [], "CSV exceeds the 100-column analysis limit"
            rows.append((row_number, [cell.strip()[:512] for cell in row]))
    except (UnicodeDecodeError, csv.Error) as error:
        return [], f"CSV could not be parsed ({type(error).__name__})"
    if len(rows) < 2:
        return [], "CSV needs a header and at least one data row"
    return rows, None


def _scan_table(
    filename: str,
    rows: list[tuple[str, list[str]]],
    evidence: dict[str, list[dict[str, Any]]],
) -> bool:
    if len(rows) < 2:
        return False
    headers = [_normalize_header(cell) for cell in rows[0][1]]
    field_columns = {
        field: [index for index, header in enumerate(headers) if header in aliases]
        for field, aliases in _FIELD_ALIASES.items()
    }
    vulnerability_columns = [
        index for index, header in enumerate(headers)
        if header in _VULNERABILITY_ID_COLUMNS
    ]
    severity_columns = [
        index for index, header in enumerate(headers)
        if header in _SEVERITY_COLUMNS
    ]
    event_columns = [
        index for index, header in enumerate(headers)
        if header in {"event", "event_type", "activity", "action", "message"}
    ]
    outcome_columns = [
        index for index, header in enumerate(headers)
        if header in {"status", "outcome", "result", "event_status"}
    ]
    analyzed = False

    def cell(row: list[str], index: int) -> str:
        return row[index].strip() if index < len(row) else ""

    for metric, columns in field_columns.items():
        for column in columns:
            for location, row in rows[1:]:
                raw = cell(row, column).rstrip("%")
                if raw:
                    _add_evidence(
                        evidence,
                        metric,
                        raw,
                        filename,
                        location,
                        f"explicit {headers[column]} column in a supplied table",
                    )
                    analyzed = True

    if vulnerability_columns:
        identifiers = [
            (location, row)
            for location, row in rows[1:]
            if any(cell(row, column) for column in vulnerability_columns)
        ]
        if identifiers:
            _add_evidence(
                evidence,
                "vulnerabilities",
                len(identifiers),
                filename,
                f"rows:{','.join(location for location, _ in identifiers[:100])}",
                "count of non-empty CVE/finding ID records; statuses are not independently verified",
            )
            analyzed = True
            if severity_columns:
                critical = [
                    (location, row)
                    for location, row in identifiers
                    if any(cell(row, column).casefold() == "critical" for column in severity_columns)
                ]
                _add_evidence(
                    evidence,
                    "critical_vulnerabilities",
                    len(critical),
                    filename,
                    "severity column; " + (
                        "rows:" + ",".join(location for location, _ in critical[:100])
                        if critical else "no rows explicitly marked Critical"
                    ),
                    "count of vulnerability records explicitly marked Critical",
                )
                analyzed = True

    if event_columns and outcome_columns:
        login_rows = [
            (location, row)
            for location, row in rows[1:]
            if any(
                re.search(r"\b(?:login|logon|sign[- ]?in)\b", cell(row, column), re.IGNORECASE)
                for column in event_columns
            )
        ]
        failed_rows = [
            (location, row)
            for location, row in login_rows
            if any(
                cell(row, column).casefold() in {
                    "failed", "failure", "unsuccessful", "denied", "invalid",
                }
                for column in outcome_columns
            )
        ]
        if login_rows:
            _add_evidence(
                evidence,
                "failed_logins",
                len(failed_rows),
                filename,
                "rows:" + ",".join(location for location, _ in failed_rows[:100])
                if failed_rows else "0 failed events among rows with explicit login outcomes",
                "count of login rows whose outcome is explicitly marked failed",
            )
            analyzed = True
    return analyzed


def _scan_text_document(
    filename: str,
    pages: list[tuple[str, str]],
    evidence: dict[str, list[dict[str, Any]]],
    *,
    count_log_events: bool,
) -> bool:
    analyzed = False
    for location, text in pages:
        failed_event_locations: list[int] = []
        for line_number, line in enumerate(io.StringIO(text), start=1):
            source_location = f"{location}:{line_number}"
            for metric, pattern in _LABEL_PATTERNS.items():
                match = pattern.search(line)
                if match:
                    _add_evidence(
                        evidence,
                        metric,
                        match.group(1),
                        filename,
                        source_location,
                        "explicitly labelled value in supplied security evidence",
                    )
                    analyzed = True
            if count_log_events and _FAILED_LOGIN_EVENT.search(line):
                failed_event_locations.append(line_number)
        if count_log_events and failed_event_locations:
            _add_evidence(
                evidence,
                "failed_logins",
                len(failed_event_locations),
                filename,
                f"{location}:" + ",".join(str(number) for number in failed_event_locations[:100]),
                "count of log lines explicitly describing a failed login event",
            )
            analyzed = True
    return analyzed


def _metric_results(
    evidence: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for name in (
        "failed_logins",
        "vulnerabilities",
        "critical_vulnerabilities",
        "patch_age",
        "mfa_coverage",
    ):
        records = evidence[name]
        distinct = {str(record["value"]).casefold() for record in records}
        conflict = len(distinct) > 1
        metrics[name] = {
            "value": None if conflict or not records else records[0]["value"],
            "status": "conflicting_evidence" if conflict else "evidence_found" if records else "unknown",
            "evidence": records,
        }
    return metrics


def scan_cyber_uploads(
    uploads: list[tuple[str, bytes]],
    limits: ScanLimits | None = None,
) -> dict[str, Any]:
    """Extract bounded, explicitly supported cyber evidence without scoring it."""
    limits = limits or ScanLimits()
    if not uploads:
        raise ScanError("Upload at least one security report, log, CSV/Excel file, or ZIP archive.")
    if len(uploads) > limits.max_files:
        raise ScanError(f"Upload no more than {limits.max_files} files.", 413)
    total_size = 0
    safe_uploads: list[tuple[str, bytes]] = []
    for original_name, data in uploads:
        filename = safe_filename(original_name)
        if not data:
            raise ScanError(f"{filename}: empty files are not supported.")
        if len(data) > limits.max_file_bytes:
            raise ScanError(f"{filename}: file exceeds the per-file upload limit.", 413)
        total_size += len(data)
        if total_size > limits.max_upload_bytes:
            raise ScanError("Combined uploads exceed the configured upload limit.", 413)
        safe_uploads.append((filename, data))

    deadline = time.monotonic() + limits.max_analysis_seconds
    evidence: dict[str, list[dict[str, Any]]] = {
        name: [] for name in (
            "failed_logins",
            "vulnerabilities",
            "critical_vulnerabilities",
            "patch_age",
            "mfa_coverage",
        )
    }
    analyzed: list[str] = []
    skipped: list[dict[str, str]] = []
    extracted_files: list[tuple[str, bytes, str]] = []

    for filename, data in safe_uploads:
        if time.monotonic() > deadline:
            raise ScanError("Cyber evidence analysis exceeded the configured time limit.", 413)
        extension = PurePosixPath(filename).suffix.casefold()
        if extension in _IMAGE_EXTENSIONS:
            skipped.append({"file": filename, "reason": "Image accepted but OCR is not configured"})
            continue
        files, archive_skipped = _extract_upload_files(
            filename,
            data,
            limits,
            deadline,
            supported_extensions=_CYBER_EXTENSIONS - {".zip"},
        )
        extracted_files.extend(files)
        skipped.extend(archive_skipped)

    for filename, data, extension in extracted_files:
        if time.monotonic() > deadline:
            raise ScanError("Cyber evidence analysis exceeded the configured time limit.", 413)
        if extension == ".csv":
            rows, reason = _read_csv_rows(data)
            if reason:
                skipped.append({"file": filename, "reason": reason})
            elif _scan_table(
                filename,
                [(f"row:{number}", row) for number, row in rows],
                evidence,
            ):
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": "No recognized security columns were found"})
        elif extension in {".xlsx", ".xls"}:
            rows, reason = parse_spreadsheet_rows(filename, data)
            if reason:
                skipped.append({"file": filename, "reason": reason})
            elif _scan_table(filename, rows, evidence):
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": "No recognized security columns were found"})
        elif extension in {".pdf", ".docx"}:
            pages, reason = (
                _parse_pdf(data, filename)
                if extension == ".pdf"
                else _parse_docx(data, filename, limits)
            )
            if reason:
                skipped.append({"file": filename, "reason": reason})
            elif _scan_text_document(filename, pages, evidence, count_log_events=False):
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": "No explicitly labelled cyber metrics were found"})
        elif extension in {".txt", ".log"}:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                skipped.append({"file": filename, "reason": "Text upload is not valid UTF-8"})
                continue
            if _scan_text_document(
                filename,
                [("line", text)],
                evidence,
                count_log_events=extension == ".log" or "log" in filename.casefold(),
            ):
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": "No explicitly labelled cyber metrics or login events were found"})

    if time.monotonic() > deadline:
        raise ScanError("Cyber evidence analysis exceeded the configured time limit.", 413)
    metrics = _metric_results(evidence)
    missing = [name for name, result in metrics.items() if result["value"] is None]
    return {
        "report_type": "CYBER_EVIDENCE_REVIEW",
        "schema_version": "1.0",
        "scan_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "analysis_status": "EXTRACTED_NOT_ASSESSED",
        "uploaded_filenames": [filename for filename, _ in safe_uploads],
        "files_analyzed": sorted(set(analyzed)),
        "files_skipped": skipped,
        "metrics": metrics,
        "missing_information": missing,
        "human_review_required": True,
        "analysis_limitations": [
            "Only recognized, explicitly labelled values and clearly structured event or vulnerability tables are extracted.",
            "Unknown or conflicting values remain blank; extracted values require user verification.",
            "This is not a vulnerability scanner, threat detector, incident response service, or security certification.",
            "An upload scan cannot establish that a system or project is secure.",
            "Image OCR is unavailable; accepted images are not analyzed.",
            "Uploads and extracted contents are not persisted by this endpoint.",
        ],
        "disclaimer": (
            "This report contains preliminary evidence extraction only. It does not establish "
            "that the organization, software, or infrastructure is secure."
        ),
    }
