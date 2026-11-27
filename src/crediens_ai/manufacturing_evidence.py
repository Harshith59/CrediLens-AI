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

from src.crediens_ai.file_uploads import validate_service_uploads
from src.crediens_ai.project_scanner import ScanError
from src.crediens_ai.project_scanner.scanner import (
    ScanLimits,
    _parse_docx,
    _parse_pdf,
    parse_spreadsheet_rows,
)


_METRIC_ALIASES = {
    "EQUIPMENT": {
        "machine_age": {
            "machine_age", "machine_age_years", "equipment_age", "equipment_age_years",
            "asset_age_years", "age_years",
        },
        "vibration": {
            "vibration", "vibration_level", "vibration_reading", "vibration_mm_s",
            "vibration_velocity",
        },
        "temperature": {
            "temperature", "temperature_c", "machine_temperature",
            "operating_temperature", "equipment_temperature",
        },
        "maintenance_history": {
            "maintenance_history", "maintenance_status", "maintenance_schedule_status",
        },
        "operating_hours": {
            "operating_hours", "total_operating_hours", "machine_operating_hours",
            "hours_operated",
        },
    },
    "SUPPLY_CHAIN": {
        "supplier_reliability": {
            "supplier_reliability", "supplier_reliability_percent",
            "supplier_reliability_percentage",
        },
        "delivery_delay": {
            "delivery_delay", "delivery_delay_days", "average_delivery_delay_days",
            "avg_delivery_delay_days",
        },
        "inventory_level": {
            "inventory_level", "inventory_level_percent", "inventory_level_percentage",
        },
        "supplier_concentration": {
            "supplier_concentration", "supplier_concentration_percent",
            "supplier_concentration_percentage",
        },
    },
}
_MAINTENANCE_VALUES = {
    "current": "Current",
    "up to date": "Current",
    "up-to-date": "Current",
    "on schedule": "Current",
    "late": "Late",
    "behind schedule": "Late",
    "overdue": "Overdue",
}
_NUMERIC_FIELDS = {
    "machine_age", "vibration", "temperature", "operating_hours",
    "supplier_reliability", "delivery_delay", "inventory_level",
    "supplier_concentration",
}
_VALUE_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?:\s*(?:%|years?|yrs?|hours?|hrs?|days?|d|°?\s*[CF]|mm/s))?\s*$",
    re.IGNORECASE,
)


def _normalize_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().casefold()).strip("_")


def _parse_value(metric: str, raw_value: Any) -> int | float | str | None:
    value = str(raw_value).strip()
    if metric == "maintenance_history":
        normalized = re.sub(r"\s+", " ", value.casefold())
        return _MAINTENANCE_VALUES.get(normalized)
    if metric not in _NUMERIC_FIELDS:
        return None
    match = _VALUE_PATTERN.fullmatch(value)
    if not match:
        return None
    try:
        number = float(match.group(1))
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    if metric in {"supplier_reliability", "inventory_level", "supplier_concentration"} and number > 100:
        return None
    return int(number) if number.is_integer() else number


def _record_evidence(
    metrics: dict[str, list[dict[str, Any]]],
    metric: str,
    raw_value: Any,
    filename: str,
    location: str,
    method: str,
) -> None:
    value = _parse_value(metric, raw_value)
    if value is None:
        return
    if len(metrics[metric]) >= 1000:
        raise ScanError("Too many manufacturing evidence records for a single field.", 413)
    metrics[metric].append({
        "value": value,
        "source_file": filename,
        "source_location": location,
        "extraction_method": method,
        "evidence_type": "source_documented",
        "validation_status": "review_required",
    })


def _extract_text(
    filename: str,
    sections: list[tuple[str, str]],
    aliases: dict[str, set[str]],
    metrics: dict[str, list[dict[str, Any]]],
    deadline: float,
) -> bool:
    reverse_aliases = {
        alias: metric for metric, names in aliases.items() for alias in names
    }
    found = False
    for section, text in sections:
        for line_number, line in enumerate(io.StringIO(text), start=1):
            if line_number > 100_000:
                raise ScanError("Document exceeds the text-line analysis limit.", 413)
            if line_number % 128 == 0 and time.monotonic() > deadline:
                raise ScanError("Manufacturing evidence analysis exceeded the configured time limit.", 413)
            label, separator, raw_value = line.partition(":")
            if not separator:
                label, separator, raw_value = line.partition("=")
            if not separator:
                continue
            metric = reverse_aliases.get(_normalize_header(label))
            if metric is None:
                continue
            previous_count = len(metrics[metric])
            _record_evidence(
                metrics,
                metric,
                raw_value,
                filename,
                f"{section}:{line_number}",
                "explicitly labelled value in supplied document",
            )
            found = found or len(metrics[metric]) > previous_count
    return found


def _extract_table(
    filename: str,
    rows: list[tuple[str, list[str]]],
    aliases: dict[str, set[str]],
    metrics: dict[str, list[dict[str, Any]]],
    deadline: float,
) -> bool:
    if len(rows) < 2:
        return False
    headers = [_normalize_header(value) for value in rows[0][1]]
    field_columns = {
        metric: [index for index, header in enumerate(headers) if header in names]
        for metric, names in aliases.items()
    }
    reverse_aliases = {
        alias: metric for metric, names in aliases.items() for alias in names
    }
    label_column = next(
        (index for index, header in enumerate(headers) if header in {"metric", "name", "field"}),
        None,
    )
    value_column = next(
        (index for index, header in enumerate(headers) if header in {"value", "reading", "measurement"}),
        None,
    )
    found = False
    for metric, columns in field_columns.items():
        for column in columns:
            for index, (location, row) in enumerate(rows[1:], start=1):
                if index % 128 == 0 and time.monotonic() > deadline:
                    raise ScanError("Manufacturing evidence analysis exceeded the configured time limit.", 413)
                if column >= len(row) or not row[column].strip():
                    continue
                previous_count = len(metrics[metric])
                _record_evidence(
                    metrics,
                    metric,
                    row[column],
                    filename,
                    location,
                    f"explicit {headers[column]} column in supplied records",
                )
                found = found or len(metrics[metric]) > previous_count
    if label_column is not None and value_column is not None:
        for index, (location, row) in enumerate(rows[1:], start=1):
            if index % 128 == 0 and time.monotonic() > deadline:
                raise ScanError("Manufacturing evidence analysis exceeded the configured time limit.", 413)
            if label_column >= len(row) or value_column >= len(row):
                continue
            metric = reverse_aliases.get(_normalize_header(row[label_column]))
            if metric is None or not row[value_column].strip():
                continue
            previous_count = len(metrics[metric])
            _record_evidence(
                metrics,
                metric,
                row[value_column],
                filename,
                location,
                "explicit metric/value record in supplied table",
            )
            found = found or len(metrics[metric]) > previous_count
    return found


def _read_csv(data: bytes, filename: str) -> tuple[list[tuple[str, list[str]]], str | None]:
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        rows: list[tuple[str, list[str]]] = []
        for row_number, row in enumerate(reader, start=1):
            if row_number > 1001:
                return [], "CSV exceeds the 1,000-row analysis limit."
            if len(row) > 100:
                return [], "CSV exceeds the 100-column analysis limit."
            rows.append((f"row:{row_number}", [cell.strip()[:512] for cell in row]))
    except (UnicodeDecodeError, csv.Error) as error:
        return [], f"CSV could not be parsed ({type(error).__name__})."
    return rows, None if len(rows) >= 2 else "CSV needs a header and at least one data row."


def _result_metrics(
    evidence: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, records in evidence.items():
        distinct = {str(record["value"]).casefold() for record in records}
        conflict = len(distinct) > 1
        result[name] = {
            "value": None if conflict or not records else records[0]["value"],
            "status": (
                "conflicting_evidence" if conflict
                else "evidence_found" if records
                else "unknown"
            ),
            "evidence": records,
        }
    return result


def analyze_manufacturing_uploads(
    risk_type: str,
    uploads: list[tuple[str, bytes]],
) -> dict[str, Any]:
    service = risk_type.upper()
    if service not in _METRIC_ALIASES:
        raise ScanError("Choose Equipment Risk or Supply Chain Risk for manufacturing uploads.")
    if not uploads:
        raise ScanError("Upload at least one supported manufacturing record.")

    policy = validate_service_uploads("MANUFACTURING", service, uploads)
    limits = ScanLimits(
        max_upload_bytes=8 * 1024 * 1024,
        max_file_bytes=4 * 1024 * 1024,
        max_analysis_seconds=8,
    )
    deadline = time.monotonic() + limits.max_analysis_seconds
    aliases = _METRIC_ALIASES[service]
    metrics: dict[str, list[dict[str, Any]]] = {name: [] for name in aliases}
    analyzed: list[str] = []
    skipped: list[dict[str, str]] = []

    for original_name, data in uploads:
        if time.monotonic() > deadline:
            raise ScanError("Manufacturing evidence analysis exceeded the configured time limit.", 413)
        filename = PurePosixPath(original_name.replace("\\", "/")).name
        extension = PurePosixPath(filename).suffix.casefold()
        if extension in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}:
            skipped.append({
                "file": filename,
                "reason": "Image accepted and validated, but image text extraction is not configured.",
            })
            continue
        if extension == ".csv":
            rows, reason = _read_csv(data, filename)
            if reason:
                skipped.append({"file": filename, "reason": reason})
                continue
            found = _extract_table(filename, rows, aliases, metrics, deadline)
        elif extension in {".xlsx", ".xls"}:
            rows, reason = parse_spreadsheet_rows(filename, data)
            if reason:
                skipped.append({"file": filename, "reason": reason})
                continue
            found = _extract_table(filename, rows, aliases, metrics, deadline)
        elif extension in {".pdf", ".docx"}:
            sections, reason = (
                _parse_pdf(data, filename)
                if extension == ".pdf"
                else _parse_docx(data, filename, limits)
            )
            if reason:
                skipped.append({"file": filename, "reason": reason})
                continue
            found = _extract_text(filename, sections, aliases, metrics, deadline)
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                skipped.append({"file": filename, "reason": "Text upload is not valid UTF-8."})
                continue
            found = _extract_text(filename, [("line", text)], aliases, metrics, deadline)

        if found:
            analyzed.append(filename)
        else:
            skipped.append({
                "file": filename,
                "reason": "No supported, explicitly labelled model values were found.",
            })

    if time.monotonic() > deadline:
        raise ScanError("Manufacturing evidence analysis exceeded the configured time limit.", 413)
    result_metrics = _result_metrics(metrics)
    missing = [
        name for name, result in result_metrics.items()
        if result["value"] is None
    ]
    limitations = [
        "Only explicitly labelled values matching the existing model inputs are extracted.",
        "Evidence is a preview, not a verified machine condition, supplier record, or risk assessment.",
        "Unknown or conflicting values remain blank; no measurements, suppliers, or normal conditions are inferred.",
    ]
    if service == "EQUIPMENT":
        limitations.append(
            "Images are validated but not analyzed because image text extraction is unavailable."
        )
    else:
        limitations.append("Images and ZIP archives are not accepted for this service.")
    limitations.append("Uploads and extracted values are not persisted by this endpoint.")
    return {
        "report_type": f"MANUFACTURING_{service}_EVIDENCE_REVIEW",
        "schema_version": "1.0",
        "scan_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "industry": "MANUFACTURING",
        "risk_type": service,
        "analysis_status": "EXTRACTED_NOT_ASSESSED",
        "validation_status": policy["analysis_status"],
        "uploaded_filenames": [item["filename"] for item in policy["files"]],
        "files_analyzed": sorted(set(analyzed)),
        "files_skipped": skipped,
        "metrics": result_metrics,
        "missing_information": missing,
        "human_review_required": True,
        "analysis_limitations": limitations,
    }
