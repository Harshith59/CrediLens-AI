from __future__ import annotations

import csv
import io
import math
import re
import time
from pathlib import PurePosixPath
from typing import Any

from credilens_ai.config.platform import get_module_config
from credilens_ai.file_uploads import get_upload_policy, validate_service_uploads
from credilens_ai.intake import (
    analyze_issue_csv,
    analyze_scada_csv,
    analyze_supply_chain_csv,
    analyze_transaction_csv,
    parse_auth_log,
    parse_coverage_report,
    parse_sarif,
    parse_vulnerability_csv,
)
from credilens_ai.manufacturing_evidence import analyze_manufacturing_uploads
from credilens_ai.project_scanner import ScanError, scan_uploads
from credilens_ai.project_scanner.cyber import scan_cyber_uploads
from credilens_ai.project_scanner.scanner import (
    ScanLimits,
    _extract_upload_files,
    _parse_docx,
    _parse_pdf,
    parse_spreadsheet_rows,
)


_MAX_OCR_PAGES = 20
_MAX_IMAGE_PIXELS = 20_000_000
_MAX_OCR_SECONDS_PER_PAGE = 12
_MAX_ANALYSIS_SECONDS = 45
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
_FIELD_ALIASES: dict[tuple[str, str], dict[str, set[str]]] = {
    ("BANKING", "CREDIT"): {
        "income": {
            "income", "annual_income", "monthly_income", "gross_income",
            "gross_pay", "net_pay", "salary", "annual_salary", "ytd_gross",
        },
        "loan_amount": {"loan_amount", "requested_loan_amount", "principal", "loan_principal"},
        "credit_history_length": {
            "credit_history_length",
            "credit_history_years",
            "credit_history_length_years",
        },
        "prior_default": {
            "prior_default",
            "previous_default",
            "prior_default_on_file",
            "previous_default_recorded",
        },
        "loan_purpose": {"loan_purpose", "loan_intent", "purpose"},
        "credit_history": {"credit_history", "credit_score_category", "credit_rating"},
        "existing_debt": {
            "existing_debt", "total_debt", "debt_balance", "current_debt",
            "total_liabilities", "outstanding_balance", "credit_card_debt",
        },
        "employment_years": {"employment_years", "years_employed", "employment_tenure_years"},
    },
    ("BANKING", "FRAUD"): {
        "transaction_step": {"transaction_step", "step", "simulation_hour"},
        "transaction_amount": {"transaction_amount", "amount", "transaction_value"},
        "transaction_type": {"transaction_type", "type"},
        "anomaly_score": {"anomaly_score", "fraud_anomaly_score"},
        "velocity": {"velocity", "transaction_velocity", "transaction_count"},
        "account_age": {"account_age", "account_age_months", "account_tenure"},
    },
    ("IT", "PROJECT"): {
        "team_size": {"team_size", "project_team_size"},
        "bug_count": {"bug_count", "defect_count", "bugs"},
        "critical_bugs": {"critical_bugs", "critical_bug_count"},
        "pending_tasks": {"pending_tasks", "open_tasks"},
        "test_coverage": {"test_coverage", "coverage", "test_coverage_percent"},
        "technical_debt": {"technical_debt", "technical_debt_level"},
    },
    ("IT", "CYBER"): {
        "failed_logins": {"failed_logins", "failed_login_count", "failed_login_attempts", "unsuccessful_logins"},
        "vulnerabilities": {"vulnerabilities", "vulnerability_count", "open_vulnerabilities", "vuln_count"},
        "critical_vulnerabilities": {"critical_vulnerabilities", "critical_vulnerability_count", "critical_vuln_count"},
        "patch_age": {"patch_age", "patch_age_days", "days_since_last_patch"},
        "mfa_coverage": {"mfa_coverage", "mfa_coverage_percent", "mfa_coverage_percentage"},
    },
    ("IT", "OPERATIONAL"): {
        "code_complexity": {"code_complexity", "cyclomatic_complexity", "complexity"},
        "bug_density": {"bug_density", "defect_density"},
        "open_issues": {"open_issues", "open_issue_count"},
        "sprint_velocity": {"sprint_velocity", "velocity_percent"},
        "technical_debt": {"technical_debt", "technical_debt_level"},
        "test_coverage": {"test_coverage", "coverage", "test_coverage_percent"},
        "failed_deployments": {"failed_deployments", "deployment_failures"},
    },
    ("MANUFACTURING", "EQUIPMENT"): {
        "machine_age": {"machine_age", "machine_age_years", "equipment_age", "equipment_age_years", "age_years"},
        "vibration": {"vibration", "vibration_level", "vibration_reading", "vibration_mm_s"},
        "temperature": {"temperature", "temperature_c", "machine_temperature", "operating_temperature"},
        "maintenance_history": {"maintenance_history", "maintenance_status", "maintenance_schedule_status"},
        "operating_hours": {"operating_hours", "total_operating_hours", "machine_operating_hours"},
    },
    ("MANUFACTURING", "SUPPLY_CHAIN"): {
        "supplier_reliability": {"supplier_reliability", "supplier_reliability_percent", "supplier_reliability_percentage"},
        "delivery_delay": {"delivery_delay", "delivery_delay_days", "average_delivery_delay_days"},
        "inventory_level": {"inventory_level", "inventory_level_percent", "inventory_level_percentage"},
        "supplier_concentration": {"supplier_concentration", "supplier_concentration_percent", "supplier_concentration_percentage"},
    },
}
_VALUE_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?:\s*(?:[$€£,%]|years?|yrs?|months?|hours?|hrs?|days?|d|°?\s*[CF]|mm/s))?\s*$",
    re.IGNORECASE,
)
_MAINTENANCE_VALUES = {
    "current": "Current", "up to date": "Current", "up-to-date": "Current",
    "on schedule": "Current", "late": "Late", "behind schedule": "Late",
    "overdue": "Overdue",
}


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().casefold()).strip("_")


def _parse_feature_value(
    industry: str,
    risk_type: str,
    feature: str,
    raw_value: Any,
) -> int | float | str | None:
    config = get_module_config(industry, risk_type)
    if config is None:
        return None
    value = str(raw_value).strip()
    if feature in config.categorical_features:
        if (industry, risk_type, feature) == ("BANKING", "CREDIT", "prior_default"):
            normalized = value.casefold()
            value = {
                "yes": "Y",
                "true": "Y",
                "prior default": "Y",
                "no": "N",
                "false": "N",
                "no prior default": "N",
            }.get(normalized, value)
        if (industry, risk_type, feature) == ("BANKING", "CREDIT", "loan_purpose"):
            normalized = _normalize(value)
            value = {
                "debt_consolidation": "DEBTCONSOLIDATION",
                "education": "EDUCATION",
                "home_improvement": "HOMEIMPROVEMENT",
                "medical": "MEDICAL",
                "personal": "PERSONAL",
                "venture": "VENTURE",
            }.get(normalized, value)
        if (industry, risk_type, feature) == ("BANKING", "FRAUD", "transaction_type"):
            value = _normalize(value).upper()
        if (industry, risk_type, feature) == ("MANUFACTURING", "EQUIPMENT", "maintenance_history"):
            normalized = re.sub(r"\s+", " ", value.casefold())
            value = _MAINTENANCE_VALUES.get(normalized, value)
        allowed = config.categorical_features[feature]
        return next((option for option in allowed if option.casefold() == value.casefold()), None)
    match = _VALUE_PATTERN.fullmatch(value.replace(",", ""))
    if not match:
        return None
    try:
        parsed = float(match.group(1))
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(parsed) or parsed < 0:
        return None
    lower, upper = config.numeric_bounds.get(feature, (0, None))
    if lower is not None and parsed < lower:
        return None
    if upper is not None and parsed > upper:
        return None
    return int(parsed) if parsed.is_integer() else parsed


def _make_evidence(
    value: int | float | str,
    source_document: str,
    source_location: str,
    extraction_method: str,
    *,
    ocr_confidence: float | None = None,
) -> dict[str, Any]:
    if ocr_confidence is None:
        confidence = {
            "level": "HIGH",
            "basis": "A configured parser recognized a supported label, column, or evidence pattern; this is not a probability that the source is correct.",
        }
    else:
        confidence = {
            "level": "HIGH" if ocr_confidence >= 85 else "MEDIUM" if ocr_confidence >= 60 else "LOW",
            "basis": "Tesseract line confidence; it measures OCR text recognition, not correctness of the source value.",
            "ocr_score": round(max(0.0, min(100.0, ocr_confidence)), 1),
        }
    return {
        "value": value,
        "extracted_value": value,
        "source_document": source_document,
        "source_location": source_location,
        "extraction_method": extraction_method,
        "confidence": confidence,
        "validation_status": "review_required",
    }


def _add_value(
    evidence: dict[str, list[dict[str, Any]]],
    industry: str,
    risk_type: str,
    feature: str,
    raw_value: Any,
    source_document: str,
    source_location: str,
    extraction_method: str,
    *,
    ocr_confidence: float | None = None,
) -> bool:
    value = _parse_feature_value(industry, risk_type, feature, raw_value)
    if value is None:
        return False
    if len(evidence[feature]) >= 1000:
        raise ScanError("Too many extracted values for a single model feature.", 413)
    evidence[feature].append(_make_evidence(
        value,
        source_document,
        source_location,
        extraction_method,
        ocr_confidence=ocr_confidence,
    ))
    return True


def _extract_lines(
    industry: str,
    risk_type: str,
    filename: str,
    lines: list[tuple[str, str, float | None]],
    evidence: dict[str, list[dict[str, Any]]],
) -> bool:
    aliases = _FIELD_ALIASES[(industry, risk_type)]
    reverse = {alias: feature for feature, names in aliases.items() for alias in names}
    found = False
    for location, line, confidence in lines:
        label, separator, raw_value = line.partition(":")
        if not separator:
            label, separator, raw_value = line.partition("=")
        if not separator:
            continue
        feature = reverse.get(_normalize(label))
        if feature is None:
            continue
        found = _add_value(
            evidence,
            industry,
            risk_type,
            feature,
            raw_value,
            filename,
            location,
            "OCR exact-label match" if confidence is not None else "explicitly labelled document value",
            ocr_confidence=confidence,
        ) or found
    return found


def _extract_rows(
    industry: str,
    risk_type: str,
    filename: str,
    rows: list[tuple[str, list[str]]],
    evidence: dict[str, list[dict[str, Any]]],
) -> bool:
    if len(rows) < 2:
        return False
    aliases = _FIELD_ALIASES[(industry, risk_type)]
    reverse = {alias: feature for feature, names in aliases.items() for alias in names}
    headers = [_normalize(value) for value in rows[0][1]]
    field_columns = {
        feature: [index for index, header in enumerate(headers) if header in names]
        for feature, names in aliases.items()
    }
    label_column = next((i for i, header in enumerate(headers) if header in {"metric", "name", "field"}), None)
    value_column = next((i for i, header in enumerate(headers) if header in {"value", "reading", "measurement"}), None)
    found = False
    for feature, columns in field_columns.items():
        for column in columns:
            for location, row in rows[1:]:
                if column < len(row):
                    found = _add_value(
                        evidence, industry, risk_type, feature, row[column], filename, location,
                        f"explicit {headers[column]} column",
                    ) or found
    if label_column is not None and value_column is not None:
        for location, row in rows[1:]:
            if label_column >= len(row) or value_column >= len(row):
                continue
            feature = reverse.get(_normalize(row[label_column]))
            if feature is not None:
                found = _add_value(
                    evidence, industry, risk_type, feature, row[value_column], filename, location,
                    "explicit metric/value record",
                ) or found
    return found


def _read_csv(data: bytes) -> tuple[list[tuple[str, list[str]]], str | None]:
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        rows: list[tuple[str, list[str]]] = []
        for number, row in enumerate(reader, start=1):
            if number > 1001:
                return [], "CSV exceeds the 1,000-row analysis limit."
            if len(row) > 100:
                return [], "CSV exceeds the 100-column analysis limit."
            rows.append((f"row:{number}", [cell.strip()[:512] for cell in row]))
    except (UnicodeDecodeError, csv.Error) as error:
        return [], f"CSV parsing failed ({type(error).__name__})."
    return rows, None if len(rows) > 1 else "CSV requires a header and at least one data row."


def _ocr_image(
    image: Any,
    filename: str,
    page_number: int,
    deadline: float,
) -> list[tuple[str, str, float]]:
    try:
        import pytesseract
        from PIL import Image, ImageOps
        from pytesseract import Output
        from pytesseract.pytesseract import TesseractError, TesseractNotFoundError
    except ImportError:
        raise ScanError("Local OCR dependencies are unavailable; install pytesseract, Pillow, and Tesseract.")

    image = ImageOps.exif_transpose(image)
    width, height = image.size
    if width <= 0 or height <= 0 or width * height > _MAX_IMAGE_PIXELS:
        raise ScanError("Image exceeds the OCR pixel limit.", 413)
    scale = min(1.0, 2400 / max(width, height))
    if scale < 1:
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    if time.monotonic() > deadline:
        raise ScanError("Document extraction exceeded the configured time limit.", 413)
    try:
        data = pytesseract.image_to_data(
            image.convert("RGB"),
            output_type=Output.DICT,
            config="--psm 6",
            timeout=min(_MAX_OCR_SECONDS_PER_PAGE, max(1, int(deadline - time.monotonic()))),
        )
    except TesseractNotFoundError as error:
        raise ScanError("Local Tesseract OCR is not installed or is not on PATH.") from error
    except TesseractError as error:
        raise ScanError(f"Tesseract OCR failed ({type(error).__name__}).") from error
    except RuntimeError as error:
        raise ScanError("Tesseract OCR exceeded the per-page time limit.", 413) from error

    grouped: dict[tuple[str, str, str], list[tuple[str, float, int, int, int, int]]] = {}
    for index, word in enumerate(data.get("text", [])):
        text = str(word).strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if confidence < 0:
            continue
        key = tuple(str(data.get(field, ["0"] * len(data["text"]))[index]) for field in ("block_num", "par_num", "line_num"))
        grouped.setdefault(key, []).append((
            text, confidence,
            int(data.get("left", [0] * len(data["text"]))[index]),
            int(data.get("top", [0] * len(data["text"]))[index]),
            int(data.get("width", [0] * len(data["text"]))[index]),
            int(data.get("height", [0] * len(data["text"]))[index]),
        ))
    result: list[tuple[str, str, float]] = []
    for line_number, words in enumerate(grouped.values(), start=1):
        line = " ".join(word[0] for word in words)
        average = sum(word[1] for word in words) / len(words)
        left = min(word[2] for word in words)
        top = min(word[3] for word in words)
        right = max(word[2] + word[4] for word in words)
        bottom = max(word[3] + word[5] for word in words)
        result.append((
            f"page:{page_number}:line:{line_number}:bbox:{left},{top},{right},{bottom}",
            line,
            average,
        ))
    return result


def _ocr_file(filename: str, data: bytes, extension: str, deadline: float) -> list[tuple[str, str, float]]:
    try:
        from PIL import Image
    except ImportError as error:
        raise ScanError("Local OCR dependencies are unavailable; install Pillow.") from error
    if extension in _IMAGE_EXTENSIONS:
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > _MAX_IMAGE_PIXELS:
                    raise ScanError("Image exceeds the OCR pixel limit.", 413)
                image.load()
                return _ocr_image(image, filename, 1, deadline)
        except ScanError:
            raise
        except Image.DecompressionBombError as error:
            raise ScanError("Image exceeds the OCR pixel limit.", 413) from error
        except (OSError, ValueError) as error:
            raise ScanError("Image could not be decoded for local OCR.") from error

    try:
        import fitz
    except ImportError as error:
        raise ScanError("Local scanned-PDF OCR dependencies are unavailable; install PyMuPDF.") from error
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise ScanError(f"PDF could not be opened for OCR ({type(error).__name__}).") from error
    try:
        if document.is_encrypted:
            raise ScanError("Encrypted PDF is not supported for OCR.")
        if len(document) > _MAX_OCR_PAGES:
            raise ScanError(f"PDF exceeds the {_MAX_OCR_PAGES}-page OCR limit.", 413)
        if not len(document):
            raise ScanError("PDF contains no pages.")
        result: list[tuple[str, str, float]] = []
        for index, page in enumerate(document, start=1):
            if page.get_text("text").strip():
                continue
            if time.monotonic() > deadline:
                raise ScanError("Document extraction exceeded the configured time limit.", 413)
            page_rect = page.rect
            expected_width = math.ceil(page_rect.width * 2)
            expected_height = math.ceil(page_rect.height * 2)
            if (
                expected_width <= 0
                or expected_height <= 0
                or expected_width * expected_height > _MAX_IMAGE_PIXELS
            ):
                raise ScanError("PDF page exceeds the OCR pixel limit.", 413)
            pixmap = page.get_pixmap(dpi=144, alpha=False)
            if pixmap.width * pixmap.height > _MAX_IMAGE_PIXELS:
                raise ScanError("PDF page exceeds the OCR pixel limit.", 413)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            result.extend(_ocr_image(image, filename, index, deadline))
        return result
    finally:
        document.close()


def _scan_result_to_evidence(
    industry: str,
    risk_type: str,
    result: dict[str, Any],
    evidence: dict[str, list[dict[str, Any]]],
) -> None:
    for feature in evidence:
        metric = result.get("metrics", {}).get(feature, {})
        for item in metric.get("evidence", []):
            _add_value(
                evidence,
                industry,
                risk_type,
                feature,
                item.get("value"),
                str(item.get("source_file", "unknown")),
                str(item.get("source_location", "unknown")),
                str(item.get("extraction_method", "structured document extraction")),
            )


def extract_service_documents(
    industry: str,
    risk_type: str,
    uploads: list[tuple[str, bytes]],
    *,
    approved_critical_severities: list[str] | None = None,
) -> dict[str, Any]:
    industry = industry.upper()
    risk_type = risk_type.upper()
    service_key = (industry, risk_type)
    config = get_module_config(industry, risk_type)
    if config is None or service_key not in _FIELD_ALIASES:
        raise ScanError("Document extraction is not configured for this service.", 404)
    policy = get_upload_policy(industry, risk_type)
    validation = validate_service_uploads(industry, risk_type, uploads)
    if not uploads:
        raise ScanError("Upload at least one supported document.")
    if len(uploads) > 8:
        raise ScanError("Upload no more than 8 files.", 413)
    if sum(len(data) for _, data in uploads) > 8 * 1024 * 1024:
        raise ScanError("Combined uploads exceed the 8 MiB limit.", 413)
    deadline = time.monotonic() + _MAX_ANALYSIS_SECONDS
    features = list(config.features)
    evidence: dict[str, list[dict[str, Any]]] = {feature: [] for feature in features}
    skipped: list[dict[str, str]] = []
    analyzed: list[str] = []
    pending_confirmations: list[dict[str, Any]] = []
    image_uploads = [
        (PurePosixPath(name.replace("\\", "/")).name, data)
        for name, data in uploads
        if PurePosixPath(name.replace("\\", "/")).suffix.casefold() in _IMAGE_EXTENSIONS
    ]
    ocr_attempted = False
    ocr_unavailable = False

    if service_key == ("IT", "PROJECT"):
        coverage_exts = {".xml", ".lcov", ".info"}
        project_uploads = [
            item for item in uploads
            if PurePosixPath(item[0]).suffix.casefold() not in (_IMAGE_EXTENSIONS | coverage_exts)
        ]
        if project_uploads:
            project_report = scan_uploads(project_uploads, ScanLimits(
                max_upload_bytes=8 * 1024 * 1024,
                max_file_bytes=4 * 1024 * 1024,
                max_archive_member_bytes=2 * 1024 * 1024,
                max_archive_total_bytes=16 * 1024 * 1024,
                max_files=8,
                max_analysis_seconds=20,
            ))
            _scan_result_to_evidence(industry, risk_type, project_report, evidence)
            analyzed.extend(project_report.get("files_analyzed", []))
            skipped.extend(project_report.get("files_skipped", []))
        for original_name, data in uploads:
            ext = PurePosixPath(original_name.replace("\\", "/")).suffix.casefold()
            fname = PurePosixPath(original_name.replace("\\", "/")).name
            if ext in coverage_exts:
                try:
                    cov = parse_coverage_report(data, fname)
                    if _add_value(
                        evidence,
                        industry,
                        risk_type,
                        "test_coverage",
                        cov.test_coverage,
                        fname,
                        f"format:{cov.format_detected}",
                        f"coverage_parser:{cov.format_detected}",
                    ):
                        analyzed.append(fname)
                except ValueError as err:
                    skipped.append({"file": fname, "reason": str(err)})
            elif ext == ".csv" and not evidence["bug_count"]:
                try:
                    issue_res = analyze_issue_csv(
                        data,
                        fname,
                        approved_critical_severities=approved_critical_severities,
                    )
                    added = False
                    if issue_res.bug_count is not None:
                        added = _add_value(
                            evidence, industry, risk_type, "bug_count",
                            issue_res.bug_count, fname, f"rows:{issue_res.total_rows}", "issue_csv_analyzer",
                        ) or added
                    if issue_res.pending_tasks is not None:
                        added = _add_value(
                            evidence, industry, risk_type, "pending_tasks",
                            issue_res.pending_tasks, fname, f"rows:{issue_res.total_rows}", "issue_csv_analyzer",
                        ) or added
                    if issue_res.critical_bugs is not None:
                        added = _add_value(
                            evidence, industry, risk_type, "critical_bugs",
                            issue_res.critical_bugs, fname,
                            f"severities:{','.join(issue_res.approved_severities)}",
                            "issue_csv_analyzer",
                        ) or added
                    elif issue_res.requires_severity_mapping:
                        pending_confirmations.append({
                            "type": "severity_mapping",
                            "field": "critical_bugs",
                            "file": fname,
                            "available_severities": issue_res.available_severities,
                            "severity_counts": issue_res.severity_counts,
                        })
                    if added:
                        analyzed.append(fname)
                except ValueError:
                    pass
    elif service_key == ("IT", "OPERATIONAL"):
        coverage_exts = {".xml", ".lcov", ".info"}
        for original_name, data in uploads:
            ext = PurePosixPath(original_name.replace("\\", "/")).suffix.casefold()
            fname = PurePosixPath(original_name.replace("\\", "/")).name
            if ext in coverage_exts:
                try:
                    cov = parse_coverage_report(data, fname)
                    if _add_value(
                        evidence, industry, risk_type, "test_coverage",
                        cov.test_coverage, fname, f"format:{cov.format_detected}",
                        f"coverage_parser:{cov.format_detected}",
                    ):
                        analyzed.append(fname)
                except ValueError as err:
                    skipped.append({"file": fname, "reason": str(err)})
            elif ext == ".csv":
                rows, reason = _read_csv(data)
                if not reason and _extract_rows(industry, risk_type, fname, rows, evidence):
                    analyzed.append(fname)
    elif service_key == ("IT", "CYBER"):
        cyber_uploads = [
            item for item in uploads
            if PurePosixPath(item[0]).suffix.casefold() not in (_IMAGE_EXTENSIONS | {".sarif"})
        ]
        if cyber_uploads:
            cyber_report = scan_cyber_uploads(cyber_uploads, ScanLimits(
                max_upload_bytes=8 * 1024 * 1024,
                max_file_bytes=4 * 1024 * 1024,
                max_analysis_seconds=15,
            ))
            _scan_result_to_evidence(industry, risk_type, cyber_report, evidence)
            analyzed.extend(cyber_report.get("files_analyzed", []))
            skipped.extend(cyber_report.get("files_skipped", []))
        for original_name, data in uploads:
            ext = PurePosixPath(original_name.replace("\\", "/")).suffix.casefold()
            fname = PurePosixPath(original_name.replace("\\", "/")).name
            if ext == ".sarif":
                try:
                    sarif_res = parse_sarif(data, fname)
                    found_any = _add_value(
                        evidence, industry, risk_type, "vulnerabilities",
                        sarif_res.vulnerabilities, fname, f"runs:{sarif_res.total_runs}", "sarif_2_1_parser",
                    )
                    found_crit = _add_value(
                        evidence, industry, risk_type, "critical_vulnerabilities",
                        sarif_res.critical_vulnerabilities, fname, f"runs:{sarif_res.total_runs}", "sarif_2_1_parser",
                    )
                    if found_any or found_crit:
                        analyzed.append(fname)
                except ValueError as err:
                    skipped.append({"file": fname, "reason": str(err)})
            elif ext == ".csv" and not evidence["vulnerabilities"]:
                try:
                    v_res = parse_vulnerability_csv(data, fname)
                    a1 = _add_value(evidence, industry, risk_type, "vulnerabilities", v_res.vulnerabilities, fname, f"rows:{v_res.total_rows}", "vuln_csv_parser")
                    a2 = _add_value(evidence, industry, risk_type, "critical_vulnerabilities", v_res.critical_vulnerabilities, fname, f"rows:{v_res.total_rows}", "vuln_csv_parser")
                    if a1 or a2:
                        analyzed.append(fname)
                except ValueError:
                    pass
            if ext in {".log", ".txt", ".csv"} and not evidence["failed_logins"]:
                try:
                    auth_res = parse_auth_log(data, fname)
                    if auth_res.failed_logins > 0 and _add_value(
                        evidence, industry, risk_type, "failed_logins",
                        auth_res.failed_logins, fname, f"lines:{auth_res.lines_scanned}", "auth_log_parser",
                    ):
                        analyzed.append(fname)
                except ValueError:
                    pass
    elif industry == "MANUFACTURING":
        manufacturing_report = analyze_manufacturing_uploads(risk_type, uploads)
        _scan_result_to_evidence(industry, risk_type, manufacturing_report, evidence)
        analyzed.extend(manufacturing_report.get("files_analyzed", []))
        skipped.extend(manufacturing_report.get("files_skipped", []))
        for original_name, data in uploads:
            ext = PurePosixPath(original_name.replace("\\", "/")).suffix.casefold()
            fname = PurePosixPath(original_name.replace("\\", "/")).name
            if ext != ".csv":
                continue
            if risk_type == "EQUIPMENT" and (not evidence["vibration"] or not evidence["temperature"]):
                try:
                    scada = analyze_scada_csv(data, fname)
                    added = False
                    if scada.vibration is not None and not evidence["vibration"]:
                        added = _add_value(evidence, industry, risk_type, "vibration", scada.vibration, fname, f"rows:{scada.rows_processed}", "scada_time_series_aggregator") or added
                    if scada.temperature is not None and not evidence["temperature"]:
                        added = _add_value(evidence, industry, risk_type, "temperature", scada.temperature, fname, f"rows:{scada.rows_processed}", "scada_time_series_aggregator") or added
                    if added:
                        analyzed.append(fname)
                except ValueError:
                    pass
            elif risk_type == "SUPPLY_CHAIN" and not all(evidence[k] for k in ("supplier_reliability", "delivery_delay", "inventory_level", "supplier_concentration")):
                try:
                    sc = analyze_supply_chain_csv(data, fname)
                    added = False
                    for k, val in (
                        ("supplier_reliability", sc.supplier_reliability),
                        ("delivery_delay", sc.delivery_delay),
                        ("inventory_level", sc.inventory_level),
                        ("supplier_concentration", sc.supplier_concentration),
                    ):
                        if val is not None and not evidence[k]:
                            added = _add_value(evidence, industry, risk_type, k, val, fname, f"rows:{sc.rows_processed}", "supply_chain_csv_aggregator") or added
                    if added:
                        analyzed.append(fname)
                except ValueError:
                    pass

    if industry == "BANKING":
        supported = set(policy["allowed_extensions"]) | ({".log"} if risk_type == "FRAUD" else set())
        for original_name, data in uploads:
            filename = PurePosixPath(original_name.replace("\\", "/")).name
            extension = PurePosixPath(filename).suffix.casefold()
            if time.monotonic() > deadline:
                raise ScanError("Document extraction exceeded the configured time limit.", 413)
            if extension in _IMAGE_EXTENSIONS:
                continue
            files, archive_skipped = _extract_upload_files(
                filename,
                data,
                ScanLimits(max_analysis_seconds=_MAX_ANALYSIS_SECONDS),
                deadline,
                supported_extensions=supported,
            )
            skipped.extend(archive_skipped)
            for extracted_name, content, extracted_extension in files:
                if extracted_extension == ".csv":
                    rows, reason = _read_csv(content)
                    if reason:
                        skipped.append({"file": extracted_name, "reason": reason})
                        continue
                    found = _extract_rows(industry, risk_type, extracted_name, rows, evidence)
                    if risk_type == "FRAUD" and not found:
                        try:
                            tx_res = analyze_transaction_csv(content, extracted_name)
                            if tx_res.transaction_amount is not None:
                                found = _add_value(
                                    evidence,
                                    industry,
                                    risk_type,
                                    "transaction_amount",
                                    tx_res.transaction_amount,
                                    extracted_name,
                                    f"rows:{tx_res.total_transactions}",
                                    "transaction_csv_analyzer",
                                ) or found
                            if tx_res.velocity is not None:
                                found = _add_value(
                                    evidence,
                                    industry,
                                    risk_type,
                                    "velocity",
                                    tx_res.velocity,
                                    extracted_name,
                                    f"window:30d",
                                    "transaction_csv_analyzer",
                                ) or found
                        except ValueError:
                            pass
                elif extracted_extension in {".xlsx", ".xls"}:
                    rows, reason = parse_spreadsheet_rows(extracted_name, content)
                    if reason:
                        skipped.append({"file": extracted_name, "reason": reason})
                        continue
                    found = _extract_rows(industry, risk_type, extracted_name, rows, evidence)
                elif extracted_extension in {".pdf", ".docx"}:
                    lines, reason = (
                        _parse_pdf(content, extracted_name)
                        if extracted_extension == ".pdf"
                        else _parse_docx(content, extracted_name, ScanLimits())
                    )
                    if reason:
                        if (
                            extracted_extension == ".pdf"
                            and "no extractable text" in reason.casefold()
                        ):
                            continue
                        skipped.append({"file": extracted_name, "reason": reason})
                        continue
                    found = _extract_lines(
                        industry, risk_type, extracted_name,
                        [(f"{location}:{number}", line, None)
                         for location, text in lines
                         for number, line in enumerate(text.splitlines(), start=1)],
                        evidence,
                    )
                elif extracted_extension in {".txt", ".log"}:
                    try:
                        text = content.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        skipped.append({"file": extracted_name, "reason": "Text file is not valid UTF-8."})
                        continue
                    found = _extract_lines(
                        industry, risk_type, extracted_name,
                        [(f"line:{number}", line, None)
                         for number, line in enumerate(text.splitlines(), start=1)],
                        evidence,
                    )
                else:
                    continue
                if found:
                    analyzed.append(extracted_name)
                else:
                    skipped.append({
                        "file": extracted_name,
                        "reason": "No supported explicitly labelled model values were found.",
                    })

    for filename, data in image_uploads:
        ocr_attempted = True
        try:
            lines = _ocr_file(filename, data, PurePosixPath(filename).suffix.casefold(), deadline)
            if _extract_lines(industry, risk_type, filename, lines, evidence):
                analyzed.append(filename)
            else:
                skipped.append({"file": filename, "reason": "OCR completed; no supported model field labels were recognized."})
        except ScanError as error:
            ocr_unavailable = ocr_unavailable or any(
                marker in str(error).casefold()
                for marker in ("ocr dependencies are unavailable", "tesseract ocr is not installed")
            )
            skipped.append({"file": filename, "reason": str(error)})

    for original_name, data in uploads:
        if PurePosixPath(original_name).suffix.casefold() != ".pdf":
            continue
        filename = PurePosixPath(original_name.replace("\\", "/")).name
        pages, reason = _parse_pdf(data, filename)
        has_scanned_pages = (
            "no extractable text" in reason.casefold()
            if reason
            else any(not text.strip() for _, text in pages)
        )
        if has_scanned_pages:
            ocr_attempted = True
            try:
                lines = _ocr_file(filename, data, ".pdf", deadline)
                if _extract_lines(industry, risk_type, filename, lines, evidence):
                    analyzed.append(filename)
                else:
                    skipped.append({"file": filename, "reason": "OCR completed; no supported model field labels were recognized."})
            except ScanError as error:
                ocr_unavailable = ocr_unavailable or any(
                    marker in str(error).casefold()
                    for marker in ("ocr dependencies are unavailable", "tesseract ocr is not installed")
                )
                skipped.append({"file": filename, "reason": str(error)})

    result_metrics: dict[str, dict[str, Any]] = {}
    for feature, records in evidence.items():
        distinct = {str(item["value"]).casefold() for item in records}
        conflict = len(distinct) > 1
        result_metrics[feature] = {
            "value": None if conflict or not records else records[0]["value"],
            "status": (
                "conflicting_evidence" if conflict
                else "evidence_found" if records
                else "unknown"
            ),
            "evidence": records,
        }
    missing = [feature for feature, item in result_metrics.items() if item["value"] is None]
    return {
        "report_type": "SERVICE_DOCUMENT_EVIDENCE_REVIEW",
        "schema_version": "1.0",
        "industry": industry,
        "risk_type": risk_type,
        "analysis_status": "EXTRACTED_NOT_ASSESSED",
        "uploaded_filenames": [item["filename"] for item in validation["files"]],
        "files_analyzed": sorted(set(analyzed)),
        "files_skipped": skipped,
        "metrics": result_metrics,
        "missing_information": missing,
        "pending_confirmations": pending_confirmations,
        "human_review_required": True,
        "automatic_assessment": False,
        "ocr": {
            "engine": "Tesseract local OCR",
            "external_service_used": False,
            "scanned_pdf_page_limit": _MAX_OCR_PAGES,
            "status": (
                "PARTIAL" if ocr_attempted and any(
                    item.get("extraction_method", "").startswith("OCR")
                    for values in evidence.values() for item in values
                ) and ocr_unavailable
                else "OCR_USED" if any(
                    item.get("extraction_method", "").startswith("OCR")
                    for values in evidence.values() for item in values
                )
                else "UNAVAILABLE" if ocr_attempted and ocr_unavailable
                else "NO_MATCHES" if ocr_attempted
                else "NOT_NEEDED"
            ),
        },
        "limitations": [
            "Extraction is separate from model inference; no assessment or prediction is run.",
            "Confidence describes label matching or OCR text recognition, not truth of the supplied record.",
            "Every extracted value requires human review; AI-generated or inferred values are not used.",
            "Unknown or conflicting fields remain blank and are not treated as normal or zero.",
            "Uploaded files and extracted contents are not persisted.",
        ],
    }
