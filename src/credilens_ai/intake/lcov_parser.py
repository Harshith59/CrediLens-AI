from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

_MAX_LCOV_BYTES = 5 * 1024 * 1024
_MAX_XML_BYTES = 5 * 1024 * 1024
_MAX_LCOV_LINES = 100_000


@dataclass
class CoverageParseResult:
    coverage_percent: float          # 0.0 to 100.0
    lines_covered: Optional[int]
    lines_total: Optional[int]
    format_detected: str             # "lcov" | "cobertura_xml" | "jest_json" | "unknown"
    source_description: str
    parse_warnings: list[str]


def parse_coverage_report(data: bytes, filename: str) -> CoverageParseResult:
    """Auto-detect format and parse a coverage report.

    Supports LCOV (.info, .lcov) and Cobertura XML (.xml).
    For XML files, tries Cobertura format first.
    Returns None values for lines_covered/lines_total if not available.
    Raises ValueError if the format cannot be parsed or is unsupported.
    Coverage percent is always in range [0.0, 100.0].
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("Coverage report data must be provided as bytes")

    if len(data) > max(_MAX_LCOV_BYTES, _MAX_XML_BYTES):
        raise ValueError(
            f"Coverage report exceeds maximum size limit of "
            f"{max(_MAX_LCOV_BYTES, _MAX_XML_BYTES)} bytes (got {len(data)} bytes)"
        )

    if not data or not data.strip():
        raise ValueError("Coverage report data is empty")

    fn_lower = filename.lower()

    if fn_lower.endswith(".xml"):
        return _parse_cobertura_xml(data, filename=filename)

    if fn_lower.endswith((".info", ".lcov")):
        return _parse_lcov(data, filename=filename)

    # Sniff content if file extension is generic
    stripped_data = data.lstrip()
    if stripped_data.startswith(b"<"):
        return _parse_cobertura_xml(data, filename=filename)

    if (
        b"LF:" in data
        or b"LH:" in data
        or b"SF:" in data
        or b"TN:" in data
        or b"end_of_record" in data
    ):
        return _parse_lcov(data, filename=filename)

    # Fallback: try Cobertura XML first, then LCOV
    try:
        return _parse_cobertura_xml(data, filename=filename)
    except Exception:
        try:
            return _parse_lcov(data, filename=filename)
        except Exception:
            raise ValueError(
                f"Unsupported or unparseable coverage report format: {filename}"
            )


def _parse_cobertura_xml(data: bytes, filename: str = "") -> CoverageParseResult:
    """Parse Cobertura XML format. Reads line-rate from root coverage element."""
    if len(data) > _MAX_XML_BYTES:
        raise ValueError(
            f"Cobertura XML file exceeds maximum size of {_MAX_XML_BYTES} bytes (got {len(data)} bytes)"
        )

    if not data or not data.strip():
        raise ValueError("Empty Cobertura XML coverage data")

    try:
        root = ET.fromstring(data)
    except ET.ParseError as err:
        raise ValueError(f"Malformed Cobertura XML syntax: {err}") from err

    # Locate the coverage element (usually root, but may be a child)
    if root.tag == "coverage":
        cov_elem = root
    else:
        cov_elem = root.find(".//coverage")
        if cov_elem is None:
            # Check if root has line-rate or lines-covered directly
            if "line-rate" in root.attrib or "lines-covered" in root.attrib:
                cov_elem = root
            else:
                raise ValueError("Not a valid Cobertura XML report: no <coverage> element found")

    parse_warnings: list[str] = []
    line_rate_attr = cov_elem.attrib.get("line-rate")
    lines_covered_attr = cov_elem.attrib.get("lines-covered")
    lines_valid_attr = cov_elem.attrib.get("lines-valid")

    lines_covered: Optional[int] = None
    lines_total: Optional[int] = None

    if lines_covered_attr is not None:
        try:
            lines_covered = int(lines_covered_attr)
        except ValueError:
            parse_warnings.append(f"Invalid lines-covered attribute: '{lines_covered_attr}'")

    if lines_valid_attr is not None:
        try:
            lines_total = int(lines_valid_attr)
        except ValueError:
            parse_warnings.append(f"Invalid lines-valid attribute: '{lines_valid_attr}'")

    coverage_percent: Optional[float] = None

    if line_rate_attr is not None:
        try:
            rate_val = float(line_rate_attr)
            # Clamp to [0.0, 1.0] range
            clamped_rate = min(1.0, max(0.0, rate_val))
            coverage_percent = round(clamped_rate * 100.0, 2)
        except ValueError as err:
            raise ValueError(f"Invalid line-rate value in Cobertura XML '{line_rate_attr}': {err}") from err

    if coverage_percent is None:
        if lines_covered is not None and lines_total is not None:
            if lines_total > 0:
                pct = (lines_covered / lines_total) * 100.0
                coverage_percent = round(min(100.0, max(0.0, pct)), 2)
            else:
                coverage_percent = 0.0
        else:
            raise ValueError(
                "Cobertura XML missing both 'line-rate' and 'lines-covered'/'lines-valid' attributes"
            )

    # Derive lines_covered if only lines_total and line-rate were provided
    if lines_covered is None and lines_total is not None and coverage_percent is not None:
        lines_covered = int(round(lines_total * (coverage_percent / 100.0)))

    fn_display = filename if filename else "coverage.xml"
    source_description = (
        f"Cobertura XML report: {fn_display} ({coverage_percent:.1f}% line coverage"
        + (f", {lines_covered}/{lines_total} lines" if lines_total is not None else "")
        + ")"
    )

    return CoverageParseResult(
        coverage_percent=coverage_percent,
        lines_covered=lines_covered,
        lines_total=lines_total,
        format_detected="cobertura_xml",
        source_description=source_description,
        parse_warnings=parse_warnings,
    )


def _parse_lcov(data: bytes, filename: str = "") -> CoverageParseResult:
    """Parse LCOV .info format. Sums LF/LH across all source files."""
    if len(data) > _MAX_LCOV_BYTES:
        raise ValueError(
            f"LCOV file exceeds maximum size of {_MAX_LCOV_BYTES} bytes (got {len(data)} bytes)"
        )

    if not data or not data.strip():
        raise ValueError("Empty LCOV coverage data")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("latin-1")
        except Exception as err:
            raise ValueError(f"Failed to decode LCOV bytes: {err}") from err

    raw_lines = text.splitlines()
    if not raw_lines:
        raise ValueError("Empty LCOV coverage report")

    parse_warnings: list[str] = []
    if len(raw_lines) > _MAX_LCOV_LINES:
        parse_warnings.append(
            f"LCOV report contains {len(raw_lines)} lines exceeding limit of {_MAX_LCOV_LINES}. "
            f"Only processed first {_MAX_LCOV_LINES} lines."
        )
        active_lines = raw_lines[:_MAX_LCOV_LINES]
    else:
        active_lines = raw_lines

    total_lf = 0
    total_lh = 0
    found_lf = False
    found_lh = False

    for line_num, line in enumerate(active_lines, start=1):
        line = line.strip()
        if line.startswith("LF:"):
            found_lf = True
            val_str = line[3:].strip()
            try:
                total_lf += int(val_str)
            except ValueError:
                parse_warnings.append(f"Line {line_num}: Malformed LF value '{val_str}'")
        elif line.startswith("LH:"):
            found_lh = True
            val_str = line[3:].strip()
            try:
                total_lh += int(val_str)
            except ValueError:
                parse_warnings.append(f"Line {line_num}: Malformed LH value '{val_str}'")

    if not found_lf and not found_lh:
        raise ValueError("Invalid or empty LCOV coverage report: no LF/LH records found")

    if total_lf > 0:
        coverage_percent = round(min(100.0, max(0.0, (total_lh / total_lf) * 100.0)), 2)
    else:
        coverage_percent = 0.0

    fn_display = filename if filename else "coverage.info"
    source_description = (
        f"LCOV report: {fn_display} ({total_lh}/{total_lf} lines hit, {coverage_percent:.1f}%)"
    )

    return CoverageParseResult(
        coverage_percent=coverage_percent,
        lines_covered=total_lh,
        lines_total=total_lf,
        format_detected="lcov",
        source_description=source_description,
        parse_warnings=parse_warnings,
    )
