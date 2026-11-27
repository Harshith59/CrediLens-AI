from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

_MAX_SARIF_BYTES = 10 * 1024 * 1024  # 10 MiB
_MAX_RUNS = 20
_MAX_RESULTS_PER_RUN = 50_000

_CRITICAL_SEVERITIES = {"critical", "high", "error", "blocker"}
_NON_VULNERABILITY_KINDS = {"pass", "notapplicable", "informational"}


@dataclass
class SarifParseResult:
    vulnerabilities: int             # total active findings
    critical_vulnerabilities: int    # error/critical severity findings
    total_runs: int
    total_results_scanned: int
    skipped_runs: int                # runs skipped due to limits
    tool_names: list[str]            # names of scanning tools
    parse_warnings: list[str]        # non-fatal parse issues
    source_description: str          # human-readable summary


def parse_sarif(data: bytes, filename: str) -> SarifParseResult:
    """Parse SARIF 2.1 JSON bytes and extract vulnerability counts.

    Counts as a vulnerability: any result where kind is 'open' or 'fail',
    OR kind is absent/unknown (default to counting it).
    Does NOT count results where kind is 'pass', 'notApplicable', or 'informational'.

    Counts as critical: results where level='error', OR where properties has
    severity in {'critical', 'high', 'error', 'blocker'} (case-insensitive).

    Raises ValueError if the data is not valid SARIF JSON or exceeds size limits.
    Raises ValueError if data exceeds _MAX_SARIF_BYTES.
    Never raises on individual malformed results — skip them with a warning.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("SARIF data must be provided as bytes")

    if len(data) > _MAX_SARIF_BYTES:
        raise ValueError(
            f"SARIF file exceeds maximum size limit of {_MAX_SARIF_BYTES} bytes (got {len(data)} bytes)"
        )

    try:
        raw_text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            raw_text = data.decode("latin-1")
        except Exception as err:
            raise ValueError(f"Failed to decode SARIF bytes: {err}") from err

    try:
        sarif_doc = json.loads(raw_text)
    except Exception as err:
        raise ValueError(f"Invalid SARIF JSON syntax: {err}") from err

    if not isinstance(sarif_doc, dict):
        raise ValueError("SARIF document root must be a JSON object")

    if "runs" not in sarif_doc:
        raise ValueError("SARIF document missing required 'runs' array")

    runs = sarif_doc.get("runs")
    if not isinstance(runs, list):
        raise ValueError("SARIF 'runs' property must be a JSON array")

    total_runs = len(runs)
    if total_runs == 0:
        return SarifParseResult(
            vulnerabilities=0,
            critical_vulnerabilities=0,
            total_runs=0,
            total_results_scanned=0,
            skipped_runs=0,
            tool_names=[],
            parse_warnings=[],
            source_description=f"SARIF report: {filename} (0 runs, 0 findings)",
        )

    parse_warnings: list[str] = []
    skipped_runs = 0
    if total_runs > _MAX_RUNS:
        skipped_runs = total_runs - _MAX_RUNS
        parse_warnings.append(
            f"Document contains {total_runs} runs exceeding max limit of {_MAX_RUNS}. "
            f"Skipped {skipped_runs} run(s)."
        )
        active_runs = runs[:_MAX_RUNS]
    else:
        active_runs = runs

    vulnerabilities = 0
    critical_vulnerabilities = 0
    total_results_scanned = 0
    tool_names: list[str] = []

    for run_idx, run in enumerate(active_runs, start=1):
        if not isinstance(run, dict):
            parse_warnings.append(f"Run index {run_idx} is not a valid JSON object; skipped")
            continue

        # Extract tool name from run.tool.driver.name
        tool_obj = run.get("tool")
        if isinstance(tool_obj, dict):
            driver_obj = tool_obj.get("driver")
            if isinstance(driver_obj, dict):
                driver_name = driver_obj.get("name")
                if isinstance(driver_name, str) and driver_name.strip():
                    cleaned_tool_name = driver_name.strip()
                    if cleaned_tool_name not in tool_names:
                        tool_names.append(cleaned_tool_name)

        results = run.get("results")
        if results is None:
            continue

        if not isinstance(results, list):
            parse_warnings.append(f"Run index {run_idx} 'results' is not an array; skipped")
            continue

        run_results_count = len(results)
        if run_results_count > _MAX_RESULTS_PER_RUN:
            skipped_results = run_results_count - _MAX_RESULTS_PER_RUN
            parse_warnings.append(
                f"Run index {run_idx} contains {run_results_count} results exceeding limit "
                f"of {_MAX_RESULTS_PER_RUN}. Skipped {skipped_results} result(s)."
            )
            scanned_results = results[:_MAX_RESULTS_PER_RUN]
        else:
            scanned_results = results

        for res_idx, res in enumerate(scanned_results, start=1):
            total_results_scanned += 1
            if not isinstance(res, dict):
                if len(parse_warnings) < 50:
                    parse_warnings.append(
                        f"Run {run_idx} result {res_idx} is not a JSON object; skipped"
                    )
                continue

            # Evaluate 'kind'
            kind = res.get("kind")
            if isinstance(kind, str):
                kind_lower = kind.strip().lower()
                if kind_lower in _NON_VULNERABILITY_KINDS:
                    # Pass, notApplicable, or informational findings are not vulnerabilities
                    continue

            # Any kind is 'open', 'fail', or absent/unknown counts as a vulnerability
            vulnerabilities += 1

            # Evaluate severity / criticalness
            # Counts as critical: level='error' or properties.severity in critical set
            # Missing level is treated as 'warning', not critical
            is_critical = False

            level = res.get("level")
            if isinstance(level, str) and level.strip().lower() == "error":
                is_critical = True

            props = res.get("properties")
            if isinstance(props, dict):
                sev = props.get("severity")
                if isinstance(sev, str) and sev.strip().lower() in _CRITICAL_SEVERITIES:
                    is_critical = True
                
                # Check security-severity numeric score (e.g. CodeQL CVSS score >= 7.0)
                sec_sev = props.get("security-severity")
                if sec_sev is not None:
                    try:
                        score = float(sec_sev)
                        if score >= 7.0:
                            is_critical = True
                    except (ValueError, TypeError):
                        pass

            if is_critical:
                critical_vulnerabilities += 1

    tool_info = f" by {', '.join(tool_names)}" if tool_names else ""
    source_description = (
        f"SARIF report: {filename}{tool_info} "
        f"({vulnerabilities} vulnerabilities, {critical_vulnerabilities} critical "
        f"across {total_runs} run(s))"
    )

    return SarifParseResult(
        vulnerabilities=vulnerabilities,
        critical_vulnerabilities=critical_vulnerabilities,
        total_runs=total_runs,
        total_results_scanned=total_results_scanned,
        skipped_runs=skipped_runs,
        tool_names=tool_names,
        parse_warnings=parse_warnings,
        source_description=source_description,
    )
