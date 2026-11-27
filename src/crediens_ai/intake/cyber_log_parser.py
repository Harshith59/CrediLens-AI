"""Cyber security scan CSV and authentication log parsers.

Supports:
- Row-level vulnerability scanner CSVs (Nessus, Qualys, OpenVAS, Tenable, Snyk)
  -> ``vulnerabilities``, ``critical_vulnerabilities``
- Authentication / SIEM / Windows Event Log exports (.log, .txt, .csv)
  -> ``failed_logins``
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import List, Optional

_MAX_CYBER_BYTES = 5 * 1024 * 1024
_MAX_CYBER_ROWS = 50_000
_MAX_LOG_LINES = 100_000

_SEV_COLUMNS = {"severity", "risk", "risk_factor", "cvss", "cvss_score", "cvss_v3", "priority"}
_INFO_VALUES = {"info", "informational", "none", "0", "0.0"}
_CRITICAL_VALUES = {"critical", "crit", "4", "5", "blocker", "urgent"}

_FAILED_LOGIN_RE = re.compile(
    r"(?:failed\s+password|authentication\s+failure|invalid\s+user|"
    r"logon\s+failure|event\s*(?:id)?[:=\s]+4625\b|status[:=\s]+failed|"
    r"access\s+denied|login\s+failed|unsuccessful\s+login)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VulnCsvResult:
    vulnerabilities: int
    critical_vulnerabilities: int
    total_rows: int
    parse_warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AuthLogResult:
    failed_logins: int
    lines_scanned: int
    parse_warnings: List[str] = field(default_factory=list)


def parse_vulnerability_csv(data: bytes, filename: str) -> VulnCsvResult:
    """Parse a row-level vulnerability scanner CSV (Nessus/Qualys/OpenVAS/Snyk)."""
    if len(data) > _MAX_CYBER_BYTES:
        raise ValueError(f"{filename} exceeds the 5 MiB limit.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    if not text.strip():
        raise ValueError(f"{filename} is empty.")

    reader = csv.reader(io.StringIO(text))
    header: Optional[List[str]] = None
    for row in reader:
        if any(c.strip() for c in row):
            header = row
            break
    if not header:
        raise ValueError(f"{filename} has no header row.")

    norm_cols = [c.strip().lower().replace(" ", "_") for c in header]
    sev_idx: Optional[int] = None
    for idx, col in enumerate(norm_cols):
        if col in _SEV_COLUMNS or any(s in col for s in ("severity", "risk", "cvss")):
            sev_idx = idx
            break

    if sev_idx is None:
        raise ValueError(f"{filename} does not contain a severity, risk, or CVSS column.")

    vulns = 0
    critical = 0
    total_rows = 0
    warnings: List[str] = []

    for row in reader:
        if not any(c.strip() for c in row):
            continue
        if total_rows >= _MAX_CYBER_ROWS:
            warnings.append(f"Row limit ({_MAX_CYBER_ROWS}) reached; truncated.")
            break
        total_rows += 1
        if sev_idx >= len(row):
            continue
        raw_sev = row[sev_idx].strip()
        sev_cf = raw_sev.casefold()
        if not sev_cf or sev_cf in _INFO_VALUES:
            continue

        vulns += 1
        is_crit = sev_cf in _CRITICAL_VALUES
        if not is_crit:
            try:
                score = float(raw_sev)
                if score >= 9.0:
                    is_crit = True
            except ValueError:
                pass
        if is_crit:
            critical += 1

    return VulnCsvResult(
        vulnerabilities=vulns,
        critical_vulnerabilities=critical,
        total_rows=total_rows,
        parse_warnings=warnings,
    )


def parse_auth_log(data: bytes, filename: str) -> AuthLogResult:
    """Count failed login events in syslog / SSH / Windows Event Log exports."""
    if len(data) > _MAX_CYBER_BYTES:
        raise ValueError(f"{filename} exceeds the 5 MiB limit.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    if not text.strip():
        raise ValueError(f"{filename} is empty.")

    failed = 0
    scanned = 0
    warnings: List[str] = []
    for line in text.splitlines():
        if scanned >= _MAX_LOG_LINES:
            warnings.append(f"Line limit ({_MAX_LOG_LINES}) reached; truncated.")
            break
        if not line.strip():
            continue
        scanned += 1
        if _FAILED_LOGIN_RE.search(line):
            failed += 1

    return AuthLogResult(
        failed_logins=failed,
        lines_scanned=scanned,
        parse_warnings=warnings,
    )
