"""Issue-tracker CSV analyzer for IT Project Risk (Jira, GitHub Issues, Linear).

Calculates ``bug_count`` and ``pending_tasks`` from row-level issue exports,
and returns a breakdown of distinct severity/priority labels so the user can
explicitly approve which labels count as ``critical_bugs``.
Never auto-assigns ``critical_bugs`` without a user-approved severity mapping.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

_MAX_ISSUE_CSV_BYTES = 5 * 1024 * 1024
_MAX_ISSUE_ROWS = 20_000

_TYPE_COLUMNS = {"issue_type", "type", "kind", "category", "tracker"}
_STATUS_COLUMNS = {"status", "state", "resolution", "stage"}
_SEVERITY_COLUMNS = {"severity", "priority", "level", "impact", "crit"}

_BUG_MARKERS = {"bug", "defect", "incident", "error", "fault"}
_DONE_MARKERS = {"done", "closed", "resolved", "completed", "cancelled", "canceled", "wontfix", "fixed"}


@dataclass(frozen=True)
class IssueCsvAnalysisResult:
    bug_count: Optional[int]
    critical_bugs: Optional[int]
    pending_tasks: Optional[int]
    total_rows: int
    severity_counts: Dict[str, int]
    available_severities: List[str]
    requires_severity_mapping: bool
    approved_severities: List[str] = field(default_factory=list)
    parse_warnings: List[str] = field(default_factory=list)
    source_description: str = ""


def _find_col(norm_cols: List[str], candidates: set[str]) -> Optional[int]:
    for idx, col in enumerate(norm_cols):
        if col in candidates:
            return idx
    for idx, col in enumerate(norm_cols):
        if any(c in col for c in candidates):
            return idx
    return None


def analyze_issue_csv(
    data: bytes,
    filename: str,
    *,
    approved_critical_severities: Optional[Sequence[str]] = None,
) -> IssueCsvAnalysisResult:
    """Analyze a Jira/GitHub/Linear issue CSV export.

    ``critical_bugs`` is only populated when ``approved_critical_severities``
    is explicitly provided by the user.
    """
    if len(data) > _MAX_ISSUE_CSV_BYTES:
        raise ValueError(f"{filename} exceeds the 5 MiB limit for issue CSVs.")

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")

    if not text.strip():
        raise ValueError(f"{filename} is empty.")

    sample = text[:4096]
    delimiter = ","
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except Exception:
        delimiter = ","

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header: Optional[List[str]] = None
    for row in reader:
        if any(cell.strip() for cell in row):
            header = row
            break
    if not header:
        raise ValueError(f"{filename} has no header row.")

    norm_cols = [c.strip().lower().replace(" ", "_") for c in header]
    type_idx = _find_col(norm_cols, _TYPE_COLUMNS)
    status_idx = _find_col(norm_cols, _STATUS_COLUMNS)
    sev_idx = _find_col(norm_cols, _SEVERITY_COLUMNS)

    if type_idx is None and status_idx is None and sev_idx is None:
        raise ValueError(f"{filename} does not contain recognizable issue columns (type, status, or severity/priority).")

    total_rows = 0
    open_bugs = 0
    pending_tasks = 0
    severity_counts: Dict[str, int] = {}
    warnings: List[str] = []

    for row in reader:
        if not any(cell.strip() for cell in row):
            continue
        if total_rows >= _MAX_ISSUE_ROWS:
            warnings.append(f"Row limit ({_MAX_ISSUE_ROWS}) reached; remaining rows skipped.")
            break
        total_rows += 1

        status_val = row[status_idx].strip().casefold() if status_idx is not None and status_idx < len(row) else ""
        is_open = not any(marker in status_val for marker in _DONE_MARKERS) if status_idx is not None else True

        type_val = row[type_idx].strip().casefold() if type_idx is not None and type_idx < len(row) else ""
        is_bug = any(marker in type_val for marker in _BUG_MARKERS) if type_idx is not None else False

        if is_open:
            pending_tasks += 1
            if is_bug or (type_idx is None and sev_idx is not None):
                open_bugs += 1
                if sev_idx is not None and sev_idx < len(row):
                    sev_label = row[sev_idx].strip() or "Unspecified"
                    severity_counts[sev_label] = severity_counts.get(sev_label, 0) + 1

    available_severities = sorted(severity_counts.keys())
    approved_list = [s.strip() for s in (approved_critical_severities or []) if s and s.strip()]
    critical_bugs: Optional[int] = None
    requires_mapping = bool(available_severities) and not approved_list

    if approved_list:
        approved_cf = {s.casefold() for s in approved_list}
        critical_bugs = sum(
            cnt for label, cnt in severity_counts.items() if label.casefold() in approved_cf
        )

    return IssueCsvAnalysisResult(
        bug_count=open_bugs if (type_idx is not None or sev_idx is not None) else None,
        critical_bugs=critical_bugs,
        pending_tasks=pending_tasks if status_idx is not None else None,
        total_rows=total_rows,
        severity_counts=severity_counts,
        available_severities=available_severities,
        requires_severity_mapping=requires_mapping,
        approved_severities=approved_list,
        parse_warnings=warnings,
        source_description=f"Issue CSV: {filename} ({total_rows} rows)",
    )
