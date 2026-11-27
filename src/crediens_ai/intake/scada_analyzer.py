"""IoT / SCADA time-series CSV analyzer for Manufacturing Equipment Risk.

Aggregates multi-row sensor exports into ``vibration`` (mm/s) and
``temperature`` (°C) using worst-case (maximum) readings, with explicit
unit normalization (°F -> °C, in/s -> mm/s) and computation traces.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

_MAX_SCADA_BYTES = 5 * 1024 * 1024
_MAX_SCADA_ROWS = 50_000

_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


@dataclass(frozen=True)
class ScadaAnalysisResult:
    vibration: Optional[float]
    temperature: Optional[float]
    vibration_trace: Optional[str]
    temperature_trace: Optional[str]
    rows_processed: int
    parse_warnings: List[str] = field(default_factory=list)


def _extract_num(raw: str) -> Optional[float]:
    m = _NUM_RE.search(raw.strip())
    if not m:
        return None
    try:
        v = float(m.group(0))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def analyze_scada_csv(data: bytes, filename: str) -> ScadaAnalysisResult:
    """Aggregate time-series vibration and temperature columns from a SCADA/IoT CSV."""
    if len(data) > _MAX_SCADA_BYTES:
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
    vib_idx: Optional[int] = None
    temp_idx: Optional[int] = None
    vib_in_per_sec = False
    temp_fahrenheit = False

    for idx, col in enumerate(norm_cols):
        if vib_idx is None and ("vib" in col or "vibration" in col):
            vib_idx = idx
            if "in_s" in col or "ips" in col or "inch" in col:
                vib_in_per_sec = True
        if temp_idx is None and ("temp" in col or "temperature" in col):
            temp_idx = idx
            if col.endswith("_f") or "fahrenheit" in col or "deg_f" in col or "(f)" in header[idx].lower():
                temp_fahrenheit = True

    if vib_idx is None and temp_idx is None:
        raise ValueError(f"{filename} has no vibration or temperature time-series columns.")

    vib_vals: List[float] = []
    temp_vals: List[float] = []
    rows_processed = 0
    warnings: List[str] = []

    for row in reader:
        if not any(c.strip() for c in row):
            continue
        if rows_processed >= _MAX_SCADA_ROWS:
            warnings.append(f"Row limit ({_MAX_SCADA_ROWS}) reached; truncated.")
            break
        rows_processed += 1

        if vib_idx is not None and vib_idx < len(row):
            v = _extract_num(row[vib_idx])
            if v is not None and v >= 0:
                if vib_in_per_sec or "in/s" in row[vib_idx].lower():
                    v = round(v * 25.4, 4)
                vib_vals.append(v)

        if temp_idx is not None and temp_idx < len(row):
            t = _extract_num(row[temp_idx])
            if t is not None:
                if temp_fahrenheit or "°f" in row[temp_idx].lower() or row[temp_idx].strip().lower().endswith("f"):
                    t = round((t - 32.0) * 5.0 / 9.0, 2)
                if t >= 0:
                    temp_vals.append(t)

    vibration = round(max(vib_vals), 3) if vib_vals else None
    temperature = round(max(temp_vals), 2) if temp_vals else None

    vib_trace = (
        f"Max of {len(vib_vals)} reading(s) in {filename}"
        + (" (converted in/s -> mm/s)" if vib_in_per_sec else "")
        if vibration is not None
        else None
    )
    temp_trace = (
        f"Max of {len(temp_vals)} reading(s) in {filename}"
        + (" (converted °F -> °C)" if temp_fahrenheit else "")
        if temperature is not None
        else None
    )

    return ScadaAnalysisResult(
        vibration=vibration,
        temperature=temperature,
        vibration_trace=vib_trace,
        temperature_trace=temp_trace,
        rows_processed=rows_processed,
        parse_warnings=warnings,
    )
