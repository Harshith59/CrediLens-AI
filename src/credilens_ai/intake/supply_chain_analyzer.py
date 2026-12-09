"""Supply chain PO / delivery / inventory CSV analyzer.

Computes:
- ``supplier_reliability`` (% on-time deliveries)
- ``delivery_delay`` (average days late, >= 0)
- ``supplier_concentration`` (top supplier share of spend or orders, 0-100%)
- ``inventory_level`` (current vs target stock %, 0-100%)
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

_MAX_SC_BYTES = 5 * 1024 * 1024
_MAX_SC_ROWS = 20_000

_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d")


@dataclass(frozen=True)
class SupplyChainCsvResult:
    supplier_reliability: Optional[float]
    delivery_delay: Optional[float]
    inventory_level: Optional[float]
    supplier_concentration: Optional[float]
    rows_processed: int
    parse_warnings: List[str] = field(default_factory=list)


def _parse_date(raw: str) -> Optional[datetime]:
    s = raw.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _parse_float(raw: str) -> Optional[float]:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    if not cleaned:
        return None
    try:
        v = float(cleaned)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def analyze_supply_chain_csv(data: bytes, filename: str) -> SupplyChainCsvResult:
    """Calculate supply chain metrics from a PO, delivery, or inventory CSV."""
    if len(data) > _MAX_SC_BYTES:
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

    def find_col(terms: tuple[str, ...]) -> Optional[int]:
        for idx, c in enumerate(norm_cols):
            if any(t in c for t in terms):
                return idx
        return None

    supplier_idx = find_col(("supplier", "vendor"))
    spend_idx = find_col(("spend", "amount", "cost", "value", "total"))
    delay_idx = find_col(("delay_days", "days_late", "delivery_delay", "delay"))
    promised_idx = find_col(("promised", "expected", "due_date"))
    actual_idx = find_col(("actual", "delivered", "received_date"))
    ontime_idx = find_col(("on_time", "ontime", "otif"))
    stock_idx = find_col(("current_stock", "on_hand", "stock_qty", "inventory_qty"))
    target_idx = find_col(("target_stock", "safety_stock", "par_level", "target_qty"))

    if all(i is None for i in (supplier_idx, delay_idx, promised_idx, ontime_idx, stock_idx)):
        raise ValueError(f"{filename} does not contain supply-chain columns.")

    delays: List[float] = []
    ontime_flags: List[bool] = []
    supplier_weights: Dict[str, float] = {}
    inv_ratios: List[float] = []
    rows_processed = 0
    warnings: List[str] = []

    for row in reader:
        if not any(c.strip() for c in row):
            continue
        if rows_processed >= _MAX_SC_ROWS:
            warnings.append(f"Row limit ({_MAX_SC_ROWS}) reached; truncated.")
            break
        rows_processed += 1

        # Delay & on-time calculation
        row_delay: Optional[float] = None
        if delay_idx is not None and delay_idx < len(row):
            d = _parse_float(row[delay_idx])
            if d is not None:
                row_delay = max(0.0, d)
        elif promised_idx is not None and actual_idx is not None and promised_idx < len(row) and actual_idx < len(row):
            p_dt = _parse_date(row[promised_idx])
            a_dt = _parse_date(row[actual_idx])
            if p_dt and a_dt:
                row_delay = max(0.0, float((a_dt - p_dt).days))

        if row_delay is not None:
            delays.append(row_delay)
            ontime_flags.append(row_delay == 0.0)
        elif ontime_idx is not None and ontime_idx < len(row):
            flag = row[ontime_idx].strip().lower()
            if flag in {"1", "true", "yes", "y", "on_time", "on time"}:
                ontime_flags.append(True)
            elif flag in {"0", "false", "no", "n", "late", "delayed"}:
                ontime_flags.append(False)

        # Supplier concentration
        if supplier_idx is not None and supplier_idx < len(row):
            sup = row[supplier_idx].strip()
            if sup:
                weight = 1.0
                if spend_idx is not None and spend_idx < len(row):
                    s_val = _parse_float(row[spend_idx])
                    if s_val is not None and s_val > 0:
                        weight = s_val
                supplier_weights[sup] = supplier_weights.get(sup, 0.0) + weight

        # Inventory level %
        if stock_idx is not None and target_idx is not None and stock_idx < len(row) and target_idx < len(row):
            cur = _parse_float(row[stock_idx])
            tgt = _parse_float(row[target_idx])
            if cur is not None and tgt is not None and tgt > 0:
                inv_ratios.append(max(0.0, min(100.0, (cur / tgt) * 100.0)))

    reliability = round(sum(1 for x in ontime_flags if x) / len(ontime_flags) * 100.0, 2) if ontime_flags else None
    avg_delay = round(sum(delays) / len(delays), 2) if delays else None
    inv_level = round(sum(inv_ratios) / len(inv_ratios), 2) if inv_ratios else None
    total_w = sum(supplier_weights.values())
    concentration = round(max(supplier_weights.values()) / total_w * 100.0, 2) if total_w > 0 else None

    return SupplyChainCsvResult(
        supplier_reliability=reliability,
        delivery_delay=avg_delay,
        inventory_level=inv_level,
        supplier_concentration=concentration,
        rows_processed=rows_processed,
        parse_warnings=warnings,
    )
