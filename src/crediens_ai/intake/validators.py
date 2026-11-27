"""Pure-function validators and value transformers for the Smart Intake system.

All functions here are stateless and have no I/O side-effects.
They transform and validate raw user answers before they are accepted
as model inputs.  They never invent values or return defaults for invalid input;
they return None to signal that the caller must treat the field as MISSING.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Date / time transforms
# ---------------------------------------------------------------------------

def transform_year_to_age(year: int) -> Optional[int]:
    """Convert an installation / purchase year to age in whole years.

    Returns None if *year* is implausible (before 1850, or after the current
    calendar year).  A year equal to the current year yields age 0.
    """
    today = date.today()
    current_year = today.year
    if not isinstance(year, int) or year < 1850 or year > current_year:
        return None
    return current_year - year


def transform_date_to_days(date_str: str) -> Optional[int]:
    """Convert an ISO 8601 date string (YYYY-MM-DD) to the number of days
    elapsed since that date (measured from today).

    Returns None if *date_str* is not a valid date, is in the future, or is
    more than 100 years in the past.
    """
    if not isinstance(date_str, str):
        return None
    date_str = date_str.strip()
    try:
        parsed = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return None
    today = date.today()
    if parsed > today:
        return None
    delta = today - parsed
    if delta.days > 365 * 100:
        return None
    return delta.days


def transform_month_year_to_months(month_year: str) -> Optional[int]:
    """Convert a MM/YYYY string to the number of whole months since that date.

    Returns None if *month_year* is not a valid MM/YYYY value or is in the
    future.  The result is always non-negative.
    """
    if not isinstance(month_year, str):
        return None
    month_year = month_year.strip()
    # Accept MM/YYYY or M/YYYY
    match = re.fullmatch(r"(\d{1,2})/(\d{4})", month_year)
    if not match:
        return None
    try:
        month = int(match.group(1))
        year = int(match.group(2))
    except ValueError:
        return None
    if not (1 <= month <= 12):
        return None
    today = date.today()
    if year > today.year or (year == today.year and month > today.month):
        return None
    months = (today.year - year) * 12 + (today.month - month)
    return max(0, months)


# ---------------------------------------------------------------------------
# Numeric validators
# ---------------------------------------------------------------------------

def validate_bounded_numeric(
    value: Union[int, float],
    min_val: Optional[float],
    max_val: Optional[float],
) -> Tuple[bool, Optional[str]]:
    """Validate that *value* is a finite number within [min_val, max_val].

    Returns (True, None) if valid, or (False, error_message) if not.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False, "Value must be a number."
    if not math.isfinite(f):
        return False, "Value must be a finite number (not NaN or infinity)."
    if min_val is not None and f < min_val:
        return False, f"Value must be at least {min_val}."
    if max_val is not None and f > max_val:
        return False, f"Value must be at most {max_val}."
    return True, None


# ---------------------------------------------------------------------------
# Categorical validator
# ---------------------------------------------------------------------------

def validate_categorical(value: str, options: list) -> Optional[str]:
    """Case-insensitive match of *value* against *options*.

    Returns the correctly-cased option from *options* if matched, or None.
    """
    if not isinstance(value, str):
        return None
    v = value.strip().casefold()
    for option in options:
        if option.casefold() == v:
            return option
    return None


# ---------------------------------------------------------------------------
# Currency parser
# ---------------------------------------------------------------------------

_CURRENCY_SYMBOLS = re.compile(r"[$£€¥₹\s]")
_SUFFIX_MULTIPLIERS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_currency(raw: str) -> Optional[float]:
    """Parse currency strings into a plain float.

    Handles:
    - Currency symbols ($, £, €, ¥, ₹)
    - Comma separators (90,000)
    - k/m/b suffixes (90k, 1.5m)
    - Negative values (-500)
    - Whitespace

    Returns None if the string cannot be parsed.
    """
    if not isinstance(raw, str):
        if isinstance(raw, (int, float)):
            v = float(raw)
            return v if math.isfinite(v) else None
        return None
    cleaned = _CURRENCY_SYMBOLS.sub("", raw).replace(",", "").strip().lower()
    if not cleaned:
        return None
    # Check for k/m/b suffix
    multiplier = 1.0
    if cleaned and cleaned[-1] in _SUFFIX_MULTIPLIERS:
        multiplier = _SUFFIX_MULTIPLIERS[cleaned[-1]]
        cleaned = cleaned[:-1].strip()
    try:
        result = float(cleaned) * multiplier
    except ValueError:
        return None
    if not math.isfinite(result):
        return None
    return result


# ---------------------------------------------------------------------------
# Percentage parser
# ---------------------------------------------------------------------------

def parse_percentage(raw: str) -> Optional[float]:
    """Parse percentage strings and return a float in [0.0, 100.0].

    Accepts:
    - '85%'  → 85.0
    - '85'   → 85.0  (assumed already in 0–100 range)
    - '0.85' → treated as already percentage if <= 1 and there's no % sign
                but we interpret it as 0.85 (not 85) for decimal form

    Specifically:
    - If raw ends with '%': strip it, parse, clamp to [0, 100]
    - If raw is numeric in [0, 1]: multiply by 100
    - If raw is numeric in (1, 100]: use as-is
    - Otherwise: return None
    """
    if not isinstance(raw, str):
        if isinstance(raw, (int, float)):
            v = float(raw)
            if not math.isfinite(v):
                return None
            if 0.0 <= v <= 1.0:
                return round(v * 100.0, 4)
            if 0.0 <= v <= 100.0:
                return float(v)
            return None
        return None
    cleaned = raw.strip()
    has_percent = cleaned.endswith("%")
    if has_percent:
        cleaned = cleaned[:-1].strip()
    try:
        v = float(cleaned.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    if has_percent:
        return max(0.0, min(100.0, v))
    # No % sign: heuristic interpretation
    if 0.0 <= v <= 1.0:
        return round(v * 100.0, 4)
    if 0.0 <= v <= 100.0:
        return float(v)
    return None
