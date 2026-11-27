from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

_MAX_TRANSACTION_BYTES = 5 * 1024 * 1024
_MAX_ROWS = 10_000
_AMOUNT_COLUMNS = {"amount", "transaction_amount", "value", "debit", "credit", "sum"}
_DATE_COLUMNS = {"date", "transaction_date", "datetime", "posted_date", "value_date", "timestamp"}
_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %Y",
    "%d-%B-%Y",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
]


@dataclass
class TransactionAnalysisResult:
    transaction_amount: Optional[float]   # Latest/max transaction amount found
    velocity: Optional[int]               # Count of transactions in last 30 days
    total_transactions: int               # Total rows analyzed
    date_range_days: Optional[int]        # Span of dates in file
    amount_column_found: bool
    date_column_found: bool
    parse_warnings: list[str]
    source_description: str


def _parse_amount(raw: str) -> Optional[float]:
    """Parse amount strings: strip $,£,€ symbols, handle negatives, return absolute value."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None

    # Handle accounting parentheses notation e.g. (1,234.56) or ($500)
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()

    # Strip currency symbols
    s = re.sub(r"[\$£€¥₹₩]", "", s)
    # Strip currency alpha codes like USD, EUR, etc.
    s = re.sub(r"\b(USD|EUR|GBP|INR|CAD|AUD)\b", "", s, flags=re.IGNORECASE)
    # Remove commas
    s = s.replace(",", "")
    s = s.strip()

    if not s:
        return None

    try:
        val = float(s)
        return abs(val)
    except ValueError:
        # Check trailing minus sign: e.g. "500.00-"
        if s.endswith("-"):
            try:
                val = float("-" + s[:-1].strip())
                return abs(val)
            except ValueError:
                pass
        return None


def _parse_date(raw: str) -> Optional[date]:
    """Try multiple date formats, return parsed date or None."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None

    # Extract date portion if ISO string contains T or time
    date_part = s.split("T")[0].strip() if "T" in s else (s.split()[0].strip() if len(s) > 10 else s)

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
        if date_part != s:
            try:
                return datetime.strptime(date_part, fmt).date()
            except ValueError:
                pass

    return None


def analyze_transaction_csv(data: bytes, filename: str) -> TransactionAnalysisResult:
    """Analyze a transaction CSV to extract amount and velocity.

    For transaction_amount: use the absolute value of the largest transaction found.
    For velocity: count transactions within the last 30 days relative to
    the most recent date in the file (not today, to avoid skew from old files).

    Never invents values — returns None for fields that cannot be determined.
    Raises ValueError if data exceeds size limit.
    Does not raise on malformed rows — skips them with warnings.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("Transaction data must be provided as bytes")

    if len(data) > _MAX_TRANSACTION_BYTES:
        raise ValueError(
            f"Transaction file exceeds maximum size limit of {_MAX_TRANSACTION_BYTES} bytes "
            f"(got {len(data)} bytes)"
        )

    if not data or not data.strip():
        return TransactionAnalysisResult(
            transaction_amount=None,
            velocity=None,
            total_transactions=0,
            date_range_days=None,
            amount_column_found=False,
            date_column_found=False,
            parse_warnings=["Transaction CSV is empty"],
            source_description=f"Transaction CSV: {filename} (empty)",
        )

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("latin-1")
        except Exception as err:
            raise ValueError(f"Failed to decode transaction CSV bytes: {err}") from err

    # Delimiter sniffing
    sample = text[:4096]
    delimiter = ","
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample, delimiters=",\t;|")
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)

    # Locate header row
    header: Optional[list[str]] = None
    for row in reader:
        if any(cell.strip() for cell in row):
            header = row
            break

    if not header:
        return TransactionAnalysisResult(
            transaction_amount=None,
            velocity=None,
            total_transactions=0,
            date_range_days=None,
            amount_column_found=False,
            date_column_found=False,
            parse_warnings=["No header row found in transaction CSV"],
            source_description=f"Transaction CSV: {filename} (no header)",
        )

    norm_cols = [c.strip().lower().replace(" ", "_") for c in header]

    # Find amount column
    amount_col_idx: Optional[int] = None
    priority_amount = ["transaction_amount", "amount", "value", "debit", "credit", "sum"]
    for p in priority_amount:
        if p in norm_cols:
            amount_col_idx = norm_cols.index(p)
            break
    if amount_col_idx is None:
        for idx, col in enumerate(norm_cols):
            if any(target in col for target in _AMOUNT_COLUMNS):
                amount_col_idx = idx
                break

    # Find date column
    date_col_idx: Optional[int] = None
    priority_date = ["transaction_date", "date", "datetime", "posted_date", "value_date", "timestamp"]
    for p in priority_date:
        if p in norm_cols:
            date_col_idx = norm_cols.index(p)
            break
    if date_col_idx is None:
        for idx, col in enumerate(norm_cols):
            if any(target in col for target in _DATE_COLUMNS):
                date_col_idx = idx
                break

    amount_column_found = amount_col_idx is not None
    date_column_found = date_col_idx is not None

    parse_warnings: list[str] = []
    total_transactions = 0
    parsed_amounts: list[float] = []
    parsed_dates: list[date] = []

    row_index = 1
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue

        row_index += 1
        if total_transactions >= _MAX_ROWS:
            parse_warnings.append(
                f"CSV rows exceeded limit of {_MAX_ROWS}. "
                f"Analyzed only first {_MAX_ROWS} transactions."
            )
            break

        total_transactions += 1

        # Extract amount
        if amount_column_found:
            if amount_col_idx < len(row):
                amt = _parse_amount(row[amount_col_idx])
                if amt is not None:
                    parsed_amounts.append(amt)
                else:
                    if len(parse_warnings) < 30:
                        parse_warnings.append(
                            f"Row {row_index}: Could not parse amount '{row[amount_col_idx]}'"
                        )
            else:
                if len(parse_warnings) < 30:
                    parse_warnings.append(f"Row {row_index}: Missing amount column value")

        # Extract date
        if date_column_found:
            if date_col_idx < len(row):
                dt = _parse_date(row[date_col_idx])
                if dt is not None:
                    parsed_dates.append(dt)
                else:
                    if len(parse_warnings) < 30:
                        parse_warnings.append(
                            f"Row {row_index}: Could not parse date '{row[date_col_idx]}'"
                        )
            else:
                if len(parse_warnings) < 30:
                    parse_warnings.append(f"Row {row_index}: Missing date column value")

    # Determine largest transaction amount found
    transaction_amount: Optional[float] = None
    if amount_column_found and parsed_amounts:
        transaction_amount = max(parsed_amounts)

    # Determine 30-day velocity relative to the most recent date in file
    velocity: Optional[int] = None
    date_range_days: Optional[int] = None

    if date_column_found and parsed_dates:
        most_recent_date = max(parsed_dates)
        earliest_date = min(parsed_dates)
        date_range_days = (most_recent_date - earliest_date).days
        cutoff_date = most_recent_date - timedelta(days=30)
        velocity = sum(1 for d in parsed_dates if d >= cutoff_date)

    source_description = (
        f"Transaction CSV: {filename} ({total_transactions} rows, "
        f"max amount: {transaction_amount}, 30-day velocity: {velocity})"
    )

    return TransactionAnalysisResult(
        transaction_amount=transaction_amount,
        velocity=velocity,
        total_transactions=total_transactions,
        date_range_days=date_range_days,
        amount_column_found=amount_column_found,
        date_column_found=date_column_found,
        parse_warnings=parse_warnings,
        source_description=source_description,
    )
