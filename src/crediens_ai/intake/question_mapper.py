"""Question mapper — transforms raw guided-question answers into validated model inputs.

The QuestionMapper is stateless.  It reads the IntakeFieldRegistry to know
how each field should be transformed, then applies the appropriate validator
or transformer.  It never invents values and never sets defaults for blank
or invalid answers.

IMPORTANT: READONLY fields (TECHNICAL_EVIDENCE_ONLY / CANNOT_BE_INVENTED)
are silently skipped — they cannot be populated from a questionnaire.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .registry import (
    FieldAccessibility,
    FieldIntakeConfig,
    InputType,
    get_intake_config,
)
from .validators import (
    parse_currency,
    parse_percentage,
    transform_date_to_days,
    transform_month_year_to_months,
    transform_year_to_age,
    validate_bounded_numeric,
    validate_categorical,
)


@dataclass
class MappedValue:
    """A single field that has been successfully (or unsuccessfully) mapped
    from a raw question answer to a validated model-ready value."""

    model_field: str
    value: Any
    """The final validated model-ready value, or None if mapping failed."""

    source_label: str
    """Human-readable description of how this value was obtained.
    Always 'Your answer' for question-mapped values."""

    computation_trace: Optional[str] = None
    """Human-readable description of the transformation applied
    (e.g. 'Year 2010 → 14 years as of today')."""

    raw_answer: Any = None
    """The original raw answer provided by the user, before transformation."""

    is_valid: bool = True
    """False when the raw answer could not be transformed/validated."""

    error: Optional[str] = None
    """Human-readable error explanation when is_valid is False."""


class QuestionMapper:
    """Maps guided question answers to validated model-ready feature values.

    Usage::

        mapper = QuestionMapper()
        results = mapper.map_answers("BANKING", "CREDIT", {
            "income": "$90,000",
            "loan_amount": "50000",
            "credit_history": "Good",
            "existing_debt": "20000",
            "employment_years": "10",
        })
    """

    def map_answers(
        self,
        industry: str,
        risk_type: str,
        answers: Dict[str, Any],
    ) -> List[MappedValue]:
        """Map a dict of ``{model_field: raw_answer}`` to validated MappedValues.

        Rules:
        - Only processes fields present in *answers* (never invents missing ones).
        - Skips READONLY fields entirely (blocked fields cannot come from questions).
        - Returns one MappedValue per entry in *answers* (valid or invalid).
        """
        configs = {cfg.model_field: cfg for cfg in get_intake_config(industry, risk_type)}
        results: List[MappedValue] = []

        for model_field, raw_answer in answers.items():
            cfg = configs.get(model_field)
            if cfg is None:
                # Field not recognised for this service — skip silently
                continue
            if cfg.input_type == InputType.READONLY:
                # Hard-blocked field — cannot come from a questionnaire
                continue
            results.append(self._map_single(cfg, raw_answer))

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _map_single(self, cfg: FieldIntakeConfig, raw_answer: Any) -> MappedValue:
        """Map and validate a single field answer."""

        # Blank / None answers are always invalid
        if raw_answer is None or (isinstance(raw_answer, str) and not raw_answer.strip()):
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw_answer,
                is_valid=False,
                error="No answer was provided.",
            )

        input_type = cfg.input_type

        if input_type == InputType.CURRENCY:
            return self._map_currency(cfg, raw_answer)

        if input_type == InputType.SLIDER:
            return self._map_slider(cfg, raw_answer)

        if input_type == InputType.NUMBER:
            return self._map_number(cfg, raw_answer)

        if input_type == InputType.RADIO:
            return self._map_radio(cfg, raw_answer)

        if input_type == InputType.DATE:
            return self._map_date(cfg, raw_answer)

        if input_type == InputType.YEAR:
            return self._map_year(cfg, raw_answer)

        if input_type == InputType.MONTH_YEAR:
            return self._map_month_year(cfg, raw_answer)

        # READONLY was already filtered above; this branch should not be reached
        return MappedValue(
            model_field=cfg.model_field,
            value=None,
            source_label="Your answer",
            raw_answer=raw_answer,
            is_valid=False,
            error=f"Input type '{input_type}' is not supported for question mapping.",
        )

    # -- type-specific mappers -------------------------------------------

    def _map_currency(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        value = parse_currency(str(raw) if not isinstance(raw, str) else raw)
        if value is None:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error="Could not parse as a currency amount.",
            )
        ok, err = validate_bounded_numeric(value, cfg.min_val, cfg.max_val)
        if not ok:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=err,
            )
        # Return as int if the value is a whole number
        final: Any = int(value) if value == math.floor(value) else value
        return MappedValue(
            model_field=cfg.model_field,
            value=final,
            source_label="Your answer",
            raw_answer=raw,
            is_valid=True,
        )

    def _map_slider(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        pct = parse_percentage(raw if isinstance(raw, str) else str(raw))
        if pct is None:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error="Could not parse as a percentage value.",
            )
        min_v = cfg.min_val if cfg.min_val is not None else 0.0
        max_v = cfg.max_val if cfg.max_val is not None else 100.0
        clamped = max(min_v, min(max_v, pct))
        return MappedValue(
            model_field=cfg.model_field,
            value=clamped,
            source_label="Your answer",
            raw_answer=raw,
            is_valid=True,
        )

    def _map_number(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        try:
            value = float(str(raw).replace(",", "").strip())
        except (ValueError, TypeError):
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error="Could not parse as a number.",
            )
        ok, err = validate_bounded_numeric(value, cfg.min_val, cfg.max_val)
        if not ok:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=err,
            )
        final: Any = int(value) if value == math.floor(value) else value
        return MappedValue(
            model_field=cfg.model_field,
            value=final,
            source_label="Your answer",
            raw_answer=raw,
            is_valid=True,
        )

    def _map_radio(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        if not cfg.options:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error="No options defined for this radio field.",
            )
        matched = validate_categorical(str(raw), cfg.options)
        if matched is None:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=f"Answer must be one of: {', '.join(cfg.options)}.",
            )
        return MappedValue(
            model_field=cfg.model_field,
            value=matched,
            source_label="Your answer",
            raw_answer=raw,
            is_valid=True,
        )

    def _map_date(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        days = transform_date_to_days(str(raw))
        if days is None:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=(
                    "Could not parse date. Enter a valid past date in YYYY-MM-DD format "
                    "(e.g. 2024-06-15)."
                ),
            )
        ok, err = validate_bounded_numeric(days, cfg.min_val, cfg.max_val)
        if not ok:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=err,
            )
        from datetime import date as _date
        trace = (
            f"Date {raw} → {days} day(s) elapsed as of {_date.today().isoformat()}."
        )
        return MappedValue(
            model_field=cfg.model_field,
            value=days,
            source_label="Your answer",
            computation_trace=trace,
            raw_answer=raw,
            is_valid=True,
        )

    def _map_year(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        try:
            year = int(str(raw).strip())
        except (ValueError, TypeError):
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error="Could not parse as a year (e.g. 2015).",
            )
        age = transform_year_to_age(year)
        if age is None:
            from datetime import date as _date
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=(
                    f"Year {year} is not plausible. "
                    f"Enter a year between 1850 and {_date.today().year}."
                ),
            )
        ok, err = validate_bounded_numeric(age, cfg.min_val, cfg.max_val)
        if not ok:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=err,
            )
        from datetime import date as _date
        trace = f"Year {year} → {age} year(s) old as of {_date.today().year}."
        return MappedValue(
            model_field=cfg.model_field,
            value=age,
            source_label="Your answer",
            computation_trace=trace,
            raw_answer=raw,
            is_valid=True,
        )

    def _map_month_year(self, cfg: FieldIntakeConfig, raw: Any) -> MappedValue:
        months = transform_month_year_to_months(str(raw))
        if months is None:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=(
                    "Could not parse month/year. Enter MM/YYYY format "
                    "(e.g. 03/2020) for a past date."
                ),
            )
        ok, err = validate_bounded_numeric(months, cfg.min_val, cfg.max_val)
        if not ok:
            return MappedValue(
                model_field=cfg.model_field,
                value=None,
                source_label="Your answer",
                raw_answer=raw,
                is_valid=False,
                error=err,
            )
        from datetime import date as _date
        trace = f"{raw} → {months} month(s) ago as of {_date.today().strftime('%m/%Y')}."
        return MappedValue(
            model_field=cfg.model_field,
            value=months,
            source_label="Your answer",
            computation_trace=trace,
            raw_answer=raw,
            is_valid=True,
        )
