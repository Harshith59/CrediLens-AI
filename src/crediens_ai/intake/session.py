"""Stateless Smart Intake session evaluator.

Merges values from three possible sources in priority order:
1. User manual overrides / confirmed edits (highest priority)
2. Document extraction metrics (from extract_service_documents)
3. Guided question answers (mapped via QuestionMapper)

Never invents missing values, never treats unknown information as normal or zero,
and enforces hard blockers for TECHNICAL_EVIDENCE_ONLY / CANNOT_BE_INVENTED fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from .question_mapper import MappedValue, QuestionMapper
from .registry import (
    FieldAccessibility,
    FieldIntakeConfig,
    InputType,
    get_intake_config,
)
from .validators import validate_bounded_numeric, validate_categorical


class FieldStatus(str, Enum):
    CONFIRMED = "confirmed"
    MISSING = "missing"
    BLOCKED = "blocked"
    INVALID = "invalid"


@dataclass
class IntakeFieldState:
    model_field: str
    label: str
    accessibility: FieldAccessibility
    input_type: InputType
    status: FieldStatus
    value: Any = None
    unit: Optional[str] = None
    source_label: Optional[str] = None
    source_kind: Optional[str] = None  # "document" | "question" | "manual" | None
    confidence: Optional[str] = None   # "high" | "medium" | "low" | None
    computation_trace: Optional[str] = None
    blocker_message: Optional[str] = None
    error: Optional[str] = None
    question: Optional[str] = None
    options: Optional[List[str]] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    doc_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_field": self.model_field,
            "label": self.label,
            "accessibility": self.accessibility.value,
            "input_type": self.input_type.value,
            "status": self.status.value,
            "value": self.value,
            "unit": self.unit,
            "source_label": self.source_label,
            "source_kind": self.source_kind,
            "confidence": self.confidence,
            "computation_trace": self.computation_trace,
            "blocker_message": self.blocker_message,
            "error": self.error,
            "question": self.question,
            "options": self.options,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "doc_sources": self.doc_sources,
        }


@dataclass
class IntakeReviewResult:
    industry: str
    risk_type: str
    fields: List[IntakeFieldState]
    model_input: Dict[str, Any]
    missing_fields: List[str]
    blocked_fields: List[str]
    invalid_fields: List[str]
    ready_to_submit: bool
    evidence_status: str  # "complete" | "partial" | "blocked"
    source_summary: Dict[str, int]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "industry": self.industry,
            "risk_type": self.risk_type,
            "fields": [f.to_dict() for f in self.fields],
            "model_input": self.model_input,
            "missing_fields": self.missing_fields,
            "blocked_fields": self.blocked_fields,
            "invalid_fields": self.invalid_fields,
            "ready_to_submit": self.ready_to_submit,
            "evidence_status": self.evidence_status,
            "source_summary": self.source_summary,
            "warnings": self.warnings,
        }


def _validate_direct_value(cfg: FieldIntakeConfig, raw_value: Any) -> tuple[bool, Any, Optional[str]]:
    """Validate a direct/override value against a FieldIntakeConfig."""
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return False, None, "Value cannot be blank."

    if cfg.input_type == InputType.RADIO and cfg.options:
        matched = validate_categorical(str(raw_value), cfg.options)
        if matched is None:
            return False, None, f"Value must be one of: {', '.join(cfg.options)}."
        return True, matched, None

    try:
        num = float(str(raw_value).replace(",", "").strip())
    except (TypeError, ValueError):
        return False, None, "Value must be a valid number."

    ok, err = validate_bounded_numeric(num, cfg.min_val, cfg.max_val)
    if not ok:
        return False, None, err
    final_val: Any = int(num) if num == math.floor(num) else num
    return True, final_val, None


class IntakeSession:
    """Stateless evaluator that builds an IntakeReviewResult from partial inputs."""

    def __init__(self, mapper: Optional[QuestionMapper] = None) -> None:
        self._mapper = mapper or QuestionMapper()

    def evaluate(
        self,
        industry: str,
        risk_type: str,
        *,
        extracted_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
        question_answers: Optional[Dict[str, Any]] = None,
        manual_overrides: Optional[Dict[str, Any]] = None,
    ) -> IntakeReviewResult:
        ind = industry.upper()
        rt = risk_type.upper()
        configs = get_intake_config(ind, rt)
        if not configs:
            raise ValueError(f"Unsupported risk service: {ind}/{rt}")

        extracted = extracted_metrics or {}
        answers = question_answers or {}
        overrides = manual_overrides or {}

        mapped_by_field: Dict[str, MappedValue] = {}
        if answers:
            for item in self._mapper.map_answers(ind, rt, answers):
                mapped_by_field[item.model_field] = item

        field_states: List[IntakeFieldState] = []
        model_input: Dict[str, Any] = {}
        missing_fields: List[str] = []
        blocked_fields: List[str] = []
        invalid_fields: List[str] = []
        warnings: List[str] = []
        source_counts = {"document": 0, "question": 0, "manual": 0}

        for cfg in configs:
            fname = cfg.model_field
            is_hard_blocked_type = cfg.accessibility in (
                FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
                FieldAccessibility.CANNOT_BE_INVENTED,
            )

            # 1. Manual override (not allowed for hard-blocked fields unless evidence exists)
            if fname in overrides and overrides[fname] is not None and str(overrides[fname]).strip() != "":
                if is_hard_blocked_type:
                    warnings.append(
                        f"'{cfg.label}' cannot be entered manually and requires technical evidence."
                    )
                else:
                    ok, val, err = _validate_direct_value(cfg, overrides[fname])
                    if ok:
                        model_input[fname] = val
                        source_counts["manual"] += 1
                        field_states.append(IntakeFieldState(
                            model_field=fname,
                            label=cfg.label,
                            accessibility=cfg.accessibility,
                            input_type=cfg.input_type,
                            status=FieldStatus.CONFIRMED,
                            value=val,
                            unit=cfg.unit,
                            source_label="You entered this value",
                            source_kind="manual",
                            confidence="high",
                            question=cfg.question,
                            options=cfg.options,
                            min_val=cfg.min_val,
                            max_val=cfg.max_val,
                            doc_sources=list(cfg.doc_sources),
                        ))
                        continue
                    else:
                        invalid_fields.append(fname)
                        field_states.append(IntakeFieldState(
                            model_field=fname,
                            label=cfg.label,
                            accessibility=cfg.accessibility,
                            input_type=cfg.input_type,
                            status=FieldStatus.INVALID,
                            value=None,
                            unit=cfg.unit,
                            error=err,
                            question=cfg.question,
                            options=cfg.options,
                            min_val=cfg.min_val,
                            max_val=cfg.max_val,
                            doc_sources=list(cfg.doc_sources),
                        ))
                        continue

            # 2. Document extraction evidence
            ext_record = extracted.get(fname)
            if ext_record and ext_record.get("value") is not None:
                ok, val, err = _validate_direct_value(cfg, ext_record["value"])
                if ok:
                    ev_list = ext_record.get("evidence") or []
                    first_ev = ev_list[0] if ev_list else {}
                    src_file = (
                        first_ev.get("source_document")
                        or first_ev.get("file")
                        or "uploaded document"
                    )
                    src_loc = (
                        first_ev.get("source_location")
                        or first_ev.get("location")
                        or ""
                    )
                    loc_suffix = f", {src_loc}" if src_loc else ""
                    raw_conf = first_ev.get("confidence", "high")
                    if isinstance(raw_conf, dict):
                        conf = str(raw_conf.get("level", "high")).lower()
                    else:
                        conf = str(raw_conf).lower()
                    model_input[fname] = val
                    source_counts["document"] += 1
                    field_states.append(IntakeFieldState(
                        model_field=fname,
                        label=cfg.label,
                        accessibility=cfg.accessibility,
                        input_type=cfg.input_type,
                        status=FieldStatus.CONFIRMED,
                        value=val,
                        unit=cfg.unit,
                        source_label=f"Extracted from {src_file}{loc_suffix}",
                        source_kind="document",
                        confidence=str(conf),
                        question=cfg.question,
                        options=cfg.options,
                        min_val=cfg.min_val,
                        max_val=cfg.max_val,
                        doc_sources=list(cfg.doc_sources),
                    ))
                    continue

            # 3. Guided question answer
            mapped = mapped_by_field.get(fname)
            if mapped is not None:
                if mapped.is_valid and mapped.value is not None:
                    model_input[fname] = mapped.value
                    source_counts["question"] += 1
                    src_label = (
                        f"Computed from your answer: {cfg.question}"
                        if mapped.computation_trace
                        else mapped.source_label
                    )
                    field_states.append(IntakeFieldState(
                        model_field=fname,
                        label=cfg.label,
                        accessibility=cfg.accessibility,
                        input_type=cfg.input_type,
                        status=FieldStatus.CONFIRMED,
                        value=mapped.value,
                        unit=cfg.unit,
                        source_label=src_label,
                        source_kind="question",
                        confidence="high",
                        computation_trace=mapped.computation_trace,
                        question=cfg.question,
                        options=cfg.options,
                        min_val=cfg.min_val,
                        max_val=cfg.max_val,
                        doc_sources=list(cfg.doc_sources),
                    ))
                    continue
                else:
                    invalid_fields.append(fname)
                    field_states.append(IntakeFieldState(
                        model_field=fname,
                        label=cfg.label,
                        accessibility=cfg.accessibility,
                        input_type=cfg.input_type,
                        status=FieldStatus.INVALID,
                        value=None,
                        unit=cfg.unit,
                        error=mapped.error,
                        question=cfg.question,
                        options=cfg.options,
                        min_val=cfg.min_val,
                        max_val=cfg.max_val,
                        doc_sources=list(cfg.doc_sources),
                    ))
                    continue

            # 4. Neither present -> BLOCKED or MISSING
            if is_hard_blocked_type:
                blocked_fields.append(fname)
                field_states.append(IntakeFieldState(
                    model_field=fname,
                    label=cfg.label,
                    accessibility=cfg.accessibility,
                    input_type=cfg.input_type,
                    status=FieldStatus.BLOCKED,
                    value=None,
                    unit=cfg.unit,
                    blocker_message=cfg.blocker_message,
                    question=cfg.question,
                    options=cfg.options,
                    min_val=cfg.min_val,
                    max_val=cfg.max_val,
                    doc_sources=list(cfg.doc_sources),
                ))
            else:
                missing_fields.append(fname)
                field_states.append(IntakeFieldState(
                    model_field=fname,
                    label=cfg.label,
                    accessibility=cfg.accessibility,
                    input_type=cfg.input_type,
                    status=FieldStatus.MISSING,
                    value=None,
                    unit=cfg.unit,
                    blocker_message=cfg.blocker_message,
                    question=cfg.question,
                    options=cfg.options,
                    min_val=cfg.min_val,
                    max_val=cfg.max_val,
                    doc_sources=list(cfg.doc_sources),
                ))

        ready = not missing_fields and not blocked_fields and not invalid_fields
        if ready:
            evidence_status = "complete"
        elif blocked_fields:
            evidence_status = "blocked"
        else:
            evidence_status = "partial"

        return IntakeReviewResult(
            industry=ind,
            risk_type=rt,
            fields=field_states,
            model_input=model_input,
            missing_fields=missing_fields,
            blocked_fields=blocked_fields,
            invalid_fields=invalid_fields,
            ready_to_submit=ready,
            evidence_status=evidence_status,
            source_summary=source_counts,
            warnings=warnings,
        )
