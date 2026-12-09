from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any


RISK_LEVELS = ("LOW", "MEDIUM", "HIGH")
_VALID_INTERVALS = {"day", "week", "month"}


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _period_start(timestamp: datetime, interval: str) -> date:
    current_date = timestamp.date()
    if interval == "day":
        return current_date
    if interval == "week":
        return current_date - timedelta(days=current_date.weekday())
    return current_date.replace(day=1)


def build_graph_payload(
    records: list[dict[str, Any]],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    interval: str = "month",
) -> dict[str, Any]:
    if interval not in _VALID_INTERVALS:
        raise ValueError(f"interval must be one of: {', '.join(sorted(_VALID_INTERVALS))}")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("start_date must be on or before end_date")

    filtered: list[tuple[dict[str, Any], datetime]] = []
    for record in records:
        timestamp = _parse_timestamp(record.get("timestamp"))
        if timestamp is None:
            timestamp = _parse_timestamp(record.get("audit", {}).get("timestamp"))
        if timestamp is None:
            continue
        if start_date is not None and timestamp.date() < start_date:
            continue
        if end_date is not None and timestamp.date() > end_date:
            continue
        filtered.append((record, timestamp))

    distribution_counts = {level: 0 for level in RISK_LEVELS}
    modules: dict[tuple[str, str], dict[str, Any]] = {}
    trend_periods: dict[str, dict[str, Any]] = {}
    feature_totals: dict[str, list[float]] = defaultdict(list)
    methods: set[str] = set()
    valid_assessments = 0

    for record, timestamp in filtered:
        industry = str(record.get("industry", "UNKNOWN"))
        risk_type = str(record.get("risk_type", "UNKNOWN"))
        risk_level = str(record.get("risk_level", "")).upper()
        scoring_method = str(record.get("scoring_method", "UNKNOWN")).upper()
        if scoring_method:
            methods.add(scoring_method)

        if risk_level in distribution_counts:
            valid_assessments += 1
            distribution_counts[risk_level] += 1
            module_key = (industry, risk_type)
            module = modules.setdefault(
                module_key,
                {
                    "industry": industry,
                    "risk_type": risk_type,
                    "assessment_count": 0,
                    "risk_levels": {level: 0 for level in RISK_LEVELS},
                    "scoring_methods": set(),
                },
            )
            module["assessment_count"] += 1
            module["risk_levels"][risk_level] += 1
            module["scoring_methods"].add(scoring_method)

            period = _period_start(timestamp, interval).isoformat()
            trend = trend_periods.setdefault(
                period,
                {"period": period, "assessment_count": 0, "risk_levels": {level: 0 for level in RISK_LEVELS}},
            )
            trend["assessment_count"] += 1
            trend["risk_levels"][risk_level] += 1

        explanations = record.get("explainability")
        local_explanation = (
            explanations.get("local", {})
            if isinstance(explanations, dict)
            else {}
        )
        if (
            scoring_method == "MODEL"
            and local_explanation.get("method") == "shap"
            and local_explanation.get("attribution_available") is True
        ):
            importance = local_explanation.get("feature_importance", {})
            if isinstance(importance, dict):
                for feature, value in importance.items():
                    if (
                        isinstance(feature, str)
                        and isinstance(value, (int, float))
                        and 0 <= value < float("inf")
                    ):
                        feature_totals[feature].append(float(value))

    sorted_modules = sorted(modules.values(), key=lambda item: (item["industry"], item["risk_type"]))
    comparison = [
        {
            **module,
            "scoring_methods": sorted(module["scoring_methods"]),
        }
        for module in sorted_modules
    ]
    heatmap = [
        {
            "industry": module["industry"],
            "risk_type": module["risk_type"],
            "assessment_count": module["assessment_count"],
            "risk_levels": module["risk_levels"],
        }
        for module in sorted_modules
    ]
    feature_importance = [
        {
            "feature": feature,
            "mean_absolute_contribution": sum(values) / len(values),
            "records_explained": len(values),
        }
        for feature, values in feature_totals.items()
    ]
    feature_importance.sort(
        key=lambda item: (-item["mean_absolute_contribution"], item["feature"])
    )

    return {
        "filters": {
            "start_date": start_date.isoformat() if start_date else None,
            "end_date": end_date.isoformat() if end_date else None,
            "interval": interval,
        },
        "record_count": len(filtered),
        "assessments_with_risk_level": valid_assessments,
        "scoring_methods": sorted(methods),
        "risk_distribution": {
            "status": "AVAILABLE" if valid_assessments else "NO_DATA",
            "total": valid_assessments,
            "items": [
                {"risk_level": level, "count": count}
                for level, count in distribution_counts.items()
                if count
            ],
        },
        "risk_comparison": {
            "status": "AVAILABLE" if comparison else "NO_DATA",
            "items": comparison,
            "note": "Counts are grouped by service. Risk policies may differ across services.",
        },
        "historical_trends": {
            "status": "AVAILABLE" if trend_periods else "NO_DATA",
            "interval": interval,
            "items": [
                trend_periods[period]
                for period in sorted(trend_periods)
            ],
        },
        "risk_severity_heatmap": {
            "status": "AVAILABLE" if heatmap else "NO_DATA",
            "risk_levels": list(RISK_LEVELS),
            "items": heatmap,
        },
        "feature_importance": {
            "status": "AVAILABLE" if feature_importance else "NO_DATA",
            "method": "mean_absolute_local_shap",
            "records_explained": max(
                (item["records_explained"] for item in feature_importance),
                default=0,
            ),
            "items": feature_importance,
            "note": (
                "Only persisted, available local SHAP values from model-scored assessments are included."
            ),
        },
    }
