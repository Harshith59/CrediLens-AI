from __future__ import annotations

from typing import Any


_CATEGORY_LABELS = {
    "IT_PROJECT": "IT project and software risk",
    "BUSINESS_OPERATIONAL": "Business and operational risk",
    "FINANCIAL_CREDIT": "Financial and credit analysis",
    "RESUME_JOB": "Resume and job-description analysis",
}


def detect_analysis_category(report: dict[str, Any]) -> dict[str, Any]:
    """Suggest a category from scan structure without routing to unsupported engines."""
    filenames = [
        str(name).casefold()
        for name in report.get("uploaded_filenames", [])
        + report.get("files_analyzed", [])
    ]
    project = report.get("project_structure", {})
    metrics = report.get("metrics", {})
    documented_project_metrics = [
        name
        for name, value in metrics.items()
        if isinstance(value, dict) and value.get("value") is not None
    ]
    if (
        project.get("has_source_code")
        or project.get("has_dependency_manifest")
        or len(documented_project_metrics) >= 2
    ):
        evidence = []
        if project.get("has_source_code"):
            evidence.append("source files")
        if project.get("has_dependency_manifest"):
            evidence.append("a software dependency manifest")
        if len(documented_project_metrics) >= 2:
            evidence.append("multiple explicitly labelled project metrics")
        return {
            "category": "IT_PROJECT",
            "label": _CATEGORY_LABELS["IT_PROJECT"],
            "confidence": "HIGH",
            "requires_confirmation": False,
            "supported": True,
            "reason": f"Detected {', '.join(evidence)} in the supplied files.",
        }

    hints = {
        "FINANCIAL_CREDIT": ("credit", "loan", "financial", "bank-statement"),
        "BUSINESS_OPERATIONAL": ("operations", "operational", "supplier", "continuity", "incident"),
        "RESUME_JOB": ("resume", "curriculum-vitae", "cv.", "job-description", "job_description"),
    }
    matches = [
        category
        for category, terms in hints.items()
        if any(term in filename for filename in filenames for term in terms)
    ]
    if len(matches) == 1:
        category = matches[0]
        return {
            "category": "UNCERTAIN",
            "suggested_category": category,
            "label": "Please confirm the analysis type",
            "confidence": "LOW",
            "requires_confirmation": True,
            "supported": False,
            "reason": (
                f"The filename suggests {_CATEGORY_LABELS[category]}, but filename evidence "
                "alone is not reliable enough to select an analysis engine."
            ),
        }

    return {
        "category": "UNCERTAIN",
        "suggested_category": None,
        "label": "Please choose the analysis type",
        "confidence": "LOW",
        "requires_confirmation": True,
        "supported": False,
        "reason": (
            "The supplied files do not contain enough supported project structure to select "
            "an analysis engine automatically."
        ),
    }


def category_options() -> list[dict[str, Any]]:
    return [
        {
            "category": category,
            "label": label,
            "supported_for_uploads": category == "IT_PROJECT",
        }
        for category, label in _CATEGORY_LABELS.items()
    ]
