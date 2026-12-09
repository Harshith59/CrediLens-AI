from __future__ import annotations

from io import BytesIO
from html import escape
from math import isfinite
from textwrap import fill
from typing import Any, Dict, List

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure


class ReportBuilder:
    """Build JSON, HTML, PNG, and PDF reports for assessment outputs."""

    @staticmethod
    def build_demo_json_report(
        *,
        industry: str,
        risk_type: str,
        inputs: Dict[str, Any],
        risk_probability: float,
        risk_level: str,
        decision: str,
        scoring_method: str,
        scoring_method_description: str,
        timestamp: str,
        recommendations: List[str],
        explanation: Dict[str, Any],
        source_context: str = "SYNTHETIC_DEMO",
        model_reasons: List[str] | None = None,
        fairness_audit: Dict[str, Any] | None = None,
        training_metrics: Dict[str, Any] | None = None,
        model_comparison: Dict[str, Any] | None = None,
        derived_factors: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        uploaded_project = source_context == "UPLOADED_PROJECT_EVIDENCE"
        return {
            "report_type": "PUBLIC_FILE_ANALYSIS" if uploaded_project else "PUBLIC_DEMO",
            "demo": True,
            "disclaimer": (
                (
                    "Preliminary project assessment using values supplied by the user after "
                    "file review. CrediLens does not verify that those values came from the "
                    "uploaded files. Do not use this result for consequential decisions."
                    if uploaded_project
                    else
                    "Synthetic demonstration only. Do not use this result for real-world "
                    "credit, fraud, safety, or other consequential decisions."
                )
            ),
            "data_source": (
                "User-supplied values after file review; source correspondence is not verified."
                if uploaded_project
                else "Synthetic demonstration inputs"
            ),
            "industry": industry,
            "risk_type": risk_type,
            "risk_probability": risk_probability,
            "risk_level": risk_level,
            "decision": decision,
            "scoring_method": scoring_method,
            "scoring_method_description": scoring_method_description,
            "timestamp": timestamp,
            "inputs": dict(inputs),
            "explanation": dict(explanation),
            "recommendations": list(recommendations),
            "model_reasons": list(model_reasons or []),
            "fairness_audit": dict(fairness_audit or {}),
            "training_metrics": dict(training_metrics or {}),
            "model_comparison": dict(model_comparison or {}),
            "derived_factors": list(derived_factors or []),
        }

    @staticmethod
    def build_json_report(assessment: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "assessment_id": assessment.get("audit_id"),
            "application_id": assessment.get("application_id"),
            "industry": assessment.get("industry"),
            "risk_type": assessment.get("risk_type"),
            "risk_probability": assessment.get("risk_probability"),
            "risk_level": assessment.get("risk_level"),
            "decision": assessment.get("decision"),
            "compliance_status": assessment.get("compliance_status"),
            "top_factors": assessment.get("top_factors", []),
            "model_version": assessment.get("model_version"),
            "scoring_method": assessment.get("scoring_method"),
            "timestamp": assessment.get("timestamp"),
            "governance": assessment.get("governance", {}),
            "fairness": assessment.get("fairness", {}),
        }

    @staticmethod
    def build_html_report(assessment: Dict[str, Any]) -> str:
        report = assessment
        return (
            "<html><body><h1>CrediLens AI Risk Report</h1>"
            f"<p><strong>Industry:</strong> {escape(str(report.get('industry', '')))}</p>"
            f"<p><strong>Risk Type:</strong> {escape(str(report.get('risk_type', '')))}</p>"
            f"<p><strong>Probability:</strong> {escape(str(report.get('risk_probability', '')))}</p>"
            f"<p><strong>Risk Level:</strong> {escape(str(report.get('risk_level', '')))}</p>"
            f"<p><strong>Decision:</strong> {escape(str(report.get('decision', '')))}</p>"
            f"<p><strong>Compliance:</strong> {escape(str(report.get('compliance_status', '')))}</p>"
            "</body></html>"
        )

    @staticmethod
    def build_png_report(assessment: Dict[str, Any]) -> bytes:
        figure = Figure(figsize=(10, 4.5), constrained_layout=True)
        canvas = FigureCanvasAgg(figure)
        score_axis, factors_axis = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})

        score = float(assessment.get("risk_probability", 0.0))
        risk_level = str(assessment.get("risk_level", "UNKNOWN"))
        score_axis.barh([risk_level], [score], color={"LOW": "#14804a", "MEDIUM": "#bd7500", "HIGH": "#c43737"}.get(risk_level, "#536579"))
        score_axis.set_xlim(0, 1)
        score_axis.set_xlabel("Risk score")
        score_axis.set_title("Assessment risk score")
        score_axis.text(min(score + 0.03, 0.78), 0, f"{score:.1%}", va="center", fontweight="bold")

        input_data = assessment.get("decision_trace", {}).get("input_snapshot", {}).get("data", {})
        factors = [
            (name, float(value))
            for name, value in input_data.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ][:8]
        if factors:
            names = [name for name, _ in reversed(factors)]
            values = [value for _, value in reversed(factors)]
            maximum = max(abs(value) for value in values) or 1.0
            normalized = [value / maximum for value in values]
            factors_axis.barh(names, normalized, color="#3674a5")
            factors_axis.set_xlim(min(-1.05, min(normalized) - 0.05), 1.05)
            factors_axis.set_xlabel("Relative input value (scaled)")
        else:
            factors_axis.text(0.5, 0.5, "No numeric input factors available", ha="center", va="center")
            factors_axis.set_axis_off()
        factors_axis.set_title("Numeric input indicators")
        figure.suptitle(
            f"{assessment.get('industry', '')} / {assessment.get('risk_type', '')} — "
            f"{assessment.get('decision', '')}"
        )

        output = BytesIO()
        canvas.print_png(output)
        return output.getvalue()

    @staticmethod
    def build_pdf_report(assessment: Dict[str, Any]) -> bytes:
        figure = Figure(figsize=(8.27, 11.69), constrained_layout=True)
        canvas = FigureCanvasPdf(figure)
        page = figure.add_subplot(111)
        page.set_axis_off()

        risk_probability = float(assessment.get("risk_probability", 0.0))
        risk_level = str(assessment.get("risk_level", "UNKNOWN"))
        method = str(assessment.get("scoring_method", "UNKNOWN"))
        industry = str(assessment.get("industry", ""))
        risk_type = str(assessment.get("risk_type", ""))
        decision = str(assessment.get("decision", ""))
        disclaimer = str(assessment.get("disclaimer", ""))
        data_source = str(assessment.get("data_source", ""))
        method_description = str(
            assessment.get("scoring_method_description")
            or assessment.get("method_description")
            or ""
        )
        decision_summary = {
            "HUMAN_REVIEW": "Policy calls for a qualified human review",
            "MONITOR": "Policy recommends monitoring",
            "APPROVE": "Policy thresholds did not trigger monitoring or human review",
        }.get(decision, decision)
        method_label = {
            "MODEL": "Trained model",
            "HEURISTIC": "Rule-based scoring",
        }.get(method, method)
        inputs = assessment.get("inputs")
        if not isinstance(inputs, dict):
            inputs = (
                assessment.get("decision_trace", {})
                .get("input_snapshot", {})
                .get("data", {})
            )
        if not isinstance(inputs, dict):
            inputs = {}
        recommendations = assessment.get("recommendations", [])
        if not isinstance(recommendations, list):
            recommendations = []

        page.text(0.02, 0.97, "CrediLens AI — Risk report", fontsize=18, fontweight="bold")
        page.text(0.02, 0.935, f"{industry} / {risk_type}", fontsize=12)
        if data_source:
            page.text(0.02, 0.91, f"Data source: {fill(data_source, width=110)}", fontsize=9)
        page.text(
            0.02,
            0.87,
            f"{risk_level} risk · {risk_probability:.1%} · {decision_summary}",
            fontsize=12,
            fontweight="bold",
        )
        page.text(
            0.02,
            0.835,
            f"Scoring method: {method_label}",
            fontsize=10,
        )
        if method_description:
            page.text(0.02, 0.805, fill(method_description, width=100), fontsize=9, va="top")

        score_axis = figure.add_axes([0.08, 0.66, 0.84, 0.065])
        score_axis.barh(
            [""],
            [risk_probability],
            color={"LOW": "#16804c", "MEDIUM": "#a86700", "HIGH": "#ba3434"}.get(
                risk_level.upper(), "#176a8a"
            ),
        )
        score_axis.set_xlim(0, 1)
        score_axis.set_yticks([])
        score_axis.set_xlabel("Risk score (0 to 1)")
        score_axis.spines[["top", "right", "left"]].set_visible(False)

        factors = [
            (str(name), float(value))
            for name, value in inputs.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isfinite(float(value))
        ][:8]
        page.text(0.02, 0.61, "Submitted numeric indicators", fontsize=12, fontweight="bold")
        page.text(
            0.02,
            0.585,
            "Values use different units and are not feature-importance scores.",
            fontsize=9,
        )
        if factors:
            factor_axis = figure.add_axes([0.16, 0.38, 0.76, 0.19])
            names = [name.replace("_", " ") for name, _ in reversed(factors)]
            values = [value for _, value in reversed(factors)]
            maximum = max((abs(value) for value in values), default=0.0) or 1.0
            bars = factor_axis.barh(names, [value / maximum for value in values], color="#3674a5")
            factor_axis.bar_label(
                bars,
                labels=[f"{value:g}" for value in values],
                padding=3,
                fontsize=8,
            )
            factor_axis.set_xlim(min(-1.05, min(value / maximum for value in values) - 0.05), 1.05)
            factor_axis.set_xlabel("Relative input value (scaled)")
            factor_axis.spines[["top", "right", "left"]].set_visible(False)
            factor_axis.tick_params(axis="y", length=0)
        else:
            page.text(0.02, 0.52, "No numeric input values were available.", fontsize=10)

        input_summary = ", ".join(
            f"{str(name)[:35]}={str(value)[:35]}"
            for name, value in list(inputs.items())[:8]
        )
        if len(inputs) > 8:
            input_summary += ", additional values are in the JSON report"
        if input_summary:
            page.text(
                0.02,
                0.355,
                fill(f"Submitted values: {input_summary}", width=115),
                fontsize=8,
                va="top",
            )

        page.text(0.02, 0.32, "What to do next", fontsize=12, fontweight="bold")
        next_steps = recommendations[:5]
        for index, recommendation in enumerate(next_steps):
            page.text(
                0.04,
                0.29 - index * 0.04,
                f"{index + 1}. {fill(str(recommendation), width=100)}",
                fontsize=9,
                va="top",
            )
        page.text(0.02, 0.055, fill(disclaimer, width=115), fontsize=8, va="bottom")

        output = BytesIO()
        canvas.print_pdf(output)
        return output.getvalue()
