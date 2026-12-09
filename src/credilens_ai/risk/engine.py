from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List
from uuid import uuid4

import numpy as np
import pandas as pd

from credilens_ai.audit.store import AuditStore
from credilens_ai.compliance.rules import ComplianceEngine
from credilens_ai.config import DEFAULT_MODEL_METADATA, DEFAULT_POLICY_BANDS
from credilens_ai.config.platform import get_module_config
from credilens_ai.dashboard.app import DashboardApp
from credilens_ai.explainability.explain import ExplanationEngine
from credilens_ai.fairness.metrics import FairnessEvaluator
from credilens_ai.industry.registry import IndustryRegistry
from credilens_ai.modules.manufacturing import ManufacturingRiskModule
from credilens_ai.reporting.reports import ReportBuilder


class RiskAssessmentEngine:
    """Core risk-evaluation engine for the CrediLens AI blueprint."""

    def __init__(self, audit_store: AuditStore | None = None) -> None:
        self.model_metadata = {version: metadata.copy() for version, metadata in DEFAULT_MODEL_METADATA.items()}
        self.policy_bands = DEFAULT_POLICY_BANDS
        self.registry = IndustryRegistry()
        self.compliance_engine = ComplianceEngine()
        self.audit_store = audit_store or AuditStore()
        self.explanation_engine = ExplanationEngine(model=None)
        self.fairness_engine = FairnessEvaluator()
        self._registered_models: Dict[tuple[str, str, str], Dict[str, Any]] = {}

    def close(self) -> None:
        self.audit_store.close()

    def register_model(
        self,
        industry: str,
        risk_type: str,
        model_version: str,
        model: Any,
        feature_columns: List[str],
    ) -> None:
        if not industry or not risk_type or not model_version:
            raise ValueError("Industry, risk type, and model version are required")
        if not feature_columns:
            raise ValueError("At least one model feature is required")
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Registered models must implement predict_proba")
        self._registered_models[(industry, risk_type, model_version)] = {
            "model": model,
            "feature_columns": list(feature_columns),
        }

    @staticmethod
    def _uses_named_model_features(model: Any) -> bool:
        if hasattr(model, "feature_names_in_"):
            return True
        nested_models = getattr(model, "models", None)
        return isinstance(nested_models, dict) and any(
            hasattr(nested_model, "feature_names_in_")
            for nested_model in nested_models.values()
        )

    def get_registered_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "industry": industry,
                "risk_type": risk_type,
                "model_version": model_version,
                "feature_columns": list(registration["feature_columns"]),
            }
            for (industry, risk_type, model_version), registration in sorted(self._registered_models.items())
        ]

    def resolve_module(self, industry: str, risk_type: str) -> Dict[str, Any]:
        configured = get_module_config(industry, risk_type)
        module = self.registry.get_module(industry, risk_type)
        if configured is not None:
            merged = {
                "industry": industry,
                "risk_type": risk_type,
                "features": list(configured.features),
                "default_model": configured.model_version,
                "default_model_version": configured.model_version,
                "model_version": configured.model_version,
                "policy": self.policy_bands,
                "categorical_features": configured.categorical_features,
                "numeric_bounds": configured.numeric_bounds,
                "monitor_threshold": configured.monitor_threshold,
                "human_review_threshold": configured.human_review_threshold,
            }
            if module:
                for key, value in module.items():
                    if key == "features":
                        continue
                    if key not in merged or key in {"default_model", "default_model_version", "model_version", "policy"}:
                        merged[key] = value
            return merged
        if module:
            return module
        return {}

    def _validate_inputs(self, payload: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        if not isinstance(payload.get("industry"), str) or not payload["industry"].strip():
            errors.append("Industry must be a non-empty string")
        if not isinstance(payload.get("risk_type"), str) or not payload["risk_type"].strip():
            errors.append("Risk type must be a non-empty string")
        if "data" not in payload or not isinstance(payload["data"], dict):
            errors.append("Data payload must be a dictionary")
        return errors

    def _risk_score(self, data: Dict[str, Any], industry: str, risk_type: str) -> float:
        base = 0.0
        if industry == "IT" and risk_type == "PROJECT":
            base += data.get("bug_count", 0) * 0.006
            base += data.get("critical_bugs", 0) * 0.02
            base += data.get("pending_tasks", 0) * 0.004
            base += data.get("team_size", 0) * 0.008
            base += data.get("test_coverage", 0) * -0.002
            debt = data.get("technical_debt", "Low")
            if isinstance(debt, str):
                debt_map = {"Low": 0.05, "Medium": 0.12, "High": 0.18, "Critical": 0.28}
                base += debt_map.get(debt, 0.0)
        elif industry == "IT" and risk_type == "CYBER":
            base += data.get("failed_logins", 0) * 0.004
            base += data.get("vulnerabilities", 0) * 0.008
            base += data.get("critical_vulnerabilities", 0) * 0.035
            base += data.get("patch_age", 0) * 0.003
            base += max(0.0, 100.0 - data.get("mfa_coverage", 100)) * 0.003
        elif industry == "IT" and risk_type == "OPERATIONAL":
            base += data.get("code_complexity", 0) * 0.004
            base += data.get("bug_density", 0) * 0.025
            base += data.get("open_issues", 0) * 0.004
            base += max(0.0, 100.0 - data.get("sprint_velocity", 100)) * 0.002
            base += data.get("failed_deployments", 0) * 0.03
            base += max(0.0, 100.0 - data.get("test_coverage", 100)) * 0.002
            debt_map = {"Low": 0.02, "Medium": 0.06, "High": 0.12, "Critical": 0.2}
            base += debt_map.get(data.get("technical_debt"), 0.0)
        elif industry == "BANKING" and risk_type == "CREDIT":
            if "existing_debt" in data:
                base += data.get("existing_debt", 0) / 100000.0 * 0.35
                base += data.get("loan_amount", 0) / 100000.0 * 0.2
                credit_history = data.get("credit_history", "Fair")
                quality_map = {"Poor": 0.3, "Fair": 0.15, "Good": 0.05, "Excellent": 0.02}
                base += quality_map.get(credit_history, 0.1)
                base += max(0.0, 10.0 - data.get("employment_years", 10)) * 0.005
            else:
                loan_to_income = data["loan_amount"] / data["income"]
                base += min(loan_to_income, 1.0) * 0.35
                base += 0.3 if data["prior_default"] == "Y" else 0.05
                base += max(0.0, 5.0 - data["employment_years"]) * 0.01
                base += max(0.0, 5.0 - data["credit_history_length"]) * 0.01
        elif industry == "BANKING" and risk_type == "FRAUD":
            base += data.get("transaction_amount", 0) / 100000.0 * 0.08
            base += data.get("anomaly_score", 0) * 0.45
            base += data.get("velocity", 0) * 0.025
            base += max(0.0, 60.0 - data.get("account_age", 60)) * 0.003
        elif industry == "MANUFACTURING" and risk_type == "EQUIPMENT":
            return ManufacturingRiskModule.score_equipment(data)
        elif industry == "MANUFACTURING" and risk_type == "SUPPLY_CHAIN":
            base += max(0.0, 100.0 - data.get("supplier_reliability", 100)) * 0.004
            base += data.get("delivery_delay", 0) * 0.012
            base += max(0.0, 100.0 - data.get("inventory_level", 100)) * 0.003
            base += data.get("supplier_concentration", 0) * 0.003
        else:
            raise ValueError(f"No heuristic scorer is configured for {industry}/{risk_type}")

        capped = max(0.0, min(1.0, base))
        return round(capped, 4)

    def _assign_risk_band(
        self,
        probability: float,
        policy_bands: Dict[str, tuple[float, float]],
    ) -> str:
        for band, (lower, upper) in policy_bands.items():
            if lower <= probability <= upper:
                return band
        raise ValueError(f"Risk probability {probability} is not covered by the configured policy bands")

    def _determine_policy(self, probability: float, module: Dict[str, Any]) -> str:
        if probability >= module.get("human_review_threshold", 0.55):
            return "HUMAN_REVIEW"
        if probability >= module.get("monitor_threshold", 0.4):
            return "MONITOR"
        return "APPROVE"

    def _build_compliance_result(self, risk_band: str, policy: str) -> Dict[str, Any]:
        status = "COMPLIANT"
        if risk_band == "HIGH" or policy == "HUMAN_REVIEW":
            status = "REVIEW_REQUIRED"
        return {
            "status": status,
            "checks": {
                "explanation_available": True,
                "required_input_fields_present": True,
                "model_version_recorded": True,
                "prediction_timestamp_recorded": True,
                "audit_metadata_present": True,
                "fairness_status_available": True,
                "human_review_requirement_satisfied": policy == "HUMAN_REVIEW",
                "decision_policy_applied_consistently": True,
            },
            "notes": "Automated governance checks passed or flagged for human review.",
        }

    def _build_audit_record(self, payload: Dict[str, Any], probability: float, risk_band: str, policy: str) -> Dict[str, Any]:
        return {
            "application_id": payload.get("application_id", "demo-app-001"),
            "organization": payload.get("organization", "demo-org"),
            "industry": payload["industry"],
            "risk_type": payload["risk_type"],
            "model_version": payload.get("model_version", "project-risk-v1"),
            "feature_version": "feature-v1",
            "ruleset_version": "ruleset-v1",
            "input_validation_result": "VALID",
            "final_risk_probability": probability,
            "risk_band": risk_band,
            "policy_outcome": policy,
            "fairness_status": "NOT_ASSESSED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reviewer": payload.get("reviewer"),
        }

    def _build_evidence_record(
        self,
        data: Dict[str, Any],
        module: Dict[str, Any],
        risk_level: str,
        top_factors: List[str],
        feature_contributions: Dict[str, float],
        compliance: Dict[str, Any],
    ) -> Dict[str, Any]:
        required_fields = list(module.get("features", []))
        missing_fields = [field for field in required_fields if field not in data]
        factors = []
        for factor in top_factors[:5]:
            value = data.get(factor)
            contribution = feature_contributions[factor]
            factors.append({
                "feature": factor,
                "value": value,
                "contribution": contribution,
                "evidence_strength": "local_shap_attribution",
                "direction": (
                    "increases_risk"
                    if contribution > 0
                    else "decreases_risk"
                    if contribution < 0
                    else "no_change"
                ),
            })
        return {
            "confidence": None,
            "confidence_status": "NOT_CALIBRATED",
            "missing_fields": missing_fields,
            "summary": (
                f"{risk_level} risk result includes local SHAP attributions for "
                f"{', '.join(top_factors[:3])}."
                if top_factors
                else (
                    "No feature-level attribution is available for this result; "
                    "the submitted inputs and scoring method are available for review."
                )
            ),
            "factors": factors,
            "policy_checks": compliance.get("checks", {}),
            "evidence_status": "partial" if missing_fields else "complete",
        }

    def _build_decision_trace(
        self,
        payload: Dict[str, Any],
        module: Dict[str, Any],
        probability: float,
        risk_band: str,
        policy: str,
        evidence: Dict[str, Any],
        compliance: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "input_snapshot": payload,
            "module_definition": {
                "industry": module.get("industry"),
                "risk_type": module.get("risk_type"),
                "features": module.get("features", []),
                "model_version": module.get("model_version") or module.get("default_model_version") or module.get("default_model"),
                "policy": module.get("policy", {}),
                "monitor_threshold": module.get("monitor_threshold", 0.4),
                "human_review_threshold": module.get("human_review_threshold", 0.55),
            },
            "prediction": {
                "risk_probability": probability,
                "risk_band": risk_band,
                "decision": policy,
            },
            "explanation_summary": evidence.get("summary"),
            "policy_checks": compliance.get("checks", {}),
            "reviewer_comment": payload.get("reviewer_comment"),
            "human_decision": payload.get("final_decision"),
            "audit_record_id": payload.get("application_id", "demo-app-001"),
        }

    def explain(
        self,
        payload: Dict[str, Any],
        *,
        tenant_id: str | None = None,
    ) -> Dict[str, Any]:
        reference_data = payload.get("reference_data")
        assessment_payload = {
            key: value
            for key, value in payload.items()
            if key != "reference_data"
        }
        result = self.evaluate(assessment_payload, tenant_id=tenant_id)
        if result.get("status") != "SUCCESS":
            return result
        explainability = result.get("explainability", {})
        registered_model = self._registered_models.get(
            (
                result["industry"],
                result["risk_type"],
                result["model_version"],
            )
        )
        if registered_model is None:
            lime_result = ExplanationEngine._unavailable(
                "LIME requires a registered fitted model; heuristic inputs are not feature attributions."
            )
        elif reference_data is None:
            lime_result = ExplanationEngine._unavailable(
                "LIME requires at least two representative reference_data rows; none were supplied."
            )
        else:
            feature_columns = registered_model["feature_columns"]
            if not isinstance(reference_data, list) or len(reference_data) < 2:
                lime_result = ExplanationEngine._unavailable(
                    "LIME requires at least two representative reference_data rows."
                )
            elif any(
                not isinstance(row, dict)
                or set(row) != set(feature_columns)
                for row in reference_data
            ):
                lime_result = ExplanationEngine._unavailable(
                    "Every LIME reference row must contain exactly the registered model features."
                )
            else:
                query_row = {
                    feature: assessment_payload["data"][feature]
                    for feature in feature_columns
                }
                reference_rows = pd.DataFrame(
                    [query_row, *reference_data],
                    columns=feature_columns,
                )
                try:
                    probabilities = np.asarray(
                        registered_model["model"].predict_proba(reference_rows),
                        dtype=float,
                    )
                    labels = np.argmax(probabilities, axis=1).tolist()
                except (IndexError, TypeError, ValueError, OverflowError) as error:
                    lime_result = ExplanationEngine._unavailable(
                        f"LIME reference data is incompatible with the registered model ({type(error).__name__})."
                    )
                else:
                    lime_result = ExplanationEngine(
                        registered_model["model"]
                    ).lime_local(reference_rows, labels)
        explainability["lime"] = lime_result
        return {
            "assessment_id": result.get("audit_id"),
            "industry": result["industry"],
            "risk_type": result["risk_type"],
            "risk_probability": result["risk_probability"],
            "risk_level": result["risk_level"],
            "scoring_method": result["scoring_method"],
            "explainability": explainability,
            "fairness": result.get("fairness", {}),
        }

    def get_audit_record(
        self,
        audit_id: str,
        *,
        tenant_id: str | None = None,
    ) -> Dict[str, Any]:
        try:
            return self.audit_store.get(audit_id, tenant_id=tenant_id)
        except KeyError:
            return {"status": "NOT_FOUND", "audit_id": audit_id}

    def get_compliance_record(
        self,
        audit_id: str,
        *,
        tenant_id: str | None = None,
    ) -> Dict[str, Any]:
        record = self.get_audit_record(audit_id, tenant_id=tenant_id)
        if record.get("status") == "NOT_FOUND":
            return record
        governance = record.get("governance")
        if governance is not None:
            return governance
        return {"status": "COMPLIANT", "checks": {}, "notes": "No governance data found for this audit record."}

    def record_human_decision(
        self,
        audit_id: str,
        reviewer: str | None = None,
        reviewer_comment: str | None = None,
        final_decision: str | None = None,
        tenant_id: str | None = None,
    ) -> Dict[str, Any]:
        record = self.get_audit_record(audit_id, tenant_id=tenant_id)
        if record.get("status") == "NOT_FOUND":
            return record

        if reviewer is not None:
            record["reviewer"] = reviewer
        if reviewer_comment is not None:
            record["reviewer_comment"] = reviewer_comment
        if final_decision is not None:
            record["final_decision"] = final_decision
            record["decision_trace"] = record.get("decision_trace", {})
            record["decision_trace"]["human_decision"] = final_decision
            record["decision_trace"]["reviewer_comment"] = reviewer_comment
            record["decision_trace"]["reviewer"] = reviewer
        compliance_context = {
            **record,
            "decision_trace": record.get("decision_trace", {}),
            "risk_policy": record.get("decision_trace", {}).get("module_definition", {}).get("policy", {}),
            "human_review_threshold": record.get("decision_trace", {}).get("module_definition", {}).get("human_review_threshold", 0.55),
            "monitor_threshold": record.get("decision_trace", {}).get("module_definition", {}).get("monitor_threshold", 0.4),
            "explainability": record.get("explainability", {}),
            "fairness": record.get("fairness", {}),
            "evidence": record.get("evidence", {}),
        }
        record["governance"] = self.compliance_engine.evaluate(compliance_context)
        record["compliance_status"] = record["governance"]["status"]
        self.audit_store.update(audit_id, record, tenant_id=tenant_id)
        return record

    def evaluate(
        self,
        payload: Dict[str, Any],
        *,
        persist_audit: bool = True,
        tenant_id: str | None = None,
    ) -> Dict[str, Any]:
        errors = self._validate_inputs(payload)
        if errors:
            return {"status": "INVALID_INPUT", "errors": errors}

        industry = payload["industry"]
        industry = industry.strip().upper()
        risk_type = payload["risk_type"].strip().upper()
        module = self.resolve_module(industry, risk_type)
        if not module:
            return {
                "status": "INVALID_INPUT",
                "errors": [f"Unsupported industry/risk combination: {industry}/{risk_type}"],
            }

        data = payload["data"]
        legacy_credit_fields = {
            "income",
            "loan_amount",
            "credit_history",
            "existing_debt",
            "employment_years",
        }
        legacy_credit_payload = (
            industry == "BANKING"
            and risk_type == "CREDIT"
            and set(data) == legacy_credit_fields
            and payload.get("model_version") in (None, "credit-risk-v1")
        )
        legacy_fraud_fields = {
            "transaction_amount",
            "anomaly_score",
            "velocity",
            "account_age",
        }
        legacy_fraud_payload = (
            industry == "BANKING"
            and risk_type == "FRAUD"
            and set(data) == legacy_fraud_fields
            and payload.get("model_version") in (None, "fraud-risk-v1")
        )
        if legacy_credit_payload:
            module = {
                **module,
                "features": [
                    "income",
                    "loan_amount",
                    "credit_history",
                    "existing_debt",
                    "employment_years",
                ],
                "categorical_features": {
                    "credit_history": ["Poor", "Fair", "Good", "Excellent"],
                },
                "numeric_bounds": {},
            }
        if legacy_fraud_payload:
            module = {
                **module,
                "features": [
                    "transaction_amount",
                    "anomaly_score",
                    "velocity",
                    "account_age",
                ],
                "categorical_features": {},
                "numeric_bounds": {"anomaly_score": (0, 1)},
            }
        expected_features = list(module.get("features", []))
        missing_fields = [feature for feature in expected_features if feature not in data]
        if missing_fields:
            return {
                "status": "INVALID_INPUT",
                "errors": [f"Missing required fields: {', '.join(missing_fields)}"],
            }
        unexpected_fields = [feature for feature in data if feature not in expected_features]
        if unexpected_fields:
            return {
                "status": "INVALID_INPUT",
                "errors": [f"Unexpected fields: {', '.join(unexpected_fields)}"],
            }
        categorical_features = module.get("categorical_features", {})
        for feature in expected_features:
            value = data[feature]
            if feature in categorical_features:
                if not isinstance(value, str) or value not in categorical_features[feature]:
                    return {
                        "status": "INVALID_INPUT",
                        "errors": [f"{feature} must be one of: {', '.join(categorical_features[feature])}"],
                    }
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                return {
                    "status": "INVALID_INPUT",
                    "errors": [f"{feature} must be a finite number"],
                }
            else:
                try:
                    finite_value = math.isfinite(value)
                except OverflowError:
                    finite_value = False
                if not finite_value:
                    return {
                        "status": "INVALID_INPUT",
                        "errors": [f"{feature} must be a finite number"],
                    }
                lower, upper = module.get("numeric_bounds", {}).get(feature, (0, None))
                if value < lower:
                    return {
                        "status": "INVALID_INPUT",
                        "errors": [f"{feature} must be at least {lower}"],
                    }
                if upper is not None and value > upper:
                    return {
                        "status": "INVALID_INPUT",
                        "errors": [f"{feature} must be at most {upper}"],
                    }
        payload = {**payload, "industry": industry, "risk_type": risk_type}
        model_version = payload.get("model_version") or module.get(
            "default_model",
            module.get("default_model_version", "project-risk-v1"),
        )
        if legacy_credit_payload:
            model_version = "credit-risk-v1"
        elif legacy_fraud_payload:
            model_version = "fraud-risk-v1"
        registered_model = (
            None
            if legacy_credit_payload or legacy_fraud_payload
            else self._registered_models.get((industry, risk_type, model_version))
        )
        scoring_method = "HEURISTIC"
        model_sample: Any = None
        model_feature_columns: List[str] = []
        if payload.get("model_version") and registered_model is None and not (
            legacy_credit_payload or legacy_fraud_payload
        ):
            return {
                "status": "INVALID_INPUT",
                "errors": [f"Model version is not registered for {industry}/{risk_type}: {model_version}"],
            }
        if (
            industry == "BANKING"
            and risk_type == "FRAUD"
            and model_version == "fraud-risk-v2"
            and registered_model is None
        ):
            return {
                "status": "INVALID_INPUT",
                "errors": [
                    "The trained fraud benchmark model is unavailable. Existing legacy fraud inputs can still use the labelled heuristic fallback."
                ],
            }
        if registered_model:
            model_feature_columns = registered_model["feature_columns"]
            model_data = dict(data)
            if "loan_to_income_ratio" in model_feature_columns and "loan_to_income_ratio" not in model_data:
                income = model_data.get("income")
                loan_amount = model_data.get("loan_amount")
                if (
                    isinstance(income, bool)
                    or not isinstance(income, (int, float))
                    or income <= 0
                    or isinstance(loan_amount, bool)
                    or not isinstance(loan_amount, (int, float))
                ):
                    return {
                        "status": "INVALID_INPUT",
                        "errors": ["Income and loan amount must be positive finite values to derive loan-to-income ratio"],
                    }
                model_data["loan_to_income_ratio"] = loan_amount / income
            missing_features = [feature for feature in model_feature_columns if feature not in model_data]
            if missing_features:
                return {
                    "status": "INVALID_INPUT",
                    "errors": [f"Missing required model features: {', '.join(missing_features)}"],
                }
            sample = pd.DataFrame([
                {feature: model_data[feature] for feature in model_feature_columns}
            ])
            if not self._uses_named_model_features(registered_model["model"]):
                sample = sample.to_numpy()
            model_sample = sample
            try:
                probabilities = registered_model["model"].predict_proba(sample)
                probability = float(probabilities[0][1])
            except (ValueError, IndexError, TypeError, OverflowError) as error:
                return {"status": "INVALID_INPUT", "errors": [f"Model input is invalid: {error}"]}
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                return {
                    "status": "INVALID_INPUT",
                    "errors": ["Model returned a risk probability outside the valid range [0, 1]"],
                }
            scoring_method = "MODEL"
        else:
            probability = self._risk_score(data, industry, risk_type)
        risk_band = self._assign_risk_band(probability, module.get("policy") or self.policy_bands)
        policy = self._determine_policy(probability, module)
        audit_payload = {**payload, "model_version": model_version}
        audit = self._build_audit_record(audit_payload, probability, risk_band, policy)
        audit["scoring_method"] = scoring_method
        audit_id = (
            self.audit_store.add(audit, tenant_id=tenant_id)
            if persist_audit
            else f"demo-{uuid4()}"
        )
        global_explanation = {
            "feature_importance": {},
            "feature_contributions": {},
            "top_features": [],
            "method": "not_available",
            "attribution_available": False,
            "notes": (
                "Global SHAP attribution requires representative reference data, which "
                "is not included with this assessment."
            ),
        }
        if registered_model is None:
            local_explanation = {
                "feature_importance": {},
                "feature_contributions": {},
                "top_features": [],
                "method": "not_available",
                "attribution_available": False,
                "notes": (
                    "This assessment used a rule-based heuristic; its input values are "
                    "not model feature attributions."
                ),
            }
        else:
            local_explanation = ExplanationEngine(
                registered_model["model"]
            ).shap_local(model_sample, feature_names=model_feature_columns)
        top_factors = (
            list(local_explanation["top_features"])
            if local_explanation["attribution_available"]
            else []
        )
        feature_contributions = local_explanation.get("feature_contributions", {})
        protected_group = payload.get("protected_group")
        fairness = {
            "status": "NOT_ASSESSED",
            "gap": None,
            "group_rates": {},
            "sample_counts": {},
            "notes": "Fairness requires sufficient observations across multiple groups; no group data was provided.",
        }
        if protected_group is not None:
            fairness = self.fairness_engine.demographic_parity_gap([protected_group], [probability], threshold=0.5)
        audit["fairness_status"] = fairness["status"]
        assessment = {
            "status": "SUCCESS",
            "industry": industry,
            "risk_type": risk_type,
            "model_version": model_version,
            "scoring_method": scoring_method,
            "risk_probability": probability,
            "risk_level": risk_band,
            "decision": policy,
            "fairness_status": fairness["status"],
            "timestamp": audit["timestamp"],
            "audit": audit,
            "top_factors": top_factors,
            "explainability": {
                "global": global_explanation,
                "local": local_explanation,
            },
            "fairness": fairness,
            "risk_policy": module.get("policy", self.policy_bands),
            "monitor_threshold": module.get("monitor_threshold", 0.4),
            "human_review_threshold": module.get("human_review_threshold", 0.55),
        }
        compliance = self.compliance_engine.evaluate(assessment)
        assessment["compliance_status"] = compliance["status"]
        assessment["governance"] = compliance
        assessment["model_metadata"] = self.model_metadata.get(assessment["model_version"], {})
        assessment["evidence"] = self._build_evidence_record(
            data,
            module,
            risk_band,
            top_factors,
            feature_contributions,
            compliance,
        )
        assessment["decision_trace"] = self._build_decision_trace(audit_payload, module, probability, risk_band, policy, assessment["evidence"], compliance)
        assessment["audit_id"] = audit_id
        assessment["report"] = ReportBuilder.build_json_report(assessment)
        assessment["html_report"] = ReportBuilder.build_html_report(assessment)
        assessment["dashboard"] = DashboardApp.build_summary(assessment)
        if persist_audit:
            self.audit_store.update(
                audit_id,
                {**audit, **assessment},
                tenant_id=tenant_id,
            )
        return assessment
