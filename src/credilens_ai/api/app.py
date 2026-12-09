import atexit
import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from credilens_ai.analytics import build_graph_payload
from credilens_ai.audit.store import AuditStore
from credilens_ai.dashboard.app import DashboardApp
from credilens_ai.document_extraction import extract_service_documents
from credilens_ai.file_uploads import (
    get_upload_policy,
    list_upload_policies,
    validate_service_uploads,
)
from credilens_ai.industry.registry import IndustryRegistry
from credilens_ai.intake import IntakeSession, QuestionMapper, get_intake_config
from credilens_ai.models.artifacts import load_model_artifact
from credilens_ai.manufacturing_evidence import analyze_manufacturing_uploads
from credilens_ai.project_scanner import ScanError, scan_uploads
from credilens_ai.project_scanner.cyber import scan_cyber_uploads
from credilens_ai.project_scanner.detection import category_options, detect_analysis_category
from credilens_ai.project_scanner.scanner import ScanLimits, _parse_docx, _parse_pdf
from credilens_ai.reporting.reports import ReportBuilder
from credilens_ai.resume import check_resume, load_occupation_data, suggest_roles
from credilens_ai.risk.engine import RiskAssessmentEngine


class RiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    industry: str = Field(..., description="Industry name such as IT or BANKING")
    risk_type: str = Field(..., description="Risk type, such as PROJECT or CREDIT")
    data: Dict[str, Any] = Field(default_factory=dict)
    model_version: str | None = None
    organization: str | None = None
    application_id: str | None = None


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    industry: str = Field(..., description="Industry name")
    risk_type: str = Field(..., description="Risk type")
    data: Dict[str, Any] = Field(default_factory=dict)
    model_version: str | None = None
    reference_data: list[Dict[str, Any]] | None = Field(
        default=None,
        min_length=2,
        max_length=500,
        description="Optional representative model-input rows used only for local LIME explanation; not persisted.",
    )


class DemoAssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    industry: str = Field(..., min_length=1, max_length=32)
    risk_type: str = Field(..., min_length=1, max_length=32)
    data: Dict[str, Any] = Field(..., max_length=20)

    @field_validator("data")
    @classmethod
    def validate_demo_data(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        for name, value in data.items():
            if not isinstance(name, str) or len(name) > 80:
                raise ValueError("Input field names must be strings of at most 80 characters")
            if isinstance(value, str) and len(value) > 100:
                raise ValueError(f"{name} must be at most 100 characters")
            if value is not None and not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"{name} must be a simple string or number")
        return data


class ProjectDemoAssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: Dict[str, Any] = Field(..., max_length=20)

    @field_validator("data")
    @classmethod
    def validate_project_data(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        return DemoAssessmentRequest.validate_demo_data(data)


class DemoReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_type: Literal["PUBLIC_DEMO", "PUBLIC_FILE_ANALYSIS"]
    demo: Literal[True]
    disclaimer: str = Field(..., max_length=1000)
    data_source: str = Field(..., max_length=200)
    industry: str = Field(..., min_length=1, max_length=32)
    risk_type: str = Field(..., min_length=1, max_length=32)
    risk_probability: float = Field(..., ge=0, le=1)
    risk_level: str = Field(..., min_length=1, max_length=32)
    decision: str = Field(..., min_length=1, max_length=32)
    scoring_method: Literal["HEURISTIC", "MODEL"]
    scoring_method_description: str = Field(..., max_length=1000)
    timestamp: str = Field(..., max_length=100)
    inputs: Dict[str, Any] = Field(..., max_length=20)
    recommendations: list[str] = Field(..., max_length=5)

    @field_validator("inputs")
    @classmethod
    def validate_report_inputs(cls, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return DemoAssessmentRequest.validate_demo_data(inputs)

    @field_validator("recommendations")
    @classmethod
    def validate_recommendations(cls, recommendations: list[str]) -> list[str]:
        if any(len(recommendation) > 500 for recommendation in recommendations):
            raise ValueError("Recommendations must be at most 500 characters")
        return recommendations


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_comment: str | None = Field(default=None, max_length=2000)
    final_decision: Literal["APPROVED", "REJECTED", "APPROVED_WITH_CONDITIONS", "ESCALATED"]


class IntakeAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: Dict[str, Any] = Field(default_factory=dict, max_length=20)


class IntakeReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extracted_metrics: Dict[str, Dict[str, Any]] = Field(default_factory=dict, max_length=20)
    question_answers: Dict[str, Any] = Field(default_factory=dict, max_length=20)
    manual_overrides: Dict[str, Any] = Field(default_factory=dict, max_length=20)


def require_role(required_role: Literal["analyst", "reviewer"]):
    def dependency(api_key: str | None = Header(default=None, alias="X-API-Key")) -> Dict[str, str]:
        configured_keys = os.environ.get("CREDILENS_API_KEYS")
        if not configured_keys:
            raise HTTPException(status_code=503, detail="API authentication is not configured")
        try:
            key_records = json.loads(configured_keys)
        except json.JSONDecodeError as error:
            raise HTTPException(status_code=503, detail="API authentication configuration is invalid") from error
        if not isinstance(key_records, dict):
            raise HTTPException(status_code=503, detail="API authentication configuration is invalid")

        matched_principal: Dict[str, str] | None = None
        for configured_key, principal in key_records.items():
            if (
                not isinstance(configured_key, str)
                or len(configured_key) < 32
                or not isinstance(principal, dict)
                or principal.get("role") not in {"analyst", "reviewer", "admin"}
                or not isinstance(principal.get("subject"), str)
                or not principal["subject"].strip()
                or (
                    "tenant_id" in principal
                    and (
                        not isinstance(principal["tenant_id"], str)
                        or not principal["tenant_id"].strip()
                        or len(principal["tenant_id"].strip()) > 128
                    )
                )
            ):
                raise HTTPException(status_code=503, detail="API authentication configuration is invalid")
            if api_key is not None and secrets.compare_digest(api_key, configured_key):
                matched_principal = {
                    "role": principal["role"],
                    "subject": principal["subject"],
                    "tenant_id": principal.get("tenant_id", principal["subject"]).strip(),
                }

        if matched_principal is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

        permitted_roles = {
            "analyst": {"analyst", "reviewer", "admin"},
            "reviewer": {"reviewer", "admin"},
        }
        if matched_principal["role"] not in permitted_roles[required_role]:
            raise HTTPException(status_code=403, detail="Insufficient role for this operation")
        return matched_principal

    return dependency


audit_database_path = os.environ.get("CREDILENS_AUDIT_DB", ".credilens/audit.sqlite3")
engine = RiskAssessmentEngine(audit_store=AuditStore(audit_database_path))
atexit.register(engine.close)

DEMO_SAMPLE_CASES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "BANKING": {
        "CREDIT": {
            "income": 90000,
            "loan_amount": 15000,
            "employment_years": 5,
            "credit_history_length": 6,
            "prior_default": "N",
            "loan_purpose": "PERSONAL",
        },
        "FRAUD": {
            "transaction_step": 1,
            "transaction_amount": 1060.31,
            "transaction_type": "PAYMENT",
        },
    },
    "IT": {
        "CYBER": {
            "failed_logins": 24,
            "vulnerabilities": 7,
            "critical_vulnerabilities": 1,
            "patch_age": 30,
            "mfa_coverage": 82,
        },
        "OPERATIONAL": {
            "code_complexity": 55,
            "bug_density": 2.4,
            "open_issues": 18,
            "sprint_velocity": 75,
            "technical_debt": "Medium",
            "test_coverage": 68,
            "failed_deployments": 2,
        },
        "PROJECT": {
            "team_size": 12,
            "bug_count": 45,
            "critical_bugs": 8,
            "pending_tasks": 28,
            "test_coverage": 61,
            "technical_debt": "High",
        },
    },
    "MANUFACTURING": {
        "EQUIPMENT": {
            "machine_age": 14,
            "vibration": 8.4,
            "temperature": 92,
            "maintenance_history": "Overdue",
            "operating_hours": 4800,
        },
        "SUPPLY_CHAIN": {
            "supplier_reliability": 85,
            "delivery_delay": 5,
            "inventory_level": 45,
            "supplier_concentration": 60,
        },
    },
}


def _demo_recommendations(
    industry: str,
    risk_type: str,
    data: Dict[str, Any],
    decision: str,
) -> list[str]:
    recommendations = {
        "HUMAN_REVIEW": "Policy requires qualified human review before any consequential decision.",
        "MONITOR": "Monitor the reported indicators and reassess when conditions change.",
        "APPROVE": (
            "Configured thresholds did not trigger monitoring or human review; "
            "independently verify the evidence before any consequential decision."
        ),
    }
    actions = [recommendations[decision]]
    if industry == "IT" and risk_type == "PROJECT":
        if data["critical_bugs"] > 0:
            actions.append("Triage the reported critical bugs and record remediation and verification.")
        if data["pending_tasks"] > 0:
            actions.append("Review pending tasks and assign owners and due dates to priority work.")
        if data["technical_debt"] in {"High", "Critical"}:
            actions.append("Plan incremental remediation for the reported technical-debt level.")
    elif industry == "MANUFACTURING" and risk_type == "EQUIPMENT":
        maintenance = data["maintenance_history"]
        if maintenance in {"Late", "Overdue"}:
            actions.append(
                f"Have a qualified technician review the reported {maintenance.lower()} "
                "maintenance status before relying on the equipment."
            )
        actions.append(
            "Compare the reported vibration and temperature readings with manufacturer "
            "limits and recent equipment baselines."
        )
    return actions


def _public_assessment(
    industry: str,
    risk_type: str,
    data: Dict[str, Any],
    source_context: str = "SYNTHETIC_DEMO",
) -> Dict[str, Any]:
    result = engine.evaluate(
        {"industry": industry, "risk_type": risk_type, "data": data},
        persist_audit=False,
    )
    if result.get("status") == "INVALID_INPUT":
        raise HTTPException(status_code=422, detail=result["errors"])

    scoring_method = result["scoring_method"]
    if scoring_method == "MODEL" and result["industry"] == "BANKING" and result["risk_type"] == "CREDIT":
        method_description = (
            "A trained model produced this uncalibrated estimated default probability. It was benchmarked "
            "on a public dataset described as simulated credit-bureau data, so its metrics do "
            "not establish real-world accuracy or readiness for credit decisions. SHAP "
            "attributions describe model behavior, not causation."
        )
    elif (
        scoring_method == "MODEL"
        and result["industry"] == "BANKING"
        and result["risk_type"] == "FRAUD"
        and result["model_version"] == "fraud-risk-v2"
    ):
        method_description = (
            "This uncalibrated fraud score comes from a model benchmarked on PaySim, a "
            "synthetic transaction dataset. Its precision and recall describe held-out "
            "simulated records only; they do not establish effectiveness on real transactions. "
            "Feature attributions describe model behavior, not causation."
        )
    elif scoring_method == "MODEL":
        method_description = (
            "A registered trained model produced this score. Any SHAP attribution below "
            "describes the model output, not causation or real-world accuracy."
        )
    elif result["industry"] == "BANKING" and result["risk_type"] == "CREDIT":
        method_description = (
            "A rule-based heuristic is being used because the trained credit model is "
            "unavailable. This fallback is not a trained-model prediction and is not calibrated."
        )
    else:
        method_description = (
            "A rule-based heuristic produced this score; it is not a trained-model prediction. "
            "Inputs are listed for transparency, not as causal feature attributions."
        )

    local_explanation = result["explainability"]["local"]
    model_metadata = result.get("model_metadata", {})
    training_metadata = model_metadata.get("training_metadata", {})
    fairness_audit = (
        training_metadata.get("subgroup_fairness_screen")
        if result["industry"] == "BANKING" and result["risk_type"] == "CREDIT"
        else None
    )
    fraud_timeline = (
        training_metadata.get("timeline", [])
        if result["industry"] == "BANKING"
        and result["risk_type"] == "FRAUD"
        and result["model_version"] == "fraud-risk-v2"
        else []
    )
    derived_factors = []
    if (
        result["industry"] == "BANKING"
        and result["risk_type"] == "CREDIT"
        and result["model_version"] == "credit-risk-v2"
    ):
        derived_factors.append({
            "name": "loan_to_income_ratio",
            "value": round(data["loan_amount"] / data["income"], 6),
            "formula": "loan amount divided by annual income",
        })
    model_reasons = []
    is_credit_assessment = result["industry"] == "BANKING" and result["risk_type"] == "CREDIT"
    is_fraud_benchmark = (
        result["industry"] == "BANKING"
        and result["risk_type"] == "FRAUD"
        and result["model_version"] == "fraud-risk-v2"
    )
    if (
        (is_credit_assessment or is_fraud_benchmark)
        and local_explanation.get("attribution_available")
    ):
        feature_labels = (
            {
                "income": "Reported annual income",
                "loan_amount": "Requested loan amount",
                "loan_to_income_ratio": "Loan amount relative to annual income",
                "employment_years": "Reported employment length",
                "credit_history_length": "Length of reported credit history",
                "prior_default": "Reported prior-default status",
                "loan_purpose": "Recorded loan purpose",
            }
            if is_credit_assessment
            else {
                "transaction_step": "Simulation hour",
                "transaction_amount": "Transaction amount",
                "transaction_type": "Transaction type",
            }
        )
        score_description = (
            "uncalibrated default-risk score"
            if is_credit_assessment
            else "uncalibrated fraud-risk score"
        )
        contributions = local_explanation.get("feature_contributions", {})
        for feature, contribution in sorted(
            contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:5]:
            if contribution == 0:
                continue
            direction = "upward" if contribution > 0 else "downward"
            percentage_points = abs(float(contribution)) * 100
            model_reasons.append(
                f"{feature_labels.get(feature, feature.replace('_', ' ').capitalize())} "
                f"shifted this model's {score_description} {direction} by "
                f"{percentage_points:.1f} percentage points. This describes model "
                "behavior for this case, not causation."
            )
    if local_explanation["attribution_available"]:
        explanation = {
            **local_explanation,
            "status": "AVAILABLE",
            "summary": local_explanation["notes"],
            "limitation": "SHAP attribution is not evidence of causation or model accuracy.",
        }
    else:
        explanation = {
            "status": "LIMITED",
            "attribution_available": False,
            "summary": method_description,
            "limitation": local_explanation["notes"],
        }
    recommendations = _demo_recommendations(
        result["industry"],
        result["risk_type"],
        data,
        result["decision"],
    )
    report = ReportBuilder.build_demo_json_report(
        industry=result["industry"],
        risk_type=result["risk_type"],
        inputs=data,
        risk_probability=result["risk_probability"],
        risk_level=result["risk_level"],
        decision=result["decision"],
        scoring_method=scoring_method,
        scoring_method_description=method_description,
        timestamp=result["timestamp"],
        recommendations=recommendations,
        explanation=explanation,
        source_context=source_context,
        model_reasons=model_reasons,
        fairness_audit=fairness_audit,
        training_metrics=model_metadata.get("training_metrics"),
        model_comparison=model_metadata.get("model_metrics"),
        derived_factors=derived_factors,
    )
    if is_fraud_benchmark:
        report["fraud_timeline"] = fraud_timeline
    return {
        "status": "SUCCESS",
        "industry": result["industry"],
        "risk_type": result["risk_type"],
        "risk_probability": result["risk_probability"],
        "risk_level": result["risk_level"],
        "decision": result["decision"],
        "scoring_method": scoring_method,
        "model_version": result["model_version"],
        "method_description": method_description,
        "input_factors": [
            {"name": name, "value": value}
            for name, value in data.items()
        ],
        "derived_factors": derived_factors,
        "recommendation": recommendations[0],
        "recommendations": recommendations,
        "explanation": explanation,
        "model_reasons": model_reasons,
        "fairness_audit": fairness_audit,
        "model_metadata": model_metadata,
        "disclaimer": report["disclaimer"],
        "automated_check_status": result["compliance_status"],
        "timestamp": result["timestamp"],
        "report": report,
        "demo": True,
        "persisted": False,
        "confidence_status": "NOT_CALIBRATED",
        "verification_status": "REQUIRES_HUMAN_VERIFICATION",
        "fraud_timeline": fraud_timeline,
    }


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    default_credit_artifact = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "banking"
        / "credit-risk-v2.joblib"
    )
    default_fraud_artifact = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "banking"
        / "fraud-risk-v2.joblib"
    )
    artifact_paths = []
    configured_artifact = os.environ.get("CREDILENS_MODEL_ARTIFACT")
    if configured_artifact:
        artifact_paths.append(Path(configured_artifact))
    configured_credit_artifact = os.environ.get("CREDILENS_CREDIT_MODEL_ARTIFACT")
    if configured_credit_artifact:
        artifact_paths.append(Path(configured_credit_artifact))
    elif default_credit_artifact.is_file():
        artifact_paths.append(default_credit_artifact)
    configured_fraud_artifact = os.environ.get("CREDILENS_FRAUD_MODEL_ARTIFACT")
    if configured_fraud_artifact:
        artifact_paths.append(Path(configured_fraud_artifact))
    elif default_fraud_artifact.is_file():
        artifact_paths.append(default_fraud_artifact)

    loaded_paths = set()
    for artifact_path in artifact_paths:
        normalized_path = artifact_path.resolve()
        if normalized_path in loaded_paths:
            continue
        loaded_paths.add(normalized_path)
        artifact = load_model_artifact(artifact_path)
        engine.register_model(
            industry=artifact["industry"],
            risk_type=artifact["risk_type"],
            model_version=artifact["model_version"],
            model=artifact["model"],
            feature_columns=artifact["feature_columns"],
        )
        engine.model_metadata[artifact["model_version"]] = {
            "model_family": getattr(artifact["model"], "model_family", type(artifact["model"]).__name__),
            "training_metrics": artifact["metrics"],
            "model_metrics": artifact.get("model_metrics", {}),
            "fusion_weights": artifact.get("fusion_weights", {}),
            "training_metadata": artifact.get("training_metadata", {}),
        }
    yield


app = FastAPI(title="CrediLens AI", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    if request.url.path not in {
        "/api/demo/assessments",
        "/api/demo/project-assessments",
        "/api/demo/reports/pdf",
        "/api/resume/check",
    }:
        return await request_validation_exception_handler(request, error)
    safe_errors = [
        {key: value for key, value in item.items() if key != "input"}
        for item in error.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(safe_errors)},
    )


@app.middleware("http")
async def limit_demo_request_size(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    if request.url.path in {
        "/api/demo/assessments",
        "/api/demo/project-assessments",
        "/api/demo/reports/pdf",
    }:
        content_length = request.headers.get("content-length")
        if content_length is None:
            return JSONResponse(status_code=411, content={"detail": "Content-Length is required"})
        try:
            payload_size = int(content_length)
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
        if payload_size > 16384:
            return JSONResponse(status_code=413, content={"detail": "Demo assessment payload exceeds 16 KB"})
    elif (
        request.url.path in {"/api/v1/project-scan", "/api/demo/file-analysis"}
        or request.url.path.startswith("/api/demo/uploads/")
        or request.url.path.startswith("/api/demo/manufacturing-evidence/")
        or request.url.path.startswith("/api/demo/document-extraction/")
        or request.url.path == "/api/resume/check"
    ):
        is_public_demo = request.url.path == "/api/demo/file-analysis"
        is_service_upload = request.url.path.startswith("/api/demo/uploads/")
        is_manufacturing_upload = request.url.path.startswith("/api/demo/manufacturing-evidence/")
        is_document_extraction = request.url.path.startswith("/api/demo/document-extraction/")
        is_resume_check = request.url.path == "/api/resume/check"
        try:
            if not is_public_demo and not is_service_upload and not is_manufacturing_upload and not is_document_extraction and not is_resume_check:
                require_role("analyst")(request.headers.get("X-API-Key"))
        except HTTPException as error:
            return JSONResponse(
                status_code=error.status_code,
                content={"detail": error.detail},
                headers=error.headers,
            )
        content_length = request.headers.get("content-length")
        if content_length is None:
            return JSONResponse(status_code=411, content={"detail": "Content-Length is required"})
        try:
            payload_size = int(content_length)
            if payload_size < 0:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
            if is_public_demo:
                max_upload_size = 2 * 1024 * 1024
            elif is_resume_check:
                max_upload_size = 5 * 1024 * 1024
            elif is_service_upload or is_manufacturing_upload or is_document_extraction:
                max_upload_size = 8 * 1024 * 1024
            else:
                max_upload_size = ScanLimits.from_environment().max_upload_bytes
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
        except ScanError:
            return JSONResponse(status_code=503, content={"detail": "Project scanner limits are not configured correctly"})
        if payload_size > max_upload_size + 256 * 1024:
            return JSONResponse(status_code=413, content={"detail": "Upload request exceeds the configured limit"})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse(url="/dashboard")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(
        DashboardApp.page(),
        headers={"Cache-Control": "no-store"},
    )


def _resume_dataset_or_503() -> dict[str, Any]:
    try:
        return load_occupation_data()
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="The local occupation dataset is unavailable or invalid.",
        ) from error


@app.get("/api/resume/roles")
def resume_role_suggestions(
    q: str = Query(..., min_length=1, max_length=120),
) -> Dict[str, Any]:
    dataset = _resume_dataset_or_503()
    return {
        "suggestions": suggest_roles(q),
        "occupation_dataset": {
            "name": dataset["source"],
            "version": dataset["version"],
            "license": dataset["license"],
            "attribution": dataset["attribution"],
            "source_url": dataset["source_url"],
            "license_url": dataset["license_url"],
            "license_notice_url": dataset["license_notice_url"],
        },
    }


@app.post("/api/resume/check")
async def resume_check(
    job_title: str = Form(..., min_length=1, max_length=160),
    job_description: str = Form(default="", max_length=30000),
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None, max_length=40000),
) -> Dict[str, Any]:
    title = job_title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Enter a job title.")
    if resume_file is not None and resume_text and resume_text.strip():
        raise HTTPException(status_code=422, detail="Provide either a PDF/DOCX file or pasted resume text, not both.")
    source_file = None
    if resume_file is not None:
        filename = (resume_file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        extension = Path(filename).suffix.casefold()
        if extension not in {".pdf", ".docx"}:
            raise HTTPException(status_code=415, detail="Resume uploads must be PDF or DOCX files.")
        content = await resume_file.read(4 * 1024 * 1024 + 1)
        await resume_file.close()
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded resume is empty.")
        if len(content) > 4 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="The resume file exceeds the 4 MiB limit.")
        if extension == ".pdf":
            pages, parse_error = _parse_pdf(content, filename)
        else:
            pages, parse_error = _parse_docx(content, filename, ScanLimits())
        if parse_error:
            raise HTTPException(status_code=400, detail=parse_error)
        extracted_text = "\n".join(text for _, text in pages)
        source_file = filename
    else:
        extracted_text = (resume_text or "").strip()
    if not extracted_text:
        raise HTTPException(status_code=422, detail="Upload a text-based PDF/DOCX or paste resume text.")
    if len(extracted_text) > 40000:
        raise HTTPException(status_code=413, detail="Extracted resume text exceeds the 40,000 character limit.")
    _resume_dataset_or_503()
    try:
        return check_resume(
            job_title=title,
            resume_text=extracted_text,
            job_description=job_description,
            source_file=source_file,
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="The local occupation dataset could not be used for this check.",
        ) from error


@app.get("/api/catalog")
def public_catalog() -> Dict[str, Any]:
    industries = engine.registry.get_supported_industries()
    modules = {
        industry: engine.registry.get_risk_types(industry)
        for industry in industries
    }
    return {
        "industries": industries,
        "modules": modules,
        "module_count": sum(len(risk_types) for risk_types in modules.values()),
    }


@app.get("/api/demo/modules")
def demo_modules() -> Dict[str, Any]:
    modules: Dict[str, Any] = {}
    for industry in engine.registry.get_supported_industries():
        modules[industry] = {}
        for risk_type in engine.registry.get_risk_types(industry):
            module = engine.resolve_module(industry, risk_type)
            modules[industry][risk_type] = {
                "features": module.get("features", []),
                "categorical_features": module.get("categorical_features", {}),
                "numeric_bounds": module.get("numeric_bounds", {}),
                "sample": DEMO_SAMPLE_CASES[industry][risk_type],
            }
    return {"modules": modules, "sample_data_label": "Synthetic demonstration inputs"}


@app.get("/api/upload-policies")
def upload_policies() -> Dict[str, Any]:
    return {"services": list_upload_policies()}


@app.get("/api/upload-policy/{industry}/{risk_type}")
def upload_policy(industry: str, risk_type: str) -> Dict[str, Any]:
    try:
        return get_upload_policy(industry, risk_type)
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


async def _read_service_uploads(
    files: list[UploadFile],
    max_files: int,
    max_file_bytes: int,
    max_total_bytes: int,
) -> list[tuple[str, bytes]]:
    if not files:
        raise ScanError("Upload at least one file.")
    if len(files) > max_files:
        raise ScanError(f"Upload no more than {max_files} files.", 413)

    uploads: list[tuple[str, bytes]] = []
    total_size = 0
    for upload in files:
        content = bytearray()
        while chunk := await upload.read(64 * 1024):
            total_size += len(chunk)
            if len(content) + len(chunk) > max_file_bytes:
                raise ScanError("An uploaded file exceeds the 4 MiB per-file limit.", 413)
            if total_size > max_total_bytes:
                raise ScanError("Combined uploads exceed the 8 MiB limit.", 413)
            content.extend(chunk)
        uploads.append((upload.filename or "", bytes(content)))
    return uploads


@app.post("/api/demo/manufacturing-evidence/{risk_type}")
async def manufacturing_evidence(
    risk_type: str,
    files: list[UploadFile] = File(...),
) -> Dict[str, Any]:
    try:
        policy = get_upload_policy("MANUFACTURING", risk_type)
        uploads = await _read_service_uploads(
            files,
            policy["max_files"],
            policy["max_file_bytes"],
            policy["max_total_bytes"],
        )
        return analyze_manufacturing_uploads(risk_type, uploads)
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()


@app.post("/api/demo/document-extraction/{industry}/{risk_type}")
async def document_extraction(
    industry: str,
    risk_type: str,
    files: list[UploadFile] = File(...),
) -> Dict[str, Any]:
    try:
        policy = get_upload_policy(industry, risk_type)
        uploads = await _read_service_uploads(
            files,
            policy["max_files"],
            policy["max_file_bytes"],
            policy["max_total_bytes"],
        )
        return extract_service_documents(industry, risk_type, uploads)
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()


@app.post("/api/demo/uploads/{industry}/{risk_type}")
async def validate_uploads(
    industry: str,
    risk_type: str,
    files: list[UploadFile] = File(...),
) -> Dict[str, Any]:
    try:
        policy = get_upload_policy(industry, risk_type)
        uploads = await _read_service_uploads(
            files,
            policy["max_files"],
            policy["max_file_bytes"],
            policy["max_total_bytes"],
        )
        return validate_service_uploads(industry, risk_type, uploads)
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()


@app.post("/api/demo/assessments")
def demo_assessment(payload: DemoAssessmentRequest) -> Dict[str, Any]:
    return _public_assessment(payload.industry, payload.risk_type, payload.data)


@app.get("/api/intake/fields/{industry}/{risk_type}")
def intake_fields(industry: str, risk_type: str) -> Dict[str, Any]:
    configs = get_intake_config(industry, risk_type)
    if not configs:
        raise HTTPException(
            status_code=404,
            detail=f"Smart Intake is not configured for {industry.upper()}/{risk_type.upper()}.",
        )
    return {
        "industry": industry.upper(),
        "risk_type": risk_type.upper(),
        "fields": [
            {
                "model_field": cfg.model_field,
                "accessibility": cfg.accessibility.value,
                "label": cfg.label,
                "input_type": cfg.input_type.value,
                "question": cfg.question,
                "unit": cfg.unit,
                "options": cfg.options,
                "min_val": cfg.min_val,
                "max_val": cfg.max_val,
                "step": cfg.step,
                "blocker_message": cfg.blocker_message,
                "doc_sources": cfg.doc_sources,
                "guidance": cfg.guidance,
                "partial_ok": cfg.partial_ok,
            }
            for cfg in configs
        ],
    }


@app.post("/api/intake/extract/{industry}/{risk_type}")
async def intake_extract(
    industry: str,
    risk_type: str,
    files: list[UploadFile] = File(...),
    approved_critical_severities: str | None = Query(default=None),
) -> Dict[str, Any]:
    try:
        policy = get_upload_policy(industry, risk_type)
        uploads = await _read_service_uploads(
            files,
            policy["max_files"],
            policy["max_file_bytes"],
            policy["max_total_bytes"],
        )
        sev_list = (
            [s.strip() for s in approved_critical_severities.split(",") if s.strip()]
            if approved_critical_severities
            else None
        )
        extraction = extract_service_documents(
            industry,
            risk_type,
            uploads,
            approved_critical_severities=sev_list,
        )
        review = IntakeSession().evaluate(
            industry,
            risk_type,
            extracted_metrics=extraction.get("metrics"),
        )
        return {
            "extraction": extraction,
            "review": review.to_dict(),
        }
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()


@app.post("/api/intake/answer/{industry}/{risk_type}")
def intake_answer(
    industry: str,
    risk_type: str,
    payload: IntakeAnswerRequest,
) -> Dict[str, Any]:
    if not get_intake_config(industry, risk_type):
        raise HTTPException(
            status_code=404,
            detail=f"Smart Intake is not configured for {industry.upper()}/{risk_type.upper()}.",
        )
    mapped = QuestionMapper().map_answers(industry, risk_type, payload.answers)
    return {
        "industry": industry.upper(),
        "risk_type": risk_type.upper(),
        "mapped_values": [
            {
                "model_field": item.model_field,
                "value": item.value,
                "source_label": item.source_label,
                "computation_trace": item.computation_trace,
                "is_valid": item.is_valid,
                "error": item.error,
            }
            for item in mapped
        ],
    }


@app.post("/api/intake/review/{industry}/{risk_type}")
def intake_review(
    industry: str,
    risk_type: str,
    payload: IntakeReviewRequest,
) -> Dict[str, Any]:
    try:
        review = IntakeSession().evaluate(
            industry,
            risk_type,
            extracted_metrics=payload.extracted_metrics,
            question_answers=payload.question_answers,
            manual_overrides=payload.manual_overrides,
        )
        return review.to_dict()
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/api/intake/submit/{industry}/{risk_type}")
def intake_submit(
    industry: str,
    risk_type: str,
    payload: IntakeReviewRequest,
) -> Dict[str, Any]:
    try:
        review = IntakeSession().evaluate(
            industry,
            risk_type,
            extracted_metrics=payload.extracted_metrics,
            question_answers=payload.question_answers,
            manual_overrides=payload.manual_overrides,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    if not review.ready_to_submit:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Assessment cannot proceed until all required and technical-evidence fields are resolved.",
                "missing_fields": review.missing_fields,
                "blocked_fields": review.blocked_fields,
                "invalid_fields": review.invalid_fields,
            },
        )

    result = _public_assessment(
        industry,
        risk_type,
        review.model_input,
        source_context="SMART_INTAKE",
    )
    result["intake_summary"] = {
        "source_summary": review.source_summary,
        "evidence_status": review.evidence_status,
    }
    return result


@app.post("/api/demo/project-assessments")
def demo_project_assessment(payload: ProjectDemoAssessmentRequest) -> Dict[str, Any]:
    return _public_assessment(
        "IT",
        "PROJECT",
        payload.data,
        source_context="UPLOADED_PROJECT_EVIDENCE",
    )


@app.post("/api/demo/reports/pdf")
def public_demo_pdf_report(payload: DemoReportRequest) -> Response:
    return Response(
        content=ReportBuilder.build_pdf_report(payload.model_dump()),
        media_type="application/pdf",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="credilens-report.pdf"',
        },
    )


async def _read_project_uploads(
    files: list[UploadFile],
    limits: ScanLimits,
) -> list[tuple[str, bytes]]:
    if not files:
        raise ScanError("Upload at least one supported project file")
    if len(files) > limits.max_files:
        raise ScanError(f"Upload no more than {limits.max_files} files", 413)
    uploads: list[tuple[str, bytes]] = []
    total_size = 0
    try:
        for upload in files:
            filename = upload.filename or ""
            content = bytearray()
            while chunk := await upload.read(64 * 1024):
                total_size += len(chunk)
                if len(content) + len(chunk) > limits.max_file_bytes:
                    raise ScanError("An uploaded file exceeds the per-file upload limit", 413)
                if total_size > limits.max_upload_bytes:
                    raise ScanError("Combined upload size exceeds the configured upload limit", 413)
                content.extend(chunk)
            uploads.append((filename, bytes(content)))
    finally:
        for upload in files:
            await upload.close()
    return uploads


@app.post(
    "/api/v1/project-scan",
    dependencies=[Depends(require_role("analyst"))],
)
async def project_scan(files: list[UploadFile] = File(...)) -> Dict[str, Any]:
    limits = ScanLimits.from_environment()
    try:
        uploads = await _read_project_uploads(files, limits)
        report = scan_uploads(uploads, limits)
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()
    return {"status": "SUCCESS", "report": report}


@app.post("/api/demo/file-analysis")
async def public_file_analysis(
    files: list[UploadFile] = File(...),
    repository_url: str | None = Form(default=None, max_length=500),
) -> Dict[str, Any]:
    limits = ScanLimits(
        max_upload_bytes=2 * 1024 * 1024,
        max_file_bytes=1024 * 1024,
        max_archive_member_bytes=512 * 1024,
        max_archive_total_bytes=2 * 1024 * 1024,
        max_files=3,
        max_archive_entries=100,
        max_archive_depth=8,
        max_compression_ratio=50,
        max_analysis_seconds=5,
    )
    try:
        repository_reference = _safe_repository_reference(repository_url)
        uploads = await _read_project_uploads(files, limits)
        report = scan_uploads(uploads, limits)
        report["repository_reference"] = repository_reference
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()
    report["public_demo_mode"] = True
    report["data_source"] = "User-uploaded files; contents are not necessarily synthetic."
    report["analysis_category"] = detect_analysis_category(report)
    report["available_categories"] = category_options()
    return {"status": "SUCCESS", "report": report}


def _safe_repository_reference(repository_url: str | None) -> Dict[str, str] | None:
    if repository_url is None or not repository_url.strip():
        return None
    try:
        parsed = urlsplit(repository_url.strip())
        host = parsed.hostname
        if (
            parsed.scheme != "https"
            or host not in {"github.com", "gitlab.com"}
            or parsed.netloc.casefold() != host
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
        parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(parts) != 2:
            raise ValueError
        owner, repository = parts
        if repository.endswith(".git"):
            repository = repository[:-4]
        if (
            not owner
            or not repository
            or owner in {".", ".."}
            or repository in {".", ".."}
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", owner)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", repository)
        ):
            raise ValueError
    except ValueError as error:
        raise ScanError(
            "Repository reference must be a public HTTPS GitHub or GitLab repository URL without credentials, query, or fragment."
        ) from error
    safe_url = f"https://{host}/{owner}/{repository}"
    return {
        "url": safe_url,
        "access_status": "NOT_FETCHED",
        "note": "Recorded as a user-provided reference only; the server did not clone or fetch the repository.",
    }


@app.post("/api/demo/cyber-analysis")
async def public_cyber_analysis(files: list[UploadFile] = File(...)) -> Dict[str, Any]:
    try:
        policy = get_upload_policy("IT", "CYBER")
        uploads = await _read_service_uploads(
            files,
            policy["max_files"],
            policy["max_file_bytes"],
            policy["max_total_bytes"],
        )
        validate_service_uploads("IT", "CYBER", uploads)
        report = scan_cyber_uploads(
            uploads,
            ScanLimits(
                max_upload_bytes=policy["max_total_bytes"],
                max_file_bytes=policy["max_file_bytes"],
            ),
        )
    except ScanError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        for upload in files:
            await upload.close()
    return {"status": "SUCCESS", "report": report}


@app.get("/api/model-info", dependencies=[Depends(require_role("analyst"))])
def model_info() -> Dict[str, Any]:
    return {
        "model_versions": engine.model_metadata,
        "supported_industries": engine.registry.get_supported_industries(),
        "registered_models": engine.get_registered_models(),
    }


@app.get("/api/analytics/graphs")
def analytics_graphs(
    principal: Dict[str, str] = Depends(require_role("analyst")),
    start_date: date | None = None,
    end_date: date | None = None,
    interval: Literal["day", "week", "month"] = "month",
    industry: str | None = Query(default=None, min_length=1, max_length=32),
    risk_type: str | None = Query(default=None, min_length=1, max_length=32),
) -> Dict[str, Any]:
    if start_date is not None and end_date is not None and start_date > end_date:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date")
    records = engine.audit_store.list(
        limit=None,
        industry=industry.upper() if industry else None,
        risk_type=risk_type.upper() if risk_type else None,
        tenant_id=principal["tenant_id"],
    )
    return build_graph_payload(
        records,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
    )


@app.post("/api/risk/predict")
def predict(
    payload: RiskRequest,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    result = engine.evaluate(
        payload.model_dump(),
        tenant_id=principal["tenant_id"],
    )
    if result.get("status") == "INVALID_INPUT":
        raise HTTPException(status_code=422, detail=result["errors"])
    return result


@app.post("/api/risk/explain")
def explain(
    payload: ExplainRequest,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    result = engine.explain(
        payload.model_dump(),
        tenant_id=principal["tenant_id"],
    )
    if result.get("status") == "INVALID_INPUT":
        raise HTTPException(status_code=422, detail=result["errors"])
    return result


def _get_record_or_404(audit_id: str, tenant_id: str) -> Dict[str, Any]:
    record = engine.get_audit_record(audit_id, tenant_id=tenant_id)
    if record.get("status") == "NOT_FOUND":
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record


@app.get("/api/risk/{risk_id}")
def get_risk(
    risk_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    return _get_record_or_404(risk_id, principal["tenant_id"])


@app.get("/api/audit")
def list_audits(
    principal: Dict[str, str] = Depends(require_role("analyst")),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    industry: str | None = None,
    risk_type: str | None = None,
    decision: str | None = None,
) -> Dict[str, Any]:
    records = engine.audit_store.list(
        limit=limit,
        offset=offset,
        industry=industry.upper() if industry else None,
        risk_type=risk_type.upper() if risk_type else None,
        decision=decision.upper() if decision else None,
        tenant_id=principal["tenant_id"],
    )
    return {
        "items": [
            {
                key: record.get(key)
                for key in (
                    "audit_id",
                    "application_id",
                    "organization",
                    "industry",
                    "risk_type",
                    "timestamp",
                    "risk_probability",
                    "risk_level",
                    "decision",
                    "compliance_status",
                    "scoring_method",
                )
            }
            for record in records
        ],
        "total": engine.audit_store.count(
            industry=industry.upper() if industry else None,
            risk_type=risk_type.upper() if risk_type else None,
            decision=decision.upper() if decision else None,
            tenant_id=principal["tenant_id"],
        ),
        "limit": limit,
        "offset": offset,
    }


@app.get("/api/audit/{audit_id}")
def get_audit(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    return _get_record_or_404(audit_id, principal["tenant_id"])


@app.get("/api/audit/{audit_id}/events")
def get_audit_events(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    _get_record_or_404(audit_id, principal["tenant_id"])
    return {
        "audit_id": audit_id,
        "events": engine.audit_store.events(
            audit_id,
            tenant_id=principal["tenant_id"],
        ),
    }


@app.get("/api/compliance/{audit_id}")
def get_compliance(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    _get_record_or_404(audit_id, principal["tenant_id"])
    return engine.get_compliance_record(
        audit_id,
        tenant_id=principal["tenant_id"],
    )


@app.get("/api/reports/{audit_id}/json")
def get_json_report(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    record = _get_record_or_404(audit_id, principal["tenant_id"])
    return ReportBuilder.build_json_report(record)


@app.get("/api/reports/{audit_id}/html")
def get_html_report(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> HTMLResponse:
    record = _get_record_or_404(audit_id, principal["tenant_id"])
    return HTMLResponse(
        ReportBuilder.build_html_report(record),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/reports/{audit_id}/png")
def get_png_report(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Response:
    record = _get_record_or_404(audit_id, principal["tenant_id"])
    return Response(
        content=ReportBuilder.build_png_report(record),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/reports/{audit_id}/pdf")
def get_pdf_report(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Response:
    record = _get_record_or_404(audit_id, principal["tenant_id"])
    return Response(
        content=ReportBuilder.build_pdf_report(record),
        media_type="application/pdf",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="credilens-report.pdf"',
        },
    )


@app.get("/api/audit/{audit_id}/decision")
def get_decision(
    audit_id: str,
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    record = _get_record_or_404(audit_id, principal["tenant_id"])
    return {
        "audit_id": audit_id,
        "status": record.get("status", "SUCCESS"),
        "decision": record.get("decision"),
        "decision_trace": record.get("decision_trace", {}),
        "evidence": record.get("evidence", {}),
    }


@app.post("/api/audit/{audit_id}/review")
def review_decision(
    audit_id: str,
    payload: ReviewDecisionRequest,
    principal: Dict[str, str] = Depends(require_role("reviewer")),
) -> Dict[str, Any]:
    record = engine.record_human_decision(
        audit_id,
        reviewer=principal["subject"],
        reviewer_comment=payload.reviewer_comment,
        final_decision=payload.final_decision,
        tenant_id=principal["tenant_id"],
    )
    if record.get("status") == "NOT_FOUND":
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record


@app.get("/api/summary")
def project_summary(
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    records = engine.audit_store.list(limit=1, tenant_id=principal["tenant_id"])
    return {
        "total_audits": engine.audit_store.count(tenant_id=principal["tenant_id"]),
        "pending_human_review": engine.audit_store.pending_review_count(
            tenant_id=principal["tenant_id"]
        ),
        "total_industries": len(engine.registry.get_supported_industries()),
        "supported_industries": engine.registry.get_supported_industries(),
        "module_count": sum(
            len(IndustryRegistry.get_risk_types(industry))
            for industry in IndustryRegistry.get_supported_industries()
        ),
        "latest_audit_id": records[0].get("audit_id") if records else None,
        "latest_decision": records[0].get("decision") if records else None,
    }


@app.get("/api/system/status")
def system_status(
    principal: Dict[str, str] = Depends(require_role("analyst")),
) -> Dict[str, Any]:
    return {
        "status": "ok",
        "application": "CrediLens AI",
        "version": "0.1.0",
        "total_audits": engine.audit_store.count(tenant_id=principal["tenant_id"]),
        "pending_human_review": engine.audit_store.pending_review_count(
            tenant_id=principal["tenant_id"]
        ),
        "supported_industries": engine.registry.get_supported_industries(),
        "module_count": sum(len(IndustryRegistry.get_risk_types(industry)) for industry in IndustryRegistry.get_supported_industries()),
    }


@app.get("/api/config/industries", dependencies=[Depends(require_role("analyst"))])
def industries() -> Dict[str, Any]:
    return {
        "industries": {
            industry: {"risk_types": IndustryRegistry.get_risk_types(industry)}
            for industry in IndustryRegistry.get_supported_industries()
        }
    }


@app.get("/api/config/risk-types", dependencies=[Depends(require_role("analyst"))])
def risk_types() -> Dict[str, Any]:
    return {"risk_types": {industry: IndustryRegistry.get_risk_types(industry) for industry in IndustryRegistry.get_supported_industries()}}


@app.get("/api/config/modules", dependencies=[Depends(require_role("analyst"))])
def modules() -> Dict[str, Any]:
    response: Dict[str, Any] = {}
    for industry in IndustryRegistry.get_supported_industries():
        response[industry] = {}
        for risk_type in IndustryRegistry.get_risk_types(industry):
            module = engine.resolve_module(industry, risk_type)
            if module:
                response[industry][risk_type] = {
                    "model_version": module.get("default_model_version") or module.get("model_version") or module.get("default_model"),
                    "features": module.get("features", []),
                    "categorical_features": module.get("categorical_features", {}),
                    "policy": module.get("policy", {}),
                    "monitor_threshold": module.get("monitor_threshold", 0.4),
                    "human_review_threshold": module.get("human_review_threshold", 0.55),
                }
    return {"modules": response}
