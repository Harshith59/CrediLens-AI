import os
import json
import io
import zipfile
from unittest.mock import patch
import unittest

import pandas as pd
from pypdf import PdfReader
from sklearn.compose import ColumnTransformer
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from credilens_ai.audit.store import AuditStore
from credilens_ai.api.app import app, engine


class ApiFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_audit_store = engine.audit_store
        engine.audit_store = AuditStore()

    @classmethod
    def tearDownClass(cls):
        engine.audit_store.close()
        engine.audit_store = cls.original_audit_store

    def setUp(self):
        self.auth_environment = patch.dict(os.environ, {
            "CREDILENS_API_KEYS": (
                '{"local-analyst-key-123456789012345678901234":'
                '{"role":"analyst","subject":"local-analyst","tenant_id":"local-team"},'
                '"local-reviewer-key-123456789012345678901234":'
                '{"role":"reviewer","subject":"local-reviewer","tenant_id":"local-team"},'
                '"other-team-analyst-key-12345678901234567890":'
                '{"role":"analyst","subject":"other-analyst","tenant_id":"other-team"},'
                '"other-team-reviewer-key-12345678901234567890":'
                '{"role":"reviewer","subject":"other-reviewer","tenant_id":"other-team"}}'
            ),
        })
        self.auth_environment.start()
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.headers["X-API-Key"] = "local-analyst-key-123456789012345678901234"

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.auth_environment.stop()

    def test_predict_and_explain_endpoints(self):
        payload = {
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {
                "team_size": 12,
                "bug_count": 45,
                "critical_bugs": 8,
                "pending_tasks": 28,
                "test_coverage": 61,
                "technical_debt": "High",
            },
        }
        predict_response = self.client.post("/api/risk/predict", json=payload)
        self.assertEqual(predict_response.status_code, 200)
        body = predict_response.json()
        self.assertIn("risk_probability", body)
        self.assertIn("decision", body)

        explain_response = self.client.post("/api/risk/explain", json={"industry": "IT", "risk_type": "PROJECT", "data": payload["data"]})
        self.assertEqual(explain_response.status_code, 200)
        explain_body = explain_response.json()
        self.assertIn("explainability", explain_body)

    def test_explain_endpoint_uses_unpersisted_reference_data_for_lime(self):
        feature_columns = [
            "team_size",
            "bug_count",
            "critical_bugs",
            "pending_tasks",
            "test_coverage",
            "technical_debt",
        ]
        training_rows = pd.DataFrame([
            [4, 5, 0, 3, 90, "Low"],
            [8, 15, 2, 8, 75, "Medium"],
            [12, 30, 5, 15, 60, "High"],
            [16, 45, 8, 22, 45, "Critical"],
            [6, 8, 1, 5, 85, "Low"],
            [10, 22, 3, 12, 68, "Medium"],
            [14, 38, 6, 18, 55, "High"],
            [18, 55, 10, 28, 35, "Critical"],
        ], columns=feature_columns)
        model = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore"), ["technical_debt"]),
                ("numeric", "passthrough", [name for name in feature_columns if name != "technical_debt"]),
            ])),
            ("classifier", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]).fit(training_rows, [0, 0, 1, 1, 0, 0, 1, 1])
        previous_models = engine._registered_models
        engine._registered_models = previous_models.copy()
        self.addCleanup(setattr, engine, "_registered_models", previous_models)
        engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=model,
            feature_columns=feature_columns,
        )
        assessment_data = {
            "team_size": 8,
            "bug_count": 15,
            "critical_bugs": 2,
            "pending_tasks": 8,
            "test_coverage": 75,
            "technical_debt": "Medium",
        }
        reference_data = [
            {"team_size": 4, "bug_count": 5, "critical_bugs": 0, "pending_tasks": 3, "test_coverage": 90, "technical_debt": "Low"},
            {"team_size": 12, "bug_count": 30, "critical_bugs": 5, "pending_tasks": 15, "test_coverage": 60, "technical_debt": "High"},
            {"team_size": 16, "bug_count": 45, "critical_bugs": 8, "pending_tasks": 22, "test_coverage": 45, "technical_debt": "Critical"},
        ]

        response = self.client.post("/api/risk/explain", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": assessment_data,
            "reference_data": reference_data,
        })

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        lime = result["explainability"]["lime"]
        self.assertTrue(lime["attribution_available"], lime["notes"])
        self.assertEqual(lime["method"], "lime")
        self.assertAlmostEqual(lime["output_value"], result["risk_probability"])
        audit_record = engine.get_audit_record(result["assessment_id"])
        self.assertNotIn("reference_data", audit_record)
        self.assertNotIn(
            "reference_data",
            audit_record["decision_trace"]["input_snapshot"],
        )

    def test_home_redirects_to_dashboard(self):
        response = self.client.get("/", follow_redirects=False)

        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/dashboard")

    def test_public_catalog_is_available_without_authentication(self):
        self.client.headers.pop("X-API-Key")

        catalog_response = self.client.get("/api/catalog")
        demo_modules_response = self.client.get("/api/demo/modules")
        protected_response = self.client.get("/api/config/modules")
        private_audit_response = self.client.get("/api/audit")
        reviewer_action_response = self.client.post(
            "/api/audit/private-id/review",
            json={"final_decision": "APPROVED"},
        )
        dashboard_response = self.client.get("/dashboard")

        self.assertEqual(catalog_response.status_code, 200)
        catalog = catalog_response.json()
        self.assertEqual(catalog["industries"], ["BANKING", "IT", "MANUFACTURING"])
        self.assertEqual(catalog["module_count"], 7)
        self.assertEqual(set(catalog["modules"]), set(catalog["industries"]))
        self.assertEqual(catalog["modules"]["IT"], ["CYBER", "OPERATIONAL", "PROJECT"])
        self.assertEqual(demo_modules_response.status_code, 200)
        demo_modules = demo_modules_response.json()["modules"]
        for industry, risk_types in catalog["modules"].items():
            self.assertEqual(set(demo_modules[industry]), set(risk_types))
            for risk_type, module in demo_modules[industry].items():
                self.assertEqual(set(module["sample"]), set(module["features"]))
        self.assertEqual(protected_response.status_code, 401)
        self.assertEqual(private_audit_response.status_code, 401)
        self.assertEqual(reviewer_action_response.status_code, 401)
        self.assertEqual(dashboard_response.status_code, 200)
        self.assertIn("Drop files here or choose files", dashboard_response.text)
        self.assertIn('fetch("/api/demo/file-analysis"', dashboard_response.text)
        self.assertIn('setAttribute("role", "meter")', dashboard_response.text)
        self.assertIn("Exact backend value (JSON risk_probability)", dashboard_response.text)
        self.assertIn('class="app-shell"', dashboard_response.text)
        self.assertIn('aria-label="Primary navigation"', dashboard_response.text)
        self.assertIn("Assessment history", dashboard_response.text)
        self.assertIn("Review the extracted values", dashboard_response.text)
        self.assertIn("Answer one question at a time", dashboard_response.text)
        self.assertIn('addEventListener("click", continueToQuestions)', dashboard_response.text)
        self.assertIn('addEventListener("click", advanceIntakeQuestion)', dashboard_response.text)
        self.assertIn('addEventListener("click", markCurrentQuestionUnknown)', dashboard_response.text)
        self.assertIn('data-panel="project-scanner"', dashboard_response.text)
        self.assertIn("chart.js@4.4.7", dashboard_response.text)
        self.assertIn("Use dark mode", dashboard_response.text)
        self.assertIn('aria-pressed="false"', dashboard_response.text)
        self.assertIn("Flagged benchmark transactions", dashboard_response.text)
        self.assertIn("Credit assessment inputs", dashboard_response.text)
        self.assertIn("Security signals supplied", dashboard_response.text)
        self.assertIn("Equipment readings and records", dashboard_response.text)
        self.assertIn("Supplier and inventory signals", dashboard_response.text)
        self.assertIn("View chart data as an accessible table", dashboard_response.text)
        self.assertIn("usesSharedReport", dashboard_response.text)
        self.assertIn("What to do next", dashboard_response.text)
        self.assertIn("Download PDF", dashboard_response.text)
        for service_name in (
            "Credit Risk",
            "Fraud Risk",
            "IT Project Risk",
            "Cyber Risk",
            "Equipment Risk",
            "Supply Chain Risk",
        ):
            self.assertIn(service_name, dashboard_response.text)

    def test_public_demo_assessment_uses_real_engine_without_private_audit_writes(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]
        audit_count_before = engine.audit_store.count()

        response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": sample,
        })

        self.assertEqual(response.status_code, 200)
        assessment = response.json()
        self.assertEqual(assessment["status"], "SUCCESS")
        self.assertEqual(assessment["scoring_method"], "HEURISTIC")
        self.assertGreaterEqual(assessment["risk_probability"], 0.0)
        self.assertLessEqual(assessment["risk_probability"], 1.0)
        self.assertEqual(len(assessment["input_factors"]), len(sample))
        self.assertIn("not a trained-model prediction", assessment["method_description"])
        report = assessment["report"]
        self.assertEqual(set(report), {
            "report_type",
            "demo",
            "disclaimer",
            "data_source",
            "industry",
            "risk_type",
            "risk_probability",
            "risk_level",
            "decision",
            "scoring_method",
            "scoring_method_description",
            "timestamp",
            "inputs",
            "explanation",
            "recommendations",
            "model_reasons",
            "fairness_audit",
            "training_metrics",
            "model_comparison",
            "derived_factors",
        })
        self.assertEqual(report["inputs"], sample)
        self.assertEqual(report["industry"], "IT")
        self.assertEqual(report["risk_type"], "PROJECT")
        self.assertEqual(report["risk_probability"], assessment["risk_probability"])
        self.assertEqual(report["risk_level"], assessment["risk_level"])
        self.assertEqual(report["decision"], assessment["decision"])
        self.assertEqual(report["scoring_method"], "HEURISTIC")
        self.assertEqual(report["timestamp"], assessment["timestamp"])
        self.assertIn("Synthetic demonstration only", report["disclaimer"])
        self.assertEqual(report["data_source"], "Synthetic demonstration inputs")
        self.assertFalse(report["explanation"]["attribution_available"])
        self.assertIn("not model feature attributions", report["explanation"]["limitation"])
        self.assertTrue(report["explanation"]["summary"])
        self.assertEqual(report["recommendations"][0], assessment["recommendation"])
        self.assertIn("Triage the reported critical bugs", report["recommendations"][1])
        self.assertEqual(assessment["recommendations"], report["recommendations"])
        self.assertNotIn("audit_id", report)
        self.assertNotIn("api_key", report)
        self.assertNotIn("credentials", report)
        self.assertNotIn("governance", report)
        self.assertNotIn("private audit", json.dumps(report).lower())
        self.assertTrue(assessment["demo"])
        self.assertFalse(assessment["persisted"])
        self.assertNotIn("audit_id", assessment)
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_public_demo_repeated_assessments_return_consistent_unpersisted_results(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["MANUFACTURING"]["EQUIPMENT"]["sample"]
        audit_count_before = engine.audit_store.count()

        results = [
            self.client.post("/api/demo/assessments", json={
                "industry": "MANUFACTURING",
                "risk_type": "EQUIPMENT",
                "data": sample,
            })
            for _ in range(2)
        ]

        for response in results:
            self.assertEqual(response.status_code, 200, response.text)
        first, second = (response.json() for response in results)
        for result in (first, second):
            report = result["report"]
            self.assertEqual(result["risk_probability"], report["risk_probability"])
            self.assertEqual(result["risk_level"], report["risk_level"])
            self.assertEqual(result["decision"], report["decision"])
            self.assertEqual(result["recommendations"], report["recommendations"])
            self.assertIn("overdue maintenance", " ".join(result["recommendations"]).lower())
            self.assertEqual(result["input_factors"], [
                {"name": name, "value": value} for name, value in sample.items()
            ])
            self.assertFalse(result["persisted"])
        self.assertEqual(first["risk_probability"], second["risk_probability"])
        self.assertEqual(first["risk_level"], second["risk_level"])
        self.assertEqual(first["decision"], second["decision"])
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_project_scan_requires_analyst_auth_and_returns_safe_json_evidence(self):
        self.client.headers.pop("X-API-Key")
        unauthenticated = self.client.post(
            "/api/v1/project-scan",
            files={"files": ("notes.md", b"Team size: 3", "text/markdown")},
        )
        self.assertEqual(unauthenticated.status_code, 401)
        self.client.headers["X-API-Key"] = "local-analyst-key-123456789012345678901234"

        response = self.client.post(
            "/api/v1/project-scan",
            files={"files": ("notes.md", b"Team size: 3\nAPI_KEY='sk_live_secret_value_12345'", "text/markdown")},
        )

        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()["report"]
        self.assertTrue(response.headers["content-type"].startswith("application/json"))
        self.assertEqual(report["report_type"], "PROJECT_SCAN")
        self.assertEqual(report["metrics"]["team_size"]["value"], 3)
        self.assertIn("notes.md", report["files_analyzed"])
        self.assertNotIn("sk_live_secret_value_12345", json.dumps(report))
        self.assertIn("Download scan JSON", self.client.get("/dashboard").text)
        self.assertEqual(json.loads(response.text)["report"]["scan_id"], report["scan_id"])

    def test_public_file_analysis_detects_project_and_accepts_multiple_files_without_auth(self):
        self.client.headers.pop("X-API-Key")
        project = io.BytesIO()
        with zipfile.ZipFile(project, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("src/app.py", b"print('not executed')")
            archive.writestr("coverage.json", b'{"totals":{"percent_covered":83}}')
        audit_count_before = engine.audit_store.count()
        response = self.client.post(
            "/api/demo/file-analysis",
            files=[
                ("files", ("README.md", b"Team size: 5\nBug count: 2", "text/markdown")),
                ("files", ("project.zip", project.getvalue(), "application/zip")),
            ],
        )

        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()["report"]
        self.assertEqual(report["analysis_category"]["category"], "IT_PROJECT")
        self.assertEqual(report["analysis_category"]["confidence"], "HIGH")
        self.assertFalse(report["analysis_category"]["requires_confirmation"])
        self.assertTrue(report["analysis_category"]["supported"])
        self.assertIn("multiple explicitly labelled project metrics", report["analysis_category"]["reason"])
        self.assertTrue(report["public_demo_mode"])
        self.assertEqual(report["data_source"], "User-uploaded files; contents are not necessarily synthetic.")
        self.assertEqual(report["metrics"]["team_size"]["value"], 5)
        self.assertEqual(report["metrics"]["test_coverage"]["value"], 83)
        self.assertEqual(len(report["uploaded_filenames"]), 2)
        self.assertNotIn("print('not executed')", json.dumps(report))
        self.assertFalse(report["demo"])
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_public_file_analysis_requires_category_confirmation_when_project_structure_is_absent(self):
        self.client.headers.pop("X-API-Key")
        response = self.client.post(
            "/api/demo/file-analysis",
            files={"files": ("resume.txt", b"Experience: analyst\nEducation: economics", "text/plain")},
        )

        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()["report"]
        self.assertEqual(report["analysis_category"]["category"], "UNCERTAIN")
        self.assertEqual(report["analysis_category"]["suggested_category"], "RESUME_JOB")
        self.assertEqual(report["analysis_category"]["confidence"], "LOW")
        self.assertTrue(report["analysis_category"]["requires_confirmation"])
        self.assertFalse(report["analysis_category"]["supported"])
        self.assertTrue(any(
            option["category"] == "RESUME_JOB" and not option["supported_for_uploads"]
            for option in report["available_categories"]
        ))

    def test_public_file_analysis_rejects_unsupported_and_too_many_files(self):
        self.client.headers.pop("X-API-Key")
        unsupported = self.client.post(
            "/api/demo/file-analysis",
            files={"files": ("installer.exe", b"must not run", "application/octet-stream")},
        )
        too_many = self.client.post(
            "/api/demo/file-analysis",
            files=[
                ("files", (f"notes-{index}.txt", b"small", "text/plain"))
                for index in range(4)
            ],
        )

        self.assertEqual(unsupported.status_code, 400)
        self.assertIn("Unsupported file type", unsupported.json()["detail"])
        self.assertEqual(too_many.status_code, 413)
        self.assertIn("no more than 3", too_many.json()["detail"])

    def test_uploaded_project_assessment_uses_non_synthetic_report_disclaimer(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]
        audit_count_before = engine.audit_store.count()

        response = self.client.post(
            "/api/demo/project-assessments",
            json={"data": sample},
        )

        self.assertEqual(response.status_code, 200, response.text)
        assessment = response.json()
        report = assessment["report"]
        self.assertEqual(report["report_type"], "PUBLIC_FILE_ANALYSIS")
        self.assertEqual(report["data_source"], "User-supplied values after file review; source correspondence is not verified.")
        self.assertIn("does not verify that those values came from the uploaded files", report["disclaimer"])
        self.assertNotIn("Synthetic demonstration only", report["disclaimer"])
        self.assertEqual(report["risk_probability"], assessment["risk_probability"])
        self.assertEqual(report["risk_level"], assessment["risk_level"])
        self.assertEqual(report["decision"], assessment["decision"])
        self.assertEqual(assessment["verification_status"], "REQUIRES_HUMAN_VERIFICATION")
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_project_scan_uses_existing_engine_and_does_not_persist_uploaded_data(self):
        project = io.BytesIO()
        with zipfile.ZipFile(project, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "README.md",
                b"Team size: 8\nBug count: 4\nCritical bugs: 1\n"
                b"Pending tasks: 3\nTechnical debt: Medium\n",
            )
            archive.writestr("coverage.json", b'{"totals":{"percent_covered":72}}')

        audit_count_before = engine.audit_store.count()
        scan_response = self.client.post(
            "/api/v1/project-scan",
            files={"files": ("synthetic-project.zip", project.getvalue(), "application/zip")},
        )
        self.assertEqual(scan_response.status_code, 200, scan_response.text)
        metrics = scan_response.json()["report"]["metrics"]
        assessment_inputs = {name: record["value"] for name, record in metrics.items()}
        self.assertEqual(set(assessment_inputs.values()), {8, 4, 1, 3, 72, "Medium"})

        assessment_response = self.client.post(
            "/api/demo/assessments",
            json={"industry": "IT", "risk_type": "PROJECT", "data": assessment_inputs},
        )
        self.assertEqual(assessment_response.status_code, 200, assessment_response.text)
        assessment = assessment_response.json()
        expected = engine.evaluate(
            {"industry": "IT", "risk_type": "PROJECT", "data": assessment_inputs},
            persist_audit=False,
        )
        self.assertEqual(assessment["risk_probability"], expected["risk_probability"])
        self.assertEqual(assessment["risk_level"], expected["risk_level"])
        self.assertEqual(assessment["decision"], expected["decision"])
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_project_scan_rejects_malformed_or_unsupported_uploads(self):
        malformed_zip = self.client.post(
            "/api/v1/project-scan",
            files={"files": ("bad.zip", b"not a ZIP", "application/zip")},
        )
        unsupported = self.client.post(
            "/api/v1/project-scan",
            files={"files": ("installer.exe", b"do not run", "application/octet-stream")},
        )
        self.assertEqual(malformed_zip.status_code, 400)
        self.assertEqual(unsupported.status_code, 400)

    def test_project_scan_enforces_configured_upload_bytes(self):
        with patch.dict(os.environ, {"CREDILENS_SCAN_MAX_UPLOAD_BYTES": "20"}):
            response = self.client.post(
                "/api/v1/project-scan",
                files={"files": ("notes.txt", b"x" * 21, "text/plain")},
            )
        self.assertEqual(response.status_code, 413)
        self.assertIn("upload limit", response.json()["detail"].lower())

    def test_public_demo_rejects_credentials_and_private_fields(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]
        private_sentinel = "private-demo-api-key-sentinel"
        response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**sample, "api_key": private_sentinel},
            "audit_id": "private-audit-record",
        })

        self.assertEqual(response.status_code, 422)
        self.assertNotIn(private_sentinel, response.text)
        self.assertNotIn("private-audit-record", response.text)

    def test_public_demo_report_round_trips_as_downloadable_json(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]
        response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": sample,
        })

        self.assertEqual(response.status_code, 200, response.text)
        downloaded_json = json.dumps(response.json()["report"])
        downloaded_report = json.loads(downloaded_json)

        self.assertEqual(downloaded_report["inputs"], sample)
        self.assertEqual(downloaded_report["report_type"], "PUBLIC_DEMO")
        self.assertEqual(
            downloaded_report["risk_probability"],
            response.json()["risk_probability"],
        )
        self.assertEqual(downloaded_report["risk_level"], response.json()["risk_level"])
        self.assertEqual(downloaded_report["decision"], "HUMAN_REVIEW")
        self.assertEqual(
            downloaded_report["recommendations"],
            response.json()["recommendations"],
        )
        self.assertIn("Do not use this result", downloaded_report["disclaimer"])

    def test_public_project_pdf_report_is_downloadable_and_unpersisted(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]
        assessment_response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": sample,
        })
        self.assertEqual(assessment_response.status_code, 200, assessment_response.text)
        assessment_report = assessment_response.json()["report"]
        pdf_payload = {
            key: assessment_report[key]
            for key in (
                "report_type",
                "demo",
                "disclaimer",
                "data_source",
                "industry",
                "risk_type",
                "risk_probability",
                "risk_level",
                "decision",
                "scoring_method",
                "scoring_method_description",
                "timestamp",
                "inputs",
                "recommendations",
            )
        }
        audit_count_before = engine.audit_store.count()

        pdf_response = self.client.post("/api/demo/reports/pdf", json=pdf_payload)

        self.assertEqual(pdf_response.status_code, 200, pdf_response.text)
        self.assertEqual(pdf_response.headers["content-type"], "application/pdf")
        self.assertIn("attachment", pdf_response.headers["content-disposition"])
        self.assertTrue(pdf_response.content.startswith(b"%PDF-"))
        pdf_text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf_response.content)).pages)
        self.assertIn("IT / PROJECT", pdf_text)
        self.assertIn("What to do next", pdf_text)
        self.assertIn("Rule-based scoring", pdf_text)
        self.assertIn("Synthetic demonstration only", pdf_text)
        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_public_project_pdf_report_validates_untrusted_payload(self):
        self.client.headers.pop("X-API-Key")
        response = self.client.post("/api/demo/reports/pdf", json={
            "report_type": "PUBLIC_DEMO",
            "demo": True,
            "disclaimer": "Demo only",
            "data_source": "Synthetic demonstration inputs",
            "industry": "IT",
            "risk_type": "PROJECT",
            "risk_probability": 1.5,
            "risk_level": "HIGH",
            "decision": "HUMAN_REVIEW",
            "scoring_method": "HEURISTIC",
            "scoring_method_description": "Rule-based heuristic",
            "timestamp": "now",
            "inputs": {},
            "recommendations": [],
        })
        self.assertEqual(response.status_code, 422)

    def test_public_demo_report_labels_registered_trained_model_prediction(self):
        class DemoProbabilityModel:
            def predict_proba(self, values):
                return [[0.6, 0.4] for _ in values]

        previous_models = engine._registered_models
        engine._registered_models = previous_models.copy()
        self.addCleanup(setattr, engine, "_registered_models", previous_models)
        engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=DemoProbabilityModel(),
            feature_columns=[
                "team_size",
                "bug_count",
                "critical_bugs",
                "pending_tasks",
                "test_coverage",
                "technical_debt",
            ],
        )
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]

        response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": sample,
        })

        self.assertEqual(response.status_code, 200, response.text)
        assessment = response.json()
        self.assertEqual(assessment["scoring_method"], "MODEL")
        self.assertIn("trained model", assessment["method_description"])
        self.assertIn("trained model", assessment["report"]["scoring_method_description"])
        self.assertEqual(assessment["report"]["scoring_method"], "MODEL")
        self.assertFalse(assessment["report"]["explanation"]["attribution_available"])
        self.assertIn("unsupported", assessment["report"]["explanation"]["limitation"])

    def test_public_report_includes_shap_when_it_explains_model_probability(self):
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(
            pd.DataFrame({"team_size": [0, 10, 20, 30]}),
            [0, 0, 1, 1],
        )
        previous_models = engine._registered_models
        engine._registered_models = previous_models.copy()
        self.addCleanup(setattr, engine, "_registered_models", previous_models)
        engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=model,
            feature_columns=["team_size"],
        )
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["IT"]["PROJECT"]["sample"]

        response = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": sample,
        })

        self.assertEqual(response.status_code, 200, response.text)
        assessment = response.json()
        explanation = assessment["report"]["explanation"]
        self.assertTrue(explanation["attribution_available"])
        self.assertEqual(explanation["method"], "shap")
        self.assertEqual(explanation["output_scale"], "positive_class_probability")
        self.assertEqual(
            explanation["output_value"],
            assessment["risk_probability"],
        )
        self.assertAlmostEqual(
            explanation["baseline_value"]
            + sum(explanation["feature_contributions"].values()),
            assessment["risk_probability"],
        )

    def test_every_public_demo_module_accepts_its_synthetic_sample(self):
        self.client.headers.pop("X-API-Key")
        modules = self.client.get("/api/demo/modules").json()["modules"]
        audit_count_before = engine.audit_store.count()

        for industry, risk_types in modules.items():
            for risk_type, module in risk_types.items():
                with self.subTest(industry=industry, risk_type=risk_type):
                    response = self.client.post("/api/demo/assessments", json={
                        "industry": industry,
                        "risk_type": risk_type,
                        "data": module["sample"],
                    })

                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["status"], "SUCCESS")
                    self.assertEqual(response.json()["industry"], industry)
                    self.assertEqual(response.json()["risk_type"], risk_type)
                    self.assertEqual(response.json()["persisted"], False)

        self.assertEqual(engine.audit_store.count(), audit_count_before)

    def test_public_demo_validation_and_protected_data_boundary(self):
        self.client.headers.pop("X-API-Key")

        unsupported = self.client.post("/api/demo/assessments", json={
            "industry": "HEALTHCARE",
            "risk_type": "RISK",
            "data": {},
        })
        incomplete = self.client.post("/api/demo/assessments", json={
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {"loan_amount": 1000},
        })
        out_of_range = self.client.post("/api/demo/assessments", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {
                "team_size": 1,
                "bug_count": 1,
                "critical_bugs": 0,
                "pending_tasks": 0,
                "test_coverage": 101,
                "technical_debt": "Low",
            },
        })
        invalid_number = self.client.post(
            "/api/demo/assessments",
            content=(
                '{"industry":"IT","risk_type":"PROJECT","data":{'
                '"team_size":1,"bug_count":NaN,"critical_bugs":0,'
                '"pending_tasks":0,"test_coverage":100,"technical_debt":"Low"}}'
            ),
            headers={"Content-Type": "application/json"},
        )

        self.assertEqual(unsupported.status_code, 422)
        self.assertEqual(incomplete.status_code, 422)
        self.assertEqual(out_of_range.status_code, 422)
        self.assertEqual(invalid_number.status_code, 422)
        self.assertEqual(self.client.get("/api/summary").status_code, 401)
        self.assertEqual(self.client.get("/api/system/status").status_code, 401)

    def test_public_demo_rejects_oversized_request_bodies(self):
        self.client.headers.pop("X-API-Key")

        response = self.client.post(
            "/api/demo/assessments",
            content=" " * 16385,
            headers={"Content-Type": "application/json"},
        )

        self.assertEqual(response.status_code, 413)
        self.assertNotIn("Traceback", response.text)

    def test_public_demo_works_when_protected_workspace_configuration_is_invalid(self):
        self.client.headers.pop("X-API-Key")
        sample = self.client.get("/api/demo/modules").json()["modules"]["BANKING"]["CREDIT"]["sample"]
        with patch.dict(os.environ, {"CREDILENS_API_KEYS": "invalid-json"}):
            public_response = self.client.post("/api/demo/assessments", json={
                "industry": "BANKING",
                "risk_type": "CREDIT",
                "data": sample,
            })
            protected_response = self.client.get("/api/model-info")

        self.assertEqual(public_response.status_code, 200)
        self.assertEqual(protected_response.status_code, 503)
        self.assertNotIn("invalid-json", protected_response.text)

    def test_protected_endpoint_rejects_invalid_api_key(self):
        self.client.headers["X-API-Key"] = "not-a-valid-key"

        response = self.client.get("/api/model-info")

        self.assertEqual(response.status_code, 401)
        self.assertNotIn("not-a-valid-key", response.text)

    def test_config_and_audit_endpoints(self):
        config_response = self.client.get("/api/config/industries")
        self.assertEqual(config_response.status_code, 200)
        self.assertIn("industries", config_response.json())

        payload = {
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {
                "loan_amount": 50000,
                "existing_debt": 20000,
                "credit_history": "Good",
                "income": 90000,
                "employment_years": 10,
            },
            "application_id": "audit-123",
        }
        predict_response = self.client.post("/api/risk/predict", json=payload)
        self.assertEqual(predict_response.status_code, 200)
        audit_id = predict_response.json()["audit_id"]

        audit_response = self.client.get(f"/api/audit/{audit_id}")
        self.assertEqual(audit_response.status_code, 200)
        self.assertEqual(audit_response.json()["application_id"], "audit-123")

        summary_response = self.client.get("/api/summary")
        self.assertEqual(summary_response.status_code, 200)
        self.assertIn("total_audits", summary_response.json())

        status_response = self.client.get("/api/system/status")
        self.assertEqual(status_response.status_code, 200)
        self.assertIn("status", status_response.json())

        decision_response = self.client.get(f"/api/audit/{audit_id}/decision")
        self.assertEqual(decision_response.status_code, 200)
        self.assertIn("decision_trace", decision_response.json())

        events_response = self.client.get(f"/api/audit/{audit_id}/events")
        self.assertEqual(events_response.status_code, 200)
        self.assertEqual(events_response.json()["events"][0]["event_type"], "ASSESSMENT_CREATED")

        report_response = self.client.get(f"/api/reports/{audit_id}/json")
        html_report_response = self.client.get(f"/api/reports/{audit_id}/html")
        png_report_response = self.client.get(f"/api/reports/{audit_id}/png")
        pdf_report_response = self.client.get(f"/api/reports/{audit_id}/pdf")
        audit_list_response = self.client.get("/api/audit?industry=BANKING&limit=5")
        dashboard_response = self.client.get("/dashboard")
        self.assertEqual(report_response.status_code, 200)
        self.assertEqual(report_response.json()["assessment_id"], audit_id)
        self.assertEqual(html_report_response.status_code, 200)
        self.assertTrue(html_report_response.text.startswith("<html>"))
        self.assertEqual(png_report_response.status_code, 200)
        self.assertEqual(png_report_response.content[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(pdf_report_response.status_code, 200)
        self.assertTrue(pdf_report_response.content.startswith(b"%PDF-"))
        self.assertEqual(audit_list_response.status_code, 200)
        self.assertTrue(all(item["industry"] == "BANKING" for item in audit_list_response.json()["items"]))
        self.assertEqual(dashboard_response.status_code, 200)
        self.assertIn("CrediLens AI", dashboard_response.text)

    def test_persisted_records_and_aggregates_are_isolated_by_authenticated_tenant(self):
        assessment = self.client.post("/api/risk/predict", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "organization": "untrusted-client-organization",
            "data": {
                "team_size": 12,
                "bug_count": 45,
                "critical_bugs": 8,
                "pending_tasks": 28,
                "test_coverage": 61,
                "technical_debt": "High",
            },
        })
        self.assertEqual(assessment.status_code, 200, assessment.text)
        audit_id = assessment.json()["audit_id"]

        self.client.headers["X-API-Key"] = "other-team-analyst-key-12345678901234567890"
        self.assertEqual(self.client.get("/api/audit").json()["total"], 0)
        self.assertEqual(
            self.client.get("/api/analytics/graphs").json()["record_count"],
            0,
        )
        self.assertEqual(self.client.get("/api/summary").json()["total_audits"], 0)
        self.assertEqual(self.client.get(f"/api/audit/{audit_id}").status_code, 404)
        self.assertEqual(self.client.get(f"/api/risk/{audit_id}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/api/audit/{audit_id}/events").status_code,
            404,
        )
        self.assertEqual(
            self.client.get(f"/api/audit/{audit_id}/decision").status_code,
            404,
        )
        self.assertEqual(
            self.client.get(f"/api/compliance/{audit_id}").status_code,
            404,
        )
        for report_format in ("json", "html", "png"):
            self.assertEqual(
                self.client.get(f"/api/reports/{audit_id}/{report_format}").status_code,
                404,
            )
        self.client.headers["X-API-Key"] = "other-team-reviewer-key-12345678901234567890"
        review = self.client.post(
            f"/api/audit/{audit_id}/review",
            json={"final_decision": "APPROVED"},
        )
        self.assertEqual(review.status_code, 404)
        self.assertEqual(
            engine.get_audit_record(audit_id)["organization"],
            "untrusted-client-organization",
        )

    def test_authentication_tenant_configuration_is_validated(self):
        with patch.dict(os.environ, {
            "CREDILENS_API_KEYS": (
                '{"local-analyst-key-123456789012345678901234":'
                '{"role":"analyst","subject":"local-analyst","tenant_id":" "}}'
            ),
        }):
            response = self.client.get("/api/summary")

        self.assertEqual(response.status_code, 503)
        self.assertNotIn('"tenant_id"', response.text)

    def test_invalid_assessments_and_missing_audits_use_http_errors(self):
        invalid_response = self.client.post("/api/risk/predict", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {"bug_count": 12},
        })
        missing_audit_response = self.client.get("/api/audit/not-a-real-audit")

        self.assertEqual(invalid_response.status_code, 422)
        self.assertIn("Missing required fields", str(invalid_response.json()["detail"]))
        self.assertEqual(missing_audit_response.status_code, 404)

    def test_review_requires_reviewer_role_and_uses_authenticated_identity(self):
        assessment = self.client.post("/api/risk/predict", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {
                "team_size": 12,
                "bug_count": 45,
                "critical_bugs": 8,
                "pending_tasks": 28,
                "test_coverage": 61,
                "technical_debt": "High",
            },
        }).json()
        audit_id = assessment["audit_id"]
        review_payload = {
            "final_decision": "APPROVED_WITH_CONDITIONS",
            "reviewer_comment": "Approved with additional monitoring.",
        }

        analyst_response = self.client.post(f"/api/audit/{audit_id}/review", json=review_payload)
        self.client.headers["X-API-Key"] = "local-reviewer-key-123456789012345678901234"
        reviewer_response = self.client.post(f"/api/audit/{audit_id}/review", json=review_payload)

        self.assertEqual(analyst_response.status_code, 403)
        self.assertEqual(reviewer_response.status_code, 200)
        self.assertEqual(reviewer_response.json()["reviewer"], "local-reviewer")

    def test_api_requires_a_configured_key(self):
        self.client.headers.pop("X-API-Key")
        response = self.client.get("/api/model-info")

        self.assertEqual(response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
