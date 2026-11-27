import os
from datetime import date
from unittest.mock import patch
import unittest

from fastapi.testclient import TestClient

from src.crediens_ai.analytics import build_graph_payload
from src.crediens_ai.audit.store import AuditStore
from src.crediens_ai.api.app import app, engine


class AnalyticsGraphTests(unittest.TestCase):
    def test_graph_payload_uses_only_available_assessment_data(self):
        records = [
            {
                "industry": "IT",
                "risk_type": "PROJECT",
                "timestamp": "2026-10-05T12:00:00+00:00",
                "risk_level": "HIGH",
                "risk_probability": 0.8,
                "scoring_method": "MODEL",
                "explainability": {
                    "local": {
                        "method": "shap",
                        "attribution_available": True,
                        "feature_importance": {"bug_count": 0.2, "team_size": 0.1},
                    },
                },
            },
            {
                "industry": "IT",
                "risk_type": "PROJECT",
                "timestamp": "2026-10-12T12:00:00+00:00",
                "risk_level": "MEDIUM",
                "risk_probability": 0.4,
                "scoring_method": "HEURISTIC",
                "explainability": {
                    "local": {
                        "method": "input_magnitude_proxy",
                        "attribution_available": False,
                        "feature_importance": {"bug_count": 999},
                    },
                },
            },
            {
                "industry": "MANUFACTURING",
                "risk_type": "EQUIPMENT",
                "timestamp": "2026-11-02T12:00:00+00:00",
                "risk_level": "LOW",
                "risk_probability": 0.1,
                "scoring_method": "HEURISTIC",
            },
        ]

        payload = build_graph_payload(
            records,
            start_date=date(2026, 10, 1),
            end_date=date(2026, 10, 31),
            interval="week",
        )

        self.assertEqual(payload["record_count"], 2)
        self.assertEqual(payload["risk_distribution"]["items"], [
            {"risk_level": "MEDIUM", "count": 1},
            {"risk_level": "HIGH", "count": 1},
        ])
        self.assertEqual(len(payload["risk_comparison"]["items"]), 1)
        self.assertEqual(payload["risk_comparison"]["items"][0]["assessment_count"], 2)
        self.assertEqual(len(payload["historical_trends"]["items"]), 2)
        self.assertEqual(payload["risk_severity_heatmap"]["items"][0]["risk_levels"]["HIGH"], 1)
        self.assertEqual(payload["feature_importance"]["items"], [
            {"feature": "bug_count", "mean_absolute_contribution": 0.2, "records_explained": 1},
            {"feature": "team_size", "mean_absolute_contribution": 0.1, "records_explained": 1},
        ])

    def test_graph_payload_reports_empty_states_without_inventing_data(self):
        payload = build_graph_payload([])

        for key in (
            "risk_distribution",
            "risk_comparison",
            "historical_trends",
            "risk_severity_heatmap",
            "feature_importance",
        ):
            self.assertEqual(payload[key]["status"], "NO_DATA")
            self.assertEqual(payload[key]["items"], [])
        self.assertEqual(payload["record_count"], 0)

    def test_graph_payload_rejects_reversed_dates_and_unknown_intervals(self):
        with self.assertRaisesRegex(ValueError, "start_date"):
            build_graph_payload(
                [],
                start_date=date(2026, 11, 1),
                end_date=date(2026, 10, 1),
            )
        with self.assertRaisesRegex(ValueError, "interval"):
            build_graph_payload([], interval="year")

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
                '{"analytics-test-key-12345678901234567890":'
                '{"role":"analyst","subject":"analytics-test","tenant_id":"analytics-team"}}'
            ),
        })
        self.auth_environment.start()
        self.client = TestClient(app)
        self.client.headers["X-API-Key"] = "analytics-test-key-12345678901234567890"

    def tearDown(self):
        self.client.close()
        self.auth_environment.stop()

    def test_graph_endpoint_is_protected_and_uses_persisted_records(self):
        self.client.headers.pop("X-API-Key")
        unauthorized = self.client.get("/api/analytics/graphs")
        self.assertEqual(unauthorized.status_code, 401)

        self.client.headers["X-API-Key"] = "analytics-test-key-12345678901234567890"
        assessment = self.client.post("/api/risk/predict", json={
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {
                "team_size": 8,
                "bug_count": 12,
                "critical_bugs": 1,
                "pending_tasks": 10,
                "test_coverage": 75,
                "technical_debt": "Low",
            },
        })
        self.assertEqual(assessment.status_code, 200)

        response = self.client.get("/api/analytics/graphs?interval=day")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["record_count"], 1)
        self.assertEqual(payload["risk_distribution"]["total"], 1)
        self.assertEqual(payload["risk_comparison"]["items"][0]["risk_type"], "PROJECT")
        self.assertEqual(payload["historical_trends"]["items"][0]["assessment_count"], 1)
        self.assertEqual(payload["risk_severity_heatmap"]["items"][0]["assessment_count"], 1)
        self.assertEqual(payload["feature_importance"]["status"], "NO_DATA")

    def test_graph_endpoint_validates_filters(self):
        reversed_dates = self.client.get(
            "/api/analytics/graphs?start_date=2026-11-02&end_date=2026-11-01"
        )
        invalid_interval = self.client.get("/api/analytics/graphs?interval=year")

        self.assertEqual(reversed_dates.status_code, 422)
        self.assertEqual(invalid_interval.status_code, 422)

    def test_dashboard_wires_all_graph_renderers_to_protected_analytics_api(self):
        response = self.client.get("/dashboard")

        self.assertEqual(response.status_code, 200)
        for chart_id in (
            "risk-distribution-chart",
            "risk-comparison-chart",
            "historical-trends-chart",
            "risk-severity-heatmap",
            "feature-importance-chart",
        ):
            self.assertIn(f'id="{chart_id}"', response.text)
        self.assertIn('workspaceApi(`/api/analytics/graphs?', response.text)
        self.assertIn("function renderRiskDistribution", response.text)
        self.assertIn("function renderRiskComparison", response.text)
        self.assertIn("function renderHistoricalTrends", response.text)
        self.assertIn("function renderRiskHeatmap", response.text)
        self.assertIn("function renderFeatureImportance", response.text)


if __name__ == "__main__":
    unittest.main()
