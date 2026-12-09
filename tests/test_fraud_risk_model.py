import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from credilens_ai.api.app import app
from credilens_ai.document_extraction import _parse_feature_value
from credilens_ai.models.fraud_trainer import (
    FRAUD_FEATURE_COLUMNS,
    FraudRiskTrainer,
    prepare_fraud_dataset,
)
from credilens_ai.risk.engine import RiskAssessmentEngine


def small_paysim_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    target = np.concatenate([np.zeros(300, dtype=int), np.ones(40, dtype=int)])
    transaction_types = np.array(
        ["PAYMENT", "CASH_IN", "CASH_OUT", "DEBIT"] * 75
        + ["TRANSFER"] * 40,
        dtype=object,
    )
    amounts = np.concatenate([
        rng.uniform(10, 3000, 300),
        rng.uniform(10000, 100000, 40),
    ])
    return pd.DataFrame({
        "step": rng.integers(1, 745, len(target)),
        "type": transaction_types,
        "amount": amounts,
        "isFraud": target,
        "nameOrig": [f"customer-{index}" for index in range(len(target))],
        "oldbalanceOrg": rng.uniform(0, 100000, len(target)),
        "isFlaggedFraud": np.zeros(len(target), dtype=int),
    })


class FraudRiskModelTests(unittest.TestCase):
    def test_prepare_dataset_uses_only_non_leaking_payments_features(self):
        source = small_paysim_frame()

        features, target = prepare_fraud_dataset(source)

        self.assertEqual(features.columns.tolist(), FRAUD_FEATURE_COLUMNS)
        self.assertEqual(target.sum(), 40)
        self.assertNotIn("nameOrig", features.columns)
        self.assertNotIn("oldbalanceOrg", features.columns)
        self.assertNotIn("isFlaggedFraud", features.columns)
        self.assertEqual(features["transaction_type"].iloc[-1], "TRANSFER")

    def test_prepare_dataset_rejects_non_binary_target_and_invalid_step(self):
        source = small_paysim_frame()
        source["isFraud"] = source["isFraud"].astype(float)
        source.loc[0, "isFraud"] = 0.5
        with self.assertRaisesRegex(ValueError, "target isFraud"):
            prepare_fraud_dataset(source)

        source = small_paysim_frame()
        source.loc[0, "step"] = 745
        with self.assertRaisesRegex(ValueError, "simulation hour"):
            prepare_fraud_dataset(source)

    def test_trainer_reports_imbalanced_metrics_and_flagged_reasons(self):
        result = FraudRiskTrainer().train(small_paysim_frame())

        self.assertEqual(set(result["model_metrics"]), {"logistic_regression", "decision_tree"})
        self.assertIn(result["training_metadata"]["selected_model"], result["model_metrics"])
        self.assertIn("precision", result["metrics"])
        self.assertIn("recall", result["metrics"])
        self.assertGreater(result["metrics"]["holdout_fraud_rate"], 0)
        self.assertEqual(result["metrics"]["threshold"], 0.5)
        self.assertTrue(result["training_metadata"]["imbalance_handling"]["holdout_metrics_reflect_source_prevalence"])
        self.assertTrue(result["training_metadata"]["timeline"])
        timeline = result["training_metadata"]["timeline"]
        self.assertLessEqual(len(timeline), 12)
        self.assertEqual(
            [event["simulation_hour"] for event in timeline],
            sorted(event["simulation_hour"] for event in timeline),
        )
        event = result["training_metadata"]["timeline"][0]
        self.assertIn(event["dataset_label"], {"FRAUD", "NOT_FRAUD"})
        self.assertTrue(event["reason"])
        self.assertIn("not causation", event["reason"])
        self.assertNotIn("nameOrig", event)

    def test_fraud_extraction_normalizes_pay_sim_fields(self):
        self.assertEqual(
            _parse_feature_value("BANKING", "FRAUD", "transaction_step", "42"),
            42,
        )
        self.assertEqual(
            _parse_feature_value("BANKING", "FRAUD", "transaction_type", "cash-out"),
            "CASH_OUT",
        )

    def test_legacy_fraud_payload_keeps_labelled_heuristic_fallback(self):
        engine = RiskAssessmentEngine()
        self.addCleanup(engine.close)

        result = engine.evaluate({
            "industry": "BANKING",
            "risk_type": "FRAUD",
            "data": {
                "transaction_amount": 2400,
                "anomaly_score": 0.72,
                "velocity": 4,
                "account_age": 18,
            },
        })

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["model_version"], "fraud-risk-v1")
        self.assertEqual(result["scoring_method"], "HEURISTIC")

    def test_public_fraud_assessment_returns_benchmark_and_timeline(self):
        with TestClient(app) as client:
            sample = client.get("/api/demo/modules").json()["modules"]["BANKING"]["FRAUD"]["sample"]
            response = client.post(
                "/api/demo/assessments",
                json={"industry": "BANKING", "risk_type": "FRAUD", "data": sample},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["model_version"], "fraud-risk-v2")
        self.assertEqual(result["scoring_method"], "MODEL")
        self.assertIn("precision", result["model_metadata"]["training_metrics"])
        self.assertIn("recall", result["model_metadata"]["training_metrics"])
        self.assertTrue(result["fraud_timeline"])
        self.assertEqual(result["report"]["fraud_timeline"], result["fraud_timeline"])
        self.assertIn("synthetic", result["method_description"].lower())
        self.assertFalse(result["persisted"])


if __name__ == "__main__":
    unittest.main()
