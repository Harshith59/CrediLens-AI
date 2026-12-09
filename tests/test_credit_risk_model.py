import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from credilens_ai.api.app import app
from credilens_ai.document_extraction import _parse_feature_value
from credilens_ai.models.credit_trainer import (
    CREDIT_FEATURE_COLUMNS,
    CreditRiskTrainer,
    prepare_credit_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "credit_risk_dataset.csv"


class CreditRiskModelTests(unittest.TestCase):
    def test_prepare_dataset_derives_ratio_and_excludes_audit_only_fields(self):
        source = pd.DataFrame({
            "person_income": [20000, 40000, 60000, 80000],
            "person_emp_length": [1.0, None, 5.0, 8.0],
            "loan_intent": ["PERSONAL", "MEDICAL", "EDUCATION", "VENTURE"],
            "loan_amnt": [5000, 10000, 12000, 16000],
            "loan_status": [1, 0, 0, 1],
            "cb_person_default_on_file": ["Y", "N", "N", "Y"],
            "cb_person_cred_hist_length": [2, 4, 8, 10],
            "person_age": [22, 30, 42, 51],
            "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "RENT"],
            "loan_grade": ["C", "A", "B", "D"],
            "loan_int_rate": [15.0, 7.0, 11.0, 17.0],
        })

        features, target, audit_groups = prepare_credit_dataset(source)

        self.assertEqual(features.columns.tolist(), CREDIT_FEATURE_COLUMNS)
        self.assertAlmostEqual(features.loc[0, "loan_to_income_ratio"], 0.25)
        self.assertTrue(features["employment_years"].isna().any())
        self.assertEqual(target.tolist(), [1, 0, 0, 1])
        self.assertEqual(audit_groups.columns.tolist(), ["person_age", "person_home_ownership"])
        self.assertNotIn("person_age", features.columns)
        self.assertNotIn("loan_grade", features.columns)

    def test_credit_document_values_map_only_to_supported_categories(self):
        self.assertEqual(
            _parse_feature_value("BANKING", "CREDIT", "prior_default", "No"),
            "N",
        )
        self.assertEqual(
            _parse_feature_value("BANKING", "CREDIT", "loan_purpose", "Home improvement"),
            "HOMEIMPROVEMENT",
        )
        self.assertIsNone(
            _parse_feature_value("BANKING", "CREDIT", "prior_default", "Unknown"),
        )

    def test_candidate_training_compares_both_models_and_screens_subgroups(self):
        source = pd.read_csv(DATASET).sample(n=1200, random_state=42).reset_index(drop=True)

        result = CreditRiskTrainer().train(source)

        self.assertEqual(set(result["model_metrics"]), {"logistic_regression", "decision_tree"})
        self.assertIn(result["training_metadata"]["selected_model"], result["model_metrics"])
        self.assertIn("roc_auc", result["metrics"])
        self.assertIn("pr_auc", result["metrics"])
        self.assertIn("brier_score", result["metrics"])
        self.assertIn("subgroup_fairness_screen", result["training_metadata"])
        self.assertIn("age_band_demographic_parity", result["training_metadata"]["subgroup_fairness_screen"])
        self.assertTrue(callable(result["model"].predict_proba))
        self.assertIsNotNone(result["model"].shap_background)

    def test_public_credit_assessment_uses_model_and_reports_explanation(self):
        with TestClient(app) as client:
            sample_response = client.get("/api/demo/modules")
            sample = sample_response.json()["modules"]["BANKING"]["CREDIT"]["sample"]
            response = client.post(
                "/api/demo/assessments",
                json={"industry": "BANKING", "risk_type": "CREDIT", "data": sample},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["scoring_method"], "MODEL")
        self.assertTrue(result["explanation"]["attribution_available"])
        self.assertEqual(result["explanation"]["method"], "shap")
        self.assertTrue(result["model_reasons"])
        self.assertIn("loan_to_income_ratio", {
            factor["name"] for factor in result["derived_factors"]
        })
        self.assertIn("model_comparison", result["report"])
        self.assertEqual(result["report"]["fairness_audit"]["threshold"], 0.5)
        self.assertFalse(result["persisted"])


if __name__ == "__main__":
    unittest.main()
