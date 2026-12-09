import unittest
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from credilens_ai.data.pipeline import SyntheticDataBuilder
from credilens_ai.models.trainer import RiskModelTrainer
from credilens_ai.risk.engine import RiskAssessmentEngine


class RiskPlatformTests(unittest.TestCase):
    def setUp(self):
        self.engine = RiskAssessmentEngine()
        self.addCleanup(self.engine.close)

    def test_it_project_high_risk(self):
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
        result = self.engine.evaluate(payload)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertGreaterEqual(result["risk_probability"], 0.5)
        self.assertEqual(result["risk_level"], "HIGH")
        self.assertEqual(result["decision"], "HUMAN_REVIEW")

    def test_banking_low_risk(self):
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
        }
        result = self.engine.evaluate(payload)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertLess(result["risk_probability"], 0.5)
        self.assertIn(result["risk_level"], ["LOW", "MEDIUM"])

    def test_credit_model_input_derives_loan_to_income_ratio(self):
        class ProbabilityCapture:
            def predict_proba(self, values):
                self.values = values
                return [[0.7, 0.3]]

        model = ProbabilityCapture()
        self.engine.register_model(
            "BANKING",
            "CREDIT",
            "credit-risk-v2",
            model,
            [
                "income",
                "loan_amount",
                "loan_to_income_ratio",
                "employment_years",
                "credit_history_length",
                "prior_default",
                "loan_purpose",
            ],
        )
        result = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {
                "income": 60000,
                "loan_amount": 12000,
                "employment_years": 5,
                "credit_history_length": 8,
                "prior_default": "N",
                "loan_purpose": "PERSONAL",
            },
        }, persist_audit=False)

        self.assertEqual(result["scoring_method"], "MODEL")
        self.assertAlmostEqual(model.values[0, 2], 0.2)

    def test_credit_v2_uses_explicit_heuristic_when_model_is_unregistered(self):
        result = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {
                "income": 60000,
                "loan_amount": 12000,
                "employment_years": 5,
                "credit_history_length": 8,
                "prior_default": "N",
                "loan_purpose": "PERSONAL",
            },
        }, persist_audit=False)

        self.assertEqual(result["scoring_method"], "HEURISTIC")
        self.assertEqual(result["model_version"], "credit-risk-v2")
        self.assertFalse(result["explainability"]["local"]["attribution_available"])

    def test_module_policy_bands_control_risk_classification(self):
        credit_result = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {
                "existing_debt": 30000,
                "loan_amount": 0,
                "credit_history": "Good",
                "income": 50000,
                "employment_years": 10,
            },
        })
        fraud_result = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "FRAUD",
            "data": {
                "transaction_amount": 0,
                "anomaly_score": 0.34444444444444444,
                "velocity": 0,
                "account_age": 60,
            },
        })

        self.assertEqual(credit_result["risk_probability"], 0.155)
        self.assertEqual(credit_result["risk_level"], "LOW")
        self.assertEqual(fraud_result["risk_probability"], 0.155)
        self.assertEqual(fraud_result["risk_level"], "MEDIUM")

    def test_each_supported_module_uses_its_own_risk_features(self):
        cybersecurity = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "CYBER",
            "data": {
                "failed_logins": 100,
                "vulnerabilities": 10,
                "critical_vulnerabilities": 5,
                "patch_age": 90,
                "mfa_coverage": 20,
            },
        })
        supply_chain = self.engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "SUPPLY_CHAIN",
            "data": {
                "supplier_reliability": 30,
                "delivery_delay": 20,
                "inventory_level": 10,
                "supplier_concentration": 60,
            },
        })
        fraud = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "FRAUD",
            "data": {
                "transaction_amount": 50000,
                "anomaly_score": 0.9,
                "velocity": 8,
                "account_age": 2,
            },
        })

        for result in (cybersecurity, supply_chain, fraud):
            self.assertEqual(result["status"], "SUCCESS")
            self.assertEqual(result["scoring_method"], "HEURISTIC")
            self.assertFalse(result["explainability"]["local"]["attribution_available"])
            self.assertEqual(result["explainability"]["local"]["feature_contributions"], {})
            self.assertIn("rule-based heuristic", result["explainability"]["local"]["notes"])
            self.assertEqual(result["top_factors"], [])
            self.assertEqual(result["evidence"]["factors"], [])
            self.assertIsNone(result["evidence"]["confidence"])
            self.assertEqual(result["evidence"]["confidence_status"], "NOT_CALIBRATED")

    def test_registered_tree_model_returns_probability_consistent_local_shap(self):
            model = RandomForestClassifier(n_estimators=20, random_state=42)
            model.fit(
                pd.DataFrame({"team_size": [0, 10, 20, 30]}),
                [0, 0, 1, 1],
            )
            self.engine.register_model(
                industry="IT",
                risk_type="PROJECT",
                model_version="project-risk-v1",
                model=model,
                feature_columns=["team_size"],
            )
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

            result = self.engine.evaluate(payload, persist_audit=False)
            local = result["explainability"]["local"]

            self.assertEqual(result["scoring_method"], "MODEL")
            self.assertEqual(local["method"], "shap")
            self.assertTrue(local["attribution_available"])
            self.assertEqual(set(local["feature_contributions"]), {"team_size"})
            self.assertAlmostEqual(
                local["baseline_value"] + sum(local["feature_contributions"].values()),
                result["risk_probability"],
            )
            self.assertEqual(result["top_factors"], ["team_size"])
            self.assertEqual(result["evidence"]["factors"][0]["contribution"], local["feature_contributions"]["team_size"])
            self.assertFalse(result["explainability"]["global"]["attribution_available"])
            self.assertGreater(result["risk_probability"], 0)

    def test_input_schema_rejects_missing_unknown_and_invalid_values(self):
        base_data = {
            "team_size": 12,
            "bug_count": 45,
            "critical_bugs": 8,
            "pending_tasks": 28,
            "test_coverage": 61,
            "technical_debt": "High",
        }
        missing = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {key: value for key, value in base_data.items() if key != "bug_count"},
        })
        extra = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "unexpected": 1},
        })
        invalid_category = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "technical_debt": "Extreme"},
        })
        invalid_number = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "bug_count": float("inf")},
        })
        unrepresentable_integer = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "bug_count": 10 ** 400},
        })
        out_of_range = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "test_coverage": 101},
        })
        negative_input = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {**base_data, "team_size": -1},
        })

        self.assertEqual(missing["status"], "INVALID_INPUT")
        self.assertIn("Missing required fields", missing["errors"][0])
        self.assertIn("Unexpected fields", extra["errors"][0])
        self.assertIn("technical_debt must be one of", invalid_category["errors"][0])
        self.assertIn("bug_count must be a finite number", invalid_number["errors"][0])
        self.assertIn("bug_count must be a finite number", unrepresentable_integer["errors"][0])
        self.assertIn("test_coverage must be at most 100", out_of_range["errors"][0])
        self.assertIn("team_size must be at least 0", negative_input["errors"][0])

    def test_policy_band_boundaries_have_no_gaps(self):
        bands = self.engine.resolve_module("IT", "PROJECT")["policy"]

        self.assertEqual(self.engine._assign_risk_band(0.2, bands), "LOW")
        self.assertEqual(self.engine._assign_risk_band(0.2001, bands), "MEDIUM")
        self.assertEqual(self.engine._assign_risk_band(0.5, bands), "MEDIUM")
        self.assertEqual(self.engine._assign_risk_band(0.5001, bands), "HIGH")

    def test_policy_decision_boundaries_are_inclusive_and_consistent(self):
        module = self.engine.resolve_module("IT", "PROJECT")

        self.assertEqual(self.engine._determine_policy(0.3999, module), "APPROVE")
        self.assertEqual(self.engine._determine_policy(0.4, module), "MONITOR")
        self.assertEqual(self.engine._determine_policy(0.5499, module), "MONITOR")
        self.assertEqual(self.engine._determine_policy(0.55, module), "HUMAN_REVIEW")

    def test_repeated_demo_assessments_are_stable_without_audit_writes(self):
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
        records_before = self.engine.audit_store.count()

        first = self.engine.evaluate(payload, persist_audit=False)
        second = self.engine.evaluate(payload, persist_audit=False)

        self.assertEqual(first["risk_probability"], second["risk_probability"])
        self.assertEqual(first["risk_level"], second["risk_level"])
        self.assertEqual(first["decision"], second["decision"])
        self.assertEqual(first["report"]["risk_probability"], first["risk_probability"])
        self.assertEqual(first["report"]["risk_level"], first["risk_level"])
        self.assertEqual(first["report"]["decision"], first["decision"])
        self.assertNotEqual(first["audit_id"], second["audit_id"])
        self.assertEqual(self.engine.audit_store.count(), records_before)

    def test_invalid_input_rejected(self):
        result = self.engine.evaluate({"industry": "IT"})
        self.assertEqual(result["status"], "INVALID_INPUT")
        self.assertIn("Risk type must be a non-empty string", result["errors"])

    def test_registered_model_drives_matching_assessment(self):
        dataset = SyntheticDataBuilder.generate_it_project_dataset(num_rows=300)
        training_result = RiskModelTrainer().train(dataset)
        self.engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=training_result["model"],
            feature_columns=training_result["feature_columns"],
        )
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

        result = self.engine.evaluate(payload)
        expected_probability = training_result["model"].predict_proba(
            pd.DataFrame([payload["data"]])
        )[0, 1]

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["scoring_method"], "MODEL")
        self.assertAlmostEqual(result["risk_probability"], expected_probability)
        self.assertEqual(result["audit"]["scoring_method"], "MODEL")

    def test_unregistered_module_uses_explicit_heuristic_fallback(self):
        result = self.engine.evaluate({
            "industry": "BANKING",
            "risk_type": "CREDIT",
            "data": {
                "income": 90000,
                "loan_amount": 50000,
                "credit_history": "Good",
                "existing_debt": 20000,
                "employment_years": 10,
            },
        })

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["scoring_method"], "HEURISTIC")

    def test_registered_model_rejects_missing_features(self):
        dataset = SyntheticDataBuilder.generate_it_project_dataset(num_rows=300)
        training_result = RiskModelTrainer().train(dataset)
        self.engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=training_result["model"],
            feature_columns=training_result["feature_columns"],
        )

        result = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "data": {"team_size": 12},
        })

        self.assertEqual(result["status"], "INVALID_INPUT")
        self.assertIn("Missing required fields", result["errors"][0])

    def test_registered_model_rejects_probability_outside_valid_range(self):
        class InvalidProbabilityModel:
            def predict_proba(self, _sample):
                return [[0.0, 1.2]]

        self.engine.register_model(
            industry="IT",
            risk_type="PROJECT",
            model_version="project-risk-v1",
            model=InvalidProbabilityModel(),
            feature_columns=["team_size"],
        )

        result = self.engine.evaluate({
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
        })

        self.assertEqual(result["status"], "INVALID_INPUT")
        self.assertIn("outside the valid range", result["errors"][0])

    def test_numpy_trained_model_prediction_has_no_feature_name_warning(self):
        model = RandomForestClassifier(random_state=42, n_estimators=10)
        training_data = [
            [100.0, 0.1, 1.0, 30.0],
            [5000.0, 0.9, 8.0, 2.0],
            [200.0, 0.2, 2.0, 24.0],
            [4000.0, 0.8, 7.0, 3.0],
        ]
        model.fit(training_data, [0, 1, 0, 1])
        feature_columns = [
            "transaction_amount",
            "anomaly_score",
            "velocity",
            "account_age",
        ]
        self.engine.register_model(
            industry="BANKING",
            risk_type="FRAUD",
            model_version="credit-risk-v1",
            model=model,
            feature_columns=feature_columns,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            result = self.engine.evaluate({
                "industry": "BANKING",
                "risk_type": "FRAUD",
                "data": {
                    "transaction_amount": 1000,
                    "anomaly_score": 0.5,
                    "velocity": 3,
                    "account_age": 12,
                },
            })

        self.assertEqual(result["status"], "SUCCESS")
        self.assertFalse(any(
            "feature names" in str(item.message).lower()
            for item in caught
        ))

    def test_unregistered_requested_model_version_is_rejected(self):
        result = self.engine.evaluate({
            "industry": "IT",
            "risk_type": "PROJECT",
            "model_version": "unknown-model",
            "data": {
                "team_size": 12,
                "bug_count": 45,
                "critical_bugs": 8,
                "pending_tasks": 28,
                "test_coverage": 61,
                "technical_debt": "High",
            },
        })

        self.assertEqual(result["status"], "INVALID_INPUT")
        self.assertIn("Model version is not registered", result["errors"][0])


if __name__ == "__main__":
    unittest.main()
