import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credilens_ai.explainability import explain
from credilens_ai.explainability.explain import ExplanationEngine
from credilens_ai.fairness.metrics import FairnessEvaluator
from credilens_ai.models.trainer import WeightedLateFusionModel


class ExplainabilityAndFairnessTests(unittest.TestCase):
    def test_explanations_return_feature_contributions(self):
        X = [[1, 0], [0, 1], [1, 1], [0, 0]]
        y = [0, 1, 1, 0]
        model = RandomForestClassifier(random_state=42)
        model.fit(X, y)

        explanation = ExplanationEngine(model)
        shap_result = explanation.shap_global(X)
        lime_result = explanation.lime_local(X, y)

        self.assertIn("feature_importance", shap_result)
        self.assertIn("top_features", shap_result)
        self.assertIn("method", shap_result)
        self.assertTrue(shap_result["attribution_available"])
        self.assertEqual(len(shap_result["feature_importance"]), len(X[0]))
        self.assertIn("feature_importance", lime_result)
        self.assertEqual(lime_result["method"], "lime")
        self.assertTrue(lime_result["attribution_available"])
        self.assertGreater(len(lime_result["feature_importance"]), 0)
        self.assertTrue(all(value != 0 for value in lime_result["feature_importance"].values()))

    def test_local_shap_values_explain_the_model_probability(self):
        X = [[1, 0], [0, 1], [1, 1], [0, 0], [2, 1], [1, 2]]
        y = [0, 1, 1, 0, 1, 0]
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(X, y)

        result = ExplanationEngine(model).shap_local([X[0]], ["left", "right"])

        self.assertEqual(result["method"], "shap")
        self.assertTrue(result["attribution_available"])
        self.assertEqual(result["output_scale"], "positive_class_probability")
        self.assertEqual(set(result["feature_contributions"]), {"left", "right"})
        self.assertAlmostEqual(
            result["baseline_value"] + sum(result["feature_contributions"].values()),
            model.predict_proba([X[0]])[0, 1],
        )

    def test_pipeline_explanations_map_preprocessed_features_to_original_inputs(self):
        X = pd.DataFrame({
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "category": ["a", "b", "a", "b", "c", "c", "a", "b"],
        })
        y = [0, 0, 0, 1, 1, 1, 0, 1]
        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), ["amount"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ])
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]).fit(X, y)

        result = ExplanationEngine(pipeline).shap_local(
            X.iloc[[2]],
            ["amount", "category"],
        )

        self.assertTrue(result["attribution_available"], result["notes"])
        self.assertEqual(set(result["feature_contributions"]), {"amount", "category"})
        self.assertEqual(result["feature_values"]["category"], "a")
        self.assertAlmostEqual(
            result["baseline_value"] + sum(result["feature_contributions"].values()),
            pipeline.predict_proba(X.iloc[[2]])[0, 1],
        )

        global_result = ExplanationEngine(pipeline).shap_global(X)
        self.assertTrue(global_result["attribution_available"], global_result["notes"])
        self.assertEqual(set(global_result["feature_importance"]), {"amount", "category"})

    def test_logistic_pipeline_shap_contributions_match_probability(self):
        X = pd.DataFrame({
            "income": [10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000],
            "purpose": ["personal", "medical", "personal", "education", "medical", "education", "personal", "venture"],
        })
        y = [1, 1, 0, 1, 0, 0, 0, 0]
        model = WeightedLateFusionModel(
            {"logistic": Pipeline([
                ("preprocessor", ColumnTransformer([
                    ("numeric", StandardScaler(), ["income"]),
                    ("categorical", OneHotEncoder(handle_unknown="ignore"), ["purpose"]),
                ])),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]).fit(X, y)},
            {"logistic": 1.0},
        )
        model.shap_background = X.copy()

        result = ExplanationEngine(model).shap_local(X.iloc[[1]], ["income", "purpose"])

        self.assertTrue(result["attribution_available"], result["notes"])
        self.assertEqual(result["output_scale"], "positive_class_probability")
        self.assertAlmostEqual(
            result["baseline_value"] + sum(result["feature_contributions"].values()),
            model.predict_proba(X.iloc[[1]])[0, 1],
            places=4,
        )

    def test_weighted_fusion_explanation_matches_combined_model_probability(self):
        X = pd.DataFrame({"signal": [0, 1, 2, 3, 4, 5]})
        y = [0, 0, 0, 1, 1, 1]
        first = RandomForestClassifier(n_estimators=10, random_state=1).fit(X, y)
        second = RandomForestClassifier(n_estimators=10, random_state=2).fit(X, y)
        model = WeightedLateFusionModel(
            {"first": first, "second": second},
            {"first": 0.25, "second": 0.75},
        )

        result = ExplanationEngine(model).shap_local(X.iloc[[2]], ["signal"])

        self.assertTrue(result["attribution_available"], result["notes"])
        self.assertAlmostEqual(
            result["baseline_value"] + sum(result["feature_contributions"].values()),
            model.predict_proba(X.iloc[[2]])[0, 1],
        )

    def test_missing_shap_reports_limitation_without_proxy_attributions(self):
        model = RandomForestClassifier(n_estimators=5, random_state=42).fit(
            [[0], [1], [2], [3]],
            [0, 0, 1, 1],
        )
        with patch.object(explain, "shap", None):
            result = ExplanationEngine(model).shap_local([[2]], ["signal"])

        self.assertEqual(result["method"], "not_available")
        self.assertFalse(result["attribution_available"])
        self.assertEqual(result["feature_contributions"], {})
        self.assertIn("SHAP dependency is unavailable", result["notes"])

    def test_missing_lime_does_not_fabricate_feature_attributions(self):
        class ProbabilityOnlyModel:
            def predict_proba(self, values):
                return [[0.4, 0.6] for _ in values]

        explanation = ExplanationEngine(ProbabilityOnlyModel())
        with patch.object(explain, "lime_tabular", None):
            result = explanation.lime_local([[5, 1]], [1])

        self.assertEqual(result["method"], "not_available")
        self.assertFalse(result["attribution_available"])
        self.assertEqual(result["feature_importance"], {})
        self.assertEqual(result["feature_contributions"], {})
        self.assertEqual(result["top_features"], [])
        self.assertIn("LIME dependency is unavailable", result["notes"])

    def test_lime_reports_unsupported_models_and_invalid_reference_rows(self):
        class ModelWithoutProbabilities:
            pass

        X = [[0, 0], [1, 1], [0, 1], [1, 0]]
        y = [0, 1, 0, 1]
        model = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)
        explanation = ExplanationEngine(model)

        unsupported_model = ExplanationEngine(ModelWithoutProbabilities()).lime_local(X, y)
        nonfinite_rows = explanation.lime_local(
            [[float("nan"), 0], [0, 1]],
            [0, 1],
        )
        ragged_rows = explanation.lime_local([[1, 0], [0]], [0, 1])

        for result in (unsupported_model, nonfinite_rows, ragged_rows):
            self.assertEqual(result["method"], "not_available")
            self.assertFalse(result["attribution_available"])
            self.assertEqual(result["feature_importance"], {})
            self.assertEqual(result["feature_contributions"], {})
        self.assertIn("predict_proba", unsupported_model["notes"])
        self.assertIn("finite numeric", nonfinite_rows["notes"])
        self.assertIn("two-dimensional", ragged_rows["notes"])

    def test_lime_explains_mixed_type_pipeline_and_reports_exact_probability(self):
        X = pd.DataFrame({
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "category": ["a", "b", "a", "b", "c", "c", "a", "b"],
        })
        y = [0, 0, 0, 1, 1, 1, 0, 1]
        pipeline = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("num", StandardScaler(), ["amount"]),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
            ])),
            ("classifier", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]).fit(X, y)
        explanation_rows = pd.concat([X.iloc[[2]], X.drop(index=2)], ignore_index=True)
        labels = [y[2], *[label for index, label in enumerate(y) if index != 2]]

        result = ExplanationEngine(pipeline).lime_local(explanation_rows, labels)

        self.assertTrue(result["attribution_available"], result["notes"])
        self.assertEqual(result["method"], "lime")
        self.assertEqual(set(result["feature_contributions"]), {"amount", "category"})
        self.assertEqual(result["feature_values"]["category"], "a")
        self.assertAlmostEqual(
            result["output_value"],
            pipeline.predict_proba(explanation_rows.iloc[[0]])[0, 1],
        )
        self.assertIn("not causal", result["notes"])

    def test_unavailable_explanations_do_not_create_proxy_attributions(self):
        explanation = ExplanationEngine(None)

        global_result = explanation.shap_global([[5, 1]])
        local_result = explanation.lime_local([[5, 1]], [1])

        self.assertEqual(global_result["method"], "not_available")
        self.assertFalse(global_result["attribution_available"])
        self.assertEqual(global_result["feature_importance"], {})
        self.assertEqual(local_result["method"], "not_available")
        self.assertFalse(local_result["attribution_available"])
        self.assertEqual(local_result["feature_importance"], {})

    def test_fairness_metrics_detect_group_gap(self):
        protected = ["A", "A", "B", "B", "A", "B"]
        scores = [0.9, 0.8, 0.2, 0.1, 0.95, 0.15]
        evaluator = FairnessEvaluator()
        result = evaluator.demographic_parity_gap(protected, scores, threshold=0.5)

        self.assertGreater(result["gap"], 0)
        self.assertIn("group_rates", result)
        self.assertIn("status", result)

    def test_fairness_requires_sufficient_samples_from_multiple_groups(self):
        evaluator = FairnessEvaluator()

        missing_group = evaluator.demographic_parity_gap(["A"], [0.9])
        insufficient_group = evaluator.demographic_parity_gap(["A", "A", "B"], [0.9, 0.8, 0.1])

        self.assertEqual(missing_group["status"], "NOT_ASSESSED")
        self.assertIsNone(missing_group["gap"])
        self.assertEqual(insufficient_group["status"], "NOT_ASSESSED")
        self.assertIn("not evidence", insufficient_group["notes"])

    def test_fairness_rejects_invalid_scores(self):
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            FairnessEvaluator.demographic_parity_gap(["A"], [float("nan")])


if __name__ == "__main__":
    unittest.main()
