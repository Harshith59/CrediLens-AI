import unittest

from src.crediens_ai.data.pipeline import SyntheticDataBuilder
from src.crediens_ai.models.trainer import RiskModelTrainer


class TrainingPipelineTests(unittest.TestCase):
    def test_synthetic_dataset_has_expected_columns(self):
        dataset = SyntheticDataBuilder.generate_it_project_dataset(num_rows=250)
        self.assertIn("team_size", dataset.columns)
        self.assertIn("technical_debt", dataset.columns)
        self.assertIn("target", dataset.columns)
        self.assertEqual(len(dataset), 250)

    def test_trainer_builds_model_and_reports_metrics(self):
        dataset = SyntheticDataBuilder.generate_it_project_dataset(num_rows=300)
        trainer = RiskModelTrainer()
        result = trainer.train(dataset)
        self.assertIn("accuracy", result["metrics"])
        self.assertGreater(result["metrics"]["accuracy"], 0.7)
        self.assertIn("model", result)
        trained_backends = set(result["model_metrics"])
        self.assertIn("logistic_regression", trained_backends)
        self.assertIn("decision_tree", trained_backends)
        self.assertIn("random_forest", trained_backends)
        available_backends = {
            name
            for name, status in result["backend_status"].items()
            if status["status"] == "available"
        }
        self.assertEqual(trained_backends, available_backends)
        self.assertEqual(set(result["fusion_weights"]), {result["cross_validation"]["selected_model"]})
        self.assertAlmostEqual(sum(result["fusion_weights"].values()), 1.0)
        self.assertTrue(all(weight >= 0 for weight in result["fusion_weights"].values()))
        self.assertEqual(result["cross_validation"]["folds"], 5)
        self.assertEqual(result["cross_validation"]["selection_metric"], "balanced_accuracy")
        selected = result["cross_validation"]["selected_model"]
        expected_selected = max(
            result["model_metrics"],
            key=lambda name: (
                result["model_metrics"][name]["cross_validation"]["balanced_accuracy_mean"],
                result["model_metrics"][name]["cross_validation"]["roc_auc_mean"],
                -result["model_metrics"][name]["cross_validation"]["brier_score_mean"],
            ),
        )
        self.assertEqual(selected, expected_selected)
        self.assertIn("pr_auc", result["metrics"])
        self.assertIn("balanced_accuracy", result["metrics"])
        self.assertIn("specificity", result["metrics"])
        self.assertIn("majority_baseline_balanced_accuracy", result["metrics"])
        self.assertIn("best_params", result["model_metrics"][result["cross_validation"]["selected_model"]])
        self.assertIn("brier_score", result["metrics"])
        self.assertEqual(len(result["metrics"]["confusion_matrix"]), 2)


if __name__ == "__main__":
    unittest.main()
