from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy
import pandas
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credilens_ai.data.pipeline import SyntheticDataBuilder
from credilens_ai.models.artifacts import save_model_artifact
from credilens_ai.models.trainer import RiskModelTrainer


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save an experimental synthetic IT project-risk model."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "it" / "project-risk-v1.joblib",
        help="Path for the trained model artifact",
    )
    parser.add_argument("--rows", type=int, default=400, help="Number of synthetic rows to generate")
    parser.add_argument("--random-state", type=int, default=42, help="Seed used for generation and training")
    args = parser.parse_args()

    if args.rows < 50:
        parser.error("--rows must be at least 50 for a held-out split and cross-validation")
    dataset = SyntheticDataBuilder.generate_it_project_dataset(
        num_rows=args.rows,
        random_state=args.random_state,
    )
    if int(dataset["target"].value_counts().min()) < 10:
        parser.error(
            "Generated data must contain at least 10 rows of each target class; "
            "increase --rows or choose a different --random-state"
        )
    trainer = RiskModelTrainer(random_state=args.random_state)
    training_result = trainer.train(dataset)
    dataset_hash = hashlib.sha256(
        dataset.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    training_metadata = {
        "dataset_source": "CrediLens SyntheticDataBuilder.generate_it_project_dataset",
        "dataset_license": "No separate dataset license; project-generated synthetic data",
        "dataset_sha256": dataset_hash,
        "target_column": "target",
        "target_semantics": {"1": "high IT project risk", "0": "low IT project risk"},
        "feature_columns": training_result["feature_columns"],
        "rows": args.rows,
        "class_counts": training_result["class_counts"],
        "random_state": args.random_state,
        "test_size": 0.2,
        "cross_validation": training_result["cross_validation"],
        "preprocessing": {
            "numeric": "median imputation and standard scaling",
            "categorical": "most-frequent imputation and one-hot encoding",
            "unknown_categories": "ignored",
        },
        "class_imbalance": "balanced sample weights computed on the training split only",
        "probability_calibration": (
            "Not calibrated; reported probabilities are experimental model outputs, "
            "not real-world risk probabilities"
        ),
        "selection_metric": "balanced_accuracy",
        "package_versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "lightgbm": _package_version("lightgbm"),
            "xgboost": _package_version("xgboost"),
        },
    }
    artifact_path = save_model_artifact(
        args.output,
        industry="IT",
        risk_type="PROJECT",
        model_version="project-risk-v1",
        model=training_result["model"],
        feature_columns=training_result["feature_columns"],
        metrics=training_result["metrics"],
        model_metrics=training_result["model_metrics"],
        training_metadata=training_metadata,
    )
    print(json.dumps({
        "artifact": str(artifact_path),
        "training_metadata": training_metadata,
        "metrics": training_result["metrics"],
        "model_metrics": training_result["model_metrics"],
        "fusion_weights": training_result["fusion_weights"],
        "cross_validation": training_result["cross_validation"],
        "class_counts": training_result["class_counts"],
        "backend_status": training_result["backend_status"],
        "training_rows": training_result["n_train"],
        "test_rows": training_result["n_test"],
    }, indent=2))


if __name__ == "__main__":
    main()
