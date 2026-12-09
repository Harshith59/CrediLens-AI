from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credilens_ai.models.artifacts import save_model_artifact
from credilens_ai.models.fraud_trainer import FRAUD_MODEL_VERSION, FraudRiskTrainer


DEFAULT_ARTIFACT = ROOT / "models" / "banking" / "fraud-risk-v2.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PaySim fraud benchmark model.")
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the PaySim CSV downloaded from the source listed in docs/fraud-risk-model.md",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help="Output path for the trained CrediLens model artifact",
    )
    args = parser.parse_args()

    source = pd.read_csv(
        args.dataset,
        usecols=["step", "type", "amount", "isFraud"],
    )
    result = FraudRiskTrainer().train(source)
    artifact_path = save_model_artifact(
        args.artifact,
        industry="BANKING",
        risk_type="FRAUD",
        model_version=FRAUD_MODEL_VERSION,
        model=result["model"],
        feature_columns=result["feature_columns"],
        metrics=result["metrics"],
        model_metrics=result["model_metrics"],
        training_metadata=result["training_metadata"],
    )
    print(f"Saved {FRAUD_MODEL_VERSION} to {artifact_path}")
    print(f"Selected model: {result['training_metadata']['selected_model']}")
    print(f"Metrics: {result['metrics']}")


if __name__ == "__main__":
    main()
