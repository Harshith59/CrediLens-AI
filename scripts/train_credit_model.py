from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credilens_ai.models.artifacts import save_model_artifact
from credilens_ai.models.credit_trainer import CREDIT_MODEL_VERSION, CreditRiskTrainer


DEFAULT_DATASET = ROOT / "data" / "credit_risk_dataset.csv"
DEFAULT_ARTIFACT = ROOT / "models" / "banking" / f"{CREDIT_MODEL_VERSION}.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the CrediLens credit model.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()

    raw_bytes = args.dataset.read_bytes()
    dataset = pd.read_csv(args.dataset)
    result = CreditRiskTrainer().train(dataset)
    result["training_metadata"]["dataset"]["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    artifact_path = save_model_artifact(
        args.output,
        industry="BANKING",
        risk_type="CREDIT",
        model_version=CREDIT_MODEL_VERSION,
        model=result["model"],
        feature_columns=result["feature_columns"],
        metrics=result["metrics"],
        model_metrics=result["model_metrics"],
        training_metadata=result["training_metadata"],
    )
    print(json.dumps({
        "artifact": str(artifact_path),
        "selected_model": result["training_metadata"]["selected_model"],
        "metrics": result["metrics"],
        "model_metrics": result["model_metrics"],
        "training_metadata": result["training_metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
