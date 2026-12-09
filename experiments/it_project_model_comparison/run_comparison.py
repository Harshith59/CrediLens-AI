from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from credilens_ai.data.pipeline import SyntheticDataBuilder


EXPERIMENT_DIR = Path(__file__).resolve().parent
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "specificity")
MODEL_NAMES = ("logistic_regression", "decision_tree", "random_forest", "xgboost")


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop")


def _make_estimator(name: str, y_fit: pd.Series, random_state: int) -> Any:
    if name == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=4,
            min_samples_leaf=5,
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced",
            max_depth=6,
            min_samples_leaf=3,
            n_estimators=200,
            n_jobs=1,
            random_state=random_state,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            colsample_bytree=0.8,
            eval_metric="logloss",
            learning_rate=0.05,
            max_depth=2,
            min_child_weight=5,
            n_estimators=120,
            n_jobs=1,
            random_state=random_state,
            reg_lambda=1.0,
            subsample=0.8,
            tree_method="hist",
        )
    raise ValueError(f"Unknown experiment model: {name}")


def _make_pipeline(name: str, X_fit: pd.DataFrame, y_fit: pd.Series, random_state: int) -> Pipeline:
    return Pipeline([
        ("preprocessor", _make_preprocessor(X_fit)),
        ("classifier", _make_estimator(name, y_fit, random_state)),
    ])


def _scores(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "specificity": float(recall_score(y_true, predictions, pos_label=0, zero_division=0)),
    }


def _positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("A fitted experiment model did not include positive label 1.")
    return np.asarray(model.predict_proba(X)[:, classes.index(1)], dtype=float)


def _round_scores(scores: dict[str, float]) -> dict[str, float]:
    return {name: round(value, 4) for name, value in scores.items()}


def _run_cv(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    folds: int,
    random_state: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    fold_results: list[dict[str, Any]] = []
    for fold_number, (fit_indices, validation_indices) in enumerate(splitter.split(X_train, y_train), start=1):
        X_fit = X_train.iloc[fit_indices]
        y_fit = y_train.iloc[fit_indices]
        X_validation = X_train.iloc[validation_indices]
        y_validation = y_train.iloc[validation_indices]
        model = _make_pipeline(name, X_fit, y_fit, random_state + fold_number)
        fit_params = {}
        if name == "xgboost":
            fit_params["classifier__sample_weight"] = compute_sample_weight("balanced", y_fit)
        model.fit(X_fit, y_fit, **fit_params)
        fold_scores = _scores(y_validation, _positive_probability(model, X_validation))
        fold_results.append({"fold": fold_number, **fold_scores})

    summary = {
        metric: {
            "mean": float(np.mean([result[metric] for result in fold_results])),
            "std": float(np.std([result[metric] for result in fold_results], ddof=1)),
        }
        for metric in METRICS
    }
    return fold_results, summary


def _write_report(result: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# IT / PROJECT Synthetic Model Comparison",
        "",
        "> These measurements describe agreement with CrediLens-generated synthetic labels only. They are not estimates of real-world accuracy, calibration, or operational effectiveness.",
        "",
        "## Protocol",
        "",
        f"- Synthetic rows: {result['dataset']['rows']}; generation seed: {result['random_state']}; dataset SHA-256: `{result['dataset']['sha256']}`.",
        f"- Synthetic target counts: `{result['dataset']['class_counts']}` (0 = low synthetic risk, 1 = high synthetic risk).",
        f"- Stratified holdout: {result['split']['test_size']:.0%} test, {result['split']['train_rows']} train, {result['split']['test_rows']} test; seed {result['split']['random_state']}.",
        f"- Training-only cross-validation: {result['cross_validation']['folds']}-fold StratifiedKFold; holdout data was not used for preprocessing, fitting, or cross-validation.",
        "- Numeric features use training-fold median imputation and standardization; `technical_debt` is one-hot encoded. Class weighting is computed only from each training fold's labels, including XGBoost sample weights.",
        "- Precision, recall, and F1 use positive label 1 (high synthetic risk), with the default 0.5 probability threshold. Specificity is recall for label 0 (low synthetic risk). ROC-AUC uses predicted probabilities.",
        "",
        "## Class imbalance warning",
        "",
        f"The dataset contains {result['dataset']['class_counts']['1']} positive labels and {result['dataset']['class_counts']['0']} negative labels ({result['dataset']['positive_rate']:.1%} positive). The holdout has only {result['split']['test_class_counts']['0']} low-risk examples. Accuracy and holdout metrics are therefore unstable and can conceal poor recognition of the minority class. A trivial always-high-risk predictor has holdout accuracy {result['majority_baseline']['accuracy']:.4f}, precision {result['majority_baseline']['precision']:.4f}, recall {result['majority_baseline']['recall']:.4f}, F1 {result['majority_baseline']['f1']:.4f}; ROC-AUC is undefined for a constant-score predictor.",
        "",
        "## Results",
        "",
        "CV values are mean ± sample standard deviation across training folds. Train and test values are from the final selected configuration fit on the complete training split. All scores are 0–1.",
        "",
        "| Model | CV accuracy | CV precision | CV recall | CV F1 | CV ROC-AUC | CV specificity | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC | Test specificity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, model_result in result["models"].items():
        cv = model_result["cross_validation"]
        train = model_result["train"]
        test = model_result["test"]
        lines.append(
            f"| {name} "
            + f"| {cv['accuracy']['mean']:.3f} ± {cv['accuracy']['std']:.3f} "
            + f"| {cv['precision']['mean']:.3f} ± {cv['precision']['std']:.3f} "
            + f"| {cv['recall']['mean']:.3f} ± {cv['recall']['std']:.3f} "
            + f"| {cv['f1']['mean']:.3f} ± {cv['f1']['std']:.3f} "
            + f"| {cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f} "
            + f"| {cv['specificity']['mean']:.3f} ± {cv['specificity']['std']:.3f} "
            + f"| {train['accuracy']:.3f} | {test['accuracy']:.3f} "
            + f"| {test['precision']:.3f} | {test['recall']:.3f} "
            + f"| {test['f1']:.3f} | {test['roc_auc']:.3f} | {test['specificity']:.3f} |"
        )
    lines.extend(["", "## Overfitting observations", ""])
    for name, model_result in result["models"].items():
        gaps = model_result["train_minus_test"]
        largest = max(gaps.items(), key=lambda item: abs(item[1]))
        roc_gap = gaps["roc_auc"]
        if roc_gap >= 0.10:
            observation = "notable train-to-test ROC-AUC gap; possible overfitting/generalization gap"
        elif roc_gap >= 0.05:
            observation = "moderate train-to-test ROC-AUC gap; interpret cautiously"
        else:
            observation = "no large positive ROC-AUC train-to-test gap observed on this split"
        lines.append(
            f"- **{name}:** {observation}. ROC-AUC train − test = {roc_gap:+.3f}; "
            f"largest absolute reported-metric gap is {largest[0]} = {largest[1]:+.3f}. "
            "With only four low-risk holdout rows, this is a noisy descriptive check, not a definitive overfitting test."
        )
    lines.extend([
        "",
        "## Limitations",
        "",
        "- The labels are created by the project's synthetic formula and noise, not verified historical outcomes. Models can learn that formula without learning real project risk.",
        "- The held-out test is small and contains very few examples from class 0; cross-validation folds also contain few minority examples.",
        "- The listed models use fixed, documented regularization settings; this experiment does not tune on or inspect the test set.",
        "- No production model, inference code, or model artifact is read for replacement or modified. Outputs are saved only in this experiment directory.",
        "",
        "Re-run with `.venv\\\\Scripts\\\\python.exe experiments\\\\it_project_model_comparison\\\\run_comparison.py` from the repository root.",
        "",
    ])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(rows: int = 400, random_state: int = 42, output_dir: Path = EXPERIMENT_DIR) -> dict[str, Any]:
    dataset = SyntheticDataBuilder.generate_it_project_dataset(num_rows=rows, random_state=random_state)
    counts = dataset["target"].value_counts().sort_index()
    if set(counts.index) != {0, 1} or int(counts.min()) < 10:
        raise ValueError("The synthetic dataset must contain at least 10 examples of both labels.")
    if output_dir.resolve() != EXPERIMENT_DIR.resolve():
        raise ValueError("Experiment outputs must remain in this standalone experiment directory.")

    feature_columns = [column for column in dataset.columns if column != "target"]
    X = dataset[feature_columns]
    y = dataset["target"].astype(int)
    indices = np.arange(len(dataset))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Training split has too few minority examples for stratified cross-validation.")

    available_models = list(MODEL_NAMES)
    backend_status: dict[str, str] = {}
    try:
        import xgboost  # noqa: F401
        backend_status["xgboost"] = "available"
    except (ImportError, OSError) as error:
        available_models.remove("xgboost")
        backend_status["xgboost"] = f"unavailable: {type(error).__name__}: {str(error)[:200]}"

    model_results: dict[str, Any] = {}
    cv_detail: list[dict[str, Any]] = []
    for name in available_models:
        fold_results, cv_summary = _run_cv(
            name,
            X_train,
            y_train,
            folds=folds,
            random_state=random_state,
        )
        cv_detail.extend({"model": name, **fold_result} for fold_result in fold_results)
        fitted = _make_pipeline(name, X_train, y_train, random_state)
        fit_params = {}
        if name == "xgboost":
            fit_params["classifier__sample_weight"] = compute_sample_weight("balanced", y_train)
        fitted.fit(X_train, y_train, **fit_params)
        train_scores = _scores(y_train, _positive_probability(fitted, X_train))
        test_scores = _scores(y_test, _positive_probability(fitted, X_test))
        model_results[name] = {
            "cross_validation": {
                metric: {
                    "mean": round(stats["mean"], 4),
                    "std": round(stats["std"], 4),
                }
                for metric, stats in cv_summary.items()
            },
            "train": _round_scores(train_scores),
            "test": _round_scores(test_scores),
            "train_minus_test": {
                metric: round(train_scores[metric] - test_scores[metric], 4)
                for metric in METRICS
            },
            "parameters": fitted.named_steps["classifier"].get_params(deep=False),
        }
        backend_status[name] = "available"

    majority_predictions = np.ones(len(y_test), dtype=int)
    majority_baseline = {
        "accuracy": float(accuracy_score(y_test, majority_predictions)),
        "precision": float(precision_score(y_test, majority_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, majority_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, majority_predictions, zero_division=0)),
        "roc_auc": None,
        "specificity": float(recall_score(y_test, majority_predictions, pos_label=0, zero_division=0)),
    }
    dataset_csv = dataset.to_csv(index=False, lineterminator="\n")
    result: dict[str, Any] = {
        "experiment": "IT_PROJECT_SYNTHETIC_ALGORITHM_COMPARISON",
        "random_state": random_state,
        "dataset": {
            "source": "SyntheticDataBuilder.generate_it_project_dataset",
            "rows": len(dataset),
            "sha256": hashlib.sha256(dataset_csv.encode("utf-8")).hexdigest(),
            "class_counts": {str(label): int(count) for label, count in counts.items()},
            "positive_rate": float(y.mean()),
            "target_semantics": {"0": "low synthetic risk", "1": "high synthetic risk"},
        },
        "split": {
            "random_state": random_state,
            "test_size": 0.2,
            "train_rows": len(train_indices),
            "test_rows": len(test_indices),
            "train_class_counts": {
                str(label): int(count) for label, count in y_train.value_counts().sort_index().items()
            },
            "test_class_counts": {
                str(label): int(count) for label, count in y_test.value_counts().sort_index().items()
            },
            "train_indices": train_indices.tolist(),
            "test_indices": test_indices.tolist(),
        },
        "cross_validation": {
            "folds": folds,
            "method": "StratifiedKFold(shuffle=True)",
            "training_partition_only": True,
            "random_state": random_state,
        },
        "positive_label": 1,
        "decision_threshold": 0.5,
        "backend_status": backend_status,
        "packages": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": _package_version("xgboost"),
        },
        "models": model_results,
        "majority_baseline": {key: round(value, 4) if value is not None else None for key, value in majority_baseline.items()},
        "interpretation": "All labels and scores are synthetic; results are not real-world accuracy.",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "synthetic_dataset.csv").write_text(dataset_csv, encoding="utf-8")
    (output_dir / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output_dir / "cross_validation_folds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "fold", *METRICS])
        writer.writeheader()
        writer.writerows(cv_detail)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["model"]
        fields.extend(f"cv_{metric}_{stat}" for metric in METRICS for stat in ("mean", "std"))
        fields.extend(f"{partition}_{metric}" for partition in ("train", "test") for metric in METRICS)
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, model_result in model_results.items():
            row: dict[str, Any] = {"model": name}
            for metric in METRICS:
                row[f"cv_{metric}_mean"] = model_result["cross_validation"][metric]["mean"]
                row[f"cv_{metric}_std"] = model_result["cross_validation"][metric]["std"]
            for partition in ("train", "test"):
                row.update({
                    f"{partition}_{metric}": model_result[partition][metric]
                    for metric in METRICS
                })
            writer.writerow(row)
    _write_report(result, output_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare IT/PROJECT classifiers on the existing synthetic dataset.")
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 50:
        parser.error("--rows must be at least 50.")
    result = run_experiment(args.rows, args.random_state)
    print(json.dumps({
        "output_directory": str(EXPERIMENT_DIR),
        "dataset": result["dataset"],
        "split": {
            key: value
            for key, value in result["split"].items()
            if not key.endswith("_indices")
        },
        "backend_status": result["backend_status"],
        "models": {
            name: {"cross_validation": model["cross_validation"], "train": model["train"], "test": model["test"]}
            for name, model in result["models"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
