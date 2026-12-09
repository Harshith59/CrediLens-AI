from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from credilens_ai.explainability.explain import ExplanationEngine
from credilens_ai.models.trainer import WeightedLateFusionModel


FRAUD_MODEL_VERSION = "fraud-risk-v2"
FRAUD_FEATURE_COLUMNS = [
    "transaction_step",
    "transaction_amount",
    "transaction_type",
]
FRAUD_TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

_REQUIRED_SOURCE_COLUMNS = {"step", "type", "amount", "isFraud"}
_FEATURE_LABELS = {
    "transaction_step": "Simulation hour",
    "transaction_amount": "Transaction amount",
    "transaction_type": "Transaction type",
}


def prepare_fraud_dataset(
    source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    missing_columns = sorted(_REQUIRED_SOURCE_COLUMNS - set(source.columns))
    if missing_columns:
        raise ValueError(f"Fraud dataset is missing columns: {', '.join(missing_columns)}")
    if source.empty or source[list(_REQUIRED_SOURCE_COLUMNS)].isna().any().any():
        raise ValueError("Fraud dataset must contain non-missing feature values and target labels")

    step = pd.to_numeric(source["step"], errors="raise")
    amount = pd.to_numeric(source["amount"], errors="raise")
    target_values = pd.to_numeric(source["isFraud"], errors="raise")
    transaction_type = source["type"].astype(str).str.strip().str.upper()

    if (
        not np.isfinite(step.to_numpy(dtype=float)).all()
        or (step < 1).any()
        or (step > 744).any()
        or (step % 1 != 0).any()
    ):
        raise ValueError("PaySim step must be a finite simulation hour from 1 through 744")
    if not np.isfinite(amount.to_numpy(dtype=float)).all() or (amount < 0).any():
        raise ValueError("Transaction amount must be a finite non-negative number")
    if not transaction_type.isin(FRAUD_TRANSACTION_TYPES).all():
        raise ValueError("Fraud dataset contains an unsupported transaction type")
    if set(target_values.unique()) != {0, 1}:
        raise ValueError("Fraud target isFraud must contain both labels 0 and 1")
    target = target_values.astype(int)

    features = pd.DataFrame(
        {
            "transaction_step": step.astype(float),
            "transaction_amount": amount.astype(float),
            "transaction_type": transaction_type,
        },
        index=source.index,
    )
    return features, target


class FraudRiskTrainer:
    """Compare imbalance-aware classifiers on public PaySim transactions."""

    def __init__(
        self,
        random_state: int = 42,
        negative_to_positive_ratio: int = 50,
    ) -> None:
        if negative_to_positive_ratio < 1:
            raise ValueError("The negative-to-positive training ratio must be at least one")
        self.random_state = random_state
        self.negative_to_positive_ratio = negative_to_positive_ratio

    @staticmethod
    def _preprocessor(features: pd.DataFrame) -> ColumnTransformer:
        return ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "log_amount",
                                FunctionTransformer(
                                    np.log1p,
                                    feature_names_out="one-to-one",
                                ),
                            ),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    ["transaction_step", "transaction_amount"],
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    ["transaction_type"],
                ),
            ],
            remainder="drop",
        )

    @staticmethod
    def _metrics(
        target: pd.Series,
        probabilities: np.ndarray,
        threshold: float,
    ) -> Dict[str, Any]:
        predictions = (probabilities >= threshold).astype(int)
        matrix = confusion_matrix(target, predictions, labels=[0, 1])
        return {
            "threshold": threshold,
            "accuracy": round(float(accuracy_score(target, predictions)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(target, predictions)), 4),
            "precision": round(float(precision_score(target, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(target, predictions, zero_division=0)), 4),
            "f1": round(float(f1_score(target, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(target, probabilities)), 4),
            "pr_auc": round(float(average_precision_score(target, probabilities)), 6),
            "brier_score": round(float(brier_score_loss(target, probabilities)), 6),
            "confusion_matrix": matrix.tolist(),
            "holdout_fraud_rate": round(float(target.mean()), 6),
            "holdout_rows": int(len(target)),
        }

    @staticmethod
    def _reason(model: Any, row: pd.DataFrame) -> str:
        explanation = ExplanationEngine(model).shap_local(
            row,
            feature_names=FRAUD_FEATURE_COLUMNS,
        )
        contributions = explanation.get("feature_contributions", {})
        positive = [
            (name, value)
            for name, value in contributions.items()
            if value > 0
        ]
        if positive:
            feature, contribution = max(positive, key=lambda item: item[1])
            value = row.iloc[0][feature]
            label = _FEATURE_LABELS[feature]
            return (
                f"{label} ({value}) raised the benchmark model score by "
                f"{contribution * 100:.1f} percentage points; this describes "
                "model behavior, not causation."
            )
        if explanation.get("attribution_available"):
            return (
                "The model score exceeded the screening threshold, but no feature "
                "made a positive local contribution; this is not a causal explanation."
            )
        return (
            "The model score exceeded the screening threshold; a feature-level "
            "reason was unavailable."
        )

    def _timeline(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        probabilities: np.ndarray,
        threshold: float,
        *,
        limit: int = 12,
    ) -> list[Dict[str, Any]]:
        flagged_positions = np.flatnonzero(probabilities >= threshold)
        if not len(flagged_positions):
            return []

        selected = sorted(
            flagged_positions,
            key=lambda index: (
                -float(probabilities[index]),
                int(X_test.iloc[index]["transaction_step"]),
            ),
        )[:limit]
        events = []
        for index in selected:
            row = X_test.iloc[[index]]
            events.append(
                {
                    "simulation_hour": int(row.iloc[0]["transaction_step"]),
                    "transaction_type": str(row.iloc[0]["transaction_type"]),
                    "transaction_amount": round(float(row.iloc[0]["transaction_amount"]), 2),
                    "score": round(float(probabilities[index]), 6),
                    "screening_threshold": threshold,
                    "dataset_label": "FRAUD" if int(y_test.iloc[index]) == 1 else "NOT_FRAUD",
                    "reason": self._reason(model, row),
                }
            )
        return sorted(events, key=lambda event: event["simulation_hour"])

    def train(self, source: pd.DataFrame) -> Dict[str, Any]:
        features, target = prepare_fraud_dataset(source)
        if target.value_counts().min() < 20:
            raise ValueError("Fraud dataset needs at least 20 examples of each target class")

        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            stratify=target,
            random_state=self.random_state,
        )
        positive_rows = X_train.loc[y_train == 1]
        negative_rows = X_train.loc[y_train == 0]
        negative_sample_size = min(
            len(negative_rows),
            len(positive_rows) * self.negative_to_positive_ratio,
        )
        sampled_negative_rows = negative_rows.sample(
            n=negative_sample_size,
            random_state=self.random_state,
        )
        sampled_training_rows = pd.concat(
            [positive_rows, sampled_negative_rows],
        ).sample(frac=1, random_state=self.random_state)
        sampled_targets = target.loc[sampled_training_rows.index]

        fold_count = min(5, int(sampled_targets.value_counts().min()))
        if fold_count < 2:
            raise ValueError("Training sample does not contain enough examples for stratified validation")
        cross_validation = StratifiedKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=self.random_state,
        )
        candidates = {
            "logistic_regression": (
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1500,
                    random_state=self.random_state,
                ),
                {"classifier__C": [0.1, 1.0, 10.0]},
            ),
            "decision_tree": (
                DecisionTreeClassifier(
                    class_weight="balanced",
                    random_state=self.random_state,
                ),
                {
                    "classifier__max_depth": [3, 5, 7],
                    "classifier__min_samples_leaf": [25, 75],
                },
            ),
        }

        searches: Dict[str, Any] = {}
        model_metrics: Dict[str, Dict[str, Any]] = {}
        for name, (classifier, parameter_grid) in candidates.items():
            pipeline = Pipeline(
                [
                    ("preprocessor", self._preprocessor(sampled_training_rows)),
                    ("classifier", classifier),
                ]
            )
            search = GridSearchCV(
                pipeline,
                parameter_grid,
                scoring="average_precision",
                cv=cross_validation,
                n_jobs=1,
                refit=True,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(sampled_training_rows, sampled_targets)
            searches[name] = search
            test_probabilities = search.best_estimator_.predict_proba(X_test)[:, 1]
            model_metrics[name] = {
                **self._metrics(y_test, test_probabilities, threshold=0.5),
                "cross_validation": {
                    "selection_metric": "average_precision",
                    "average_precision_mean": round(float(search.best_score_), 6),
                    "average_precision_std": round(
                        float(search.cv_results_["std_test_score"][search.best_index_]),
                        6,
                    ),
                    "folds": fold_count,
                },
                "best_params": dict(search.best_params_),
            }

        selected_name = max(
            searches,
            key=lambda name: model_metrics[name]["cross_validation"]["average_precision_mean"],
        )
        selected_pipeline = searches[selected_name].best_estimator_
        model = WeightedLateFusionModel({selected_name: selected_pipeline}, {selected_name: 1.0})
        model.shap_background = sampled_training_rows.sample(
            n=min(100, len(sampled_training_rows)),
            random_state=self.random_state,
        ).copy()
        selected_probabilities = selected_pipeline.predict_proba(X_test)[:, 1]
        selected_metrics = self._metrics(y_test, selected_probabilities, threshold=0.5)
        selected_metrics["selected_model"] = selected_name
        selected_metrics["majority_baseline_precision"] = 0.0
        selected_metrics["majority_baseline_recall"] = 0.0

        timeline = self._timeline(
            model,
            X_test,
            y_test,
            selected_probabilities,
            threshold=0.5,
        )
        metadata = {
            "dataset": {
                "name": "Synthetic Financial Datasets For Fraud Detection (PaySim)",
                "publisher": "Edgar Lopez-Rojas / NTNU, mirrored from Kaggle dataset ealaxi/paysim1",
                "source_url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
                "mirror_url": (
                    "https://github.com/lordlinus/cosmosdb-graph-demo/blob/main/"
                    "load_data/data/PS_20174392719_1491204439457_log.csv"
                ),
                "license": "CC BY-SA 4.0",
                "rows": int(len(source)),
                "fraud_rows": int(target.sum()),
                "fraud_rate": round(float(target.mean()), 6),
                "target": "isFraud: 1 means simulated fraud, 0 means non-fraud",
                "caveat": (
                    "PaySim is synthetic data generated by a simulator. Benchmark "
                    "metrics do not establish effectiveness on real transactions."
                ),
            },
            "split": {
                "method": "Stratified random holdout",
                "test_fraction": 0.2,
                "random_state": self.random_state,
                "threshold": 0.5,
            },
            "selected_model": selected_name,
            "feature_columns": list(FRAUD_FEATURE_COLUMNS),
            "excluded_inputs": [
                "nameOrig and nameDest: identifiers are excluded from model inputs",
                "oldbalanceOrg, newbalanceOrig, oldbalanceDest, and newbalanceDest: excluded because the dataset creator warns these can be misleading for cancelled fraud transactions",
                "isFlaggedFraud: excluded because it is an existing rule flag that would leak detection outcomes",
            ],
            "imbalance_handling": {
                "strategy": "class_weight=balanced plus random negative downsampling in training only",
                "negative_to_positive_training_ratio": self.negative_to_positive_ratio,
                "holdout_downsampled": False,
                "holdout_metrics_reflect_source_prevalence": True,
                "probabilities_calibrated": False,
            },
            "cross_validation_note": (
                "Average precision selects the model on the downsampled training subset. "
                "The reported holdout precision, recall, and PR-AUC use the stratified "
                "holdout at the source class prevalence."
            ),
            "timeline": timeline,
            "timeline_source": (
                "Flagged records are predictions on held-out PaySim rows; they are "
                "synthetic benchmark examples, not current customer transactions."
            ),
        }
        return {
            "model": model,
            "feature_columns": list(FRAUD_FEATURE_COLUMNS),
            "metrics": selected_metrics,
            "model_metrics": model_metrics,
            "training_metadata": metadata,
        }
