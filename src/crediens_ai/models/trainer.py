from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.base import clone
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight


class WeightedLateFusionModel:
    """Keep the probability-model interface while representing a selected model."""

    def __init__(self, models: Dict[str, Any], weights: Dict[str, float]) -> None:
        self.models = models
        self.weights = weights
        self.classes_ = np.asarray([0, 1])
        selected_name = next(iter(weights))
        self.model_family = f"Selected model: {selected_name}"

    @staticmethod
    def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError("A fitted risk classifier must include the positive class label 1")
        class_index = classes.index(1)
        return np.asarray(model.predict_proba(X)[:, class_index], dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probability = sum(
            self.weights[name] * self._positive_probability(model, X)
            for name, model in self.models.items()
        )
        return np.column_stack((1.0 - probability, probability))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RiskModelTrainer:
    """Tune IT project classifiers on training folds and evaluate a held-out test split."""

    def __init__(self, target_column: str = "target", random_state: int = 42) -> None:
        self.target_column = target_column
        self.random_state = random_state
        self.backend_status: Dict[str, Dict[str, str]] = {}

    @staticmethod
    def _make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
        numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_features = [column for column in X.columns if column not in numeric_features]
        transformers = []
        if numeric_features:
            transformers.append(
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]),
                    numeric_features,
                )
            )
        if categorical_features:
            transformers.append(
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]),
                    categorical_features,
                )
            )
        return ColumnTransformer(transformers, remainder="drop")

    def _candidate_estimators(self) -> Dict[str, tuple[Any, Dict[str, list[Any]]]]:
        candidates: Dict[str, tuple[Any, Dict[str, list[Any]]]] = {
            "logistic_regression": (
                LogisticRegression(
                    max_iter=2000,
                    random_state=self.random_state,
                ),
                {"classifier__C": [0.1, 10.0]},
            ),
            "decision_tree": (
                DecisionTreeClassifier(
                    random_state=self.random_state,
                ),
                {
                    "classifier__max_depth": [2, 4, 6],
                    "classifier__min_samples_leaf": [2, 5],
                },
            ),
            "random_forest": (
                RandomForestClassifier(
                    n_jobs=1,
                    random_state=self.random_state,
                ),
                {
                    "classifier__n_estimators": [100],
                    "classifier__max_depth": [3, 6],
                    "classifier__min_samples_leaf": [2, 5],
                },
            ),
        }
        self.backend_status = {
            name: {"status": "available", "detail": "scikit-learn"}
            for name in candidates
        }

        try:
            from lightgbm import LGBMClassifier

            candidates["lightgbm"] = (
                LGBMClassifier(
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=1,
                    random_state=self.random_state,
                    verbosity=-1,
                ),
                {
                    "classifier__n_estimators": [80],
                    "classifier__max_depth": [3, 5],
                    "classifier__num_leaves": [7, 15],
                    "classifier__min_child_samples": [10],
                },
            )
            self.backend_status["lightgbm"] = {
                "status": "available",
                "detail": "LightGBM training backend",
            }
        except (ImportError, OSError) as error:
            self.backend_status["lightgbm"] = {
                "status": "unavailable",
                "detail": f"LightGBM training backend: {type(error).__name__}: {str(error)[:300]}",
                "import": "from lightgbm import LGBMClassifier",
            }

        try:
            from xgboost import XGBClassifier

            candidates["xgboost"] = (
                XGBClassifier(
                    eval_metric="logloss",
                    n_jobs=1,
                    random_state=self.random_state,
                    tree_method="hist",
                ),
                {
                    "classifier__n_estimators": [80, 160],
                    "classifier__max_depth": [2, 4],
                    "classifier__learning_rate": [0.05],
                    "classifier__reg_lambda": [1.0],
                },
            )
            self.backend_status["xgboost"] = {
                "status": "available",
                "detail": "XGBoost training backend",
            }
        except (ImportError, OSError) as error:
            self.backend_status["xgboost"] = {
                "status": "unavailable",
                "detail": f"XGBoost training backend: {type(error).__name__}: {str(error)[:300]}",
                "import": "from xgboost import XGBClassifier",
            }

        return candidates

    @staticmethod
    def _metrics(y_true: pd.Series, probabilities: np.ndarray) -> Dict[str, Any]:
        predictions = (probabilities >= 0.5).astype(int)
        matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
        true_negative, false_positive, false_negative, true_positive = matrix.ravel()
        specificity = (
            float(true_negative / (true_negative + false_positive))
            if true_negative + false_positive
            else 0.0
        )
        return {
            "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predictions)), 4),
            "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
            "specificity": round(specificity, 4),
            "macro_f1": round(float(f1_score(y_true, predictions, average="macro", zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
            "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
            "brier_score": round(float(brier_score_loss(y_true, probabilities)), 4),
            "confusion_matrix": matrix.tolist(),
        }

    @staticmethod
    def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
        return WeightedLateFusionModel._positive_probability(model, X)

    def train(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        if self.target_column not in dataset.columns:
            raise ValueError(f"Dataset is missing target column '{self.target_column}'")
        feature_columns = [column for column in dataset.columns if column != self.target_column]
        if not feature_columns:
            raise ValueError("Dataset must contain at least one feature column")
        if dataset.empty or dataset[self.target_column].isna().any():
            raise ValueError("Dataset must contain rows with non-missing target labels")
        labels = set(dataset[self.target_column].unique())
        if labels != {0, 1}:
            raise ValueError("Binary risk targets must use both class labels 0 and 1")

        X = dataset[feature_columns]
        y = dataset[self.target_column].astype(int)
        class_counts = y.value_counts()
        if int(class_counts.min()) < 10:
            raise ValueError(
                "Each target class must contain at least 10 rows for a stratified holdout "
                "and stable five-fold tuning"
            )
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=self.random_state,
        )
        fold_count = min(5, int(y_train.value_counts().min()))
        if fold_count < 2:
            raise ValueError("Training split does not contain enough examples per class for cross-validation")
        cross_validation = StratifiedKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=self.random_state,
        )
        preprocessor = self._make_preprocessor(X_train)
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        candidates = self._candidate_estimators()
        if not candidates:
            raise RuntimeError("No model training backends are available")

        fitted_models: Dict[str, Any] = {}
        model_metrics: Dict[str, Dict[str, Any]] = {}
        for name, (estimator, parameter_grid) in candidates.items():
            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", estimator),
            ])
            search = GridSearchCV(
                pipeline,
                parameter_grid,
                scoring={
                    "balanced_accuracy": "balanced_accuracy",
                    "roc_auc": "roc_auc",
                    "average_precision": "average_precision",
                    "neg_brier_score": "neg_brier_score",
                },
                refit="balanced_accuracy",
                cv=cross_validation,
                n_jobs=1,
                error_score="raise",
                return_train_score=False,
            )
            search.fit(X_train, y_train, classifier__sample_weight=sample_weights)
            fitted_model = search.best_estimator_
            probabilities = self._positive_probability(fitted_model, X_test)
            candidate_metrics = self._metrics(y_test, probabilities)
            candidate_metrics.update({
                "best_params": {
                    key.removeprefix("classifier__"): value
                    for key, value in search.best_params_.items()
                },
                "cross_validation": {
                    "balanced_accuracy_mean": round(
                        float(search.cv_results_["mean_test_balanced_accuracy"][search.best_index_]), 4
                    ),
                    "balanced_accuracy_std": round(
                        float(search.cv_results_["std_test_balanced_accuracy"][search.best_index_]), 4
                    ),
                    "roc_auc_mean": round(
                        float(search.cv_results_["mean_test_roc_auc"][search.best_index_]), 4
                    ),
                    "pr_auc_mean": round(
                        float(search.cv_results_["mean_test_average_precision"][search.best_index_]), 4
                    ),
                    "brier_score_mean": round(
                        float(-search.cv_results_["mean_test_neg_brier_score"][search.best_index_]), 4
                    ),
                    "folds": fold_count,
                    "selection_metric": "balanced_accuracy",
                },
            })
            fitted_models[name] = fitted_model
            model_metrics[name] = candidate_metrics

        selected_name = max(
            model_metrics,
            key=lambda name: (
                model_metrics[name]["cross_validation"]["balanced_accuracy_mean"],
                model_metrics[name]["cross_validation"]["roc_auc_mean"],
                -model_metrics[name]["cross_validation"]["brier_score_mean"],
            ),
        )
        model = WeightedLateFusionModel(
            {selected_name: fitted_models[selected_name]},
            {selected_name: 1.0},
        )
        metrics = self._metrics(y_test, model.predict_proba(X_test)[:, 1])
        metrics["selected_model"] = selected_name
        majority_predictions = np.full(len(y_test), int(y_train.mean() >= 0.5))
        metrics["majority_baseline_accuracy"] = round(
            float(accuracy_score(y_test, majority_predictions)),
            4,
        )
        metrics["majority_baseline_balanced_accuracy"] = round(
            float(balanced_accuracy_score(y_test, majority_predictions)),
            4,
        )
        return {
            "model": model,
            "metrics": metrics,
            "model_metrics": model_metrics,
            "fusion_weights": dict(model.weights),
            "cross_validation": {
                "folds": fold_count,
                "selection_metric": "balanced_accuracy",
                "selected_model": selected_name,
                "selected_balanced_accuracy": model_metrics[selected_name]["cross_validation"][
                    "balanced_accuracy_mean"
                ],
            },
            "feature_columns": feature_columns,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "class_counts": {
                str(label): int(count)
                for label, count in sorted(y.value_counts().items())
            },
            "backend_status": {
                name: status.copy()
                for name, status in sorted(self.backend_status.items())
            },
        }

    def predict(self, model: Any, row: Dict[str, Any]) -> float:
        sample = pd.DataFrame([row])
        return float(self._positive_probability(model, sample)[0])
