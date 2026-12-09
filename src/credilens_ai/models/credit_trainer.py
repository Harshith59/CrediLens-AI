from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from credilens_ai.fairness.metrics import FairnessEvaluator
from credilens_ai.models.trainer import RiskModelTrainer, WeightedLateFusionModel


CREDIT_MODEL_VERSION = "credit-risk-v2"
CREDIT_FEATURE_COLUMNS = [
    "income",
    "loan_amount",
    "loan_to_income_ratio",
    "employment_years",
    "credit_history_length",
    "prior_default",
    "loan_purpose",
]

_REQUIRED_SOURCE_COLUMNS = {
    "person_income",
    "person_emp_length",
    "loan_intent",
    "loan_amnt",
    "loan_status",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
    "person_age",
    "person_home_ownership",
}


def prepare_credit_dataset(
    source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    missing_columns = sorted(_REQUIRED_SOURCE_COLUMNS - set(source.columns))
    if missing_columns:
        raise ValueError(f"Credit dataset is missing columns: {', '.join(missing_columns)}")
    if source.empty or source["loan_status"].isna().any():
        raise ValueError("Credit dataset must contain rows with non-missing target labels")

    income = pd.to_numeric(source["person_income"], errors="raise")
    loan_amount = pd.to_numeric(source["loan_amnt"], errors="raise")
    if (income <= 0).any():
        raise ValueError("Annual income must be greater than zero to derive loan-to-income ratio")
    if (loan_amount <= 0).any():
        raise ValueError("Loan amount must be greater than zero")

    target = pd.to_numeric(source["loan_status"], errors="raise").astype(int)
    if set(target.unique()) != {0, 1}:
        raise ValueError("Credit default target must contain both labels 0 and 1")

    features = pd.DataFrame(
        {
            "income": income,
            "loan_amount": loan_amount,
            "loan_to_income_ratio": loan_amount / income,
            "employment_years": pd.to_numeric(source["person_emp_length"], errors="raise"),
            "credit_history_length": pd.to_numeric(
                source["cb_person_cred_hist_length"],
                errors="raise",
            ),
            "prior_default": source["cb_person_default_on_file"].astype(str),
            "loan_purpose": source["loan_intent"].astype(str),
        },
        index=source.index,
    )
    audit_groups = source[["person_age", "person_home_ownership"]].copy()
    return features, target, audit_groups


class CreditRiskTrainer:
    """Compare logistic regression and a decision tree on public credit data."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    @staticmethod
    def _preprocessor(features: pd.DataFrame) -> ColumnTransformer:
        numeric = features.select_dtypes(include=["number"]).columns.tolist()
        categorical = [column for column in features.columns if column not in numeric]
        return ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
        )

    def _subgroup_screen(
        self,
        group_values: pd.Series,
        probabilities: np.ndarray,
        *,
        minimum_group_size: int = 100,
    ) -> Dict[str, Any]:
        values = group_values.astype(str)
        counts = values.value_counts()
        included = set(counts[counts >= minimum_group_size].index)
        mask = values.isin(included).to_numpy()
        screened_groups = values[mask].tolist()
        screened_probabilities = probabilities[mask]
        result = FairnessEvaluator.demographic_parity_gap(
            screened_groups,
            screened_probabilities.tolist(),
            threshold=0.5,
            min_group_size=minimum_group_size,
        )
        return {
            **result,
            "minimum_group_size": minimum_group_size,
            "excluded_groups": {
                group: int(count)
                for group, count in counts.items()
                if group not in included
            },
        }

    def _fairness_audit(
        self,
        groups: pd.DataFrame,
        probabilities: np.ndarray,
    ) -> Dict[str, Any]:
        age_bands = pd.cut(
            pd.to_numeric(groups["person_age"], errors="raise"),
            bins=[-np.inf, 24, 34, 44, np.inf],
            labels=["18-24", "25-34", "35-44", "45+"],
            right=True,
        )
        return {
            "threshold": 0.5,
            "minimum_group_size": 100,
            "age_band_demographic_parity": self._subgroup_screen(
                pd.Series(age_bands, index=groups.index),
                probabilities,
            ),
            "home_ownership_demographic_parity": self._subgroup_screen(
                groups["person_home_ownership"],
                probabilities,
            ),
            "limitations": [
                "This is a held-out demographic-parity screen, not proof of fairness.",
                "The dataset does not provide sex or race labels, so those groups were not assessed.",
                "Groups with fewer than 100 held-out examples are excluded from each gap calculation.",
                "Age and home ownership were excluded from model inputs but can still be proxies.",
            ],
        }

    def train(self, source: pd.DataFrame) -> Dict[str, Any]:
        source_row_count = len(source)
        duplicate_rows_removed = int(source.duplicated().sum())
        source = source.drop_duplicates().copy()
        features, target, audit_groups = prepare_credit_dataset(source)
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            stratify=target,
            random_state=self.random_state,
        )
        train_groups = audit_groups.loc[X_test.index]
        cross_validation = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=self.random_state,
        )
        candidates = {
            "logistic_regression": (
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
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
                    "classifier__min_samples_leaf": [25, 75, 150],
                },
            ),
        }

        searches: Dict[str, Any] = {}
        model_metrics: Dict[str, Dict[str, Any]] = {}
        for name, (classifier, parameter_grid) in candidates.items():
            pipeline = Pipeline(
                [
                    ("preprocessor", self._preprocessor(X_train)),
                    ("classifier", classifier),
                ]
            )
            search = GridSearchCV(
                pipeline,
                parameter_grid,
                scoring="balanced_accuracy",
                cv=cross_validation,
                n_jobs=1,
                refit=True,
                return_train_score=False,
            )
            search.fit(X_train, y_train)
            searches[name] = search
            probabilities = search.best_estimator_.predict_proba(X_test)[:, 1]
            model_metrics[name] = {
                **RiskModelTrainer._metrics(y_test, probabilities),
                "cross_validation": {
                    "selection_metric": "balanced_accuracy",
                    "balanced_accuracy_mean": round(float(search.best_score_), 4),
                    "balanced_accuracy_std": round(
                        float(search.cv_results_["std_test_score"][search.best_index_]),
                        4,
                    ),
                    "folds": 5,
                },
                "best_params": dict(search.best_params_),
            }

        selected_name = max(
            searches,
            key=lambda name: model_metrics[name]["cross_validation"]["balanced_accuracy_mean"],
        )
        selected_pipeline = searches[selected_name].best_estimator_
        model = WeightedLateFusionModel({selected_name: selected_pipeline}, {selected_name: 1.0})
        model.shap_background = X_train.sample(
            n=min(100, len(X_train)),
            random_state=self.random_state,
        ).copy()

        selected_metrics = dict(model_metrics[selected_name])
        selected_probabilities = selected_pipeline.predict_proba(X_test)[:, 1]
        baseline_probability = float(y_train.mean())
        baseline_metrics = RiskModelTrainer._metrics(
            y_test,
            np.full(len(y_test), baseline_probability, dtype=float),
        )
        selected_metrics["baseline"] = {
            "training_default_rate": round(baseline_probability, 4),
            "holdout_metrics": baseline_metrics,
        }

        age_group = self._fairness_audit(train_groups, selected_probabilities)
        scenario_bounds = {
            feature: {
                "p5": float(X_train[feature].quantile(0.05)),
                "p95": float(X_train[feature].quantile(0.95)),
                "observed_min": float(X_train[feature].min()),
                "observed_max": float(X_train[feature].max()),
            }
            for feature in ("income", "loan_amount")
        }
        training_metadata = {
            "dataset": {
                "name": "Credit Risk Dataset",
                "publisher": "laotse",
                "source_url": "https://www.kaggle.com/datasets/laotse/credit-risk-dataset",
                "license": "CC0 1.0",
                "rows": int(len(source)),
                "source_rows": source_row_count,
                "exact_duplicate_rows_removed": duplicate_rows_removed,
                "default_rate": round(float(target.mean()), 4),
                "target": "loan_status: 1 means default, 0 means no default",
                "caveat": (
                    "The dataset listing describes the records as simulating credit-bureau data. "
                    "Metrics are a benchmark on this dataset, not evidence of real-world accuracy "
                    "or readiness for credit decisions."
                ),
                "missing_values": {
                    column: int(count)
                    for column, count in source.isna().sum().items()
                    if count
                },
            },
            "split": {
                "method": "Stratified holdout",
                "test_fraction": 0.2,
                "random_state": self.random_state,
                "selection_metric": "5-fold cross-validated balanced accuracy",
            },
            "selected_model": selected_name,
            "feature_columns": list(CREDIT_FEATURE_COLUMNS),
            "preprocessing": {
                "numeric": "median imputation followed by standard scaling",
                "categorical": "most-frequent imputation followed by one-hot encoding",
                "class_weights": "balanced",
            },
            "excluded_inputs": [
                "loan_grade and loan_int_rate: excluded because they may encode prior underwriting decisions",
                "age and home ownership: excluded as model inputs and used only for subgroup screening",
                "loan_percent_income: recalculated consistently as loan_amount / income",
            ],
            "subgroup_fairness_screen": age_group,
            "scenario_bounds": scenario_bounds,
        }
        return {
            "model": model,
            "feature_columns": list(CREDIT_FEATURE_COLUMNS),
            "metrics": selected_metrics,
            "model_metrics": model_metrics,
            "training_metadata": training_metadata,
        }
