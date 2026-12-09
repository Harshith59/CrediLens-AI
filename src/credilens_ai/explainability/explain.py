from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

try:
    import shap
except Exception:  # pragma: no cover
    shap = None

try:
    from lime import lime_tabular
except Exception:  # pragma: no cover
    lime_tabular = None


class ExplanationEngine:
    """Generate model-based SHAP and LIME explanations when supported."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def _feature_names(self, X: Sequence[Sequence[float]]) -> List[str]:
        if hasattr(X, "columns"):
            return list(X.columns)
        if len(X) == 0:
            return []
        row = X[0]
        if isinstance(row, dict):
            return list(row.keys())
        return [f"feature_{index}" for index in range(len(row))]

    @staticmethod
    def _unavailable(note: str) -> Dict[str, Any]:
        return {
            "feature_importance": {},
            "feature_contributions": {},
            "feature_values": {},
            "top_features": [],
            "method": "not_available",
            "attribution_available": False,
            "notes": note,
        }

    @staticmethod
    def _python_scalar(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    def _components(self) -> list[tuple[Any, float]]:
        models = getattr(self.model, "models", None)
        weights = getattr(self.model, "weights", None)
        if isinstance(models, dict) and isinstance(weights, dict):
            return [
                (models[name], float(weight))
                for name, weight in weights.items()
                if name in models
            ]
        return [(self.model, 1.0)]

    @staticmethod
    def _positive_class_index(model: Any) -> int:
        classes = list(getattr(model, "classes_", []))
        if 1 not in classes:
            raise ValueError("The fitted model does not expose positive class label 1")
        return classes.index(1)

    @staticmethod
    def _model_input(X: Any, feature_names: Sequence[str]) -> Any:
        if hasattr(X, "loc") and hasattr(X, "columns"):
            missing = [name for name in feature_names if name not in X.columns]
            if missing:
                raise ValueError(f"Model input is missing features: {', '.join(missing)}")
            return X.loc[:, list(feature_names)]
        array = np.asarray(X, dtype=object)
        if array.ndim != 2 or array.shape[1] != len(feature_names):
            raise ValueError("Model input must be a rectangular two-dimensional feature matrix")
        try:
            return array.astype(float)
        except (TypeError, ValueError):
            pass
        return array

    @staticmethod
    def _component_input(
        component: Any,
        X: Any,
        feature_names: Sequence[str],
    ) -> tuple[Any, Any, list[str], list[str]]:
        pipeline_steps = getattr(component, "steps", None)
        if not pipeline_steps or len(pipeline_steps) < 2:
            return component, X, list(feature_names), list(feature_names)

        estimator = pipeline_steps[-1][1]
        transformer = component[:-1]
        transformed = transformer.transform(X)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        transformed_names = list(transformer.get_feature_names_out())
        input_names = list(feature_names)
        feature_map: list[str] = []
        for transformed_name in transformed_names:
            unprefixed = transformed_name.rsplit("__", 1)[-1]
            matches = [
                name for name in input_names
                if unprefixed == name or unprefixed.startswith(f"{name}_")
            ]
            if not matches:
                raise ValueError(
                    f"Could not map transformed feature '{transformed_name}' to a model input"
                )
            feature_map.append(max(matches, key=len))
        return estimator, transformed, transformed_names, feature_map

    @staticmethod
    def _class_attributions(
        values: Any,
        base_values: Any,
        *,
        class_index: int,
        class_count: int,
        row_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(values, list):
            if class_index >= len(values):
                raise ValueError("SHAP returned no attribution values for positive class 1")
            selected = np.asarray(values[class_index], dtype=float)
        else:
            array = np.asarray(values, dtype=float)
            if array.ndim == 3:
                if array.shape[0] == class_count and array.shape[-1] != class_count:
                    selected = array[class_index]
                elif array.shape[-1] == class_count:
                    selected = array[..., class_index]
                else:
                    raise ValueError("SHAP returned an unsupported multi-class attribution shape")
            elif array.ndim == 2:
                selected = array
            else:
                raise ValueError("SHAP returned an unsupported attribution shape")

        if selected.ndim == 1 and row_count == 1:
            selected = selected.reshape(1, -1)
        if selected.ndim != 2 or selected.shape[0] != row_count:
            raise ValueError("SHAP attribution rows do not match the model input rows")
        if not np.isfinite(selected).all():
            raise ValueError("SHAP returned non-finite attribution values")

        bases = np.asarray(base_values, dtype=float)
        if bases.ndim == 0:
            selected_bases = np.full(row_count, float(bases))
        elif bases.ndim == 1:
            if bases.size == class_count and class_count > 1:
                selected_bases = np.full(row_count, float(bases[class_index]))
            elif bases.size == row_count:
                selected_bases = bases
            else:
                raise ValueError("SHAP baseline shape does not match model classes or input rows")
        elif bases.ndim == 2 and bases.shape[0] == row_count:
            if bases.shape[1] == class_count and class_count > 1:
                selected_bases = bases[:, class_index]
            elif bases.shape[1] == 1:
                selected_bases = bases[:, 0]
            else:
                raise ValueError("SHAP baseline shape does not match model classes")
        else:
            raise ValueError("SHAP returned an unsupported baseline shape")
        if not np.isfinite(selected_bases).all():
            raise ValueError("SHAP returned a non-finite baseline")
        return selected, selected_bases

    def _explain_components(
        self,
        X: Any,
        feature_names: Sequence[str],
        *,
        local: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        aggregate = np.zeros((len(X), len(feature_names)), dtype=float)
        baselines = np.zeros(len(X), dtype=float) if local else None
        if shap is None:
            raise RuntimeError("The optional SHAP dependency is unavailable")

        for component, weight in self._components():
            estimator, model_matrix, _, feature_map = self._component_input(
                component,
                X,
                feature_names,
            )
            class_index = self._positive_class_index(estimator)
            if hasattr(estimator, "tree_") or hasattr(estimator, "estimators_"):
                explainer = shap.TreeExplainer(
                    estimator,
                    feature_perturbation="tree_path_dependent",
                )
                explanation = explainer(model_matrix)
            elif hasattr(estimator, "coef_"):
                background = getattr(self.model, "shap_background", None)
                if background is None:
                    raise ValueError("A linear model requires representative background rows for probability SHAP")
                background_input = self._model_input(background, feature_names)
                _, background_matrix, _, _ = self._component_input(
                    component,
                    background_input,
                    feature_names,
                )
                predict_positive = lambda values: estimator.predict_proba(values)[:, class_index]
                explainer = shap.Explainer(
                    predict_positive,
                    background_matrix,
                    algorithm="permutation",
                )
                explanation = explainer(
                    model_matrix,
                    max_evals=2 * len(feature_map) + 1,
                )
            else:
                raise ValueError("SHAP probability explanations are unsupported for this estimator")
            raw_values = explanation.values if hasattr(explanation, "values") else explanation
            raw_bases = (
                explanation.base_values
                if hasattr(explanation, "base_values")
                else explainer.expected_value
            )

            class_count = len(list(getattr(estimator, "classes_", [0, 1])))
            contributions, component_bases = self._class_attributions(
                raw_values,
                raw_bases,
                class_index=class_index,
                class_count=class_count,
                row_count=len(X),
            )
            if contributions.shape[1] != len(feature_map):
                raise ValueError("SHAP feature count does not match transformed model features")
            for transformed_index, feature_name in enumerate(feature_map):
                original_index = list(feature_names).index(feature_name)
                aggregate[:, original_index] += weight * contributions[:, transformed_index]
            if baselines is not None:
                baselines += weight * component_bases
        return aggregate, baselines

    def shap_global(self, X: Sequence[Sequence[float]]) -> Dict[str, Any]:
        feature_names = self._feature_names(X)
        if self.model is None:
            return self._unavailable("A fitted model is required for SHAP attribution.")
        if len(X) < 2:
            return self._unavailable(
                "Global SHAP attribution requires multiple representative reference rows."
            )
        try:
            model_input = self._model_input(X, feature_names)
            contributions, _ = self._explain_components(
                model_input,
                feature_names,
                local=False,
            )
            importances = np.abs(contributions).mean(axis=0)
        except Exception as error:
            return self._unavailable(
                f"Global SHAP attribution is unavailable ({type(error).__name__})."
            )

        feature_importance = {
            name: float(score)
            for name, score in zip(feature_names, importances)
        }
        sorted_importance = sorted(
            feature_importance.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        return {
            "feature_importance": dict(sorted_importance),
            "top_features": [name for name, _ in sorted_importance[: min(5, len(sorted_importance))]],
            "method": "shap",
            "attribution_available": True,
            "notes": (
                "Mean absolute SHAP contributions across the supplied reference rows. "
                "These describe model behavior, not causation."
            ),
        }

    def shap_local(
        self,
        X: Sequence[Sequence[float]],
        feature_names: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        names = list(feature_names) if feature_names is not None else self._feature_names(X)
        if self.model is None:
            return self._unavailable(
                "A fitted model is required; heuristic input magnitudes are not feature attributions."
            )
        if len(X) != 1:
            return self._unavailable("Local SHAP attribution requires exactly one assessment row.")
        try:
            model_input = self._model_input(X, names)
            contributions, baselines = self._explain_components(
                model_input,
                names,
                local=True,
            )
            if baselines is None:
                raise ValueError("SHAP did not return a local baseline")
            probabilities = np.asarray(self.model.predict_proba(model_input), dtype=float)
            class_index = self._positive_class_index(self.model)
            output_probability = float(probabilities[0, class_index])
        except Exception as error:
            if shap is None:
                return self._unavailable("The optional SHAP dependency is unavailable.")
            return self._unavailable(
                f"Local SHAP attribution is unavailable or unsupported for this model ({type(error).__name__})."
            )

        if len(names) != contributions.shape[1]:
            return self._unavailable("The supplied feature names do not match the SHAP attribution shape.")
        baseline = float(baselines[0])
        signed_values = contributions[0]
        if not math.isclose(
            baseline + float(np.sum(signed_values)),
            output_probability,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ):
            return self._unavailable(
                "SHAP contributions did not add up to the actual model probability; "
                "no probability attribution is shown."
            )

        signed_contributions = {
            name: float(value)
            for name, value in zip(names, signed_values)
        }
        sorted_contributions = sorted(
            signed_contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        feature_values = {
            name: self._python_scalar(value)
            for name, value in zip(names, model_input.iloc[0].tolist()
                if hasattr(model_input, "iloc")
                else model_input[0].tolist())
        }
        return {
            "feature_importance": {
                name: abs(value) for name, value in sorted_contributions
            },
            "feature_contributions": dict(sorted_contributions),
            "feature_values": feature_values,
            "top_features": [
                name for name, _ in sorted_contributions[: min(5, len(sorted_contributions))]
            ],
            "method": "shap",
            "attribution_available": True,
            "baseline_value": baseline,
            "output_value": output_probability,
            "output_scale": "positive_class_probability",
            "notes": (
                "Signed SHAP contributions add from the expected model probability to this "
                "assessment's actual positive-class probability. Attribution is not causation."
            ),
        }

    def lime_local(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
    ) -> Dict[str, Any]:
        feature_names = self._feature_names(X)
        if self.model is None:
            return self._unavailable(
                "A fitted model is required; input magnitudes are not feature attributions."
            )
        if lime_tabular is None:
            return self._unavailable("The optional LIME dependency is unavailable.")
        if not callable(getattr(self.model, "predict_proba", None)):
            return self._unavailable(
                "LIME classification requires a fitted model with a predict_proba method."
            )
        if len(X) < 2:
            return self._unavailable(
                "LIME requires the assessment row and representative reference rows."
            )
        try:
            raw_rows = (
                X.to_numpy(dtype=object)
                if hasattr(X, "to_numpy")
                else np.asarray(X, dtype=object)
            )
        except (TypeError, ValueError):
            return self._unavailable(
                "LIME requires a rectangular two-dimensional reference matrix."
            )
        if raw_rows.ndim != 2 or raw_rows.shape[1] == 0:
            return self._unavailable("LIME requires a rectangular two-dimensional reference matrix.")
        if len(feature_names) != raw_rows.shape[1]:
            return self._unavailable("The feature names do not match the LIME reference matrix.")
        if len(y) != len(raw_rows):
            return self._unavailable("LIME reference labels must align with reference rows.")

        encoded = np.empty(raw_rows.shape, dtype=float)
        categorical_features: list[int] = []
        categorical_names: dict[int, list[str]] = {}
        categories_by_column: dict[int, list[Any]] = {}
        try:
            for column_index in range(raw_rows.shape[1]):
                column = raw_rows[:, column_index]
                if all(
                    isinstance(value, (int, float, np.number))
                    and not isinstance(value, (bool, np.bool_))
                    for value in column
                ):
                    numeric_values = np.asarray(column, dtype=float)
                    if not np.isfinite(numeric_values).all():
                        return self._unavailable(
                            "LIME requires finite numeric reference values."
                        )
                    encoded[:, column_index] = numeric_values
                else:
                    if any(value is None or pd.isna(value) for value in column):
                        return self._unavailable(
                            "LIME reference values cannot be missing; provide validated model inputs."
                        )
                    categories = sorted(set(column.tolist()), key=lambda value: str(value))
                    categories_by_column[column_index] = categories
                    category_indices = {value: index for index, value in enumerate(categories)}
                    encoded[:, column_index] = [
                        category_indices[value] for value in column
                    ]
                    categorical_features.append(column_index)
                    categorical_names[column_index] = [str(value) for value in categories]
            if not np.isfinite(encoded).all():
                return self._unavailable("LIME requires finite numeric reference values.")
        except (TypeError, ValueError, OverflowError):
            return self._unavailable("LIME could not encode the supplied reference values.")

        def predict_from_encoded(rows: Any) -> np.ndarray:
            values = np.asarray(rows, dtype=float)
            decoded = values.copy()
            for column_index, categories in categories_by_column.items():
                category_indices = np.rint(values[:, column_index]).astype(int)
                if np.any(category_indices < 0) or np.any(category_indices >= len(categories)):
                    raise ValueError("LIME generated an unknown categorical value")
                decoded[:, column_index] = category_indices
            model_frame = pd.DataFrame(decoded, columns=feature_names)
            for column_index, categories in categories_by_column.items():
                model_frame[feature_names[column_index]] = [
                    categories[int(index)] for index in decoded[:, column_index]
                ]
            model_input: Any = (
                model_frame
                if hasattr(X, "columns") or hasattr(self.model, "feature_names_in_")
                or any(hasattr(component, "feature_names_in_") for component, _ in self._components())
                else model_frame.to_numpy()
            )
            return np.asarray(self.model.predict_proba(model_input), dtype=float)

        try:
            class_index = self._positive_class_index(self.model)
            explainer = lime_tabular.LimeTabularExplainer(
                encoded,
                feature_names=feature_names,
                class_names=["low_risk", "high_risk"],
                categorical_features=categorical_features,
                categorical_names=categorical_names,
                mode="classification",
                random_state=42,
            )
            explanation = explainer.explain_instance(
                encoded[0],
                predict_from_encoded,
                labels=(class_index,),
                num_features=len(feature_names),
                num_samples=500,
            )
            local_map = explanation.as_map().get(class_index, [])
            probabilities = predict_from_encoded(encoded[:1])
            output_probability = float(probabilities[0, class_index])
            local_prediction = float(np.asarray(explanation.local_pred).reshape(-1)[0])
        except Exception as error:
            return self._unavailable(
                f"LIME attribution is unavailable ({type(error).__name__})."
            )
        if not local_map:
            return self._unavailable("LIME returned no feature attributions for this input.")

        signed_contributions = {
            feature_names[int(index)]: float(weight)
            for index, weight in local_map
            if 0 <= int(index) < len(feature_names)
        }
        if not signed_contributions or not all(
            math.isfinite(value) for value in signed_contributions.values()
        ):
            return self._unavailable("LIME returned invalid feature attributions.")
        sorted_contributions = sorted(
            signed_contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        feature_values = {
            name: self._python_scalar(value)
            for name, value in zip(feature_names, raw_rows[0].tolist())
        }
        intercept = explanation.intercept.get(class_index)
        return {
            "feature_importance": {
                name: abs(value) for name, value in sorted_contributions
            },
            "feature_contributions": dict(sorted_contributions),
            "feature_values": feature_values,
            "top_features": [
                name for name, _ in sorted_contributions[: min(5, len(sorted_contributions))]
            ],
            "method": "lime",
            "attribution_available": True,
            "output_value": output_probability,
            "output_scale": "positive_class_probability",
            "surrogate_prediction": local_prediction,
            "surrogate_intercept": float(intercept) if intercept is not None else None,
            "notes": (
                "Signed LIME weights describe a local surrogate around this row. "
                "The exact model probability is reported separately; surrogate weights "
                "are approximate, need not sum to that probability, and are not causal."
            ),
        }
