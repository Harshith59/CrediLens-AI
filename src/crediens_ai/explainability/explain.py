from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

try:
    import shap
except Exception:  # pragma: no cover
    shap = None

try:
    from lime import lime_tabular
except Exception:  # pragma: no cover
    lime_tabular = None


class ExplanationEngine:
    """Generate global and local feature explanations using SHAP/LIME when available."""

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

    def _prepare_numeric_matrix(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        if len(X) == 0:
            return np.asarray([], dtype=float).reshape(0, 0)

        if isinstance(X, np.ndarray):
            rows = X.tolist()
        else:
            rows = list(X)

        if len(rows) == 0:
            return np.asarray([], dtype=float).reshape(0, 0)

        feature_count = len(rows[0])
        category_maps: List[Dict[Any, float]] = []
        for column_index in range(feature_count):
            unique_values = []
            for row in rows:
                value = row[column_index]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    continue
                if value is None:
                    continue
                unique_values.append(value)
            if unique_values:
                category_maps.append({val: idx + 1 for idx, val in enumerate(sorted(set(unique_values), key=lambda v: str(v)))})
            else:
                category_maps.append({})

        matrix = []
        for row in rows:
            converted = []
            for column_index, value in enumerate(row):
                if value is None:
                    converted.append(0.0)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    converted.append(float(value))
                else:
                    converted.append(float(category_maps[column_index].get(value, 0.0)))
            matrix.append(converted)
        return np.asarray(matrix, dtype=float)

    @staticmethod
    def _unavailable(note: str) -> Dict[str, Any]:
        return {
            "feature_importance": {},
            "feature_contributions": {},
            "top_features": [],
            "method": "not_available",
            "attribution_available": False,
            "notes": note,
        }

    def shap_global(self, X: Sequence[Sequence[float]]) -> Dict[str, Any]:
        feature_names = self._feature_names(X)
        if self.model is None:
            return self._unavailable("A fitted model is required for SHAP attribution.")
        if shap is None:
            return self._unavailable("The optional SHAP dependency is unavailable.")
        if len(X) < 2:
            return self._unavailable(
                "Global SHAP attribution requires multiple representative reference rows."
            )

        if len(X) == 0:
            return self._unavailable("No feature rows were supplied for SHAP attribution.")
        reference_rows = X if hasattr(X, "columns") else np.asarray(X)
        try:
            values = shap.Explainer(
                self.model,
                reference_rows,
                feature_names=feature_names,
            )(reference_rows)
            raw_values = values.values if hasattr(values, "values") else values
            if isinstance(raw_values, list):
                raw_values = np.stack([np.asarray(item) for item in raw_values], axis=-1)
            absolute_values = np.abs(np.asarray(raw_values, dtype=float))
            if absolute_values.ndim == 1:
                importances = absolute_values
            else:
                feature_axis = 1
                reduction_axes = tuple(
                    axis for axis in range(absolute_values.ndim)
                    if axis != feature_axis
                )
                importances = absolute_values.mean(axis=reduction_axes)
        except (AttributeError, NotImplementedError, TypeError, ValueError) as error:
            return self._unavailable(
                f"SHAP could not explain this model and reference data ({type(error).__name__})."
            )

        feature_importance = {
            name: float(score)
            for name, score in zip(feature_names, importances)
        }
        sorted_importance = sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)
        return {
            "feature_importance": dict(sorted_importance),
            "top_features": [name for name, _ in sorted_importance[: min(5, len(sorted_importance))]],
            "method": "shap",
            "attribution_available": True,
            "notes": "Mean absolute SHAP values across the supplied reference rows.",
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
        if shap is None:
            return self._unavailable("The optional SHAP dependency is unavailable.")
        if len(X) != 1:
            return self._unavailable(
                "Local SHAP attribution requires exactly one assessment row."
            )

        model_input = X if hasattr(X, "columns") else np.asarray(X)
        try:
            explainer = shap.TreeExplainer(
                self.model,
                feature_perturbation="tree_path_dependent",
            )
            explanation = explainer(model_input)
            raw_values = explanation.values if hasattr(explanation, "values") else explanation
            base_values = (
                explanation.base_values
                if hasattr(explanation, "base_values")
                else explainer.expected_value
            )
            classes = list(getattr(self.model, "classes_", [0, 1]))
            positive_class_index = classes.index(1) if 1 in classes else min(1, len(classes) - 1)

            if isinstance(raw_values, list):
                class_values = np.asarray(raw_values[positive_class_index], dtype=float)
                contributions = class_values[0] if class_values.ndim > 1 else class_values
            else:
                values_array = np.asarray(raw_values, dtype=float)
                if values_array.ndim == 3:
                    contributions = values_array[0, :, positive_class_index]
                elif values_array.ndim == 2:
                    contributions = values_array[0]
                else:
                    return self._unavailable(
                        "SHAP returned an unsupported local attribution shape."
                    )

            base_array = np.asarray(base_values, dtype=float)
            if base_array.ndim >= 2:
                baseline = float(base_array.reshape(-1, base_array.shape[-1])[0, positive_class_index])
            elif base_array.ndim == 1 and base_array.size > 1:
                baseline = float(base_array[positive_class_index])
            else:
                baseline = float(base_array.reshape(-1)[0])

            probabilities = np.asarray(self.model.predict_proba(model_input), dtype=float)
            output_probability = float(probabilities[0, positive_class_index])
        except (AttributeError, IndexError, NotImplementedError, TypeError, ValueError) as error:
            return self._unavailable(
                f"Local SHAP attribution is unsupported for this model ({type(error).__name__})."
            )

        if len(names) != len(contributions):
            return self._unavailable(
                "The supplied feature names do not match the SHAP attribution shape."
            )
        if not math.isclose(
            baseline + float(np.sum(contributions)),
            output_probability,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ):
            return self._unavailable(
                "This model's SHAP output does not add up to its reported probability; "
                "no probability attribution is shown."
            )

        signed_contributions = {
            name: float(value)
            for name, value in zip(names, contributions)
        }
        sorted_contributions = sorted(
            signed_contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        return {
            "feature_importance": {
                name: abs(value) for name, value in sorted_contributions
            },
            "feature_contributions": dict(sorted_contributions),
            "top_features": [
                name for name, _ in sorted_contributions[: min(5, len(sorted_contributions))]
            ],
            "method": "shap",
            "attribution_available": True,
            "baseline_value": baseline,
            "output_value": output_probability,
            "output_scale": "positive_class_probability",
            "notes": (
                "Local SHAP values sum from the expected model probability to this "
                "assessment's positive-class probability."
            ),
        }

    def lime_local(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> Dict[str, Any]:
        feature_names = self._feature_names(X)
        if self.model is None:
            return self._unavailable(
                "A fitted model is required; input magnitudes are not LIME attributions."
            )
        if lime_tabular is None:
            return self._unavailable("The optional LIME dependency is unavailable.")
        if not callable(getattr(self.model, "predict_proba", None)):
            return self._unavailable(
                "LIME classification requires a fitted model with a predict_proba method."
            )
        try:
            raw_rows = X.to_numpy(dtype=object) if hasattr(X, "to_numpy") else np.asarray(X, dtype=object)
        except (TypeError, ValueError):
            return self._unavailable("LIME requires a rectangular two-dimensional reference matrix.")
        if raw_rows.ndim != 2 or raw_rows.shape[1] == 0:
            return self._unavailable("LIME requires a rectangular two-dimensional reference matrix.")
        if raw_rows.shape[0] < 2:
            return self._unavailable(
                "LIME requires representative reference rows in addition to the assessment row."
            )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float, np.number))
            for row in raw_rows
            for value in row
        ):
            return self._unavailable(
                "LIME requires numeric reference data encoded in the same way as the fitted model."
            )

        try:
            array = np.asarray(raw_rows, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return self._unavailable("LIME requires finite numeric reference data.")
        if not np.isfinite(array).all():
            return self._unavailable("LIME requires finite numeric reference data.")
        if len(feature_names) != array.shape[1]:
            return self._unavailable(
                "The feature names do not match the LIME reference matrix."
            )

        try:
            explainer = lime_tabular.LimeTabularExplainer(
                array,
                feature_names=feature_names,
                class_names=["low_risk", "high_risk"],
                mode="classification",
                random_state=42,
            )
            row = array[0]
            explanation = explainer.explain_instance(row, lambda values: self.model.predict_proba(values), num_features=len(feature_names), num_samples=200)
            explanation_dict = dict(explanation.as_list())
        except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError) as error:
            return self._unavailable(
                f"LIME could not explain this model and reference data ({type(error).__name__})."
            )
        if explanation_dict:
            return {
                "feature_importance": explanation_dict,
                "top_features": list(explanation_dict.keys())[:5],
                "method": "lime",
                "attribution_available": True,
            }
        return self._unavailable("LIME returned no feature attributions for this input.")
