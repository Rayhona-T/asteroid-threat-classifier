import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import EVALUATION_RESULTS_PATH, resolve_project_path
from src.scientific_copy import FEATURE_DESCRIPTIONS


class EvaluationDataError(ValueError):
    """Raised when the verified evaluation summary is unavailable or malformed."""


TEST_METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
}
CROSS_VALIDATION_METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "balanced_accuracy": "Balanced accuracy",
    "average_precision": "Average precision",
}


@st.cache_data(show_spinner=False)
def _read_evaluation_cached(path_text: str, modified_ns: int, file_size: int) -> Any:
    del modified_ns, file_size
    try:
        with Path(path_text).open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationDataError(
            f"Unable to read evaluation results {path_text}: {exc}"
        ) from exc


def load_evaluation_results(path: Path = EVALUATION_RESULTS_PATH) -> dict[str, Any]:
    resolved_path = resolve_project_path(path)
    try:
        file_stat = resolved_path.stat()
    except OSError as exc:
        raise EvaluationDataError(
            f"Evaluation results file is unavailable: {resolved_path}"
        ) from exc
    results = _read_evaluation_cached(
        str(resolved_path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )
    validate_evaluation_results(results)
    return results


def validate_evaluation_results(results: Any) -> None:
    required_sections = {
        "schema_version",
        "provenance",
        "cross_validation_comparison",
        "oof_threshold_selection",
        "held_out_threshold_comparison",
        "permutation_feature_importance",
    }
    if not isinstance(results, dict) or required_sections.difference(results):
        raise EvaluationDataError("Evaluation results are missing required sections.")
    if (
        isinstance(results["schema_version"], bool)
        or results["schema_version"] != 1
    ):
        raise EvaluationDataError("Unsupported evaluation-results schema version.")
    if not isinstance(results["provenance"], dict):
        raise EvaluationDataError("Evaluation provenance must be an object.")

    comparison = results["cross_validation_comparison"]
    if not isinstance(comparison, dict):
        raise EvaluationDataError("Cross-validation comparison must be an object.")
    if comparison.get("scope") != "training partition only":
        raise EvaluationDataError(
            "Cross-validation results must identify the training-partition scope."
        )
    folding = comparison.get("folding")
    if (
        not isinstance(folding, dict)
        or folding.get("strategy") != "StratifiedGroupKFold"
        or folding.get("folds") != 5
        or folding.get("group_column") != "asteroid_id"
    ):
        raise EvaluationDataError(
            "Cross-validation results must describe five-fold StratifiedGroupKFold "
            "grouped by asteroid_id."
        )
    expected_models = {"Random Forest", "Decision Tree", "Logistic Regression"}
    models = comparison.get("models")
    if not isinstance(models, list) or any(
        not isinstance(model, dict) for model in models
    ):
        raise EvaluationDataError("Cross-validation model entries must be objects.")
    model_names = [model.get("name") for model in models]
    if (
        any(not isinstance(name, str) for name in model_names)
        or set(model_names) != expected_models
    ):
        raise EvaluationDataError("Cross-validation results must contain all three models.")
    for model in models:
        model_metrics = model.get("metrics")
        if not isinstance(model_metrics, dict):
            raise EvaluationDataError(f"Metrics are missing for {model['name']}.")
        for metric in CROSS_VALIDATION_METRIC_LABELS:
            values = model_metrics.get(metric)
            if not isinstance(values, dict):
                raise EvaluationDataError(
                    f"Metric {metric!r} is missing for {model['name']}."
                )
            for value_name in ("mean", "std"):
                value = values.get(value_name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise EvaluationDataError(
                        f"Invalid {value_name} for {model['name']} {metric}."
                    )
                if value < 0 or value > 1:
                    raise EvaluationDataError(
                        f"{value_name} for {model['name']} {metric} must be from 0 to 1."
                    )

    held_out = results["held_out_threshold_comparison"]
    if not isinstance(held_out, dict):
        raise EvaluationDataError("Held-out threshold comparison must be an object.")
    if held_out.get("scope") != "held-out test data":
        raise EvaluationDataError(
            "Threshold comparisons must identify the held-out test-data scope."
        )
    test_observations = held_out.get("test_observations")
    if (
        isinstance(test_observations, bool)
        or not isinstance(test_observations, int)
        or test_observations < 1
    ):
        raise EvaluationDataError(
            "Held-out threshold comparison must have a positive test observation count."
        )
    if not isinstance(held_out.get("default_threshold"), dict) or not isinstance(
        held_out.get("selected_threshold"), dict
    ):
        raise EvaluationDataError("Held-out threshold entries are incomplete.")

    default_threshold = held_out["default_threshold"]
    if not isinstance(default_threshold.get("name"), str):
        raise EvaluationDataError("Default threshold must have a descriptive name.")
    default_value = default_threshold.get("value")
    if (
        isinstance(default_value, bool)
        or not isinstance(default_value, (int, float))
        or not math.isfinite(default_value)
        or not 0 <= default_value <= 1
    ):
        raise EvaluationDataError("Default threshold must be a finite value from 0 to 1.")
    _validate_metric_values(
        default_threshold.get("metrics"),
        ("precision", "recall", "f1", "balanced_accuracy"),
        "Default held-out threshold",
    )

    threshold_selection = results["oof_threshold_selection"]
    importance_data = results["permutation_feature_importance"]
    if not isinstance(threshold_selection, dict) or not isinstance(
        threshold_selection.get("metrics"), dict
    ):
        raise EvaluationDataError("OOF threshold-selection results are invalid.")
    if threshold_selection.get("scope") != "out-of-fold predictions on the training partition":
        raise EvaluationDataError(
            "Threshold selection must identify training-partition out-of-fold scope."
        )
    target_recall = threshold_selection.get("target_recall")
    if (
        isinstance(target_recall, bool)
        or not isinstance(target_recall, (int, float))
        or not math.isfinite(target_recall)
        or not 0 <= target_recall <= 1
        or not isinstance(threshold_selection.get("selection_rule"), str)
    ):
        raise EvaluationDataError("OOF threshold-selection details are invalid.")
    if not isinstance(importance_data, dict):
        raise EvaluationDataError("Permutation importance must be an object.")

    importance = importance_data.get("results")
    if not isinstance(importance, list) or len(importance) != 4:
        raise EvaluationDataError("Permutation importance must contain four feature results.")
    if (
        importance_data.get("scope") != "held-out test data"
        or importance_data.get("scoring") != "average_precision"
    ):
        raise EvaluationDataError(
            "Permutation importance must use held-out test data and average precision."
        )
    if (
        isinstance(importance_data.get("repeats"), bool)
        or not isinstance(importance_data.get("repeats"), int)
        or importance_data["repeats"] < 1
    ):
        raise EvaluationDataError(
            "Permutation importance must record a positive repeat count."
        )
    random_state = importance_data.get("random_state")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise EvaluationDataError(
            "Permutation importance must record an integer random state."
        )
    expected_features = set(FEATURE_DESCRIPTIONS)
    observed_features = [
        row.get("feature") if isinstance(row, dict) else None for row in importance
    ]
    if (
        any(not isinstance(feature, str) for feature in observed_features)
        or len(set(observed_features)) != len(observed_features)
        or set(observed_features) != expected_features
    ):
        raise EvaluationDataError(
            "Permutation importance must contain each configured model feature once."
        )
    for row in importance:
        for value_name in ("mean_decrease", "std_decrease"):
            value = row.get(value_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise EvaluationDataError(
                    f"Permutation importance {value_name} must be finite."
                )
            if value_name == "mean_decrease" and not -1 <= value <= 1:
                raise EvaluationDataError(
                    "Permutation importance mean decrease must be from -1 to 1."
                )
            if value_name == "std_decrease" and value < 0:
                raise EvaluationDataError(
                    "Permutation importance standard deviation cannot be negative."
                )


def _validate_metric_values(
    metrics: Any,
    required_names: tuple[str, ...],
    scope: str,
) -> None:
    if not isinstance(metrics, dict) or any(name not in metrics for name in required_names):
        raise EvaluationDataError(f"{scope} metrics are incomplete.")
    for metric_name in required_names:
        value = metrics[metric_name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise EvaluationDataError(
                f"{scope} metric {metric_name!r} must be a finite value from 0 to 1."
            )


def build_held_out_test_metrics(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = metadata["test_metrics"]
    return [
        {"label": label, "value": metrics[name]}
        for name, label in TEST_METRIC_LABELS.items()
    ]


def build_cross_validation_summary(results: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model in results["cross_validation_comparison"]["models"]:
        for metric_name, label in CROSS_VALIDATION_METRIC_LABELS.items():
            metric = model["metrics"][metric_name]
            rows.append(
                {
                    "Model": model["name"],
                    "Metric": label,
                    "Mean ± standard deviation": (
                        f"{metric['mean']:.4f} ± {metric['std']:.4f}"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_cross_validation_metric_data(
    results: dict[str, Any],
    metric_name: str,
) -> pd.DataFrame:
    if metric_name not in CROSS_VALIDATION_METRIC_LABELS:
        raise ValueError(f"Unsupported cross-validation metric: {metric_name!r}.")
    return pd.DataFrame(
        [
            {
                "Model": model["name"],
                "Mean": model["metrics"][metric_name]["mean"],
                "Standard deviation": model["metrics"][metric_name]["std"],
            }
            for model in results["cross_validation_comparison"]["models"]
        ]
    )


def build_permutation_importance_data(results: dict[str, Any]) -> pd.DataFrame:
    """Build readable display rows without changing saved importance values or order."""
    importance_data = results["permutation_feature_importance"]
    return pd.DataFrame(
        [
            {
                "Feature": FEATURE_DESCRIPTIONS[row["feature"]]["label"],
                "Dataset feature": row["feature"],
                "Meaning": FEATURE_DESCRIPTIONS[row["feature"]]["meaning"],
                "Mean average-precision decrease": row["mean_decrease"],
                "Standard deviation": row["std_decrease"],
            }
            for row in importance_data["results"]
        ]
    )


def build_threshold_comparison(
    results: dict[str, Any],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    comparison = results["held_out_threshold_comparison"]
    if (
        comparison["test_observations"]
        != metadata["validation"]["test_observations"]
    ):
        raise EvaluationDataError(
            "Held-out evaluation observation count does not match model metadata."
        )
    selected = comparison["selected_threshold"]
    selected_metrics = metadata["test_metrics"]
    metric_names = ("precision", "recall", "f1", "balanced_accuracy")
    return [
        {
            "name": comparison["default_threshold"]["name"],
            "threshold": comparison["default_threshold"]["value"],
            "metrics": comparison["default_threshold"]["metrics"],
        },
        {
            "name": selected["name"],
            "threshold": metadata["classification_threshold"],
            "metrics": {
                name: selected_metrics[
                    "f1_score" if name == "f1" else name
                ]
                for name in metric_names
            },
        },
    ]
