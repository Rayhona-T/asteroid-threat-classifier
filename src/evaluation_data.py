import json
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import EVALUATION_RESULTS_PATH, resolve_project_path


class EvaluationDataError(ValueError):
    """Raised when the verified evaluation summary is unavailable or malformed."""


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
    if results["schema_version"] != 1:
        raise EvaluationDataError("Unsupported evaluation-results schema version.")

    comparison = results["cross_validation_comparison"]
    if not isinstance(comparison, dict):
        raise EvaluationDataError("Cross-validation comparison must be an object.")
    expected_models = {"Random Forest", "Decision Tree", "Logistic Regression"}
    models = comparison.get("models")
    if not isinstance(models, list) or any(
        not isinstance(model, dict) for model in models
    ):
        raise EvaluationDataError("Cross-validation model entries must be objects.")
    if {model.get("name") for model in models} != expected_models:
        raise EvaluationDataError("Cross-validation results must contain all three models.")
    for model in models:
        model_metrics = model.get("metrics")
        if not isinstance(model_metrics, dict):
            raise EvaluationDataError(f"Metrics are missing for {model['name']}.")
        for metric in (
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "average_precision",
        ):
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

    threshold_selection = results["oof_threshold_selection"]
    held_out = results["held_out_threshold_comparison"]
    importance_data = results["permutation_feature_importance"]
    if not isinstance(threshold_selection, dict) or not isinstance(
        threshold_selection.get("metrics"), dict
    ):
        raise EvaluationDataError("OOF threshold-selection results are invalid.")
    if not isinstance(held_out, dict):
        raise EvaluationDataError("Held-out threshold comparison must be an object.")
    if not isinstance(held_out.get("default_threshold"), dict) or not isinstance(
        held_out.get("selected_threshold"), dict
    ):
        raise EvaluationDataError("Held-out threshold entries are incomplete.")
    if not isinstance(importance_data, dict):
        raise EvaluationDataError("Permutation importance must be an object.")

    importance = importance_data.get("results")
    if not isinstance(importance, list) or len(importance) != 4:
        raise EvaluationDataError("Permutation importance must contain four feature results.")
    for row in importance:
        if not isinstance(row, dict) or not isinstance(row.get("feature"), str):
            raise EvaluationDataError("Permutation importance contains an invalid feature.")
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


def build_threshold_comparison(
    results: dict[str, Any],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    comparison = results["held_out_threshold_comparison"]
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
