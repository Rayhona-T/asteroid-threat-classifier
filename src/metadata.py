import json
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import FEATURE_COLUMNS_PATH, METADATA_PATH, resolve_project_path


class MetadataError(ValueError):
    """Raised when exported metadata or feature configuration is invalid."""


@st.cache_data(show_spinner=False)
def _read_json_cached(path_text: str, modified_ns: int, file_size: int) -> Any:
    del modified_ns, file_size
    try:
        with Path(path_text).open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise MetadataError(f"Unable to read JSON file {path_text}: {exc}") from exc


def _read_json(path: Path) -> Any:
    resolved_path = resolve_project_path(path)
    try:
        file_stat = resolved_path.stat()
    except OSError as exc:
        raise MetadataError(f"Required JSON file is unavailable: {resolved_path}") from exc
    return _read_json_cached(
        str(resolved_path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )


def load_feature_columns(path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    columns = _read_json(path)
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(column, str) or not column for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise MetadataError("Feature configuration must be a non-empty list of unique names.")
    return columns


def load_metadata(
    feature_columns: list[str],
    path: Path = METADATA_PATH,
) -> dict[str, Any]:
    metadata = _read_json(path)
    validate_metadata(metadata, feature_columns)
    return metadata


def validate_metadata(metadata: Any, feature_columns: list[str]) -> None:
    if not isinstance(metadata, dict):
        raise MetadataError("Model metadata must be a JSON object.")

    required = {
        "project_name",
        "model_name",
        "target",
        "features",
        "classification_threshold",
        "dataset",
        "validation",
        "test_metrics",
        "confusion_matrix",
        "software",
        "limitations",
    }
    missing = required.difference(metadata)
    if missing:
        raise MetadataError(f"Model metadata is missing required keys: {sorted(missing)}")
    if metadata["features"] != feature_columns:
        raise MetadataError("Metadata features do not match feature_columns.json order.")
    if not isinstance(metadata["target"], str) or not metadata["target"]:
        raise MetadataError("Metadata target must be a non-empty string.")

    dataset = metadata["dataset"]
    dataset_fields = {
        "total_observations",
        "unique_asteroids",
        "start_date",
        "end_date",
        "positive_observations",
        "negative_observations",
    }
    if not isinstance(dataset, dict) or dataset_fields.difference(dataset):
        raise MetadataError("Dataset metadata is incomplete.")
    if not isinstance(metadata["validation"], dict):
        raise MetadataError("Validation metadata must be an object.")
    if not isinstance(metadata["confusion_matrix"], dict):
        raise MetadataError("Confusion matrix metadata must be an object.")
    confusion_matrix = metadata["confusion_matrix"]
    confusion_matrix_fields = {
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    }
    if confusion_matrix_fields.difference(confusion_matrix):
        raise MetadataError("Confusion matrix metadata is incomplete.")
    for field in confusion_matrix_fields:
        value = confusion_matrix[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise MetadataError(
                f"Confusion matrix count {field!r} must be a non-negative integer."
            )
    test_observations = metadata["validation"].get("test_observations")
    if (
        isinstance(test_observations, bool)
        or not isinstance(test_observations, int)
        or test_observations < 1
    ):
        raise MetadataError(
            "Validation metadata must include a positive test observation count."
        )
    if sum(confusion_matrix[field] for field in confusion_matrix_fields) != test_observations:
        raise MetadataError(
            "Confusion matrix counts do not sum to held-out test observations."
        )
    if not isinstance(metadata["software"], dict):
        raise MetadataError("Software metadata must be an object.")
    if not isinstance(metadata["limitations"], list) or any(
        not isinstance(item, str) for item in metadata["limitations"]
    ):
        raise MetadataError("Metadata limitations must be a list of strings.")

    threshold = metadata["classification_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise MetadataError("Classification threshold must be a finite number from 0 to 1.")

    metrics = metadata["test_metrics"]
    expected_metrics = {
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "average_precision",
        "roc_auc",
    }
    if not isinstance(metrics, dict) or expected_metrics.difference(metrics):
        raise MetadataError("Test metrics are incomplete.")
    for metric_name in expected_metrics:
        value = metrics[metric_name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise MetadataError(f"Test metric {metric_name!r} must be between 0 and 1.")
