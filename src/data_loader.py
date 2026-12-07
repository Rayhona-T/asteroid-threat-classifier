from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.config import DATASET_PATH, resolve_project_path


class DataLoadError(ValueError):
    """Raised when the static asteroid dataset cannot be loaded or validated."""


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_text: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    del modified_ns, file_size
    try:
        return pd.read_csv(path_text)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataLoadError(
            f"Asteroid CSV at {path_text} is empty or malformed. "
            f"Check that it has a header and consistent CSV rows: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise DataLoadError(
            f"Asteroid CSV at {path_text} is not valid UTF-8. "
            f"Save the static dataset as UTF-8 CSV and try again: {exc}"
        ) from exc
    except OSError as exc:
        raise DataLoadError(
            f"Unable to read asteroid CSV at {path_text}. "
            f"Check that the file exists and is readable: {exc}"
        ) from exc


def load_dataset(
    path: Path = DATASET_PATH,
    *,
    feature_columns: list[str],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    resolved_path = resolve_project_path(path)
    try:
        file_stat = resolved_path.stat()
    except OSError as exc:
        raise DataLoadError(
            f"Asteroid dataset is unavailable at {resolved_path}. "
            "Restore the configured static CSV and try again."
        ) from exc

    dataset = _read_csv_cached(
        str(resolved_path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )
    validate_dataset(dataset, feature_columns, metadata)
    return dataset


def validate_dataset(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    metadata: dict[str, Any],
) -> None:
    if not dataset.columns.is_unique:
        raise DataLoadError("Asteroid dataset contains duplicate column names.")
    if dataset.empty:
        raise DataLoadError("Asteroid dataset contains no observations.")
    if not feature_columns:
        raise DataLoadError("Model feature configuration contains no feature columns.")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("target"), str):
        raise DataLoadError("Model metadata does not define a valid target column.")

    target_column = metadata["target"]
    required_columns = {
        *feature_columns,
        target_column,
        "asteroid_id",
        "close_approach_date",
    }
    missing_columns = sorted(required_columns.difference(dataset.columns))
    if missing_columns:
        raise DataLoadError(
            f"Dataset is missing required columns: {missing_columns}. "
            "Check the CSV header against the saved feature configuration and metadata."
        )

    numeric_columns = [*feature_columns, target_column]
    for column in numeric_columns:
        values = dataset[column]
        if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype):
            raise DataLoadError(
                f"Dataset column {column!r} must contain numeric values."
            )
        numeric_values = pd.to_numeric(values, errors="coerce")
        if numeric_values.isna().any():
            raise DataLoadError(
                f"Dataset column {column!r} contains missing or invalid numeric values."
            )
        if not np.isfinite(numeric_values.to_numpy(dtype=float)).all():
            raise DataLoadError(
                f"Dataset column {column!r} contains non-finite numeric values."
            )

    target = pd.to_numeric(dataset[target_column], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise DataLoadError("PHA target values must be non-null binary labels 0 or 1.")

    asteroid_ids = dataset["asteroid_id"]
    if (
        asteroid_ids.isna().any()
        or asteroid_ids.astype("string").str.strip().eq("").any()
    ):
        raise DataLoadError("Asteroid IDs must not be missing or blank.")
    if not is_numeric_dtype(asteroid_ids.dtype) or is_bool_dtype(asteroid_ids.dtype):
        raise DataLoadError("Asteroid IDs must contain numeric values.")
    numeric_ids = pd.to_numeric(asteroid_ids).to_numpy(dtype=float)
    if not np.isfinite(numeric_ids).all():
        raise DataLoadError("Asteroid IDs must contain finite numeric values.")

    date_values = dataset["close_approach_date"]
    if is_numeric_dtype(date_values.dtype):
        raise DataLoadError("Close-approach dates must be date strings or datetime values.")
    dates = pd.to_datetime(date_values, errors="coerce")
    if dates.isna().any():
        raise DataLoadError("Dataset contains invalid close-approach dates.")

    expected = metadata.get("dataset")
    expected_summary_fields = {
        "total_observations",
        "unique_asteroids",
        "start_date",
        "end_date",
        "positive_observations",
        "negative_observations",
    }
    if not isinstance(expected, dict) or expected_summary_fields.difference(expected):
        raise DataLoadError("Model metadata is missing the expected dataset summary.")

    actual = {
        "total_observations": len(dataset),
        "unique_asteroids": int(dataset["asteroid_id"].nunique()),
        "start_date": dates.min().strftime("%Y-%m-%d"),
        "end_date": dates.max().strftime("%Y-%m-%d"),
        "positive_observations": int((target == 1).sum()),
        "negative_observations": int((target == 0).sum()),
    }
    mismatches = {
        key: {"metadata": expected[key], "dataset": actual[key]}
        for key in actual
        if expected.get(key) != actual[key]
    }
    if mismatches:
        raise DataLoadError(f"Dataset does not match exported metadata: {mismatches}")
