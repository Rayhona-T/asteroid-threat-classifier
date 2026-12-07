from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import DATASET_PATH


class DataLoadError(ValueError):
    """Raised when the static asteroid dataset cannot be loaded or validated."""


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_text: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    del modified_ns, file_size
    try:
        return pd.read_csv(path_text)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DataLoadError(f"Unable to read asteroid dataset: {exc}") from exc


def load_dataset(
    path: Path = DATASET_PATH,
    *,
    feature_columns: list[str],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    resolved_path = path.resolve()
    try:
        file_stat = resolved_path.stat()
    except OSError as exc:
        raise DataLoadError(f"Asteroid dataset is unavailable: {resolved_path}") from exc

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
    target_column = metadata["target"]
    required_columns = {
        *feature_columns,
        target_column,
        "asteroid_id",
        "close_approach_date",
    }
    missing_columns = sorted(required_columns.difference(dataset.columns))
    if missing_columns:
        raise DataLoadError(f"Dataset is missing required columns: {missing_columns}")
    if dataset.empty:
        raise DataLoadError("Asteroid dataset contains no observations.")

    target = pd.to_numeric(dataset[target_column], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise DataLoadError("PHA target values must be non-null binary labels 0 or 1.")

    if dataset["asteroid_id"].isna().any():
        raise DataLoadError("Asteroid IDs must not be missing.")

    dates = pd.to_datetime(dataset["close_approach_date"], errors="coerce")
    if dates.isna().any():
        raise DataLoadError("Dataset contains invalid close-approach dates.")

    expected = metadata["dataset"]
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
