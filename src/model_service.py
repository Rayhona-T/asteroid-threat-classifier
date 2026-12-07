from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import MODEL_PATH, resolve_project_path
from src.scientific_copy import NON_PHA_CLASSIFICATION, PHA_CLASSIFICATION


class ModelLoadError(RuntimeError):
    """Raised when the serialized model cannot be loaded or validated."""


@dataclass(frozen=True)
class PredictionResult:
    positive_score: float
    threshold: float
    is_pha: bool
    classification: str


@st.cache_resource(show_spinner="Loading the exported classifier...")
def _load_model_cached(path_text: str, modified_ns: int, file_size: int):
    del modified_ns, file_size
    try:
        model = joblib.load(path_text)
    except (OSError, EOFError, ImportError, AttributeError, ValueError) as exc:
        raise ModelLoadError(f"Unable to deserialize exported classifier: {exc}") from exc

    if not callable(getattr(model, "predict_proba", None)):
        raise ModelLoadError("Exported model does not provide predict_proba().")
    classifier = getattr(model, "named_steps", {}).get("classifier")
    if classifier is None or not hasattr(classifier, "classes_"):
        raise ModelLoadError("Exported pipeline has no fitted classifier class labels.")
    try:
        positive_class_index(classifier.classes_)
    except ValueError as exc:
        raise ModelLoadError(
            f"Exported classifier has invalid class labels: {exc}"
        ) from exc
    return model


def validate_model_feature_configuration(
    model,
    feature_columns: Sequence[str],
) -> None:
    model_feature_names = getattr(model, "feature_names_in_", None)
    if model_feature_names is None:
        raise ModelLoadError(
            "Exported classifier does not expose feature names; "
            "cannot validate its input configuration."
        )

    if list(model_feature_names) != list(feature_columns):
        raise ModelLoadError(
            "Exported classifier feature names do not match "
            "feature_columns.json order."
        )

    model_feature_count = getattr(model, "n_features_in_", None)
    if model_feature_count != len(feature_columns):
        raise ModelLoadError(
            "Exported classifier feature count does not match feature_columns.json."
        )


def load_model(
    path: Path = MODEL_PATH,
    *,
    feature_columns: Sequence[str] | None = None,
):
    resolved_path = resolve_project_path(path)
    try:
        file_stat = resolved_path.stat()
    except OSError as exc:
        raise ModelLoadError(f"Exported classifier is unavailable: {resolved_path}") from exc
    model = _load_model_cached(
        str(resolved_path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )
    if feature_columns is not None:
        validate_model_feature_configuration(model, feature_columns)
    return model


def positive_class_index(
    classes: Sequence[object],
    positive_label: int = 1,
) -> int:
    matches = [
        index
        for index, class_label in enumerate(classes)
        if class_label == positive_label
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one positive class label {positive_label!r}; "
            f"found classes {list(classes)!r}."
        )
    return matches[0]


def positive_class_probability(
    probabilities: Sequence[float],
    classes: Sequence[object],
    positive_label: int = 1,
) -> float:
    probability_values = np.asarray(probabilities, dtype=float)
    if probability_values.ndim != 1 or len(probability_values) != len(classes):
        raise ValueError("Probability values must align with the classifier's class labels.")
    if not np.isfinite(probability_values).all() or (
        (probability_values < 0).any() or (probability_values > 1).any()
    ):
        raise ValueError("Classifier probabilities must be finite values from 0 to 1.")
    return float(probability_values[positive_class_index(classes, positive_label)])


def predict_pha(
    model,
    feature_values: Mapping[str, object],
    feature_columns: list[str],
    threshold: float,
) -> PredictionResult:
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Classification threshold must be a finite number from 0 to 1.")
    if set(feature_values) != set(feature_columns):
        missing = sorted(set(feature_columns).difference(feature_values))
        extra = sorted(set(feature_values).difference(feature_columns))
        raise ValueError(f"Input feature mismatch; missing={missing}, extra={extra}.")

    ordered_values: list[float] = []
    for feature in feature_columns:
        value = feature_values[feature]
        if isinstance(value, bool):
            raise ValueError(f"Feature {feature!r} must be numeric.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {feature!r} must be numeric.") from exc
        if not math.isfinite(numeric_value):
            raise ValueError(f"Feature {feature!r} must be finite.")
        ordered_values.append(numeric_value)

    input_frame = pd.DataFrame([ordered_values], columns=feature_columns)
    try:
        probabilities = model.predict_proba(input_frame)[0]
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ModelLoadError(f"Model inference failed: {exc}") from exc
    classifier = getattr(model, "named_steps", {}).get("classifier")
    if classifier is None or not hasattr(classifier, "classes_"):
        raise ModelLoadError("Loaded pipeline has no classifier class labels.")

    positive_score = positive_class_probability(probabilities, classifier.classes_)
    is_pha = positive_score >= threshold
    return PredictionResult(
        positive_score=positive_score,
        threshold=threshold,
        is_pha=is_pha,
        classification=PHA_CLASSIFICATION if is_pha else NON_PHA_CLASSIFICATION,
    )
