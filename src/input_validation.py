import math
from collections.abc import Mapping, Sequence

import pandas as pd


class SimulatorInputError(ValueError):
    """Raised when simulator input values are invalid or outside observed data bounds."""


def derive_feature_bounds(
    dataset: pd.DataFrame,
    feature_columns: Sequence[str],
) -> dict[str, tuple[float, float]]:
    if dataset.empty:
        raise SimulatorInputError("Cannot derive input bounds from an empty dataset.")

    missing_columns = sorted(set(feature_columns).difference(dataset.columns))
    if missing_columns:
        raise SimulatorInputError(
            f"Dataset is missing model features required for input bounds: {missing_columns}."
        )

    bounds: dict[str, tuple[float, float]] = {}
    for feature in feature_columns:
        values = pd.to_numeric(dataset[feature], errors="coerce")
        if values.empty or values.isna().any():
            raise SimulatorInputError(
                f"Dataset feature {feature!r} contains missing or non-numeric values."
            )

        minimum = float(values.min())
        maximum = float(values.max())
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise SimulatorInputError(
                f"Dataset feature {feature!r} contains non-finite values."
            )
        bounds[feature] = (minimum, maximum)

    return bounds


def validate_simulator_inputs(
    feature_values: Mapping[str, object],
    feature_bounds: Mapping[str, tuple[float, float]],
) -> None:
    missing = sorted(set(feature_bounds).difference(feature_values))
    extra = sorted(set(feature_values).difference(feature_bounds))
    if missing or extra:
        raise SimulatorInputError(
            f"Input feature mismatch; missing={missing}, extra={extra}."
        )

    for feature, raw_value in feature_values.items():
        if isinstance(raw_value, bool):
            raise SimulatorInputError(f"Feature {feature!r} must be numeric.")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise SimulatorInputError(
                f"Feature {feature!r} must be numeric."
            ) from exc
        if not math.isfinite(value):
            raise SimulatorInputError(f"Feature {feature!r} must be finite.")

        minimum, maximum = feature_bounds[feature]
        if value < minimum or value > maximum:
            raise SimulatorInputError(
                f"Feature {feature!r} must be between {minimum:g} and {maximum:g}, "
                "the observed dataset range."
            )
