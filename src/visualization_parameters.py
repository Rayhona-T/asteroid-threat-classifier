import math
from collections.abc import Mapping


class VisualizationParameterError(ValueError):
    """Raised when simulator values cannot be mapped to valid scene controls."""


def _normalized_value(
    feature: str,
    feature_values: Mapping[str, object],
    feature_bounds: Mapping[str, tuple[float, float]],
) -> float:
    if feature not in feature_values or feature not in feature_bounds:
        raise VisualizationParameterError(
            f"Missing visualization input or observed bounds for {feature!r}."
        )

    raw_value = feature_values[feature]
    if isinstance(raw_value, bool):
        raise VisualizationParameterError(f"Feature {feature!r} must be numeric.")
    try:
        value = float(raw_value)
        raw_minimum, raw_maximum = feature_bounds[feature]
        minimum = float(raw_minimum)
        maximum = float(raw_maximum)
    except (TypeError, ValueError) as exc:
        raise VisualizationParameterError(
            f"Feature {feature!r} and its bounds must be numeric."
        ) from exc

    if not math.isfinite(value) or not math.isfinite(minimum) or not math.isfinite(maximum):
        raise VisualizationParameterError(
            f"Feature {feature!r} and its bounds must be finite."
        )
    if minimum > maximum or value < minimum or value > maximum:
        raise VisualizationParameterError(
            f"Feature {feature!r} must be within its observed dataset bounds."
        )
    if minimum == maximum:
        return 0.5
    return (value - minimum) / (maximum - minimum)


def _log_normalized_value(
    feature: str,
    feature_values: Mapping[str, object],
    feature_bounds: Mapping[str, tuple[float, float]],
) -> float:
    normalized_linear = _normalized_value(feature, feature_values, feature_bounds)
    minimum, maximum = (float(bound) for bound in feature_bounds[feature])
    value = float(feature_values[feature])
    if minimum <= 0 or value <= 0:
        raise VisualizationParameterError(
            f"Feature {feature!r} must be positive for logarithmic visualization mapping."
        )
    if minimum == maximum:
        return 0.5
    if normalized_linear == 0.0:
        return 0.0
    if normalized_linear == 1.0:
        return 1.0
    return math.log(value / minimum) / math.log(maximum / minimum)


def map_visualization_parameters(
    feature_values: Mapping[str, object],
    feature_bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Map model features to dimensionless visual controls, never model inputs."""
    magnitude = _normalized_value(
        "absolute_magnitude", feature_values, feature_bounds
    )
    return {
        "diameter": _log_normalized_value(
            "estimated_diameter_min", feature_values, feature_bounds
        ),
        "velocity": _normalized_value(
            "relative_velocity", feature_values, feature_bounds
        ),
        "brightness": 1.0 - magnitude,
        "distance": _log_normalized_value(
            "miss_distance", feature_values, feature_bounds
        ),
    }
