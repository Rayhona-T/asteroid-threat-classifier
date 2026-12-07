import logging

import pandas as pd
import streamlit as st
from streamlit_asteroid_scene import streamlit_asteroid_scene

from components.metrics import render_metrics
from components.notices import (
    render_model_score_notice,
    render_result_limitation,
    render_scientific_disclaimer,
    render_startup_error,
    render_threshold_explanation,
)
from src.config import MODEL_PATH
from src.data_loader import DataLoadError, load_dataset
from src.input_validation import (
    SimulatorInputError,
    derive_feature_bounds,
    validate_simulator_inputs,
)
from src.metadata import MetadataError, load_feature_columns, load_metadata
from src.model_service import ModelLoadError, load_model, predict_pha
from src.scientific_copy import FEATURE_DESCRIPTIONS, PHA_SCORE_LABEL
from src.visualization_parameters import map_visualization_parameters

LOGGER = logging.getLogger(__name__)

INPUT_KEY_PREFIX = "threat_simulator_input_"
EXAMPLE_KEY = "threat_simulator_example"
RESULT_KEY = "threat_simulator_result"
ERROR_KEY = "threat_simulator_error"

FEATURE_PRESENTATION = {
    "absolute_magnitude": {
        "step": 0.01,
        "format": "%.2f",
    },
    "estimated_diameter_min": {
        "step": 0.0001,
        "format": "%.6f",
    },
    "relative_velocity": {
        "step": 0.01,
        "format": "%.4f",
    },
    "miss_distance": {
        "step": 1.0,
        "format": "%.2f",
    },
}


def _input_key(feature: str) -> str:
    return f"{INPUT_KEY_PREFIX}{feature}"


try:
    feature_columns = load_feature_columns()
    metadata = load_metadata(feature_columns)
    dataset = load_dataset(
        feature_columns=feature_columns,
        metadata=metadata,
    )
    feature_bounds = derive_feature_bounds(dataset, feature_columns)
    model = load_model(MODEL_PATH, feature_columns=feature_columns)
except (DataLoadError, MetadataError, ModelLoadError, SimulatorInputError) as exc:
    LOGGER.exception("Threat Simulator startup failed.")
    render_startup_error(str(exc))
    st.stop()

unsupported_features = set(feature_columns).difference(FEATURE_PRESENTATION)
if unsupported_features:
    message = f"No simulator input labels are configured for: {sorted(unsupported_features)}."
    LOGGER.error(message)
    render_startup_error(message)
    st.stop()

target_column = metadata["target"]
examples: dict[str, pd.Series] = {}
for target_value, target_label in ((0, "Non-PHA"), (1, "PHA")):
    matching_rows = dataset.loc[dataset[target_column].astype(int) == target_value]
    if matching_rows.empty:
        continue
    row = matching_rows.iloc[0]
    example_label = (
        f"{target_label} example · asteroid {row['asteroid_id']} · "
        f"{row['close_approach_date']}"
    )
    examples[example_label] = row

default_example_label = next(iter(examples))
default_row = dataset.iloc[0]
input_state_missing = any(
    _input_key(feature) not in st.session_state for feature in feature_columns
)
if input_state_missing:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)

for feature in feature_columns:
    state_key = _input_key(feature)
    if state_key not in st.session_state:
        st.session_state[state_key] = float(default_row[feature])
if EXAMPLE_KEY not in st.session_state or st.session_state[EXAMPLE_KEY] not in examples:
    st.session_state[EXAMPLE_KEY] = default_example_label


def _load_selected_example() -> None:
    selected_row = examples[st.session_state[EXAMPLE_KEY]]
    for feature in feature_columns:
        st.session_state[_input_key(feature)] = float(selected_row[feature])
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _reset_simulator() -> None:
    st.session_state[EXAMPLE_KEY] = default_example_label
    for feature in feature_columns:
        st.session_state[_input_key(feature)] = float(default_row[feature])
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


def _clear_classification_result() -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)


input_values = {
    feature: float(st.session_state[_input_key(feature)])
    for feature in feature_columns
}
visualization_parameters = map_visualization_parameters(
    input_values,
    feature_bounds,
)

st.subheader("Classification inputs")
streamlit_asteroid_scene(
    key="threat-simulator-asteroid-scene",
    height=500,
    visualization_parameters=visualization_parameters,
    readout_values={
        "diameter": f"{input_values['estimated_diameter_min']:.6f} km",
        "velocity": f"{input_values['relative_velocity']:.4f} km/s",
        "magnitude": f"{input_values['absolute_magnitude']:.2f} mag",
        "distance": f"{input_values['miss_distance']:.2f} km",
    },
)
st.caption(
    "Diameter changes apparent size; relative velocity changes visual spin and "
    "trail intensity; lower absolute magnitude brightens the neutral rendering "
    "(not temperature or color); greater miss distance increases visual spacing. "
    "These are conceptual mappings, not a physical orbit simulation or collision "
    "probability. PHA classification remains separate and updates only when you "
    "run the classifier."
)
st.caption(
    "Enter four values used by the exported classifier. Input limits are the "
    "observed minimum and maximum for each feature in the supplied dataset."
)
render_scientific_disclaimer()

with st.container(border=True):
    st.markdown("**Load an observation from the dataset**")
    example_column, load_column = st.columns([3, 1], vertical_alignment="bottom")
    with example_column:
        st.selectbox(
            "Real dataset example",
            options=list(examples),
            key=EXAMPLE_KEY,
            help="Examples are actual dataset observations; their stored labels do not set the model result.",
        )
    with load_column:
        st.button(
            "Load example",
            key="threat_simulator_load_example",
            on_click=_load_selected_example,
            icon=":material/download:",
            width="stretch",
        )

for row_start in range(0, len(feature_columns), 2):
    row_features = feature_columns[row_start : row_start + 2]
    input_columns = st.columns(len(row_features))
    for input_column, feature in zip(input_columns, row_features):
        presentation = FEATURE_PRESENTATION[feature]
        minimum, maximum = feature_bounds[feature]
        with input_column:
            st.number_input(
                FEATURE_DESCRIPTIONS[feature]["label"],
                min_value=minimum,
                max_value=maximum,
                step=presentation["step"],
                format=presentation["format"],
                key=_input_key(feature),
                help=FEATURE_DESCRIPTIONS[feature]["meaning"],
                on_change=_clear_classification_result,
            )

submitted = st.button(
    "Run Classification",
    key="threat_simulator_run_classification",
    type="primary",
    icon=":material/play_arrow:",
    width="stretch",
)

st.button(
    "Reset inputs and result",
    key="threat_simulator_reset",
    on_click=_reset_simulator,
    icon=":material/restart_alt:",
)

if submitted:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)
    submitted_values = {
        feature: st.session_state[_input_key(feature)]
        for feature in feature_columns
    }
    try:
        validate_simulator_inputs(submitted_values, feature_bounds)
    except SimulatorInputError as exc:
        st.session_state[ERROR_KEY] = f"Check the simulator inputs: {exc}"
    else:
        try:
            prediction = predict_pha(
                model,
                submitted_values,
                feature_columns,
                metadata["classification_threshold"],
            )
        except ModelLoadError as exc:
            LOGGER.exception("Threat Simulator prediction failed.")
            st.session_state[ERROR_KEY] = (
                f"The saved classifier could not complete this prediction: {exc}"
            )
        except ValueError as exc:
            LOGGER.exception("Threat Simulator rejected a prediction result.")
            st.session_state[ERROR_KEY] = (
                f"The classifier could not produce a valid result for these inputs: {exc}"
            )
        else:
            st.session_state[RESULT_KEY] = {
                "classification": prediction.classification,
                "is_pha": prediction.is_pha,
                "positive_score": prediction.positive_score,
                "threshold": prediction.threshold,
                "inputs": submitted_values,
            }

if st.session_state.get(ERROR_KEY):
    st.error(st.session_state[ERROR_KEY], icon=":material/error:")

result = st.session_state.get(RESULT_KEY)
if result:
    st.divider()
    st.subheader("Classification result")
    st.markdown(f"### {result['classification']}")
    render_metrics(
        {
            PHA_SCORE_LABEL: f"{result['positive_score']:.1%}",
            "Saved classification threshold": f"{result['threshold']:.1%}",
        }
    )
    render_model_score_notice()
    render_threshold_explanation()
    with st.expander("Feature values used for this result"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Feature": feature,
                        "Submitted value": result["inputs"][feature],
                    }
                    for feature in feature_columns
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    render_result_limitation(result["is_pha"])
