import logging

import pandas as pd
import streamlit as st
from streamlit_asteroid_scene import streamlit_asteroid_scene

from components.notices import (
    render_model_score_notice,
    render_scientific_disclaimer,
    render_startup_error,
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


def _reset_simulator() -> None:
    st.session_state[EXAMPLE_KEY] = default_example_label
    for feature in feature_columns:
        st.session_state[_input_key(feature)] = float(default_row[feature])


input_values = {
    feature: float(st.session_state[_input_key(feature)])
    for feature in feature_columns
}
visualization_parameters = map_visualization_parameters(
    input_values,
    feature_bounds,
)

st.subheader("Live asteroid visualization")
streamlit_asteroid_scene(
    key="threat-simulator-asteroid-scene",
    height=560,
    visualization_parameters=visualization_parameters,
    readout_values={
        "diameter": f"{input_values['estimated_diameter_min']:.6f} km",
        "velocity": f"{input_values['relative_velocity']:.4f} km/s",
        "magnitude": f"{input_values['absolute_magnitude']:.2f} mag",
        "distance": f"{input_values['miss_distance']:.2f} km",
    },
)
st.caption(
    "Diameter changes apparent size; velocity changes gentle drift and trail "
    "intensity; lower absolute magnitude increases apparent brightness; greater "
    "miss distance increases visual separation. These are conceptual visual "
    "mappings, not a physical orbit simulation or collision prediction."
)

prediction = None
prediction_error = None
try:
    validate_simulator_inputs(input_values, feature_bounds)
    prediction = predict_pha(
        model,
        input_values,
        feature_columns,
        metadata["classification_threshold"],
    )
except (SimulatorInputError, ModelLoadError, ValueError) as exc:
    LOGGER.exception("Threat Simulator could not update the live classification.")
    prediction_error = str(exc)

prediction_column, input_column = st.columns(2, gap="large")

with prediction_column:
    with st.container(border=True):
        st.subheader("Current prediction")
        if prediction_error is not None:
            st.error(
                f"The current values could not be classified: {prediction_error}",
                icon=":material/error:",
            )
        elif prediction is not None:
            classification = "PHA" if prediction.is_pha else "Non-PHA"
            st.markdown(f"## {classification}")
            score_column, threshold_column = st.columns(2)
            score_column.metric(
                PHA_SCORE_LABEL,
                f"{prediction.positive_score:.1%}",
            )
            threshold_column.metric(
                "Saved classification threshold",
                f"{prediction.threshold:.1%}",
            )
            if prediction.is_pha:
                st.success(
                    f"The model output ({prediction.positive_score:.1%}) meets or "
                    f"exceeds the saved threshold ({prediction.threshold:.1%}), "
                    "so the classifier assigns the PHA label."
                )
            else:
                st.info(
                    f"The model output ({prediction.positive_score:.1%}) is below "
                    f"the saved threshold ({prediction.threshold:.1%}), so the "
                    "classifier assigns the Non-PHA label."
                )
            render_model_score_notice()

with input_column:
    with st.container(border=True):
        st.subheader("Asteroid inputs")
        st.caption(
            "Adjust a slider to update the scene and classifier immediately. "
            "Ranges show the observed minimum and maximum in the supplied dataset."
        )
        for feature in feature_columns:
            presentation = FEATURE_PRESENTATION[feature]
            minimum, maximum = feature_bounds[feature]
            st.slider(
                FEATURE_DESCRIPTIONS[feature]["label"],
                min_value=float(minimum),
                max_value=float(maximum),
                step=float(presentation["step"]),
                format=presentation["format"],
                key=_input_key(feature),
                help=FEATURE_DESCRIPTIONS[feature]["meaning"],
            )

        st.divider()
        st.markdown("**Load a dataset observation**")
        st.selectbox(
            "Example observation",
            options=list(examples),
            key=EXAMPLE_KEY,
            help="Loads the selected observation's feature values; its stored label is not used as the model result.",
        )
        example_column, reset_column = st.columns(2, vertical_alignment="bottom")
        with example_column:
            st.button(
                "Load example",
                key="threat_simulator_load_example",
                on_click=_load_selected_example,
                icon=":material/download:",
                width="stretch",
            )
        with reset_column:
            st.button(
                "Reset to defaults",
                key="threat_simulator_reset",
                on_click=_reset_simulator,
                icon=":material/restart_alt:",
                width="stretch",
            )

render_scientific_disclaimer()
