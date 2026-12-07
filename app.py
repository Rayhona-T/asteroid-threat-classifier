import logging

import streamlit as st

from components.metrics import render_metrics
from components.notices import render_startup_error, render_scientific_disclaimer
from components.theme import apply_theme
from src.calculations import summarize_dataset
from src.config import (
    EVALUATION_RESULTS_PATH,
    MODEL_PATH,
)
from src.data_loader import DataLoadError, load_dataset
from src.evaluation_data import EvaluationDataError, load_evaluation_results
from src.metadata import (
    MetadataError,
    load_feature_columns,
    load_metadata,
)
from src.model_service import ModelLoadError, load_model
from src.scientific_copy import APPLICATION_TITLE

LOGGER = logging.getLogger(__name__)


def render_mission_control() -> None:
    st.caption("Local research interface for the supplied asteroid observation dataset.")
    render_scientific_disclaimer()

    summary = summarize_dataset(
        dataset,
        target_column=metadata["target"],
        asteroid_id_column="asteroid_id",
        date_column="close_approach_date",
    )
    render_metrics(
        {
            "Observations": f"{summary.observations:,}",
            "Unique asteroids": f"{summary.unique_asteroids:,}",
        }
    )
    st.info("Project assets passed startup validation.")


st.set_page_config(page_title=APPLICATION_TITLE, page_icon=":material/public:")
apply_theme()

try:
    feature_columns = load_feature_columns()
    metadata = load_metadata(feature_columns)
    dataset = load_dataset(
        feature_columns=feature_columns,
        metadata=metadata,
    )
    load_model(MODEL_PATH)
    load_evaluation_results(EVALUATION_RESULTS_PATH)
except (DataLoadError, EvaluationDataError, MetadataError, ModelLoadError) as exc:
    LOGGER.exception("Application startup validation failed.")
    render_startup_error(str(exc))
    st.stop()

page = st.navigation(
    [
        st.Page(
            render_mission_control,
            title="Mission Control",
            icon=":material/public:",
            help="A concise overview of the dataset and validated project assets.",
            url_path="mission-control",
        ),
        st.Page(
            "pages/1_Threat_Simulator.py",
            title="Threat Simulator",
            icon=":material/science:",
            help="Explore the model-input section. Prediction controls are planned for a later cycle.",
        ),
        st.Page(
            "pages/2_Model_Observatory.py",
            title="Model Observatory",
            icon=":material/monitoring:",
            help="Review the section reserved for verified model evaluation results.",
        ),
        st.Page(
            "pages/3_About_the_Mission.py",
            title="About the Mission",
            icon=":material/info:",
            help="Read the project context, scientific scope, and limitations.",
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
