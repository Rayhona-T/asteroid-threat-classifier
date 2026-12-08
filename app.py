import logging

import streamlit as st
from streamlit_asteroid_scene import streamlit_asteroid_scene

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
    summary = summarize_dataset(
        dataset,
        target_column=metadata["target"],
        asteroid_id_column="asteroid_id",
        date_column="close_approach_date",
    )

    st.subheader("Deep-space observation chamber")
    streamlit_asteroid_scene(key="mission-control-asteroid-scene", height=460)
    st.caption(
        "Procedural, illustrative scene only. It does not show a real asteroid, "
        "measured trajectory, or collision-risk assessment."
    )

    intro, action = st.columns([2, 1], vertical_alignment="center")
    with intro:
        st.markdown(
            "A local research interface for exploring the supplied asteroid "
            "observations and the exported PHA-label classifier."
        )
    with action:
        if st.button(
            "Open Threat Simulator",
            type="primary",
            icon=":material/science:",
            width="stretch",
            help="Enter observed asteroid features and run the saved classifier.",
        ):
            st.switch_page("pages/1_Threat_Simulator.py")

    render_scientific_disclaimer()

    st.subheader("Verified evaluation snapshot")
    st.caption(
        "Held-out test-set metrics from model_metadata.json. "
        "The threshold-dependent metrics use the saved classification threshold."
    )
    test_metrics = metadata["test_metrics"]
    render_metrics(
        {
            "Precision (test)": f"{test_metrics['precision']:.3f}",
            "Recall (test)": f"{test_metrics['recall']:.3f}",
            "F1 score (test)": f"{test_metrics['f1_score']:.3f}",
            "Balanced accuracy (test)": f"{test_metrics['balanced_accuracy']:.3f}",
        }
    )

    random_forest_cv = next(
        model
        for model in evaluation_results["cross_validation_comparison"]["models"]
        if model["name"] == "Random Forest"
    )
    f1_cv = random_forest_cv["metrics"]["f1"]
    st.caption(
        "Training-partition five-fold StratifiedGroupKFold "
        f"Random Forest F1: {f1_cv['mean']:.4f} ± {f1_cv['std']:.4f} "
        "(mean ± standard deviation across folds)."
    )

    st.subheader("Mission status")
    render_metrics(
        {
            "Dataset observations": f"{summary.observations:,}",
            "Unique asteroids": f"{summary.unique_asteroids:,}",
        }
    )
    render_metrics(
        {
            "PHA-labelled observations": f"{summary.pha_observations:,}",
            "Non-PHA-labelled observations": f"{summary.non_pha_observations:,}",
        }
    )
    st.caption(
        f"Static dataset coverage: {summary.start_date} to {summary.end_date} · "
        f"Model: {metadata['model_name']} · "
        f"Saved threshold: {metadata['classification_threshold']:.8f}"
    )
    st.info(
        "The exported model, metadata, feature configuration, evaluation summary, "
        "and dataset passed startup validation. No live NASA service is connected."
    )


st.set_page_config(
    page_title=APPLICATION_TITLE,
    page_icon=":material/public:",
    layout="wide",
)
apply_theme()

try:
    feature_columns = load_feature_columns()
    metadata = load_metadata(feature_columns)
    dataset = load_dataset(
        feature_columns=feature_columns,
        metadata=metadata,
    )
    load_model(MODEL_PATH, feature_columns=feature_columns)
    evaluation_results = load_evaluation_results(EVALUATION_RESULTS_PATH)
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
            help="Classify entered asteroid features using the saved model and threshold.",
            url_path="threat-simulator",
        ),
        st.Page(
            "pages/2_Model_Observatory.py",
            title="Model Observatory",
            icon=":material/monitoring:",
            help="Explore verified test metrics, threshold trade-offs, and feature importance.",
            url_path="model-observatory",
        ),
        st.Page(
            "pages/3_About_the_Mission.py",
            title="About the Mission",
            icon=":material/info:",
            help="Review data provenance, methodology, reproducibility, and limitations.",
            url_path="about-the-mission",
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
