import streamlit as st

from src.scientific_copy import (
    CLASSIFICATION_THRESHOLD_EXPLANATION,
    GLOBAL_SCIENTIFIC_DISCLAIMER,
    MODEL_SCORE_EXPLANATION,
    NON_PHA_RESULT_LIMITATION,
    PHA_RESULT_LIMITATION,
)


def render_scientific_disclaimer() -> None:
    st.info(GLOBAL_SCIENTIFIC_DISCLAIMER, icon=":material/info:")


def render_model_score_notice() -> None:
    st.caption(MODEL_SCORE_EXPLANATION)


def render_threshold_explanation() -> None:
    st.caption(CLASSIFICATION_THRESHOLD_EXPLANATION)


def render_result_limitation(is_pha: bool) -> None:
    message = PHA_RESULT_LIMITATION if is_pha else NON_PHA_RESULT_LIMITATION
    st.info(message, icon=":material/info:")


def render_startup_error(message: str) -> None:
    st.error(
        f"Startup validation failed: {message}",
        title="Application assets could not be loaded",
    )
