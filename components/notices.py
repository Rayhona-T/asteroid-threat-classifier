import streamlit as st

from src.scientific_copy import GLOBAL_SCIENTIFIC_DISCLAIMER


def render_scientific_disclaimer() -> None:
    st.info(GLOBAL_SCIENTIFIC_DISCLAIMER, icon=":material/info:")


def render_startup_error(message: str) -> None:
    st.error(
        f"Startup validation failed: {message}",
        title="Application assets could not be loaded",
    )
