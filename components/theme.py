import logging

import streamlit as st

from src.config import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)
STYLESHEET_PATH = PROJECT_ROOT / "assets" / "styles.css"

_DECORATION_MARKUP = """
<div class="atc-celestial-layer" aria-hidden="true">
  <div class="atc-nebula"></div>
  <div class="atc-star-field"></div>
  <div class="atc-orbit atc-orbit--one">
    <span class="atc-asteroid"></span>
  </div>
  <div class="atc-orbit atc-orbit--two">
    <span class="atc-asteroid"></span>
  </div>
  <span class="atc-asteroid atc-asteroid--drifter"></span>
</div>
"""


def apply_theme() -> None:
    """Inject the local stylesheet and non-interactive celestial decoration."""
    try:
        stylesheet = STYLESHEET_PATH.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        LOGGER.exception("Unable to read the application stylesheet at %s.", STYLESHEET_PATH)
        st.warning(
            "The application stylesheet could not be loaded. "
            "The app will continue with Streamlit's configured theme."
        )
        return

    st.html(
        f"<style>{stylesheet}</style>{_DECORATION_MARKUP}",
        unsafe_allow_javascript=False,
    )
