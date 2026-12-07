import streamlit as st

from components.notices import render_scientific_disclaimer
from src.scientific_copy import ABOUT_METHODOLOGY

st.caption("Project purpose and scientific scope.")
st.write(ABOUT_METHODOLOGY)
render_scientific_disclaimer()
