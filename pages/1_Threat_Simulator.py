import streamlit as st

from components.notices import render_scientific_disclaimer

st.caption("Prediction controls will be implemented in a later project cycle.")
render_scientific_disclaimer()
st.info("This section is reserved for validated model inputs and saved-threshold classification.")
