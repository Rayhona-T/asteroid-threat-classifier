import streamlit as st

from streamlit_asteroid_scene import streamlit_asteroid_scene

st.set_page_config(page_title="Asteroid scene component")
st.title("Asteroid observation chamber")
streamlit_asteroid_scene(key="example-asteroid-scene")
st.caption(
    "Procedural illustration only; it does not depict a real asteroid "
    "or measured trajectory."
)
