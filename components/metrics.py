from collections.abc import Mapping

import streamlit as st


def render_metrics(values: Mapping[str, str]) -> None:
    if not values:
        return
    columns = st.columns(len(values))
    for column, (label, value) in zip(columns, values.items()):
        column.metric(label, value)
