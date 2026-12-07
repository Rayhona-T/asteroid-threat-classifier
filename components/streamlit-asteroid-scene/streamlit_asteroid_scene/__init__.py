from collections.abc import Mapping
from functools import cache

import streamlit as st


@cache
def _asteroid_scene_component():
    return st.components.v2.component(
        "streamlit-asteroid-scene.streamlit_asteroid_scene",
        js="index-*.js",
        css="index-*.css",
        html="""
            <div class="asteroid-scene-shell">
                <div class="asteroid-scene" data-testid="asteroid-scene" aria-hidden="true">
                    <div class="scene-fallback" hidden>
                        <span class="fallback-earth"></span>
                        <span class="fallback-asteroid"></span>
                    </div>
                </div>
                <div
                    class="scene-readout"
                    data-testid="scene-readout"
                    role="group"
                    aria-label="Current asteroid visualization parameters"
                    hidden
                >
                    <div class="scene-readout-item">
                        <span>Diameter</span>
                        <strong data-readout="diameter"></strong>
                    </div>
                    <div class="scene-readout-item">
                        <span>Relative velocity</span>
                        <strong data-readout="velocity"></strong>
                    </div>
                    <div class="scene-readout-item">
                        <span>Absolute magnitude</span>
                        <strong data-readout="magnitude"></strong>
                    </div>
                    <div class="scene-readout-item">
                        <span>Miss distance</span>
                        <strong data-readout="distance"></strong>
                    </div>
                </div>
            </div>
        """,
    )


def streamlit_asteroid_scene(
    *,
    key: str,
    height: int = 440,
    visualization_parameters: Mapping[str, float] | None = None,
    readout_values: Mapping[str, str] | None = None,
) -> None:
    """Render the decorative, procedurally generated asteroid scene."""
    data: dict[str, object] = {"component_height": height}
    if visualization_parameters is not None:
        data["visualization_parameters"] = dict(visualization_parameters)
    if readout_values is not None:
        data["readout_values"] = dict(readout_values)
    _asteroid_scene_component()(
        key=key,
        data=data,
        width="stretch",
        height=height,
    )
