from functools import cache

import streamlit as st


@cache
def _asteroid_scene_component():
    return st.components.v2.component(
        "streamlit-asteroid-scene.streamlit_asteroid_scene",
        js="index-*.js",
        css="index-*.css",
        html="""
            <div class="asteroid-scene" aria-hidden="true">
                <div class="scene-fallback" hidden>
                    <span class="fallback-earth"></span>
                    <span class="fallback-asteroid"></span>
                </div>
            </div>
        """,
    )


def streamlit_asteroid_scene(*, key: str, height: int = 440) -> None:
    """Render the decorative, procedurally generated asteroid scene."""
    _asteroid_scene_component()(key=key, width="stretch", height=height)
