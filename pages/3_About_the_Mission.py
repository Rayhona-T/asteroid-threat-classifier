import logging

import streamlit as st

from components.metrics import render_metrics
from components.notices import (
    render_scientific_disclaimer,
    render_startup_error,
)
from src.config import EVALUATION_RESULTS_PATH
from src.evaluation_data import (
    EvaluationDataError,
    build_threshold_comparison,
    load_evaluation_results,
)
from src.metadata import (
    MetadataError,
    load_feature_columns,
    load_metadata,
)
from src.scientific_copy import (
    ABOUT_DATA_SOURCE,
    ABOUT_GROUPING_EXPLANATION,
    ABOUT_PROJECT_PURPOSE,
    ABOUT_THRESHOLD_EXPLANATION,
    FEATURE_DESCRIPTIONS,
)

LOGGER = logging.getLogger(__name__)

try:
    feature_columns = load_feature_columns()
    metadata = load_metadata(feature_columns)
    evaluation_results = load_evaluation_results(EVALUATION_RESULTS_PATH)
    threshold_comparison = build_threshold_comparison(evaluation_results, metadata)
except (EvaluationDataError, MetadataError) as exc:
    LOGGER.exception("About the Mission startup failed.")
    render_startup_error(str(exc))
    st.stop()

dataset = metadata["dataset"]
validation = metadata["validation"]
default_threshold, saved_threshold = threshold_comparison

render_scientific_disclaimer()

st.caption("Project purpose, data provenance, methodology, and limitations.")

with st.container(border=True):
    st.subheader("Project purpose and scope")
    st.write(ABOUT_PROJECT_PURPOSE)
    st.write(
        "The application classifies the dataset's simplified PHA labels using the "
        "exported model and its saved feature order and threshold. It does not "
        "calculate actual Earth-impact probability."
    )

with st.container(border=True):
    st.subheader("Data source and coverage")
    st.write(ABOUT_DATA_SOURCE)
    st.markdown(
        f"Dataset coverage: **{dataset['start_date']} through {dataset['end_date']}**."
    )
    observation_metric, asteroid_metric = st.columns(2)
    observation_metric.metric("Observations", f"{dataset['total_observations']:,}")
    asteroid_metric.metric("Unique asteroids", f"{dataset['unique_asteroids']:,}")
    st.caption(
        "Multiple close-approach observations can belong to the same asteroid. "
        "The application uses `data/asteroids.csv` as a static local asset."
    )

with st.container(border=True):
    st.subheader("Model inputs")
    for feature in feature_columns:
        description = FEATURE_DESCRIPTIONS[feature]
        st.markdown(
            f"- **{description['label']}** — {description['meaning']}"
        )

with st.container(border=True):
    st.subheader("Model and evaluation design")
    st.markdown(
        f"- **Model:** {metadata['model_name']}.\n"
        f"- **Held-out split:** approximately 80/20 using the first fold of "
        f"{validation['folds']}-fold {validation['strategy']} "
        f"(random state {validation['random_state']}).\n"
        f"- **Group field:** `{validation['group_column']}`; "
        f"{validation['test_observations']:,} held-out observations from "
        f"{validation['test_unique_asteroids']:,} asteroids.\n"
        f"- **Observed group overlap:** {validation['overlapping_asteroid_ids']} "
        "asteroid IDs between training and test partitions.\n"
        "- **Cross-validation:** five-fold StratifiedGroupKFold on the training "
        "partition; results are reported separately from held-out test metrics."
    )
    st.write(ABOUT_GROUPING_EXPLANATION)

with st.container(border=True):
    st.subheader("Classification threshold")
    st.write(ABOUT_THRESHOLD_EXPLANATION)
    threshold_selection = evaluation_results["oof_threshold_selection"]
    st.caption(
        f"Training-partition out-of-fold selection: "
        f"{threshold_selection['selection_rule']} "
        f"Target recall: {threshold_selection['target_recall']:.0%}."
    )
    st.markdown(
        f"The saved threshold is **{saved_threshold['threshold']:.8f}**, compared "
        f"with the default **{default_threshold['threshold']:.2f}**."
    )
    for label, item in (
        ("Default", default_threshold),
        ("Saved", saved_threshold),
    ):
        with st.container(border=True):
            st.markdown(f"**{label} threshold · {item['threshold']:.8f}**")
            render_metrics(
                {
                    "Precision": f"{item['metrics']['precision']:.1%}",
                    "Recall": f"{item['metrics']['recall']:.1%}",
                }
            )
    st.caption(
        "These scores measure agreement with the dataset's PHA labels. They are "
        "not physical collision probabilities."
    )

with st.container(border=True):
    st.subheader("Limitations and intended use")
    st.markdown(
        "\n".join(f"- {limitation}" for limitation in metadata["limitations"])
    )
    st.write(
        "Use this project for education and research exploration only. It is not "
        "a substitute for orbital analysis or an official NASA assessment."
    )

with st.expander("Reproducibility files"):
    st.markdown(
        "- `notebooks/asteroid_training.ipynb` — training and evaluation workflow.\n"
        "- `data/asteroids.csv` — static dataset used by the app.\n"
        "- `artifacts/asteroid_classifier.joblib` — exported fitted pipeline.\n"
        "- `artifacts/feature_columns.json` — required input feature order.\n"
        "- `artifacts/model_metadata.json` — model, dataset, threshold, and test metadata.\n"
        "- `artifacts/evaluation_results.json` — cross-validation, threshold, and "
        "permutation-importance results.\n"
        "- `requirements.txt` — pinned application dependencies."
    )
