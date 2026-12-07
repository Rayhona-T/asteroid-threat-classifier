import logging

import pandas as pd
import streamlit as st

from components.charts import labeled_confusion_matrix_frame
from components.metrics import render_metrics
from components.notices import render_scientific_disclaimer, render_startup_error
from src.config import EVALUATION_RESULTS_PATH
from src.evaluation_data import (
    CROSS_VALIDATION_METRIC_LABELS,
    EvaluationDataError,
    build_cross_validation_metric_data,
    build_cross_validation_summary,
    build_held_out_test_metrics,
    build_permutation_importance_data,
    build_threshold_comparison,
    load_evaluation_results,
)
from src.metadata import MetadataError, load_feature_columns, load_metadata

LOGGER = logging.getLogger(__name__)

THRESHOLD_METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "balanced_accuracy": "Balanced accuracy",
}

try:
    feature_columns = load_feature_columns()
    metadata = load_metadata(feature_columns)
    evaluation_results = load_evaluation_results(EVALUATION_RESULTS_PATH)
except (EvaluationDataError, MetadataError) as exc:
    LOGGER.exception("Model Observatory startup failed.")
    render_startup_error(str(exc))
    st.stop()

render_scientific_disclaimer()

st.caption(
    "Explore held-out test performance, the saved classification threshold, "
    "and training-partition cross-validation. All scores describe agreement with "
    "the dataset's simplified PHA labels."
)

test_observations = metadata["validation"]["test_observations"]
test_asteroids = metadata["validation"]["test_unique_asteroids"]
saved_threshold = metadata["classification_threshold"]

with st.container(border=True):
    st.subheader("Held-out test performance")
    st.caption(
        f"Independent held-out partition: {test_observations:,} observations from "
        f"{test_asteroids:,} asteroids. Threshold-dependent scores use the saved "
        f"classification threshold ({saved_threshold:.8f})."
    )

    test_metrics = build_held_out_test_metrics(metadata)
    for row_start in range(0, len(test_metrics), 3):
        render_metrics(
            {
                metric["label"]: f"{metric['value']:.1%}"
                for metric in test_metrics[row_start : row_start + 3]
            }
        )

    st.caption(
        "Precision, recall, F1-score, and balanced accuracy use the saved threshold. "
        "ROC-AUC and average precision summarize ranking across thresholds."
    )

with st.container(border=True):
    st.subheader("Classification threshold trade-off")
    comparison = build_threshold_comparison(evaluation_results, metadata)
    default_result, selected_result = comparison
    default_label = f"Default ({default_result['threshold']:.2f})"
    selected_label = f"Saved ({selected_result['threshold']:.4f})"

    st.caption(
        "The selected threshold was chosen using out-of-fold predictions on the "
        "training partition. Both threshold settings below are compared on the "
        f"same {test_observations:,}-observation held-out test partition."
    )

    threshold_rows = []
    for metric_name, label in THRESHOLD_METRIC_LABELS.items():
        default_value = default_result["metrics"][metric_name]
        selected_value = selected_result["metrics"][metric_name]
        threshold_rows.append(
            {
                "Metric": label,
                default_label: default_value,
                selected_label: selected_value,
                "Change": selected_value - default_value,
            }
        )
    threshold_data = pd.DataFrame(threshold_rows)

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "legend": {"bottom": 0},
            "dataset": {"source": threshold_data},
            "xAxis": {"type": "category"},
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": "Score",
                "axisLabel": {"formatter": "percent"},
            },
            "series": [
                {
                    "type": "bar",
                    "name": default_label,
                    "encode": {
                        "x": "Metric",
                        "y": default_label,
                        "tooltip": ["Metric", default_label],
                    },
                },
                {
                    "type": "bar",
                    "name": selected_label,
                    "encode": {
                        "x": "Metric",
                        "y": selected_label,
                        "tooltip": ["Metric", selected_label],
                    },
                },
            ],
        },
        height=330,
        alt=(
            "Held-out threshold comparison: the saved threshold raises recall "
            "and lowers precision relative to the default threshold."
        ),
    )

    display_threshold_data = threshold_data.copy()
    for column in (default_label, selected_label):
        display_threshold_data[column] = display_threshold_data[column].map(
            lambda value: f"{value:.1%}"
        )
    display_threshold_data["Change"] = display_threshold_data["Change"].map(
        lambda value: f"{value:+.1%}"
    )
    st.dataframe(
        display_threshold_data,
        hide_index=True,
        width="stretch",
        alt="Precision, recall, F1-score, and balanced accuracy by threshold.",
    )

    if selected_result["threshold"] < default_result["threshold"]:
        st.info(
            "A lower cutoff labels more cases as PHA: that can catch more of the "
            "dataset's PHA-labeled observations (higher recall), while also producing "
            "more false positives and reducing precision. On this held-out set, "
            f"recall changed from {default_result['metrics']['recall']:.1%} to "
            f"{selected_result['metrics']['recall']:.1%}, while precision changed "
            f"from {default_result['metrics']['precision']:.1%} to "
            f"{selected_result['metrics']['precision']:.1%}."
        )
    else:
        st.info(
            "Changing a classification cutoff changes which dataset labels are "
            "predicted positive. The resulting precision and recall trade-off is "
            "shown above for the held-out test partition."
        )

with st.container(border=True):
    st.subheader("Five-fold cross-validation comparison")
    cross_validation = evaluation_results["cross_validation_comparison"]
    folding = cross_validation["folding"]
    st.caption(
        f"Training partition only · {folding['folds']}-fold "
        f"{folding['strategy']} grouped by {folding['group_column']}. "
        "Values are mean ± standard deviation across folds; they are not held-out "
        "test results."
    )

    selected_metric = st.selectbox(
        "Metric for model comparison",
        options=list(CROSS_VALIDATION_METRIC_LABELS),
        format_func=lambda metric: CROSS_VALIDATION_METRIC_LABELS[metric],
        index=list(CROSS_VALIDATION_METRIC_LABELS).index("f1"),
        help="Choose which training-partition cross-validation mean to compare.",
        key="observatory_cv_metric",
    )
    metric_data = build_cross_validation_metric_data(
        evaluation_results,
        selected_metric,
    )
    metric_label = CROSS_VALIDATION_METRIC_LABELS[selected_metric]

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": metric_data},
            "xAxis": {"type": "category"},
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": "Mean score (0–1)",
            },
            "series": [
                {
                    "type": "bar",
                    "name": metric_label,
                    "encode": {
                        "x": "Model",
                        "y": "Mean",
                        "tooltip": ["Model", "Mean", "Standard deviation"],
                    },
                }
            ],
        },
        height=300,
        alt=(
            f"Training-partition five-fold group-aware cross-validation "
            f"{metric_label.lower()} means for Random Forest, Decision Tree, "
            "and Logistic Regression. Standard deviations are available in the table."
        ),
    )

    st.dataframe(
        build_cross_validation_summary(evaluation_results),
        hide_index=True,
        width="stretch",
        alt=(
            "Mean and standard deviation across five training-partition "
            "StratifiedGroupKFold folds for each model and metric."
        ),
    )

with st.container(border=True):
    st.subheader("Held-out confusion matrix")
    st.caption(
        f"Counts are from the {test_observations:,}-observation held-out test "
        f"partition at the saved threshold ({saved_threshold:.8f}). Rows are "
        "dataset labels; columns are model predictions."
    )

    labeled_matrix = labeled_confusion_matrix_frame(metadata["confusion_matrix"])
    st.dataframe(
        labeled_matrix,
        width="stretch",
        alt=(
            "Held-out confusion counts: true negatives are actual and predicted "
            "Non-PHA, false positives are actual Non-PHA predicted PHA, false "
            "negatives are actual PHA predicted Non-PHA, and true positives are "
            "actual and predicted PHA."
        ),
    )

    st.markdown(
        "- **TN — True negative:** dataset label Non-PHA; predicted Non-PHA.\n"
        "- **FP — False positive:** dataset label Non-PHA; predicted PHA.\n"
        "- **FN — False negative:** dataset label PHA; predicted Non-PHA.\n"
        "- **TP — True positive:** dataset label PHA; predicted PHA."
    )

with st.container(border=True):
    st.subheader("Permutation feature importance")
    importance_data = evaluation_results["permutation_feature_importance"]
    st.caption(
        f"Held-out test data · {importance_data['scoring']} scoring · "
        f"{importance_data['repeats']} repeats · random_state="
        f"{importance_data['random_state']}."
    )
    st.markdown(
        "The bars show how much average precision decreases when a feature's values "
        "are shuffled. The table reports the saved mean decrease and standard "
        "deviation across repeats."
    )

    importance_frame = build_permutation_importance_data(evaluation_results)
    chart_data = importance_frame[
        ["Feature", "Mean average-precision decrease", "Standard deviation"]
    ]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "grid": {"left": "34%", "right": "8%", "top": "8%", "bottom": "12%"},
            "dataset": {"source": chart_data},
            "xAxis": {
                "type": "value",
                "min": 0,
                "name": "Average-precision decrease",
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {
                        "x": "Mean average-precision decrease",
                        "y": "Feature",
                        "tooltip": [
                            "Feature",
                            "Mean average-precision decrease",
                            "Standard deviation",
                        ],
                    },
                }
            ],
        },
        height=320,
        alt=(
            "Horizontal permutation-importance bars for four asteroid features. "
            "Bar length is mean held-out average-precision decrease after shuffling; "
            "the table includes standard deviations across repeats."
        ),
    )
    for row in importance_frame.to_dict("records"):
        st.markdown(f"**{row['Feature']}**")
        st.caption(
            f"{row['Meaning']} Mean average-precision decrease: "
            f"{row['Mean average-precision decrease']:.5f} ± "
            f"{row['Standard deviation']:.5f} standard deviation."
        )
    st.caption(
        "Importance is specific to this fitted model and evaluation score. It does "
        "not establish causation and does not represent physical impact risk."
    )
