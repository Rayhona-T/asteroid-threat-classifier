import pandas as pd


def confusion_matrix_frame(confusion_matrix: dict[str, int]) -> pd.DataFrame:
    """Format the saved confusion-matrix counts for a future chart renderer."""
    return pd.DataFrame(
        [
            [
                confusion_matrix["true_negatives"],
                confusion_matrix["false_positives"],
            ],
            [
                confusion_matrix["false_negatives"],
                confusion_matrix["true_positives"],
            ],
        ],
        index=["Actual non-PHA", "Actual PHA"],
        columns=["Predicted non-PHA", "Predicted PHA"],
    )
