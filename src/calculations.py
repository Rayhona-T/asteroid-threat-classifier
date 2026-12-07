from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    observations: int
    unique_asteroids: int
    pha_observations: int
    non_pha_observations: int
    start_date: str
    end_date: str


def summarize_dataset(
    dataset: pd.DataFrame,
    *,
    target_column: str,
    asteroid_id_column: str,
    date_column: str,
) -> DatasetSummary:
    target = pd.to_numeric(dataset[target_column], errors="raise")
    dates = pd.to_datetime(dataset[date_column], errors="raise")
    return DatasetSummary(
        observations=len(dataset),
        unique_asteroids=int(dataset[asteroid_id_column].nunique()),
        pha_observations=int((target == 1).sum()),
        non_pha_observations=int((target == 0).sum()),
        start_date=dates.min().strftime("%Y-%m-%d"),
        end_date=dates.max().strftime("%Y-%m-%d"),
    )
