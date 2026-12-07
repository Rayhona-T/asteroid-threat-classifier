import unittest

from src.config import DATASET_PATH
from src.data_loader import load_dataset
from src.input_validation import (
    SimulatorInputError,
    derive_feature_bounds,
    validate_simulator_inputs,
)
from src.metadata import load_feature_columns, load_metadata


class SimulatorInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.feature_columns = load_feature_columns()
        cls.metadata = load_metadata(cls.feature_columns)
        cls.dataset = load_dataset(
            DATASET_PATH,
            feature_columns=cls.feature_columns,
            metadata=cls.metadata,
        )
        cls.bounds = derive_feature_bounds(cls.dataset, cls.feature_columns)

    def test_dataset_bounds_match_observed_feature_extremes(self) -> None:
        for feature in self.feature_columns:
            values = self.dataset[feature]
            self.assertEqual(
                self.bounds[feature],
                (float(values.min()), float(values.max())),
            )

    def test_valid_real_observation_is_accepted(self) -> None:
        row = self.dataset.iloc[0]
        values = {feature: float(row[feature]) for feature in self.feature_columns}
        validate_simulator_inputs(values, self.bounds)

    def test_out_of_range_value_is_rejected(self) -> None:
        row = self.dataset.iloc[0]
        values = {feature: float(row[feature]) for feature in self.feature_columns}
        values["absolute_magnitude"] = self.bounds["absolute_magnitude"][1] + 0.01

        with self.assertRaisesRegex(SimulatorInputError, "observed dataset range"):
            validate_simulator_inputs(values, self.bounds)

    def test_missing_and_non_finite_values_are_rejected(self) -> None:
        row = self.dataset.iloc[0]
        values = {feature: float(row[feature]) for feature in self.feature_columns}
        values.pop("miss_distance")
        with self.assertRaisesRegex(SimulatorInputError, "feature mismatch"):
            validate_simulator_inputs(values, self.bounds)

        values["miss_distance"] = float("nan")
        with self.assertRaisesRegex(SimulatorInputError, "must be finite"):
            validate_simulator_inputs(values, self.bounds)


if __name__ == "__main__":
    unittest.main()
