import unittest

from src.config import DATASET_PATH
from src.data_loader import load_dataset
from src.metadata import load_feature_columns, load_metadata
from src.visualization_parameters import (
    VisualizationParameterError,
    map_visualization_parameters,
)


class VisualizationParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.feature_columns = load_feature_columns()
        cls.metadata = load_metadata(cls.feature_columns)
        cls.dataset = load_dataset(
            DATASET_PATH,
            feature_columns=cls.feature_columns,
            metadata=cls.metadata,
        )
        cls.bounds = {
            feature: (
                float(cls.dataset[feature].min()),
                float(cls.dataset[feature].max()),
            )
            for feature in cls.feature_columns
        }

    def values_at_bounds(self, *, minimum: bool) -> dict[str, float]:
        bound_index = 0 if minimum else 1
        return {
            feature: self.bounds[feature][bound_index]
            for feature in self.feature_columns
        }

    def test_observed_extremes_map_to_expected_visual_extremes(self) -> None:
        minimum = map_visualization_parameters(
            self.values_at_bounds(minimum=True), self.bounds
        )
        maximum = map_visualization_parameters(
            self.values_at_bounds(minimum=False), self.bounds
        )

        self.assertEqual(minimum["diameter"], 0.0)
        self.assertEqual(maximum["diameter"], 1.0)
        self.assertEqual(minimum["velocity"], 0.0)
        self.assertEqual(maximum["velocity"], 1.0)
        self.assertEqual(minimum["brightness"], 1.0)
        self.assertEqual(maximum["brightness"], 0.0)
        self.assertEqual(minimum["distance"], 0.0)
        self.assertEqual(maximum["distance"], 1.0)

    def test_mappings_are_monotonic_and_independent(self) -> None:
        values = self.values_at_bounds(minimum=True)
        values["absolute_magnitude"] = sum(
            self.bounds["absolute_magnitude"]
        ) / 2
        values["estimated_diameter_min"] = sum(
            self.bounds["estimated_diameter_min"]
        ) / 2
        values["relative_velocity"] = sum(self.bounds["relative_velocity"]) / 2
        values["miss_distance"] = sum(self.bounds["miss_distance"]) / 2
        middle = map_visualization_parameters(values, self.bounds)

        self.assertGreater(middle["diameter"], 0.0)
        self.assertLess(middle["diameter"], 1.0)
        self.assertEqual(middle["velocity"], 0.5)
        self.assertEqual(middle["brightness"], 0.5)
        self.assertGreater(middle["distance"], 0.0)
        self.assertLess(middle["distance"], 1.0)
        self.assertEqual(
            set(middle),
            {"diameter", "velocity", "brightness", "distance"},
        )

    def test_each_feature_changes_only_its_intended_visual_control(self) -> None:
        lower = self.values_at_bounds(minimum=True)
        upper = dict(lower)

        expectations = {
            "estimated_diameter_min": "diameter",
            "relative_velocity": "velocity",
            "absolute_magnitude": "brightness",
            "miss_distance": "distance",
        }
        for feature, visual_control in expectations.items():
            upper[feature] = self.bounds[feature][1]
            lower_parameters = map_visualization_parameters(lower, self.bounds)
            upper_parameters = map_visualization_parameters(upper, self.bounds)
            for key in lower_parameters:
                if key == visual_control:
                    self.assertNotEqual(lower_parameters[key], upper_parameters[key])
                else:
                    self.assertEqual(lower_parameters[key], upper_parameters[key])
            upper[feature] = self.bounds[feature][0]

    def test_invalid_visualization_values_are_rejected(self) -> None:
        values = self.values_at_bounds(minimum=True)
        values["miss_distance"] = float("nan")
        with self.assertRaisesRegex(VisualizationParameterError, "must be finite"):
            map_visualization_parameters(values, self.bounds)

        values = self.values_at_bounds(minimum=True)
        values["relative_velocity"] = self.bounds["relative_velocity"][1] + 1
        with self.assertRaisesRegex(VisualizationParameterError, "observed dataset bounds"):
            map_visualization_parameters(values, self.bounds)

        values = self.values_at_bounds(minimum=True)
        values.pop("estimated_diameter_min")
        with self.assertRaisesRegex(VisualizationParameterError, "Missing"):
            map_visualization_parameters(values, self.bounds)


if __name__ == "__main__":
    unittest.main()
