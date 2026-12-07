import copy
import os
import tempfile
import unittest
from pathlib import Path
import warnings

from src.config import (
    DATASET_PATH,
    PROJECT_ROOT,
    resolve_project_path,
)
from src.data_loader import DataLoadError, load_dataset, validate_dataset
from src.metadata import load_feature_columns, load_metadata
from src.model_service import load_model


class StaticDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.feature_columns = load_feature_columns()
        cls.metadata = load_metadata(cls.feature_columns)
        cls.dataset = load_dataset(
            DATASET_PATH,
            feature_columns=cls.feature_columns,
            metadata=cls.metadata,
        )

    def test_static_dataset_loads_successfully(self) -> None:
        self.assertEqual(
            len(self.dataset),
            self.metadata["dataset"]["total_observations"],
        )
        self.assertTrue(DATASET_PATH.is_absolute())
        self.assertEqual(DATASET_PATH, PROJECT_ROOT / "data" / "asteroids.csv")

    def test_relative_paths_resolve_from_project_root(self) -> None:
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                self.assertEqual(
                    resolve_project_path(Path("data/asteroids.csv")),
                    DATASET_PATH,
                )
                dataset = load_dataset(
                    Path("data/asteroids.csv"),
                    feature_columns=self.feature_columns,
                    metadata=self.metadata,
                )
                relative_features = load_feature_columns(
                    Path("artifacts/feature_columns.json")
                )
                relative_metadata = load_metadata(
                    relative_features,
                    Path("artifacts/model_metadata.json"),
                )
                model = load_model(
                    Path("artifacts/asteroid_classifier.joblib"),
                    feature_columns=relative_features,
                )
            finally:
                os.chdir(original_directory)

        self.assertEqual(len(dataset), self.metadata["dataset"]["total_observations"])
        self.assertEqual(relative_metadata["features"], self.feature_columns)
        self.assertEqual(list(model.feature_names_in_), self.feature_columns)

    def test_missing_dataset_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.csv"
            with self.assertRaisesRegex(DataLoadError, "Restore the configured static CSV"):
                load_dataset(
                    missing_path,
                    feature_columns=self.feature_columns,
                    metadata=self.metadata,
                )

    def test_empty_and_malformed_csvs_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            cases = {
                "empty.csv": "",
                "malformed.csv": 'first,second\n1,2\n3,"unterminated\n',
            }
            for filename, contents in cases.items():
                with self.subTest(filename=filename):
                    csv_path = Path(temporary_directory) / filename
                    csv_path.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(DataLoadError, "empty or malformed"):
                        load_dataset(
                            csv_path,
                            feature_columns=self.feature_columns,
                            metadata=self.metadata,
                        )

    def test_required_columns_are_validated(self) -> None:
        incomplete = self.dataset.drop(columns=[self.feature_columns[0]])
        with self.assertRaisesRegex(DataLoadError, "missing required columns"):
            validate_dataset(incomplete, self.feature_columns, self.metadata)

    def test_feature_types_and_finite_values_are_validated(self) -> None:
        non_numeric = self.dataset.copy()
        non_numeric["absolute_magnitude"] = non_numeric[
            "absolute_magnitude"
        ].astype(object)
        non_numeric.loc[non_numeric.index[0], "absolute_magnitude"] = "not numeric"
        with self.assertRaisesRegex(DataLoadError, "must contain numeric values"):
            validate_dataset(non_numeric, self.feature_columns, self.metadata)

        non_finite = self.dataset.copy()
        non_finite.loc[non_finite.index[0], "relative_velocity"] = float("inf")
        with self.assertRaisesRegex(DataLoadError, "non-finite numeric values"):
            validate_dataset(non_finite, self.feature_columns, self.metadata)

    def test_invalid_target_id_and_date_values_are_rejected(self) -> None:
        target_column = self.metadata["target"]
        invalid_target = self.dataset.copy()
        invalid_target.loc[invalid_target.index[0], target_column] = 2
        with self.assertRaisesRegex(DataLoadError, "binary labels"):
            validate_dataset(invalid_target, self.feature_columns, self.metadata)

        blank_id = self.dataset.copy()
        blank_id["asteroid_id"] = blank_id["asteroid_id"].astype("string")
        blank_id.loc[blank_id.index[0], "asteroid_id"] = ""
        with self.assertRaisesRegex(DataLoadError, "must not be missing or blank"):
            validate_dataset(blank_id, self.feature_columns, self.metadata)

        non_numeric_id = self.dataset.copy()
        non_numeric_id["asteroid_id"] = non_numeric_id["asteroid_id"].astype("string")
        non_numeric_id.loc[non_numeric_id.index[0], "asteroid_id"] = "not numeric"
        with self.assertRaisesRegex(
            DataLoadError,
            "Asteroid IDs must contain numeric values",
        ):
            validate_dataset(non_numeric_id, self.feature_columns, self.metadata)

        invalid_date = self.dataset.copy()
        invalid_date.loc[invalid_date.index[0], "close_approach_date"] = "not a date"
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Could not infer format",
                category=UserWarning,
            )
            with self.assertRaisesRegex(DataLoadError, "invalid close-approach dates"):
                validate_dataset(invalid_date, self.feature_columns, self.metadata)

    def test_actual_dataset_summary_must_match_metadata(self) -> None:
        inconsistent_metadata = copy.deepcopy(self.metadata)
        inconsistent_metadata["dataset"]["total_observations"] += 1

        with self.assertRaisesRegex(DataLoadError, "does not match exported metadata"):
            validate_dataset(
                self.dataset,
                self.feature_columns,
                inconsistent_metadata,
            )


if __name__ == "__main__":
    unittest.main()
