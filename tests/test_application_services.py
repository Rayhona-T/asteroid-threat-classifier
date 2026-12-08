import copy
import json
import tempfile
import unittest
from pathlib import Path

from components.charts import (
    confusion_matrix_frame,
    labeled_confusion_matrix_frame,
)
from src.config import DATASET_PATH, EVALUATION_RESULTS_PATH, PROJECT_ROOT
from src.data_loader import load_dataset
from src.evaluation_data import (
    CROSS_VALIDATION_METRIC_LABELS,
    EvaluationDataError,
    build_cross_validation_metric_data,
    build_cross_validation_summary,
    build_held_out_test_metrics,
    build_permutation_importance_data,
    build_threshold_comparison,
    load_evaluation_results,
    validate_evaluation_results,
)
from src.metadata import (
    MetadataError,
    load_feature_columns,
    load_metadata,
    validate_metadata,
)
from src.model_service import (
    ModelLoadError,
    load_model,
    positive_class_probability,
    predict_pha,
    validate_model_feature_configuration,
)
from src.scientific_copy import (
    ABOUT_DATA_SOURCE,
    ABOUT_GROUPING_EXPLANATION,
    ABOUT_PROJECT_PURPOSE,
    ABOUT_THRESHOLD_EXPLANATION,
    FEATURE_DESCRIPTIONS,
    GLOBAL_SCIENTIFIC_DISCLAIMER,
    NON_PHA_CLASSIFICATION,
)


class FeatureAndMetadataTests(unittest.TestCase):
    def test_feature_configuration_and_metadata_are_consistent(self) -> None:
        feature_columns = load_feature_columns()
        metadata = load_metadata(feature_columns)

        self.assertEqual(
            feature_columns,
            [
                "absolute_magnitude",
                "estimated_diameter_min",
                "relative_velocity",
                "miss_distance",
            ],
        )
        self.assertEqual(metadata["features"], feature_columns)
        self.assertAlmostEqual(metadata["classification_threshold"], 0.24371714953377294)

    def test_metadata_rejects_feature_order_mismatch(self) -> None:
        feature_columns = load_feature_columns()
        metadata = load_metadata(feature_columns)
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_metadata(metadata, list(reversed(feature_columns)))

    def test_confusion_matrix_counts_match_the_held_out_test_size(self) -> None:
        feature_columns = load_feature_columns()
        metadata = load_metadata(feature_columns)
        invalid_metadata = copy.deepcopy(metadata)
        invalid_metadata["confusion_matrix"]["true_positives"] += 1

        with self.assertRaisesRegex(
            MetadataError,
            "do not sum to held-out test observations",
        ):
            validate_metadata(invalid_metadata, feature_columns)

    def test_exported_model_matches_saved_feature_configuration(self) -> None:
        feature_columns = load_feature_columns()
        model = load_model(feature_columns=feature_columns)

        self.assertEqual(list(model.feature_names_in_), feature_columns)
        with self.assertRaisesRegex(ModelLoadError, "do not match"):
            validate_model_feature_configuration(
                model,
                list(reversed(feature_columns)),
            )


class DatasetTests(unittest.TestCase):
    def test_dataset_load_and_validation(self) -> None:
        feature_columns = load_feature_columns()
        metadata = load_metadata(feature_columns)
        dataset = load_dataset(
            DATASET_PATH,
            feature_columns=feature_columns,
            metadata=metadata,
        )
        self.assertEqual(len(dataset), metadata["dataset"]["total_observations"])


class PredictionTests(unittest.TestCase):
    def test_positive_probability_uses_label_not_column_position(self) -> None:
        score = positive_class_probability([0.83, 0.17], classes=[1, 0])
        self.assertEqual(score, 0.83)

    def test_saved_threshold_controls_classification(self) -> None:
        feature_columns = load_feature_columns()
        metadata = load_metadata(feature_columns)
        threshold = metadata["classification_threshold"]

        class FakeClassifier:
            def __init__(self, classes) -> None:
                self.classes_ = classes

        class FakePipeline:
            def __init__(self, positive_score: float, classes=(0, 1)) -> None:
                self.positive_score = positive_score
                self.named_steps = {"classifier": FakeClassifier(classes)}
                self.received_columns = None

            def predict_proba(self, frame):
                self.received_columns = list(frame.columns)
                if self.named_steps["classifier"].classes_ == [1, 0]:
                    return [[self.positive_score, 1 - self.positive_score]]
                return [[1 - self.positive_score, self.positive_score]]

        values = {feature: 1.0 for feature in reversed(feature_columns)}
        positive_model = FakePipeline(threshold)
        result = predict_pha(positive_model, values, feature_columns, threshold)
        self.assertTrue(result.is_pha)
        self.assertEqual(result.classification, "PHA classification")
        self.assertEqual(positive_model.received_columns, feature_columns)

        negative_model = FakePipeline(threshold - 0.000001)
        result = predict_pha(negative_model, values, feature_columns, threshold)
        self.assertFalse(result.is_pha)
        self.assertEqual(result.classification, NON_PHA_CLASSIFICATION)

        reversed_classes_model = FakePipeline(threshold, classes=[1, 0])
        result = predict_pha(
            reversed_classes_model,
            values,
            feature_columns,
            threshold,
        )
        self.assertTrue(result.is_pha)
        self.assertEqual(result.classification, "PHA classification")
        self.assertEqual(reversed_classes_model.received_columns, feature_columns)

    def test_prediction_errors_are_reported_as_model_errors(self) -> None:
        feature_columns = load_feature_columns()
        threshold = load_metadata(feature_columns)["classification_threshold"]

        class FakeClassifier:
            classes_ = [0, 1]

        class FailingPipeline:
            named_steps = {"classifier": FakeClassifier()}

            def predict_proba(self, frame):
                raise RuntimeError("inference failed")

        values = {feature: 1.0 for feature in feature_columns}
        with self.assertRaisesRegex(ModelLoadError, "Model inference failed"):
            predict_pha(
                FailingPipeline(),
                values,
                feature_columns,
                threshold,
            )


class EvaluationAndTerminologyTests(unittest.TestCase):
    def test_evaluation_metrics_match_their_source_files(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        validate_evaluation_results(results)
        metadata = load_metadata(load_feature_columns())

        test_metrics = build_held_out_test_metrics(metadata)
        self.assertEqual(
            [metric["label"] for metric in test_metrics],
            [
                "Precision",
                "Recall",
                "F1-score",
                "Balanced accuracy",
                "ROC-AUC",
                "Average precision",
            ],
        )
        self.assertEqual(
            [metric["value"] for metric in test_metrics],
            [metadata["test_metrics"][name] for name in (
                "precision",
                "recall",
                "f1_score",
                "balanced_accuracy",
                "roc_auc",
                "average_precision",
            )],
        )

        cross_validation = results["cross_validation_comparison"]
        self.assertEqual(cross_validation["scope"], "training partition only")
        self.assertEqual(cross_validation["folding"]["folds"], 5)
        self.assertEqual(
            cross_validation["folding"]["strategy"],
            "StratifiedGroupKFold",
        )
        self.assertEqual(
            results["held_out_threshold_comparison"]["scope"],
            "held-out test data",
        )
        summary = build_cross_validation_summary(results)
        self.assertEqual(len(summary), 3 * len(CROSS_VALIDATION_METRIC_LABELS))
        first_model = cross_validation["models"][0]
        first_metric = "precision"
        chart_data = build_cross_validation_metric_data(results, first_metric)
        self.assertEqual(
            chart_data.loc[0, "Mean"],
            first_model["metrics"][first_metric]["mean"],
        )
        self.assertEqual(
            chart_data.loc[0, "Standard deviation"],
            first_model["metrics"][first_metric]["std"],
        )

    def test_threshold_comparison_uses_verified_held_out_values(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        metadata = load_metadata(load_feature_columns())
        comparison = build_threshold_comparison(results, metadata)

        self.assertEqual(len(comparison), 2)
        default_source = results["held_out_threshold_comparison"]["default_threshold"]
        self.assertEqual(comparison[0]["threshold"], default_source["value"])
        self.assertEqual(comparison[0]["metrics"], default_source["metrics"])
        self.assertEqual(
            comparison[1]["threshold"],
            metadata["classification_threshold"],
        )
        for metric, metadata_key in (
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1", "f1_score"),
            ("balanced_accuracy", "balanced_accuracy"),
        ):
            self.assertEqual(
                comparison[1]["metrics"][metric],
                metadata["test_metrics"][metadata_key],
            )

    def test_threshold_comparison_rejects_mismatched_test_scope(self) -> None:
        results = copy.deepcopy(load_evaluation_results(EVALUATION_RESULTS_PATH))
        metadata = load_metadata(load_feature_columns())
        results["held_out_threshold_comparison"]["test_observations"] += 1

        with self.assertRaisesRegex(
            EvaluationDataError,
            "does not match model metadata",
        ):
            build_threshold_comparison(results, metadata)

    def test_confusion_matrix_labels_and_values_match_metadata(self) -> None:
        metadata = load_metadata(load_feature_columns())
        counts = metadata["confusion_matrix"]
        matrix = confusion_matrix_frame(counts)
        self.assertEqual(
            list(matrix.index),
            ["Actual non-PHA", "Actual PHA"],
        )
        self.assertEqual(
            list(matrix.columns),
            ["Predicted non-PHA", "Predicted PHA"],
        )
        self.assertEqual(
            matrix.to_numpy().tolist(),
            [
                [counts["true_negatives"], counts["false_positives"]],
                [counts["false_negatives"], counts["true_positives"]],
            ],
        )

        labeled = labeled_confusion_matrix_frame(counts)
        self.assertEqual(
            labeled.to_numpy().tolist(),
            [
                [
                    f"TN: {counts['true_negatives']:,}",
                    f"FP: {counts['false_positives']:,}",
                ],
                [
                    f"FN: {counts['false_negatives']:,}",
                    f"TP: {counts['true_positives']:,}",
                ],
            ],
        )

    def test_missing_and_malformed_evaluation_files_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.json"
            with self.assertRaisesRegex(EvaluationDataError, "unavailable"):
                load_evaluation_results(missing_path)

            malformed_path = Path(directory) / "malformed.json"
            malformed_path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationDataError, "Unable to read"):
                load_evaluation_results(malformed_path)

            incomplete_path = Path(directory) / "incomplete.json"
            incomplete_path.write_text(
                json.dumps({"schema_version": 1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(EvaluationDataError, "missing required sections"):
                load_evaluation_results(incomplete_path)

    def test_malformed_threshold_metrics_are_rejected(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        invalid_results = copy.deepcopy(results)
        del invalid_results["held_out_threshold_comparison"]["default_threshold"][
            "metrics"
        ]["recall"]
        with self.assertRaisesRegex(EvaluationDataError, "metrics are incomplete"):
            validate_evaluation_results(invalid_results)

    def test_permutation_importance_values_and_order_match_source(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        source_rows = results["permutation_feature_importance"]["results"]
        display_rows = build_permutation_importance_data(results)

        self.assertEqual(
            display_rows["Dataset feature"].tolist(),
            [row["feature"] for row in source_rows],
        )
        self.assertEqual(
            display_rows["Mean average-precision decrease"].tolist(),
            [row["mean_decrease"] for row in source_rows],
        )
        self.assertEqual(
            display_rows["Standard deviation"].tolist(),
            [row["std_decrease"] for row in source_rows],
        )
        self.assertEqual(
            display_rows["Feature"].tolist(),
            [FEATURE_DESCRIPTIONS[row["feature"]]["label"] for row in source_rows],
        )

    def test_permutation_importance_validates_features_and_uncertainty(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        duplicate_feature = copy.deepcopy(results)
        duplicate_feature["permutation_feature_importance"]["results"][1][
            "feature"
        ] = duplicate_feature["permutation_feature_importance"]["results"][0][
            "feature"
        ]
        with self.assertRaisesRegex(EvaluationDataError, "each configured model feature"):
            validate_evaluation_results(duplicate_feature)

        negative_std = copy.deepcopy(results)
        negative_std["permutation_feature_importance"]["results"][0][
            "std_decrease"
        ] = -0.01
        with self.assertRaisesRegex(EvaluationDataError, "cannot be negative"):
            validate_evaluation_results(negative_std)

    def test_feature_labels_include_units_and_plain_language_meanings(self) -> None:
        self.assertEqual(
            set(FEATURE_DESCRIPTIONS),
            {
                "absolute_magnitude",
                "estimated_diameter_min",
                "relative_velocity",
                "miss_distance",
            },
        )
        for description in FEATURE_DESCRIPTIONS.values():
            with self.subTest(feature=description["label"]):
                self.assertTrue(description["units"])
                self.assertTrue(description["meaning"])

    def test_about_page_uses_verified_project_facts_and_native_navigation(self) -> None:
        metadata = load_metadata(load_feature_columns())
        about_source = (
            PROJECT_ROOT / "pages" / "3_About_the_Mission.py"
        ).read_text(encoding="utf-8")
        app_source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

        self.assertEqual(metadata["dataset"]["total_observations"], 3684)
        self.assertEqual(metadata["dataset"]["unique_asteroids"], 2945)
        self.assertEqual(metadata["dataset"]["start_date"], "2024-01-01")
        self.assertEqual(metadata["dataset"]["end_date"], "2025-12-31")
        for fact in (
            "ABOUT_PROJECT_PURPOSE",
            "ABOUT_DATA_SOURCE",
            "ABOUT_GROUPING_EXPLANATION",
            "ABOUT_THRESHOLD_EXPLANATION",
        ):
            self.assertIn(fact, about_source)
        for key in ("total_observations", "unique_asteroids", "start_date", "end_date"):
            self.assertIn(f"dataset['{key}']", about_source)
        self.assertIn("metadata['model_name']", about_source)
        for key in (
            "strategy",
            "folds",
            "group_column",
            "test_observations",
            "test_unique_asteroids",
            "overlapping_asteroid_ids",
        ):
            self.assertIn(f"validation['{key}']", about_source)
        for relative_path in (
            "data/asteroids.csv",
            "artifacts/asteroid_classifier.joblib",
            "artifacts/feature_columns.json",
            "artifacts/model_metadata.json",
            "artifacts/evaluation_results.json",
            "notebooks/asteroid_training.ipynb",
            "requirements.txt",
        ):
            self.assertTrue((PROJECT_ROOT / Path(relative_path)).is_file())
        self.assertIn("position=\"top\"", app_source)
        for page_title in (
            "Mission Control",
            "Threat Simulator",
            "Model Observatory",
            "About the Mission",
        ):
            self.assertIn(f'title="{page_title}"', app_source)
        for route in (
            "threat-simulator",
            "model-observatory",
            "about-the-mission",
        ):
            self.assertIn(f'url_path="{route}"', app_source)

    def test_disclaimer_distinguishes_classifier_label_from_real_world_risk(self) -> None:
        self.assertIn("PHA", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("simplified NASA", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("physical probability of an Earth impact", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("collision course", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("impact is imminent", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("does not guarantee it is harmless or safe", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("not an official NASA assessment", GLOBAL_SCIENTIFIC_DISCLAIMER)
        self.assertIn("Non-PHA", NON_PHA_CLASSIFICATION)


if __name__ == "__main__":
    unittest.main()
