import unittest

from src.config import DATASET_PATH, EVALUATION_RESULTS_PATH
from src.data_loader import load_dataset
from src.evaluation_data import (
    build_threshold_comparison,
    load_evaluation_results,
    validate_evaluation_results,
)
from src.metadata import (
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
from src.scientific_copy import GLOBAL_SCIENTIFIC_DISCLAIMER, NON_PHA_CLASSIFICATION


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
    def test_evaluation_results_are_complete_and_resolve_metadata_metrics(self) -> None:
        results = load_evaluation_results(EVALUATION_RESULTS_PATH)
        validate_evaluation_results(results)
        self.assertEqual(len(results["cross_validation_comparison"]["models"]), 3)
        self.assertEqual(
            len(results["permutation_feature_importance"]["results"]),
            4,
        )

        metadata = load_metadata(load_feature_columns())
        comparison = build_threshold_comparison(results, metadata)
        self.assertEqual(len(comparison), 2)
        self.assertEqual(
            comparison[1]["threshold"],
            metadata["classification_threshold"],
        )
        self.assertEqual(
            comparison[1]["metrics"]["precision"],
            metadata["test_metrics"]["precision"],
        )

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
