import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class SimulatorPageTests(unittest.TestCase):
    def test_live_sliders_refresh_predictions_and_reset_defaults(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(
            str(project_root / "app.py"),
            default_timeout=30,
        ).run()
        app.switch_page("pages/1_Threat_Simulator.py").run()
        self.assertFalse(app.exception)

        threshold = next(
            metric.value
            for metric in app.metric
            if metric.label == "Saved classification threshold"
        )
        defaults = {
            slider.key: slider.value
            for slider in app.slider
        }
        cases = {
            "threat_simulator_input_absolute_magnitude": "max",
            "threat_simulator_input_estimated_diameter_min": "max",
            "threat_simulator_input_relative_velocity": "max",
            "threat_simulator_input_miss_distance": "min",
        }

        for key, bound in cases.items():
            app.button(key="threat_simulator_reset").click().run()
            starting_score = next(
                metric.value
                for metric in app.metric
                if metric.label == "PHA-class probability (model output)"
            )
            slider = app.slider(key=key)
            changed_value = slider.max if bound == "max" else slider.min
            app.slider(key=key).set_value(changed_value).run()
            self.assertFalse(app.exception)

            updated_score = next(
                metric.value
                for metric in app.metric
                if metric.label == "PHA-class probability (model output)"
            )
            updated_threshold = next(
                metric.value
                for metric in app.metric
                if metric.label == "Saved classification threshold"
            )
            self.assertNotEqual(updated_score, starting_score, key)
            self.assertEqual(updated_threshold, threshold)

            app.button(key="threat_simulator_reset").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                {slider.key: slider.value for slider in app.slider},
                defaults,
            )


if __name__ == "__main__":
    unittest.main()
