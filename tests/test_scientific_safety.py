import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from components.notices import render_scientific_disclaimer
from src.config import PROJECT_ROOT
from src.scientific_copy import (
    ABOUT_METHODOLOGY,
    GLOBAL_SCIENTIFIC_DISCLAIMER,
    MODEL_SCORE_EXPLANATION,
    NON_PHA_RESULT_LIMITATION,
    PHA_RESULT_LIMITATION,
)


class ScientificSafetyTests(unittest.TestCase):
    def test_central_copy_covers_classification_and_risk_distinctions(self) -> None:
        required_phrases = (
            "simplified NASA potentially hazardous asteroid (PHA) classification",
            "not the physical probability of an Earth impact",
            "not mean an asteroid is on a collision course",
            "impact is imminent",
            "Non-PHA does not guarantee it is harmless or safe",
            "educational/research tool",
            "not an official NASA assessment",
            "operational warning system",
        )
        for phrase in required_phrases:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, GLOBAL_SCIENTIFIC_DISCLAIMER)

        self.assertIn("not a physical collision probability", MODEL_SCORE_EXPLANATION)
        self.assertIn("does not mean", PHA_RESULT_LIMITATION)
        self.assertIn("does not establish", NON_PHA_RESULT_LIMITATION)
        self.assertIn("static asteroid dataset", ABOUT_METHODOLOGY)
        self.assertIn("does not request live NASA API data", ABOUT_METHODOLOGY)

    def test_shared_notice_renders_centralized_copy(self) -> None:
        with patch("components.notices.st.info") as info:
            render_scientific_disclaimer()

        info.assert_called_once_with(
            GLOBAL_SCIENTIFIC_DISCLAIMER,
            icon=":material/info:",
        )

    def test_every_registered_view_uses_the_shared_safety_notice(self) -> None:
        view_paths = [
            PROJECT_ROOT / "app.py",
            *sorted((PROJECT_ROOT / "pages").glob("*.py")),
        ]
        for path in view_paths:
            with self.subTest(path=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                uses_shared_notice = any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "render_scientific_disclaimer"
                    for node in ast.walk(tree)
                )
                self.assertTrue(uses_shared_notice, path.name)


if __name__ == "__main__":
    unittest.main()
