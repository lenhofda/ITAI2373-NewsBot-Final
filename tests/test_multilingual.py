import unittest
from unittest.mock import MagicMock
import pandas as pd
import torch

from src.multilingual.multilingual import (
    detect_language,
    detect_article_languages,
    translate_to_spanish,
    cross_language_similarity
)


class TestMultilingual(unittest.TestCase):

    def test_english_detection(self):
        text = "The government announced a new economic policy today."
        self.assertEqual(detect_language(text), "en")

    def test_spanish_detection(self):
        text = "El gobierno anunció una nueva política económica."
        self.assertEqual(detect_language(text), "es")

    def test_empty_text(self):
        self.assertEqual(detect_language(""), "unknown")

    def test_article_languages(self):
        df = pd.DataFrame({
            "Text": [
                "The government announced a new policy.",
                "El gobierno anunció una nueva política."
            ]
        })

        result, counts = detect_article_languages(df)
        self.assertEqual(counts["en"], 1)
        self.assertEqual(counts["es"], 1)
        self.assertIn("Detected_Language", result.columns)

    def test_translation(self):
        tokenizer = MagicMock()
        model = MagicMock()

        tokenizer.return_value = {}
        tokenizer.decode.return_value = "Hola mundo."
        model.generate.return_value = [[1, 2, 3]]

        result = translate_to_spanish(
            "Hello world.", tokenizer, model
        )

        self.assertEqual(result, "Hola mundo.")
        model.generate.assert_called_once()

    def test_similarity(self):
        model = MagicMock()
        model.encode.return_value = torch.tensor([1.0, 0.0])

        result = cross_language_similarity(
            "Hello", "Hola", model
        )

        self.assertAlmostEqual(result, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
