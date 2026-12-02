import unittest
from unittest.mock import MagicMock

from src.language_models.language_models import (
    expand_query,
    enhance_article,
    summarize_article
)


class TestLanguageModels(unittest.TestCase):

    def test_query_expansion(self):
        result = expand_query(
            "football", ["sports", "soccer"]
        )
        self.assertEqual(
            result, "football. sports. soccer"
        )

    def test_empty_related_terms(self):
        self.assertEqual(
            expand_query("technology", []),
            "technology"
        )

    def test_article_enhancement(self):
        result = enhance_article(
            "Technology advances. New products emerge.",
            "Technology is improving. Products are changing."
        )

        self.assertEqual(
            result["headline"], "Technology advances."
        )
        self.assertEqual(len(result["key_points"]), 2)

    def test_summarization(self):
        tokenizer = MagicMock()
        model = MagicMock()

        tokenizer.return_value = {}
        tokenizer.decode.return_value = "News summary."
        model.generate.return_value = [[1, 2, 3]]

        result = summarize_article(
            "Sample news article.", tokenizer, model
        )

        self.assertEqual(result, "News summary.")
        model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
