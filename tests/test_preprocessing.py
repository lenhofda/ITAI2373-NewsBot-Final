import unittest
import nltk

nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)

from src.data_processing.text_preprocessor import (
    clean_text,
    preprocess_text
)


class TestPreprocessing(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(clean_text("HELLO WORLD"), "hello world")

    def test_html_removal(self):
        self.assertEqual(clean_text("<p>Hello</p>"), "hello")

    def test_missing_text(self):
        self.assertEqual(clean_text(None), "")

    def test_empty_text(self):
        self.assertEqual(preprocess_text(""), "")

    def test_stopword_removal(self):
        result = preprocess_text("the news")
        self.assertEqual(result, "news")

    def test_lemmatization(self):
        self.assertEqual(preprocess_text("cars"), "car")


if __name__ == "__main__":
    unittest.main()
