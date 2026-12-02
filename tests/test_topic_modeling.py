import unittest
import pandas as pd
import numpy as np

from src.analysis.topic_modeling import run_lda, run_nmf


class TestTopicModeling(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "text_processed": [
                "football team match goal",
                "football team player goal",
                "business market stock investment",
                "business market profit investment",
                "technology computer software innovation",
                "technology computer software research",
                "politics government election policy",
                "politics government election debate",
                "music film entertainment awards",
                "music film entertainment festival"
            ]
        })

    def test_lda(self):
        model, topics, vectorizer = run_lda(self.df)
        self.assertEqual(model.n_components, 5)
        self.assertEqual(topics.shape, (10, 5))
        self.assertTrue(np.isfinite(topics).all())

    def test_nmf(self):
        model, topics, vectorizer = run_nmf(self.df)
        self.assertEqual(model.n_components, 5)
        self.assertEqual(topics.shape, (10, 5))
        self.assertTrue(np.isfinite(topics).all())


if __name__ == "__main__":
    unittest.main()
