# NewsBot Intelligence System 2.0
# ITAI 2373 - Integration Tests

import unittest
import pandas as pd

from src.data_processing.text_preprocessor import preprocess_text
from src.analysis.topic_modeling import run_lda, run_nmf
from src.conversation.chatbot import (
    process_news_query,
    update_conversation_context,
    generate_newsbot_response,
    conversation_context
)


class TestIntegration(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "Text": [
                "Business markets stocks economy",
                "Business markets finance economy",
                "Sport football team match",
                "Sport football team players",
                "Tech software computer innovation",
                "Tech software computer research",
                "Politics government election policy",
                "Politics government election debate",
                "Entertainment music film awards",
                "Entertainment music film festival"
            ]
        })

        self.df["text_processed"] = self.df["Text"].apply(
            lambda text: preprocess_text(
                text,
                remove_stopwords=False,
                lemmatize=False
            )
        )

        conversation_context["last_category"] = None
        conversation_context["last_language"] = None
        conversation_context["conversation_history"] = []

    def test_preprocessing_to_lda(self):
        model, topics, vectorizer = run_lda(self.df)

        self.assertEqual(topics.shape, (10, 5))
        self.assertEqual(model.n_components, 5)

    def test_preprocessing_to_nmf(self):
        model, topics, vectorizer = run_nmf(self.df)

        self.assertEqual(topics.shape, (10, 5))
        self.assertEqual(model.n_components, 5)

    def test_conversation_workflow(self):
        query = "Find business news"

        result = process_news_query(query)
        update_conversation_context(query)
        response = generate_newsbot_response(
            "Find more articles"
        )

        self.assertEqual(
            result["Detected Intent"], "Article Search"
        )
        self.assertEqual(
            result["News Category"], "business"
        )
        self.assertIn("business", response)


if __name__ == "__main__":
    unittest.main()
