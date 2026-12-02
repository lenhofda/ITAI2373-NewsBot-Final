import unittest

from src.conversation.chatbot import (
    classify_intent,
    process_news_query,
    update_conversation_context,
    generate_newsbot_response,
    conversation_context
)


class TestConversation(unittest.TestCase):

    def setUp(self):
        conversation_context["last_category"] = None
        conversation_context["last_language"] = None
        conversation_context["conversation_history"] = []

    def test_search_intent(self):
        self.assertEqual(
            classify_intent("Find business news"),
            "Article Search"
        )

    def test_summary_intent(self):
        self.assertEqual(
            classify_intent("Summarize this article"),
            "Summarization"
        )

    def test_translation_intent(self):
        self.assertEqual(
            classify_intent("Translate this article"),
            "Translation"
        )

    def test_category_intent(self):
        self.assertEqual(
            classify_intent("Identify the topic"),
            "Category Analysis"
        )

    def test_general_question(self):
        self.assertEqual(
            classify_intent("Hello"),
            "General Question"
        )

    def test_query_processing(self):
        result = process_news_query(
            "Find business news in Spanish"
        )
        self.assertEqual(result["News Category"], "business")
        self.assertEqual(result["Language"], "spanish")

    def test_conversation_memory(self):
        update_conversation_context(
            "Find business news in Spanish"
        )
        result = update_conversation_context(
            "Show me more"
        )

        self.assertEqual(
            result["Remembered Category"], "business"
        )
        self.assertEqual(
            result["Remembered Language"], "spanish"
        )
        self.assertEqual(
            len(conversation_context["conversation_history"]), 2
        )

    def test_response_generation(self):
        update_conversation_context("Find business news")
        response = generate_newsbot_response("Find more articles")

        self.assertIn("business", response)


if __name__ == "__main__":
    unittest.main()
