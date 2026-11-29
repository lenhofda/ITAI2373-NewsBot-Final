# NewsBot Module 12 - Conversational AI
# Extracted from the final notebook; model and dataset dependencies are passed explicitly.
import re
import pandas as pd
import torch
from sentence_transformers import util

def classify_intent(user_query):
    query = user_query.lower()

    if any(word in query for word in ["summarize", "summary"]):
        return "Summarization"

    elif any(word in query for word in ["search", "find", "look for"]):
        return "Article Search"

    elif any(word in query for word in ["category", "topic", "type"]):
        return "Category Analysis"

    elif any(word in query for word in ["translate", "translation"]):
        return "Translation"

    else:
        return "General Question"

def process_news_query(user_query):
    # Identify the user's intent
    intent = classify_intent(user_query)

    # Identify news categories mentioned in the question
    categories = ["business", "entertainment",
                  "politics", "sport", "tech"]

    detected_categories = [
        category for category in categories
        if re.search(r"\b" + category + r"\b",
                     user_query.lower())
    ]

    # Identify a requested language
    languages = ["english", "spanish", "french", "german"]

    detected_languages = [
        language for language in languages
        if re.search(r"\b" + language + r"\b",
                     user_query.lower())
    ]

    return {
        "User Query": user_query,
        "Detected Intent": intent,
        "News Category": ", ".join(detected_categories) or "Not specified",
        "Language": ", ".join(detected_languages) or "Not specified"
    }

conversation_context = {
    "last_category": None,
    "last_language": None,
    "conversation_history": []
}

def update_conversation_context(user_query):
    result = process_news_query(user_query)

    if result["News Category"] != "Not specified":
        conversation_context["last_category"] = result["News Category"]

    if result["Language"] != "Not specified":
        conversation_context["last_language"] = result["Language"]

    conversation_context["conversation_history"].append(user_query)

    return {
        "User Query": user_query,
        "Remembered Category": conversation_context["last_category"],
        "Remembered Language": conversation_context["last_language"]
    }

def generate_newsbot_response(user_query):
    # Identify the user's request
    result = process_news_query(user_query)
    intent = result["Detected Intent"]

    # Use remembered conversation preferences
    category = conversation_context["last_category"]
    language = conversation_context["last_language"]

    if intent == "Article Search":
        response = f"I can help you search for {category or 'news'} articles."

    elif intent == "Summarization":
        response = "I can help summarize a BBC News article."

    elif intent == "Category Analysis":
        response = "I can help identify the topic of a news article."

    elif intent == "Translation":
        response = f"I can help translate an article into {language or 'another language'}."

    else:
        response = "I can help you search, summarize, or analyze BBC News articles."

    return response

def newsbot_article_search(user_query, search_model, article_embeddings, df, top_k=3):
    # Convert the question into an embedding
    query_embedding = search_model.encode(
        user_query, convert_to_tensor=True
    )

    # Compare the question with BBC article embeddings
    similarity_scores = util.cos_sim(
        query_embedding, article_embeddings
    )[0]

    # Find the three most similar articles
    top_results = similarity_scores.topk(k=top_k)

    results = []

    for rank, (score, index) in enumerate(
        zip(top_results.values, top_results.indices), start=1
    ):
        article_row = df.iloc[index.item()]

        results.append({
            "Rank": rank,
            "Article ID": article_row["ArticleId"],
            "Category": article_row["Category"],
            "Similarity Score": round(score.item(), 4),
            "Article Preview": str(article_row["Text"])[:120]
        })

    return pd.DataFrame(results)

def newsbot_summarize(article_text, tokenizer, model):
    # Prepare the article
    inputs = tokenizer(
        str(article_text),
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    # Generate summary using the existing model
    model.config.use_cache = False
    model.generation_config.use_cache = False

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=130,
            min_length=40,
            num_beams=4,
            do_sample=False,
            use_cache=False
        )

    return tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

def newsbot_translate(article_text, translation_tokenizer, translation_model):
    # Prepare the text for Spanish translation
    inputs = translation_tokenizer(
        str(article_text),
        return_tensors="pt",
        max_length=256,
        truncation=True
    )

    # Generate Spanish translation
    with torch.no_grad():
        translated_ids = translation_model.generate(
            **inputs,
            max_new_tokens=256,
            use_cache=False
        )

    return translation_tokenizer.decode(
        translated_ids[0],
        skip_special_tokens=True
    )

def newsbot_chat(user_query, *, selected_article, search_model, article_embeddings, df, tokenizer, model, translation_tokenizer, translation_model):
    query = user_query.lower()

    print("USER:", user_query)
    print("\nNEWSBOT:")

    if "summarize" in query or "summary" in query:
        print(newsbot_summarize(selected_article, tokenizer, model))

    elif "translate" in query or "spanish" in query:
        print(newsbot_translate(selected_article[:400], translation_tokenizer, translation_model))

    elif "find" in query or "search" in query:
        results = newsbot_article_search(user_query, search_model, article_embeddings, df, top_k=3)
        print(results.to_string(index=False))

    else:
        print("I can search, summarize, and translate BBC News articles.")
