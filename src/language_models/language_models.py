"""Module 10: reusable language model functions from the NewsBot notebook."""
import re


def load_summarization_model(model_name="sshleifer/distilbart-cnn-12-6"):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cpu")
    model.eval()
    return tokenizer, model


def summarize_article(article, tokenizer, model):
    import torch
    inputs = tokenizer(str(article), return_tensors="pt", max_length=1024, truncation=True)
    model.config.use_cache = False
    model.generation_config.use_cache = False
    with torch.no_grad():
        summary_ids = model.generate(**inputs, max_length=130, min_length=40,
                                     num_beams=4, do_sample=False, use_cache=False)
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def enhance_article(article, summary):
    return {
        "headline": re.split(r'(?<=[.!?])\s+', article)[0].strip(),
        "summary": summary,
        "key_points": [p.strip() for p in re.split(r'(?<=[.!?])\s+', summary) if p.strip()],
    }


def load_search_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def create_article_embeddings(df, search_model):
    articles = df["Text"].fillna("").astype(str).tolist()
    return search_model.encode(articles, show_progress_bar=True, batch_size=32,
                               convert_to_tensor=True)


def semantic_search(query, df, search_model, article_embeddings, top_k=5):
    from sentence_transformers import util
    if len(df) != len(article_embeddings):
        raise ValueError("Article embeddings must match the dataframe rows")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if len(df) == 0:
        return []
    query_embedding = search_model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, article_embeddings)[0]
    top = scores.topk(min(top_k, len(df)))
    results = []
    for rank, (score, idx) in enumerate(zip(top.values, top.indices), 1):
        row = df.iloc[idx.item()]
        results.append({"Rank": rank, "Article ID": row["ArticleId"],
                        "Category": row["Category"], "Text": str(row["Text"]),
                        "Similarity Score": round(score.item(), 4)})
    return results


def expand_query(original_query, related_terms):
    """Append manually supplied related terms, as in the notebook."""
    return ". ".join([original_query, *related_terms])
