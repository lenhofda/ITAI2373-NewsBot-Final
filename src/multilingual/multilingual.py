"""Module 11 - Multilingual Processing for NewsBot Intelligence System 2.0."""
from collections import Counter

TRANSLATION_MODEL = 'Helsinki-NLP/opus-mt-en-es'
EMBEDDING_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'


def detect_language(text):
    """Return a language code, or unknown for empty/undetectable text."""
    from langdetect import detect, DetectorFactory, LangDetectException
    DetectorFactory.seed = 42
    if text is None or not str(text).strip():
        return 'unknown'
    try:
        return detect(str(text))
    except LangDetectException:
        return 'unknown'


def detect_article_languages(df):
    """Return a copy of the article data and counts by detected language."""
    result = df.copy()
    result['Detected_Language'] = result['Text'].fillna('').apply(detect_language)
    return result, Counter(result['Detected_Language'])


def load_translation_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL)
    model.eval()
    return tokenizer, model


def translate_to_spanish(text, tokenizer, model):
    """Translate English text with the notebook's token limits."""
    import torch
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=256, use_cache=False)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def load_multilingual_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def cross_language_similarity(english_text, spanish_text, model):
    from sentence_transformers import util
    english_embedding = model.encode(english_text, convert_to_tensor=True)
    spanish_embedding = model.encode(spanish_text, convert_to_tensor=True)
    return util.cos_sim(english_embedding, spanish_embedding).item()
