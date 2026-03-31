"""
topic_modeler.py
----------------
Unsupervised topic discovery using Latent Dirichlet Allocation (LDA).
Identifies the key subjects driving each sentiment bucket.
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from typing import Literal


# ─── Stop-words (Reddit-specific additions on top of English defaults) ────────
EXTRA_STOP = {
    "http", "https", "www", "com", "reddit", "subreddit", "post", "comment",
    "deleted", "removed", "edit", "update", "like", "just", "really", "also",
    "would", "could", "should", "think", "know", "make", "people", "thing",
    "way", "good", "bad", "new", "going", "get", "got", "one", "even", "much",
    "still", "back", "first", "time", "right", "said", "say", "many", "need",
    "want", "use", "used", "using", "actually", "pretty", "lot", "little",
}


def _clean_for_topics(text: str) -> str:
    """Light cleaning aimed at topic quality."""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"u/\w+|r/\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\b\w{1,2}\b", "", text)   # remove 1-2 char words
    return text.lower().strip()


def fit_lda(
    texts: list[str],
    n_topics: int = 5,
    n_words: int = 8,
    method: Literal["lda", "nmf"] = "lda",
) -> dict:
    """
    Fit an LDA or NMF topic model on a list of texts.

    Args:
        texts:    List of raw text strings.
        n_topics: Number of topics to extract.
        n_words:  Top words to return per topic.
        method:   'lda' (probabilistic) or 'nmf' (matrix factorization, sharper).

    Returns:
        dict with keys:
            topics        – list of {id, label, words, weight}
            doc_topics    – np.ndarray (n_docs × n_topics) of topic proportions
            vectorizer    – fitted vectorizer
            model         – fitted sklearn model
    """
    cleaned = [_clean_for_topics(t) for t in texts]

    if method == "lda":
        vec = CountVectorizer(
            max_features=3000,
            stop_words="english",
            min_df=2,
            max_df=0.90,
        )
    else:
        vec = TfidfVectorizer(
            max_features=3000,
            stop_words="english",
            min_df=2,
            max_df=0.90,
        )

    # Remove extra stop words after fitting
    dtm = vec.fit_transform(cleaned)
    feature_names = np.array(vec.get_feature_names_out())

    if method == "lda":
        model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20,
            learning_method="online",
        )
    else:
        model = NMF(
            n_components=n_topics,
            random_state=42,
            max_iter=400,
        )

    doc_topics = model.fit_transform(dtm)

    topics = []
    for i, component in enumerate(model.components_):
        top_indices = component.argsort()[-n_words:][::-1]
        words = feature_names[top_indices].tolist()
        weight = float(doc_topics[:, i].mean())
        topics.append({
            "id": i,
            "label": f"Topic {i + 1}",
            "words": words,
            "weight": weight,
        })

    # Sort by prevalence
    topics.sort(key=lambda x: x["weight"], reverse=True)

    return {
        "topics": topics,
        "doc_topics": doc_topics,
        "vectorizer": vec,
        "model": model,
        "n_docs": len(texts),
    }


def topics_per_sentiment(df: pd.DataFrame, text_col: str = "text", n_topics: int = 4) -> dict:
    """
    Fit separate topic models for each sentiment label.

    Returns:
        dict  { "Positive": result, "Neutral": result, "Negative": result }
        Only includes labels that have >= 10 documents.
    """
    results = {}
    for label in ["Positive", "Neutral", "Negative"]:
        subset = df[df["sentiment_label"] == label][text_col].dropna().tolist()
        if len(subset) < 10:
            continue
        results[label] = fit_lda(subset, n_topics=n_topics, method="nmf")
    return results


def dominant_topic_per_doc(doc_topics: np.ndarray) -> np.ndarray:
    """Return the index of the dominant topic for each document."""
    return doc_topics.argmax(axis=1)


def topic_summary_df(result: dict) -> pd.DataFrame:
    """Convert topic result into a display-ready DataFrame."""
    rows = []
    for t in result["topics"]:
        rows.append({
            "Topic": t["label"],
            "Key Words": " · ".join(t["words"][:6]),
            "Prevalence": f"{t['weight']:.1%}",
        })
    return pd.DataFrame(rows)
