"""
tests/test_topic_modeler.py
----------------------------
Unit tests for topic_modeler.py.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
import pandas as pd

from topic_modeler import fit_lda, topics_per_sentiment, topic_summary_df, dominant_topic_per_doc

# ─── Fixtures ────────────────────────────────────────────────────────────────
TEXTS = [
    "artificial intelligence machine learning deep neural network",
    "python programming software development code algorithm",
    "climate change global warming environment carbon emissions",
    "stock market investment finance economics trading portfolio",
    "health care medicine vaccine treatment disease hospital",
    "space exploration nasa rocket satellite orbit astronomy",
    "electric vehicle battery charging infrastructure tesla motors",
    "cryptocurrency bitcoin blockchain decentralized finance digital",
    "quantum computing qubit entanglement superposition technology",
    "renewable energy solar wind power grid sustainability",
    "machine learning model training dataset accuracy performance",
    "government policy election democracy voting rights legislation",
] * 3   # repeat so min_df=2 doesn't filter everything out


@pytest.fixture
def scored_df():
    labels = (["Positive"] * 12 + ["Neutral"] * 12 + ["Negative"] * 12)
    return pd.DataFrame({
        "text": TEXTS[:36],
        "sentiment_label": labels,
        "score": range(36),
    })


# ─── fit_lda ─────────────────────────────────────────────────────────────────
class TestFitLda:
    def test_returns_expected_keys(self):
        result = fit_lda(TEXTS, n_topics=3)
        assert set(result.keys()) >= {"topics", "doc_topics", "vectorizer", "model", "n_docs"}

    def test_correct_n_topics(self):
        result = fit_lda(TEXTS, n_topics=4)
        assert len(result["topics"]) == 4

    def test_topic_has_words(self):
        result = fit_lda(TEXTS, n_topics=3, n_words=5)
        for t in result["topics"]:
            assert len(t["words"]) == 5

    def test_doc_topics_shape(self):
        result = fit_lda(TEXTS, n_topics=3)
        assert result["doc_topics"].shape == (len(TEXTS), 3)

    def test_doc_topics_sum_to_one(self):
        result = fit_lda(TEXTS, n_topics=3)
        row_sums = result["doc_topics"].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-3)

    def test_nmf_method(self):
        result = fit_lda(TEXTS, n_topics=3, method="nmf")
        assert len(result["topics"]) == 3

    def test_topics_sorted_by_weight(self):
        result = fit_lda(TEXTS, n_topics=4)
        weights = [t["weight"] for t in result["topics"]]
        assert weights == sorted(weights, reverse=True)


# ─── topics_per_sentiment ────────────────────────────────────────────────────
class TestTopicsPerSentiment:
    def test_returns_dict_of_results(self, scored_df):
        out = topics_per_sentiment(scored_df, n_topics=2)
        for key in out:
            assert key in ("Positive", "Neutral", "Negative")

    def test_skips_small_groups(self):
        tiny_df = pd.DataFrame({
            "text": ["hello world"] * 5,
            "sentiment_label": ["Positive"] * 5,
        })
        out = topics_per_sentiment(tiny_df, n_topics=2)
        # Should skip because < 10 docs
        assert "Positive" not in out


# ─── topic_summary_df ────────────────────────────────────────────────────────
class TestTopicSummaryDf:
    def test_returns_dataframe(self):
        result = fit_lda(TEXTS, n_topics=3)
        df = topic_summary_df(result)
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self):
        result = fit_lda(TEXTS, n_topics=3)
        df = topic_summary_df(result)
        assert set(df.columns) >= {"Topic", "Key Words", "Prevalence"}

    def test_correct_row_count(self):
        result = fit_lda(TEXTS, n_topics=4)
        df = topic_summary_df(result)
        assert len(df) == 4


# ─── dominant_topic_per_doc ──────────────────────────────────────────────────
class TestDominantTopic:
    def test_returns_correct_shape(self):
        result = fit_lda(TEXTS, n_topics=3)
        dom = dominant_topic_per_doc(result["doc_topics"])
        assert dom.shape == (len(TEXTS),)

    def test_values_in_range(self):
        result = fit_lda(TEXTS, n_topics=3)
        dom = dominant_topic_per_doc(result["doc_topics"])
        assert dom.min() >= 0
        assert dom.max() < 3