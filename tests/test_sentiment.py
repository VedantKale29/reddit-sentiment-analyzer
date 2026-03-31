"""
tests/test_sentiment.py
-----------------------
Unit tests for the sentiment analysis module.
Run with:  pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
from praw.sentiment_analyzer import SentimentAnalyzer, get_analyzer


@pytest.fixture(scope="module")
def analyzer():
    """Shared analyzer fixture — model loaded once per test module."""
    a = SentimentAnalyzer()
    a.load()
    return a


class TestSinglePrediction:
    def test_positive_text(self, analyzer):
        result = analyzer.predict_single("This is absolutely amazing! I love it.")
        assert result["label"] == "Positive"
        assert result["score"] > 0.5

    def test_negative_text(self, analyzer):
        result = analyzer.predict_single("This is terrible, I hate everything about it.")
        assert result["label"] == "Negative"
        assert result["score"] > 0.5

    def test_neutral_text(self, analyzer):
        result = analyzer.predict_single("Today is Tuesday. The meeting starts at 3pm.")
        assert result["label"] in ("Neutral", "Positive", "Negative")  # valid label returned

    def test_empty_string(self, analyzer):
        result = analyzer.predict_single("")
        assert result["label"] == "Neutral"

    def test_returns_all_scores(self, analyzer):
        result = analyzer.predict_single("I feel great today!")
        assert "scores" in result
        assert set(result["scores"].keys()) == {"Positive", "Neutral", "Negative"}

    def test_scores_sum_to_one(self, analyzer):
        result = analyzer.predict_single("Something happened.")
        total = sum(result["scores"].values())
        assert abs(total - 1.0) < 1e-3


class TestBatchPrediction:
    def test_batch_returns_correct_length(self, analyzer):
        texts = ["I love this!", "This is fine.", "I hate this."]
        results = analyzer.predict_batch(texts)
        assert len(results) == 3

    def test_batch_all_have_labels(self, analyzer):
        texts = ["Great!", "Okay.", "Bad!"]
        results = analyzer.predict_batch(texts)
        for r in results:
            assert r["label"] in ("Positive", "Neutral", "Negative")


class TestDataFrameAnalysis:
    def test_analyze_dataframe_adds_columns(self, analyzer):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "text": ["Love this!", "It's okay.", "Terrible experience."],
            "score": [100, 50, 10],
        })
        result = analyzer.analyze_dataframe(df)
        for col in ["sentiment_label", "sentiment_score", "pos_score", "neu_score", "neg_score"]:
            assert col in result.columns

    def test_analyze_dataframe_no_nulls(self, analyzer):
        df = pd.DataFrame({"text": ["Hello", "", None, "Great!"], "score": [1, 2, 3, 4]})
        result = analyzer.analyze_dataframe(df)
        assert result["sentiment_label"].notna().all()

    def test_analyze_dataframe_preserves_rows(self, analyzer):
        df = pd.DataFrame({"text": ["A", "B", "C"], "score": [1, 2, 3]})
        result = analyzer.analyze_dataframe(df)
        assert len(result) == 3


class TestSingleton:
    def test_get_analyzer_returns_same_instance(self):
        a1 = get_analyzer()
        a2 = get_analyzer()
        assert a1 is a2
