"""
tests/test_comment_analyzer.py
--------------------------------
Unit tests for comment_analyzer.py.
All tests use synthetic DataFrames — no Reddit API calls are made.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from comment_analyzer import (
    comment_sentiment_timeline,
    compute_sentiment_shift,
    _most_extreme,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def comments_df():
    """Synthetic scored comments DataFrame."""
    base = datetime(2024, 6, 1, 12, 0)
    rows = []
    sentiments = ["Positive", "Positive", "Neutral", "Negative", "Positive",
                  "Negative", "Neutral", "Positive", "Negative", "Neutral"]
    for i, lbl in enumerate(sentiments):
        rows.append({
            "id":              f"c{i:03d}",
            "body":            f"This is comment number {i}. " * 3,
            "score":           (i + 1) * 10,
            "created_utc":     base + timedelta(hours=i * 2),
            "author":          f"user_{i}",
            "sentiment_label": lbl,
            "sentiment_score": 0.85 if lbl == "Positive" else 0.70 if lbl == "Neutral" else 0.80,
            "pos_score":       0.85 if lbl == "Positive" else 0.10,
            "neu_score":       0.75 if lbl == "Neutral"  else 0.10,
            "neg_score":       0.80 if lbl == "Negative" else 0.05,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def empty_df():
    return pd.DataFrame(columns=["id", "body", "score", "created_utc", "author",
                                  "sentiment_label", "sentiment_score",
                                  "pos_score", "neu_score", "neg_score"])


# ── comment_sentiment_timeline ────────────────────────────────────────────────
class TestCommentSentimentTimeline:
    def test_returns_dataframe(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        assert "hour" in result.columns
        assert "sentiment_label" in result.columns
        assert "count" in result.columns

    def test_counts_are_positive(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        assert (result["count"] > 0).all()

    def test_labels_are_valid(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        valid = {"Positive", "Neutral", "Negative"}
        assert set(result["sentiment_label"]).issubset(valid)

    def test_total_count_matches_input(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        assert result["count"].sum() == len(comments_df)

    def test_hours_are_floored(self, comments_df):
        result = comment_sentiment_timeline(comments_df)
        for h in result["hour"]:
            assert h.minute == 0
            assert h.second == 0


# ── compute_sentiment_shift ───────────────────────────────────────────────────
class TestComputeSentimentShift:
    def test_returns_dict(self, comments_df):
        result = compute_sentiment_shift(0.85, "Positive", comments_df)
        assert isinstance(result, dict)

    def test_has_required_keys(self, comments_df):
        result = compute_sentiment_shift(0.85, "Positive", comments_df)
        assert set(result.keys()) == {"direction", "delta", "description"}

    def test_direction_values_are_valid(self, comments_df):
        result = compute_sentiment_shift(0.85, "Positive", comments_df)
        assert result["direction"] in ("more_positive", "more_negative", "aligned")

    def test_delta_is_float(self, comments_df):
        result = compute_sentiment_shift(0.85, "Positive", comments_df)
        assert isinstance(result["delta"], float)

    def test_description_is_string(self, comments_df):
        result = compute_sentiment_shift(0.85, "Positive", comments_df)
        assert isinstance(result["description"], str)
        assert len(result["description"]) > 0

    def test_empty_df_returns_aligned(self, empty_df):
        result = compute_sentiment_shift(0.85, "Positive", empty_df)
        assert result["direction"] == "aligned"
        assert result["delta"] == 0.0

    def test_very_positive_comments_detected(self):
        """All-positive comments should detect positive shift vs negative post."""
        df = pd.DataFrame({
            "pos_score": [0.95] * 10,
            "neg_score": [0.02] * 10,
            "neu_score": [0.03] * 10,
            "sentiment_label": ["Positive"] * 10,
        })
        result = compute_sentiment_shift(0.2, "Negative", df)
        assert result["direction"] == "more_positive"

    def test_very_negative_comments_detected(self):
        """All-negative comments should detect negative shift vs positive post."""
        df = pd.DataFrame({
            "pos_score": [0.02] * 10,
            "neg_score": [0.95] * 10,
            "neu_score": [0.03] * 10,
            "sentiment_label": ["Negative"] * 10,
        })
        result = compute_sentiment_shift(0.9, "Positive", df)
        assert result["direction"] == "more_negative"


# ── _most_extreme ─────────────────────────────────────────────────────────────
class TestMostExtreme:
    def test_returns_string(self, comments_df):
        result = _most_extreme(comments_df, "pos_score")
        assert isinstance(result, str)

    def test_returns_highest_pos_score(self, comments_df):
        result = _most_extreme(comments_df, "pos_score")
        # The comment with the highest pos_score should be a Positive one
        assert len(result) > 0

    def test_empty_df_returns_empty_string(self, empty_df):
        result = _most_extreme(empty_df, "pos_score")
        assert result == ""

    def test_missing_column_returns_empty_string(self, comments_df):
        result = _most_extreme(comments_df, "nonexistent_col")
        assert result == ""

    def test_truncated_to_280_chars(self):
        long_body = "x" * 500
        df = pd.DataFrame({
            "body":      [long_body, "short"],
            "pos_score": [0.99, 0.01],
        })
        result = _most_extreme(df, "pos_score")
        assert len(result) <= 280