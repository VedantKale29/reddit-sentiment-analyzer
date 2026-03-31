"""
tests/test_utils.py
-------------------
Unit tests for utils.py helpers.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
from charts.utils import (
    clean_text,
    format_number,
    compute_summary_stats,
    sentiment_emoji,
    filter_dataframe,
)


class TestCleanText:
    def test_removes_url(self):
        assert "http" not in clean_text("Check https://example.com for info")

    def test_removes_markdown_bold(self):
        result = clean_text("**bold text** here")
        assert "**" not in result

    def test_collapses_whitespace(self):
        result = clean_text("too    many   spaces")
        assert "  " not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none_input(self):
        assert clean_text(None) == ""


class TestFormatNumber:
    def test_millions(self):
        assert "M" in format_number(1_500_000)

    def test_thousands(self):
        assert "K" in format_number(2_500)

    def test_small_number(self):
        assert format_number(42) == "42"


class TestComputeSummaryStats:
    def _make_df(self):
        return pd.DataFrame({
            "sentiment_label": ["Positive", "Positive", "Neutral", "Negative"],
            "sentiment_score": [0.9, 0.8, 0.6, 0.7],
            "score": [100, 200, 50, 30],
            "num_comments": [10, 5, 3, 1],
        })

    def test_total_count(self):
        stats = compute_summary_stats(self._make_df())
        assert stats["total"] == 4

    def test_positive_percentage(self):
        stats = compute_summary_stats(self._make_df())
        assert stats["positive_pct"] == 50.0

    def test_dominant_sentiment(self):
        stats = compute_summary_stats(self._make_df())
        assert stats["dominant_sentiment"] == "Positive"

    def test_empty_dataframe(self):
        stats = compute_summary_stats(pd.DataFrame())
        assert stats == {}


class TestFilterDataframe:
    def _make_df(self):
        return pd.DataFrame({
            "title": ["Love Python", "Bad day", "Neutral fact", "Python rocks"],
            "sentiment_label": ["Positive", "Negative", "Neutral", "Positive"],
            "sentiment_score": [0.9, 0.8, 0.6, 0.95],
            "score": [500, 10, 100, 300],
        })

    def test_filter_by_upvotes(self):
        df = filter_dataframe(self._make_df(), min_score=200)
        assert all(df["score"] >= 200)

    def test_filter_by_sentiment(self):
        df = filter_dataframe(self._make_df(), sentiments=["Positive"])
        assert all(df["sentiment_label"] == "Positive")

    def test_filter_by_keyword(self):
        df = filter_dataframe(self._make_df(), keyword="python")
        assert len(df) == 2

    def test_no_filter_returns_all(self):
        orig = self._make_df()
        df = filter_dataframe(orig)
        assert len(df) == len(orig)


class TestSentimentEmoji:
    def test_positive(self):
        assert sentiment_emoji("Positive") == "😊"

    def test_negative(self):
        assert sentiment_emoji("Negative") == "😠"

    def test_neutral(self):
        assert sentiment_emoji("Neutral") == "😐"

    def test_unknown(self):
        assert sentiment_emoji("Unknown") == "❓"
