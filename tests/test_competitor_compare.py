"""
tests/test_competitor_compare.py
---------------------------------
Unit tests for competitor_compare.py.
All tests use pre-built DataFrames — no Reddit API calls are made.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from competitor_compare import _build_summary, sentiment_radar_data


# ── Fixtures ──────────────────────────────────────────────────────────────────
def _make_sub_df(subreddit: str, pos: int, neu: int, neg: int, base_score: int = 100) -> pd.DataFrame:
    """Build a synthetic per-subreddit scored DataFrame."""
    rows = []
    labels = ["Positive"] * pos + ["Neutral"] * neu + ["Negative"] * neg
    for i, lbl in enumerate(labels):
        rows.append({
            "id":              f"{subreddit}_{i}",
            "title":           f"{subreddit} post {i}",
            "score":           base_score + i * 10,
            "num_comments":    i * 3,
            "upvote_ratio":    0.80,
            "created_utc":     datetime(2024, 6, 1) + timedelta(hours=i),
            "author":          f"user_{i}",
            "flair":           "General",
            "subreddit":       subreddit,
            "sentiment_label": lbl,
            "sentiment_score": 0.85,
            "pos_score":       0.85 if lbl == "Positive" else 0.08,
            "neu_score":       0.80 if lbl == "Neutral"  else 0.08,
            "neg_score":       0.82 if lbl == "Negative" else 0.05,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def combined_df():
    """Combined DataFrame for two subreddits."""
    return pd.concat([
        _make_sub_df("python",    pos=8,  neu=5, neg=2,  base_score=200),
        _make_sub_df("worldnews", pos=3,  neu=4, neg=8,  base_score=500),
    ], ignore_index=True)


@pytest.fixture
def three_sub_df():
    return pd.concat([
        _make_sub_df("python",     pos=8, neu=4, neg=3),
        _make_sub_df("science",    pos=6, neu=5, neg=4),
        _make_sub_df("worldnews",  pos=2, neu=3, neg=10),
    ], ignore_index=True)


# ── _build_summary ────────────────────────────────────────────────────────────
class TestBuildSummary:
    def test_returns_dataframe(self, combined_df):
        summary = _build_summary(combined_df)
        assert isinstance(summary, pd.DataFrame)

    def test_one_row_per_subreddit(self, combined_df):
        summary = _build_summary(combined_df)
        assert len(summary) == 2

    def test_has_required_columns(self, combined_df):
        summary = _build_summary(combined_df)
        required = {"Subreddit", "Posts", "😊 Positive %", "😐 Neutral %",
                    "😠 Negative %", "Dominant Mood", "Avg Upvotes", "Avg Confidence"}
        assert required.issubset(set(summary.columns))

    def test_subreddit_prefix_added(self, combined_df):
        summary = _build_summary(combined_df)
        for sub in summary["Subreddit"]:
            assert sub.startswith("r/")

    def test_percentages_sum_to_100(self, combined_df):
        summary = _build_summary(combined_df)
        for _, row in summary.iterrows():
            total = row["😊 Positive %"] + row["😐 Neutral %"] + row["😠 Negative %"]
            assert abs(total - 100.0) < 0.5

    def test_dominant_mood_is_valid_label(self, combined_df):
        summary = _build_summary(combined_df)
        valid = {"Positive", "Neutral", "Negative"}
        for mood in summary["Dominant Mood"]:
            assert mood in valid

    def test_python_is_more_positive(self, combined_df):
        summary = _build_summary(combined_df)
        py_row  = summary[summary["Subreddit"] == "r/python"].iloc[0]
        wn_row  = summary[summary["Subreddit"] == "r/worldnews"].iloc[0]
        assert py_row["😊 Positive %"] > wn_row["😊 Positive %"]

    def test_sorted_by_positive_descending(self, three_sub_df):
        summary = _build_summary(three_sub_df)
        pcts = list(summary["😊 Positive %"])
        assert pcts == sorted(pcts, reverse=True)

    def test_avg_upvotes_is_positive(self, combined_df):
        summary = _build_summary(combined_df)
        assert (summary["Avg Upvotes"] > 0).all()

    def test_confidence_between_0_and_1(self, combined_df):
        summary = _build_summary(combined_df)
        assert (summary["Avg Confidence"] >= 0).all()
        assert (summary["Avg Confidence"] <= 1).all()

    def test_posts_count_is_correct(self, combined_df):
        summary = _build_summary(combined_df)
        py_row = summary[summary["Subreddit"] == "r/python"].iloc[0]
        assert py_row["Posts"] == 15   # 8+5+2


# ── sentiment_radar_data ──────────────────────────────────────────────────────
class TestSentimentRadarData:
    def test_returns_list(self, combined_df):
        summary = _build_summary(combined_df)
        radar = sentiment_radar_data(summary)
        assert isinstance(radar, list)

    def test_one_trace_per_subreddit(self, combined_df):
        summary = _build_summary(combined_df)
        radar = sentiment_radar_data(summary)
        assert len(radar) == 2

    def test_trace_has_required_keys(self, combined_df):
        summary = _build_summary(combined_df)
        trace = sentiment_radar_data(summary)[0]
        assert "name" in trace
        assert "values" in trace
        assert "categories" in trace

    def test_polygon_is_closed(self, combined_df):
        """Plotly radar requires first and last value to match."""
        summary = _build_summary(combined_df)
        for trace in sentiment_radar_data(summary):
            assert trace["values"][0] == trace["values"][-1]

    def test_values_are_non_negative(self, combined_df):
        summary = _build_summary(combined_df)
        for trace in sentiment_radar_data(summary):
            assert all(v >= 0 for v in trace["values"])

    def test_name_starts_with_r_slash(self, combined_df):
        summary = _build_summary(combined_df)
        for trace in sentiment_radar_data(summary):
            assert trace["name"].startswith("r/")

    def test_three_subreddits(self, three_sub_df):
        summary = _build_summary(three_sub_df)
        radar = sentiment_radar_data(summary)
        assert len(radar) == 3