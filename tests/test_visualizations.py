"""
tests/test_visualizations.py
-----------------------------
Unit tests for chart builders in visualizations.py.
We test that figures are returned without error and have correct structure —
we do NOT test visual output (no screenshots).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go

from visualizations import (
    sentiment_donut,
    score_distribution,
    sentiment_over_time,
    upvote_vs_sentiment,
    top_posts_bar,
    make_wordcloud,
    sentiment_heatmap_by_flair,
)


@pytest.fixture
def sample_df():
    """Minimal scored DataFrame for chart testing."""
    base = datetime(2024, 6, 1)
    rows = []
    for i in range(30):
        label = ["Positive", "Neutral", "Negative"][i % 3]
        rows.append({
            "id": str(i),
            "title": f"Post number {i} about something interesting",
            "selftext": f"Body text for post {i}",
            "text": f"Post number {i} body text",
            "score": (i + 1) * 50,
            "num_comments": (i + 1) * 3,
            "upvote_ratio": 0.75 + (i % 5) * 0.04,
            "created_utc": base + timedelta(days=i % 14),
            "author": f"user_{i}",
            "flair": ["Tech", "Science", "Politics"][i % 3],
            "sentiment_label": label,
            "sentiment_score": 0.65 + (i % 10) * 0.03,
            "pos_score": 0.7 if label == "Positive" else 0.1,
            "neu_score": 0.7 if label == "Neutral" else 0.1,
            "neg_score": 0.7 if label == "Negative" else 0.1,
        })
    return pd.DataFrame(rows)


class TestSentimentDonut:
    def test_returns_figure(self, sample_df):
        fig = sentiment_donut(sample_df)
        assert isinstance(fig, go.Figure)

    def test_has_one_trace(self, sample_df):
        fig = sentiment_donut(sample_df)
        assert len(fig.data) == 1

    def test_trace_is_pie(self, sample_df):
        fig = sentiment_donut(sample_df)
        assert isinstance(fig.data[0], go.Pie)


class TestScoreDistribution:
    def test_returns_figure(self, sample_df):
        fig = score_distribution(sample_df)
        assert isinstance(fig, go.Figure)

    def test_has_traces_for_each_label(self, sample_df):
        fig = score_distribution(sample_df)
        names = [t.name for t in fig.data]
        assert "Positive" in names
        assert "Negative" in names


class TestSentimentOverTime:
    def test_returns_figure(self, sample_df):
        fig = sentiment_over_time(sample_df)
        assert isinstance(fig, go.Figure)

    def test_has_scatter_traces(self, sample_df):
        fig = sentiment_over_time(sample_df)
        assert len(fig.data) >= 1
        assert all(isinstance(t, go.Scatter) for t in fig.data)


class TestUpvoteVsSentiment:
    def test_returns_figure(self, sample_df):
        fig = upvote_vs_sentiment(sample_df)
        assert isinstance(fig, go.Figure)

    def test_one_trace_per_label(self, sample_df):
        fig = upvote_vs_sentiment(sample_df)
        assert len(fig.data) == 3


class TestTopPostsBar:
    def test_returns_figure(self, sample_df):
        fig = top_posts_bar(sample_df, n=10)
        assert isinstance(fig, go.Figure)

    def test_at_most_n_bars(self, sample_df):
        fig = top_posts_bar(sample_df, n=5)
        assert len(fig.data[0].y) <= 5

    def test_bars_sorted_by_score(self, sample_df):
        fig = top_posts_bar(sample_df, n=10)
        scores = list(fig.data[0].x)
        assert scores == sorted(scores, reverse=False)  # horizontal bar: ascending y-axis


class TestWordCloud:
    def test_returns_pil_image(self, sample_df):
        from PIL import Image
        texts = sample_df["title"].tolist()
        img = make_wordcloud(texts, sentiment="all")
        assert isinstance(img, Image.Image)

    def test_does_not_crash_on_empty(self):
        from PIL import Image
        img = make_wordcloud([], sentiment="all")
        assert isinstance(img, Image.Image)

    def test_positive_filter(self, sample_df):
        from PIL import Image
        texts = sample_df[sample_df["sentiment_label"] == "Positive"]["title"].tolist()
        img = make_wordcloud(texts, sentiment="Positive")
        assert isinstance(img, Image.Image)


class TestHeatmapByFlair:
    def test_returns_figure_when_flairs_present(self, sample_df):
        fig = sentiment_heatmap_by_flair(sample_df)
        assert isinstance(fig, go.Figure)

    def test_returns_none_when_no_flair_col(self, sample_df):
        df_no_flair = sample_df.drop(columns=["flair"])
        result = sentiment_heatmap_by_flair(df_no_flair)
        assert result is None

    def test_returns_none_when_one_flair(self, sample_df):
        df_one = sample_df.copy()
        df_one["flair"] = "OnlyFlair"
        result = sentiment_heatmap_by_flair(df_one)
        assert result is None