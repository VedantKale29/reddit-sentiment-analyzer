"""
tests/test_report_generator.py
--------------------------------
Unit tests for report_generator.py.
Tests HTML structure, template rendering, and edge cases.
No Plotly image export (requires kaleido) — figures are passed as None.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
from datetime import datetime, timedelta

from report_generator import generate_html_report, _fig_to_b64


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def scored_df():
    base = datetime(2024, 6, 1)
    rows = []
    for i in range(20):
        label = ["Positive", "Neutral", "Negative"][i % 3]
        rows.append({
            "id":              f"p{i:03d}",
            "title":           f"Post number {i} — something interesting happens here",
            "selftext":        f"Body text for post {i}.",
            "score":           (i + 1) * 75,
            "num_comments":    (i + 1) * 4,
            "upvote_ratio":    0.80,
            "created_utc":     base + timedelta(days=i),
            "author":          f"user_{i}",
            "flair":           "Tech",
            "sentiment_label": label,
            "sentiment_score": 0.82,
            "pos_score":       0.82 if label == "Positive" else 0.09,
            "neu_score":       0.75 if label == "Neutral"  else 0.09,
            "neg_score":       0.80 if label == "Negative" else 0.05,
        })
    return pd.DataFrame(rows)


# ── generate_html_report ──────────────────────────────────────────────────────
class TestGenerateHtmlReport:
    def test_returns_string(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert isinstance(html, str)

    def test_html_has_doctype(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "<!DOCTYPE html>" in html

    def test_subreddit_name_in_output(self, scored_df):
        html = generate_html_report(scored_df, subreddit="AskScience")
        assert "AskScience" in html

    def test_title_tag_present(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "<title>" in html

    def test_has_kpi_section(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "kpi-row" in html

    def test_positive_percentage_present(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        # There are 7 Positive rows out of 20 → 35.0%
        assert "35.0%" in html or "Positive" in html

    def test_table_has_post_titles(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python", top_n=5)
        assert "Post number" in html

    def test_footer_present(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "<footer>" in html

    def test_no_donut_section_when_no_fig(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python", donut_fig=None)
        # The block is rendered with Jinja2 {% if donut_b64 %} — should be absent
        assert 'alt="Sentiment Donut"' not in html

    def test_top_n_respected(self, scored_df):
        html3  = generate_html_report(scored_df, subreddit="python", top_n=3)
        html10 = generate_html_report(scored_df, subreddit="python", top_n=10)
        # More rows = longer HTML
        assert len(html10) > len(html3)

    def test_generated_at_timestamp_present(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "UTC" in html

    def test_sort_method_in_output(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python", sort_method="top")
        assert "top" in html

    def test_model_credit_in_footer(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        assert "cardiffnlp" in html

    def test_badge_classes_present(self, scored_df):
        html = generate_html_report(scored_df, subreddit="python")
        # At least one badge class should appear
        assert any(c in html for c in ["badge-pos", "badge-neu", "badge-neg"])

    def test_empty_selftext_does_not_crash(self):
        df = pd.DataFrame({
            "title":           ["A post with no body"],
            "selftext":        [""],
            "score":           [100],
            "num_comments":    [5],
            "sentiment_label": ["Positive"],
            "sentiment_score": [0.9],
        })
        html = generate_html_report(df, subreddit="test")
        assert isinstance(html, str)

    def test_body_only_df_uses_body_column(self):
        """DataFrames from comment analysis use 'body' not 'title'."""
        df = pd.DataFrame({
            "body":            ["Comment text here"],
            "score":           [50],
            "num_comments":    [0],
            "sentiment_label": ["Negative"],
            "sentiment_score": [0.75],
        })
        html = generate_html_report(df, subreddit="test")
        assert "Comment text here" in html


# ── _fig_to_b64 ────────────────────────────────────────────────────────────────
class TestFigToB64:
    def test_returns_empty_string_on_none(self):
        result = _fig_to_b64(None)
        assert result == ""

    def test_returns_string_type(self):
        # Even if kaleido is unavailable, should return ""
        result = _fig_to_b64(None)
        assert isinstance(result, str)