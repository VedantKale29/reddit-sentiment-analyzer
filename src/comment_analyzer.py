"""
comment_analyzer.py
--------------------
Fetches comments for a Reddit post (or a batch of posts) and runs
sentiment analysis. Also computes thread-level aggregates and
detects sentiment shift between the post and its comments.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import datetime

from reddit_fetcher import fetch_comments, get_reddit_client
from sentiment_analyzer import get_analyzer


def analyze_post_comments(
    post_id: str,
    limit: int = 100,
) -> dict:
    """
    Fetch and score all top-level comments for a single post.

    Returns
    -------
    dict with:
        comments_df     – scored DataFrame of comments
        summary         – dict of aggregate stats
        sentiment_shift – float: post_pos_pct - avg_comment_pos_pct
    """
    df = fetch_comments(post_id, limit=limit)
    if df.empty:
        return {"comments_df": df, "summary": {}, "sentiment_shift": 0.0}

    analyzer = get_analyzer()
    df = analyzer.analyze_dataframe(df, text_col="text")

    counts = df["sentiment_label"].value_counts()
    total  = len(df)

    summary = {
        "total_comments":   total,
        "positive_pct":     round(counts.get("Positive", 0) / total * 100, 1),
        "neutral_pct":      round(counts.get("Neutral",  0) / total * 100, 1),
        "negative_pct":     round(counts.get("Negative", 0) / total * 100, 1),
        "avg_score":        round(df["score"].mean(), 1),
        "avg_confidence":   round(df["sentiment_score"].mean(), 3),
        "dominant":         counts.idxmax() if not counts.empty else "N/A",
        "top_comment":      df.loc[df["score"].idxmax(), "body"] if "score" in df.columns else "",
        "most_positive":    _most_extreme(df, "pos_score"),
        "most_negative":    _most_extreme(df, "neg_score"),
    }

    return {
        "comments_df": df,
        "summary": summary,
    }


def batch_comment_sentiment(
    post_ids: list[str],
    limit_per_post: int = 30,
) -> pd.DataFrame:
    """
    Fetch and score comments for multiple posts, returning a combined DataFrame
    with a `post_id` column for grouping.
    """
    frames = []
    analyzer = get_analyzer()

    for pid in post_ids:
        df = fetch_comments(pid, limit=limit_per_post)
        if df.empty:
            continue
        df = analyzer.analyze_dataframe(df, text_col="text")
        df["post_id"] = pid
        frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def comment_sentiment_timeline(comments_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate comment sentiment by hour for a time-series view.
    """
    df = comments_df.copy()
    df["hour"] = pd.to_datetime(df["created_utc"]).dt.floor("h")
    agg = (
        df.groupby(["hour", "sentiment_label"])
        .size()
        .reset_index(name="count")
    )
    return agg


def compute_sentiment_shift(
    post_sentiment_score: float,
    post_label: str,
    comments_df: pd.DataFrame,
) -> dict:
    """
    Detect whether the comment section has a meaningfully different
    sentiment from the original post.

    Returns dict with: direction ('more_positive'|'more_negative'|'aligned'),
    delta (float), description (str).
    """
    if comments_df.empty:
        return {"direction": "aligned", "delta": 0.0, "description": "No comments to compare."}

    avg_pos = comments_df["pos_score"].mean()
    avg_neg = comments_df["neg_score"].mean()

    if post_label == "Positive":
        delta = avg_pos - post_sentiment_score
    elif post_label == "Negative":
        delta = avg_neg - post_sentiment_score
    else:
        delta = (avg_pos - avg_neg)

    if delta > 0.08:
        direction = "more_positive"
        desc = "Comments are notably more positive than the post."
    elif delta < -0.08:
        direction = "more_negative"
        desc = "Comments are notably more negative than the post."
    else:
        direction = "aligned"
        desc = "Comments broadly match the post's sentiment."

    return {"direction": direction, "delta": round(delta, 3), "description": desc}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _most_extreme(df: pd.DataFrame, score_col: str) -> str:
    """Return the text of the comment with the highest score in score_col."""
    if score_col not in df.columns or df.empty:
        return ""
    idx = df[score_col].idxmax()
    return str(df.loc[idx, "body"])[:280]