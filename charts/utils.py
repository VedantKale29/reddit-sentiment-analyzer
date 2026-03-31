"""
utils.py
--------
Shared helper utilities used across the application.
"""

import pandas as pd
import numpy as np
import re


def clean_text(text: str) -> str:
    """Remove markdown, URLs, and extra whitespace from Reddit text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\*\*|__|~~|`", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)   # [text](url) → text
    text = re.sub(r"&amp;|&lt;|&gt;|&quot;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_number(n: int) -> str:
    """Format large numbers compactly: 1,234,567 → 1.2M."""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


def compute_summary_stats(df: pd.DataFrame) -> dict:
    """
    Compute high-level summary statistics from a scored DataFrame.

    Returns a dict with: total, positive_pct, neutral_pct, negative_pct,
    avg_score, dominant_sentiment, avg_upvotes.
    """
    if df.empty:
        return {}

    counts = df["sentiment_label"].value_counts()
    total = len(df)

    pos = counts.get("Positive", 0)
    neu = counts.get("Neutral", 0)
    neg = counts.get("Negative", 0)

    dominant = counts.idxmax() if not counts.empty else "N/A"

    return {
        "total": total,
        "positive_pct": round(pos / total * 100, 1),
        "neutral_pct": round(neu / total * 100, 1),
        "negative_pct": round(neg / total * 100, 1),
        "avg_confidence": round(df["sentiment_score"].mean(), 3),
        "dominant_sentiment": dominant,
        "avg_upvotes": int(df["score"].mean()) if "score" in df.columns else 0,
        "total_comments": int(df["num_comments"].sum()) if "num_comments" in df.columns else 0,
    }


def sentiment_emoji(label: str) -> str:
    return {"Positive": "😊", "Neutral": "😐", "Negative": "😠"}.get(label, "❓")


def sentiment_badge(label: str) -> str:
    """Return an HTML badge string for a sentiment label."""
    colors = {
        "Positive": ("#2ecc71", "#0d2818"),
        "Neutral":  ("#f39c12", "#2b1d00"),
        "Negative": ("#e74c3c", "#2b0000"),
    }
    fg, bg = colors.get(label, ("#888", "#222"))
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 10px;'
        f'border-radius:999px;font-size:0.8rem;font-weight:600;'
        f'border:1px solid {fg}33;">{label}</span>'
    )


def filter_dataframe(
    df: pd.DataFrame,
    min_score: int = 0,
    sentiments: list = None,
    keyword: str = "",
) -> pd.DataFrame:
    """Apply interactive filters to the posts DataFrame."""
    result = df.copy()

    if min_score > 0 and "score" in result.columns:
        result = result[result["score"] >= min_score]

    if sentiments:
        result = result[result["sentiment_label"].isin(sentiments)]

    if keyword.strip():
        kw = keyword.strip().lower()
        text_cols = [c for c in ["title", "selftext", "body", "text"] if c in result.columns]
        if text_cols:
            mask = result[text_cols[0]].str.lower().str.contains(kw, na=False)
            for col in text_cols[1:]:
                mask |= result[col].str.lower().str.contains(kw, na=False)
            result = result[mask]

    return result.reset_index(drop=True)
