"""
competitor_compare.py
---------------------
Fetches and scores multiple subreddits in parallel, then
returns a merged DataFrame and summary table for side-by-side comparison.
"""

import concurrent.futures
import pandas as pd
import numpy as np

from reddit_fetcher import fetch_posts
from sentiment_analyzer import get_analyzer


def _fetch_and_score(subreddit: str, limit: int, sort: str) -> pd.DataFrame | None:
    """Worker: fetch posts for one subreddit and annotate with sentiment."""
    try:
        df = fetch_posts(subreddit, limit=limit, sort=sort)
        if df.empty:
            return None
        analyzer = get_analyzer()
        df = analyzer.analyze_dataframe(df, text_col="text")
        df["subreddit"] = subreddit
        return df
    except Exception as exc:
        print(f"[compare] Failed for r/{subreddit}: {exc}")
        return None


def compare_subreddits(
    subreddits: list[str],
    limit: int = 40,
    sort: str = "hot",
    max_workers: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch and score multiple subreddits concurrently.

    Args:
        subreddits:  List of subreddit names (without r/).
        limit:       Posts per subreddit (max 100).
        sort:        Sort method — hot / new / top.
        max_workers: Parallel threads (keep low to respect Reddit rate limits).

    Returns:
        (combined_df, summary_df)
        combined_df  – all posts with a 'subreddit' column
        summary_df   – one row per subreddit with aggregate stats
    """
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_and_score, sub, limit, sort): sub
            for sub in subreddits
        }
        for future in concurrent.futures.as_completed(futures):
            df = future.result()
            if df is not None:
                results.append(df)

    if not results:
        return pd.DataFrame(), pd.DataFrame()

    combined = pd.concat(results, ignore_index=True)
    summary  = _build_summary(combined)
    return combined, summary


def _build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate stats per subreddit into a comparison table."""
    rows = []
    for sub, group in df.groupby("subreddit"):
        counts   = group["sentiment_label"].value_counts()
        total    = len(group)
        pos_pct  = counts.get("Positive", 0) / total * 100
        neu_pct  = counts.get("Neutral",  0) / total * 100
        neg_pct  = counts.get("Negative", 0) / total * 100
        dominant = counts.idxmax() if not counts.empty else "N/A"
        rows.append({
            "Subreddit":         f"r/{sub}",
            "Posts":             total,
            "😊 Positive %":     round(pos_pct, 1),
            "😐 Neutral %":      round(neu_pct, 1),
            "😠 Negative %":     round(neg_pct, 1),
            "Dominant Mood":     dominant,
            "Avg Upvotes":       int(group["score"].mean()),
            "Avg Confidence":    round(group["sentiment_score"].mean(), 3),
            "Total Comments":    int(group["num_comments"].sum()) if "num_comments" in group else 0,
        })

    return pd.DataFrame(rows).sort_values("😊 Positive %", ascending=False).reset_index(drop=True)


def sentiment_radar_data(summary_df: pd.DataFrame) -> dict:
    """
    Prepare data for a Plotly radar / spider chart.

    Returns dict ready for go.Scatterpolar traces.
    """
    categories = ["😊 Positive %", "😐 Neutral %", "😠 Negative %", "Avg Confidence"]
    traces = []
    for _, row in summary_df.iterrows():
        values = [
            row.get("😊 Positive %", 0),
            row.get("😐 Neutral %", 0),
            row.get("😠 Negative %", 0),
            row.get("Avg Confidence", 0) * 100,  # scale to 0-100
        ]
        traces.append({
            "name":       row["Subreddit"],
            "values":     values + [values[0]],   # close the polygon
            "categories": categories + [categories[0]],
        })
    return traces