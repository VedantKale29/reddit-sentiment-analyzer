"""
scripts/demo_data.py
---------------------
Generate synthetic Reddit-like data so the app can be explored
without Reddit API credentials.

Usage:
    python scripts/demo_data.py                   # write to .cache/demo_posts.parquet
    python scripts/demo_data.py --subreddit tech  # override subreddit name
    python scripts/demo_data.py --csv             # also write CSV

The generated file can be loaded directly in the app via the
'Load demo data' button (added to app.py sidebar when .env is missing).
"""

import argparse
import random
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from sentiment_analyzer import get_analyzer

# ── Seed ─────────────────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── Synthetic post templates ──────────────────────────────────────────────────
POSITIVE_TITLES = [
    "This new feature completely changed my workflow for the better",
    "Just hit 1 million users — thank you community!",
    "Open-source project just reached v1.0 after 3 years of hard work",
    "Scientists discover breakthrough treatment with zero side effects",
    "Team just shipped the fastest version of our product yet",
    "My first PR got merged — feeling incredible right now",
    "Electric vehicles now cheaper than gas cars in 12 countries",
    "New study shows remote work boosts productivity by 22%",
    "Amazing results after switching to this new approach",
    "We finally solved the problem that's been plaguing this space for years",
    "Record-breaking solar panel efficiency achieved by researchers",
    "The new update is absolutely worth it — night and day difference",
    "A small open-source team just beat Big Tech at their own game",
    "Our community raised $500K for disaster relief in 48 hours",
    "I was wrong — this technology really does live up to the hype",
]

NEGATIVE_TITLES = [
    "Why is performance getting worse with every update?",
    "This company just quietly removed a feature thousands relied on",
    "The new pricing model is completely unreasonable",
    "Another data breach — this is the third one this year",
    "Anyone else feel like product quality has seriously declined?",
    "Major outage affecting hundreds of thousands of users right now",
    "They promised it in Q1 — we're in Q4 now with no update",
    "This is honestly the worst UI redesign I've ever seen",
    "Repeated requests to fix this bug have been ignored for 2 years",
    "Why do companies keep doing this to their loyal users?",
    "Inflation hitting hardest where it matters most for ordinary people",
    "Layoffs announced just days after record profits reported",
    "The documentation is completely wrong and nobody has fixed it",
    "Security flaw disclosed 6 months ago still not patched",
    "Customer support has become completely useless lately",
]

NEUTRAL_TITLES = [
    "Weekly discussion thread: what are you working on?",
    "Comparison of the top 5 frameworks for this use case",
    "Release notes for version 3.4.1 — full changelog inside",
    "Survey results from 2,400 developers on tooling preferences",
    "How does this approach compare to the alternatives?",
    "Benchmark results across 10 different configurations",
    "AMA: I've been working in this field for 15 years",
    "Monthly megathread — share your projects and questions",
    "The history of this technology from 1980 to today",
    "What changed in the latest spec — a technical deep dive",
    "Job listings thread — October 2024",
    "Community poll: which feature should we prioritize next?",
    "Behind the scenes: how we run our infrastructure",
    "Frequently asked questions — please read before posting",
    "Reading group this week: chapter 7 discussion",
]

FLAIRS = ["News", "Discussion", "Project", "Help", "Meta", "Tutorial", "Research", "Announcement"]
AUTHORS = [f"user_{random.randint(1000, 9999)}" for _ in range(40)]


def _make_post(idx: int, base_date: datetime, sentiment_hint: str) -> dict:
    titles = {
        "Positive": POSITIVE_TITLES,
        "Negative": NEGATIVE_TITLES,
        "Neutral":  NEUTRAL_TITLES,
    }
    title = random.choice(titles[sentiment_hint])
    body  = ""  # keep simple

    score = {
        "Positive": random.randint(200, 15000),
        "Neutral":  random.randint(50, 3000),
        "Negative": random.randint(100, 8000),
    }[sentiment_hint]

    return {
        "id":           f"demo_{idx:04d}",
        "title":        title,
        "selftext":     body,
        "score":        score,
        "num_comments": random.randint(5, int(score * 0.15) + 10),
        "upvote_ratio": round(random.uniform(0.55, 0.99), 2),
        "created_utc":  base_date - timedelta(hours=random.randint(0, 14 * 24)),
        "url":          f"https://reddit.com/r/demo/comments/demo_{idx:04d}",
        "author":       random.choice(AUTHORS),
        "flair":        random.choice(FLAIRS),
        "text":         title,
    }


def generate_demo_posts(
    n: int = 80,
    subreddit: str = "technology",
    pos_ratio: float = 0.40,
    neu_ratio: float = 0.35,
) -> pd.DataFrame:
    """
    Create n synthetic posts with realistic sentiment distribution.

    Args:
        n:          Total number of posts.
        subreddit:  Subreddit name embedded in metadata.
        pos_ratio:  Fraction that should be Positive.
        neu_ratio:  Fraction that should be Neutral (rest = Negative).
    """
    base = datetime.utcnow()
    neg_ratio = 1.0 - pos_ratio - neu_ratio

    counts = {
        "Positive": max(1, int(n * pos_ratio)),
        "Neutral":  max(1, int(n * neu_ratio)),
        "Negative": max(1, int(n * neg_ratio)),
    }
    # Adjust so totals match exactly
    total = sum(counts.values())
    counts["Neutral"] += n - total

    rows = []
    idx = 0
    for label, count in counts.items():
        for _ in range(count):
            rows.append(_make_post(idx, base, label))
            idx += 1

    random.shuffle(rows)
    df = pd.DataFrame(rows)
    df["subreddit_hint"] = subreddit
    return df


def score_demo_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run real sentiment analysis over the generated titles."""
    print("Running sentiment model on demo data…")
    analyzer = get_analyzer()
    return analyzer.analyze_dataframe(df, text_col="text")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic demo Reddit data.")
    parser.add_argument("--subreddit", default="technology", help="Subreddit name tag")
    parser.add_argument("--n", type=int, default=80, help="Number of posts")
    parser.add_argument("--csv", action="store_true", help="Also export CSV")
    parser.add_argument("--no-score", action="store_true", help="Skip sentiment scoring")
    args = parser.parse_args()

    out_dir = Path(__file__).parent.parent / ".cache"
    out_dir.mkdir(exist_ok=True)

    print(f"Generating {args.n} demo posts for r/{args.subreddit}…")
    df = generate_demo_posts(n=args.n, subreddit=args.subreddit)

    if not args.no_score:
        df = score_demo_data(df)

    parquet_path = out_dir / "demo_posts.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"✅  Saved {len(df)} rows → {parquet_path}")

    if args.csv:
        csv_path = out_dir / "demo_posts.csv"
        df.to_csv(csv_path, index=False)
        print(f"✅  Also saved → {csv_path}")

    # Print quick stats
    if "sentiment_label" in df.columns:
        print("\nSentiment breakdown:")
        for label, cnt in df["sentiment_label"].value_counts().items():
            print(f"  {label:10s}: {cnt:3d}  ({cnt/len(df)*100:.1f}%)")


if __name__ == "__main__":
    main()