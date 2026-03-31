"""
scripts/batch_analyze.py
-------------------------
Command-line tool to run sentiment analysis on one or more subreddits
and save results to CSV/JSON — no Streamlit UI required.

Examples
--------
# Analyse r/python with defaults (hot, 50 posts) → saves CSV
python scripts/batch_analyze.py python

# Analyse three subreddits, top posts from last month, 80 posts each
python scripts/batch_analyze.py python science worldnews --sort top --time month --limit 80

# Save JSON instead of CSV
python scripts/batch_analyze.py technology --format json

# Print summary table to terminal only (no file saved)
python scripts/batch_analyze.py technology --print-only
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from reddit_fetcher import fetch_posts, fetch_subreddit_info
from sentiment_analyzer import get_analyzer
from utils import compute_summary_stats, format_number, sentiment_emoji


# ── ANSI colours ──────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

LABEL_COLOR = {
    "Positive": GREEN,
    "Neutral":  YELLOW,
    "Negative": RED,
}


def _print_header(text: str) -> None:
    width = 60
    print(f"\n{BOLD}{CYAN}{'─' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'─' * width}{RESET}")


def _print_summary(subreddit: str, stats: dict) -> None:
    _print_header(f"r/{subreddit}  —  {stats['total']} posts")
    dom = stats.get("dominant_sentiment", "N/A")
    dom_color = LABEL_COLOR.get(dom, "")
    print(f"  {GREEN}😊 Positive{RESET}     {stats['positive_pct']:>6.1f}%")
    print(f"  {YELLOW}😐 Neutral{RESET}      {stats['neutral_pct']:>6.1f}%")
    print(f"  {RED}😠 Negative{RESET}     {stats['negative_pct']:>6.1f}%")
    print(f"  Dominant mood   {dom_color}{sentiment_emoji(dom)} {dom}{RESET}")
    print(f"  Avg upvotes     {format_number(stats.get('avg_upvotes', 0))}")
    print(f"  Avg confidence  {stats.get('avg_confidence', 0):.1%}")


def analyze_subreddit(
    subreddit: str,
    limit: int,
    sort: str,
    time_filter: str,
    output_dir: Path,
    fmt: str,
    print_only: bool,
    verbose: bool,
) -> pd.DataFrame | None:
    """Fetch, score, save, and print results for a single subreddit."""
    print(f"\n{BOLD}▶  Analysing r/{subreddit}{RESET}  (sort={sort}, limit={limit})")

    # ── Fetch ──────────────────────────────────────────────────────────────
    try:
        if verbose:
            info = fetch_subreddit_info(subreddit)
            print(f"   Subscribers: {format_number(info.get('subscribers', 0))}")
    except Exception as e:
        if verbose:
            print(f"   (Could not fetch subreddit info: {e})")

    try:
        kwargs = {"limit": limit, "sort": sort}
        if sort == "top":
            kwargs["time_filter"] = time_filter
        df = fetch_posts(subreddit, **kwargs)
    except Exception as e:
        print(f"{RED}   ✗ Failed to fetch posts: {e}{RESET}")
        return None

    if df.empty:
        print(f"{YELLOW}   ⚠  No posts found.{RESET}")
        return None

    print(f"   ✓ Fetched {len(df)} posts")

    # ── Score ──────────────────────────────────────────────────────────────
    print("   🤖 Running sentiment model…", end="", flush=True)
    analyzer = get_analyzer()
    df = analyzer.analyze_dataframe(df, text_col="text")
    print(f" done")

    # ── Print summary ──────────────────────────────────────────────────────
    stats = compute_summary_stats(df)
    _print_summary(subreddit, stats)

    if print_only:
        return df

    # ── Save ───────────────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M")
    stem = f"{subreddit}_{sort}_{ts}"

    if fmt == "csv":
        out_path = output_dir / f"{stem}.csv"
        df.to_csv(out_path, index=False)
    elif fmt == "json":
        out_path = output_dir / f"{stem}.json"
        df.to_json(out_path, orient="records", date_format="iso", indent=2)
    elif fmt == "parquet":
        out_path = output_dir / f"{stem}.parquet"
        df.to_parquet(out_path, index=False)
    else:
        print(f"{YELLOW}   Unknown format '{fmt}', defaulting to CSV.{RESET}")
        out_path = output_dir / f"{stem}.csv"
        df.to_csv(out_path, index=False)

    print(f"   💾 Saved → {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Reddit Sentiment Analyzer — CLI batch tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "subreddits", nargs="+",
        help="One or more subreddit names (without r/)",
    )
    parser.add_argument("--sort",   default="hot",
                        choices=["hot", "new", "top", "rising"])
    parser.add_argument("--time",   default="week", dest="time_filter",
                        choices=["hour", "day", "week", "month", "year", "all"],
                        help="Time filter for 'top' sort")
    parser.add_argument("--limit",  type=int, default=50,
                        help="Posts per subreddit (max 100)")
    parser.add_argument("--format", default="csv", dest="fmt",
                        choices=["csv", "json", "parquet"],
                        help="Output file format")
    parser.add_argument("--output", default="output", dest="output_dir",
                        help="Output directory (created if missing)")
    parser.add_argument("--print-only", action="store_true",
                        help="Print summary only — do not save files")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show extra info (subscriber count, etc.)")

    args = parser.parse_args()

    print(f"\n{BOLD}Reddit Sentiment Analyzer — Batch CLI{RESET}")
    print(f"Subreddits : {', '.join(args.subreddits)}")
    print(f"Sort       : {args.sort}")
    print(f"Limit      : {args.limit} posts each")
    print(f"Format     : {args.fmt}")

    output_dir = Path(args.output_dir)
    results = {}

    for sub in args.subreddits:
        df = analyze_subreddit(
            subreddit  = sub.strip().lstrip("r/"),
            limit      = min(args.limit, 100),
            sort       = args.sort,
            time_filter= args.time_filter,
            output_dir = output_dir,
            fmt        = args.fmt,
            print_only = args.print_only,
            verbose    = args.verbose,
        )
        if df is not None:
            results[sub] = df

    # ── Combined comparison (if >1 subreddit) ────────────────────────────
    if len(results) > 1:
        _print_header("📊 Comparison Summary")
        rows = []
        for sub, df in results.items():
            s = compute_summary_stats(df)
            rows.append({
                "Subreddit":   f"r/{sub}",
                "Posts":       s["total"],
                "Positive %":  s["positive_pct"],
                "Neutral %":   s["neutral_pct"],
                "Negative %":  s["negative_pct"],
                "Dominant":    s["dominant_sentiment"],
                "Avg Upvotes": s["avg_upvotes"],
            })
        summary_df = pd.DataFrame(rows)
        print(summary_df.to_string(index=False))

        if not args.print_only:
            combined_path = output_dir / f"comparison_{datetime.utcnow().strftime('%Y%m%d_%H%M')}.csv"
            summary_df.to_csv(combined_path, index=False)
            print(f"\n   💾 Comparison saved → {combined_path}")

    print(f"\n{GREEN}✅  Done!{RESET}\n")


if __name__ == "__main__":
    main()