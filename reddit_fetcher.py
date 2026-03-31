"""
reddit_fetcher.py
-----------------
Handles all Reddit API interactions using PRAW.
Fetches posts and comments from subreddits.
"""

import praw
import os
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


def get_reddit_client() -> praw.Reddit:
    """Initialize and return an authenticated Reddit client."""
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "RedditSentimentAnalyzer/1.0")

    if not client_id or not client_secret:
        raise ValueError(
            "Missing Reddit API credentials. "
            "Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env file."
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def fetch_posts(
    subreddit_name: str,
    limit: int = 50,
    sort: str = "hot",
    time_filter: str = "week",
) -> pd.DataFrame:
    """
    Fetch posts from a subreddit.

    Args:
        subreddit_name: Name of the subreddit (without r/).
        limit: Maximum number of posts to fetch (max 100).
        sort: Sorting method — 'hot', 'new', 'top', 'rising'.
        time_filter: For 'top' sort — 'hour', 'day', 'week', 'month', 'year', 'all'.

    Returns:
        DataFrame with columns: id, title, selftext, score, num_comments,
        upvote_ratio, created_utc, url, author, flair.
    """
    reddit = get_reddit_client()
    subreddit = reddit.subreddit(subreddit_name)

    sort_map = {
        "hot": subreddit.hot,
        "new": subreddit.new,
        "top": subreddit.top,
        "rising": subreddit.rising,
    }

    fetch_fn = sort_map.get(sort, subreddit.hot)

    kwargs = {"limit": min(limit, 100)}
    if sort == "top":
        kwargs["time_filter"] = time_filter

    posts = []
    for post in fetch_fn(**kwargs):
        posts.append(
            {
                "id": post.id,
                "title": post.title,
                "selftext": post.selftext if post.selftext != "[removed]" else "",
                "score": post.score,
                "num_comments": post.num_comments,
                "upvote_ratio": post.upvote_ratio,
                "created_utc": datetime.utcfromtimestamp(post.created_utc),
                "url": post.url,
                "author": str(post.author) if post.author else "[deleted]",
                "flair": post.link_flair_text or "",
                "text": (post.title + " " + post.selftext).strip(),
            }
        )

    return pd.DataFrame(posts)


def fetch_comments(
    post_id: str,
    limit: int = 50,
) -> pd.DataFrame:
    """
    Fetch top-level comments from a specific Reddit post.

    Args:
        post_id: The Reddit post ID.
        limit: Maximum number of comments to fetch.

    Returns:
        DataFrame with columns: id, body, score, created_utc, author.
    """
    reddit = get_reddit_client()
    submission = reddit.submission(id=post_id)
    submission.comments.replace_more(limit=0)

    comments = []
    for comment in list(submission.comments)[:limit]:
        if hasattr(comment, "body") and comment.body not in ("[removed]", "[deleted]"):
            comments.append(
                {
                    "id": comment.id,
                    "body": comment.body,
                    "score": comment.score,
                    "created_utc": datetime.utcfromtimestamp(comment.created_utc),
                    "author": str(comment.author) if comment.author else "[deleted]",
                    "text": comment.body,
                }
            )

    return pd.DataFrame(comments)


def fetch_subreddit_info(subreddit_name: str) -> dict:
    """Return basic metadata about a subreddit."""
    reddit = get_reddit_client()
    sub = reddit.subreddit(subreddit_name)
    return {
        "name": sub.display_name,
        "title": sub.title,
        "description": sub.public_description,
        "subscribers": sub.subscribers,
        "created_utc": datetime.utcfromtimestamp(sub.created_utc),
        "over18": sub.over18,
    }
