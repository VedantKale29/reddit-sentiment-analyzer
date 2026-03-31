"""
cache_manager.py
-----------------
Simple disk-backed cache for Reddit fetch + sentiment results.
Caches DataFrames as Parquet files keyed by (subreddit, sort, limit).
TTL defaults to 30 minutes so data stays fresh without hammering Reddit.
"""

from __future__ import annotations
import os
import hashlib
import time
import pandas as pd
from pathlib import Path

# Default cache directory — inside the project, ignored by .gitignore
DEFAULT_CACHE_DIR = Path(__file__).parent.parent / ".cache"
DEFAULT_TTL_SECONDS = 30 * 60   # 30 minutes


class CacheManager:
    """
    Persistent DataFrame cache using Parquet files.

    Usage::

        cache = CacheManager()
        df = cache.get("technology", "hot", 50)
        if df is None:
            df = fetch_and_score(...)
            cache.set("technology", "hot", 50, df)
    """

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ):
        self.cache_dir = Path(cache_dir)
        self.ttl = ttl_seconds
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _key(self, subreddit: str, sort: str, limit: int, data_type: str = "posts") -> str:
        raw = f"{subreddit.lower()}:{sort}:{limit}:{data_type}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.parquet"

    def _meta_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.meta"

    def _is_fresh(self, key: str) -> bool:
        meta = self._meta_path(key)
        if not meta.exists():
            return False
        try:
            ts = float(meta.read_text().strip())
            return (time.time() - ts) < self.ttl
        except (ValueError, OSError):
            return False

    # ── Public API ────────────────────────────────────────────────────────────

    def get(
        self,
        subreddit: str,
        sort: str,
        limit: int,
        data_type: str = "posts",
    ) -> pd.DataFrame | None:
        """
        Return cached DataFrame if it exists and is still fresh, else None.
        """
        key = self._key(subreddit, sort, limit, data_type)
        if not self._is_fresh(key):
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return pd.read_parquet(path)
        except Exception:
            return None

    def set(
        self,
        subreddit: str,
        sort: str,
        limit: int,
        df: pd.DataFrame,
        data_type: str = "posts",
    ) -> None:
        """
        Persist a DataFrame to cache with the current timestamp.
        """
        key = self._key(subreddit, sort, limit, data_type)
        try:
            df.to_parquet(self._path(key), index=False)
            self._meta_path(key).write_text(str(time.time()))
        except Exception as exc:
            # Cache write failure is non-fatal — just log and continue
            print(f"[cache] Write failed for {subreddit}: {exc}")

    def invalidate(
        self,
        subreddit: str | None = None,
        sort: str | None = None,
        limit: int | None = None,
    ) -> int:
        """
        Delete cache entries.
        If subreddit/sort/limit are given, delete only that entry.
        If all are None, wipe the entire cache directory.

        Returns number of files deleted.
        """
        deleted = 0
        if subreddit and sort and limit:
            key = self._key(subreddit, sort, limit)
            for p in [self._path(key), self._meta_path(key)]:
                if p.exists():
                    p.unlink()
                    deleted += 1
        else:
            for p in self.cache_dir.glob("*"):
                p.unlink()
                deleted += 1
        return deleted

    def list_entries(self) -> list[dict]:
        """Return info about all cached entries (for the UI)."""
        entries = []
        for meta_file in self.cache_dir.glob("*.meta"):
            key = meta_file.stem
            parquet = self._path(key)
            try:
                ts = float(meta_file.read_text().strip())
                age_mins = (time.time() - ts) / 60
                fresh = age_mins < (self.ttl / 60)
                size_kb = parquet.stat().st_size // 1024 if parquet.exists() else 0
                entries.append({
                    "key": key,
                    "age_minutes": round(age_mins, 1),
                    "fresh": fresh,
                    "size_kb": size_kb,
                })
            except Exception:
                continue
        return entries

    @property
    def cache_size_mb(self) -> float:
        """Total size of all cache files in MB."""
        total = sum(p.stat().st_size for p in self.cache_dir.glob("*") if p.is_file())
        return round(total / (1024 * 1024), 2)


# ── Singleton ──────────────────────────────────────────────────────────────────
_cache_instance: CacheManager | None = None


def get_cache() -> CacheManager:
    """Return the app-wide CacheManager singleton."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheManager()
    return _cache_instance