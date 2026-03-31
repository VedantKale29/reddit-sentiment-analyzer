"""
tests/test_cache_manager.py
----------------------------
Unit tests for the disk-backed CacheManager.
All tests use a temporary directory so they never touch the real .cache.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import time
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from cache_manager import CacheManager


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def tmp_cache(tmp_path):
    """Return a CacheManager backed by a pytest tmp directory."""
    return CacheManager(cache_dir=tmp_path, ttl_seconds=60)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "id":              ["a1", "a2", "a3"],
        "title":           ["Post A", "Post B", "Post C"],
        "score":           [100, 200, 300],
        "sentiment_label": ["Positive", "Neutral", "Negative"],
        "sentiment_score": [0.9, 0.7, 0.8],
    })


# ── Basic get/set ─────────────────────────────────────────────────────────────
class TestGetSet:
    def test_miss_returns_none(self, tmp_cache):
        assert tmp_cache.get("python", "hot", 50) is None

    def test_set_then_get_returns_df(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        result = tmp_cache.get("python", "hot", 50)
        assert result is not None
        assert len(result) == len(sample_df)

    def test_columns_preserved(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        result = tmp_cache.get("python", "hot", 50)
        assert set(result.columns) == set(sample_df.columns)

    def test_values_preserved(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        result = tmp_cache.get("python", "hot", 50)
        assert list(result["score"]) == list(sample_df["score"])

    def test_different_keys_are_independent(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        assert tmp_cache.get("javascript", "hot", 50) is None
        assert tmp_cache.get("python", "new", 50) is None
        assert tmp_cache.get("python", "hot", 100) is None

    def test_overwrite_updates_value(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        new_df = sample_df.copy()
        new_df["score"] = [999, 999, 999]
        tmp_cache.set("python", "hot", 50, new_df)
        result = tmp_cache.get("python", "hot", 50)
        assert list(result["score"]) == [999, 999, 999]


# ── TTL / freshness ───────────────────────────────────────────────────────────
class TestTTL:
    def test_fresh_entry_returns_data(self, tmp_path, sample_df):
        cache = CacheManager(cache_dir=tmp_path, ttl_seconds=3600)
        cache.set("python", "hot", 50, sample_df)
        assert cache.get("python", "hot", 50) is not None

    def test_expired_entry_returns_none(self, tmp_path, sample_df):
        cache = CacheManager(cache_dir=tmp_path, ttl_seconds=0)
        cache.set("python", "hot", 50, sample_df)
        time.sleep(0.01)
        assert cache.get("python", "hot", 50) is None

    def test_is_fresh_false_before_set(self, tmp_cache):
        assert tmp_cache._is_fresh("nonexistent_key") is False


# ── Invalidate ────────────────────────────────────────────────────────────────
class TestInvalidate:
    def test_invalidate_specific_entry(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        tmp_cache.invalidate("python", "hot", 50)
        assert tmp_cache.get("python", "hot", 50) is None

    def test_invalidate_all(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        tmp_cache.set("science", "new", 30, sample_df)
        deleted = tmp_cache.invalidate()
        assert deleted >= 2
        assert tmp_cache.get("python", "hot", 50) is None
        assert tmp_cache.get("science", "new", 30) is None

    def test_invalidate_returns_count(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        # each set creates 2 files (parquet + meta)
        deleted = tmp_cache.invalidate()
        assert deleted == 2

    def test_invalidate_empty_cache_returns_zero(self, tmp_cache):
        assert tmp_cache.invalidate() == 0


# ── list_entries ──────────────────────────────────────────────────────────────
class TestListEntries:
    def test_empty_cache_returns_empty_list(self, tmp_cache):
        assert tmp_cache.list_entries() == []

    def test_lists_after_set(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        entries = tmp_cache.list_entries()
        assert len(entries) == 1

    def test_entry_has_required_keys(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        entry = tmp_cache.list_entries()[0]
        assert set(entry.keys()) >= {"key", "age_minutes", "fresh", "size_kb"}

    def test_entry_is_fresh_immediately(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        entry = tmp_cache.list_entries()[0]
        assert entry["fresh"] is True

    def test_multiple_entries_listed(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        tmp_cache.set("science", "new", 30, sample_df)
        assert len(tmp_cache.list_entries()) == 2


# ── cache_size_mb ─────────────────────────────────────────────────────────────
class TestCacheSize:
    def test_empty_cache_is_zero(self, tmp_cache):
        assert tmp_cache.cache_size_mb == 0.0

    def test_size_increases_after_set(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        assert tmp_cache.cache_size_mb > 0.0

    def test_size_decreases_after_invalidate(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df)
        before = tmp_cache.cache_size_mb
        tmp_cache.invalidate()
        assert tmp_cache.cache_size_mb < before


# ── data_type segregation ─────────────────────────────────────────────────────
class TestDataType:
    def test_posts_and_comments_stored_separately(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df, data_type="posts")
        tmp_cache.set("python", "hot", 50, sample_df, data_type="comments")
        assert tmp_cache.get("python", "hot", 50, data_type="posts") is not None
        assert tmp_cache.get("python", "hot", 50, data_type="comments") is not None

    def test_wrong_data_type_returns_none(self, tmp_cache, sample_df):
        tmp_cache.set("python", "hot", 50, sample_df, data_type="posts")
        assert tmp_cache.get("python", "hot", 50, data_type="comments") is None