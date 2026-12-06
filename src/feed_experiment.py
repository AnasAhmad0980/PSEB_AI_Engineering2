# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Part C1 (+ Bonus): Social-feed SQLite indexing benchmark & tiny feed ranker.

Builds an in-memory / temporary SQLite social graph (users, follows, posts),
captures EXPLAIN QUERY PLAN and query latency BEFORE vs AFTER composite
indexes, and benchmarks a tiny recency-and-likes feed ranker with an optional
TTL read-through cache.

Usage:
    python -m src.feed_experiment
"""

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import to_markdown

FEED_SQL = (config.SQL_DIR / "c1_feed_query.sql").read_text(encoding="utf-8")

# Candidate window for the ranked feed: fetch recent posts per followed pool,
# then rank by recency + likes in Python (two-stage retrieval -> ranking).
CANDIDATE_SQL = """
SELECT p.post_id, p.author_id, p.created_ts, p.likes, p.body
FROM follows AS f
JOIN posts AS p
  ON p.author_id = f.followee_id
WHERE f.follower_id = :viewer_id
  AND p.created_ts >= :min_ts
ORDER BY p.created_ts DESC
LIMIT 250;
"""


def populate_social_db(conn: sqlite3.Connection, n_users: int = 1500,
                       n_follows: int = 45000, n_posts: int = 120000,
                       seed: int = config.RANDOM_STATE) -> int:
    """Create ``follows`` and ``posts`` tables WITHOUT secondary indexes.

    Returns ``now_ts`` (the synthetic 'current' Unix timestamp in seconds).
    """
    rng = np.random.default_rng(seed)
    conn.executescript("""
        DROP TABLE IF EXISTS follows;
        DROP TABLE IF EXISTS posts;
        CREATE TABLE follows (
            follower_id INTEGER NOT NULL,
            followee_id INTEGER NOT NULL
        );
        CREATE TABLE posts (
            post_id    INTEGER PRIMARY KEY,
            author_id  INTEGER NOT NULL,
            created_ts INTEGER NOT NULL,
            likes      INTEGER NOT NULL,
            body       TEXT NOT NULL
        );
    """)

    # Zipf-like popularity so a few power accounts attract many followers.
    weights = 1.0 / np.arange(1, n_users + 1) ** 0.75
    weights /= weights.sum()
    followers = rng.integers(1, n_users + 1, size=n_follows)
    followees = rng.choice(np.arange(1, n_users + 1), size=n_follows, p=weights)
    keep = followers != followees
    pairs = pd.DataFrame({"follower_id": followers[keep], "followee_id": followees[keep]})
    pairs = pairs.drop_duplicates()
    pairs.to_sql("follows", conn, if_exists="append", index=False)

    now_ts = 1_700_000_000
    authors = rng.integers(1, n_users + 1, size=n_posts)
    # Posts spread across the past 30 days
    created_ts = now_ts - rng.integers(0, 30 * 86400, size=n_posts)
    # Skewed engagement (log-normal likes: most posts get 0-10, a few go viral)
    likes = np.floor(rng.lognormal(mean=1.4, sigma=1.3, size=n_posts)).astype(int)
    posts = pd.DataFrame({
        "post_id": np.arange(1, n_posts + 1),
        "author_id": authors,
        "created_ts": created_ts,
        "likes": likes,
        "body": [f"Post #{i} update" for i in range(1, n_posts + 1)],
    })
    posts.to_sql("posts", conn, if_exists="append", index=False)
    conn.commit()
    return now_ts


def add_feed_indexes(conn: sqlite3.Connection) -> None:
    """Create composite indexes supporting follow lookup + newest-post scan."""
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_follows_follower
            ON follows(follower_id, followee_id);
        CREATE INDEX IF NOT EXISTS idx_posts_author_created
            ON posts(author_id, created_ts DESC);
        ANALYZE;
    """)


def explain_plan(conn: sqlite3.Connection, sql: str, params: dict) -> list[str]:
    """Return SQLite's EXPLAIN QUERY PLAN lines for ``sql``."""
    rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
    return [str(r[-1]) for r in rows]


def score_posts(candidates: pd.DataFrame, now_ts: int,
                half_life_hours: float = 12.0) -> pd.DataFrame:
    """Tiny feed ranker (Part C Bonus): score posts by recency decay and likes.

    Formula:
        score = (1 + ln(1 + likes)) / (1 + age_hours / half_life_hours)

    * ``ln(1 + likes)`` rewards engagement with diminishing returns so one viral
      post does not drown everything else;
    * dividing by ``1 + age_hours / half_life_hours`` decays older posts smoothly.
    """
    if candidates.empty:
        return candidates.assign(age_hours=pd.Series(dtype=float), score=pd.Series(dtype=float))
    out = candidates.copy()
    age_hours = np.maximum(0.0, (now_ts - out["created_ts"].to_numpy(dtype=float)) / 3600.0)
    engagement = 1.0 + np.log1p(np.maximum(0.0, out["likes"].to_numpy(dtype=float)))
    decay = 1.0 + (age_hours / half_life_hours)
    out["age_hours"] = np.round(age_hours, 2)
    out["score"] = np.round(engagement / decay, 4)
    return out.sort_values(["score", "created_ts"], ascending=[False, False]).reset_index(drop=True)


class TinyFeedRanker:
    """Two-stage feed service (candidate SQL -> score_posts -> top-k) + TTL cache."""

    def __init__(self, conn: sqlite3.Connection, now_ts: int, ttl_seconds: float = 30.0):
        self.conn = conn
        self.now_ts = now_ts
        self.ttl_seconds = ttl_seconds
        self._cache: dict[int, tuple[float, pd.DataFrame]] = {}

    def get_top_feed(self, viewer_id: int, k: int = 10,
                     window_days: int = 7, use_cache: bool = True) -> pd.DataFrame:
        """Return top ``k`` ranked posts for ``viewer_id``."""
        now_wall = time.perf_counter()
        if use_cache and viewer_id in self._cache:
            cached_at, cached_df = self._cache[viewer_id]
            if now_wall - cached_at <= self.ttl_seconds:
                return cached_df.head(k).copy()

        min_ts = self.now_ts - window_days * 86400
        candidates = pd.read_sql_query(
            CANDIDATE_SQL, self.conn,
            params={"viewer_id": int(viewer_id), "min_ts": int(min_ts)},
        )
        ranked = score_posts(candidates, now_ts=self.now_ts).head(k)
        if use_cache:
            self._cache[viewer_id] = (now_wall, ranked)
        return ranked.copy()


def benchmark_queries(conn: sqlite3.Connection, viewers: list[int]) -> float:
    """Return mean latency in milliseconds of FEED_SQL across ``viewers``."""
    t0 = time.perf_counter()
    for uid in viewers:
        conn.execute(FEED_SQL, {"viewer_id": int(uid)}).fetchall()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / len(viewers)


def benchmark_ranker(ranker: TinyFeedRanker, viewers: list[int], use_cache: bool) -> float:
    """Return mean latency in milliseconds of TinyFeedRanker.get_top_feed."""
    t0 = time.perf_counter()
    for uid in viewers:
        ranker.get_top_feed(int(uid), k=10, use_cache=use_cache)
    return (time.perf_counter() - t0) * 1000.0 / len(viewers)


def run_experiment(out_dir: Path = config.REPORT_DIR) -> dict:
    """Run the full before/after index + feed-ranker benchmark and save reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(":memory:") as conn:
        now_ts = populate_social_db(conn)
        rng = np.random.default_rng(config.RANDOM_STATE)
        viewers = rng.integers(1, 500, size=40).tolist()
        demo_user = int(viewers[0])

        # Stage 1: NO indexes
        plan_no_idx = explain_plan(conn, FEED_SQL, {"viewer_id": demo_user})
        ms_feed_no_idx = benchmark_queries(conn, viewers)
        ranker_no_idx = TinyFeedRanker(conn, now_ts)
        ms_rank_no_idx = benchmark_ranker(ranker_no_idx, viewers, use_cache=False)

        # Stage 2: WITH composite indexes
        add_feed_indexes(conn)
        plan_with_idx = explain_plan(conn, FEED_SQL, {"viewer_id": demo_user})
        ms_feed_with_idx = benchmark_queries(conn, viewers)

        ranker_idx = TinyFeedRanker(conn, now_ts)
        ms_rank_with_idx = benchmark_ranker(ranker_idx, viewers, use_cache=False)

        # Stage 3: Warm read-through cache (simulating repeated refreshes / cached timeline)
        for uid in viewers:
            ranker_idx.get_top_feed(int(uid), k=10, use_cache=True)  # warm cache
        ms_rank_cached = benchmark_ranker(ranker_idx, viewers, use_cache=True)

        top10_example = ranker_idx.get_top_feed(demo_user, k=10, use_cache=False)

    results = {
        "graph_size": {"users": 1500, "follows_approx": 45000, "posts": 120000},
        "explain_plan_without_index": plan_no_idx,
        "explain_plan_with_index": plan_with_idx,
        "chronological_feed_ms_without_index": round(ms_feed_no_idx, 3),
        "chronological_feed_ms_with_index": round(ms_feed_with_idx, 3),
        "chronological_speedup_x": round(ms_feed_no_idx / max(ms_feed_with_idx, 1e-6), 1),
        "ranker_ms_without_index": round(ms_rank_no_idx, 3),
        "ranker_ms_with_index": round(ms_rank_with_idx, 3),
        "ranker_ms_with_cache_hit": round(ms_rank_cached, 4),
        "ranker_index_speedup_x": round(ms_rank_no_idx / max(ms_rank_with_idx, 1e-6), 1),
        "ranker_cache_speedup_vs_indexed_x": round(ms_rank_with_idx / max(ms_rank_cached, 1e-6), 1),
        "demo_viewer_id": demo_user,
    }
    (out_dir / "c1_feed_timings.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    top10_example.to_csv(out_dir / "c1_top10_ranked_feed.csv", index=False)

    timing_df = pd.DataFrame([
        ("Chronological top-20 query (NO index)", f"{results['chronological_feed_ms_without_index']:.2f} ms",
         "; ".join(plan_no_idx)),
        ("Chronological top-20 query (WITH composite indexes)", f"{results['chronological_feed_ms_with_index']:.2f} ms",
         "; ".join(plan_with_idx)),
        ("Tiny feed ranker top-10 (NO index)", f"{results['ranker_ms_without_index']:.2f} ms",
         "Full scan + Python recency/likes scoring"),
        ("Tiny feed ranker top-10 (WITH composite indexes)", f"{results['ranker_ms_with_index']:.2f} ms",
         "Indexed candidate fetch + Python scoring"),
        ("Tiny feed ranker top-10 (WARM TTL cache hit)", f"{results['ranker_ms_with_cache_hit']:.4f} ms",
         "In-memory read-through cache hit"),
    ], columns=["stage", "mean_latency_per_request", "query_plan_or_mechanism"])

    md = (
        "# Part C1 (+ Bonus): Social Feed Query Plan & Tiny Feed Ranker Benchmark\n\n"
        "_Generated by `python -m src.feed_experiment` on a synthetic SQLite graph "
        "(1,500 users, ~45,000 follow links, 120,000 posts)._\n\n"
        "## Benchmark Summary (mean over 40 feed requests)\n\n"
        + to_markdown(timing_df) + "\n\n"
        f"- **Index speedup (chronological query)**: **{results['chronological_speedup_x']}x faster** "
        f"({results['chronological_feed_ms_without_index']:.2f} ms -> "
        f"{results['chronological_feed_ms_with_index']:.2f} ms).\n"
        f"- **Index speedup (two-stage ranker)**: **{results['ranker_index_speedup_x']}x faster** "
        f"({results['ranker_ms_without_index']:.2f} ms -> {results['ranker_ms_with_index']:.2f} ms).\n"
        f"- **Cache hit speedup over indexed ranker**: "
        f"**{results['ranker_cache_speedup_vs_indexed_x']}x faster**.\n\n"
        f"## Top-10 Ranked Feed for Viewer `{demo_user}` (`score = (1 + ln(1 + likes)) / (1 + age_hours / 12)`)\n\n"
        + to_markdown(top10_example) + "\n"
    )
    (out_dir / "c1_feed_experiment.md").write_text(md, encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_experiment()
    print(f"C1 benchmark complete: chronological speedup = {res['chronological_speedup_x']}x, "
          f"ranker index speedup = {res['ranker_index_speedup_x']}x, "
          f"cache hit = {res['ranker_ms_with_cache_hit']} ms")
