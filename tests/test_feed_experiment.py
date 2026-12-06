# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Unit tests for Part C1 social-feed experiment and tiny feed ranker."""

import sqlite3

import pandas as pd

from src import feed_experiment as fe


def test_score_posts_rewards_recency_and_likes():
    now_ts = 1_700_000_000
    candidates = pd.DataFrame({
        "post_id": [1, 2, 3],
        "author_id": [10, 11, 12],
        # post 1: brand new, 20 likes; post 2: 48h old, 20 likes; post 3: brand new, 0 likes
        "created_ts": [now_ts - 60, now_ts - 48 * 3600, now_ts - 60],
        "likes": [20, 20, 0],
        "body": ["a", "b", "c"],
    })
    ranked = fe.score_posts(candidates, now_ts=now_ts, half_life_hours=12.0)
    # Post 1 beats Post 3 (more likes at same age) and beats Post 2 (much newer)
    assert ranked["post_id"].iloc[0] == 1
    assert ranked.loc[ranked["post_id"] == 1, "score"].item() > ranked.loc[ranked["post_id"] == 2, "score"].item()
    assert ranked.loc[ranked["post_id"] == 1, "score"].item() > ranked.loc[ranked["post_id"] == 3, "score"].item()


def test_explain_plan_switches_from_scan_to_index():
    with sqlite3.connect(":memory:") as conn:
        now_ts = fe.populate_social_db(conn, n_users=80, n_follows=400, n_posts=1000)
        plan_before = " ".join(fe.explain_plan(conn, fe.FEED_SQL, {"viewer_id": 1}))
        fe.add_feed_indexes(conn)
        plan_after = " ".join(fe.explain_plan(conn, fe.FEED_SQL, {"viewer_id": 1}))

        assert "idx_posts_author_created" not in plan_before
        assert "idx_posts_author_created" in plan_after

        ranker = fe.TinyFeedRanker(conn, now_ts=now_ts)
        first = ranker.get_top_feed(viewer_id=1, k=5, use_cache=True)
        second = ranker.get_top_feed(viewer_id=1, k=5, use_cache=True)
        assert len(first) <= 5
        assert first["post_id"].tolist() == second["post_id"].tolist()
