-- Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
-- Part C1: Feed candidate query — fetch the 20 newest posts from accounts
-- that user :viewer_id follows.
-- Run BEFORE and AFTER creating:
--   CREATE INDEX idx_follows_follower ON follows(follower_id, followee_id);
--   CREATE INDEX idx_posts_author_created ON posts(author_id, created_ts DESC);
SELECT
    p.post_id,
    p.author_id,
    p.created_ts,
    p.likes,
    p.body
FROM follows AS f
JOIN posts AS p
  ON p.author_id = f.followee_id
WHERE f.follower_id = :viewer_id
ORDER BY p.created_ts DESC
LIMIT 20;
