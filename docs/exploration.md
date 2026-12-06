# Part C — Systems & Engineering Practice Exploration

**Author**: Anas Ahmad (`23pwbcs0980`) | **Date**: 2026-12-06

This document covers the four independent exploration topics (C1–C4). Every topic includes a ~1-page write-up in my own words, answers to the guiding questions, links to the working repository artifacts, and cited primary sources.

---

## C1 — Optimized Query System Behind a Social Media Feed (+ Bonus Feed Ranker)

### Artifacts in This Repository
- SQL query: [`sql/c1_feed_query.sql`](../sql/c1_feed_query.sql)
- Benchmark & Bonus Tiny Feed Ranker: [`src/feed_experiment.py`](../src/feed_experiment.py) (`python -m src.feed_experiment`)
- Unit tests: [`tests/test_feed_experiment.py`](../tests/test_feed_experiment.py)
- Saved results & Top-10 ranked feed: [`outputs/reports/c1_feed_experiment.md`](../outputs/reports/c1_feed_experiment.md), [`outputs/reports/c1_feed_timings.json`](../outputs/reports/c1_feed_timings.json), [`outputs/reports/c1_top10_ranked_feed.csv`](../outputs/reports/c1_top10_ranked_feed.csv)

### How a Social Feed Is Served Fast
Loading a home timeline looks simple ("show me recent posts from people I follow"), yet at scale it sits on the hottest read path in a consumer app. Production feed systems split the problem into stages:

1. **Candidate retrieval (narrowing millions of posts to hundreds)**: Instead of scoring every post in the database, the service fetches only recent posts (for example, the last 7 days) authored by accounts the viewer follows.
2. **Indexing**: On a relational store, two composite B-tree indexes do the heavy lifting:
   - `follows(follower_id, followee_id)` — a covering index so looking up everyone `viewer_id` follows is a single contiguous range scan on the index leaf pages without touching the table heap.
   - `posts(author_id, created_ts DESC)` — groups each author's posts together in reverse chronological order so the engine jumps straight to an author's newest rows instead of scanning all posts.
3. **Fan-out on read vs fan-out on write**:
   - *Fan-out on read (pull)* runs the join/merge when the viewer opens the app. Writes are cheap (`INSERT` one post row), so celebrity posts cost almost nothing to publish, but reads do work proportional to how many accounts the viewer follows.
   - *Fan-out on write (push)* precomputes each follower's inbox (`timeline_inbox(viewer_id, created_ts DESC, post_id)`) in Redis or Cassandra when a post is published. Reads become a single `O(limit)` key lookup (`< 5 ms`), at the cost of write amplification when an account with 20 million followers posts. Real platforms (such as Twitter/X and Instagram) use a **hybrid**: push to followers' caches for normal authors, and merge celebrity posts on read.
4. **Two-stage ranking & caching**: Once ~200–500 candidates are retrieved, a ranker scores each post (combining recency decay, engagement like likes/replies, and author affinity) and returns the top `k`. Because users refresh or paginate repeatedly within a minute, caching the ranked list in memory with a short TTL avoids repeating both the database merge and the scoring pass.
5. **Cursor pagination over `OFFSET`**: `LIMIT 20 OFFSET 200` still walks and discards 200 rows and duplicates items when new posts arrive mid-scroll. Keyset/cursor pagination (`WHERE (created_ts, post_id) < (:last_ts, :last_id)`) jumps directly to the next page in `O(log N)`.

### Answers to Guiding Questions & Experimental Evidence
- **Why is a naive join at read time slow at scale?** Without secondary indexes on our synthetic graph (1,500 users, ~45,000 follow edges, 120,000 posts), `EXPLAIN QUERY PLAN` reported:
  `SCAN f; BLOOM FILTER ON p (author_id=?); SEARCH p USING AUTOMATIC COVERING INDEX (author_id=?); USE TEMP B-TREE FOR ORDER BY`.
  SQLite had to scan `follows`, build a throwaway automatic index over 120,000 posts **inside that single query**, and sort matches in a temporary B-tree — averaging **421.29 ms per feed request** (~2.4 queries/sec per core).
- **What does an index on `(author_id, created_ts DESC)` change?** Adding `idx_follows_follower` and `idx_posts_author_created` changed the plan to:
  `SEARCH f USING COVERING INDEX idx_follows_follower (follower_id=?); SEARCH p USING INDEX idx_posts_author_created (author_id=?); USE TEMP B-TREE FOR ORDER BY`.
  Average latency dropped from **421.29 ms to 0.10 ms** — a **4,163× speedup**!
- **When would you precompute feeds instead, and how does the experiment show it?** Notice that even *with* `(author_id, created_ts DESC)`, SQLite's plan still ends with `USE TEMP B-TREE FOR ORDER BY`. Why? Because `idx_posts_author_created` orders `created_ts` *within one author*, not across 30+ followed authors! If a user follows 2,000 active accounts across sharded database nodes, merging 2,000 index probes on every app open becomes expensive again. In our **Bonus Tiny Feed Ranker** (`score = (1 + ln(1 + likes)) / (1 + age_hours / 12)`), composite indexes cut ranking latency from **32.92 ms to 1.91 ms (17.3×)**, and adding a warm read-through cache cut it further to **0.0215 ms (88.5× faster than indexed)** — demonstrating why precomputed/cached timelines win on read-heavy workloads.

---

## C2 — GitHub Actions, Branch Protection, PR Rules & Code Reviews

### Artifacts in This Repository
- GitHub Actions CI workflow: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
- Pull Request template + Author & Reviewer checklists: [`.github/pull_request_template.md`](../.github/pull_request_template.md)
- Automatic path-based review routing: [`.github/CODEOWNERS`](../.github/CODEOWNERS)

### Workflows, Branch Rules & Effective Code Reviews
Continuous Integration (CI) turns "it worked on my laptop" into an automated gate that runs in a clean container on every change:
- **Workflow structure**: A GitHub Actions `.yml` file declares **triggers** (`on:`), minimal `permissions:`, and one or more **jobs** running on fresh virtual machines (`runs-on: ubuntu-latest`). Steps check out the repository, restore cached `pip` wheels keyed by `hashFiles('requirements.txt')` (`cache: "pip"`), install pinned packages, verify file headers, run `ruff check src tests` (static lint), and run `pytest -v`.
- **Secrets**: API keys, database credentials or deployment tokens never live in code or `.yml` files; they are stored encrypted in GitHub Repository/Environment Secrets and injected at runtime as masked environment variables (`${{ secrets.API_KEY }}`), which GitHub purposefullywithholds from forked PRs by default to prevent secret exfiltration.
- **Branch protection & PR templates**: On `main`, teams enable branch protection rules requiring: (1) all changes arrive via Pull Request (no direct `git push origin main`), (2) required status checks (`Ruff Lint & Pytest`) pass on the latest commit (`strict: true` / up-to-date branch), (3) at least one approving review from a `CODEOWNERS` owner with stale approvals dismissed when new commits are pushed, and (4) all review threads resolved.
- **What makes a good code review**: Linters already catch formatting and unused imports; human reviewers should focus on **logic bugs, silent failure modes, data leakage, edge cases (`NaN`, empty files, time zones), test quality (do tests fail if the code breaks?), and maintainability**. Good review comments explain *why* something is risky and suggest a concrete fix rather than nitpicking style.

### Answers to Guiding Questions
- **Which events should trigger the workflow?** Every `pull_request` targeting `main` (catches breakage *before* merge) and every `push` to `main` (verifies the post-merge commit state). Heavy full-dataset retraining jobs belong on a nightly `schedule` or manual `workflow_dispatch`, whereas unit tests on small synthetic fixtures (`tests/`) run in `< 5 seconds` on every PR.
- **What should block a merge?** Any failing CI check (lint error, failed test, missing `.py` header), merge conflicts, unresolved reviewer comments, or lack of approval from the designated code owner.
- **Who should be required to review which files, and why?** Via `.github/CODEOWNERS`:
  - `src/cleaning.py`, `src/validation.py`, `docs/schema.md`, `sql/` -> **Data Engineering owner**, because changing a validation rule or category mapping alters downstream numbers silently.
  - `src/features.py`, `src/run_part_b.py`, `src/predict.py` -> **ML owner**, because adding a post-outcome column introduces target leakage that inflates offline metrics while failing in production.
  - `.github/` -> **Repo maintainer**, because weakening CI checks or workflow permissions is a security boundary.

---

## C3 — Theory of System Design

### Core Concepts & Guiding Question (Relational DB vs Key-Value Store)
System design starts from **functional requirements** (what the system does) and **non-functional requirements** (latency percentiles p50/p95/p99, availability target, durability, throughput, consistency), followed by **capacity estimation** (requests/sec, read:write ratio, bandwidth, and multi-year storage) so you do not over-engineer a system that fits on one server or under-size a bottleneck.

- **When to pick a Relational Database (e.g. PostgreSQL) over a Key-Value Store**: Pick SQL when your domain has **structured relationships, multi-row ACID transactions, ad-hoc analytical/filtering queries (`JOIN`, `GROUP BY`, secondary indexes on `(agency, status, created_at)`), or strict schema invariants** — for example, bank ledger transfers, hospital appointment booking, or our 311 service-request table where dispatchers filter by agency, borough, status, and date simultaneously.
- **When to pick a Key-Value Store (e.g. Redis, DynamoDB) over SQL**: Pick a key-value store when access is overwhelmingly **single-key lookups/writes (`GET/PUT user_session:{id}` or `timeline:{user_id}`) requiring sub-millisecond or predictable single-digit millisecond latency and effortless horizontal partitioning across nodes**, with no cross-entity joins — for example, shopping-cart state, rate-limiter counters, auth sessions, or precomputed social-feed caches.

### Artifact 1 — Glossary of 10 System Design Terms (Each with a Concrete Example)

| # | Term | Clear Definition | Concrete Real-World Example |
|---|---|---|---|
| 1 | **Latency (p95 / p99)** | The time a single request takes; p95 = 200 ms means 95% of requests finish under 200 ms and the slowest 5% ("tail") take longer. | In our C1 feed test, switching to composite indexes cut mean query latency from 421 ms to 0.10 ms so scrolling feels instant. |
| 2 | **Throughput (QPS / RPS)** | Number of requests or operations processed per second across the system. | NYC 311 averages ~0.12 ticket writes/sec normally (~10k/day) but spikes to ~30 writes/sec during a citywide snowstorm. |
| 3 | **Load Balancer** | Reverse proxy sitting in front of stateless app servers, routing traffic across healthy instances and dropping dead ones via health checks. | An AWS Application Load Balancer distributing `GET /requests/{id}` traffic evenly across three FastAPI containers. |
| 4 | **Read-Through / TTL Cache** | Fast in-memory store (Redis/Memcached) holding hot results for a fixed Time-To-Live so repeated reads skip database work. | Caching a user's top-10 ranked feed for 30 seconds in `TinyFeedRanker`, cutting latency 88× over re-querying SQLite. |
| 5 | **Database Index (B-Tree)** | Auxiliary sorted data structure mapping column keys to row locations, trading slightly slower writes and extra disk for `O(log N)` lookups. | `CREATE INDEX idx_posts_author_created ON posts(author_id, created_ts DESC)` avoiding a 120,000-row table scan. |
| 6 | **Leader–Follower Replication** | One primary DB accepts all writes and streams its write-ahead log (WAL) to read replicas that serve read queries and act as failover standbys. | Sending citizen `POST /requests` writes to PostgreSQL Primary while dispatcher dashboard charts query a Read Replica. |
| 7 | **Sharding (Horizontal Partitioning)** | Splitting one huge table across multiple independent database servers by a shard key (such as `hash(user_id)`). | Partitioning 50 billion chat messages across 64 database shards keyed by `conversation_id` so no single disk fills up. |
| 8 | **Asynchronous Message Queue** | Durable buffer (SQS, Kafka, RabbitMQ) decoupling a fast producer from slower or bursty background consumers with retry + dead-letter queues. | Returning `202 Accepted` on a 311 submission immediately while an SQS worker scores `closure_pipeline.joblib` asynchronously. |
| 9 | **Idempotency** | Property where repeating the exact same request multiple times produces the same system state as running it once. | Passing `Idempotency-Key: <uuid>` on `POST /requests` so a double-tap on a subway cell connection does not create duplicate 311 tickets (preventing the 1,039 duplicates we cleaned in Part A). |
| 10 | **Rate Limiting** | Capping how many requests a user, IP, or API key can make per window (e.g. token bucket) to stop abuse and cascading overload. | Allowing at most 10 ticket submissions per minute per IP on the public 311 web form (`HTTP 429 Too Many Requests` above that). |

### Artifact 2 — One-Paragraph Explanation of One Core Trade-Off (Consistency vs Availability / Latency under Replication)
When a system replicates data across multiple nodes for fault tolerance and read scale, **synchronous vs asynchronous replication forces a direct trade-off between strong consistency and write availability/latency (CAP & PACELC)**. If the primary database waits for every replica to confirm a write before replying `200 OK` (synchronous replication), a user who creates a 311 ticket and immediately refreshes the page on a read replica is guaranteed to see their new ticket (read-your-writes consistency), *but* every write pays cross-network round-trip latency, and if a replica or network link stalls, writes block or fail (sacrificing availability). Conversely, with asynchronous replication, the primary acknowledges the write in milliseconds as soon as its own WAL is flushed — staying fast and available even if a replica lags — at the cost of **eventual consistency**: for a few hundred milliseconds after submission, a read routed to a lagging replica may return `404 Not Found` unless the application pins the creator's own reads to the primary or caches the newly written record in Redis.

---

## C4 — A Repeatable Workflow for System Design

### Artifact in This Repository
- Complete 1-page design document following this exact workflow: [`docs/c4_design_doc_311_triage.md`](c4_design_doc_311_triage.md) (*City 311 Request Intake & ML Triage Service*)

### My 6-Step Repeatable System Design Workflow
Drawing boxes too early leads to solving the wrong problem (for example, adding Kafka shards and microservices for a 10-writes/minute internal tool). I follow a fixed six-step sequence:

1. **Clarify functional scope, actors & explicit non-goals (5 min)**: List who uses the system, the 3–5 core user journeys, and what is *out of scope* so everyone agrees on boundaries.
2. **Pin down non-functional constraints & failure expectations (5 min)**: Ask about read/write peak traffic, latency targets (p95), availability vs consistency requirements, compliance/privacy rules, and acceptable data loss (RPO/RTO).
3. **Record back-of-the-envelope numbers in an "Assumptions & Sizing" table**: Estimate daily rows, peak QPS (`avg × peak multiplier`), read:write ratio, row size, and 1–3 year storage + bandwidth. Recording these numbers explicitly at the top of the design doc means that six months later, when traffic grows 10×, any engineer can check which assumption broke.
4. **Define API contracts & core data schema before infrastructure**: Sketch the 3–4 main endpoints (inputs, outputs, idempotency/pagination) and primary tables + indexes. Data access patterns dictate storage choice, not hype.
5. **Draw the simplest high-level architecture that meets the numbers**: Start with client -> API -> single relational DB + object storage; add caches, read replicas, or queues *only* where Step 3's numbers or isolation requirements prove a bottleneck.
6. **Stress-test failure modes, trade-offs & review**: Walk through "what happens if component X dies or spikes 20×?", document 2–3 explicit trade-offs (and rejected alternatives), and circulate the 1–2 page doc for async comments before writing code.

### Answers to Guiding Questions
- **What do you ask before drawing any boxes?** (1) Who are the actors and what are the exact read/write actions in scope vs out of scope? (2) How many daily users/events do we expect on an average day vs the worst spike of the year? (3) Can a user tolerate 1–2 seconds of stale data on reads, or must reads be strictly consistent? (4) What is the worst-case consequence of downtime vs losing a write?
- **Where do you record the assumptions and numbers you used?** In a dedicated **"Assumptions & Back-of-the-Envelope Sizing"** section near the top of the design document stored in version control (`docs/` in the repository alongside ADRs — Architecture Decision Records), never buried only in whiteboard photos or chat threads.

---

## Sources Cited
1. **SQLite Query Planner & `EXPLAIN QUERY PLAN` Official Documentation** — https://www.sqlite.org/optoverview.html and https://www.sqlite.org/eqp.html (covering B-tree search vs scan, covering indexes, automatic indexes, and temp B-tree `ORDER BY` merges).
2. **GitHub Actions & Branch Protection Official Documentation** — https://docs.github.com/en/actions/using-workflows and https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches (`ci.yml` syntax, dependency caching, `CODEOWNERS`, required status checks).
3. **Google Engineering Practices — How to Do a Code Review** — https://google.github.io/eng-practices/review/reviewer/ (what human reviewers should prioritise vs automated linters).
4. **Martin Kleppmann, *Designing Data-Intensive Applications* (O'Reilly, 2017)** — Chapters 3 (B-trees & indexing), 5 (Replication & read-your-writes consistency), 6 (Partitioning), and Chapter 1 (Twitter home-timeline fan-out on read vs fan-out on write case study, pp. 11–13).
5. **Michael Nygard — Documenting Architecture Decisions & Industrial Design Docs** — https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions and Malte Ubl, *Design Docs at Google* (https://www.industrialempathy.com/posts/design-docs-at-google/).
