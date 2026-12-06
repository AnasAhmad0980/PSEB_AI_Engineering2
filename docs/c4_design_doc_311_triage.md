# Part C4 Artifact — One-Page System Design Document: City 311 Request Intake & Triage Service

**Author**: Anas Ahmad (`23pwbcs0980`) | **Status**: Draft for Review | **Date**: 2026-12-06

---

## Step 1 — Clarifying Questions & Requirements (Asked Before Drawing Any Boxes)
- **Functional requirements**:
  1. Residents submit non-emergency service requests (category, description, GPS/address, optional photo) via Web, Mobile App, or Call-Centre agent UI and immediately receive a `request_id` + estimated 24-hour resolution likelihood.
  2. Agency dispatchers view a filterable queue of open tickets for their agency (`NYPD`, `HPD`, `DSNY`, `DOT`, etc.), sorted by priority and age, and update ticket status (`Assigned`, `In Progress`, `Closed`).
  3. Residents can look up their ticket's live status by `request_id` or account.
- **Out of scope (Non-goals)**: Emergency 911 voice dispatch, internal crew payroll/scheduling, and public bulk CSV analytics exports (served separately by a nightly read-replica pipeline).
- **Non-functional targets**: Intake write availability **99.95%** (residents must not lose reports during storms); `POST /requests` p95 latency **< 300 ms**; status read p95 **< 150 ms**; zero lost accepted tickets (**RPO = 0**, **RTO < 15 min**).

## Step 2 — Back-of-the-Envelope Capacity & Recorded Assumptions
*(All numbers recorded here so reviewers can audit sizing if city population or photo rules change.)*
- **Daily volume**: ~10,000 requests/day normal (matching NYC 311's ~9k–12k/day in our dataset) -> average **0.12 writes/s**; severe storm/blizzard surge **20×** concentrated in 2 hours -> **~30 writes/s peak**.
- **Read:Write ratio**: ~25:1 (residents refreshing status + dispatcher dashboards) -> **~750 reads/s peak**.
- **Storage**: Metadata row ~2 KB -> `10,000 × 365 × 2 KB ≈ 7.3 GB/year` in PostgreSQL (tiny — fits comfortably on a single primary + replica without sharding!). Optional photos (~30% of tickets × 1.5 MB) -> **~1.6 TB/year** in Object Storage (S3), never inside PostgreSQL.
- **ML Triage SLA**: `closure_pipeline` inference takes **< 8 ms/row** on CPU, so scoring can run asynchronously on a worker without blocking intake if the model service hiccups.

## Step 3 — High-Level Architecture & Data Flow
```
[Web / Mobile / Agent UI]
          |
          v  (HTTPS)
  [API Gateway + Rate Limiter]  ---> [Object Storage (S3)] (pre-signed URL for photos)
          |
          +---> GET /requests/{id} ---> [Redis Cache (TTL 60s)] ---> [PostgreSQL Read Replica]
          |
          +---> POST /requests -------> [Intake API Service]
                                               |
                         1. Transactional write + outbox row
                                               v
                                     [PostgreSQL Primary (Multi-AZ)]
                                               |
                         2. Outbox relay publishes `request.created`
                                               v
                                       [Message Queue (SQS)]
                                         /               \
                                        v                 v
                        [ML Triage Worker]               [Agency Router & Deduplicator]
                   (runs closure_pipeline.joblib,     (flags same-address/type duplicates
                    writes prob_24h back to DB)        within 15 min, pushes to agency queue)
```

## Step 4 — Core Data Model & API Sketch
- **PostgreSQL tables**:
  - `service_requests(request_id BIGSERIAL PK, created_at TIMESTAMPTZ NOT NULL, agency VARCHAR(16), complaint_type VARCHAR(80), descriptor VARCHAR(120), borough VARCHAR(20), lat DOUBLE PRECISION, lon DOUBLE PRECISION, status VARCHAR(20) NOT NULL, prob_closed_24h REAL, photo_s3_key TEXT)`
  - Indexes: `(agency, status, created_at DESC)` for dispatcher queues; `(borough, complaint_type, created_at DESC)` for duplicate detection.
- **Key endpoints**:
  - `POST /v1/requests` (`Idempotency-Key` header prevents double-taps on flaky mobile networks — directly addressing the 1,039 duplicate submissions we found in Part A!).
  - `GET /v1/requests/{request_id}` and `PATCH /v1/requests/{request_id}/status` (optimistic locking via `version` column so two dispatchers do not overwrite each other).

## Step 5 — Key Trade-Offs, Failure Modes & Review Risks
1. **Relational DB (PostgreSQL) over NoSQL**: At 30 writes/s peak and 7.3 GB/year, horizontal write sharding is unnecessary; ACID transactions + rich `WHERE agency = ? AND status = ?` indexing + transactional outbox prevent ghost tickets.
2. **Async ML scoring via queue vs synchronous inline scoring**: If the ML worker crashes or is redeploying, `POST /v1/requests` still succeeds in <100 ms with `prob_closed_24h = NULL` and backfills within seconds once the worker recovers (availability of citizen intake beats immediate ML score).
3. **Cache invalidation**: Status updates explicitly `DEL request:{id}` in Redis in addition to the 60-second TTL, bounding stale status reads after closure.
