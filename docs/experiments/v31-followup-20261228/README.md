# V31 follow-up: simulated business invariants, PostgreSQL reference, and case lifecycle

## Frozen scope

Baseline code: `b40edee8f8d365787c7dcaf5bf607dc255a33656`; candidate builds on merged V5 (`e67fca24f002507e167e238fa8dbfd2e7107140f`). No official sealed demand, real procurement, credentials, or paid model calls were involved in these local trials. No default runtime or retrieval configuration was changed. SQLite remains the actual platform storage.

## Business write invariants (actual FastAPI endpoints, isolated SQLite)

20 / 50 / 100 / 200 offered concurrent client threads, 3 repetitions per level, 6 cases, 72 batches and 6,660 measured requests **per arm**. One ASGI TestClient app, not network, distributed workers, database capacity, or a real model. Setup and the additional stale-reject request are excluded from the measured request totals. Each case uses a fresh synthetic DB and authenticated roles. The baseline and fixed raw archives are SHA256-checked by the evidence test. The baseline's `invariant_pass` field did not judge the stale-reject response; the explicit audit below captures the failed withdrawal.

| Case | Fixed outcome across 12 batches |
| --- | --- |
| Competing approvals | 228 approved, 882 denied for insufficient synthetic budget; 19 approvals per batch and EUR 0.25 left |
| Duplicate approvals | 12 approved, 1,098 expected conflict; one reservation per batch |
| Duplicate execution | 1,110 successful responses; 12 total effects, one per batch; same execution ID within each batch |
| Stale state | 1,110 stale executions rejected, zero effects; 12 subsequent withdrawals successful, all balances restored to EUR 100 |
| Tenant isolation | 555 authorized reads and 555 cross-tenant 404 responses |
| Fault after effect | 1,110 retries converge; 12 total effects and 12 charges, one per batch |

Baseline stale cleanup: 12/12 withdrawal attempts returned 409, leaving EUR 94.75 reserved. Fixed: 12/12 return 200, release once, zero effects. Deterministic fault injection additionally reproduced two untested race windows: updating business state after claim did not stop effects, and reconciliation could mark a claim failed/release the reservation while the old claimant still wrote an effect. All three new tests first failed, then passed after moving version checks into write transactions, fencing the live claim inside the effect transaction and allowing invalidation of stale approvals. No model authority was expanded. Raw P95/P99 timings are descriptive and depend on this machine; no throughput improvement claim.

Reproduce candidate: `python -m scripts.bench_vn2_write_invariants --output logs/v31-fixed.json --levels 20 50 100 200 --repeats 3`. The earlier baseline script used the same cases but recorded rather than judged withdrawal. The baseline raw observations are retained in its archive. Commands rely on the existing project environment. The PostgreSQL reference script additionally requires psycopg 3. 500 concurrency not tested; no multi-worker or real-provider load test.

## PostgreSQL 17.12 reference schema only

A fresh disposable Docker container with a loopback-only random port, cached official postgres:17-bookworm image, and random throwaway credentials. 16 reused psycopg connections, 50 client worker threads: 100 competing approvals -> 19 approved / 81 rejected; 200 repeated executions of one approved proposal -> 1 effect / 199 conflicts. NUMERIC balance A 0.25, B 100.00, one charge, 19 reservations. Non-superuser/NOBYPASSRLS role, FORCE RLS, transaction-local tenant context: cross-tenant Select zero, cross-tenant Insert denied, no tenant context denied, pooled connection reuse verified without identity leakage. pg_dump/pg_restore into a second isolated database reproduced 101 proposals, 20 ledger records, one effect and EUR 0.25. A second attempt on the populated reference database was deliberately rejected. Temporary container stopped and removed; no existing DB modified.

Reproduce only against a **fresh disposable** PG instance: `python -m scripts.bench_pg_isolated_reference --confirm-disposable --output logs/v31-pg.json`, with `XY_PG_PORT`, `XY_PG_PASSWORD`, `XY_PG_APP_PASSWORD` set in the process environment. It hard-rejects nonempty public schema and an existing app role. This is a mechanism proof using a small reference schema, NOT an implementation of a PostgreSQL Store, migration, real app RLS, real driver-pool benchmarks, production backup, or distributed capacity. Full migration and actual multi-worker integration remain open.

## Feedback flywheel (three rounds, synthetic)

12 fixed marker queries, four independent fixture case reviews per round. Each round publishes two gate-passing cases, rejects one safety-failed case and one manually rejected case. Published exact marker match counts 2 -> 4 -> 6 on the same 12-query set; this reflects corpus growth, not improved model intelligence. No unapproved case matched by exact ID; cross-tenant results zero. Revocation hides the old document and invalidates its citation. Fixture backtest costs are synthetic inputs, not real improvements. No cloud-provider or actual business gain claim. Reproduce: `python -m scripts.bench_vn2_flywheel_rounds --output logs/v31-flywheel.json`.

## V31 gap checklist, as of this run

- P0: archived baseline and evidence; remote main/CI are the source of truth.
- P1: Harness owns runtime/retry/recovery/SSE; business platform owns authorization, digest, synthetic budget, approvals and effects; this run tightened the business boundary.
- P2A: local Qwen3 0.6B/1.7B equal-token LoRA V5 ran; routing improves, safety and complete slot intent do not meet promotion gate. No candidate deployed.
- P2B: PostgreSQL reference schema checks passed; actual platform migration, full RLS, driver pooling, restore and multi-worker integration remain open.
- P3A: direct RAG component and candidate-pool ablation archived separately; default unchanged and fresh author-generated cohort is not independent blind.
- P3B: 72 batches per baseline/fixed arm, 20–200 offered concurrency; no 500-client, real model, network or distributed test.
- P4: actual gate/publish/revoke lifecycle tested over three synthetic rounds, no demonstrated causal model or business benefit. Further paid paired provider evaluation requires its own cost cap; no new paid call in this run.
- P5: earlier V8 193/200 paired synthetic development tasks; this is not a fresh post-V5 or post-concurrency-fix real-model evaluation.
- P6: official simulator parity 4,334 and cross-domain procurement read-only demo already evidenced. Official candidate cost +21.63% and historical service gate failure remain adverse; no new sealed replay or strategy tuning.
- P7: Harness unchanged, main b0a5adacd47b431119a033edcf4406b351d9fa4a. No measured necessity to migrate Harness storage or add Redis/Kafka.

Keep these limitations in résumé. Do not describe synthetic fixtures, isolated PG prototype or LoRA route accuracy as production results or deployed capabilities.

Subsequent opt-in actual platform backend, migration and paired load are documented in [PostgreSQL platform follow-up](../postgres-platform-20261228/README.md); the reference evidence above remains historical.
