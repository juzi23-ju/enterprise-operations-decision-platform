# PostgreSQL platform backend and migration verification (2026-12-28)

## Scope and design

Base `ab18abbaeab482f88bc1631c65c6281920b4a3cd`. Implemented the **actual optional platform
Store** rather than the prior isolated four-table reference schema. The current app remains
single API worker. SQLite stays the default, and existing databases/case data, Aegis runtime
storage, VN2 raw/holdout and actual user credentials were not migrated or modified.

- `OPS_STORAGE=postgres` opts in explicitly; otherwise SQLite remains the actual default.
  Missing/bad configuration fails instead of silently switching engines. Install the locked
  optional group with `uv sync --frozen --group postgres` (psycopg 3.3.10).
- Separate unprivileged application role and explicit maintenance role/DSNs; 24 current
  platform tables with FORCE RLS and tenant policy (sessions through the tenant-filtered
  users relation). Application connections have transaction-local trusted tenant
  context, not a client-supplied tenant field. Unscoped reads are denied/empty and
  unscoped writers fail. Extra permissive policy is detected at startup.
- Bounded lazy connection reuse (16 application connections, 2 maintenance connections
  in this benchmark); explicit BEGIN/COMMIT/ROLLBACK and per-tenant transaction advisory
  locks, with shared/exclusive maintenance exclusion. NUMERIC(20,2) monetary amounts,
  DOUBLE PRECISION timestamps and identity sequences. SQLite-compatible API values
  preserve decimal strings to keep canonical digests intact.
- FastAPI async authenticated context binds the tenant before sync API work; background
  runtime threads bind the trusted actor separately; authenticated internal Aegis callbacks
  and session bootstrap/recovery use explicit trusted maintenance scope. The sidecar does
  not receive PostgreSQL connection strings. This is defense in depth against accidental
  unscoped/cross-tenant queries, not protection from a malicious party who possesses the
  application or privileged maintenance database credential.
- Empty-target-only SQLite offline snapshot importer, read-only source transaction,
  per-table sorted canonical SHA-256 comparison and identity sequence restart, all data
  writes in one target transaction. Source values/credential digests are not exposed by
  the report. A nonempty target is rejected, no automatic overwrite or live cutover.

### Reproduction

Configure two dedicated development PostgreSQL roles and an explicitly empty database.
The maintenance role owns/manages the schema and requires BYPASSRLS; the application role
must not be superuser/BYPASSRLS/owner or a member of the maintenance role. Keep both DSNs
in process environment, never files, commits or user-facing logs.

```text
uv sync --frozen --group postgres
OPS_STORAGE=postgres
OPS_POSTGRES_DSN=<unprivileged app DSN>
OPS_POSTGRES_MAINTENANCE_DSN=<separate maintenance DSN>
OPS_POSTGRES_POOL_SIZE=16
OPS_EXECUTOR=local  # isolated test only; normal Aegis stack uses aegis
python -m operations.maintenance init   # only when intentionally seeding synthetic fixtures
python -m uvicorn operations.main:app
```

For a verified, offline current-version SQLite snapshot and **empty disposable target**
instead of seeding the database:

```text
python -m scripts.migrate_sqlite_to_postgres --source <snapshot.sqlite> --output <fresh-report.json> --confirm-empty-disposable-target
```

The actual PostgreSQL test job uses isolated roles/databases and exercises real API and
migration tests, not merely SQL mocks. Do not use an existing business database for these
tests. Production authentication/secret rotation, operational database topology, migrations
of older schema versions, multi-worker startup recovery, network capacity and production
backup plans are separate work.

## Actual functional verification

- Actual FastAPI local-mode API on disposable PostgreSQL 17.12: authenticated actors,
  tenant-scoped docs, local Runtime background thread, reference tool, simulated order
  preview/confirmation/approval/execution/idempotent replay/receipt and case review/verify;
  cross-tenant raw SELECT and UPDATE blocked, app-role INSERT with forged tenant rejected,
  transaction-local pool reuse, sessions isolated, restart/retained receipt; unexpected
  additional permissive policy refuses startup.
- Offline migration of **24 actual platform tables, 32 synthetic rows** (including session,
  documents, approval/execution, audit and case history) all matching canonical hashes;
  source file unchanged, preserved bearer session, immutable receipt/case result and
  repeat-execution semantics; sequence continuation and refusal of repeated migration tested.
- Actual pg_dump/pg_restore from the migrated test DB (after further synthetic writes):
  **24 tables / 34 rows**, all hashes matching; restored default-deny and tenant isolation
  confirmed. The reference prototype in the earlier V31 document was not counted as this.
- Actual Aegis + platform two-loopback-process test, **13 checks passed**, real local
  Aegis HEAD `5a8b61b4147365430227ae5323f10754cb2ca009`. PostgreSQL on the platform;
  Aegis remains SQLite. Verified reference RAG, idempotency, SSE cursor resume, cancellation,
  callback authentication, cross-tenant denial, budget and restart interruption without
  replay. No third-party model calls: local scripted model fixture only. The first
  worktree run abstained because local neural artifacts were absent; after linking the
  existing manifest-verified models the full 13 checks passed. No model artifacts uploaded.

## Paired load experiment

Both engines exercised the same actual ASGI endpoints and same synthetic fixtures on one
machine, single app worker, 20/50/100/200 offered concurrent client threads, 3 repetitions,
6 cases. Each engine 72 batches / 6,660 measured requests; **144 batches / 13,320 total**.
Setup excluded. Engine order alternated by repetition and case; local PostgreSQL was a
real Docker loopback service, SQLite was local disk. The pair data were run before the
additional startup-only policy-shape and unscoped-write checks; the workload itself used
authenticated scope, and the final integration suite reverified the tightened guards.

Each engine: 228 expected approvals / 882 budget rejections, 12 first approvals / 1,098
duplicate-approval conflicts, 1,110 duplicate executes -> 12 actual simulated effects,
1,110 stale requests correctly rejected and 12 stale withdrawals restore the full budget,
555 cross-tenant requests denied, 1,110 fault-after-effect retries -> 12 actual effects
(one per batch), 72/72 invariant checks. No real procurement, network-client production
benchmark, actual provider calls, distributed or multi-worker capacity claims.

| Offered threads | SQLite pooled P95 (ms) | PostgreSQL pooled P95 (ms) | SQLite median batch req/s | PostgreSQL median batch req/s |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 440.501 | 158.943 | 56.76 | 162.32 |
| 50 | 1365.798 | 323.926 | 41.86 | 176.30 |
| 100 | 1134.418 | 558.129 | 67.69 | 186.41 |
| 200 | 1473.350 | 1142.874 | 123.51 | 208.92 |

At 200 threads, median batch throughput +69.15%, pooled request P95 -22.43%. Pooled latency
combines the same six heterogeneous scenarios and three repeats; median batch throughput
is the median of the 18 batch rates at that level (not peak QPS). Not every scenario
improved: fault-after-effect median throughput 155.34 -> 146.68 req/s, even though P95
1241.03 -> 1210.57 ms. No attempt to hide that regression. Budget competition median
P95 1898.42 -> 894.27 ms and 65.95 -> 207.96 req/s, but workload-specific only. Full case
breakdown in `pair-summary.json`; raw samples in `pair-raw.json.gz` verified by SHA-256.

The 16-connection reference pool is deliberately simple and bounded. Per-tenant writes
serialize to preserve preexisting transactional invariants; distinct tenants may use
independent locks. This experiment is a single-tenant contention suite with cross-tenant
read denial; it does not prove cross-tenant throughput scaling.

## Acceptance boundaries

Default SQLite suite: 842 passed, 2 PG opt-in tests skipped in that run (both explicitly
run and passed against actual PostgreSQL), 2 independent browser E2E passed, both JS UI
checks passed. Further evidence tests are added to the archive. GitHub CI has explicit
PostgreSQL service job as well as default SQLite checks. No production deployment or
migration of the user's database; no Aegis storage migration; no claims of 500-client or
multi-process application capacity. Actual results and prior negative LoRA/flywheel
conclusions remain unchanged.
