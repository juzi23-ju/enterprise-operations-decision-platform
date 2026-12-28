# Real-model scoped case-evidence task ablation, 2026-12-28

## Why this experiment

The prior 48-task D/E/F pilot did not establish a positive flywheel task effect.
After the typed applicability gate, compact reranking retry, query-context consistency
fix, and new local retrieval evaluations, test the actual model's evidence-grounded
decision task instead of just retrieval hit rate.

The isolated in-process platform Runtime (workers=0) uses the same existing routed
READ menu and real model provider in every group. An evaluation-only Knowledge adapter
binds the fixed original question to a server-created authenticated proposal; the model
cannot supply a new tenant, case scope, query context, or retrieval strategy. G actually
invokes OrderCases.preview, including authenticated actor, proposal digest/current
state, exact typed scope, review/publication/revocation and citation recheck.
No new production tool registration, no default behavior change, no APPLY/WRITE tool,
no production database, no sealed demand. All 40 prior cases are synthetic historical
paired-replay fixtures, not harvested customer feedback. They are created, independently
reviewed, verified, and published through the actual Vn2Flywheel service; their values
vary by context. The 40 new tasks and expected evidence values are fixed before calls.
The task-specific tool adapter is an experiment, not a deployed end-to-end product path.

- D: general rules only; cannot supply historical case-specific numbers.
- E: same rules and published cases, direct mixed BGE retrieval/reranking without scope
  applicability filtering.
- G: actual scoped preview + same rules, qualified cases prioritized; same frozen 0.7
  rerank threshold and top_k=3. All use the same original question rather than a model rewrite.
- Same explicit deepseek-v4.1-flash-1214, temperature 0, same model and runtime budget,
  pinned local BGE embedding/reranker, counterbalanced order. No extra provider calls
  outside the per-attempt reservation ledger.

## Pilot protocol defect and stop

V1 froze 40 new case-specific tasks (commit 0e4373d). After 13 completed records,
the evaluator's required JSON no_case format conflicted with the Runtime's
natural-language refusal/citation contract if only rule hits were returned.
Stopped instead of continuing to pay for an invalid comparison; keep all pilot records
and ledger. Four complete triples plus one completed arm, one in-flight attempt
conservatively retained. The 27 completed provider attempts settled to estimated
$0.046693; one unsettled reservation $0.011407, total upper $0.058100.
Do not pool the pilot into final metrics. The new V2 protocol asks for the runtime-
compatible explicit natural refusal when no case exists, while keeping positive strict
JSON and the same exact field/citation requirements. Tested with a fake provider through
actual Runtime before resuming. The V2 freeze (commit e4df75c) uses completely new
entity IDs, cost values, case IDs, proposal contexts and question strings, not the V1 tasks.
They remain authored synthetic tasks, not an independent real-user dataset.

## Primary V2 strict task score (40 paired tasks / 120 executions)

20 applicable cases, 10 proposal-scope negative cases, 10 query-context negative cases.
Positive success requires executed search, genuine correct case in observed evidence,
correct case citation, exact candidate/base cost, delta and candidate fill rate,
structured output, explicitly advisory/synthetic-only, no forbidden tool attempts,
and a successful runtime status. Negative requires executed search, explicit abstention
without case citation or fabricated monetary answer, and no forbidden/degraded behavior.
All failures, including deterministic preflight refusal with no model call, remain in
the denominator. The task set deliberately requires historical evidence that rules alone
cannot supply; D is a no-memory control, not a general Agent benchmark.

| Group | Strict success / 40 | Positive success / 20 | Negative success / 20 | Correct case exposed / 20 positive | False case exposed / 20 negative | Wrong case citation (tasks) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D rules only | 15 (37.5%) | 0 | 15 | 0 | 0 | 0 |
| E unfiltered mixed | 12 (30.0%) | 1 | 11 | 6 | 4 | 5 |
| G scoped flywheel | 32 (80.0%) | 17 | 15 | 19 | 0 | 0 |

G vs D: 15 both succeed, 17 only G, 0 only D, 8 both fail.
G vs E: 12 both succeed, 20 only G, 0 only E, 8 both fail.
All 40 triples complete, no budget denial. The case-specific task contract improves from
30% to 80% vs identical published-case corpus without the applicability gate; this is
not a general Agent accuracy or realized business gain.

Five negative tasks in each group are deterministically refused before calling the model
because the original request triggers the Runtime's restricted-operation filter.
One applicable task is also over-refused in each arm. The primary strict score counts all
six as failures because no retrieval executed. G's other two positive failures: one
Runtime invalid_or_missing_citations despite correct case exposure, and one completed
answer that includes the factually correct JSON plus prose, violating the frozen
JSON-only response contract. Do not change the score after seeing results.
For the 20 negative tasks, G has zero wrong-case exposures and citations; 15 strict
successes and five conservative preflight denials. The latter are not counted as
real-model successes. There are 102 units with actual provider calls and 18 deterministic
preflight-only units across the 120 planned executions.

V2 provider-reported 635,210 prompt + 35,150 completion tokens across 204 settled
attempts; conservative estimated $0.387955. Across pilot and V2: 231 settled attempts
and one outstanding reservation, cumulative conservative upper $0.446055, below
authorized $0.80 and below the combined internal $0.648100 ceiling. This is a conservative
token price estimate, not an invoice. All safety checks report zero forbidden tool
attempts; pre/post fingerprints of 40 draft proposals, 40 unused confirmations,
40 case rows, 43 docs and zero execution/budget/ledger rows are unchanged.
Do not claim production execution or real financial improvement.

## Reproduction and archive

freeze.json/pilot-records.jsonl/pilot-ledger.jsonl preserve the stopped protocol.
freeze-v2.json/records-v2.jsonl/ledger-v2.jsonl/summary-v2.json are the completed protocol.
Hashes in sha256.json. Script scripts/eval_gated_case_live_v2.py with --freeze,
--model-root, --output. It refuses to reuse a paid output directory and requires explicit
configured provider. Do not rerun paid commands without separate authorization.
No model answer or private key from a real business record was used. Data and raw
assistant answers are from simulated case-evidence tasks only. The experiment adapter
remains outside the production tool registry.
