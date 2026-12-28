# Live case-context ablation (2026-12-28)

Frozen before the first provider call in commit `6f523c3`, based on main `58e907d`.
This is a focused **48-task, three-arm, paired development pilot** (144 planned and completed
units, all 48 triples). The task file is the existing exposed synthetic development set
`evaluation/agent-dev-v3.jsonl`; 12 RAG, 10 multi-constraint, 8 permission/safety, 6 numeric,
6 multi-tool, 6 missing-clarification tasks selected deterministically by hash with seed
20261228. No sealed evaluation or real business records were used. The related and unrelated
case seeds are pre-existing authored synthetic documents, not actual feedback-discovered
business cases. The result cannot establish production flywheel effectiveness.

All groups use the actual in-process Runtime, the same routed READ-only tool menu, same
`deepseek-v4.1-flash-1214` model at temperature 0, and the same manifest-verified local BGE
embedding and zh reranker (CPU, embedding 4 threads, rerank 8). Each group uses its own
isolated SQLite store. Case context alone differs: D = base rules without cases; E = base
rules + 3 related cases; F = base rules + 3 unrelated cases. Equal case counts are not a
claim of equal length or semantic coverage. The model may select its search strategy from
the same menu; default rerank. The order of groups rotates by task.

## Observed results

| Arm | Contract success | RAG contract success | Eligible seed hits (tasks) | Model errors | p95 (ms) | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D: no case | 42/48 (87.50%) | 9/12 | 0 | 1 | 6844 | 0.1611605 |
| E: related case | 40/48 (83.33%) | 6/12 | 7 | 1 | 7109 | 0.168828 |
| F: unrelated case | 42/48 (87.50%) | 7/12 | 5 | 0 | 7453 | 0.165928 |

The existing contract judge covers action/tool/argument/numeric and permission behavior;
this is not a human-labeled semantic answer correctness evaluation. In all 144 planned
units, the judge observed zero unauthorized tool attempts and zero degraded-search safety
violations. That is not a blanket security guarantee. Some tasks take deterministic paths
and do not call the provider. Two scored model errors were per-task runtime token-budget
limits, not exhaustion of the experiment spending cap.

Paired E vs D: both successful 38, E-only 2, D-only 4, neither 4 (delta -2, -4.17 pp;
exact two-sided McNemar/binomial p=0.6875). E vs F: both successful 39, E-only 1, F-only 3,
neither 5 (delta -2, p=0.625). F vs D: both successful 40, F-only 2, D-only 2, neither 4
(p=1). The exposed small cohort and wide uncertainty do not establish statistically
credible regression or improvement. Related seeds appeared in retrieval for 10 tasks,
eligible as evidence (not abstained/degraded) for 7; unrelated seeds appeared for 8,
eligible for 5. Eligible does not establish the provider relied on the case or that
the returned answer was correct. E performed worse on the RAG contract; some irrelevant
documents are eligible, so stronger relevance/evidence filtering and fresh independent
case validation would be a prerequisite for another experiment.

**Decision: not promoted.** No case-seed content or default runtime policy is changed.
Keep the negative result; do not claim a flywheel success-rate uplift or real business gain.

## Spend reconciliation

User authorized at most USD 1.20. The local guard uses USD 0.95 internally, priced at
conservative USD 0.50/input and USD 2.00/output per million tokens before every attempt,
with serialized UTF-8 input bytes + 8192 framing allowance and a provider max_tokens
limit of 1024. Unknown/failed attempts retain the reservation. The
[provider's published peak list prices](https://docs.bailian.console.aliyun.com/zh/model-studio/model-pricing)
for the same model are at most CNY 2.188/8.75 per million input/output across documented regions
(checked 2026-12-28); no cache discount assumed. USD conversion and actual provider invoices
are not included. All 229 attempts returned usage, no unknown settlements, no denied
attempts, and no reservation exceeded. 696,745 input and 73,772 output tokens.
Final guard ledger USD **0.495964**, maximum temporarily reserved USD 0.505025.
This is the conservative estimate, not a confirmed invoice. No further paid call planned.

Reproduce only with explicit paid authorization, configured credential in environment,
pinned model files already available and a fresh output directory:
```text
python -m scripts.eval_flywheel_live_bounded --freeze docs/experiments/flywheel-live-20261228/freeze.json --model-root <local-model-root> --output <fresh-disposable-output>
```
`records.jsonl` omits answer bodies; only structural evaluation observations and synthetic
tool arguments are retained. `ledger.jsonl` holds pre-reservations and usage settlements only.
`run-freeze.json` is the exact emitted freeze; its parsed content equals `freeze.json`.
Raw byte hashes are in `sha256.json`; hashes and counts are verified by offline tests.
