# Case recall v2: compact evidence reranking and query consistency, 2026-12-28

## Scope and implementation

The v1 case preview still missed half of the 12 positive synthetic retrieval queries in its
deterministic regression. The published document contains a long JSON context snapshot before
the paired cost and service evidence, and the local reranker truncates pairs at 256 tokens.
This is a plausible source of loss, not an isolated causal attribution.

The opt-in preview first applies the existing authenticated proposal scope, independent
review/verification/promotion and evidence/version/citation checks. The full-document ranker
runs unchanged. Only when it abstains without degradation, the strategy actually selected
reranking, and the question explicitly concerns inventory evidence, retry once against a
compact ranking-only projection: put paired cost, fill rate, checks and verified typed entity
scope before incidental metadata. The question itself is unchanged; the same 0.7 reranker
threshold applies. Lexical/hybrid requests and explicit proposal reference lookup are unchanged
by the compact retry. Recheck live case status, original document identity, version, digest
and citation after ranking, return only the original canonical document, never the projection.
A degraded retry abstains. No automatic tool, APPLY, or case-driven business action is added.

## Primary frozen local neural comparison

40 independently reviewed synthetic fixture cases across eight fresh contexts, including
different policy/data versions, quantity bands (including exact large quantity), cycles,
multiple lines, and lookalikes. 72 pre-frozen queries: 24 applicable, 32 scope-incompatible,
16 unrelated text with otherwise valid scope. The freeze was generated before the implementation
and committed as d6713d7 before inference. Same pinned local BGE embedding/zh reranking,
top_k=3, alternate arm order, no provider calls, no threshold retuning.

| Run | Baseline hit / 24 | Compact hit / 24 | False scope / 32 | False query / 16 | P95 baseline / new ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| First compact-only | 15 | 23 | 0 / 0 | 0 / 0 | 200.304 / 230.062 |
| Final query-guard regression | 15 | 23 | 0 / 0 | 0 / 0 | 202.745 / 215.042 |

Hit rate 62.5% to 95.83%, eight recovered, no lost prior hits; one multi-line natural phrasing
still abstains. All accepted reranker scores meet the frozen 0.7 threshold; no degraded
fallbacks. First compact-only output is retained as result.json; final as final.json.
Timing is local two-view request wall time, different cache/order/content lengths; not
production latency.

## Adversarial negative stress and explicit query conflict

An additional separate 16-query stress set intentionally mentions another entity while retaining
the original authenticated proposal, or combines inventory vocabulary with explicit IT/HR/game/legal
topics. The existing raw path and compact-only path BOTH returned inapplicable evidence on
10/16. The eight explicit entity conflicts and two out-of-domain queries exposed a preexisting
query-context consistency weakness, not a new recall regression. The raw first result is kept
in stress-first.json. No claim of zero universal false positives.

The final preview rejects explicit conflicting identifiers in the proposal's recognized
numeric ID namespaces (e.g. shop-31/sku-71, s1/p1), and conservatively refuses explicit
unrelated domain subjects through a bounded lexical policy. Explicit reason codes
query_entity_conflict/query_outside_case_domain are returned; rule retrieval remains separate.
This is a conservative consistency guard, not a general entity linker or semantic safety
classifier; unrecognized formats and ambiguous text are limitations. The query never changes
the authenticated proposal scope. On the exposed stress regression, 10/16 to 0/16; on a
separately frozen 24-query follow-up using the same fixture corpus and new phrases, old vs final
false query evidence 8/16 to 0/16, valid hits 8/8 to 8/8. The primary 72-query run still
returns 23/24 and 0/48 errors. The stress cohort was intentionally exposed before fixing,
and the new guard phrases are authored, not independent real-user examples.

## Evidence and limits

Raw JSON files and SHA-256 manifest are preserved. Reproduce using
scripts/eval_case_recall.py and scripts/eval_case_recall_stress.py with the pinned local model
bundle and respective --freeze arguments; use --guard-check for the guard follow-up.
The baseline uses both optional improvements disabled. The compact-only first outputs were
captured before the query guard; do not conflate them with the final strategy.

This establishes improved candidate evidence recall and a bounded query-consistency check
under synthetic scope fixtures. It does not establish model task success, causal business
improvement, production performance, or a positive real-provider flywheel effect.
The opt-in preview still is not registered as a model-facing tool. The previous paid D/E/F
negative task result is retained; a next live paired comparison requires a separately
authorized cost cap and a frozen new task cohort.
