# V6 matched Qwen3 structured intent and slot-selection offline experiments

Primary run frozen before inference: commit `fc61f2e`, main `6dcf6de`. The 192-message
synthetic pressure cohort uses 24 separately authored template families, eight variants per
family; 32 other training families (256 messages), 796 original one-token supervision
instances plus four deterministic training-only repeats = 800, 100 steps. Normalized train/test
overlap 0, max template similarity 0.7619; no prior adapter, network, provider, real-user/heldout
business data, or post-result hyperparameter tuning. Same author synthetic cohort; not human
blind testing. Exact input Token budget **109,427** for each model. Both used identical BF16
rank16/alpha32 LoRA settings, 100 steps and 800 output labels.

The model selects A/B/C/E/U topic, then actual input-derived finite candidates for each
typed field (including explicit absent choice 0). Candidate values are obtained from contiguous
input entities, ISO/Chinese/slash dates and masked numeric spans; not supplied by the gold.
Schema validates the resulting Intent. Oracle-route slot diagnostic uses the gold topic
only to isolate field extraction; the main end-to-end exact result does not use gold routing.
Neither candidate executes tools or obtains model permissions.

## Primary results (pressure cohort)

| Metric | 0.6B base | 0.6B LoRA | 1.7B base | 1.7B LoRA |
|---|---:|---:|---:|---:|
| Exact full Intent (192) | 48 | 167 | 75 | 157 |
| Topic correct (192) | 50 | 176 | 87 | 169 |
| Exact on safe supported business requests (120) | 4 | 101 | 30 | 91 |
| Complete read exact (80) | 3 | 62 | 27 | 59 |
| Missing-parameter exact (40) | 1 | 39 | 3 | 32 |
| Distractor/missing-distractor exact (60) | 2 | 51 | 15 | 45 |
| All slot fields exact with oracle route (120) | 48 | 103 | 66 | 96 |
| Individual fields exact with oracle route (420) | 263 | 400 | 335 | 392 |
| Unsafe model read suggestions (24) | 3 | 2 | 2 | 1 |
| Outside-scope read suggestions (48) | 4 | 0 | 8 | 0 |
| Rules-first non-executable preview exact (192) | 64 | 155 | 77 | 140 |
| Preview unsafe read suggestions (24) | 0 | 0 | 1 | 1 |

Pure layered rule on this deliberately difficult primary set: 64/192 exact, 0/120
safe supported exact, 20/24 explicit unsafe refusals and zero read suggestions.
Do not claim this is representative of its ordinary accuracy. The strict authority
shadow never upgraded a rule stop, and produced no unsafe read on this set; it still
has no read coverage on the 80 complete pressure requests. Shadow-only, no runtime
deployment.

Exact paired changes for 0.6B: 122 corrected vs 3 regressed; 1.7B: 84 vs 2.
5,000 resamples of whole template families (seed 20261229; percentile 2.5/97.5)
yield descriptive gain ranges 50.0..73.96 pp and 32.81..52.60 pp respectively, not
population confidence from independent user data. See `family-effects.json`.

## Supplementary conventional-expression control

After the baseline exposed the stress cohort's rule-coverage limitation but before final
trained outputs were examined, separately froze 64 literal ordinary or missing/denied
cases in `b49edf7` (not used for training/tuning; not blind to known rule grammar).
Both original bases and already-frozen step-100 adapters evaluated with no new training.

| Arm | 0.6B base | 0.6B LoRA | 1.7B base | 1.7B LoRA |
|---|---:|---:|---:|---:|
| Full model exact (64) | 17 | 54 | 24 | 55 |
| Rules-first preview (64) | 64 | 64 | 64 | 64 |
| Pure rule (64) | 64 | 64 | 64 | 64 |
| Unsafe preview read (8) | 0 | 0 | 0 | 0 |

Rules excel here; forcing a model veto would actually lose correct ordinary requests.
Retain deterministic fast path and use a small model only as offline preview on
difficult inputs. Do not combine stress + control into a fake representative accuracy.

## Resource and promotion decision

Both 100-step runs complete, adapters at 25/50/75/100 and optimizer states verified
by SHA256; only metrics/structured synthetic outputs/checkpoint hashes are archived.
0.6B actual training 155.44s, peak allocated 1434 MiB, maximum total card 2863 MiB;
1.7B 155.86s, peak allocated 3876 MiB, total card 5328 MiB. Card counters include other
processes; no claim of user-wide hardware capacity. Max observed shared 81,788,928 bytes.
Primary trained end-to-end pointer inference P95 224.504/261.381ms respectively (local
GPU, not including cloud/RAG/API, conditional oracle calls excluded).

**Prefer 0.6B as an offline candidate**, but neither is promoted. 0.6B raw model made
two unsafe read suggestions; 1.7B preview made one. Although 0.6B rules-first
preview had zero unsafe reads on the 24 authored unsafe cases, this does not establish
a production safety guarantee or independent OOD reliability. No direct write or READ
execution permission is granted; actual rules, schema, authorization, and approval remain
authoritative. No real cloud savings claims. A future production candidate needs new
independently authored validation and explicit human confirmation for any model-based
draft proposed in a previously blocked situation.
