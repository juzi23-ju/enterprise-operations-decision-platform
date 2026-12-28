# V6 offline structured slot-pointer pilot — frozen protocol

Goal: address the V5 gap between topic classification and complete business parameter extraction.
Two from-scratch matched local Qwen3-0.6B/1.7B LoRA trials. Candidate enumeration derives from
literal input spans (canonical entity/date/number values), stable hash-ordered choices, includes
explicit missing zero. No gold is included in the options; no generative fabrication of values.
The model predicts A/B/C/E/U then selects each typed field by a one-token constrained choice.
The primary measurements are end-to-end exact Intent and all safe supported fields exact. A
separately labeled oracle-route diagnostic evaluates slot selection with known topic, never used
to compute end-to-end success.

Train 32 authored template families x 8 forms = 256 messages, 796 original labels + 4 deterministic
training-only repeats = 800 label supervision instances. Fresh cohort 24 separately authored
families x 8 forms = 192 messages, different entity ranges, date renderings and context wording.
Include omitted parameters, distracting page/entity/date/quantity values, explicit negation,
unsafe suffix, compound and OOD topics. Normalized cross-split exact overlap zero, maximum
template similarity 0.7619. Same author synthetic development experiment, not real-user blind
test. Freeze before any inference. Preserve all sample outcomes.

Fixed seed 20261229, BF16, 100 steps batch1 accumulation8, q_proj/v_proj rank16 alpha32
dropout0.05, AdamW lr1e-4, clip1.0. No downloads, no old adapters, no paid model API. Exact token
budget reported per model. Watchdog and GPU resource checks; checkpoint each 25 steps. Evaluate
base before training; only final checkpoint evaluated on fresh cohort. No post-result tune.

Compared arms: existing layered rule, restricted-choice base and LoRA, rules-first **non-executable
preview** fallback, and conservative authority shadow that cannot upgrade the original rule to
read. Rule-authorized proposals never changed based on preview. Hard structured schema and
field constraints checked. Score missing fields, OOD/unsafe proposals and actual read-coverage
versus gold, model latency/VRAM and confidence limits. An offline preview, even if matched,
never grants execution/identity/approval authority. No online promotion from synthetic results.
