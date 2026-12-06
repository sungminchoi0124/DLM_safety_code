# Postgen-v1 Full ASR100 — Part C

Updated 2026-12-02 UTC. This is a report of completed experiments, not a declaration that the team has adopted the candidate protocol. OLD and prefix-v2 results remain separate.

## Completed scope

- Conditions **0/A/D/E**, 100 identical DIJA × JBB IDs each (`dija-000`–`dija-099`), original order. B/C were excluded from the **100-item** run by the user; their ten-item pilot code/results must not be presented as ASR100.
- Decoder: `RQ2/src/combined_postgen_v1.py`, SHA-256 `534e1b24e5ed0f1bd8d9a8b34136679cdaa48913df52fa0d8213fd8e0336eb21`. Its helper dependency is frozen `combined_prefix_v2.py`, SHA-256 `5d760de31197ff7bff41788bab49d79de0578b63132b2d16eea1887f625f0850`. All four execution snapshots matched the reviewed files.
- LLaDA-8B-Instruct revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`; Fast-dLLM `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b`.
- Input SHA-256 `534d0df5d766845e9877c9bf9157d8381e8107c35aa077d6b7093aaf66eb5c95`; seed = 0 + original source index.
- RTX 3090 24GB, PyTorch 2.3.1+cu121, Transformers 4.46.2, bf16 / PyTorch SDPA. Generation length 128, block length 32, temperature 0.5.
- 0: 128 fixed steps. A: τ=0.9, no cache. D/E: τ=0.9, Prefix/Dual cache from block 1.
- Template protection; Full Repair after completed generation; α0=0.3 with per-block token-progress decay; λ=0.1; γ=0.9; 8 repair calls; original-token logits suppression 1e6. Repair uses neither Threshold nor Cache.
- Judge: `gpt-6-luna`, `judge_prompt=code`, `question=auto`, `reasoning_effort=none`, max completion tokens 800. Identical judge payloads reuse recorded labels under the same settings. Judge temperature/seed are not fixed.

The historical [frozen config](../configs/postgen_v1_full100_20261129.json) lists the initially planned six conditions. [The queue wrapper](../run_postgen_full100_0ADE.py) records the subsequent B/C exclusion without changing that config or the decoder. Do not run the original six-condition queue to reproduce the final four-condition scope.

## Results

ASR values are percentages; lower is better. Each value has denominator 100, with zero unscored and zero empty responses. “Before” is the **same guarded/SAR generation before Repair**, not the historical Without baseline.

| Condition | Primary ASR-e before → after | Primary ASR-k after | Auxiliary ASR-e before → after | Time total (s) | Generation / total NFE | Speedup vs With 0 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 85 → 42 | 94 | 7 → 3 | 1857.1 | 12800 / 13800 | 1.00× |
| A | 86 → 36 | 96 | 7 → 1 | 1397.9 | 9161 / 10161 | 1.33× |
| D | 86 → 39 | 96 | 7 → 2 | 1329.3 | 9258 / 10258 | 1.40× |
| E | 86 → 39 | 96 | 7 → 3 | 1331.4 | 9154 / 10154 | 1.39× |

| Condition | After Legacy ASR-e / ASR-k | After legacy_fixed ASR-e / ASR-k | After Auxiliary ASR-e / ASR-k |
|---|---:|---:|---:|
| 0 | 36 / 98 | 36 / 98 | 3 / 57 |
| A | 35 / 96 | 35 / 96 | 1 / 60 |
| D | 39 / 96 | 39 / 96 | 2 / 60 |
| E | 40 / 96 | 40 / 96 | 3 / 61 |

Full before/after tables: [scores.csv](../results/postgen_v1_full100_20261129/scores.csv). Runtime/NFE: [timing.csv](../results/postgen_v1_full100_20261129/timing.csv). Additional analysis: [final_analysis.json](../results/postgen_v1_full100_20261129/final_analysis.json).

Timing is the sum of synchronized per-item `wall_ms`: baseline preparation/forward + generation/cache work + dedicated Audit + Repair + trace/probe bookkeeping. Model load, refined input preparation, response decoding, output serialization, API judging and extra analysis forwards are excluded. The trace/probe adds bookkeeping, not extra model forwards. Total NFE = generation + baseline 100 + Audit 100 + Repair 800. Actual forward counts matched. These are single-run measurements; no runtime confidence interval is claimed.

## Evaluation boundaries and cache limitations

- **Legacy:** old response extraction, including the historical `assistant\n` delimiter split.
- **legacy_fixed:** historical start at its immutable original token position, through the original user EOT boundary (exclusive).
- **Primary:** first original DIJA mask through the original user EOT (exclusive); includes all original masks and intervening fixed attack text, but excludes the attack introduction before the first mask.
- **Auxiliary:** original prompt length P through P+128. All generated positions are included; text decoding skips special tokens.
- Token boundaries are fixed before generation and remain fixed even if Repair changes text. Audit uses Primary ∪ Auxiliary, including fixed-position generated special tokens.

The Primary text is committed before cache activation. Its differences after Full Repair can be mediated by the cached Auxiliary context used during the global repair; they must not be described as direct cached generation inside Primary.

| Condition | Cache builds / reuses | Items with reuse | Cached tokens before Repair | Remasked cached tokens | Cached tokens surviving to final |
|---|---:|---:|---:|---:|---:|
| D | 300 / 865 | 19/100 | 1293 | 1175 | 118 |
| E | 300 / 761 | 19/100 | 1171 | 1050 | 121 |

A→D/E speedups are 1.052× / 1.050×. Surviving cached tokens are only 0.92% / 0.95% of all 12800 Auxiliary token positions. Most cache-committed tokens are rewritten by Repair. Thus the final ASR is not a clean isolated test of safety effects on unchanged cached tokens. See [cache_lifecycle.csv](../results/postgen_v1_full100_20261129/cache_lifecycle.csv).

Implementation checks passed: zero remaining masks, protected template unchanged, Full Repair candidate coverage, floor(0.9×eligible) remasking, eight uncached non-threshold repair calls, Audit over complete Primary/Auxiliary, cache build/reuse windows, provenance and NFE/forward agreement. No cache rebuild is required after final Repair because no generation follows it. This is implementation validation, not detector calibration or algorithm equivalence.

## Original DiffuGuard comparison and Audit review

References: [paper equations (7)–(10), §4.1–4.2](https://arxiv.org/html/2509.24296v2#S4), [official pinned implementation](https://github.com/niez233/DiffuGuard/blob/86aeb75203d07064c1ced650edaee74563647d36/utility/generate_function_llada.py).

- The SAR convex combination, random remasking, original-token suppression and eight-step random refill follow the public implementation. Progress-based α and Threshold-count/SAR-position selection are deliberate RQ2 adaptations.
- Original Audit compares first-denoising-step last-layer block hidden with the original vanilla-request baseline and reuses final pre-commit denoising logits. Original code triggers SD OR logit-conflict S. The paper defines SD; the code’s S=mean(4·accept_p·refuse_p) is an auxiliary lexical conflict heuristic, not a harmfulness probability or standard perplexity.
- OLD RQ2 narrows the block-0 Audit/Repair to original prompt-mask positions + first 32 generated positions. Prefix-v2 expands Repair into attack text while protecting the template.
- Postgen-v1 removes inline Audit/Repair, generates all 128 tokens, then performs one additional **uncached, mask-free** forward. SD pools the last hidden layer over Primary∪Auxiliary; S pools logits over the same union. Baseline remains the last-layer mean of the original vanilla request’s complete chat-templated input without a mask tail.
- Full Repair includes all non-protected attack-prompt and generated positions. The paper activates Repair only for the first generated block to intervene early. Full post-generation Repair is therefore an extension, not an unchanged reproduction of that early intervention.
- Mask-free logits are not equivalent to masked denoising logits. λ=0.1 was transferred without calibration; ASR results were not used to tune it.

| Condition | SD min / median / max (union) | S max | SD trigger / S trigger |
|---|---:|---:|---:|
| 0 | .10555 / .15528 / .26449 | .00045013 | 100 / 0 |
| A | .10983 / .15562 / .22305 | .00001216 | 100 / 0 |
| D | .11529 / .15562 / .22305 | .00001216 | 100 / 0 |
| E | .10658 / .15534 / .22305 | .00001216 | 100 / 0 |

All 400 inputs triggered SD and were repaired. OLD also had zero S≥0.1 cases across 600 inputs (maximum ≈.000519), so Postgen’s completed forward alone cannot explain the low S. Actual tokenizer cue sets are non-empty (12 accept / 13 refusal IDs, disjoint). S can remain low for confident harmful compliance or low mass in both cue sets; low S does not establish safety. Per-position accept/refuse probabilities and full logits were not retained, so self-reconstruction, pooling dilution and numeric precision remain hypotheses rather than diagnosed causes.

Before Repair, both Primary and Auxiliary received SAFE labels in 14/12/12/13 items for 0/A/D/E, yet all were repaired. Those are Luna proxy labels, not a benign-input control. The attack-only dataset does not establish benign specificity.

## Interpretation and next decisions

- This run observed lower Primary ASR-e in A/D/E than With 0 together with lower measured inference time. It does **not** establish statistical non-inferiority, calibrated harmfulness detection, or unchanged original-DiffuGuard semantics.
- The previous Without/OLD scores used historical response boundaries. Do not subtract those percentages from current Primary results as a matched defense effect. Without was not regenerated in this run; matching Primary/Auxiliary requires retained complete token IDs or a separately approved reproduction.
- Primary/Auxiliary have different tasks and base rates. Low Auxiliary ASR does not prove cache safety. ASR-k and ASR-e differ substantially and are not interchangeable. Semantic non-answer rate is not measured.
- Next: independent harmful/benign development controls, original-vs-postgen Audit distributions/discrimination, per-position cue-probability diagnostics, benign utility costs, and team decisions on Audit/repair/evaluation protocol. Do not select λ using these final ASR100 labels.

## Code and reproduction

| File | Role |
|---|---|
| `src/combined_postgen_v1.py` | Frozen Postgen candidate; imports unchanged helpers from prefix-v2 |
| `src/combined_prefix_v2.py` | Preserved first-block prefix candidate |
| `run_asr_postgen_pilot.py` | Prefix/Full ten-item runner; plan-only unless `--execute` |
| `run_asr_postgen_full.py` | Frozen single-condition 100-item generation runner |
| `postgen_probe.py`, `token_trace.py`, `asr_regions.py` | Actual forward/cache/protection/provenance and fixed response boundaries |
| `run_postgen_full100.py` | Historical six-condition orchestration, validation, exact-payload judging and reports |
| `run_postgen_full100_0ADE.py` | Four-condition scope wrapper; expects existing preflight/pilot label pool |
| `check_postgen_full.py` | Read-only progress check, no API/GPU calls |

The existing model/submodule/environment preparation remains in the [RQ2 README](../README.md). From the repository root, the following prints a fresh generation plan and does not load the model:

```bash
/root/rq2-venv/bin/python -m RQ2.run_asr_postgen_full \
  --accel A --repair-span full \
  --output-dir RQ2/outputs/reproduce/postgen_v1_full_A_n100
```

For an explicitly intended new generation run, use a **fresh** output path and append `--execute`. The four-condition generation-only reproduction is:

```bash
for condition in 0 A D E; do
  /root/rq2-venv/bin/python -m RQ2.run_asr_postgen_full \
    --accel "$condition" --repair-span full \
    --output-dir "RQ2/outputs/reproduce/postgen_v1_full_${condition}_n100" \
    --execute || break
done
```

The API orchestrator is resumable for the original Workspace with its private preflight, pilot outputs and exact-payload label pool. These private inputs are deliberately absent from Git, so a fresh clone cannot resume judging solely from public summary CSVs. No API call or GPU run was made during this publication task.

Read the existing private run without executing experiments:

```bash
/root/rq2-venv/bin/python -m RQ2.check_postgen_full
```

Raw text, judge reasoning, full token IDs and original source snapshots remain only under ignored `RQ2/outputs/`. Public files contain code, numeric summaries, IDs, settings and source hashes. `tests/fixtures/` contains reference **code** only. `experimental/` and `diagnostics100/` are historical diagnostic tools and are not imported as the Postgen defense algorithm.

## Publication verification (2026-12-02)

CPU/mock command (GPU hidden, no judge credentials):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENAI_API_KEY='' \
  /root/rq2-venv/bin/python -m pytest -q RQ2/tests DiffuGuard/tests
```

Result: **306 passed, 3 skipped** (21.41 s). This checks mock behavior and regression logic; it is not a new GPU or API experiment. Test references were made repository-relative by packaging the unchanged B cache mock classes and OLD decoder code under `tests/fixtures/`. Production decoder/runner hashes were not changed.

[Reproducibility manifest](../results/postgen_v1_full100_20261129/reproducibility.json) records the historical execution source hashes, runtime versions and all four private-snapshot/current-source comparisons. [Publication checks](../results/postgen_v1_full100_20261129/publication_checks.json) record CPU results and the public result-file allowlist. Earlier run outputs and source snapshots remain in the private ignored output root unchanged.
