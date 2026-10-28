# Development pilot: measured power

Development data only (SWE-bench Verified exploration trajectories, seed 1, canonical replay). The effect estimates are exploration and are not findings. They set the confirmatory sample sizes before the freeze (DESIGN §10, §15).

Trajectories per model: 1000. Checkpoints used: {"qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen3-4b": "Qwen/Qwen3-4B", "qwen3-32b-fp8": "Qwen/Qwen3-32B-FP8"}.

## Probe (rule-B labels; inference: repeated grouped CV, corrected resampled t-test)

| Model | Pairs | Positives | ρ (score ICC) | Estimand | Dev estimate | SE | MDE (Holm over 9, 80%) |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b | 63276 | 6394 | 0.514 | D_pos | +0.1885 | 0.0536 | 0.1938 |
| | | | | D_rel | +0.0035 | 0.0038 | 0.0139 |
| | | | | D_lex | +0.0018 | 0.0029 | 0.0104 |
| | | | | matching_auc | +0.5395 | 0.0480 | 0.1734 |
| | | | | matching_auc_same_tool | +0.5342 | 0.0544 | 0.1966 |
| | | | | overlap_matched_auroc | +0.7374 | 0.0464 | 0.1678 |
| qwen3-4b | 84845 | 5619 | 0.698 | D_pos | +0.0630 | 0.0375 | 0.1357 |
| | | | | D_rel | +0.0004 | 0.0007 | 0.0025 |
| | | | | D_lex | +0.0004 | 0.0006 | 0.0023 |
| | | | | matching_auc | +0.5903 | 0.0378 | 0.1367 |
| | | | | matching_auc_same_tool | +0.5924 | 0.0568 | 0.2052 |
| | | | | overlap_matched_auroc | +0.7450 | 0.0629 | 0.2273 |
| qwen3-32b-fp8 | 15193 | 3460 | 0.322 | D_pos | -0.0034 | 0.0030 | 0.0109 |
| | | | | D_rel | -0.0001 | 0.0002 | 0.0006 |
| | | | | D_lex | -0.0000 | 0.0001 | 0.0005 |
| | | | | matching_auc | +0.6843 | 0.0357 | 0.1290 |
| | | | | matching_auc_same_tool | +0.7588 | 0.0357 | 0.1290 |
| | | | | overlap_matched_auroc | +0.8011 | 0.0365 | 0.1318 |

## PR6 (one model; Y2 = log-probability of the dependent value)

| Comparison | Dev τ | SD per task | Standardised | MDE at 150 / 300 / 600 / 1,000 units (joint, Holm over 27) |
|---|---|---|---|---|
| struct@.44_vs_random@.44 | -0.0009 | 0.0090 | -0.096 | 0.0034 / 0.0024 / 0.0017 / 0.0013 |
| struct@.44_vs_value@.44 | -0.0002 | 0.0061 | -0.032 | 0.0023 / 0.0016 / 0.0011 / 0.0009 |
| struct@.44_vs_resample@.44 | -0.0015 | 0.0155 | -0.095 | 0.0058 / 0.0041 / 0.0029 / 0.0023 |
| struct@.44_vs_nonsource@.44 | -0.0003 | 0.0073 | -0.037 | 0.0027 / 0.0019 / 0.0014 / 0.0011 |
| struct@.64_vs_random@.64 | -0.0001 | 0.0041 | -0.032 | 0.0015 / 0.0011 / 0.0008 / 0.0006 |
| struct@.64_vs_value@.64 | +0.0004 | 0.0075 | 0.058 | 0.0028 / 0.0020 / 0.0014 / 0.0011 |
| struct@.64_vs_resample@.64 | +0.0011 | 0.0065 | 0.172 | 0.0024 / 0.0017 / 0.0012 / 0.0009 |
| struct@.64_vs_nonsource@.64 | +0.0007 | 0.0077 | 0.095 | 0.0029 / 0.0020 / 0.0014 / 0.0011 |
| struct@.78_vs_random@.78 | +0.0004 | 0.0078 | 0.051 | 0.0029 / 0.0021 / 0.0015 / 0.0011 |
| struct@.78_vs_value@.78 | -0.0002 | 0.0038 | -0.065 | 0.0014 / 0.0010 / 0.0007 / 0.0006 |
| struct@.78_vs_resample@.78 | -0.0003 | 0.0024 | -0.105 | 0.0009 / 0.0006 / 0.0004 / 0.0003 |
| struct@.78_vs_nonsource@.78 | -0.0004 | 0.0030 | -0.149 | 0.0011 / 0.0008 / 0.0006 / 0.0004 |

Dose-response: {"slope": 3.562929387014363e-05, "p_one_sided": 0.4715181578302325, "n_obs": 2230}. Depth-0 zero check: 0.0.

## Decision

**2026-10-28: freeze postponed.** The development data change the design, not just the sample sizes.

1. **No relational signal.** Per-call features and position explain the dependency labels (AUROC 0.79, 0.93 and 0.94 at 0.6B, 4B and 32B), and the bilinear term adds nothing measurable: D_rel +0.0035 [SE 0.0038], +0.0004 [0.0007], −0.0001 [0.0002]. Power is not the issue; the standard errors are tight.
2. **The matching test was confounded by position.** The per-call + position probe matches as well as the full probe (4B 0.593 vs 0.590; 32B 0.676 vs 0.684), so the PR2 matching criterion could pass without relational information. Fixed: the criterion is now the matching gain over per-call + position (`matching_auc_gain`).
3. **PR6 as designed is inert.**
   - Patching the closing token of tool response m changed the dependent value's log-probability by 0.0004 nats, and changed the greedy call in 0 of 98 units. The dose-response slope is 0 (p = 0.47).
   - Later calls can read the value directly from the response tokens, which the intervention leaves unchanged.
   - It also costs about 7 L4-hours per 100 units at 4B.
4. **ρ is 0.32–0.70, not 0.1.** The minimum detectable matching-AUC effect at n = 1,000 is 0.13–0.17.

The probe study's headline (relational representation, causal use) needs redesigning before the freeze; options are in DESIGN §15. The behavioural study (H1–H3) is unaffected.

Feature files kept on Drive (not in the repository): P5dev_qwen3-4b.npz, P1dev_qwen3-32b-fp8.npz, P1dev_qwen3-0.6b.npz, P1dev_qwen3-4b.npz.
