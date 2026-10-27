# Power analysis (2026-10-26)

`code/power_analysis.py` estimates the noise structure from the exploration runs and projects it to the confirmatory design. Raw output: `results/power_analysis/exploration_based.json`.
- **Data:** exploration runs SC1–SC8 on SWE-bench Verified (development data); Qwen3 T = 0.7 seeds 1–4, Gemma 4 seeds 1–2.
- **Metric:** strict function Acc@10. Canonical scoring needs the code graphs, which are on the instance; canonical and strict differences have similar variance in exploration.
- **Caveat:** the test tasks are not Verified tasks. Their variance may differ, and the final numbers are reported with the confidence intervals actually obtained.

## 1. Method

**Behaviour.**
- For task t and seed s, d(t, s) is a per-task paired difference, e.g. Acc(ET) − Acc(G).
- The variance of the per-task mean over K seeds is σ²_task + σ²_run / K:
  - σ²_run is the within-task variance across seeds (run-to-run noise);
  - σ²_task is the between-task variance of the true difference.
- Both are estimated from the four seeds. Their fit for K = 1–4 is consistent, which is largely algebraic: it confirms the bookkeeping, not the extrapolation. Projecting to K = 5 assumes seeds are exchangeable.
- The SE for N tasks is √((σ²_task + σ²_run/K)/N).
- The minimum detectable effect (MDE) at 80% power is (z₁₋α/₂ + z₀.₈)·SE. H1 uses the worst Holm level, α = 0.05/27.

**Probe.**
- **Counts.** The seed-1 trajectories give, per model, the eligible trajectories, pairs, rule-B positives, matching comparisons and PR6 source units.
- **AUROC standard errors:**
  - Hanley & McNeil (1982), at AUROC 0.6;
  - × a design effect √(1 + (m − 1)ρ) for the m pairs of a trajectory;
  - × 1.1 for the corrected resampled t-test.
- **Unknown input.** ρ, the within-trajectory correlation of probe scores, cannot be measured before the runs, so ρ = 0, 0.1 and 0.3 are reported.
- **MDE** uses Holm over 9 models.

**PR6.**
- The MDE is in standard deviations of the per-task paired difference (treatment vs control), for the sign-flip test at Holm level 0.05/27.
- "Joint" requires all three controls (random, value-swap, resample) to be passed together with about 80% probability, which means 93% per control.

## 2. Behaviour (N = 500 tasks, K = 5 seeds)

Run-to-run noise is 38–89% of the variance of a per-task difference, which is why seeds pay off.

| Comparison | Observed (Verified) | SE | MDE (Holm-worst) | Power at observed |
|---|---|---|---|---|
| Qwen3-0.6B ET−G | +0.078 | 0.0065 | 0.026 | 1.00 |
| Qwen3-1.7B ET−G | +0.181 | 0.0125 | 0.049 | 1.00 |
| Qwen3-4B ET−G | +0.194 | 0.0153 | 0.061 | 1.00 |
| Qwen3-8B ET−G | +0.150 | 0.0140 | 0.056 | 1.00 |
| Qwen3-14B ET−G | +0.139 | 0.0144 | 0.057 | 1.00 |
| Qwen3-32B ET−G | +0.044 | 0.0103 | 0.041 | 0.89 |
| Qwen3-32B E−G | +0.038 | 0.0100 | 0.040 | 0.74 |
| Gemma 4 E2B ET−G | +0.287 | 0.0179 | 0.071 | 1.00 |
| Gemma 4 E4B ET−G | +0.143 | 0.0100 | 0.039 | 1.00 |

- **H1:** powered for every model except the smallest 32B gains (E−G 0.74). A non-significant 32B gain is expected and is not a claim.
- **H2 (primary, directional):**
  - observed contrast +0.144, SE 0.014, one-sided MDE 0.035, power 1.00;
  - a contrast more than four times smaller would still be detected.
- **H3 (non-inferiority, margin −0.05):**
  - observed 4B-ET − 32B-G = −0.025, SE 0.0157 at 500 × 5;
  - power at a true −0.025 is only **0.48**: 0.94 if the true difference is 0, 0.36 at −0.03;
  - more seeds cannot fix this. The between-task variance alone gives SE 0.014 with infinitely many seeds;
  - 80% power at −0.025 needs about 1,250 tasks at K = 5.
  - **Change: an H3 extension block (B6).** It adds 750 test tasks for Qwen3-4B and Qwen3-32B (arms G and ET, seeds 1–5). They are drawn by continuing each repository's random order after the main draw (quotas sum to 750); the test population has 1,294 non-Verified tasks outside the main draw.
- **Thinking (B5):** the MDE for the on − off difference in gain is 0.070 with 2 seeds. **Change: seeds 1–5.**
- **Wording check (B4):** it now uses seeds 1–5, matching H3, instead of a single greedy run.
- **FP8 control (B3):** MDE 0.026 with 2 seeds; adequate for a precision check, so unchanged.

## 3. Probe (per model)

Each seed-1 run on 500 tasks has about 1,700–1,950 eligible trajectories (Gemma 4 E4B's file is partial from trace loss).

| n trajectories | Rule-B positives | Matching comparisons | MDE (AUROC difference, ρ = 0 / 0.1 / 0.3) |
|---|---|---|---|
| 300 | 1,000–5,700 | 400–6,000 | 0.02–0.04 / 0.06–0.09 / 0.09–0.15 |
| 1,000 | 3,500–19,000 | 1,300–20,000 | 0.01–0.02 / 0.03–0.05 / 0.05–0.08 |

- With 300 trajectories, a realistic within-trajectory correlation (ρ ≈ 0.1) leaves an MDE of 6–9 AUROC points per model at the Holm level. Effects of a few points, plausible for D_rel and D_lex, would be missed.
- **Change: P1, the seed replicate (P3), the untrained-network control (P3) and the PR5 replays (P4) use n = 1,000 trajectories per model.** The common-input set grows to 100 per model (900 in total).
- **PR4 (multi-hop):** Qwen3-0.6B has about 34 transitive-only positives even at n = 1,000, so it is labelled underpowered (cells with fewer than 50 positives), as pre-specified.

## 4. Causal test (PR6)

| Source units | MDE per control (SD) | MDE, all three controls jointly (SD) |
|---|---|---|
| 150 | 0.32 | 0.38 |
| 300 | 0.23 | 0.27 |
| 600 | 0.16 | 0.19 |

- **Change: 600 source units per model**, which detects a treatment-over-control effect of 0.19 SD against all three controls jointly. With n = 1,000 trajectories there are about 1,400–3,300 eligible source calls per model, so 600 is available for every model.
- **Causality is established by the design, not by the sample size.** It rests on:
  - the interchange intervention at the first position that has read the output;
  - the controls separating a specific effect from generic disruption;
  - the dose-response.
- The sample size only sets the smallest causal effect that can be declared.

## 5. Cost of the changes

- **Budget.** The design budget rises from about 170 to about 430 GPU-hours, roughly \$560 at the CloudRift rate, within the \$1,000 grant. The smoke run replaces this estimate with measured timings (`runner.py budget`).
- **Where the extra hours go:** n = 1,000 trajectories, 600 PR6 units, B4/B5 with 5 seeds, the B6 extension.
- **Removing greedy saves hours:** about 1/5 of B1, 1/3 of B2/B3.

## 6. Summary of design changes from this analysis

1. **No greedy runs anywhere.** Batched greedy decoding is not reproducible (27 of 485 tasks differed in exploration). B1 uses seeds 1–5; B2 and B3 use seeds 1–2; B4 and B5 use seeds 1–5.
2. **H3 extension block (B6):** 750 additional test tasks for Qwen3-4B and Qwen3-32B.
3. **Probe samples:** n = 1,000 trajectories per model; common-input set 100 per model.
4. **PR6:** 600 source units per model.
5. **Replay–serving criterion.** It is the log-probability gap only (≤ 0.05 nats); token agreement is descriptive. Trajectories are sampled at T = 0.7, so the replayed token is often not the argmax.
