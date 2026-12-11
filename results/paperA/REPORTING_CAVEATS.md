# Paper A: caveats the paper must report (B1–B7 confirmatory run)

This file is **not** part of the pre-specified design. The hypotheses, tests and criteria of `DESIGN.md` stay as frozen. It lists each caveat that the design (§6.4, §9, §11, §17), or the B1–B7 results read against it, requires the paper to state. Each item gives the measured values and the rule that makes it mandatory.

**Source.** Frozen analysis job `REPORT` of the B1–B7 run on one RTX PRO 6000. Checkout `d334ed3` (frozen code `1465981` + test ids), finished 2026-11-03 16:43 UTC. 170,500 episodes, 0 failed jobs, 0 tasks without a code graph.
- `analysis/report.json` (md5 `ea624c27f2da820a88659b5901aba426`)
- `analysis/behaviour/behaviour_analysis.json` (md5 `42daaaa36151a850f7f1376583286e72`)

Both files are kept with the run outputs; the analysis is released with the paper (§11). Metric: canonical function Acc@10 unless stated. Per-task paired differences over seeds 1–5, 500 main tasks.

## 1. Timing of the design freeze
- The design was frozen (v3 `e53529b`, 2026-10-31) before the test tasks were drawn (`d334ed3`, 2026-11-01 04:16 UTC), and the secondary analyses were added (`efde40c`, 2026-11-01) two days before the analysis job ran (2026-11-03 16:28–16:43 UTC).
- Commit dates are self-reported and the repository was private during the study. The manuscript states the order of events from this record and says that it cannot be verified independently (`FREEZE.md`).

## 2. Memorisation flag (§6.4, mandatory)
Arm N (issue only, no tools) scores more than half of arm G (seeds 1–2), with G ≥ 0.05, for **Qwen3-1.7B, 4B, 8B and 32B-FP8**:

| Model | N | G |
|---|---|---|
| Qwen3-1.7B | 0.059 | 0.094 |
| Qwen3-4B | 0.071 | 0.117 |
| Qwen3-8B | 0.092 | 0.154 |
| Qwen3-32B-FP8 | 0.161 | 0.285 |

- Not flagged: Qwen3-14B (0.124 vs 0.288) and every Gemma 4 model (N ≤ 0.031).
- Qwen3-0.6B is not applicable (G = 0.014 < 0.05).
- §6.4 requires H1 and H2 to be reported **with and without flagged models**. Without them, recomputed from the frozen `report.json` with Holm over the remaining 15 H1 tests (0.6B counts as unflagged, because its flag is "not applicable"):
  - **H1 without flagged models:** 12 of 15 tests supported, against 11 of the same 15 tests in the full Holm family.
    - Qwen3-0.6B: E, T and ET all supported.
    - Qwen3-14B: E and ET supported. **T becomes supported (Holm p 0.049 vs 0.074)**, only because the correction family is smaller. Report it as borderline.
    - Gemma E2B and E4B: all three arms supported.
    - Gemma 12B: none supported.
    - No conclusion changes direction.
  - **H2 without flagged models:** the pre-specified Qwen3 contrast, mean(1.7B, 4B) − 32B, **cannot be computed**, because 1.7B, 4B and 32B are all flagged. The unflagged Qwen3 models are 0.6B (ET − G +0.058) and 14B (+0.073); they have no small-vs-32B contrast, so this is descriptive only. The **Gemma replication has no flagged models and is supported**: mean(E2B, E4B) − 12B = +0.062, one-sided lower bound +0.041. It is therefore the unflagged evidence for H2.

## 3. Format validity drives part of the canonical gain (§6.4, mandatory)
On episodes with at least one valid submitted entry (`H1_canonical_valid_only`), the ET − G gains shrink:

| Model | ET − G | 95% CI | Holm-supported |
|---|---|---|---|
| Qwen3-0.6B | +0.023 | [−0.070, 0.128] | no |
| Qwen3-1.7B | +0.020 | [−0.020, 0.061] | no |
| Qwen3-4B | +0.024 | [−0.012, 0.061] | no |
| Qwen3-8B | +0.026 | [−0.005, 0.057] | no |
| Qwen3-14B | +0.052 | [0.029, 0.075] | yes |
| Qwen3-32B-FP8 | +0.009 | [−0.012, 0.029] | no |
| Gemma E2B | +0.078 | [0.052, 0.104] | yes |
| Gemma E4B | +0.060 | [0.039, 0.082] | yes |
| Gemma 12B | −0.005 | [−0.035, 0.024] | no |

- Grep-arm episodes of small Qwen3 models rarely produce a valid entry. For example, valid-episode share for G vs ET: 0.066 vs 0.322 at Qwen3-0.6B, 0.353 vs 0.699 at 1.7B.
- Part of the small-Qwen3 tool gain is therefore the tools printing exact ids the model can copy. The placebo (H4) prints ids in the same format and still loses to ET, so the H4 information effect is not explained by formatting alone.
- Both versions must be reported (§6.4).

## 4. Hop-0-excluded sensitivity (§6.4, mandatory)
Without hop-0 tasks, the ET − G gain stays Holm-supported for:
- Qwen3 0.6B, 1.7B, 4B, 8B and 14B
- Gemma E2B and E4B

It is not supported for Qwen3-32B-FP8 (+0.028, CI [0.002, 0.055]) or Gemma 12B (+0.018).

Several E and T results drop out:
- E: 14B and 32B
- T: 0.6B, 1.7B, 8B, 14B, Gemma E2B and Gemma E4B

## 5. Gemma 4 12B rarely submits
- No submission in 53–57% of episodes in every arm. Of all episodes, 46–50% end at the 30-step cap and 6–9% end at the 32,768-token context limit (§12; relabelled 2026-11-09, `revision/endings/episode_endings.md`). `behaviour_tables.md` shows a step-cap rate of 49–53%, because it also counts episodes that overflowed on their last allowed step.
- Its null results for H1 (E −0.009, T −0.012, ET +0.012) and H4 (+0.012, CI [−0.002, 0.028]) should be reported with this failure rate beside them. They show that the tools do not help this model within the 30-step budget; they do not show that the tools are uninformative for it.
- The exploration had already seen this model rarely submit (`EXPLORATION.md`).

## 6. H3 not supported, and prompt-dependent (§6.3, §6.4, §9)
- Qwen3-4B-ET − Qwen3-32B-G = −0.046 over 1,250 tasks, CI [−0.063, −0.030]. The one-sided lower bound is −0.060, past the −0.05 margin, so **non-inferiority is not shown**.
- Wording check (500 main tasks):

  | Prompt | Estimate | Lower bound | Direction holds? |
  |---|---|---|---|
  | main | −0.074 | −0.096 | no |
  | p1 | −0.043 | −0.066 | yes |
  | p2 | −0.004 | −0.026 | yes |

- So the result is also **prompt-dependent** (`holds_under_all_prompts = false`). The paper reports the estimate as it is, with no claim.

## 7. Thinking mode (§6.4, pre-specified wording required)
- Qwen3-4B: gain with thinking on is +0.052 vs +0.101 off (difference −0.048, CI [−0.074, −0.023]).
- Qwen3-14B: +0.048 vs +0.073 (difference −0.025, CI [−0.053, 0.002]).
- Both are flagged `depends_on_thinking`. The paper must state that **the tool benefit depends on thinking mode**. The gain stays positive with thinking on for both models.

## 8. H1 arms and models not supported (§9: report as they are)
After Holm (27 tests):
- Qwen3-1.7B T: Holm p 0.078
- Qwen3-14B T: Holm p 0.074
- Qwen3-32B-FP8 T: Holm p 0.27
- Qwen3-32B-FP8 ET: +0.026, CI [0.007, 0.045], Holm p 0.056. This is a near miss and is reported as not supported.
- All three Gemma 12B arms

## 9. H4 details
- Supported for 8 of 9 models. Not for Gemma 12B (§5 above).
- The placebo alone **hurts** two models:
  - Qwen3-1.7B: PL − G = −0.020, CI [−0.036, −0.004]
  - Gemma E2B: PL − G = −0.044, CI [−0.063, −0.027]
- For those two models the information share is above 1 (1.26 and 1.55): random tool outputs mislead them. The share should be read with PL − G beside it, as §6.3 specifies.

## 10. Other robustness results to report
- **FP8 vs BF16 (Qwen3-14B):** no arm differs. Differences range from −0.021 to +0.007, and every CI includes 0.
- **Cross-hardware equivalence (§12, X2 on an A100): will not be run** (author decision, 2026-11-04; DESIGN §17). The "results do not depend on the GPU" claim (§9) is therefore not made. The paper states that all results come from one GPU type (one RTX PRO 6000) and that hardware-dependence is untested.

## 11. Implementation and environment notes already logged in DESIGN §17
These are listed in §17 and should be mentioned in the appendix:
- **Paper A checks only:** the probe checks of `verify_vm.sh` were not run.
- **`python3.12-dev` was installed on the instance.**
- **Smoke-run findings:**
  - Some models (Gemma E2B, Qwen3-0.6B) occasionally closed a tool call without the end token; vLLM still parsed those calls. Only the prompt-fidelity part of the render check gates the run.
  - In the dev smoke run, B6 reused B1's tasks, so the dev H3 merge was duplicated.
- **The embedding cache is rebuilt per block and model, and the rebuild is not bit-identical.** In a stress test, the top-10 search results changed in 0.6% of searches.

## 12. Context-overflow episodes (scored as failures, must be reported)
**Corrected 2026-11-09.** An earlier version of this section said these episodes were excluded from scoring. They are not. The loader drops only episode-level errors, of which B1 has none, so all 90,000 B1 episodes are in the analysis. An episode that ends in an HTTP 400 is a no-submit and scores 0 on every metric. The 60-step sensitivity run (F1) treats them the same way, so the step-cap comparison is consistent.

**What they are.** B1 episodes whose last request vLLM rejected with a bare HTTP 400. Nearly all are context overflows: 1,192 of the 1,199 had used 30,000 or more tokens of the 32,768-token limit. The other 7 stopped at under 1,500 tokens and are unexplained HTTP 400s. The frozen analysis's overflow detector looks for error text that vLLM's bare 400 does not contain, so the `overflow` column of `behaviour_tables.md` is 0 everywhere and should not be cited. Use `revision/endings/episode_endings.md`, which gives each episode exactly one ending.

| Model | HTTP 400 endings (of 10,000) |
|---|---|
| Gemma 12B | **730** |
| Qwen3-1.7B | 202 |
| Qwen3-8B | 80 |
| Qwen3-4B | 68 |
| Qwen3-32B-FP8 | 60 |
| Qwen3-0.6B | 50 |
| Qwen3-14B | 5 |
| Gemma E2B | 4 |
| Gemma E4B | 0 |

For Gemma 12B the 730 are part of the 55.5% that never submit (§5): 48.2% of its episodes end at the step cap and 7.3% at the context limit, and all of them score as failures.

## 13a. Exploratory exposure re-detection (not pre-specified; `code/analysis_exposure.py`, orx run ad57e9cf, 2026-11-04)
One rule for both harnesses: a definition counts as shown when its def/class header line appears with a known file. It is precise against the logged exposure in the main harness (P(logged | re-detected) ≥ 0.998) with recall 0.71–0.78.
- **S3 (shell) is consistent with exposure headroom.** Qwen3-32B finds the gold half as often with the plain shell as with the main grep tool (base exposure SG 0.116 vs G 0.254). Its shell gain SET − SG +0.102 is carried by exposure (+0.189 [0.166, 0.212]); the main-harness gain ET − G +0.026 by exposure +0.044 [0.030, 0.057].
- **S2 (post-release) at 32B is not headroom.** The tools still add exposure (+0.042 [0.025, 0.061]); the total +0.007 comes from small negative uptake (−0.013) and unexposed (−0.022) terms.
- Reported as exploratory, beside S1–S3; no claim rests on it.

## 13. Amendment 1 (secondary; S1–S4, `analysis/secondary/secondary_analysis.json`; job SECONDARY, 2026-11-04 05:10 UTC, 0 failed jobs)
- **S1 mechanism.** The ET − G gain is mostly **exposure**: the structural tools show the gold code more often.
  - Exposure terms are +0.031 to +0.086 for every model except Gemma 12B (+0.009), all with CIs above 0.
  - The **uptake** term (submitting the gold once shown) is positive only for Qwen3-4B (+0.033, CI [0.015, 0.051]) and Qwen3-14B (+0.032, [0.011, 0.053]). Elsewhere it is ≈ 0.
  - ET − PL shows the same pattern.
  - PL − G: the placebo *lowers* exposure for Qwen3 1.7B, 4B and 8B and for Gemma E2B. The random entities displace useful exploration.
  - S1 conditions on a post-treatment variable, so it is descriptive, not a mediation claim.
- **S2 post-release tasks (300).** ET − G:
  - Qwen3-4B: +0.114 [0.083, 0.146]. Replicates.
  - Gemma E4B: +0.051 [0.031, 0.073]. Replicates.
  - Qwen3-32B-FP8: +0.007 [−0.014, 0.027]. **Does not replicate**; it was already the weakest on the main set (+0.026).
  - ET − PL is positive for all three models.
  - **Arm N is high on these tasks:** Qwen3-4B 0.177 vs G 0.187, Gemma 4 E4B 0.120 vs 0.257, and Qwen3-32B 0.207 vs 0.328. That is true even though these tasks cannot be in the training data. The post-release issues must therefore often name the target directly, so arm N does not measure memorisation alone. Report this beside the §2 flag.
- **S3 shell harness.** SET − SG:
  - Qwen3-4B: +0.128 [0.102, 0.156].
  - Qwen3-32B-FP8: +0.102 [0.078, 0.126].
  - Both count as "robust to the harness". For 32B the shell gain is **larger** than the main-harness gain: the difference is +0.076 [0.050, 0.102]. The small 32B gain in H1 is therefore specific to the main harness.
- **Shell exposure is under-measured (found 2026-11-04 by the exploratory exposure re-detection, `code/analysis_exposure.py`).** The shell harness detects exposure only from `path:LINE` references and printed entity ids (§6.6 S3, "S1 on B9"). But the models almost always run `grep -r` without `-n`, so `path:def name(...)` lines are not counted. In B9 SG, 1 of 500 Qwen3-32B episodes and 0 of 500 Qwen3-4B episodes register exposure, despite 1,384 and 4,514 grep calls. Any exposure / uptake split on B9 is therefore not reported. SET − SG itself (S3) is unaffected: it uses only Acc@10.
- **S1's uptake term depends on the exposure definition.** S1 uses the logged exposure: a gold definition shown on any rendered line of its span. Re-detecting exposure from the traces with header lines only (`code/analysis_exposure.py`, exploratory; orx run ad57e9cf) agrees in direction (re-detected ⊂ logged in ≥ 99.8% of cases) but moves the uptake term of ET − G for Qwen3-4B from +0.033 to −0.008 [−0.027, 0.012]; the exposure terms stay positive and dominant. Report S1's uptake terms as definition-sensitive; the "gain is mostly exposure" reading is robust.
- **S4.** Tier-1 failure categories are in `secondary_analysis.json` (`S4_tier1`). **The pre-specified Tier-2 hand coding was not done** (author decision, 2026-11-09; DESIGN §17), so S4 is reported at Tier 1 only, with no inter-coder agreement.

## 14. Revision analyses and platforms (2026-11-06 to 2026-11-09; `results/paperA/revision/README.md`)
None of these is a pre-specified confirmatory test. Label them secondary or exploratory.
- **File Acc@5** H1, H2 and H4: a pre-specified secondary metric, outside the pre-specified Holm families.
- **ET − E:** the embedding index carries the gain; the graph tools add nothing measurable on top of it for most sizes.
- **Exploratory cross-vendor comparison:** not the pre-specified X2 check.
- **Head ablation, fixed:** specific at Qwen3-32B only; not separable from breakage at 1.7B.
- **Gemma 12B 60-step run (block F1).**
- **Repair check:** 2 of 100 resolved even with gold files, so it is at floor and uninformative about whether localisation helps repair.

**State once in the paper:** "Results come from three GPU platforms: the pre-specified study on an NVIDIA RTX PRO 6000, the explanatory block M and activation patching on an AMD MI350X, and the revision analyses (fixed head ablation, 60-step run, repair patch generation) on an NVIDIA A100 80 GB. Every comparison is within one platform, except where stated: the 60-step run is compared with B1 only through the ET − G gain computed within each platform, Part 2's conversion estimate uses B1's own-exposure rate as a covariate, and the cross-vendor appendix compares platforms on purpose."

## 15. Submission checks (2026-12-10; post hoc; `revision/submission_checks.json`, DESIGN §17)
- **H3 by task sample.** 500 main tasks −0.074 [−0.100, −0.048]; 750 extension tasks −0.028 [−0.049, −0.007] (one-sided lower bound −0.045, inside the margin on its own); all 1,250 (the pre-specified test) −0.046, lower bound −0.060. The difference is negative under every prompt and on both samples; do not write that its sign depends on the prompt. The wording check's criterion is the point estimate above −0.05 (§6.4), not the lower bound.
- **FP8 control is not an equivalence result.** 90% CIs against ±0.03: G [−0.038, 0.000] no; E [−0.009, +0.023] yes; T [−0.039, −0.003] no; ET [−0.026, +0.009] yes; ET − G gain +0.010 [−0.016, +0.035] no. Qwen3-32B is the only FP8 study model, so precision is not excluded as a contributor to the 32B result. Development evidence against it: on Verified the 14B gain is +0.072 in FP8 and +0.069 in BF16 (`results/development/`).
- **Headroom.** Grep-only exposure is higher at Qwen3-14B (0.69) than at 32B (0.63), and S1's exposure terms are close (+0.039, +0.031); the uptake term differs (+0.032, −0.006). Headroom explains about half of the pre-specified H2 contrast and not the 14B → 32B step.
- **Conversion slope.** E1 on tasks where G always shows the gold is +0.073 / +0.092 / +0.162 (Qwen3-1.7B / 4B / 32B), so the through-origin slope is a planned summary, not a rate.
- **Counts.** E ≥ ET at 5 of 9 models (canonical and file Acc@5). Run-to-run noise is 65–93% of the variance of a single-seed per-task ET − G difference. The 227,800-episode total includes the post hoc block F1 (2,000); without it 225,800.
- **Block M shares.** The share (ET − ETM)/(ET − G) uses ET from block M and G from B1 on seeds 1–3 (cross-platform); state the denominator.
- **S2 arm N.** Gemma 4 E4B: N 0.120 against G 0.257 on the post-release tasks (0.027 is its main-set value).
- **Licences.** The Hugging Face cards of all three Gemma 4 checkpoints list Apache 2.0 (checked 2026-12-10).
- **S2 task provenance.** 215 SWE-bench-Live Python repositories screened; 155 had an eligible pull request; the 300 drawn tasks come from 123 of them (`data/postrelease_ids.txt`). Write "123 repositories", not 155.
- **F1 endings: one episode differs between sources.** `revision/README.md` and the paper give 279 cap hits and 697 context-limit endings; the `end` column of `a100/episodes_F1.csv.gz` gives 280 and 696 (1,024 submitted in both). The paper keeps the README's rule (an overflow on the last allowed step counts as an overflow); check which labelling the released file should carry.

## 16. Submission checks, second pass (2026-12-10; post hoc; `revision/submission_checks.json`, DESIGN §17)
- **H1 per tool set at Qwen3-32B.** E − G +0.032 is Holm-supported (p = 0.014); ET − G +0.026 is not (p = 0.056). Do not write "the tools help up to 14B".
- **Error-ended episodes.** The design document does not say how they are scored; the frozen code scores them 0. Excluding them (two bracketing sets, key `error_rule`) makes Qwen3-32B ET − G Holm-supported (p = 0.020 / 0.030) and leaves H2, H3 and H4 unchanged. Report the 32B H1 result as borderline.
- **H3 wording condition.** The pre-specified condition concerns the two paraphrases, and both stay above −0.05 (−0.043, −0.004): it is met. H3 fails on its bound alone. Write "non-inferiority was not shown", never "is not non-inferior".
- **Injection effect depends on the metric.** GI − GIP on file Acc@5: +0.207 (1.7B), +0.164 (4B), +0.151 (32B), +0.172 (E2B), +0.113 (E4B); on strict function Acc@10: +0.005, +0.052, +0.132, +0.020, +0.043. Among GI episodes that submit the gold files, 3% / 28% / 50% (Qwen3-1.7B / 4B / 32B) name every gold function exactly; 47% of the 1.7B model's submitted entries are line numbers. The function-level ordering by size is at least partly output format.
- **Valid-entry share with the placebo.** Qwen3-0.6B / 1.7B / 4B: G 0.07 / 0.35 / 0.44; PL 0.29 / 0.51 / 0.65; ET 0.32 / 0.70 / 0.83; accuracy under PL stays at the G level. E against T at the same sizes: 0.42 / 0.80 / 0.84 against 0.16 / 0.44 / 0.67.
- **Seed-to-seed spread.** SD of the 500-task ET − G gain over the five seeds: 0.007–0.022. Every seed is positive for 8 of 9 models (not Gemma 4 12B). Five seeds mattered for Qwen3-32B and Gemma 4 12B.
- **Timeline.** The instance clock is UTC. The analysis job `REPORT` ended at 16:43 UTC on 2026-11-03 (`FREEZE.md`).
- **Wording.** The manuscript calls H1–H4, their checks and S1–S4 pre-specified (DESIGN §17, entries of 2026-12-10). Superseded for S1–S3 by §17 below: they are labelled "added during collection".

## 17. Submission checks, third pass (2026-12-10; post hoc; `revision/submission_checks.json`, DESIGN §17)
- **The grep-only baseline often does not answer.** No-submit share with grep only: Qwen3-4B 29.7%, 8B 34.4% (full set: 8.2%, 13.1%). Among episodes with a valid entry the ET − G gain is +0.020 to +0.026 for Qwen3 0.6B–8B (unsupported) and +0.052 to +0.078 for Qwen3-14B and Gemma 4 E2B and E4B (supported). With thinking on, Qwen3-4B's grep-only accuracy rises from 0.114 to 0.170 and the gain falls to +0.052. Do not quote "6 to 10 points" without this.
- **"Structural tools".** The embedding search carries the gain; ET − E is Holm-supported only at Qwen3-14B. Define the term on first use and name the two components.
- **What the placebo shows.** It rules out tool presence, extra actions and the printing of ids. It does not compare the embedding search with a lexical ranker; none was run. It keeps the hop prefix of `graph_neighbors` lines and lines without a definition.
- **Masking.** Arm ETM rewrites gold lines of the three structural tools only; `grep` and `read_file` are unchanged. Do not write that every tool-output line showing a gold function is replaced.
- **Secondary analyses.** S1–S3 were added to the design on 2026-11-01, 15 hours after the first test episode. Label them "added during collection".
- **Arm N.** Gemma 4 12B and E4B do not submit in 98.9% and 76.8% of arm-N episodes; their flags are not applicable. Where the issue names neither a gold definition nor a graph neighbour of one, Qwen3-32B is correct without access in 26 of 358 main-set episodes and 0 of 152 post-release episodes (strict Acc@10); Qwen3-4B in 3 of 358 and 0 of 152.
- **H2.** Each of the five smaller Qwen3 models gains more than 32B (+0.033 to +0.075, CIs above 0); 14B − 32B is +0.047. Under the paraphrases the 32B gain is +0.039 and +0.030 and the 4B − 32B contrast +0.087 and +0.119. Without django the 32B gain is +0.015 [−0.008, +0.039].
- **Repositories.** Resampling the 12 repositories gives [−0.000, +0.039] for the 32B gain, [+0.032, +0.084] for H2 and a one-sided bound of −0.054 for H3.
- **H3 samples.** Extension minus main: +0.047 [+0.013, +0.081] (Welch p = 0.007). The tasks are disjoint and ran in different sessions, so the cause cannot be assigned.
- **Post-release and shell runs on other metrics.** Post-release ET − G on file Acc@5: +0.144 (4B), +0.018 [−0.003, +0.039] (E4B), +0.013 [−0.006, +0.031] (32B); on strict Acc@10 the 32B gain is +0.033 [+0.011, +0.055]. Shell: Qwen3-32B strict Acc@10 without tools is 0.180 against 0.242 in the main harness.
- **Steps and tokens.** Four models take fewer steps with the full set (Qwen3-1.7B, 4B, 8B, Gemma 4 E2B); the other five take as many or more. The `tokens` column is the last request's count, not a sum.
- **Permutation precision.** With 1,000,000 flips the Qwen3-32B full-set test has p = 0.0089 (Holm 0.062).
