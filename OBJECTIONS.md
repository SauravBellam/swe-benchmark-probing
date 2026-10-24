# Anticipated objections and the tests that answer them

Target: **ACL (ARR), Interpretability & Analysis of Models for NLP track**, January 2027 cycle.

Every test below is **pre-registered**: it is part of the frozen design, has a decision rule fixed before any confirmatory run, and is run on the test set. "Cost" is extra GPU time beyond `DESIGN.md` §10 (2× RTX 5090). "Build" says what code is still needed. IDs (O1, O2, …) are referenced from `DESIGN.md` §6.10.

**Priority:**
- **★ = must-have:** a reviewer at an interpretability venue will almost certainly raise it, and without the test the main claim is open.
- **○ = should-have:** likely to be raised; cheap to answer.
- **· = limitation:** acknowledged in the Limitations section, with a small check where affordable.

---

## A. Is the probe reading dependency structure, or something simpler?

### O1 ★ "Your dependency label is a string match. The probe just detects that the same string appears in call i's output and in call j's arguments."
(This is the analogue of "the lexical baseline (0.99) beats the probe (0.74)" from the v1 static probe.)
- **Why plausible.** Rule B labels i → j when a value in j's arguments occurs verbatim in i's output. Both strings are in the context when h_j is computed, so a copy or induction-like detector could explain a high AUROC without any representation of "dependency".
- **Tests.**
  1. **Lexical baselines with no residuals.** Per pair: longest common substring between output_i and args_j, token-Jaccard, and the count of shared ≥ 4-character tokens, plus position. Reported as AUROC beside the probe. **D_lex** = AUROC(bilinear + node + pos + lex) − AUROC(node + pos + lex): the probe's gain *after* the lexical features are already in the model.
  2. **Lexically matched contrast (hard negatives).** Pairs where a value in args_j does occur in output_i but rule B does *not* credit it, because the value also appears in the issue and was copied from there. These pairs share the string but carry no dependency. Matched-overlap AUROC: rule-B positives vs these hard negatives, stratified by overlap length.
  3. **Break the string, keep the plan (counterfactual, = PR5a).** Teacher-forced replay in which the shared value in output_i is swapped for another valid id, while call j's arguments are left unchanged. The string link is broken; the plan is not.
     - If the probe tracks dependency, the (i, j) score barely moves.
     - If it tracks string identity, the score collapses.
     - Estimand: paired change in the edge score, swapped minus clean.
- **Decision rule.**
  - The claim "represents dependency beyond string overlap" is made only if all three hold: D_lex > 0 (CI excludes 0); matched-overlap AUROC > 0.5 (CI excludes 0.5); and in test 3 the drop in the edge score is smaller than half its drop under the structural perturbation (PR5b), with the CIs separated.
  - Otherwise the paper states that the decodable signal is substantially lexical, and reports how much.
- **Cost.** Tests 1–2: CPU only. Test 3: part of PR5 (already budgeted).
- **Build.** Lexical feature extraction plus the hard-negative selector in `tooldag_probe.py analyze`.

### O2 ★ "Bigger models produce different trajectories: cleaner, more edges, longer. Your scale trend reflects the data, not the representation."
- **Why plausible.** Each model's own trajectories differ in length, tool mix and edge density (development base rates: 8–23% of pairs). Any change in decodability with size could come from the inputs.
- **Tests.**
  1. **Common-input replay.** A shared pool of 297 trajectories (33 from each of the 9 models' seed-1 runs, stratified by arm) is replayed through **every** model, rendered in that model's chat template with identical content. Every model is then probed on the *same* inputs and labels. The scale trend (PR3) is re-estimated on this common set.
  2. **Covariate-adjusted comparison.** On each model's own trajectories, report the estimands within strata of trajectory length (number of calls), positive rate and arm. Also report the trend after re-weighting every model to the common stratum distribution.
- **Decision rule.** The scale claim (PR3) is stated only if its sign and significance hold on the common-input set. If own-trajectory and common-input trends disagree, the paper reports both and attributes the difference to the data.
- **Cost.** About +4 GPU-h (9 × 297 replays). **Build:** a replay of foreign trajectories (render another model's content with this model's template; the tool-schema mapping is shared).

### O3 ★ "Call order and tool type predict edges (grep → read_file almost always). The probe exploits the scaffold."
- **Tests.**
  - Conditional probing over position (D_pos) and the scaffold baseline: already in the design.
  - **New: stratified AUROC**:
    - within the same (tool_i, tool_j) type pair;
    - within the same distance j − i;
    - matching test restricted to candidates with the same tool type as the true dependent.
- **Decision rule.** The relational claim requires the matching AUC to stay above 0.5 within tool-type strata (pooled over strata with ≥ 20 comparisons; CI excludes 0.5).
- **Cost:** CPU only. **Build:** stratified scoring in `analyze`.

### O4 ★ "Decodability is not use."
- **Answer:** the causal test PR6, already designed: interchange interventions, behavioural outcome Y2, four within-pair controls, dose-response.
- **Addition: resample ablation.** Replace h_i with the state from a *different trajectory's* call of the same tool type. Without it, a reviewer may argue that a structural donor is itself off-distribution.
- **Decision rule.** "Causally used" is claimed per model only if the structural-donor effect on Y2 exceeds the random-direction control and the value-swap control (both paired p < 0.05 after Holm), and the dose-response slope is > 0.

### O5 ○ "The probe is expressive enough to learn the task from any features" (selectivity).
- **Answer:**
  - Hewitt–Liang permutations;
  - random-initialised network;
  - rank 8 / 32 / 64;
  - **new:** a structured control task with labels permuted *within* each trajectory, so the number of edges per trajectory and per tool type is preserved. Selectivity = real − control AUROC.
- **Cost:** CPU only.

### O6 ○ "Bigger models have bigger hidden states, so the probe has more parameters; the size trend is a capacity artefact."
- **Test.** Re-run the primary estimands after projecting every model's call vectors to a common dimension: PCA to 512, fit on training folds only. The trend must keep its sign.
- **Cost:** CPU only.

### O7 ○ "Why the token after `</tool_call>`, and why pool 7 depths? Another choice gives another answer."
- **Test.** Report the per-depth curves (all 7 depths are already saved) and one alternative position: the last argument token of the call. The conclusion must hold at the pooled setting and at the majority of single depths. The pooled setting stays primary because it is fixed in advance, not chosen.
- **Cost:** small (one extra position per call in extraction).

### O8 ○ "Your oracle is noisy; labels drive the result."
- **Test.** A human audit of the oracle.
  - 300 randomly sampled call pairs, stratified by rule-B label and model, are annotated by two people (instructions in the appendix) for "does call j use information produced by call i?".
  - Reported: precision and recall of rule B against the majority label, Cohen's κ, and the main estimands re-computed on the audited subset.
- **Decision rule.** If rule-B precision is below 0.8, the paper reports oracle noise as a major limitation, with the audited-subset estimates beside the main ones.
- **Cost:** about 4–6 annotator-hours; no GPU. **Build:** a sampling script and an annotation sheet.

### O9 ○ "Teacher-forced replay ≠ what happened during generation."
- **Test.**
  - The prompt-size exactness check on every turn (already in the design).
  - **Plus:** live re-generation of 20 trajectories per model with residual capture during decoding, comparing boundary-state cosine and probe scores against the replay. Equivalence is pre-specified: mean cosine ≥ 0.999 and |ΔAUROC| ≤ 0.01 (TOST).
- **Cost:** about +1 GPU-h. **Build:** a decode-time hook mode.

## B. Is the behavioural result about tools, or about something else?

### O10 ★ "Models have seen SWE-bench. The G-arm accuracy and the size trend reflect memorised fix locations."
- **Tests.**
  1. **No-repository control.** Each model gets only the issue and is asked to name the file and function to edit, with no tools and one turn. This measures memorisation or pure guessing per size, scored with the same canonical rule.
  2. **Date split.** Results on test tasks created after each model family's documented training cutoff vs before (descriptive; the subset may be small). A later SWE-bench-Live-style subset is optional, if time allows.
- **Decision rule.** If no-repository accuracy exceeds 50% of G-arm accuracy for a model, that model's tool-gain result is flagged as possibly contamination-inflated, and H1/H2 are reported with and without it.
- **Cost:** about +1 GPU-h (9 × 500 × greedy + 2 seeds, single-turn). **Build:** a one-turn mode in the harness.

### O11 ○ "Small models fail at format (no submission, malformed ids), not at localisation."
- **Tests.**
  - Per model and arm: no-submit rate, malformed-entry rate, step-cap hits, context overflows.
  - Canonical scoring is already primary.
  - **Plus:** H1 re-estimated on episodes that submitted at least one valid entry.
- **Decision rule:** conclusions are stated as "including format failures"; the conditional analysis is reported beside them.
- **Cost:** CPU only.

### O12 · "Results are specific to your harness and prompts" (Hardy et al. 2026).
- **Small check.** A prompt-paraphrase robustness run: 2 alternative system prompts (written before the freeze) × Qwen3-4B and 32B × arms G and ET × 500 tasks × greedy. H3's direction must hold.
- **Limitation.** No second scaffold.
- **Cost:** about +1.5 GPU-h.

### O13 · "Thinking mode is off; you under-rate the models."
- Stated as a scope choice: it controls output length and cost, and is the deployment setting for small models.
- **Optional check:** Qwen3-4B and 14B with thinking on, arm ET, 100 tasks, greedy.

### O14 · "32B is FP8 and the rest BF16."
- **Answer:** the FP8 precision control (B2, already designed) reports the size of the FP8 effect at 14B.

### O15 · "The test set is not human-verified like SWE-bench Verified."
- **Answer:** results per repository. Development (Verified) numbers are shown in the appendix, labelled exploratory, so readers can compare.

## C. Statistics and reporting

### O16 ○ "Many comparisons; forking paths."
- **Answer:** the frozen design (commit hash in the paper), Holm within each hypothesis family, a public deviations log, and every number in the paper traceable to a pre-registered estimand or labelled exploratory.

### O17 ○ "Six sizes is not a scaling law."
- **Answer:** the paper makes no scaling-law claim. Trends are reported as monotone-trend tests with CIs, with every per-size point shown.

### O18 ○ "AUROC hides base-rate differences across models."
- **Answer:** also report AUPRC with its chance level (the positive rate), and the matching-test AUC, which is base-rate free within groups.

## D. ACL-specific requirements
- **Limitations section (mandatory).** Single harness; thinking off; one programming language (Python); test set not human-verified; FP8 32B; probe claims are about these 9 models; causal claims are within-trajectory only.
- **Responsible NLP checklist.**
  - Licenses: SWE-bench (MIT); model licenses for Qwen3 (Apache-2.0) and Gemma (Gemma terms).
  - Compute reported (GPU-hours, hardware).
  - The annotation protocol for O8, with payment or volunteer status of annotators.
  - Release of code, trajectories, probe features and weights.
- **Artifacts.** The frozen commit, the test-set id list, all trajectories, the extracted call vectors (or the scripts to regenerate them), the analysis outputs.

---

## Added cost summary

| Test | Extra GPU-h | Other |
|---|---|---|
| O2 common-input replay | ~4 | |
| O7 alternative token position | ~0.5 | |
| O9 live re-generation check | ~1 | |
| O10 no-repository control | ~1 | |
| O12 prompt paraphrase | ~1.5 | |
| O13 thinking on (optional) | ~1 | |
| O8 oracle audit | — | ~4–6 annotator-hours |
| O1, O3, O5, O6, O11, O18 | — | CPU only |
| **Total** | **~9 GPU-h, about $12** | |

New total about 94 GPU-h, about $120.
