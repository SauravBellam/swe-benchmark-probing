# Part 2: why the tool gain shrinks with size (explanatory, not pre-registered)

Part 1 is the pre-registered study (`DESIGN.md`, H1–H4, S1–S4). This part explains one of its results, H2: the structural tools help small models more. It was planned after the Part 1 results were read and is **not pre-registered**. The paper reports it as exploratory. This plan is committed before any Part 2 test data are collected; any later change is logged at the end of this file.

**Motivation.** A development check on SWE-bench Verified (not the test set; 300 tasks with a function or class gold; Qwen3-1.7B, 4B, 32B-FP8; seeds 1–3) found:
- the tool-gain contrast mean(1.7B, 4B) − 32B is +0.127 [0.086, 0.168];
- GI − GIP is +0.052 / +0.177 / +0.191;
- conversion is 0.081 / 0.241 / 0.377, a contrast of −0.216 [−0.290, −0.143];
- ET − ETM is +0.107 / +0.063 / +0.011.

**Question.** Large models may already find the gold location without the structural tools (exposure headroom). Small models may also make worse use of an answer they are shown. Part 2 measures both behaviourally (block M), then locates the difference inside the models (activation patching).

## 1. Block M: behavioural interventions

**Arms** (`code/loc_agent.py`, self-tested):
- **GI:** the G tools, plus one scripted grep before the agent's first turn. Its output is the definition lines of every gold definition (up to 3) plus random distractor definitions (unique short names in the repository): 10 lines in grep's own format.
- **GIP:** identical, with the gold lines replaced by further distractors from the same seeded draw (same line count, other lines and slot order).
- **ETM:** the ET tools, with every semantic_search / find_entity / graph_neighbors line that shows a gold definition replaced by a random definition from the same repository; grep and read_file unchanged.
- **ET:** re-run here, so ET − ETM compares two arms run on the same hardware.

**Runs:**
- Models: Qwen3-1.7B, 4B and 32B-FP8; Gemma 4 E2B and E4B.
- The 500 main test tasks; T = 0.7, seeds 1–3; arms GI, GIP, ETM and ET (30,000 episodes).
- Gemma 4 12B is not run (compute cost, and ~55 % no-submit in B1).

**Platform.** One AMD Instinct MI350X (288 GB, CloudRift), ROCm 7.2 host; the official `vllm/vllm-openai-rocm:v0.32.0` image (vLLM 0.32.0, torch 2.13, transformers 5.19, the versions pinned in Part 1) plus the analysis packages. Every model runs whole on the one GPU, one at a time (`runner.py --platform mi350x`); Qwen3-32B-FP8 runs FP8 (W8A8). The harness, prompts, vLLM settings and tasks are the same as Part 1. Part 2 estimates are not combined with Part 1's. Two inputs come from Part 1:
- the model's own exposure rate in G (B1), a covariate of E2;
- G in the share E3 / (ET − G), which is descriptive.

**Estimates** (`code/analysis_mechanism.py`; paired within task over shared seeds; percentile bootstrap, 10,000 task resamples; sign-flip p; Holm over the 5 models where stated):
- **E1, exposure effect:** GI − GIP per model (Holm).
- **E2, conversion:** per model, the slope through the origin of the task-level E1 on the task's unexposed share, 1 − own exposure rate in G (B1) and GIP. Size contrast: mean(Qwen3-1.7B, 4B) − Qwen3-32B-FP8, with tasks resampled jointly across models. Exposure headroom alone predicts 0.
- **E3, masking:** ET − ETM per model (Holm), and its share of ET − G.
- **Also reported:** E1 by stratum of own exposure in G (never / sometimes / always found); submit rates.

## 2. Activation patching: where small models lose a shown answer

The pilot comes first (§2.4). The full analysis runs only if the pilot passes. The pilot's settings, and any change they force, are recorded in the log at the end.

### 2.1 Inputs
GI's first turn is deterministic (the same on every seed), so each task needs a single prompt per model.
- **Clean:** the GI first-turn prompt.
- **Corrupted:** the same prompt with the gold definition name replaced by a distractor name from the same repository with the same token length, so that positions align.
- **Metric:** at the agent's action position, teacher-forced log p(gold location) − log p(swapped location).
- **Tasks analysed:** those where the clean metric > 0 by a margin fixed in the pilot. The share of tasks retained is reported per model.

### 2.2 Methods
- **Attribution patching** (AtP*, Kramár et al. 2024): a gradient estimate of each component's effect, from one forward and one backward pass per task.
  - Granularity: layer × position group (gold line, other shown lines, issue text, final tokens), and per attention head.
- **Activation patching** (forward only): the top 20 components from attribution patching, patched clean → corrupted. Effect = the fraction of the clean–corrupted metric gap that the patch restores.
- **Head ablation:** mean-ablate the heads that carry the gold to the action position. The outcome is the model's first action in GI: does it target the gold file or definition? The control is the same number of random heads from the same layers.

### 2.3 Readout
- **Routing failure:** in small models, the information about the gold does not reach the action position.
- **Readout failure:** it does reach the action position, but the late layers do not turn it into the answer.

Results are reported per model, with the size comparison done descriptively.

### 2.4 Pilot (development set)
- **Scope:** 50 Verified tasks (shuffled with seed 0; tasks with exactly one function or class gold); Qwen3-4B and Qwen3-32B. Patching loads the BF16 checkpoints with Hugging Face transformers (the agent served Qwen3-32B-FP8 with vLLM). Code: `code/patching.py`.
- **Inputs as built:** seed 1's GI draw. The swap distractor is a repository definition with a unique name, neither shown nor gold, whose substituted prompt has the same token count. The metric position is the first token at which the submitted gold and swap locations differ, inside the submit call. The positions of the gold's grep line, the gold name in the grep pattern, the other 9 lines, the issue, the tokens after the tool output (final) and the rest form the six position groups. k = 10 top-|AtP| residual components and 10 heads, plus 20 random components, are patched for real.
- **Pass if (per model):**
  1. the clean − corrupted gap is > 1 logit on at least 60 % of tasks;
  2. Spearman ρ ≥ 0.5 between AtP estimates (as a fraction of the gap) and real restored fractions over the patched components;
  3. 32B runs on the GPU (peak memory reported).
- **If it is tight** (a pass statistic within 0.10 of its threshold, or its 95 % task-bootstrap CI crossing it): a resampling power analysis (`patching.py power`) on the pilot records gives, for 100–1,000 tasks, the probability of passing and the power of the 4B − 32B contrast in the final-position and gold-line AtP fractions. The full run's task count (and GI draws per task) is then set from it.
- **If it fails:** activation patching is dropped and Part 2 is block M only.

## 3. Interpretation limits
- GI is an artificial grep output: E1 measures conversion of a standard shown answer, not of every way a tool shows code.
- Model sizes differ in more than size, so the attribution is to exposure headroom and conversion, not to size as such.
- Patching explains the first decision after the injected lines, not whole multi-turn episodes.
- Part 2 runs on different hardware from Part 1.

## Change log
- 2026-11-06: plan written; supersedes the unregistered amendment 2 (`d8e4498`, `cf198c5`).
- 2026-11-06: platform: the RTX 4090 instances were taken; Part 2 runs on one MI350X (above).
- 2026-11-06: patching pilot inputs and pass thresholds fixed (§2.4) before the pilot ran; Qwen3-32B is patched in BF16.
- 2026-11-06: power-analysis rule for a tight pilot added (§2.4), before the pilot ran (author request).
- 2026-11-06: pilot passed for both models (Qwen3-4B: gap > 1 logit on 90 % of tasks, Spearman 0.60; Qwen3-32B: 96 %, 0.57), flagged tight (ρ near 0.5); power analysis: 100 tasks already give P(pass) ≈ 1 and full power for the 4B − 32B contrasts. Full patching runs unchanged on every eligible test task.
- 2026-11-06: full patching: the Qwen models ran (238 eligible test tasks each); Gemma 4 failed in the hook setup (head size differs across layers) and was fixed to read head sizes per layer. Gemma 4 E-models also feed token identity to every layer through per-layer embeddings, so residual-stream patching at the changed positions does not fully restore the clean output there (a GPU check on E2B: layer-0 restored fraction −0.8 vs exactly 1 on Qwen); Gemma position-group results carry this caveat, and no Gemma size contrast exists (12B not run).
- 2026-11-06: full patching gate (§2.4 thresholds on the test set): Qwen3-1.7B, 4B, 32B pass (ρ 0.56, 0.61, 0.61); Gemma E2B and E4B fail (ρ 0.43, 0.44), so Gemma patching is reported only as a method limitation. Head ablation (§2.2) runs on the three Qwen models only: the 10 heads with the largest mean real restored fraction (≥ 20 tasks), against 3 draws of 10 random heads from the same layers; mean-ablation = each head's mean over the positions of the task's clean prompt; 100 eligible test tasks (enough per the power analysis); first action = greedy, 96 new tokens, counted as targeting the gold if it names the gold file or a non-dunder part of the gold's qualified name.
- 2026-11-06 to 2026-11-07 (revision, A100 80 GB): §2.2's head ablation was re-run with heads in the first quarter of layers excluded and a well-formed-tool-call outcome. Specific at Qwen3-32B (gold first action −0.167 beyond random heads, conditional on a well-formed call); logit only at 4B; not separable from generic breakage at 1.7B. Sums of attribution across layers are no longer reported; localisation uses single-layer real patches only. Block F1 (Gemma 4 12B, 60 steps) and a repair check were added. See `results/paperA/revision/README.md`.
- 2026-11-09: repair scored by the SWE-bench harness: 2/100 under G, ET and gold files, so the check is at floor and uninformative. Part 2 ran on an MI350X and the revision on an A100; every comparison is within one platform, except as stated in `REPORTING_CAVEATS.md` §14.
