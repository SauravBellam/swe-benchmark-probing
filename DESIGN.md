# Design and methodology

**Working title:** *Do small coding agents represent the dependencies between their own tool calls, and does it matter? A scale study of tool benefit and internal tool-call structure.*

**Target venue:** ACL (via ARR), Interpretability & Analysis of Models for NLP track, January 2027 cycle. Long paper: 8 pages plus a mandatory Limitations section, the Responsible NLP checklist and appendices.

**Status:** DESIGN, not frozen. **The freeze waits for external review**: it is not done until a reviewing professor has responded, even if every pre-freeze step (§13) is complete. Once frozen, it is fixed by a git commit; that commit hash and date are the protocol freeze. Every change after the freeze goes in the deviations log (§15).

Everything done before this project, in `../Coding_Graphs/`, is **exploration**. It shaped this design. No exploratory number is reported as a finding; the paper may mention exploration only as "development", labelled as such. See `EXPLORATION.md`.

---

## 1. Question and contribution
**Questions.**
1. **Behaviour:** how much do structural tools (a code graph, an embedding index) help an off-the-shelf LLM agent localize the code to change, and how does that help vary with model size?
2. **Representation:** do these models build an internal representation of the dependencies between their own tool calls (which call's output feeds which later call)? Is that representation more than string overlap and more than each call's own properties, and does it causally drive the next action?
3. **Link (descriptive):** across sizes, does the representation line up with the tool benefit?

**Contributions.**
- A pre-registered scale study across 9 models in 2 families (Qwen3 0.6B–32B; Gemma 4 E2B, E4B, 12B), on a held-out test set, of the tool benefit for code localization without any fine-tuning.
- A relational probing method for tool-call dependency structure:
  - a low-rank bilinear probe with a two-stage fit;
  - a within-source matching test that separates pairwise matching from node-level properties;
  - lexical and counterfactual controls that separate dependency from string overlap.

  It was validated on planted synthetic structure before use.
- A causal test (interchange interventions with a behavioural outcome, controls and dose-response) of whether the represented dependency drives the next tool call.

**Relevance.** Developers and small teams often cannot serve 30B+ models or fine-tune agents. LoRA or SFT needs teacher trajectories, GPU time and per-model retraining, while tools are free at inference. The paper quantifies what off-the-shelf tools buy at each size, and whether small models internally track how they use tools.

**Not claimed.**
- Issue resolution (patches);
- fine-tuned models;
- scaffolds other than this harness;
- causality of the cross-size link;
- any scaling law.

---

## 2. Data
- **Development set:** the 500 SWE-bench Verified tasks, all used during exploration. From the freeze on they are used only for debugging, fit checks and smoke tests.
- **Test set:** 500 tasks drawn **once, after the freeze**, from the 1,794 tasks of the SWE-bench test split (`princeton-nlp/SWE-bench`, pinned revision) that are not in Verified.
  - Same 12 repositories, so the harness, graph builder and precompute apply unchanged.
  - Stratified by repository, in proportion; `random.Random(20261024)`.
  - The id list is committed immediately after the draw.
- **Allowed before the confirmatory runs:** only what the pipeline needs per test task (repository snapshot at the base commit, code graph, hop labels, embedding cache). No agent output and no probe feature is computed on a test task before the runs in §10.
- **Localization target:** the definitions (functions, methods, classes) whose bodies the gold patch edits, mapped to graph node ids. Function-level metrics use tasks with at least one function-level target.
- **Task dates:** each task's creation date is recorded. Results are reported separately for tasks created before and after each model family's documented training cutoff (§5.4).
- **Results are also reported per repository.** These tasks are not human-screened like Verified.

## 3. Agent, tools and arms (fixed harness)
- **Harness:** `code/loc_agent.py`.
  - One localization episode per (task, arm): system prompt, issue text (≤ 6,000 chars), at most 30 tool steps, 32k context, then `submit` with a ranked list of `path:QualifiedName` locations.
- **Arms:**
  - **N (no repository):** the issue only, one turn, no tools. The model names the locations directly. This measures how much a model knows from the issue text and from pre-training alone (§5.4).
  - **G:** grep, read_file, list_dir.
  - **E:** G + semantic_search (Qwen3-Embedding-0.6B over definitions).
  - **T:** G + find_entity, graph_neighbors (code graph: contains / calls / imports / inherits, 1–2 hops).
  - **ET:** G + both.
- **Serving:** vLLM, one session per model.
  - All arms and decodings of a model run in that session.
  - Thinking off (`enable_thinking=False`).
  - Tool-call parser: hermes for Qwen3, gemma4 for Gemma 4.
- **Prompt variants:** two alternative system prompts with the same instructions in different wording, written before the freeze (§5.4).

## 4. Models (9; pinned Hugging Face revisions)
- **Qwen3 hybrid:** 0.6B, 1.7B, 4B, 8B, 14B in BF16, and 32B as the official FP8 checkpoint (memory).
- **Gemma 4 instruction-tuned:** E2B, E4B, 12B (BF16).
- **Precision control:** Qwen3-14B-FP8 vs Qwen3-14B (BF16), same arms, paired by task. It shows how much FP8 alone moves results, which bounds the 32B comparison.

## 5. Behavioural study
### 5.1 Runs
- **Main runs.** Per model: arms G, E, T, ET × 500 test tasks × {greedy, T = 0.7 seeds 1, 2, 3, 4} = 10,000 episodes; 90,000 for the 9 models.
- **Arm N:** greedy + seeds 1–2 per model.
- **FP8 control:** greedy + seeds 1–2.

### 5.2 Metrics
- **Primary: canonical function Acc@10.**
  - The top-10 submitted function-level entries are scored against the gold definitions (match = exact, or one nested inside the other).
  - First, each submitted name is repaired to a graph id with a conservative rule:
    - `::` becomes `.`;
    - `(...)` is stripped;
    - a short name unique in the named file is resolved;
    - `file.py:N` maps to the enclosing definition.
  - This keeps arms whose tools print exact ids from being favoured over arms that see only `path:line` text.
- **Secondary:** strict function Acc@10 and file Acc@5.
- **Primary data:** the T = 0.7 seeds, averaged per task. Greedy is reported separately, since it is not deterministic on vLLM.

### 5.3 Hypotheses
- **H1 (tool gain per model).** For each model and each tool arm (E, T, ET), Acc@10 is above G.
  - Test: paired per-task difference averaged over the seeds, with a BCa bootstrap CI over tasks and a sign-flip permutation p.
  - Holm over 9 × 3 = 27 tests.
- **H2 (gain depends on size, Qwen3).**
  - Test: GEE logistic `correct ~ C(arm) * C(size)`, arms G and ET, seed episodes, clustered by task; Wald test of the interaction.
  - Secondary: paired contrasts of the per-task ET − G gain (1.7B vs 32B, 4B vs 32B) and a log-size trend.
  - Gemma 4: the same analysis, reported as a second-family replication.
- **H3 (small + tools vs large without, non-inferiority).** Qwen3-4B-ET is not worse than Qwen3-32B-G by more than **5 points** of Acc@10.
  - Test: one-sided 95% paired bootstrap lower bound > −0.05.

### 5.4 Built-in checks on the behavioural result
- **Pre-training knowledge (arm N).** Per model, arm-N accuracy is reported beside arm G.
  - If arm N reaches more than half of arm G's accuracy, that model's tool-gain result is flagged as possibly inflated by memorised fix locations, and H1/H2 are reported with and without the flagged models.
  - The before / after training-cutoff split (§2) is reported descriptively.
- **Format failures.** Per model and arm: no-submit rate, malformed entries, step-cap hits, context overflows. H1 is also re-estimated on episodes with at least one valid submitted entry, and both versions are reported.
- **Prompt wording.** Qwen3-4B and Qwen3-32B, arms G and ET, 500 tasks, greedy, under the two alternative system prompts. H3's direction must hold under both wordings; otherwise it is reported as prompt-dependent.
- **Thinking mode (optional, budget permitting).** Qwen3-4B and 14B with thinking on, arm ET, 100 tasks, greedy. Descriptive only.

### 5.5 Descriptive analyses (no tests)
- Accuracy per hop-distance bucket (LocAgent's measure) and per repository.
- Tool-use rates and P(gold submitted | gold shown by a tool).
- Cost per task: tokens, seconds, VRAM.

## 6. Probe study
### 6.1 Trajectories and exact replay
- **Own-trajectory sample:** per model, 300 trajectories with ≥ 2 tool calls from its seed-1 run, stratified by arm (`random.Random(0)`). The seed-2 run gives the seed replicate.
- **Common-input set:** 297 trajectories, 33 from each model's seed-1 run, stratified by arm. They are replayed through **every** model, rendered in that model's chat template with identical content. Because every model then sees the same inputs and labels, the scale comparison (PR3) does not depend on each model producing different trajectories.
- **Replay.** Each trajectory is teacher-forced from its generation-time views.
  - For every assistant turn, the model sees exactly the prompt it was served (chat template, the arm's tool schemas, the empty think block), followed by the turn.
  - History is shared through a KV cache that is rolled back after each turn.
  - **Exactness:** every replayed prompt length must equal the prompt size the harness logged; prefix-inconsistent turns are dropped and counted.
  - **Live check:** 20 trajectories per model are re-generated live with residual capture during decoding. They are compared with the replay, with equivalence pre-specified as mean cosine ≥ 0.999 at the boundaries and |ΔAUROC| ≤ 0.01 (TOST).
- **Model-family adapter.** Gemma 4 ends a call with `<tool_call|>`, inlines tool responses in the model turn, and takes arguments as objects. The adapter must pass the same checks on development traces before the freeze.

### 6.2 Call representation
- The residual stream (block output) at the token right after each call's end marker, at 7 relative depths {0, .22, .44, .64, .78, .89, 1.0}. The call vector h is the mean over those depths. The pooled setting is primary because it is fixed in advance.
- Same model and precision as the behavioural run (32B in FP8).
- **Also reported:** per-depth curves (all 7 depths are stored) and an alternative position, the last argument token of the call. The main conclusions are expected to hold at the pooled setting and at most single depths; where they do not, the paper says so.

### 6.3 Dependency labels
- **Primary (typed rule B):** edge i → j if a string argument value of call j (≥ 4 chars) occurs as a whole token in call i's output and does not occur in the issue text, so values copied from the issue are not credited to a tool.
- **Secondary (literal rule A):** a ≥ 4-character substring of call i's output occurs in call j's arguments. It is reported as a sensitivity check; it is very permissive in this domain because paths recur everywhere.
- **Transitive-only labels:** closure(B) minus B.
- **Human audit of the labels.**
  - 300 call pairs, sampled at random and stratified by rule-B label and model, are annotated independently by two people: "does call j use information produced by call i?".
  - Reported: precision and recall of rule B against the majority label, Cohen's κ, and the main estimands recomputed on the audited pairs.
  - If rule-B precision is below 0.8, label noise is reported as a major limitation and the audited-subset estimates are shown beside the main ones.

### 6.4 Probe (fixed settings, no tuning)
- **Low-rank bilinear form:** score(i, j) = (U hᵢ)·(V hⱼ) + aᵀhᵢ + cᵀhⱼ + wᵀpos(i, j) + b, with pos = [i, j, j−i, n, j/n]. Features are standardised on the training fold.
- **Settings:** rank 32; Adam (lr 1e-3, weight decay 1e-4); balanced BCE; seed 0.
- **Two-stage fit:**
  1. Node and position terms, 300 epochs.
  2. The bilinear term on top of the frozen stage-1 score. Its initial scores have standard deviation 0.1, and its epochs (≤ 300, checked every 10) are chosen on 20% of the *training* tasks.
- **CV:** 10-fold, grouped by task; AUROC and AUPRC over the out-of-fold scores. AUPRC is reported with its chance level, the positive rate.

### 6.5 Estimands and hypotheses (per model)
- **PR1 (decodable beyond order):** D_pos = AUROC(bilinear + pos) − AUROC(pos) > 0.
- **PR2 (relational dependency):**
  - D_rel = AUROC(bilinear + node + pos) − AUROC(node + pos): pairwise information beyond each call's own properties.
  - **Matching test:** for each source call i, its true dependents are ranked against later calls that depend on some *other* call. Both share the "is a dependent" property, so only an i↔j match separates them. Statistic: pooled within-source AUC.
  - **D_lex** = AUROC(bilinear + node + pos + lex) − AUROC(node + pos + lex), where lex holds string-overlap features between call i's output and call j's arguments: longest common substring, token Jaccard, number of shared ≥ 4-character tokens. This is the probe's gain after string overlap is already accounted for.
  - **Overlap-matched contrast:** rule-B dependents vs pairs whose strings overlap in the same way but carry no dependency (the shared value also appears in the issue and was copied from there), stratified by overlap length.
- **PR3 (scale, Qwen3).** Trend of D_pos, D_rel and the matching AUC in log-size (weighted regression with task-cluster bootstrap), estimated on the **common-input set**.
  - The own-trajectory trend is reported beside it, within strata of trajectory length, positive rate and arm, and after re-weighting every model to a common stratum distribution.
  - Gemma 4 serves as a second-family replication.
- **PR4 (multi-hop):** PR1 and PR2 on transitive-only labels. Per-model power is reported, and underpowered cells are labelled.
- **PR5 (topology vs value).** Teacher-forced counterfactual replays at each trajectory's median call:
  - **(a) value swap:** the shared value in call i's output is replaced by another valid id or path, while call j's arguments are left unchanged. The string link is broken but the plan is not.
  - **(b) structural:** call i's output is emptied.

  Estimands: the paired change in the (i, j) edge score, and the shift of the decoded dependency graph against clean (symmetric difference). Both are summarised as Cohen's d per perturbation.
- **PR6 (causal):** §6.7.
- **Multiplicity:** Holm over models within each of PR1, PR2 and PR6.

### 6.6 Controls and baselines (each reported beside the estimands)
- **Baselines with no model internals:**
  - position;
  - scaffold (tool names + position);
  - lexical (string-overlap features + position).
- **Node-only probe** (concatenation, node-level properties), alone and with position.
- **Stratified scores:**
  - AUROC within the same (tool_i, tool_j) type pair and within the same distance j − i;
  - the matching test restricted to candidates of the same tool type as the true dependent.
- **Label controls:**
  - Hewitt–Liang (200 global label permutations);
  - a structured control with labels permuted *within* each trajectory, keeping edges per trajectory and per tool type. Selectivity is real minus control.
- **Untrained network:** a randomly initialised model of the same architecture, through the same pipeline.
- **Dimension control:** the primary estimands after projecting every model's call vectors to 512 dimensions (PCA fit on training folds only), so model width does not stand in for probe capacity.
- **Sensitivity:** rank 8 and 64; rule A; the seed replicate (estimands must agree in sign; differences are reported).

### 6.7 Causal test (PR6)
- **Intervention.** In the clean replay, the residual at the source call i's boundary token, at relative depth ℓ ∈ {.44, .64, .78}, is replaced with the state from a donor: the same trajectory with call i's output structurally perturbed (PR5b).
  - This is an interchange intervention, do(h := h_donor). Inputs after i, weights and the forward pass stay identical, so the effect on what follows is causal by construction.
  - Statistics generalise over pairs and separate a specific effect from generic disruption.
- **Outcomes.**
  - Y1: the probe's edge score for (i, j) at a later, *non-patched* boundary j.
  - Y2 (behavioural): the teacher-forced log-probability of call j's dependent argument tokens.
  - The realised next-call change is also reported.
- **Within-pair conditions:**
  1. structural donor (the treatment);
  2. norm-matched random-direction patch;
  3. value-swap donor (PR5a);
  4. resample ablation: the state from a different trajectory's call of the same tool type;
  5. patch at a non-source boundary;
  6. layer 0.
- **Statistics.**
  - Effect: mean (structural − each control); paired sign-flip test (10,000 flips) and BCa task-cluster CI.
  - Dose-response: h + α(h_donor − h) for α ∈ {0, .25, .5, .75, 1}; slope of Y2 ~ α + (1 | pair).
  - Up to 150 source calls per model (those with at least one dependent).
- **Scope.** The test shows whether the represented dependency drives the next action within a trajectory. It does not make the cross-size link causal. Donors are real counterfactual runs, and conditions 2 and 4 bound generic disruption.

### 6.8 Link (descriptive)
Per model, D_pos, D_rel and the matching AUC are set against the ET − G tool gain (H1). Nine points; no significance claim.

### 6.9 Secondary, appendix: static repository-graph probe (only if budget remains)
- Call / inherit / two-hop relations between definitions in source files (`code/probe2_contexts.py`).
- Two-hop labels require a causally visible intermediate.
- A counterfactual alias set breaks the name cue.

## 7. Claim criteria (fixed before the runs)
A claim is made only if its criterion holds; otherwise the paper reports the outcome as it is.

| Claim | Criterion |
|---|---|
| Tools help model m (H1) | Holm-adjusted p < 0.05 and CI > 0 for that arm; reported with the arm-N flag and the format-conditional estimate |
| Tool gain depends on size (H2) | GEE interaction Wald p < 0.05 |
| 4B + tools ≈ 32B without (H3) | lower bound > −0.05, under the main prompt and both alternative wordings |
| Dependency decodable beyond order (PR1) | D_pos CI > 0, Holm across models |
| Representation is relational and more than string overlap (PR2) | matching AUC CI > 0.5 (also within tool-type strata pooled over strata with ≥ 20 comparisons); D_rel CI > 0; D_lex CI > 0; overlap-matched AUROC CI > 0.5; and under PR5a the edge-score drop is less than half the PR5b drop, with CIs separated |
| Representation changes with size (PR3) | trend significant on the **common-input** set; if the own-trajectory trend disagrees, both are reported and the difference is attributed to the data |
| Dependency is causally used (PR6) | effect on Y2 above the random-direction, value-swap and resample controls (paired p < 0.05 after Holm) and dose-response slope > 0 |
| Labels are reliable | rule-B precision ≥ 0.8 in the human audit; otherwise flagged as a major limitation |
| Replay equals generation | live-check TOST passes; otherwise replay is reported as an approximation |

## 8. Statistics conventions (whole paper)
- **Inference:** on paired, item-level differences (Miller 2024; Dror & Reichart 2018), with resampling and standard errors clustered by task.
- **Tests:**
  - t / CLT intervals for means of many bounded items;
  - BCa bootstrap (2,000 task-level resamples, seed 0) for AUROC-type and composite statistics;
  - sign-flip permutation p (10,000).
- **Equivalence and non-inferiority:** one-sided bounds or TOST against margins fixed here.
- **Sample sizes:** from power analysis on development data (`EXPLORATION.md` §3).
- **Trends:** reported as monotone-trend tests with CIs and every per-size point shown; no scaling-law claim.
- **Seeds:** decoding seeds 1–4; `random.Random(0)` for samples; `random.Random(20261024)` for the test draw; seed 0 for fits and bootstraps.

## 9. Reporting and limitations (ACL requirements)
- **Limitations section:**
  - a single harness;
  - thinking off;
  - one programming language (Python);
  - a test set not screened like Verified;
  - FP8 32B;
  - probe claims about these 9 models;
  - causal claims within trajectories only.
- **Responsible NLP checklist:**
  - licenses: SWE-bench (MIT), Qwen3 (Apache-2.0), Gemma (Gemma terms);
  - compute (GPU-hours, hardware);
  - the annotation protocol and annotator status;
  - artifact release.
- **Released:** the frozen commit, the test-set id list, all trajectories, call vectors (or the scripts to regenerate them), and analysis outputs.

## 10. Confirmatory run blocks (all on the test set, after the freeze)

| Block | Content | Size |
|---|---|---|
| B1 | behaviour, 9 models, arms G/E/T/ET | 90,000 episodes |
| B2 | arm N (no repository), 9 models | 9 × 500 × 3 single-turn calls |
| B3 | FP8 precision control | 6,000 episodes |
| B4 | prompt-wording variants (Qwen3-4B, 32B; G, ET; greedy) | 2 × 2 × 2 × 500 episodes |
| P1 | probe extraction, own trajectories, seed 1 | 9 × 300 |
| P2 | common-input replay | 9 × 297 |
| P3 | seed replicate (seed 2) and random-init control | 9 × 300 each |
| P4 | PR5 counterfactual replays | 9 × 300 × 2 |
| P5 | PR6 patching | 9 × ≤ 150 source calls × 6 conditions × 5 α × 3 depths |
| P6 | live-generation check | 9 × 20 |
| H | human label audit | 300 pairs × 2 annotators |
| A | frozen analysis scripts | — |

## 11. Hardware and software
- **Hardware:** every confirmatory number comes from one platform: CloudRift, one instance type (2× RTX 5090, 32 GB each).
  - Small models run two at a time, one per GPU.
  - 14B and 32B use both GPUs (vLLM tensor parallel; `device_map="auto"` for the probe).
  - Memory fit is verified on the card before the freeze.
  - The paper cites Du et al. (TMLR 2026) on the hardware sensitivity of numerics.
- **Software:** pinned package versions, model and dataset revisions; an environment record per session (pip freeze, GPU, driver, CUDA, versions, md5 of every script and input).
- **Storage:** results are written to local disk, checked (§12), then copied with md5 verification.

## 12. Safeguards
1. **Trace integrity:** at the end of every run the non-error result keys must equal the trace keys, or the run fails.
2. **Canonical scoring** (§5.2).
3. **Exact replay and live check** (§6.1).
4. **Two-stage bilinear fit** (§6.4).
5. **Gemma adapter checks** (§6.1).
6. **No layer or hyperparameter selection on test data:** fixed settings, a fixed depth pool, and early stopping on training tasks only.

## 13. Order of work and budget
**Pre-freeze (development set only):**
1. Port the behaviour runner from Colab notebooks to a CloudRift script, with arm N and the prompt variants.
2. Gemma adapter; fit checks on the instance.
3. Probe additions:
   - lexical features and the overlap-matched selector;
   - foreign-trajectory replay;
   - stratified scoring;
   - within-trajectory permutation;
   - PCA control;
   - alternative token position;
   - resample ablation;
   - decode-time capture;
   - label-audit sampler and annotation sheet.
4. Update the behaviour analysis for 9 models, arm N and format-conditional estimates.
5. End-to-end smoke run of every block on 3 development tasks.

**Freeze, then:**
1. Commit; record the hash.
2. Draw the test set; run the precompute.
3. Run the blocks: B1–B4, then P1–P6. The human audit runs in parallel.
4. Analysis with the frozen scripts; writing.

**Budget:** about 94 GPU-hours on CloudRift (about \$1.30/h for 2× RTX 5090), about \$120, plus about 4–6 annotator-hours for the label audit.

| Item | GPU-h |
|---|---|
| B1 | ~25 |
| B2–B4 | ~5 |
| Precompute | ~2 |
| P1–P6 | ~37 |
| Fit checks and reruns | ~25 |

## 14. Timeline (target: ARR January 2027)
- **Late Oct – mid Nov:** pre-freeze build and smoke tests; freeze.
- **Mid Nov – mid Dec:** test-set draw, precompute, B1–B4, P1–P6, human audit.
- **Mid Dec – January:** analysis and writing; internal review; submission.

## 15. Deviations log
(empty)
