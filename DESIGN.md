# Design and methodology

**Working title:** *Do small coding agents represent the dependencies between their own tool calls, and does it matter? A scale study of tool benefit and internal tool-call structure.*

**Target venue:** ACL (via ARR), Interpretability & Analysis of Models for NLP track, January 2027 cycle. Long paper: 8 pages plus a mandatory Limitations section, the Responsible NLP checklist and appendices.

**Status:** DESIGN, not frozen. It is frozen by a git commit once the pre-freeze steps (§12) are done; that commit hash and date are the protocol freeze. Every change after the freeze goes in the deviations log (§13).

Everything done before this project, in `../Coding_Graphs/` (v1, v2, the roadmap round, SC1–SC7 on Colab), is **exploration**. It shaped this design. No exploratory number is reported as a finding; the paper may mention exploration only as "development", labelled as such. See `EXPLORATION.md`.

---

## 1. Question and contribution
**Questions.**
1. **Behaviour:** how much do structural tools (a code graph, an embedding index) help an off-the-shelf LLM agent localize the code to change, and how does that help vary with model size?
2. **Representation:** do these models build an internal representation of the dependencies between their own tool calls (which call's output feeds which later call)? Does that representation carry pairwise structure beyond each call's own properties, and does it causally drive the next action?
3. **Link (descriptive):** across sizes, does the representation line up with the tool benefit?

**Contributions.**
- A pre-registered scale study across 9 models in 2 families (Qwen3 0.6B–32B; Gemma 4 E2B, E4B, 12B), measured on a held-out test set, of the tool benefit for code localization without any fine-tuning.
- A relational probing method for tool-call dependency structure: a low-rank bilinear probe with a two-stage fit, plus a within-source matching test that separates pairwise matching from node-level properties. It was validated on planted synthetic structure before use.
- A causal test (interchange interventions with a behavioural outcome and dose-response) of whether the represented dependency drives the next tool call.

**Relevance.** Developers and small teams often cannot serve 30B+ models or fine-tune agents. LoRA or SFT needs teacher trajectories, GPU time and per-model retraining, while tools are free at inference. The paper quantifies what off-the-shelf tools buy at each size, and whether small models internally track how they use tools.

**Not claimed.**
- Issue resolution (patches);
- fine-tuned models;
- thinking mode;
- scaffolds other than this harness (stated as a limitation; Hardy et al. 2026);
- causality of the cross-size link.

---

## 2. Data
- **Development set:** the 500 SWE-bench Verified tasks, all used during exploration. From the freeze on they are used only for debugging, fit checks and smoke tests.
- **Test set:** 500 tasks drawn **once, after the freeze**, from the 1,794 tasks of the SWE-bench test split (`princeton-nlp/SWE-bench`, pinned revision) that are not in Verified.
  - The 12 repositories are the same as in Verified, so the harness, graph builder and precompute apply unchanged.
  - Stratified by repository, in proportion; `random.Random(20261024)`.
  - The id list is committed immediately after the draw.
- **Allowed before the confirmatory runs:** only what the pipeline needs per test task (repository snapshot at the base commit, code graph, hop labels, embedding cache). No agent output and no probe feature is computed on a test task before §8.
- **Localization target:** the definitions (functions, methods, classes) whose bodies the gold patch edits, mapped to graph node ids (`hop_depth.patch_targets`). Function-level metrics use tasks with at least one function-level target.
- **Limitation (stated):** these tasks are not human-screened like Verified. The target is still well defined. Results are also reported per repository.

## 3. Agent, tools and arms (fixed harness)
- **Harness:** `code/loc_agent.py` (path-fixed; with the end-of-run integrity check, §11).
  - One localization episode per (task, arm): system prompt, issue text (≤ 6,000 chars), at most 30 tool steps, 32k context, then `submit` with a ranked list of `path:QualifiedName` locations.
- **Arms** (tool sets offered to the model):
  - **G:** grep, read_file, list_dir;
  - **E:** G + semantic_search (Qwen3-Embedding-0.6B over definitions);
  - **T:** G + find_entity, graph_neighbors (code graph: contains / calls / imports / inherits, 1–2 hops);
  - **ET:** G + both.
- **Serving:** vLLM, one session per model.
  - All arms and decodings of a model run in that session.
  - Thinking off (`--no-think` / `enable_thinking=False`).
  - Tool-call parser: hermes for Qwen3, gemma4 for Gemma 4.

## 4. Models (9; pinned Hugging Face revisions)
- **Qwen3 hybrid:** 0.6B, 1.7B, 4B, 8B, 14B in BF16, and 32B as the official FP8 checkpoint (`Qwen/Qwen3-32B-FP8`).
- **Gemma 4 instruction-tuned:** E2B, E4B, 12B (BF16).
- **Precision control:** Qwen3-14B-FP8 vs Qwen3-14B (BF16), same arms, paired by task. It shows how much FP8 alone moves the 14B results and so bounds the 32B comparison.

## 5. Behavioural study
**Runs.** Per model: arms G, E, T, ET × 500 test tasks × {greedy, T = 0.7 seeds 1, 2, 3, 4}, i.e. 10,000 episodes; 90,000 for the 9 models. The FP8 control uses greedy + seeds 1–2 (6,000 episodes).

**Primary metric: canonical function Acc@10.**
- The top-10 submitted function-level entries are scored against the gold definitions with the harness's match rule: exact, or one nested inside the other.
- First, each submitted name is repaired to a graph id with a conservative rule:
  - `::` becomes `.`;
  - `(...)` is stripped;
  - a short name unique in the named file is resolved;
  - `file.py:N` maps to the enclosing definition.
- **Why:** the strict exact-id rule favours arms whose tools print exact ids (exploration audit).
- **Secondary metrics:** strict function Acc@10 and file Acc@5.
- **Primary data:** the T = 0.7 seeds, averaged per task. Greedy is reported separately; it is not deterministic on vLLM.

**Hypotheses.**
- **H1 (tool gain per model).** For each of the 9 models and each tool arm (E, T, ET), Acc@10 is above G.
  - Test: paired per-task difference averaged over the seeds; BCa bootstrap CI (task resamples) and sign-flip permutation p.
  - Holm over 9 × 3 = 27 tests.
- **H2 (gain depends on size, Qwen3).**
  - Test: GEE logistic `correct ~ C(arm) * C(size)`, arms G and ET, seed episodes, clustered by task (exchangeable); Wald test of the interaction.
  - Secondary: paired contrasts of the per-task ET − G gain (1.7B vs 32B, 4B vs 32B) and a log-size trend.
  - Gemma 4: the same model, reported as a second-family replication.
- **H3 (small + tools vs large without, non-inferiority).**
  - Qwen3-4B-ET is not worse than Qwen3-32B-G by more than **5 points** of Acc@10.
  - Test: one-sided 95% paired bootstrap lower bound > −0.05.

**Descriptive (no tests):**
- accuracy per hop-distance bucket (LocAgent's measure);
- per repository;
- tool-use rates, P(gold submitted | gold shown by a tool);
- cost per task: tokens, seconds, VRAM.

## 6. Probe study
**6.1 Trajectories and exact replay.**
- **Sample:** per model, 300 trajectories with ≥ 2 tool calls, sampled from its seed-1 run, stratified by arm (`random.Random(0)`). The seed-2 run gives the seed replicate (§6.6).
- **Replay:** each trajectory is teacher-forced through the same model that produced it, from its own generation-time views.
  - For every assistant turn, the model sees exactly the prompt it was served (chat template, the arm's tool schemas, the empty think block), followed by the turn it generated.
  - History is shared through a KV cache that is rolled back after each turn.
  - **Exactness check:** every replayed prompt length must equal the prompt size the harness logged, and turns with prefix-inconsistent renders are dropped and counted.
- **Model-family adapter:** Gemma 4 ends a call with `<tool_call|>`, inlines tool responses in the model turn, and takes arguments as objects. The adapter must pass the same checks on development traces before the freeze.

**6.2 Call representation.**
- The residual stream (block output) at the token right after each call's end marker, at 7 relative depths {0, .22, .44, .64, .78, .89, 1.0} of the model.
- The call vector h is the mean over those depths.
- Same model and precision as the behavioural run (32B in FP8).

**6.3 Dependency labels (oracle).**
- **Primary (typed rule B):** edge i → j if a string argument value of call j (≥ 4 chars) occurs as a whole token in call i's output and does **not** occur in the issue text, so values copied from the issue are not credited to a tool.
- **Secondary (literal rule A):** a ≥ 4-character substring of call i's output occurs in call j's arguments. In exploration it marked 30–82% of pairs as edges (paths recur everywhere), so it is reported only as a sensitivity check.
- **Transitive-only labels:** closure(B) minus B.

**6.4 Probe (fixed settings, no tuning).**
- **Low-rank bilinear form:** score(i, j) = (U hᵢ)·(V hⱼ) + aᵀhᵢ + cᵀhⱼ + wᵀpos(i, j) + b, with pos = [i, j, j−i, n, j/n]. Features are standardised on the training fold.
- **Settings:** rank 32, Adam (lr 1e-3, weight decay 1e-4), balanced BCE, seed 0.
- **Two-stage fit:**
  1. Node and position terms (300 epochs).
  2. The bilinear term on top of the frozen stage-1 score. Its initial scores have standard deviation 0.1, and its epochs (≤ 300, checked every 10) are chosen on 20% of the *training* tasks.
- **Why two stages:** a joint fit let the bilinear term fit noise in exploration.
- **CV:** 10-fold, grouped by task; AUROC over out-of-fold scores.

**6.5 Estimands and hypotheses (per model).**
- **PR1 (decodable beyond order):** D_pos = AUROC(bilinear + pos) − AUROC(pos) > 0.
- **PR2 (relational).**
  - D_rel = AUROC(bilinear + node + pos) − AUROC(node + pos) > 0.
  - **The matching test, which is decisive.** For each source call i, its true dependents are ranked against later calls that depend on some *other* call. Both share the "is a dependent" property, so only an i↔j match separates them. Statistic: pooled within-source AUC > 0.5.
  - PR2 holds if the matching AUC CI excludes 0.5 and D_rel > 0.
- **PR3 (scale, Qwen3):** trend of D_pos, D_rel and matching AUC in log-size (weighted regression with task-cluster bootstrap). Gemma 4 is a second-family replication.
- **PR4 (multi-hop):** PR1/PR2 on transitive-only labels.
  - Power warning: in exploration the 0.6B model had very few transitive edges, so per-model power is reported and underpowered cells are labelled.
- **PR5 (topology vs value).** Teacher-forced counterfactual replays at each trajectory's median call:
  - (a) value swap: one printed id or path replaced by another valid one;
  - (b) structural: the output emptied.

  The estimand is the shift of the decoded DAG against clean (symmetric difference), Cohen's d per perturbation. Prediction: (a) small, (b) large.
- **PR6 (causal; §6.7).**
- **Multiplicity:** Holm over models within each of PR1, PR2 and PR6.

**6.6 Controls and baselines (each reported beside the estimands).**
- **Baselines:**
  - position only;
  - node only (the concatenation probe, i.e. node-level properties);
  - node + position;
  - scaffold (tool names + position, no residuals).
- **Untrained network:** a randomly initialised model of the same architecture (seed 0), through the same pipeline.
- **Hewitt–Liang control:** 200 label permutations of the bilinear probe; empirical p.
- **Seed replicate:** the whole probe on seed-2 trajectories. Estimands must agree in sign; differences are reported.
- **Rank sensitivity:** rank 8 and 64.
- **Oracle sensitivity:** rule A.

**6.7 Causal test (PR6).**
- **Intervention.** In the clean replay, the residual at the source call i's boundary token, at layer ℓ ∈ {.44, .64, .78} relative depth, is replaced with the state from a *donor*: the same trajectory with call i's output structurally perturbed (PR5b). This is an interchange intervention, do(h := h_donor). Inputs after i, weights and the forward pass stay identical, so the effect of the state on what follows is causal by construction. Statistics generalise over pairs and rule out generic disruption.
- **Outcomes:**
  - Y1: the probe's edge score for (i, j) at a later, *non-patched* boundary j.
  - Y2 (behavioural): the teacher-forced log-probability of call j's dependent argument tokens.
  - The realised next-call change is also reported.
- **Within-pair controls:**
  1. a norm-matched random-direction patch;
  2. a value-swap donor (PR5a);
  3. a patch at a non-source boundary;
  4. layer 0.
- **Statistics:**
  - Effect: mean (structural donor − control); paired sign-flip test (10,000 flips) and BCa task-cluster CI.
  - **Dose-response:** h + α(h_donor − h) with α ∈ {0, .25, .5, .75, 1}; slope of Y2 ~ α + (1 | pair).
  - Up to 150 source calls per model (those with at least one oracle dependent).
- **Limits (stated).** The test can show the represented dependency drives the next action within a trajectory. It does not make the cross-size link causal, and patching can create off-distribution states; donors are real counterfactual runs, and control 1 bounds generic disruption.

**6.8 Link (descriptive).** Per model, D_pos, D_rel and matching AUC are set against the ET − G tool gain (H1). Nine points; no significance claim.

**6.10 Robustness tests for anticipated objections (pre-registered; `OBJECTIONS.md`).** Every test there, with its decision rule, is part of this design. The must-haves:
- **O1:** is the probe more than string overlap? Lexical baselines and D_lex, lexically matched hard negatives, and the string-break counterfactual.
- **O2:** common-input replay. The same 297 trajectories go through all 9 models, so the scale trend is not a data artefact.
- **O3:** AUROC and the matching test stratified by tool type and distance.
- **O4:** resample-ablation control for the causal test.
- **O10:** a no-repository memorisation control for the behavioural results.

A claim whose decision rule in `OBJECTIONS.md` fails is not made; the paper reports the failed test instead.

**6.9 Secondary, appendix (static repository-graph probe).** Only if budget remains.
- Call / inherit / two-hop relations between definitions in source files (`code/probe2_contexts.py`, `code/probe_static.py`).
- Two-hop labels require a *causally visible* intermediate (in exploration, 22% of two-hop pairs were not).
- A counterfactual alias set breaks the name cue.

## 7. Statistics conventions (whole paper)
- **Inference:** on paired, item-level differences (Miller 2024; Dror & Reichart 2018), with standard errors / bootstrap resampling clustered by task.
- **Tests:**
  - t / CLT intervals for means of many bounded items;
  - BCa bootstrap (2,000 task-level resamples, seed 0) for AUROC-type and composite statistics;
  - sign-flip permutation p (10,000).
- **Non-inferiority / equivalence:** one-sided bounds or TOST against margins fixed here.
- **Sample sizes:** from power analysis on development data (`EXPLORATION.md` §3), never from a fraction of the population.
- **Seeds:** all random choices are seeded: decoding seeds 1–4, `random.Random(0)` for samples, `random.Random(20261024)` for the test draw, seed 0 for fits and bootstraps.

## 8. Confirmatory run blocks (all on the test set, after the freeze)

| Block | Content | Size |
|---|---|---|
| B1 | behaviour, 9 models | 90,000 episodes |
| B2 | FP8 precision control (Qwen3-14B-FP8) | 6,000 episodes |
| P1 | probe extraction, seed 1 | 9 × 300 trajectories |
| P2 | seed replicate, seed 2 | 9 × 300 |
| P3 | random-init control | 9 × 300 |
| P4 | PR5 counterfactual replays | 9 × 300 × 2 |
| P5 | PR6 patching | 9 × ≤ 150 source calls × 4 conditions × 5 α × 3 layers |
| A | frozen analysis scripts | — |

## 9. Hardware and software
- **Hardware:** every confirmatory number comes from one platform: CloudRift, one instance type (2× RTX 5090, 32 GB each).
  - Small models run two at a time, one per GPU.
  - 14B and 32B use both GPUs (vLLM tensor parallel; `device_map="auto"` for the probe).
  - Memory fit is verified on the card before the freeze (`tooldag_probe.py fitcheck`; vLLM smoke tests).
  - With one platform, no cross-hardware comparison is needed for the claims. The paper cites Du et al. (TMLR 2026) on the hardware sensitivity of numerics.
- **Software:** pinned package versions, model and dataset revisions; an environment record per session (pip freeze, GPU, driver, CUDA, versions, md5 of every script and input).
- **Storage:** results are written to local disk, checked (§11), then copied with md5 verification.

## 10. Budget
About 94 GPU-hours (CloudRift on demand, about \$1.30/h for 2× RTX 5090), about \$120. That is 85 for the core blocks below plus about 9 for the `OBJECTIONS.md` tests, with an O8 human oracle audit of about 4–6 annotator-hours:

| Item | GPU hours |
|---|---|
| B1 | ~25 |
| B2 | ~2.5 |
| Test-set precompute | ~2 |
| P1–P5 | ~30 |
| Fit checks and reruns | ~25 |

Reserving an instance is not justified: expected utilisation is about 50%, against a break-even of about 90%.

## 11. Safeguards (from failures seen in exploration)
1. **Trace integrity.** At the end of every run, the set of non-error result keys must equal the set of trace keys, or the run fails (`INTEGRITY FAIL`). Exploration lost traces when a network-mounted file silently stopped accepting writes.
2. **Canonical scoring** (§5).
3. **Exact replay checks** (§6.1).
4. **Two-stage bilinear fit** (§6.4).
5. **Gemma adapter** checks (§6.1).
6. **No layer or hyperparameter selection on test data:** fixed settings, a fixed depth pool, and early stopping on training tasks only.

## 12. Order of work
1. Pre-freeze, on the development set only:
   - port the behaviour runner from Colab notebooks to a CloudRift script;
   - write and check the Gemma adapter;
   - run fit checks on the instance;
   - run an end-to-end smoke run of every block on 3 development tasks.
2. **Freeze:** commit `DESIGN.md` and `code/`; record the hash.
3. Draw the test set and commit the id list; run the precompute.
4. B1, then B2. P1, then P2 and P3, then P4 and P5.
5. Run the analysis with the frozen scripts; write the paper.

## 13. Deviations log
(empty)
