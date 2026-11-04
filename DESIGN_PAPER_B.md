# Paper B: why structural tools help small coding agents more than large ones, and how the agents take the tools in (design in development, NOT frozen)

**Question.** Paper A found that the tool gain (ET − G) is larger for small models than for large ones in both families (H2: mean(Qwen3-1.7B, 4B) − 32B = +0.063, 95% CI [0.039, 0.089]; Gemma 4 E2B/E4B − 12B = +0.062 [0.037, 0.087]), and that the gain comes from what the tools return, not from having them (H4; `~/work/analysis/behaviour/behaviour_analysis.json`). Paper B asks **why**, and answers with interventions:
1. **Exposure headroom.** Do large models gain less because they already find the gold location with grep (exposure in G: Qwen3-0.6B 0.05, 4B 0.37, 32B 0.63, Gemma 12B 0.86), so the tools have less to add?
2. **Uptake.** Or do they convert a shown answer less well, and why: is the shown answer not registered in the state, or registered but not acted on?
3. **Substitution.** Or do they already know the answer, so that the tool's information is redundant?
4. **Termination.** Or do they fail to finish (Gemma 4 12B: 55% of episodes never submit, 51% hit the step cap)?
5. **How the tools are internalised.** What the state holds of the code graph the tools show, and whether the agent's actions depend on it.

**Status.** In development; combined with Paper A into one manuscript. The development pilot (`code/pilot/pilot_paperB.sh`, SWE-bench Verified, on the current instance) is a direction check first: is the size gap there on the development set, and is it causally exposure headroom? Its verdict (`results/power_analysis/pilot_paperB/DIRECTION.md`, decision rule written into the script before the data) decides whether Paper B is about the gap (Parts 1–2) or pivots to how the tools are represented (Part 3). Then the open choices (§6) are fixed, the design is frozen and registered, and the confirmatory Paper B run happens on a separate instance. Code: `code/analysis_mechanism.py` and the exposure arms in `code/loc_agent.py` (part 1), `code/tooldag_probe.py`, `code/tooldag_causal.py` and `code/analysis_uptake.py` (part 2), `code/graphrep.py` (parts 2 and 3).

**What Paper A's data suggest.** Paper A's tool effects are causal: the arms are assigned within task, so ET − G is the causal effect of the tools for each model, and H2 compares those causal effects across sizes. Two things Paper A does not establish: that size itself (rather than other differences between the models) causes the difference, and why the effect differs. The split below is descriptive only, because it conditions on whether the gold was shown, which the tools themselves change (episodes that show the gold are a selected, easier subset). Part 1 replaces it with interventions on exposure. A two-factor split of ET − G into an exposure part (the gold is shown more often) and an uptake part (a shown gold is submitted more often): Qwen3-0.6B 0.056 + 0.002; 4B 0.070 + 0.030; 8B 0.048 + 0.020; 14B 0.028 + 0.044; 32B 0.022 + 0.003; Gemma E2B 0.054 + 0.026; E4B 0.033 + 0.033; 12B 0.001 + 0.010. Large models have little exposure headroom left, and their uptake (P(correct | shown) 0.41 for Qwen3-32B, 0.25 for Gemma 12B) is not improved by the tools.

**What any account must also explain (Paper A amendment 1, `analysis/secondary/secondary_analysis.json`).**
- **The shell harness reverses the size pattern at 32B (S3).** SET − SG is +0.102 [0.078, 0.126] for Qwen3-32B-FP8, against ET − G +0.026 in the main harness; Qwen3-4B gains +0.128 and +0.101. The headroom account predicts this only if 32B's base exposure is much lower with the shell (SG) than with the main grep tools (G). I1 checks this.
- **The gain does not replicate at 32B on post-release tasks (S2):** ET − G +0.007 [−0.014, 0.027], against +0.114 for 4B. Headroom predicts high base exposure for 32B on those tasks too.
- **Uptake is ≈ 0 for most models (S1):** the uptake term of ET − G has a CI covering 0 for 7 of 9 models; it is positive only for Qwen3-4B (+0.033) and 14B (+0.032). U1 asks why a shown answer is not used.

**Prior work on the internal parts.** Structural probes (Hewitt and Manning 2019; reasoning graphs: Zhong et al., arXiv 2601.17593); causally editable static-analysis structure in code models (Rajput et al., arXiv 2610.39489); in-context graph representations (Park et al., arXiv 2501.00070; Kowalyshyn et al., arXiv 2605.08405).

## Part 1: behavioural mediation by intervention (the causal core)
**Arms** (`loc_agent.py`; block M of `runner.py`; all 9 models, the 500 test tasks, seeds 1–3; Paper A's G, ET and N runs are reused):
- **GI:** the G tools; before the agent's first turn, one scripted grep whose output is the definition lines of every gold definition (up to 3) and random distractors (definitions whose short name is unique in the repository), 10 lines, in grep's own format.
- **GIP:** identical, with the gold lines replaced by further distractors from the same seeded draw (same line count, same other lines, same slot order).
- **ETM:** the ET tools, with every semantic_search / find_entity / graph_neighbors line that shows a gold definition replaced by a random definition (the placebo rewrite, gold lines only); grep and read_file unchanged.

**Estimands per model** (`analysis_mechanism.py`; paired within task over the shared seeds; percentile bootstrap and sign-flip p over tasks):
- **M1, the effect of exposure:** GI − GIP, on the tasks where a function or class gold exists. Holm over 9 models.
- **M1h, the headroom test (primary for H2):** conversion c per model, the slope through the origin of the task-level M1 on the task's unexposed share (1 − the model's own exposure rate in G and GIP, 8 episodes). Exposure headroom predicts equal conversion across sizes: the size contrast mean(1.7B, 4B) − 32B of c covers 0, while the M1 and tool-gain contrasts are positive. A positive conversion contrast means small models also convert better (uptake); negative, large models convert better (headroom alone understates the gap). Gemma replication: mean(E2B, E4B) − 12B. Validated on synthetic data in both directions (`test/synth_mechanism.py`).
- **M2, the share through the gold:** ET − ETM and (ET − ETM)/(ET − G). Holm over 9 models.
- **M3, substitution:** M1 and the tool gain on tasks the model answers with no repository access (arm N, either seed) vs the rest.
- **M4, termination:** submit rates by arm, GI − GIP in the submit rate, and uptake among submitting episodes (separates "saw it but never answered" from "answered without it").
- **Descriptive:** the exposure / uptake split above, and the gain predicted from the change in exposure times the measured conversion, against the observed gain.

## Part 2: uptake inside the model (why a shown answer is or is not used)
- **Registration:** the tool-output probe (§2b below, H5): does the state at the response that showed the gold register it, beyond surface cues; does that state predict a correct episode?
- **Use:** its erasure test (H6): remove the "gold shown" direction across that response vs a random direction; outcome the log-probability of submitting the gold.
- **Reading a tool output at all:** the controlled graph questions with interchange interventions, DAS and attention-head ablation (§5.1). A model that answers these well but has low uptake in episodes fails at deciding, not at reading.
- **Per size:** each estimate per model, then the size contrasts as in Part 1. The question for H2: does registration, use or reading decline with size where uptake does?

## Part 2b: why a shown answer is not used, and the interface check (`code/analysis_uptake.py`)
**U1, recognition vs selection (per model; P1 extraction of Part 2, no new replay).** The gold probe of H5a (state + surface, fitted out of fold over all captured tool responses, grouped by task) scores every response. A gold-showing response is **registered** if its out-of-fold score is above the 95th percentile of the non-gold responses of the same tool family (a 5% false-positive rate, fixed now). An exposed episode is registered if any of its gold-showing responses is.
- **Estimands:** among exposed episodes, r_failure = P(registered | not correct) and r_success = P(registered | correct); the gap r_success − r_failure (task-cluster bootstrap CI and p); the same with the surface-only probe as the baseline; the AUROC of the episode's best gold score for predicting success.
- **Reading, fixed now:** r_failure ≥ 0.5 with a gap CI covering 0: **selection failures** (the answer was registered and not submitted). A gap CI > 0 with r_failure < 0.5: **recognition failures** (the state never registered it). Otherwise mixed. H6 then tests whether the registered information is used at all.
- **Per size:** r_failure and the gap per model, then the size contrast mean(1.7B, 4B) − 32B as in Part 1, descriptive. The question for H2 and S1: is the near-zero uptake of most models a reading problem or a deciding problem, and does that change with size?
- **Validated** on planted worlds (`analysis_uptake.py selftest`): selection world r_failure 0.99, gap CI [−0.02, 0.03]; recognition world r_failure 0.05, gap CI [0.83, 0.93]; the surface-only probe stays at the false-positive rate.

**I1, the interface check (Paper A's test data, descriptive; no new runs).** For the B9 models (Qwen3-4B, 32B-FP8): the S1 exposure / uptake / unexposed split of SET − SG next to that of ET − G; base exposure in G and SG; and the split of ET − G on the post-release tasks (B8).
- **The headroom account predicts:** exposure(SG) well below exposure(G) at 32B, and the shell gain carried by its exposure term. If instead 32B's shell gain is carried by uptake, or its base exposure is as high in SG as in G, the size gap of H2 is specific to the main harness's grep output and not headroom. The account is then revised before the freeze.
- **Validated** on synthetic Paper A results (base exposure .8 in G, .3 in SG): shell exposure term +0.30 vs main +0.05, uptake ≈ 0.
- **First run (2026-11-04, Paper A test data; orx run c3e5979e): the shell half is not interpretable yet.** The harness's shell exposure detector misses `grep -r` output without line numbers, which is what the models use, so exposure in SG reads 0.000 for both models. Before I1 is used, exposure must be re-detected from the traces with one rule applied to both harnesses: a printed definition line (`path:` followed by `def`/`class NAME`, or a `path:line` reference) mapped to the definition. The other halves stand: main ET − G for 32B is exposure +0.031 [0.019, 0.042], uptake −0.006; post-release ET − G for 32B is exposure +0.032 [0.016, 0.050], uptake −0.007, unexposed −0.018 [−0.031, −0.006]. So the missing post-release gain at 32B is not missing exposure.
- **Rerun with the uniform header-line detector (orx run ad57e9cf; `analysis_uptake.py` 4f7bcc5; 53,500 episodes).** The detector is precise against the logged exposure in the main harness, where that logging works: P(logged | re-detected) = 0.998 (4B), 1.000 (32B), 1.000 (E4B). Its recall is 0.71–0.78, because it counts header lines only and drops 13,123 ambiguous name matches.
  - **Base exposure, 32B:** G 0.254 vs SG 0.116; 4B: G 0.083 vs SG 0.058.
  - **The shell gain is exposure, as headroom predicts.** For 32B, SET − SG +0.102 = exposure +0.189 [0.166, 0.212], uptake −0.033, unexposed −0.054; the main-harness ET − G +0.026 = exposure +0.044 [0.030, 0.057], uptake −0.017. For 4B, the shell exposure term is +0.153 against +0.128 in the main harness. The plain shell leaves 32B more room to be shown the gold than the main grep tool does, and the tools fill that room. Reading: S3 is consistent with the exposure-headroom account.
  - **Post-release (B8), 32B:** base exposure 0.267, and the tools still add exposure (+0.042 [0.025, 0.061]); the total of +0.007 comes from small negative uptake (−0.013) and unexposed (−0.022) terms. The missing post-release gain at 32B is not explained by headroom.
  - **Uptake depends on the exposure rule.** With header-line exposure, the uptake term of ET − G is ≤ 0 for every model checked (4B −0.008, 32B −0.017, E4B −0.025), where S1's span-based exposure gave +0.033 for 4B. U1 should therefore be read on the probe's registration of the response, not on the sign of S1's uptake term.

## Part 3: how the graph tools are internalised (§§2–5 below)
**Moving to manuscript 2** (a standalone paper on how agents internalise tool outputs, on its own instance; pilot: `PHASE=representation bash code/pilot/pilot_paperB.sh WORK`). It stays specified here until its own design document exists; manuscript 1 then cites it and does not report its estimands.
The code-graph probes (G1–G5), the controlled graph questions (C1), erasure of the graph subspace during navigation (C2) and rewiring the shown edge (C3).

## 1. What the development data already show (`results/power_analysis/pilot/`, `EXPLORATION.md` §6)
- **Per-call information is strong and grows with size.** Per-call features + position decode rule-B dependency labels at AUROC 0.79 / 0.93 / 0.94 (Qwen3-0.6B / 4B / 32B).
- **No relational signal beyond the per-call part.** D_rel ≈ 0 at all three sizes.
- **The earlier static code-graph probe** (exploration, 4B and 8B only) showed the same pattern: mostly per-entity or lexical signal.
- **A closing-token interchange patch has no measurable effect** on later calls (Y2 0.0004 nats; Y3 0 of 98). Information must be removed from the whole output, not one token.

## 2. Data (Parts 2 and 3)
- **Trajectories.** Own-model trajectories of Paper A: block B1 seed 1 (arms G, E, T, ET) and block B7 seed 1 (arm PL), all 9 models; up to 1,000 per model (the P1 sampling rule: at least two answered calls, round-robin over arms, `random.Random(0)`). Pilot: the same blocks on the development tasks.
- **Replay.** One forward pass over the trajectory's history before its final turn (the exact tokens the server saw, rendered by the model's chat template), with hidden states captured at 7 relative depths (0, .22, .44, .64, .78, .89, 1.0).
- **Entity mentions.** Every code-entity id in the rendered history after the issue (`path.py:Qualified.name`, or a file path) that is a node of the task's code graph. Token positions come from re-tokenising the rendered text; a trajectory whose re-tokenisation differs is dropped and counted. Up to 40 distinct entities per trajectory (a seeded random sample beyond that). An entity's **state** is the residual at the last token of its last mention; its first mention is kept as well.
- **The true graph.** The task's precomputed code graph (`hop_depth.build_graph`: contain, import, invoke and inherit edges, undirected). Labels per entity pair: adjacency over call / import / inherit edges (primary; a containment edge is readable from the ids), adjacency over all edge types, hop distance capped at 5.
- **The shown graph.** The edges the tools displayed before the final turn: raw `graph_neighbors` lines (`[hop h] u --rel--> v`) and `graph_closure` paths. In arm PL every displayed `v` is a random entity of the same repository, so the shown graph is randomised and decorrelated from the true one.
- **Surface covariates** (every estimand is beyond them): same file, containment readable from the names, shared directory depth, name-token Jaccard, token distance between the last mentions, number of tool messages mentioning both, mentioned on the same output line, mention counts, order, and entity kinds (`graphrep.COV_NAMES`).

## 3. Representation (probes)
**Probe.** The low-rank bilinear pair probe of `tooldag_probe` (rank 32, fixed settings, two-stage fit). D_rel = AUROC(bilinear + per-entity + covariates) − AUROC(per-entity + covariates): information about the relation of two entities beyond what each entity carries alone and beyond the surface. D_node = AUROC(per-entity + covariates) − AUROC(covariates). Inference: repeated grouped 10-fold CV by task with the corrected resampled t-test (Nadeau and Bengio 2003); task-cluster bootstrap as secondary.

**Estimands (per model).**
- **G1 (primary), the true graph where it was never shown.** Label: call / import / inherit adjacency; pairs whose edge was not displayed and is not readable from the names. A positive D_rel means the state carries code-graph relations that the context did not state: prior knowledge of the repository or inference from code the agent read.
- **G2, the shown graph.** Label: shown adjacency, non-placebo arms; beyond the same-line covariate (so beyond "both were printed on one line").
- **G3, placebo decorrelation (which graph does the state follow?).** In PL trajectories: shown adjacency with true adjacency as a covariate, and true adjacency with shown adjacency as a covariate. The shown edges are random by construction, so the two are separated by randomisation.
- **G4, structural distance probe** (Hewitt and Manning): ||Bᵀ(h_i − h_j)||² fitted to the true hop distance; estimand: the within-trajectory Spearman correlation of the probe's predicted distance with the residual of the true distance after a ridge regression on the covariates (probe on half of the training tasks, ridge on the other half, both scored on held-out tasks). Also reported: the Spearman correlation (DSpr) of the covariates, of the probe and of their combination. A difference of two cross-validated correlations is not used as the estimand: in the synthetic null it gave a false positive, because a covariates-only fit to noise is biased negative out of sample.
- **G5, first vs last mention.** G1 at each entity's first mention: is the relation present when the entity first appears, or only after the context has shown more?
- **Breakdowns (descriptive):** by arm (G, E, T, ET, PL), by depth, all edge types.

**Controls (every G estimand).** Within-trajectory label permutation (p and selectivity); an isomorphic relabelling control task (the label graph moved onto a random permutation of the trajectory's entities: same edge count and degree sequence; selectivity, Hewitt and Liang 2019); the untrained network (same architecture and tokenizer, random weights) through the whole pipeline; synthetic validation (`test/synth_graphrep.py`: planted relational, per-entity, surface-only and null structure must give the expected pattern).

## 4. Scale
All estimands for the 9 models, reported per size with CIs; a WLS summary slope on log total parameters, labelled descriptive (six Qwen sizes cannot support a scaling claim); Gemma 4 as a second family.

## 5. Causal tests
**5.1 Controlled graph questions (C1).** Items built from real `graph_neighbors` outputs of the harness on real repositories (`graphrep.py qa-build`), in the agent's own chat format: the outputs for two entities X1 and X2 with disjoint call / import / inherit neighbours, then "is Y a direct code-graph neighbour of X?". Three types: open-book 1-hop, open-book 2-hop (with the output for a neighbour Z of X1), closed-book (no tool output: "does X call Y?", prior knowledge). Every open-book item has a counterfactual entity Y′ from the other output and the answer after a swap.
- **Interchange interventions** between the mentions of Y and Y′ at each depth (`qa-run`): the full state (upper bound); the probe direction (which output a mention came from, fitted on training tasks); a random direction; DAS subspaces of rank 1, 4 and 16 trained on training tasks to produce the counterfactual answer (Geiger et al.); random subspaces of the same ranks; a self-swap (must be a no-op). Outcomes on held-out tasks: the movement of the yes − no margin toward the counterfactual answer, and the flip rate.
- **Attention heads.** Each head's zero-ablation effect on training items; then the top-k heads (k = 1, 4, 16) vs k random heads, on held-out items (models up to about 9B parameters).
- **Claim.** The model uses a graph representation for the answer if the probe or DAS subspace moves the answer toward the counterfactual more than a random subspace of the same rank (sign-flip p over tasks, Holm over models).

**5.2 Erasure in the agent's own trajectories (C2).** Units: "follow" events, where the agent queries an entity that a graph tool displayed as a neighbour and nothing earlier had named. At each entity-mention token of the history, the structural-probe subspace (G4's B, per depth) is mean-replaced; control: a random subspace of the same rank at the same tokens; a no-op check. Outcome: the log-probability of the followed entity's tokens in the agent's call. Estimand: drop(structural) − drop(random), per depth set.

**5.3 Rewiring the shown edge (C3, an input intervention).** In the same units, the followed entity v is replaced by another entity w of the same kind in the graph output that showed it. Outcome: [log p(w) − log p(v)] rewired − clean. A positive value means the agent's next step follows the graph it was shown; together with G3 it separates reading the context from prior knowledge.

**5.4 Secondary: tool outputs.** The tool-output probe (does the state register that a response showed the gold location; does that predict use) and its erasure test, as specified in §2b below (labels H5, H6).

## 6. Development pilot and the choices it fixes
`bash code/pilot/pilot_paperB.sh WORK` (models Qwen3-1.7B, 4B, 32B-FP8, Gemma 4 E4B; blocks B1, B2, B7 and M at seed 1 on the development tasks; every step of Parts 1–3; the untrained-network control on Qwen3-4B). Results: `results/power_analysis/pilot_paperB/`. Fixed after the pilot, before the freeze:
1. Feasibility per model: trajectories kept (offsets aligned, at least 3 entities), pairs and positives per estimand, follow events, controlled items answerable.
2. Effect sizes and the sample sizes for 80% power at the Holm level over 9 models (M1, M1h, M2, G1, C1, C2, C3, H6), including the number of seeds for block M.
3. The primary depth set for C1 and C2, and the DAS rank.
4. Which controlled item types enter the confirmatory test: a type whose clean accuracy is near chance cannot show a causal effect and is reported descriptively only.
5. Whether G5 and the per-depth breakdown stay in the confirmatory set.
6. U1 feasibility per model: exposed episodes in the P1 sample, failed ones among them, and the minimum detectable gap; the registration threshold stays at a 5% false-positive rate.
7. I1 is computed once on Paper A's data before the freeze (`PHASE=uptake` runs it when `WORK/results/B9` exists); its outcome decides whether Part 1's headroom account needs revising.
8. Exploratory additions to consider after the pilot: sparse-autoencoder features where public ones exist for these checkpoints, and Patchscope-style decoding of entity states.

## 7. Claims (draft; fixed at the freeze)
| Claim | Criterion |
|---|---|
| Being shown the gold location causes correct answers (M1) | GI − GIP: Holm-adjusted p < 0.05 over 9 models and CI > 0 |
| The size difference in tool gain is exposure headroom (M1h) | the conversion contrast's 95% CI covers 0 (and is within ±0.05: equivalence margin fixed at the freeze from the pilot's precision) while the tool-gain contrast is > 0 |
| Small models also convert better (uptake) | the conversion contrast's CI > 0 |
| The tool gain passes through showing the gold (M2) | ET − ETM: Holm-adjusted p < 0.05, CI > 0 |
| The state encodes the true graph beyond what was shown and beyond the surface (G1) | D_rel: Holm-adjusted p < 0.05 over 9 models and CI > 0; selectivity over the relabelling control > 0 |
| The state tracks the graph it was shown (G2, G3 shown) | as G1, for the shown label (in PL: beyond true adjacency) |
| Uptake failures are selection failures: the shown answer is registered but not submitted (U1) | per model: r_failure ≥ 0.5 and the gap r_success − r_failure has a CI covering 0; reported with the surface-only baseline |
| Uptake failures are recognition failures (U1) | per model: gap CI > 0 and r_failure < 0.5 |
| The model uses a graph subspace to answer graph questions (C1) | probe or DAS subspace minus random of equal rank: Holm-adjusted p < 0.05, CI > 0 |
| The agent's navigation depends on that subspace (C2) | drop(structural) − drop(random) > 0, as above |
| The agent follows the shown graph (C3) | rewiring effect > 0, as above |

**Not claimed:** that a probe finding is the mechanism (only the causal tests speak to use); behaviour beyond this harness; any scaling law.

## Appendix A: earlier drafts (kept for reference)

### Tool-output design (draft of 2026-10-29)
**Unit.** One tool response in an own-model trajectory: the residual at the token closing it (`</tool_response>` / `<tool_response|>`) and the mean over its content tokens, at 7 relative depths. Capture is implemented in `code/tooldag_probe.py` (`extract` writes `XR`, `XRS`).

**Labels** (all from the harness log; no annotation needed):
- **gold:** the response showed a gold definition (primary);
- **used:** a later call reuses a value from it (rule B);
- **tool family:** G (grep, read_file, list_dir), E (semantic_search), T (graph tools).

**Probe question.** What the state carries beyond surface cues: R = AUROC(state + surface) − AUROC(surface).
- **Surface cues:** tool family, output length, entities shown, lexical overlap with the issue, position.
- **Reporting:** per model and per tool family. This is the "how are grep, embedding and graph outputs represented" question.
- **Inference:** the same repeated-CV corrected t-test as before (`analyze-responses`).

**Causal test (draft).** On responses that showed the gold definition the model later submitted:
- **C1, content.** Empty the output and measure the drop in the log-probability of the submitted gold entity, against emptying a non-gold response of the same trajectory.
- **C2, representation.** Erase the probe's "gold shown" direction across the whole response span at depth ℓ. The controls are a random direction, the tool-family direction, and the same erasure on a non-gold span; a dose-response is included.

**Before its freeze.** Finish the code (C1/C2 runner, statistics, tests) and run a development pilot on Verified (Colab L4) to measure effect sizes and set sample sizes. Then freeze and register separately.

## 2b. Tool-output probe and its causal test (drafted for Paper A, moved here 2026-10-31; labels H5/H6 kept until renumbered)
### Probe (H5)
**Question.** When a tool shows the agent a gold definition, does the model's internal state register it, and does that state predict whether the agent goes on to submit it? Behaviour gives P(correct | gold shown) (§6.5); the probe asks whether a failure to use a shown answer is already visible in the state at the moment the model reads it. Across sizes, this separates "the tool output was not taken in" from "it was taken in but not acted on" as explanations of where the tool gain shrinks (H2).

**Data.** The P1 sample: per model, 1,000 trajectories of block B1, seed 1 (all four arms), drawn from the episodes with at least two answered calls, round-robin over the arms, each arm's list shuffled with `random.Random(0)` (`tooldag_probe.py extract`).
- **Replay.** Each trajectory is replayed through the model (transformers, bf16; Qwen3-32B in FP8 as served) from the logged token ids; served and replayed tokens are compared (token agreement, reported).
- **Unit.** One tool response. Its state is the residual stream at the token that closes the response (`</tool_response>` for Qwen3, `<tool_response|>` for Gemma 4), averaged over 7 relative depths (0, .22, .44, .64, .78, .89 and 1.0 of the layers; 0 is the embedding output).

**Labels** (from the harness log, no annotation):
- **gold:** the response showed a gold definition (the harness's `gold_revealed` for that call);
- **uptake:** only responses that showed a gold definition; label 1 if the episode ended correct (canonical Acc@10, §6.2).

**Estimand.** R = AUROC(state + surface) − AUROC(surface): what the state carries beyond surface cues.
- **Surface cues:** tool family (G / E / T), output length in characters and lines, number of entities shown, lexical overlap of the output with the issue, the call's position and the trajectory length.
- **Probe:** logistic (the stage-1 fit of the Paper B code, no bilinear term), fixed hyper-parameters, no tuning.
- **Inference:** grouped 10-fold CV by task, repeated 10 times, corrected resampled t-test (Nadeau & Bengio 2003): mean, 95% CI and p over the 100 fold values. Secondary: task-cluster bootstrap CI of the pooled out-of-fold estimate.

**Hypotheses** (per model, 9 models):
- **H5a (registration).** R_gold > 0.
- **H5b (registration predicts use).** R_uptake > 0.
- **Test:** Holm over the 9 models, separately for H5a and H5b. Supported if the Holm-adjusted p < 0.05 and the CI lower bound > 0.

**Reported beside it, not tested:**
- R per tool family (G, E, T), the "how are grep, embedding and graph outputs taken in" breakdown;
- for H5a, a control task (the same probe on permuted labels; selectivity, Hewitt & Liang 2019) and a within-trajectory label permutation;
- R and P(correct | gold shown) against model size, descriptively, with no trend test.

**Power.** No development estimate exists for these two labels (the development pilot measured call-pair labels, `results/power_analysis/pilot/`). The sample is fixed at 1,000 trajectories per model; the realised number of responses and the minimum detectable R at Holm level are reported. A model with fewer than 20 labelled responses, or one class only, is reported as not estimable.

**Interpretation limits.** A positive R shows that the state carries the information; it does not show the model uses it (that is H6, below). A positive R_uptake may reflect anything in the state that predicts success, so it is read together with R_gold and the behaviour.

### Causal test of the probe (H6)
**Question.** Does the agent use the information the H5 probe reads? If the "gold shown" direction is removed from the tool response that showed the answer, does the agent become less likely to submit that answer, more than after an equally large change in a random direction?

**Units.** From the P1 sample, per model: correct episodes (canonical Acc@10 = 1) in which a captured tool response showed a gold definition. The unit's response m is the first such response; its target is the first submitted entry that matches a gold definition (after the canonical repair). Up to N units per model, drawn with `random.Random(0)`; N is set from the pilot (provisional: 400).

**Outcome.** Y = the teacher-forced log-probability of the target entry's tokens in the final submit call, everything else in the trajectory unchanged (exact replay from the logged token ids). Drop = Y(clean) − Y(intervention).

**Direction.** Per depth, a balanced logistic regression on the closing-token states of P1 (label gold), fitted out of fold: 5 task folds, the unit's own fold excluded. v = the coefficient vector mapped back to the raw residual space, unit norm; m0 and m1 = the training means of v·h for non-gold and gold responses. Its held-out AUROC is reported.

**Interventions on response m** (`tooldag_causal.py h6`):
- **erase@F:** h ← h − (v·h − m0) v at every token of the response (content and closing token), so the probe reads "not shown"; F = one depth (.44, .64, .78) or all depths .22–.89 at once.
- **random@F (control):** the same shift size per token along a random unit direction (seeded per unit and depth).
- **close only:** erase and random at the closing token only.
- **dose:** h ← h − α (v·h − m0) v at all depths, α = 0 (a no-op check), 0.5, 1, 2.
- **content_gold:** response m replaced by the tool's empty output (how much the response matters at all).
- **content_nongold (control):** the same for a response of the trajectory that showed no gold definition.
- **Readout check:** the probe readout of response m's closing token at every depth, per condition (does the erased information come back at later layers?).

**Hypothesis H6 (per model).** τ = mean over units of [drop(erase@F*) − drop(random@F*)] > 0, where F* is the primary depth set fixed after the pilot (provisional: all).
- **Test:** task-cluster sign-flip p (10,000 flips) on per-task means, percentile bootstrap CI over tasks; Holm over the 9 models. Supported if the Holm-adjusted p < 0.05 and the CI lower bound > 0.
- **Reported beside it, not tested:** τ at each single depth and closing-token only; content_gold − content_nongold (the positive control); the share of the content effect carried by the direction, drop(erase)/drop(content_gold); the dose means; units where gold was shown once only; τ per tool family of response m; the readouts.
- **Interpretation:** a positive τ means the information along the probe direction in the tool response is used for the answer, beyond any change of that size. A null with a positive content effect means the answer travels by another route than this direction.

**Before the freeze: development pilot** (`code/pilot/pilot_h6.sh`, development set, Qwen3-0.6B, 4B, 32B and Gemma 4 E4B, 150 units each). It fixes F*, N (from the units needed for 80% power at the Holm level, capped by the units available) and the depth set. Results go to `results/power_analysis/pilot_h6/`.


---

## Appendix: the superseded dependency-pair design (kept for reference; replaced by §2)

## 7. Probe study
### 7.1 Trajectories
- **Own-trajectory sample.** Per model, from its seed-1 run: episodes with ≥ 2 non-submit tool calls that received an output. 1,000 are sampled (power analysis, `results/power_analysis/exploration_based.md` §3) by round-robin over arms (G, E, ET, T), each arm list shuffled with `random.Random(0)`.
- **Seed replicate.** The same procedure on the seed-2 run.
- **Common-input set.** 100 trajectories per model (the first 100 of its own sample, preserving the arm mix), 900 in total. They are replayed through **every** model, so the scale comparison is made on identical inputs and labels.
  - **Foreign replay:** a trajectory's message content (issue, tool calls, tool outputs) is rendered with the replaying model's own chat template and the original arm's tool schemas.

### 7.2 Replay (teacher forcing)
- **Per assistant turn k:**
  - H_k is the history render of messages[:k]; this is exactly what the server was sent in later requests;
  - G_k is the generation-time prompt, the render of messages[:k] with the generation prompt, ending in the empty think block;
  - the turn fed is G_k's tail followed by the turn's generated tokens.
- **Exact replay.** The generated tokens are the **logged generated token ids** (§4.5).
- **Canonical replay (fallback, flagged).** If ids are missing, the generated part is taken from the history render of messages[:k+1] beyond H_k. Because turn k is then the last message, the template keeps its think block, so this render already begins with G_k's tail and is used as is. (An earlier construction prepended G_k's tail a second time, producing two think blocks; that bug is fixed and regression-checked.) This render is the template's re-serialisation of the parsed call, not necessarily the generated tokens, so it is reported as canonical.
- **Rendering as the server rendered.** Messages are rendered exactly as vLLM hands them to the chat template: tool-call arguments parsed from JSON strings to objects, and, for Gemma 4 (whose template takes OpenAI content parts), every string content turned into a list of text parts. The prompt-size check pairs each model request with its first logged step entry (a turn with several tool calls logs one entry per call). With this, rendered prompt sizes equal the logged sizes on every turn checked on exploration trajectories: Qwen3-0.6B 1,473 / 1,473, Gemma 4 E2B 2,222 / 2,222, Gemma 4 12B 6,353 / 6,353 (`code/test/render_check.py`).
- **Non-append-only history.** Gemma 4 closes a model turn that holds text and a tool call with `<turn|>` while it is the last message and drops that token once the next message exists. The replay accepts a rewrite of at most the last 3 history tokens, takes the generated part after the longest common prefix, and rolls the KV cache back to the longest common prefix with the next request's history instead of assuming a pure append.
- **Unparsed calls.** A turn in which the model wrote tool-call markup the server could not parse has no logged call and therefore no call boundary.
- **Procedure:**
  1. Feed H_k into a KV cache (rolled back to its longest common prefix with what is cached).
  2. Feed the turn as a branch, capturing residuals at call boundaries and the logits over the generated part.
  3. Roll the cache back to H_k.
  4. Continue.
- **Verified before the freeze:** the cached replay equals a fresh forward pass per turn (relative difference ≤ 3 × 10⁻⁴, float16 storage) for tiny random-weight copies of all three architectures (Qwen3; Gemma 4 E2B with per-layer inputs and KV-shared layers; Gemma 4 12B), with 8-token sliding windows so every replay crosses them (`code/test/replay_equivalence.py`). Exact replay of trajectories generated through a Hugging Face stand-in for the server gave token agreement 1.000 and a mean log-probability gap of 3 × 10⁻⁶ (`code/test/hf_server_sim.py`).
- **Checks, reported per model:**
  - H_k must be a prefix of G_k and of H_{k+1}, and the canonical turn must begin with G_k's tail; failing trajectories are dropped and counted (not aborted);
  - len(G_k) must equal the logged `prompt_tokens`;
  - **token agreement:** the share of generated positions where the model's argmax equals the replayed token;
  - **numerics:** mean |log p_HF − log p_vLLM| over generated tokens (exact replays);
  - share of exact vs canonical replays;
  - turns past 24,000 tokens are dropped.
- **Gemma 4 adapter.** A call is `<|tool_call>call:name{…}<tool_call|>`, tool responses are inlined in the model turn as `<|tool_response>…<tool_response|>`, and arguments are passed as objects. The adapter passes the render checks on development traces of E2B and 12B (above); the full checks with real weights run in the smoke test.
- **Gemma 4 architecture.** All three Gemma 4 checkpoints load as multimodal models (`AutoModelForMultimodalLM`), and the 12B uses a different text-decoder architecture from E2B/E4B. The adapter locates the text decoder's embedding output and layer stack per architecture, captures text-decoder block outputs only, and must pass every check above on development traces for each of the three models.
- **Replay–serving agreement (replaces the earlier live check, which compared a forward pass with itself).**
  - Mean |log p_HF − log p_vLLM| over generated tokens of exact replays must be ≤ 0.05 nats. Both are the model's raw log-probabilities, before temperature.
  - Token agreement is reported but is not a criterion: trajectories are sampled at T = 0.7, so the replayed token is often not the argmax.
  - Pre-specified; if either fails, the probe results are reported as from a replay that departs from serving numerics by the measured amount.

### 7.3 Call representation
- **Position:** the token immediately after each tool call's end marker (`</tool_call>` for Qwen3, `<tool_call|>` for Gemma 4), in the turn's generation-time view.
- **Layers:** the block output (residual stream) at relative depths {0, .22, .44, .64, .78, .89, 1.0}, i.e. layer round(f · L). Depth 0 is the embedding output. Stored per call as float16.
- **Call vector:** h = mean over the 7 depths. The pooled vector is primary, because it is fixed in advance.
- **Also reported:** per-depth results, and an alternative position: the last token of the call's arguments, i.e. the last token before the end marker that is not whitespace, a closing brace or quote, or a string delimiter.

### 7.4 Dependency labels
Calls are indexed 0…n−1 in order (submit excluded). For i < j:
- **Primary (typed rule B).** Edge if some string value v in call j's arguments (any JSON nesting, stripped, length ≥ 4):
  - occurs in call i's output as a whole token: not preceded by `[\w./:-]`, not followed by `[\w/-]`;
  - and does not occur as a whole token in the issue text.
- **Secondary (literal rule A).** Edge if some 4-character window of call j's whitespace-normalised serialised arguments occurs in call i's whitespace-normalised output.
- **Transitive-only labels:** the transitive closure of B minus B.
- **Human audit.**
  - 300 pairs, stratified by model and rule-B label (150 positive, 150 negative), sampled with `random.Random(0)`.
  - Two annotators who are **not authors** label independently (recruitment and payment or volunteer status recorded; if only an author is available as the second annotator, this is stated) from a sheet showing call i's output and call j's arguments, answering "does call j use information produced by call i?" (yes / no / unclear).
  - Reported: Cohen's κ; precision and recall of rule B against the majority label (unclear excluded); estimands recomputed on audited pairs.
  - If precision < 0.8, label noise is reported as a major limitation.

### 7.5 Pairs and folds
- **Pairs:** all ordered pairs (i < j) of kept calls in a trajectory; transitive-only analyses exclude direct edges.
- **Position features:** pos(i, j) = [i, j, j − i, n, j / n].
- **Folds:** grouped 10-fold CV by task: tasks shuffled (numpy seed r) and dealt to folds in turn, so every pair of a task is in one fold. Seed 0 is the primary split; seeds 0–9 are the repetitions used for inference (§10).
- **Standardisation:** call vectors use training-fold mean and standard deviation.

### 7.6 Probe (fixed settings, no tuning)
- **Score:** s(i, j) = (U hᵢ)·(V hⱼ) + aᵀhᵢ + cᵀhⱼ + wᵀpos(i, j) + b, with U, V ∈ ℝ^{d×32}.
- **Loss:** binary cross-entropy with positive weight = negatives / positives.
- **Optimiser:** Adam, learning rate 1e-3, weight decay 1e-4 on U, V, a and c; seed 0.
- **Stage 1:** a, c, w, b from zero, 300 full-batch epochs.
- **Stage 2:** U and V on top of the frozen stage-1 score.
  - **Initialisation:** N(0, σ²) with σ = (0.01 / (32 d²))^{1/4}, so the initial bilinear scores have SD ≈ 0.1.
  - **Early stopping:** up to 300 epochs. Every 10 epochs, the loss is checked on 20% of the training-fold tasks (`random.Random(0)`); the best checkpoint is kept.
- **Why two stages:** in exploration a joint fit let the bilinear term fit noise; on node-only data AUROC fell from 0.87 to 0.65.
- **Outputs:** AUROC and AUPRC over pooled out-of-fold scores. AUPRC is reported with its chance level, the positive rate.
- **Variants** (same procedure): node-only (stage 1 without w), position-only (w, b), bilinear without node terms, and rank 8 and 64.

### 7.7 Estimands and hypotheses (per model)
- **PR1 (decodable beyond order).** D_pos = AUROC(bilinear + pos) − AUROC(pos).
- **PR2 (relational dependency).**
  - D_rel = AUROC(bilinear + node + pos) − AUROC(node + pos).
  - **Matching AUC.** For each source call i, positives are its rule-B dependents j. Negatives are later calls j′ that are not dependents of i but are rule-B dependents of some other call. Statistic: pooled within-source AUC, Σ over groups of (wins + ½ ties) / Σ over groups of |P|·|N|.
  - **D_lex** = AUROC(bilinear + node + pos + lex) − AUROC(node + pos + lex). lex = [length of the longest common substring of outputᵢ and argsⱼ; token Jaccard over ≥ 4-character tokens; number of shared ≥ 4-character tokens].
  - **Overlap-matched AUROC.** Rule-B positives vs hard negatives: pairs where a value of argsⱼ occurs as a whole token in outputᵢ but also in the issue, so rule B does not credit it. Stratified by the length of the shared value (4–8, 9–20, > 20 characters).
- **PR3 (scale, Qwen3; descriptive).**
  - Six model points cannot support an inferential trend that generalises over models, so PR3 is descriptive. Reported: each PR1/PR2 statistic per size with its task-cluster CI, on the **common-input set**, plus the WLS slope on log(total parameters) as a summary (its CI covers task resampling only, not between-model variation, and is labelled as such).
  - Also reported: the own-trajectory trend, within strata of trajectory length (2–4, 5–9, ≥ 10 calls), positive rate and arm, and after re-weighting every model to the pooled stratum distribution.
  - Gemma 4 serves as a second-family replication.
- **PR4 (multi-hop).** PR1/PR2 on transitive-only labels. Per-model power is reported, and cells with < 50 positives are labelled underpowered.
- **PR5 (topology vs value).** At each trajectory's median call m that has at least one rule-B dependent:
  - (a) **value swap:** the shared value in outputₘ is replaced by another valid entity id or path from the same repository, drawn with `random.Random(0)`. All later tokens are left unchanged.
  - (b) **structural:** outputₘ is replaced by the tool's empty response ("no matches" / "no neighbours").

  Both are teacher-forced replays. Estimands:
  - the paired change in the (m, j) edge score;
  - the change in the decoded graph (symmetric difference of edge sets at the F1-optimal threshold of the clean fold).

  Both are summarised as Cohen's d per perturbation.
- **PR6 (causal):** §8.
- **Multiplicity:** Holm over models within each of PR1, PR2 (separately for each component) and PR6.

### 7.8 Controls and baselines (reported beside every estimand)
- **No-residual baselines:**
  - position;
  - scaffold (one-hot tool types of i and j + position; standardised, logistic regression with C = 1 so the baseline is not over-regularised);
  - lexical (lex + position).
- **Node-only probe**, alone and with position.
- **Published linear probe (Sun & Kazakov V1):** scikit-learn logistic regression on standardised [hᵢ; hⱼ], C = 0.01, balanced classes, in the same folds.
- **Stratified scores:**
  - AUROC within each (toolᵢ, toolⱼ) pair and within each distance j − i ∈ {1, 2, 3, ≥ 4}, pooled over strata with ≥ 20 positives (strata decided once on the full data);
  - the matching AUC restricted to candidates of the same tool type as the true dependent.
- **Label permutations:**
  - Hewitt–Liang: 200 global permutations of the labels, refit each time; empirical p;
  - within-trajectory permutation, keeping each trajectory's edge count and tool-type composition; selectivity = real − control AUROC.
- **Untrained network:** the same architecture, randomly initialised (seed 0), through the same pipeline.
- **Dimension control:** call vectors projected to 512 dimensions by PCA fitted on each training fold, so model width does not stand in for probe capacity.
- **Sensitivity:** rule A, rank 8 / 64, the seed replicate (sign agreement required; differences reported).

### 7.9 Synthetic validation of the analysis code (before any real run)
`code/test/synth_tooldag.py`: 160 trajectories with call texts, so rule-B labels, lexical features and overlap-matched hard negatives are computed exactly as on real data. Planted structure:
- **relational:** a source carries its own key vector, a dependent carries its parents' keys;
- **per-call:** only "my output is reused" / "I reuse something";
- **null:** noise;
- **overlap:** the relational code for every pair sharing a string, including strings copied from the issue, which rule B does not credit (vectors that track string overlap, not dependency);
- **lexical:** null vectors, all information in the texts.

Results with the final analysis code (inference by repeated CV, §10):

| Planted | D_rel [95% CI] | Matching AUC | D_lex | Overlap-matched AUROC |
|---|---|---|---|---|
| relational | +0.251 [0.222, 0.279] | 0.760 [0.715, 0.805] | +0.056 [0.040, 0.073] | 0.744 [0.709, 0.779] |
| per-call | +0.022 [0.014, 0.030] | 0.480 [0.438, 0.522] | +0.005 [−0.001, 0.011] | 0.892 |
| null | +0.004 [−0.005, 0.014] | 0.465 [0.422, 0.508] | −0.007 [−0.015, 0.002] | 0.500 [0.462, 0.537] |
| overlap | +0.078 [0.061, 0.095] | 0.555 [0.505, 0.605] | +0.002 [−0.006, 0.009] | 0.504 [0.464, 0.544] |
| lexical | +0.004 [−0.005, 0.014] | 0.465 [0.422, 0.508] | −0.007 [−0.015, 0.002] | 0.500 [0.462, 0.537] |

- Only the relational case meets every PR2 criterion. The overlap case passes D_rel and the matching test but fails D_lex and the overlap-matched AUROC, which is why all criteria are required.
- D_rel picks up per-call conjunctions (+0.022 for per-call); the matching test does not.
- The published linear probe on [hᵢ; hⱼ] stays at chance (0.49) on planted relational structure.
- **What this validation changed.** With the task-cluster bootstrap of pooled out-of-fold scores (probes fitted once), the null case gave D_rel +0.010 [0.001, 0.019] and D_lex −0.008 [−0.014, −0.002]: false positives, because that interval ignores refitting variability. Hence the repeated-CV inference in §10.

The behavioural analysis has its own synthetic check (`code/test/synth_behaviour.py`): planted H1, H2 (+0.19, one-sided lower bound 0.152), the Gemma replication, H3 under all prompts, the arm-N flag, the thinking dependence, the FP8 null and the cross-hardware TOST (pass for an identical copy, fail for a +0.10 shift) are all recovered.

## 8. Causal test (PR6)
- **Units.** Per model, 600 source calls m with at least one rule-B dependent j (power analysis: minimum detectable effect 0.19 SD against all three controls jointly; 150 units would give 0.38 SD), sampled with `random.Random(0)` from the own-trajectory set.
- **Units.** Every rule-B dependent j of each sampled source m is an (m, j) pair.
- **Patch site.** The last token of tool response m: `</tool_response>` for Qwen3 (consecutive tool responses share one `<|im_end|>`, so that token is not specific to m) and `<tool_response|>` for Gemma 4. It is the first position that has read call m's output.
  - A position before the output, such as m's own call boundary, is identical in the clean and perturbed runs under causal attention, so patching there would be a no-op.
  - Secondary site: the boundary of call m+1, used only for pairs with j > m+1.
- **Intervention.** In the clean replay, the residual at the patch site, at relative depth ℓ ∈ {.44, .64, .78}, is replaced by h_donor (do(h := h_donor)).
  - The donor is the same trajectory replayed with outputₘ structurally perturbed (PR5b); h_donor is the residual at the donor's own response-closing token.
  - All later tokens of the clean run, the weights and the forward pass are unchanged; donor and clean sequences may differ in length before the patch site, which is stated.
- **Outcomes, per (m, j):**
  - Y1: the probe's edge score at j's (unpatched) boundary;
  - Y2: the teacher-forced log-probability of the dependent argument value's tokens in call j;
  - Y3: whether the next call changes, from a greedy decode in the Hugging Face replay (single sequence, deterministic; unlike batched serving).
- **Within-pair conditions:**
  1. structural donor (the treatment);
  2. random direction with the same norm as (h_donor − h);
  3. value-swap donor (PR5a);
  4. resample ablation: h from a call of the same tool type in another trajectory of the same model;
  5. patch at the closing token of a different tool response in the same trajectory, one that call j does not depend on;
  6. the same patch at depth 0 (embedding output). It is identical in clean and donor runs because the closing token is the same, so it is a zero check.
- **Dose-response.** h + α(h_donor − h) for α ∈ {0, .25, .5, .75, 1}, for the treatment condition at depth .64 only.
- **Replays per pair:** clean, conditions 1–5 at 3 depths, condition 6, and α ∈ {.25, .5, .75}: 20 partial replays from the patch site to call j, from a clean prefix cached up to the earliest patch site. Y3 is decoded (greedy, up to 160 tokens, to the end of the first call) at the turn of the first dependent of each source.
- **Direction.** Each control comparison is coded so that a positive value means the treatment moved the outcome more than the control: Y(control) − Y(treatment) for Y1 and Y2, Y3(treatment) − Y3(control). The dose-response outcome is the drop Y2(clean) − Y2(α).
- **Statistics.**
  - Per depth: τ = mean over pairs of [Y(condition 1) − Y(control c)] for each control c.
  - Two-sided sign-flip test (10,000 flips) on per-task means and percentile task-cluster bootstrap CI (2,000 resamples); Holm over 3 depths × 9 models, separately for each control.
  - Dose-response: mixed model Y2 ~ α + (1 | pair), testing the slope > 0.
- **Interpretation.** The effect is causal by construction within a trajectory; the controls separate a specific effect from generic disruption. The cross-size link is not causal.


### Superseded cross-hardware probe check
**12.1 Probe level (two-stage design).**
1. **Pilot, a census.** All 1,000 own trajectories of Qwen3-4B (seed 1) are extracted on both GPUs with identical code, pins, BF16 and inputs.
   - Probes are fitted on the 5090 features (main folds). Every held-out pair is scored from both feature sets with the *same* fitted probe, so the comparison is paired.
2. **All models, census.** The same census for each of the other 8 models: all 1,000 own trajectories of the P1 sample, extracted on both GPUs. (An earlier draft sized a smaller sample from the pilot to save compute; compute is not the constraint, so every trajectory is compared.) The pilot is kept as the first model run, so that a pipeline problem on the A100 shows up before the other eight.
3. **Endpoints (δ fixed now).**
   - EQ1: ΔAUROC for the primary probe (bilinear + node + pos), δ = 0.01.
   - EQ2: Δ of D_rel and of the matching AUC, each δ = 0.01.
   - EQ3 (descriptive): per-boundary cosine similarity and relative L2 difference of the pooled vectors; distribution, including the 1st percentile.
4. **Known risk.** Qwen3-32B-FP8 runs through different kernels on the A100, which has no FP8 hardware. If it fails, its probe results are reported with the GPU as a factor.

