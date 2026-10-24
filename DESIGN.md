# Design and methodology

**Working title:** *Do small coding agents represent the dependencies between their own tool calls, and does it matter? A scale study of tool benefit and internal tool-call structure.*

**Target venue (internal planning only):** ACL via ARR, Interpretability & Analysis of Models for NLP track, January 2027 cycle. Long paper: 8 pages plus Limitations, the Responsible NLP checklist and appendices.

**Status:** DESIGN, not frozen.
- **The freeze waits for external review.** The design is not frozen until a reviewing professor has responded, even if every pre-freeze step (§15) is complete.
- Once frozen, it is fixed by a git commit (hash and date recorded here and in the paper). Every later change goes in the deviations log (§17) with its date, reason and expected effect.

**Relation to earlier work.** Everything done before this project, in `../Coding_Graphs/`, is **exploration**. It shaped this design. No exploratory number is reported as a finding; it may appear only as "development", labelled as such (see `EXPLORATION.md`).

**Contents**
1. Questions, contributions, scope
2. Data
3. Code graph, gold targets, hop labels
4. Agent harness
5. Models and serving
6. Behavioural study
7. Probe study
8. Causal test
9. Claim criteria
10. Statistics
11. Data management and reproducibility
12. Cross-hardware reproducibility (equivalence) check
13. Run blocks
14. Hardware, software, budget
15. Order of work
16. Timeline
17. Deviations log

---

## 1. Questions, contributions, scope
**Questions.**
1. **Behaviour.** How much do structural tools (a code graph, an embedding index) help an off-the-shelf LLM agent localize the code to change, and how does that help vary with model size?
2. **Representation.** Do these models build an internal representation of the dependencies between their own tool calls (which call's output supplies an argument of a later call)? Is it more than string overlap and more than each call's own properties, and does it causally drive the next action?
3. **Link (descriptive).** Across sizes, does the representation line up with the tool benefit?

**Contributions.**
1. A pre-registered scale study of tool benefit for code localization, without fine-tuning: 9 models in 2 families, on a held-out test set.
2. A relational probing method for tool-call dependency structure:
   - a low-rank bilinear probe with a two-stage fit;
   - a within-source matching test separating pairwise matching from per-call properties;
   - lexical and counterfactual controls separating dependency from string overlap.

   The method was validated on planted synthetic structure before use.
3. A causal test of whether the represented dependency drives the next call: interchange interventions, a behavioural outcome, five controls and a dose-response.

**Relevance.** Developers and small teams often cannot serve 30B+ models or fine-tune agents. Fine-tuning needs teacher trajectories, GPU time and per-model retraining; tools are free at inference. The paper quantifies what off-the-shelf tools buy at each size, and whether small models internally track how they use tools.

**Scope; not claimed.**
- issue resolution (patches);
- fine-tuned models;
- scaffolds other than this harness;
- programming languages other than Python;
- causality of the cross-size link;
- any scaling law.

## 2. Data
### 2.1 Development set
- **Content:** the 500 tasks of SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`, test split, revision `c104f840…`), all used during exploration.
- **Use after the freeze:** debugging, fit checks and smoke tests only.

### 2.2 Test set
- **Population.** The 1,794 tasks of the SWE-bench test split (`princeton-nlp/SWE-bench`, revision pinned at the freeze) that are not in Verified. They come from the same 12 repositories:

  | Repository | Tasks |
  |---|---|
  | django | 619 |
  | sympy | 311 |
  | scikit-learn | 197 |
  | matplotlib | 150 |
  | sphinx | 143 |
  | pytest | 100 |
  | xarray | 88 |
  | astropy | 73 |
  | pylint | 47 |
  | requests | 36 |
  | seaborn | 20 |
  | flask | 10 |

- **Draw.** Once, after the freeze. 500 tasks, stratified by repository in proportion to its share of the population (largest-remainder rounding). Within each repository, `random.Random(20261024).sample` over the instance ids, sorted alphabetically. The id list is committed immediately.
- **Eligibility.** A drawn task with no localization target after graph construction (§3.2) is replaced by the next draw from the same repository; the replacements are logged.
- **Before the confirmatory runs, only pipeline inputs are computed on test tasks:** the repository snapshot at the base commit, the code graph, gold targets, hop labels and the embedding cache. No agent output and no probe feature is computed before the runs in §13.
- **Task dates.** Each task's `created_at` is recorded. Results are also reported split at each model family's documented training-data cutoff.
- **Limitation.** These tasks are not human-screened like Verified. Results are also reported per repository.

## 3. Code graph, gold targets, hop labels (`code/hop_depth.py`)
### 3.1 Graph
Built from all `.py` files of the repository at the task's base commit (`git ls-tree` + `git cat-file`).
- **Nodes:**
  - one node per file (`path`);
  - one per class, function and method, at any nesting depth (`path:Qual.Name`), with kind, short name, file, and start / end line. The start line includes decorators.
- **Edges:**
  - **contain:** file → top-level definition; class → member; function → nested definition.
  - **import:** file → file, for `import m`, `from m import x` and relative imports resolved to a file in the repository.
  - **invoke:** definition → definition. Call names (`f(...)`, `obj.f(...)`, `self.f(...)`) are resolved by name: first to the enclosing class's methods for `self.`, then through `from`-imports, then globally.
  - **inherit:** class → class, for base-class names resolved the same way.
- **Name resolution:** a name with more than 5 candidate definitions is dropped as ambiguous (`MAX_CANDIDATES = 5`).
- **Unparseable files** keep only their file node.
- **Reproducibility:** the graph is deterministic. Exploration verified byte-identical graph pickles from fresh clones across Python 3.10–3.13.

### 3.2 Gold targets
- **Rule:** the reference patch's hunks are mapped, by old-side line numbers, to the innermost enclosing definition (`patch_targets`). A hunk outside any definition maps to the file node.
- **Function-level metrics** use tasks with at least one non-file target.

### 3.3 Hop label (descriptive breakdowns only)
- **Mentions.** Deterministic extraction of identifiers from the issue text that match definition names, with generic names (more than 20 matching definitions) excluded.
- **Label.** The shortest undirected path over all edge types from any mentioned definition to the nearest gold target.
- **Buckets:** hop0, hop1, hop2, hop3+, no_mention, unreachable. This follows LocAgent's measure, with deterministic rather than LLM-based mention extraction.

## 4. Agent harness (`code/loc_agent.py`, fixed)
### 4.1 Episode
- **System prompt (exact):** "You are a code localization agent. Given a GitHub issue and a Python repository, find the functions, methods or classes that must be edited to resolve the issue. Explore with the tools, then call submit once with a ranked list of locations, most likely first, each as 'path/to/file.py:QualifiedName' (e.g. 'pkg/mod.py:Class.method'), or 'path/to/file.py' for module-level code. Do not write a patch."
- **User message:** `"Issue:\n"` + the problem statement, truncated to 6,000 characters.
- **Steps.** At most 30 model turns. Each request uses OpenAI-style tool calling (`tool_choice="auto"`, `max_tokens=2048`, temperature per decoding, default top-p, per-request seed for sampled decodings).
- **No-tool turns.** A turn with no tool call gets the user message "Use a tool, or call submit with your ranked locations.", and the next turn uses `tool_choice="required"`.
- **Bad arguments.** Malformed or cut-off arguments get "invalid arguments for <tool> …"; arguments are re-serialised so the history stays valid JSON. A call to a tool outside the arm gets "tool <name> is not available".
- **End of episode.** At the first `submit`, or after 30 steps. A server error, including context overflow beyond 32,768 tokens, also ends the episode and is recorded.

### 4.2 Tools and outputs
Each tool's output is a list of lines, rendered until a 4,000-character budget is reached, then `[output truncated]`. A node "is shown" if it appears on a rendered line.

| Tool | Behaviour |
|---|---|
| `grep(pattern, path_prefix)` | Python regex (falls back to a literal match if invalid) over all `.py` files in path order; up to 40 matches as `path:line: text` (text ≤ 160 chars), then `[truncated at 40 matches]` |
| `read_file(path, start, end)` | numbered lines; default 80, at most 120 lines |
| `list_dir(path)` | up to 100 immediate children containing `.py` files (`''` = root; `.`, `./x` and `/x` are normalised) |
| `semantic_search(query)` | top 10 definitions by cosine similarity, shown as `id  signature`. Qwen3-Embedding-0.6B (FP16, last-token pooling); a definition's text is its id plus its first 40 lines; the query is prefixed "Instruct: Given a description of a software issue, retrieve the code that is relevant\nQuery: " |
| `find_entity(name)` | up to 20 definitions whose qualified name equals or ends with `name`, or whose short name equals it; shown as `id  signature` |
| `graph_neighbors(entity, hops)` | breadth-first expansion of 1 or 2 hops over all edge types in both directions, as `[hop h] u --relation--> v  signature`, up to 50 lines |
| `submit(locations)` | ends the episode |

### 4.3 Arms
| Arm | Tools |
|---|---|
| **N** (control) | none: one turn, the issue only, the model lists locations directly (same scoring) |
| **G** | grep, read_file, list_dir |
| **E** | G + semantic_search |
| **T** | G + find_entity, graph_neighbors |
| **ET** | G + semantic_search, find_entity, graph_neighbors |

### 4.4 Prompt variants (for the wording check, §6.4)
Two alternative system prompts with the same instructions in different wording, written and committed before the freeze.

### 4.5 Logged per episode
- **Results row:** submitted list, scores, and per step: tool, arguments, number of nodes shown, gold nodes shown, characters, prompt and completion tokens, finish reason, timing. Also the first step at which gold was shown, total tokens and any error.
- **Trace row:** the full message list.
- **Integrity rule:** the set of non-error result keys must equal the set of trace keys at the end of every run, or the run fails (`INTEGRITY FAIL`).

## 5. Models and serving
### 5.1 Models
Nine models, at HF revisions pinned at the freeze:
- **Qwen3 hybrid:** `Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `-8B`, `-14B` in BF16, and `Qwen/Qwen3-32B-FP8` (the official FP8 checkpoint, used for memory).
- **Gemma 4:** `google/gemma-4-E2B-it`, `-E4B-it`, `-12B-it` in BF16.
- **Precision control:** `Qwen/Qwen3-14B-FP8` vs `Qwen/Qwen3-14B`.

### 5.2 Serving
- **Engine:** vLLM.
  - `--max-model-len 32768`, `--enable-prefix-caching`, `--enable-auto-tool-choice`, `--seed 0`.
  - Tool parser: hermes for Qwen3; gemma4 tool and reasoning parsers for Gemma.
  - Thinking off (`enable_thinking=False`).
- **One serving session per model**, holding all arms and decodings of that model.
- **Concurrency:** 32 parallel episodes for small models and 16 for 32B. GPU memory utilisation is set per model at the fit check and recorded.
- **Determinism:** greedy decoding is not deterministic under batched serving (exploration: 27 of 485 tasks differed between two greedy runs), which is why seeds are the primary data.

## 6. Behavioural study
### 6.1 Runs
- **Main:** arms G, E, T, ET × 500 test tasks × {greedy, T = 0.7 seeds 1, 2, 3, 4}, per model. That is 10,000 episodes per model and 90,000 in total.
- **Arm N:** 500 tasks × {greedy, seeds 1, 2}, per model.
- **FP8 control:** Qwen3-14B-FP8, arms G/E/T/ET, greedy + seeds 1–2 (6,000 episodes).
- **Wording check:** Qwen3-4B and Qwen3-32B, arms G and ET, 500 tasks, greedy, under each of the two alternative prompts (4,000 episodes).

### 6.2 Metrics
- **Primary: canonical function Acc@10.** Let S be the submitted list and F its first 10 entries containing `:`.
  1. **Repair.** Each entry s = `path:q` that is not a node id but whose path is a file node is repaired, in order:
     - (a) `q` all digits: the innermost definition enclosing line q;
     - (b) `::` → `.`, and a trailing `(...)` stripped; if `path:q'` is a node, use it;
     - (c) if exactly one definition in that file has short name equal to the last segment of q', use it;
     - (d) otherwise unchanged.
  2. **Match.** Entry s matches gold g if s = g, or g starts with s + ".", or s starts with g + "." (nesting).
  3. **Score.** Acc@10 = 1 if every function-level gold target is matched by some repaired entry in F, else 0.
  4. **Why.** Without the repair, arms whose tools print exact ids are favoured. In exploration, 46% of grep-arm entries were not valid ids, against 13% in the graph arm.
- **Secondary:**
  - strict function Acc@10 (no repair);
  - file Acc@5: all gold files among the first 5 distinct files submitted;
  - function Recall@10.
- **Unit of analysis.** Per (model, arm, task): the mean of the metric over the four T = 0.7 seeds. Greedy is reported separately.

### 6.3 Hypotheses
- **H1 (tool gain per model).** For model m and tool arm a ∈ {E, T, ET}: Δ = mean over tasks of [Acc(a) − Acc(G)] > 0.
  - Test: BCa 95% CI (2,000 task resamples) and a two-sided sign-flip permutation p (10,000 flips) on per-task differences.
  - Holm over 9 × 3 = 27 tests.
- **H2 (gain depends on size, Qwen3).**
  - Model: GEE logistic regression, `correct ~ C(arm) * C(size)`, on episode-level outcomes of arms G and ET with T = 0.7 seeds, grouped by task, exchangeable working correlation.
  - Test: Wald χ² test of all interaction terms.
  - Secondary: paired bootstrap contrasts of the per-task ET − G gain (1.7B − 32B, 4B − 32B), and a GEE with log(parameters) in place of size.
  - Gemma: the same analysis, reported as a replication.
- **H3 (non-inferiority).** Qwen3-4B-ET vs Qwen3-32B-G, per-task difference. The one-sided 95% BCa lower bound must be > −0.05.

### 6.4 Built-in checks on the behavioural result
- **Pre-training knowledge.** Per model, the arm-N canonical Acc@10 is reported beside arm G.
  - If N > 0.5 × G, the model is flagged as possibly memorisation-inflated, and H1/H2 are reported with and without flagged models.
  - The before / after training-cutoff split is reported descriptively.
- **Format failures.** Per model and arm: no-submit rate, share of entries that are invalid even after repair, step-cap hits, context overflows. H1 is also estimated on episodes with at least one valid entry, and both versions are reported.
- **Wording.** H3 is recomputed (greedy) under each alternative prompt; its direction must hold, otherwise it is reported as prompt-dependent.
- **Thinking mode** (optional, if budget remains): Qwen3-4B and 14B, thinking on, arm ET, 100 tasks, greedy. Descriptive.

### 6.5 Descriptive analyses (no tests)
- Accuracy by hop bucket and by repository.
- Tool-call rates; the share of episodes in which a tool showed a gold node; P(gold submitted | gold shown).
- Steps, tokens, wall-clock seconds and VRAM per task.

## 7. Probe study
### 7.1 Trajectories
- **Own-trajectory sample.** Per model, from its seed-1 run: episodes with ≥ 2 non-submit tool calls that received an output. 300 are sampled by round-robin over arms (G, E, ET, T), each arm list shuffled with `random.Random(0)`.
- **Seed replicate.** The same procedure on the seed-2 run.
- **Common-input set.** 33 trajectories per model (the first 33 of its own sample, preserving the arm mix), 297 in total. They are replayed through **every** model, so the scale comparison is made on identical inputs and labels.
  - **Foreign replay:** a trajectory's message content (issue, tool calls, tool outputs) is rendered with the replaying model's own chat template and the original arm's tool schemas.

### 7.2 Exact replay (teacher forcing)
- **Per assistant turn k:**
  - H_k is the history render of messages[:k];
  - G_k is the generation-time prompt, the render of messages[:k] with the generation prompt, including the empty think block;
  - the generated turn is the history render of messages[:k+1] minus H_k and its role header.
- **Procedure:**
  1. Feed H_k into a KV cache.
  2. Feed G_k's tail plus the generated turn as a branch, capturing residuals.
  3. Roll the cache back to H_k (`crop`).
  4. Continue.
- **Exactness checks:**
  - H_k must be a prefix of G_k and of H_{k+1}; inconsistent turns are dropped and counted;
  - len(G_k) must equal the harness's logged `prompt_tokens` for that step; matches and mismatches are reported per model;
  - turns past 24,000 tokens are dropped;
  - `logits_to_keep = 1`.
- **Gemma 4 adapter.** A call ends with the `<tool_call|>` token, tool responses are inlined in the model turn, and arguments are passed as objects. The adapter must pass the same checks on development traces before the freeze.
- **Live check.** 20 trajectories per model are re-generated live with hooks capturing residuals during decoding, and compared with the replay of the same token sequence.
  - Equivalence: mean boundary cosine ≥ 0.999 and |ΔAUROC| ≤ 0.01 (TOST, 90% CI).
  - If it fails, replay results are reported as an approximation.

### 7.3 Call representation
- **Position:** the token immediately after each tool call's end marker (`</tool_call>` for Qwen3, `<tool_call|>` for Gemma 4), in the turn's generation-time view.
- **Layers:** the block output (residual stream) at relative depths {0, .22, .44, .64, .78, .89, 1.0}, i.e. layer round(f · L). Depth 0 is the embedding output. Stored per call as float16.
- **Call vector:** h = mean over the 7 depths. The pooled vector is primary, because it is fixed in advance.
- **Also reported:** per-depth results, and an alternative position (the last token of the call's arguments).

### 7.4 Dependency labels
Calls are indexed 0…n−1 in order (submit excluded). For i < j:
- **Primary (typed rule B).** Edge if some string value v in call j's arguments (any JSON nesting, stripped, length ≥ 4):
  - occurs in call i's output as a whole token: not preceded by `[\w./:-]`, not followed by `[\w/-]`;
  - and does not occur as a whole token in the issue text.
- **Secondary (literal rule A).** Edge if some 4-character window of call j's whitespace-normalised serialised arguments occurs in call i's whitespace-normalised output.
- **Transitive-only labels:** the transitive closure of B minus B.
- **Human audit.**
  - 300 pairs, stratified by model and rule-B label (150 positive, 150 negative), sampled with `random.Random(0)`.
  - Two annotators label independently from a sheet showing call i's output and call j's arguments, answering "does call j use information produced by call i?" (yes / no / unclear).
  - Reported: Cohen's κ; precision and recall of rule B against the majority label (unclear excluded); estimands recomputed on audited pairs.
  - If precision < 0.8, label noise is reported as a major limitation.

### 7.5 Pairs and folds
- **Pairs:** all ordered pairs (i < j) of kept calls in a trajectory; transitive-only analyses exclude direct edges.
- **Position features:** pos(i, j) = [i, j, j − i, n, j / n].
- **Folds:** 10-fold `GroupKFold` by task; every pair of a trajectory is in the same fold.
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
- **PR3 (scale, Qwen3).**
  - Test: slope of each PR1/PR2 statistic on log(parameters), estimated on the **common-input set**, by weighted least squares (inverse bootstrap variance) with a task-cluster bootstrap CI.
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
- **Multiplicity:** Holm over models within each of PR1, PR2 and PR6.

### 7.8 Controls and baselines (reported beside every estimand)
- **No-residual baselines:**
  - position;
  - scaffold (one-hot tool types of i and j + position);
  - lexical (lex + position).
- **Node-only probe**, alone and with position.
- **Stratified scores:**
  - AUROC within each (toolᵢ, toolⱼ) pair and within each distance j − i ∈ {1, 2, 3, ≥ 4}, pooled over strata with ≥ 20 positives;
  - the matching AUC restricted to candidates of the same tool type as the true dependent.
- **Label permutations:**
  - Hewitt–Liang: 200 global permutations of the labels, refit each time; empirical p;
  - within-trajectory permutation, keeping each trajectory's edge count and tool-type composition; selectivity = real − control AUROC.
- **Untrained network:** the same architecture, randomly initialised (seed 0), through the same pipeline.
- **Dimension control:** call vectors projected to 512 dimensions by PCA fitted on each training fold, so model width does not stand in for probe capacity.
- **Sensitivity:** rule A, rank 8 / 64, the seed replicate (sign agreement required; differences reported).

### 7.9 Synthetic validation of the analysis code (before any real run)
Trajectories are generated with planted structure: relational (shared key vectors), per-call properties only, and null. The analysis must recover:
- D_rel > 0 and matching AUC > 0.5 for relational;
- matching AUC ≈ 0.5 for per-call-only;
- both ≈ 0 / 0.5 for null.

Already met in development:

| Planted structure | D_rel [95% CI] | Matching AUC [95% CI] |
|---|---|---|
| relational | +0.241 [0.212, 0.276] | 0.732 [0.672, 0.799] |
| per-call | +0.022 [0.013, 0.030] | 0.492 [0.435, 0.547] |
| null | +0.001 [−0.004, 0.007] | 0.500 [0.444, 0.551] |

Every new component is added to this synthetic check before the freeze.

## 8. Causal test (PR6)
- **Units.** Per model, up to 150 source calls m with at least one rule-B dependent j, sampled with `random.Random(0)` from the own-trajectory set.
- **Intervention.** In the clean replay, the residual at m's boundary token, at relative depth ℓ ∈ {.44, .64, .78}, is replaced by h_donor (do(h := h_donor)). The donor is the same trajectory replayed with outputₘ structurally perturbed (PR5b), at the same position and depth. All later tokens, the weights and the forward pass are unchanged.
- **Outcomes, per (m, j):**
  - Y1: the probe's edge score at j's (unpatched) boundary;
  - Y2: the teacher-forced log-probability of the dependent argument value's tokens in call j;
  - Y3: whether the greedy next call changes, from a decoding run.
- **Within-pair conditions:**
  1. structural donor (the treatment);
  2. random direction with the same norm as (h_donor − h);
  3. value-swap donor (PR5a);
  4. resample ablation: h from a call of the same tool type in another trajectory of the same model;
  5. patch at a non-source boundary of the same trajectory;
  6. the same patch at layer 0.
- **Dose-response.** h + α(h_donor − h) for α ∈ {0, .25, .5, .75, 1}.
- **Statistics.**
  - Per depth: τ = mean over pairs of [Y(condition 1) − Y(control c)] for each control c.
  - Two-sided sign-flip test (10,000 flips) and BCa task-cluster CI; Holm over 3 depths × 9 models.
  - Dose-response: mixed model Y2 ~ α + (1 | pair), testing the slope > 0.
- **Interpretation.** The effect is causal by construction within a trajectory; the controls separate a specific effect from generic disruption. The cross-size link is not causal.

## 9. Claim criteria (fixed before the runs)
A claim is made only if its criterion holds; otherwise the outcome is reported as it is.

| Claim | Criterion |
|---|---|
| Tools help model m (H1) | Holm-adjusted p < 0.05 and CI > 0; reported with the arm-N flag and the format-conditional estimate |
| Tool gain depends on size (H2) | GEE interaction Wald p < 0.05 |
| 4B + tools ≈ 32B without (H3) | lower bound > −0.05, and the direction holds under both alternative prompts |
| Dependency decodable beyond order (PR1) | D_pos CI > 0 after Holm |
| Representation is relational and more than string overlap (PR2) | all of: matching AUC CI > 0.5, also within tool-type strata; D_rel CI > 0; D_lex CI > 0; overlap-matched AUROC CI > 0.5; and the PR5a edge-score change is less than half the PR5b change, with CIs separated |
| Representation changes with size (PR3) | slope CI excludes 0 on the common-input set; if the own-trajectory trend disagrees, both are reported and the difference is attributed to the data |
| Dependency is causally used (PR6) | at some pre-registered depth, the effect on Y2 exceeds controls 2, 3 and 4 (Holm p < 0.05) and the dose-response slope is > 0 |
| Labels are reliable | rule-B precision ≥ 0.8; otherwise a major limitation |
| Replay equals generation | live-check TOST passes; otherwise "approximation" |
| Results do not depend on the GPU | §12 equivalence tests pass; otherwise the GPU is stated as a factor for the affected result |

## 10. Statistics
- **Unit and pairing.** The task is the resampling unit. Comparisons are paired within task (Miller 2024; Dror & Reichart 2018), because arms, seeds, trajectories and call pairs of one task are not independent.
- **Confidence intervals:** BCa bootstrap, 2,000 task-level resamples, seed 0. For AUROC-type statistics, out-of-fold scores are resampled by task.
- **p-values:** sign-flip permutation (10,000 flips) on per-task paired differences; Wald tests for GEE.
- **Multiplicity:** Holm within each pre-registered family (H1; PR1; PR2; PR6); none across families.
- **Non-inferiority and equivalence:** one-sided bounds; TOST via a 90% CI inside ±δ (Schuirmann 1987; Lakens 2017; Knopov & Shvai 2026).
- **Sample sizes:** from development power analysis (`EXPLORATION.md` §3). With 4 seeds on about 485 tasks, the MDE is about 0.035 for paired arm differences.
- **Trends:** monotone-trend tests with CIs, with every per-size point shown; no scaling-law claim.
- **Seeds:**

  | Use | Seed |
  |---|---|
  | decoding | 1–4 |
  | sampling | `random.Random(0)` |
  | test draw | `random.Random(20261024)` |
  | fits and bootstraps | 0 |
  | vLLM server | `--seed 0` |

## 11. Data management and reproducibility
- **Storage.** Results are written to the instance's local disk, never to a network mount. At the end of each run:
  - the integrity check (§4.5);
  - then md5 of every file;
  - then a copy to persistent storage and to the repository's results area, with md5 re-verified.
- **Environment record per session:** pip freeze, GPU name, driver and CUDA, vLLM / transformers / torch versions, model and dataset revisions, md5 of every script and input, exact `vllm serve` command lines.
- **Released with the paper:**
  - the frozen commit;
  - the test-set id list;
  - all results and traces;
  - call vectors (or the scripts and seeds to regenerate them);
  - the label-audit sheet with anonymised annotations;
  - all analysis outputs.
- **Licenses:** SWE-bench (MIT), Qwen3 (Apache-2.0), Gemma (Gemma terms).
- **Limitations section (planned content):**
  - a single harness;
  - thinking off (except the optional check);
  - Python only;
  - a test set not screened like Verified;
  - 32B in FP8;
  - probe claims limited to these 9 models;
  - causal claims within trajectories only;
  - label noise per the audit;
  - the cross-hardware results of §12.
- **Responsible NLP checklist:** compute (GPU-hours, hardware), the annotation protocol and annotator status, licenses, and the artifact release.

## 12. Cross-hardware reproducibility (equivalence) check
**Question.** Would the results change on different GPU hardware? All confirmatory numbers come from one platform (2× RTX 5090), which removes hardware as a source of variation *within* the study. This check tests whether the results *reproduce* on a second GPU type, an NVIDIA A100 80 GB (CloudRift or Colab). GPU type is known to affect numerics (Du et al., TMLR 2026).

**Why an equivalence test.** A non-significant difference does not show equality; it may only reflect low power (Knopov & Shvai 2026). Equality is shown by two one-sided tests (TOST): the 90% CI of the difference must lie inside ±δ, with δ fixed now.

**12.1 Probe level (two-stage design).**
1. **Pilot, a census.** All 300 own trajectories of Qwen3-4B (seed 1) are extracted on both GPUs with identical code, pins, BF16 and inputs.
   - Probes are fitted on the 5090 features (main folds). Every held-out pair is scored from both feature sets with the *same* fitted probe, so the comparison is paired.
2. **Sample size for the other 8 models.**
   - The variance of the paired per-trajectory difference comes from the pilot, using its **upper 95% confidence bound**, not the point estimate, to avoid undersizing.
   - The power formula gives n for TOST at δ = 0.01 with 80% power. The same n is used for every model, floored at 30 and capped at 300.
   - n trajectories per model are sampled with `random.Random(0)`, stratified by arm, and extracted on both GPUs.
3. **Endpoints (δ fixed now).**
   - EQ1: ΔAUROC for the primary probe (bilinear + node + pos), δ = 0.01.
   - EQ2: Δ of D_rel and of the matching AUC, each δ = 0.01.
   - EQ3 (descriptive): per-boundary cosine similarity and relative L2 difference of the pooled vectors; distribution, including the 1st percentile.
4. **Known risk.** Qwen3-32B-FP8 runs through different kernels on the A100, which has no FP8 hardware. If it fails, its probe results are reported with the GPU as a factor.

**12.2 Behavioural level.**
- **Runs.** Qwen3-4B, arms G and ET, 500 test tasks, T = 0.7 seeds 1 and 2, repeated on the A100 (2,000 episodes). The same seeds on the 5090 come from B1.
- **Endpoint.** Per task, the mean over the two seeds of Acc(A100) − Acc(5090), for the ET − G gain and for ET accuracy. TOST with δ = 0.03, i.e. 3 points of canonical Acc@10.
- **Margin.** About the minimum detectable effect of the main study. Development data gave a run-to-run SD of about 0.019 for a two-run difference on 485 tasks, so 2 seeds give a 90% CI half-width of about 0.022 and the test can pass when hardware has no effect.

**12.3 Decision.**
- Per model and endpoint: pass means hardware is declared negligible for that result.
- Fail means the result is reported from both GPUs with the hardware stated.
- No multiplicity correction: each TOST is a separate claim, and correction would only make passing harder.
- **Budget fallback** (decided now, used only if compute runs short): the probe pilot plus 0.6B and 32B-FP8 (the extremes plus the riskiest), and the behavioural check. Stated as a limitation.

## 13. Run blocks (confirmatory; on the test set; after the freeze)
| Block | Content | Size |
|---|---|---|
| B1 | behaviour, 9 models, arms G/E/T/ET, greedy + seeds 1–4 | 90,000 episodes |
| B2 | arm N, 9 models, greedy + seeds 1–2 | 13,500 single-turn calls |
| B3 | FP8 precision control (Qwen3-14B-FP8) | 6,000 episodes |
| B4 | prompt-wording variants (Qwen3-4B, 32B; G, ET; greedy) | 4,000 episodes |
| P1 | probe extraction, own trajectories, seed 1 | 9 × 300 |
| P2 | common-input replay | 9 × 297 |
| P3 | seed replicate (seed 2) and untrained-network control | 9 × 300 each |
| P4 | PR5 counterfactual replays | 9 × 300 × 2 |
| P5 | PR6 patching | 9 × ≤ 150 × 6 conditions × 5 α × 3 depths |
| P6 | live-generation check | 9 × 20 |
| X1 | cross-hardware probe check (A100) | 300 + 8 × n trajectories |
| X2 | cross-hardware behavioural check (A100) | 2,000 episodes |
| H | human label audit | 300 pairs × 2 annotators |
| A | frozen analysis scripts | — |

## 14. Hardware, software, budget
- **Primary platform:** CloudRift, one instance type, 2× RTX 5090 (32 GB each).
  - Small models run two at a time, one per GPU.
  - 14B and 32B use both GPUs (vLLM tensor parallel; `device_map="auto"` for probing).
  - Memory fit is verified on the card before the freeze (`tooldag_probe.py fitcheck`; vLLM smoke tests).
- **Reproducibility platform:** NVIDIA A100 80 GB, for §12 only.
- **Software:** versions pinned at the freeze (vLLM, transformers, torch, huggingface_hub, sentence-transformers, pandas, pyarrow, scikit-learn, statsmodels, numpy) and recorded per session.
- **Budget (estimates, to be confirmed by the smoke run):**

  | Item | GPU-h |
  |---|---|
  | B1 | ~25 |
  | B2–B4 | ~5 |
  | Precompute | ~2 |
  | P1–P6 | ~37 |
  | X1–X2 on A100 | ~4 |
  | Fit checks and reruns | ~25 |
  | **Total** | **~98 GPU-h, about $125** |

  Plus about 4–6 annotator-hours.

## 15. Order of work
**Pre-freeze (development set only):**
1. Behaviour runner for CloudRift, covering the 9 models, arm N, the prompt variants, the integrity check and environment records.
2. Gemma 4 adapter; fit checks on the instance.
3. Probe additions:
   - lexical features and the overlap-matched selector;
   - foreign-trajectory replay;
   - stratified scoring;
   - within-trajectory permutation;
   - PCA control;
   - alternative token position;
   - AUPRC;
   - PR5 replays;
   - PR6 patching with all conditions and dose-response;
   - decode-time capture;
   - label-audit sampler and sheet;
   - the §12 cross-hardware scripts.
4. Behaviour analysis for 9 models, arm N and format-conditional estimates.
5. Synthetic validation of every new analysis component.
6. End-to-end smoke run of every block on 3 development tasks; confirm the budget.

**Freeze (after external review):**
1. Commit; record the hash.
2. Draw the test set; precompute.
3. B1–B4; P1–P6; X1–X2; H.
4. Frozen analysis; writing.

## 16. Timeline
- **Late October – mid November:** pre-freeze build and smoke tests; external review; freeze.
- **Mid November – mid December:** test-set draw, precompute, all run blocks, label audit.
- **Mid December – January:** analysis and writing.

## 17. Deviations log
(empty)
