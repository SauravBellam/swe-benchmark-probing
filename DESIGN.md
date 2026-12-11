# Paper A: design and methodology

**Working title:** *How much do structural tools help small coding agents? A scale study of tool benefit for code localization with pre-specified tests.*

**Companion paper.** The representation question (how agents represent tools internally, with a causal test) is Paper B, designed separately in `DESIGN_PAPER_B.md`. Sections 7 and 8 moved there; the numbering here is kept so cross-references stay valid. Paper A has no probing: it is the behavioural study and its causal placebo arm (H4). Paper B is run after Paper A's confirmatory run and the two are combined into one manuscript; Paper A's claims and criteria are unchanged by that.

**Status: FROZEN (v3, 2026-10-31).** Commit tagged `paper-a-freeze-v3`; the hash is recorded in `FREEZE.md`.
- Once frozen, it is fixed by a git commit (hash and date recorded here and in the paper). Every later change goes in the deviations log (§17) with its date, reason and expected effect.

**Relation to earlier work.** Everything done before this project, in `../Coding_Graphs/`, is **exploration**. It shaped this design. No exploratory number is reported as a finding; it may appear only as "development", labelled as such (see `EXPLORATION.md`).
- **The exploratory preprint.** The exploration was written up as a preprint (reference withheld for anonymous review). This study supersedes it as the confirmatory version: held-out test tasks, tests specified in advance, 5 seeds, the placebo arm and the secondary analyses of §6.6. The preprint's numbers are development data in the sense above.

**Contents**
1. Questions, contributions, scope
2. Data
3. Code graph, gold targets, hop labels
4. Agent harness
5. Models and serving
6. Behavioural study
7. (moved to Paper B)
8. (moved to Paper B)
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
**Question.** How much do structural tools (a code graph, an embedding index) help an off-the-shelf LLM agent localize the code to change, and how does that help vary with model size?

**Contributions.**
1. A scale study of tool benefit for code localization with pre-specified tests, without fine-tuning: 9 models in 2 families, on a held-out test set, with 5 seeds per condition.
2. A causal decomposition of the tool effect (H4): a placebo arm with the same tools but no information separates what the tools return from merely having them.
3. Three tested claims (H1–H3), with built-in checks:
   - pre-training knowledge (arm N);
   - prompt wording;
   - thinking mode;
   - FP8 precision;
   - format failures;
   - hop-0 tasks;
   - cross-hardware equivalence.

**Paper structure (8 pages).**
- **Headline:** H1–H3 and the causal decomposition H4.
- **Then:** the robustness checks, cost (tokens, time, VRAM per task) and descriptive tool-use behaviour.
- **Appendix:** the cross-hardware check (§12), per-repository and per-hop breakdowns.

**Relevance.** Developers and small teams often cannot serve 30B+ models or fine-tune agents. Fine-tuning needs teacher trajectories, GPU time and per-model retraining; tools are free at inference. The paper quantifies what off-the-shelf tools buy at each size, and whether what the tools return, rather than having them, causes the gain.

**Scope; not claimed.**
- issue resolution (patches);
- fine-tuned models;
- scaffolds other than this harness;
- programming languages other than Python;
- causality of the cross-size link;
- any claim about the models' internal representations (Paper B);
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

- **Draw.** Once, after the freeze (`code/testset.py draw` and `finalize`). 500 tasks, stratified by repository in proportion to its share of the population (largest-remainder rounding). The quotas are fixed by the population alone: django 172, sympy 87, scikit-learn 55, matplotlib 42, sphinx 40, pytest 28, xarray 24, astropy 20, pylint 13, requests 10, seaborn 6, flask 3. One `random.Random(20261024)` draws a full random order of each repository's instance ids (sorted first; repositories in alphabetical order), and the first quota of each order is the draw. The id list is committed immediately.
- **Eligibility.** A drawn task with no function-level localization target after graph construction (§3.2) is replaced by the next task in the same repository's order; the replacements are logged (`test_replacements.json`).
- **H3 extension set.** 750 further test tasks, used only for H3 (block B6), because the power analysis shows H3 needs about 1,250 tasks (`results/power_analysis/exploration_based.md` §2).
  - Quotas: the largest-remainder quotas for 1,250 tasks minus the main quotas (django 259, sympy 130, scikit-learn 82, matplotlib 62, sphinx 60, pytest 42, xarray 37, astropy 31, pylint 20, requests 15, seaborn 8, flask 4).
  - Drawn by continuing each repository's random order after its main quota, with the same eligibility rule. Shortfalls in small repositories are logged.
  - Ids committed with the main set (`test_ext_ids.txt`).
- **Before the confirmatory runs, only pipeline inputs are computed on test tasks:** the repository snapshot at the base commit, the code graph, gold targets, hop labels and the embedding cache. No agent output and no probe feature is computed before the runs in §13.
- **No training-cutoff split.** SWE-bench test tasks are pull requests from 2012–2023 and all nine models were released in 2025–2026, so every task predates every model. Contamination is addressed instead by arm N and a hop-0-excluded sensitivity (§6.4).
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
| **N** (control) | none: one turn with `submit` as the only tool and `tool_choice="required"`. The issue only; the submitted list is parsed and scored exactly like every other arm |
| **G** | grep, read_file, list_dir |
| **E** | G + semantic_search |
| **T** | G + find_entity, graph_neighbors |
| **ET** | G + semantic_search, find_entity, graph_neighbors |
| **PL** (placebo, H4) | the ET tools with identical names, schemas and output format, but every entity that semantic_search, find_entity and graph_neighbors show is a definition drawn uniformly at random from the same repository. The random draw is seeded per episode and call; lines without an entity (messages, headers) are unchanged. Tool presence, action budget and output length are kept; the information is removed |

### 4.4 Prompt variants (for the wording check, §6.4)
Fixed in `code/loc_agent.py` (`SYSTEM_VARIANTS`: `main`, `p1`, `p2`; flag `--prompt-variant`).
Two alternative system prompts with the same instructions in different wording, written and committed before the freeze.

### 4.5 Logged per episode
- **Results row:** submitted list, scores, and per step: tool, arguments, number of nodes shown, gold nodes shown, characters, prompt and completion tokens, finish reason, timing. Also the first step at which gold was shown, total tokens and any error.
- **Generated tokens:** per request, the generated token ids and their log-probabilities, as returned by vLLM (`logprobs`, `return_tokens_as_token_ids`). Paper B uses them for exact replay of the trajectories.
- **Trace row:** the full message list.
- **Integrity rule:** the set of non-error result keys must equal the set of trace keys at the end of every run, or the run fails (`INTEGRITY FAIL`).

## 5. Models and serving
### 5.1 Models
Nine models, at HF revisions pinned at the freeze:
- **Qwen3 hybrid:** `Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `-8B`, `-14B` in BF16, and `Qwen/Qwen3-32B-FP8` (the official FP8 checkpoint, used for memory).
- **Gemma 4:** `google/gemma-4-E2B-it`, `-E4B-it`, `-12B-it` in BF16.
- **Precision control:** `Qwen/Qwen3-14B-FP8` vs `Qwen/Qwen3-14B`.
- **Parameter counts.** Analyses that use model size numerically (log-size trends) use the **total** parameter count from each checkpoint's safetensors metadata, including embeddings (fetched 2026-10-24; `code/models.py`): Qwen3 0.75B, 2.03B, 4.02B, 8.19B, 14.77B, 32.76B; Gemma 4 E2B 5.12B, E4B 8.00B, 12B 11.96B. The Gemma 4 counts include the vision and audio towers of these multimodal checkpoints. Model names are only labels.

### 5.2 Serving
- **Engine:** vLLM.
  - `--max-model-len 32768`, `--enable-prefix-caching`, `--enable-auto-tool-choice`, `--seed 0`.
  - Tool parser: hermes for Qwen3; gemma4 tool and reasoning parsers for Gemma (`--limit-mm-per-prompt` image 0, audio 0).
  - Thinking off (`enable_thinking=False`), except block B5: thinking on, `--reasoning-parser qwen3`, and `max_tokens` 8,192 per request, because reasoning tokens count against it.
  - GPU: one RTX PRO 6000 (96 GB) serves every model, one model at a time, with no tensor parallelism. `--gpu-memory-utilization 0.85` leaves room for the embedding model on the same GPU.
  - The exact command lines are generated by `code/models.py` and recorded per session.
- **One serving session per model**, holding all arms and decodings of that model.
- **Concurrency:** 32 parallel episodes for small models and 16 for 32B. GPU memory utilisation is set per model at the fit check and recorded.
- **Determinism:** greedy decoding is not reproducible under batched serving (exploration: 27 of 485 tasks differed between two greedy runs). A greedy run is therefore just one more noisy sample, so **the study has no greedy runs**: every run is sampled at T = 0.7 with a fixed per-request seed.

## 6. Behavioural study
### 6.1 Runs
- **Main:** arms G, E, T, ET × 500 test tasks × T = 0.7 seeds 1–5, per model. That is 10,000 episodes per model and 90,000 in total.
- **Arm N:** 500 tasks × seeds 1–2, per model.
- **FP8 control:** Qwen3-14B-FP8, arms G/E/T/ET, seeds 1–2 (4,000 episodes).
- **Wording check:** Qwen3-4B and Qwen3-32B, arms G and ET, 500 tasks, seeds 1–5 (the same estimate as H3), under each of the two alternative prompts (20,000 episodes).
- **Thinking on (required):** Qwen3-4B and Qwen3-14B with `enable_thinking=True`, arms G and ET, 500 tasks, seeds 1–5 (10,000 episodes), `max_tokens` 8,192. The hybrid models' natural mode is tested, not assumed away.
- **H3 extension:** Qwen3-4B and Qwen3-32B, arms G and ET, the 750 extension tasks, seeds 1–5 (15,000 episodes).
- **Placebo tools (H4):** arm PL, all 9 models, 500 main tasks, seeds 1–5 (22,500 episodes).

### 6.2 Metrics
- **Primary: canonical function Acc@10.** Let S be the submitted list and F its first 10 entries containing `:`.
  1. **Repair.** Each entry s = `path:q` that is not a node id but whose path is a file node is repaired, in order:
     - (a) `q` all digits: the innermost definition enclosing line q;
     - (b) `::` → `.`, and a trailing `(...)` stripped; if `path:q'` is a node, use it;
     - (c) if exactly one definition in that file has short name equal to the last segment of q', use it;
     - (d) otherwise unchanged.
  2. **Match.** Entry s matches gold g if s = g, or g starts with s + ".", or s starts with g + "." (nesting). File paths are first normalised (leading `./` and `/` removed).
  3. **Score.** Acc@10 = 1 if every function-level gold target is matched by some repaired entry in F, else 0.
  4. **Why.** Without the repair, arms whose tools print exact ids are favoured. In exploration, 46% of grep-arm entries were not valid ids, against 13% in the graph arm.
- **Secondary:**
  - **exact-id Acc@10:** canonical repair, but with the nesting rule removed (a submitted class no longer matches the methods inside it). This guards against arms whose tools print class ids being favoured by the nesting rule;
  - strict function Acc@10 (no repair);
  - file Acc@5: all gold files among the first 5 distinct files submitted;
  - function Recall@10.
- **Unit of analysis.** Per (model, arm, task): the mean of the metric over the five T = 0.7 seeds.

### 6.3 Hypotheses
- **H1 (tool gain per model).** For model m and tool arm a ∈ {E, T, ET}: Δ = mean over tasks of [Acc(a) − Acc(G)] > 0.
  - Test: percentile bootstrap 95% CI (10,000 task resamples) and a two-sided sign-flip permutation p (10,000 flips) on per-task differences.
  - Holm over 9 × 3 = 27 tests; supported if the Holm-adjusted p < 0.05 and the CI lower bound > 0.
- **H2 (the gain is larger for small models than for 32B, Qwen3; directional).**
  - **Primary test:** per task, the mean of the ET − G gain at 1.7B and 4B minus the ET − G gain at 32B. Supported if the one-sided 95% bootstrap lower bound is > 0. Directional, so it can fail.
  - **Secondary:** a GEE logistic omnibus, `correct ~ C(arm) * C(size)` (arms G and ET, T = 0.7 episodes, grouped by task, exchangeable correlation, Wald χ² of the interaction); the separate contrasts 1.7B − 32B and 4B − 32B; and a GEE with log(total parameters) in place of size.
  - Gemma: the same analysis, reported as a replication.
- **H3 (non-inferiority).** Qwen3-4B-ET vs Qwen3-32B-G, per-task difference, on the 500 main tasks plus the 750 extension tasks (1,250). The one-sided 95% percentile-bootstrap lower bound must be > −0.05. Power at the development estimate (−0.025) is about 0.8 with 1,250 tasks, against 0.48 with 500.
- **H4 (the tools' information causes the gain; causal decomposition).** Per model, ET − PL > 0, where PL is the placebo arm (§4.3): same tools, schemas, output format and action budget, but random entities in place of the structural tools' answers.
  - **Test:** as H1 (per-task paired differences over the 5 seeds; percentile bootstrap CI, sign-flip p; Holm over the 9 models). Supported if the Holm-adjusted p < 0.05 and the CI lower bound > 0.
  - **Reported beside it, not tested:**
    - PL − G, the effect of tool presence alone (CI);
    - the information share of the gain, (ET − PL)/(ET − G), with a bootstrap CI. It is uninformative where ET − G is near 0.
  - **Why this is causal:** the arms are interventions on the same task, model, prompt and seed. PL differs from ET only in the information the structural tools return.

### 6.4 Built-in checks on the behavioural result
- **Pre-training knowledge.** Per model, the arm-N canonical Acc@10 is reported beside arm G.
  - If N > 0.5 × G, the model is flagged as possibly memorisation-inflated, and H1/H2 are reported with and without flagged models.
  - The flag applies only when G ≥ 0.05. Below that the ratio is set by a handful of lucky answers (synthetic validation flagged a model with G ≈ 0.02 on noise alone; exploration measured G ≈ 0.004 for Qwen3-0.6B), so the flag is reported as not applicable, with N and G shown.
- **Hop-0-excluded sensitivity.** H1 is re-estimated without hop-0 tasks, where the issue text already names a gold definition. This is the subset most exposed to issue-text shortcuts and to the lower quality of non-Verified tasks.
- **Format failures.** Per model and arm: no-submit rate, share of entries that are invalid even after repair, step-cap hits, context overflows. H1 is also estimated on episodes with at least one valid entry, and both versions are reported.
- **Wording.** H3 is recomputed under each alternative prompt (seeds 1–5, main tasks); its direction (point estimate above the margin) must hold, otherwise it is reported as prompt-dependent.
- **Thinking mode (required runs, §6.1).** For Qwen3-4B and 14B, the ET − G gain with thinking on, reported with its CI beside the thinking-off gain. If the gain changes sign or its CI excludes the thinking-off estimate, the paper states that the tool benefit depends on thinking mode.

### 6.5 Descriptive analyses (no tests)
- Accuracy by hop bucket and by repository.
- Tool-call rates; the share of episodes in which a tool showed a gold node; P(gold submitted | gold shown).
- Steps, tokens, wall-clock seconds and VRAM per task.

### 6.6 Secondary analyses (amendment 2026-11-01, before any test result; §17)
Pre-specified, reported with CIs, and outside the Holm families of §10. None of them changes H1–H4 or their criteria. Where a criterion is given below it decides only the wording of that secondary result.

**S1. Mechanism: finding the gold code vs using it (logged data, no new runs).**
- **Exposure.** An episode is *exposed* if every function-level gold target appears in `gold_revealed` (§4.5: a node shown on a rendered line of any tool output, including the scripted expansion). Under PL, the structural tools show random entities, so exposure there comes from grep, read_file and list_dir or from chance.
- **Decomposition.** Per (model, arm), with p = P(exposed), a = P(Acc@10 = 1 | exposed), b = P(Acc@10 = 1 | not exposed), Acc = b + p(a − b). For two arms X and Y (Δ = X − Y, bars = the mean of the two arms) the exact identity

  Δ Acc = Δp · (ā − b̄) + p̄ · Δa + (1 − p̄) · Δb

  splits the gain into an **exposure** term (the tools show the gold code more often), an **uptake** term (the model submits it more often once shown) and an **unexposed** term (correct without having seen it; prior knowledge or guessing).
- **Contrasts:** ET − G (the tool gain), ET − PL (H4's information effect) and PL − G (presence), per model, on the main tasks, T = 0.7 episodes of seeds 1–5 pooled.
- **Inference:** a percentile bootstrap over tasks (10,000 resamples, seed 0), resampling all of a task's episodes together, for each term.
- **Size trend (descriptive):** each term's estimate against log total parameters, Qwen3 and Gemma separately, with the WLS summary slope of §10. The question is which term accounts for H2's smaller gain at 32B.

**S2. Tasks created after every model's release (block B8).**
- **Why.** Every main test task predates every model (§2.2). S2 measures the tool effects on tasks that cannot be in any model's training data.
- **Collection rule (fixed now; no task has been looked at).**
  - *Repositories:* the Python repositories of SWE-bench-Live (`SWE-bench-Live/SWE-bench-Live`, all splits, revision pinned in `code/testset.py` at implementation), minus the 12 SWE-bench repositories. No public SWE-bench-style set has tasks from after the newest model's release: SWE-bench-Live ends in September 2025, SWE-rebench V2 in October 2025, the SWE-rebench leaderboard in March 2026 (checked 2026-11-01).
  - *Pull requests:* merged into the default branch between 2026-06-01 and 2026-10-31 (UTC), with exactly one closing issue (GitHub `closingIssuesReferences`) that was itself opened on or after 2026-06-01 and not by a bot account. The newest model, Gemma 4 12B, appeared on the Hub on 2026-05-23; every other model earlier.
  - *Task:* problem statement = issue title + "\n" + issue body (the SWE-bench convention); base commit = the PR's base commit; gold patch = the PR diff restricted to non-test `.py` files (test files: any path component `test` or `tests`, or a file named `test_*.py`, `*_test.py` or `conftest.py`). Hints and PR text are not used.
  - *Eligibility:* the gold patch changes at least one non-test `.py` file and gives at least one function-level target under §3.2.
  - *Draw:* per repository, eligible tasks in instance-id order are shuffled with `random.Random(20261101)` (repositories in alphabetical order) and at most 10 kept. If more than 300 remain, the pooled list is shuffled with the same generator and the first 300 kept. The id list and the collection log (counts at every filter) are committed before any run.
- **Runs:** Qwen3-4B, Qwen3-32B-FP8 and Gemma 4 E4B; arms G, ET and PL, T = 0.7 seeds 1–5; arm N, seeds 1–2. Harness, metrics and settings as in the main runs.
- **Estimates:** per model, ET − G and ET − PL with their CIs and sign-flip p (as H1 and H4, unadjusted), and arm N against G (the §6.4 flag).
- **Wording criterion:** the gain "replicates on post-release tasks" for a model if the ET − G lower bound is > 0; otherwise the estimate is reported as it is.
- **Contamination comparison (descriptive):** for each model, the main-set and post-release estimates of ET − G and of N side by side. The two sets differ in repositories as well as in date, so the difference is not attributed to contamination alone.
- **Power:** with 300 tasks, the minimum detectable effect is about √(500/300) ≈ 1.3 times that of the same unadjusted contrast on the 500 main tasks.

**S3. A second harness: the same tools through a shell (block B9).**
- **Why.** All main results come from one harness (§4). S3 tests whether the tool gain survives a different interface.
- **Harness (`code/loc_agent.py`, flag `--harness shell`).** Two tools: `bash(command)` and `submit` (unchanged). Commands run in the repository snapshot at the base commit: read-only, no network, 10 s timeout, output rendered to the same 4,000-character budget. Allowed programs: `grep`, `cat`, `head`, `tail`, `sed`, `ls`, `find`, `wc`, `sort`, `uniq`, `awk`, with pipes; any other program gets "command not available". The system prompt is §4.1's with the tool sentence describing the shell. Step cap, `max_tokens`, thinking off, decoding and seeds as in §4.1 and §5.2.
- **Arms:** SG (the shell only) and SET (the shell plus three commands, `semsearch QUERY`, `find_entity NAME` and `graph_neighbors ENTITY HOPS`, which print exactly the outputs of semantic_search, find_entity and graph_neighbors).
- **Runs:** Qwen3-4B and Qwen3-32B-FP8, SG and SET, the 500 main tasks, seeds 1–5.
- **Estimates:** per model, SET − SG with CI and sign-flip p, beside ET − G; and the difference (SET − SG) − (ET − G) with its CI.
- **Wording criterion:** the gain is "robust to the harness" for a model if the SET − SG lower bound is > 0. Otherwise the paper states that the tool gain depends on the interface for that model.
- **S1 on B9 (descriptive):** exposure is computed from `path:line` references and printed entity ids in the shell output, mapped to definitions as in §3.2.

**S4. Failure taxonomy (logged data, no new runs; codebook in `FAILURE_CODEBOOK.md`).**
- **Tier 1, automatic, every failed episode** (Acc@10 = 0) of every block: one category from the codebook's ordered rules (error, no submission, no valid entry, not exposed, exposed but not submitted, partial, ranked out). Reported per model and arm.
- **Tier 2, hand-coded sample.** Qwen3-4B and Qwen3-32B-FP8, arms G, ET and PL, seed 1, main tasks: 50 failures per model and arm drawn with `random.Random(0)` from the Tier-1 categories *not exposed* and *exposed but not submitted* (300 episodes).
  - Coded with the codebook's Tier-2 codes, with model and arm hidden and tool names replaced by neutral labels in the sheet.
  - A second, independent coder codes all 300 episodes. Cohen's κ is reported per code family; disagreements are resolved by discussion, and the pre-discussion κ is the one reported.
  - The annotation protocol and coder status are reported in the paper's reproducibility and ethics statement (§11).

## 7. (moved to Paper B, `DESIGN_PAPER_B.md`)

## 8. (moved to Paper B)

## 9. Claim criteria (fixed before the runs)
A claim is made only if its criterion holds; otherwise the outcome is reported as it is.

| Claim | Criterion |
|---|---|
| Tools help model m (H1) | Holm-adjusted p < 0.05 and CI > 0; reported with the arm-N flag and the format-conditional estimate |
| Tool gain is larger for small models than for 32B (H2) | one-sided 95% lower bound of [mean(1.7B, 4B) − 32B] ET − G gain > 0 |
| 4B + tools ≈ 32B without (H3) | lower bound > −0.05, and the direction holds under both alternative prompts |
| The tools' information, not their presence, causes the gain (H4) | ET − PL: Holm-adjusted p < 0.05 and CI > 0, per model; reported with PL − G and the information share of the gain |
| Results do not depend on the GPU | §12 equivalence tests pass; otherwise the GPU is stated as a factor for the affected result |

## 10. Statistics
- **Unit and pairing.** The task is the resampling unit. Comparisons are paired within task (Miller 2024; Dror & Reichart 2018), because arms, seeds, trajectories and call pairs of one task are not independent.
- **Behavioural statistics:** percentile bootstrap over tasks (10,000 resamples, seed 0) and sign-flip permutation p (10,000 flips) on per-task paired differences; Wald tests for GEE.
- **Multiplicity:** Holm over the 27 H1 tests; Holm over the 9 models for H4; H2 and H3 are single pre-specified tests.
- **Non-inferiority and equivalence:** one-sided bounds; TOST via a 90% CI inside ±δ (Schuirmann 1987; Lakens 2017; Knopov & Shvai 2026).
- **Sample sizes:** from the power analysis on the development runs (`results/power_analysis/exploration_based.md`, `code/power_analysis.py`). With 500 tasks × 5 seeds, H1's minimum detectable effect at the worst Holm level is 0.026–0.071 by model and arm; H2's is 0.035; H3 needs the 750 extension tasks (power about 0.8 at the development estimate).
- **Trends:** descriptive (per-size estimates with CIs and a WLS summary slope labelled as covering task resampling only); no scaling-law claim.
- **Seeds:**

  | Use | Seed |
  |---|---|
  | decoding | 1–5 (no greedy runs) |
  | sampling | `random.Random(0)` |
  | test draw | `random.Random(20261024)` |
  | fits and bootstraps | 0 |
  | vLLM server | `--seed 0` |

## 11. Data management and reproducibility
- **Public record.** The repository is made public at submission.
- **Storage.** Results are written to the instance's local disk, never to a network mount. At the end of each run:
  - the integrity check (§4.5);
  - then md5 of every file;
  - then a copy to persistent storage and to the repository's results area, with md5 re-verified.
- **Environment record per session:** pip freeze, GPU name, driver and CUDA, vLLM / transformers / torch versions, model and dataset revisions, md5 of every script and input, exact `vllm serve` command lines.
- **Released with the paper:**
  - the frozen commit;
  - the test-set id list;
  - all results and traces;
  - all analysis outputs.
- **Licenses:** SWE-bench (MIT), Qwen3 (Apache-2.0), Gemma (Gemma terms).
- **Limitations section (planned content):**
  - a single harness;
  - thinking off in the main runs (thinking on is tested for Qwen3-4B and 14B only);
  - Python only;
  - a test set not screened like Verified;
  - 32B in FP8;
  - the cross-hardware results of §12.
- **Reproducibility and ethics statement:** compute (GPU-hours, hardware), the annotation protocol and annotator status, licenses, and the artifact release.

## 12. Cross-hardware reproducibility (equivalence) check (reported in the appendix)
**Question.** Would the results change on different GPU hardware? All confirmatory numbers come from one platform (one RTX PRO 6000, 96 GB), which removes hardware as a source of variation *within* the study. This check tests whether the results *reproduce* on a second GPU type, an NVIDIA A100 80 GB VM (CloudRift) set up with the same scripts (`setup_instance.sh`, then `runner.py --platform a100`); no notebooks. GPU type is known to affect numerics (Du et al., TMLR 2026).

**Why an equivalence test.** A non-significant difference does not show equality; it may only reflect low power (Knopov & Shvai 2026). Equality is shown by two one-sided tests (TOST): the 90% CI of the difference must lie inside ±δ, with δ fixed now.

**12.2 Behavioural level.**
- **Runs.** Qwen3-4B, arms G and ET, 500 test tasks, T = 0.7 seeds 1 and 2, repeated on the A100 (2,000 episodes). The same seeds on the RTX PRO 6000 come from B1.
- **Endpoint.** Per task, the mean over the two seeds of Acc(A100) − Acc(RTX PRO 6000), for the ET − G gain and for ET accuracy. TOST with δ = 0.03, i.e. 3 points of canonical Acc@10.
- **Margin.** About the minimum detectable effect of the main study. Development data gave a run-to-run SD of about 0.019 for a two-run difference on 485 tasks, so 2 seeds give a 90% CI half-width of about 0.022 and the test can pass when hardware has no effect.

**12.3 Decision.**
- Per endpoint: pass means hardware is declared negligible for that result.
- Fail means the result is reported from both GPUs with the hardware stated.
- No multiplicity correction: each TOST is a separate claim, and correction would only make passing harder.
- **No reduction.** Every model and endpoint is run in full; there is no pre-specified fallback.

## 13. Run blocks (confirmatory; on the test set; after the freeze)
| Block | Content | Size |
|---|---|---|
| B1 | behaviour, 9 models, arms G/E/T/ET, seeds 1–5 | 90,000 episodes |
| B2 | arm N, 9 models, seeds 1–2 | 9,000 single-turn calls |
| B3 | FP8 precision control (Qwen3-14B-FP8), seeds 1–2 | 4,000 episodes |
| B4 | prompt-wording variants (Qwen3-4B, 32B; G, ET; seeds 1–5) | 20,000 episodes |
| B5 | thinking on (Qwen3-4B, 14B; G, ET; seeds 1–5) | 10,000 episodes |
| B6 | H3 extension (Qwen3-4B, 32B; G, ET; 750 tasks; seeds 1–5) | 15,000 episodes |
| B7 | placebo tools (arm PL; 9 models; seeds 1–5) | 22,500 episodes |
| B8 | post-release tasks, S2 (Qwen3-4B, 32B, Gemma 4 E4B; G, ET, PL, seeds 1–5; N, seeds 1–2; 300 tasks) | 13,500 episodes + 1,800 single-turn calls |
| B9 | shell harness, S3 (Qwen3-4B, 32B; SG, SET; seeds 1–5) | 10,000 episodes |
| X2 | cross-hardware behavioural check (A100) | 2,000 episodes |
| A | frozen analysis (`runner.py` job REPORT: `analysis_behaviour.py`, cross-hardware behavioural TOST, `report.py`); S1, S4 Tier 1 and the S2/S3 estimates | CPU |

## 14. Hardware, software, budget
- **Primary platform:** CloudRift, one instance type, one NVIDIA RTX PRO 6000 (96 GB).
  - Every model, including Qwen3-32B-FP8, fits on the one card; models run one at a time and no model is split across GPUs.
  - Memory fit is verified on the card by the smoke run.
- **Reproducibility platform:** NVIDIA A100 80 GB, for §12 only.
- **Software:** `code/requirements.txt` pins vLLM 0.32.0, transformers 5.19.0, torch 2.13.0, huggingface_hub 2.2.0, pandas 3.1.0 and pyarrow 26.0.0 (the versions used together in exploration). The fully resolved environment (`requirements.lock`) is written at setup and committed at the freeze; every session records pip freeze, GPU, driver and model commit hashes.
- **Budget (estimates, to be confirmed by the smoke run):**

  | Item | GPU-h |
  |---|---|
  | B1 (9 models × 4 arms × 500 tasks × 5 seeds) | ~25 |
  | B2–B4, B6 | ~12 |
  | B7 placebo tools | ~7 |
  | B5 thinking on (8,192-token turns, 5 seeds) | ~15 |
  | Precompute (main + extension tasks) | ~3 |
  | X2 on A100 | ~3 |
  | B8 post-release tasks, B9 shell harness (amendment 2026-11-01) | ~50 (from the smoke run's measured cost per episode) |
  | Reruns | ~10 |
  | **Total** | **~77 GPU-h, about \$135 at \$1.75/h** |

  The smoke run replaces these estimates with measured ones (`runner.py budget`). The design is not reduced to fit a budget: there is no pre-specified reduction.


## 15. Order of work
**Pre-freeze (development set only): done.**
- The code is written and tested (`BUILD_REPORT.md`).
- The power analysis is in `results/power_analysis/`.
- The development pilot (probe; it concerns Paper B) is in `results/power_analysis/pilot/`.

**Freeze (2026-10-28; v3 2026-10-31).** The design is fixed by the commit tagged `paper-a-freeze-v3` (hash in `FREEZE.md`).
- Implementation bugs found by the smoke run are fixed without changing any hypothesis, metric or test, and logged in §17.

**After the freeze:**
1. **Smoke run** on 3 development tasks: `runner.py all --split dev --smoke --only B1,B2,B3,B4,B5,B6,B7,A`. This verifies the pipeline and the budget on the instance.
2. **Test set:** draw it, precompute graphs and hop labels (`setup_instance.sh WORK test`), and commit the id lists.
3. **Confirmatory runs:** B1–B7 (`--split test --only B1,B2,B3,B4,B5,B6,B7,A`; `A` runs the behaviour analysis and the report; Paper B's probe analyses need the separate key `AB`), then X2 on the A100.
4. **Analysis:** frozen analysis; writing.

**Code map (`code/`):**

| File | Role |
|---|---|
| `models.py` | the model registry: HF ids, total parameters, GPUs, exact vLLM arguments |
| `testset.py` | data fetch at pinned revisions; the test-set draw and eligibility |
| `hop_depth.py`, `precompute.py` | code graphs, gold targets, hop labels |
| `loc_agent.py` | the harness (arms, tools, prompts, token-id logging, integrity check) |
| `runner.py` | every block on the instance, GPU scheduling, environment records, manifest, budget |
| `tooldag_probe.py` | (Paper B) replay and extraction, probe analysis, cross-hardware probe check, fit check |
| `tooldag_causal.py` | (Paper B) perturbations and causal patching |
| `label_audit.py` | (Paper B) blinded label-audit sheets |
| `analysis_behaviour.py` | H1–H3 and every behavioural check; cross-hardware behavioural TOST |
| `report.py` | the claim table (H1–H4 for Paper A; probe claims for Paper B) |
| `setup_instance.sh`, `requirements.txt` | instance setup |
| `test/` | render check, replay equivalence, server stand-in, tiny models, synthetic validations, CPU causal test |

## 16. Timeline
- **28 October:** freeze.
- **Early November:** smoke run, test-set draw, precompute.
- **November:** B1–B6; X2 on the A100.
- **Mid December – January:** analysis and writing.

## 17. Deviations log
**2026-12-10 (fifth entry): third pass of submission checks and manuscript corrections, post hoc (no hypothesis, test or criterion changes).** `code/analysis_submission_checks.py` now also writes: (1) no-submit and valid-entry shares for every model and tool set, arms PL and N included; (2) accuracy and no-submit shares with thinking on and off; (3) the 4B-minus-32B gain contrast under each paraphrased prompt; (4) each smaller Qwen3 gain minus the 32B gain, and the 32B gain and H2 contrast without django; (5) a bootstrap that resamples the 12 repositories, for the gains, H2 and H3, and the gains by repository; (6) the difference between the H3 estimates on the main and the extension tasks; (7) the Qwen3-32B full-set test of H1 with 1,000,000 sign flips (p = 0.0089, Holm 0.062; the outcome is unchanged); (8) for blocks B8 and B9, gains on strict function Acc@10 and file Acc@5 with baseline levels and no-submit shares; (9) no-access accuracy by how the issue mentions a gold function, on the main and the post-release tasks. Corrections to the manuscript: the masking arm rewrites only lines of `semantic_search`, `find_entity` and `graph_neighbors` output (`grep` and `read_file` are not masked), so it is not described as removing the gold code from the episode; the placebo keeps the hop prefix of a `graph_neighbors` line and every line without a definition; the token column of the descriptive table is the last request's `total_tokens`, not a sum; S1–S3 are labelled "added during collection" (they entered this document on 2026-11-01, 15 hours after the first test episode); the memorization flag is reported as not applicable where arm N submits in under half of its episodes (Gemma 4 E4B and 12B); the thinking-mode sentence required by §6.4 is stated (both models meet its condition). H3 wording condition: the criterion in §9 names the two alternative prompts, and both hold; the frozen analysis code also evaluated the main prompt and wrote `holds_under_all_prompts = false`. The manuscript follows the text of §9 and reports the difference. Later the same day (no new analysis): the descriptive table labels its recall column as strict (unrepaired) recall, which is why it can fall below the primary Acc@10; a table of the tool gain, the 4B-minus-32B contrast and the H3 difference under the main prompt and both paraphrases was added from values already in `submission_checks.json`; and the models paragraph states that the FP8 checkpoint of Qwen3-32B was fixed in this document for memory (§5).

**2026-12-10 (fourth entry): editorial change to this document.** Sentences in this document that referred to depositing it with an external registry were removed (the status line, one bullet of §11, the freeze note and one log entry below), and the words that described the tests as registered were replaced by "pre-specified" throughout, because the manuscript makes no such claim. The reference to the earlier preprint is withheld for anonymous review. No hypothesis, test, criterion or analysis text changed. The earlier text is in the commit history.

**2026-12-10 (third entry): how the manuscript describes the design (no hypothesis, test or criterion changes).** The manuscript is titled "A Placebo-Controlled Scale Study of Code Localization" and calls H1–H4, their checks and S1–S4 *pre-specified*. The freeze commits are in a repository that was private during the study, so their dates are not independently verifiable; the manuscript states the order of events from the commit record (`FREEZE.md`) and says that it cannot be checked independently.

**2026-12-10 (second entry): further submission checks and manuscript corrections, post hoc (no hypothesis, test or criterion changes).** `code/analysis_submission_checks.py` now also writes: (1) the share of episodes with a valid entry per tool set, placebo included (the placebo raises it for small Qwen3 models without raising accuracy); (2) the 500-task ET − G gain per seed (SD over seeds 0.007–0.022; every seed positive for 8 of 9 models), which replaces the per-task noise share in the manuscript; (3) the injection effect GI − GIP of block M on file Acc@5 and on strict function Acc@10. On file Acc@5 the order by size reverses (+0.207 / +0.164 / +0.151 at Qwen3-1.7B / 4B / 32B; 32B − 1.7B = −0.055 [−0.093, −0.018]), and among GI episodes that submit the gold files 3% / 28% / 50% name every gold function exactly, so the manuscript no longer says that larger models act on a shown answer more often; (4) a sensitivity to excluding episodes that end on a server error instead of scoring them 0. This document does not say how such episodes are scored and the frozen code scores them 0; the manuscript follows the frozen code. The per-episode table cannot mark all 1,199 such endings of B1, so two sets bracket them (790 without a step-cap flag; 3,217 including capped episodes with at least 28,000 tokens). Under either, Qwen3-32B ET − G becomes Holm-supported (p = 0.020 / 0.030 against 0.056) and H2, H3 and H4 keep their outcomes. **Manuscript.** H1 is reported per tool set (the embedding set is supported at Qwen3-32B; the full set is not); H3 is reported as "non-inferiority not shown", with the wording condition met (both paraphrases stay above the margin); the timeline is given in UTC (`FREEZE.md`). Evidence labels in the manuscript are reduced to pre-specified, planned and post hoc; the primary metric is called function Acc@10 (this document's "canonical function Acc@10").

**2026-12-10: submission checks, development appendix and manuscript corrections, not pre-specified (no hypothesis, test, criterion or outcome changes).** Before submission the manuscript was audited against the result files. (1) `code/analysis_submission_checks.py` recomputes from `episodes.csv.gz` what the text stated without a source file: episodes per block; the H3 difference on the 500 main tasks, the 750 extension tasks and all 1,250 (the split is post hoc; the pre-specified test is the 1,250-task bound); the FP8 control's 90% CIs against the pre-specified ±0.03 margin (equivalence is shown for E and ET, not for G, T or the ET − G gain, so the manuscript no longer says FP8 "changes no arm"); the run-to-run noise share of a single-seed per-task ET − G difference (65–93%; the earlier "38–89%" had no source file and is withdrawn); and the count of models with E ≥ ET (5 of 9, not 6). Output: `results/paperA/revision/submission_checks.json`. (2) The development scale-curve runs on SWE-bench Verified are summarised in `results/development/` (`code/analysis_development.py`) and reported in an appendix labelled exploratory, as §2.1 and `EXPLORATION.md` allow ("only as development, labelled as such"); no development number is a result of the paper. (3) Part 2's conversion slope (`PART2.md` E2) stays reported as the planned summary but is no longer interpreted as a rate: E1 is positive on tasks where G always shows the gold (+0.07 to +0.16), so a slope through the origin is misspecified; the stratified E1 is the primary reading. (4) The headroom account of H2 is narrowed: S1's exposure term explains about half of the pre-specified contrast, and the fall from Qwen3-14B to 32B is in the uptake term at near-equal exposure. (5) `paper/scripts/make_tables.py`: `tab_h3` separates the pre-specified lower-bound criterion from the wording check's point-estimate criterion and adds the extension row; `tab_mech` reports the exposure change on matched seeds and the denominator of the share; `tab_fp8` adds the 90% CIs; new `tab_blocks`, `tab_s1`, `tab_dev`. `make_figures.py`: legends moved off the data. The manuscript source is now in `paper/` (`main.tex`, `appendix.tex`, `references.bib`). (6) Second pass the same day: the S2 task set is described as 300 tasks from 123 repositories (155 of the 215 screened had an eligible pull request; the earlier text and table caption said 155); the reference list cites published versions with pages where the ACL Anthology, OpenAlex or the venue site confirms them; six attributions to cited work were reworded after reading the cited abstracts or full texts.

**2026-11-09: S4 Tier-2 hand coding dropped (author decision, after the B1–B9 results).** The pre-specified Tier-2 sample (§6.6, 300 episodes, two independent coders) will not be coded, because the author chose not to undertake the two-coder work. Consequence: S4 is reported at Tier 1 only, and the paper reports no Tier-2 codes or inter-coder κ. No hypothesis, test or criterion of H1–H4 or S1–S3 changes.

**2026-11-09: frozen overflow detector does not fire; 'error episodes' correction (no result changes).** `analysis_behaviour.py`'s overflow pattern does not match vLLM's bare HTTP 400, so the `overflow` column of the frozen tables is 0 everywhere. The frozen code is unchanged; `analysis_revision.py overflow` relabels the endings from the raw logs by token count (B1: 1,192 context overflows, 7 other HTTP 400s). `REPORTING_CAVEATS.md` §12 wrongly said these episodes were excluded from scoring; they are no-submits and score 0, as they always did. No estimate changes.

**2026-11-06 to 2026-11-09: revision analyses, not pre-specified.** After the results were read, the author added: file Acc@5 versions of H1, H2 and H4 (a §6.2 secondary metric, outside the pre-specified Holm families); ET − E contrasts; an exploratory cross-vendor comparison of ET (block M on an MI350X vs B1), which is not the pre-specified §12 check; a fixed head ablation; block F1 (Gemma 4 12B, G and ET, seeds 1–2, 60 steps, A100); and a repair check on 100 tasks. All are labelled secondary or exploratory; see `results/paperA/revision/README.md`. A pre-specified replication in a third model family (amendment 3, OLMo) is planned and not yet pre-specified; its code entries are in `code/models.py`, outside the nine study models. H1–H4 and S1–S3 are unchanged.

**2026-11-06: amendment 2 withdrawn as an amendment (author decision).** The exposure-headroom test (block M) and an activation-patching analysis run as an explanatory second part outside the pre-specified design, planned in `PART2.md` and reported separately, labelled exploratory. Nothing here is a pre-specified hypothesis; H1–H4 and S1–S4 are unchanged.

**2026-11-04: companion study withdrawn (author decision, after the Paper A results).** Paper B (probing) and manuscript 2 are withdrawn; Paper A is a standalone manuscript. References to Paper B in this document are kept as the historical record. `DESIGN_PAPER_B.md` and the Paper B-only code (`graphrep.py`, its pilots and tests) is removed; `analysis_mechanism.py` and block M are kept for the exposure-headroom causal test, which runs as a pre-specified amendment only if the development direction check supports it; `tooldag_probe.py`, `tooldag_causal.py` and `label_audit.py` stay because `runner.py` and the verification scripts import them. No hypothesis, test, criterion or run of Paper A changes. An exploratory exposure re-detection (`code/analysis_exposure.py`) is reported beside S1–S3 in `results/paperA/REPORTING_CAVEATS.md`.

**2026-11-04: cross-hardware check (§12, block X2) not run (author decision, after the B1–B7 results).** The A100 equivalence runs will not be done. Consequence: the §9 claim "results do not depend on the GPU" is not made, and every result is reported as from one RTX PRO 6000. No other hypothesis, test or criterion changes.

**2026-11-03: target venue removed (editorial; no test result read).** The internal-planning line naming a target venue (formerly under the title) was removed, and the two references to that venue's checklist now say "reproducibility and ethics statement" (§6.6 S4, §11). No hypothesis, test, criterion, analysis or run changes.

**2026-11-02: secondary-analysis code and the B9 sandbox (no test result read).** `code/analysis_secondary.py` implements S1–S4 as fixed in §6.6 and `FAILURE_CODEBOOK.md`: `main` (S1 decomposition with a task bootstrap and the WLS size trend of `report.py`; S2 and S3 estimates with `analysis_behaviour`'s paired bootstrap and sign-flip test; S4 Tier 1 over every block), `sheets` (the Tier-2 sample and blinded sheets; tool names replaced by per-episode random labels) and `kappa`. It runs as runner key `S` (job `SECONDARY`) and does not change the frozen `REPORT` job. On the instance, the sandbox user `locsandbox` was created and checked: commands run as that user, with no network, cannot read the work directory or write the results, and time out after 10 s; the harness selftests pass there with GNU tools.

**2026-11-01: B8 task set collected (no model run on it).** 41,736 merged PRs in the window across the 215 repositories; excluded: 27,753 without exactly one closing issue, 5,839 not into the default branch, 1,804 with the issue opened before the window, 37 with a bot-opened issue, 813 without a non-test `.py` change, 8 diffs too large for the API. 5,482 candidates; 5,221 eligible in 155 repositories (1 file-fetch error, excluded); 300 drawn. Committed: `data/postrelease.parquet`, `postrelease_ids.txt`, `postrelease_repos.txt` and the two logs. The 30 MB candidate pool is not committed; `post-collect` regenerates it, though issues and PRs edited later on GitHub can differ.

**2026-11-01: amendment 1, implementation (no test result read; B8/B9 not run).** Details the amendment left open, fixed before B8/B9 run:
- **B8 collection (`code/testset.py post-repos / post-collect / post-draw`).** Repositories from `SWE-bench-Live/SWE-bench-Live` at revision `b51a864` (223 repositories; 215 after removing the 8 SWE-bench repositories it contains). GitHub search returns at most 1,000 results, so each repository's window is halved until every query fits. A PR whose diff the GitHub API refuses to serve (HTTP 406, diff too large) is excluded and counted. Eligibility parses only the files the gold patch touches, at the base commit: a definition's id and line span depend only on its own file, so the targets equal those of the full graph (checked on 8 tasks of `psf/black` against full clones: identical). A task whose files cannot be fetched is excluded and logged. Hop labels and graphs for the drawn tasks: `setup_instance.sh WORK post`.
- **B8 arm N** runs as runner key `B8N` (one arm set per block).
- **B9 shell harness (`code/loc_agent.py`).** Selected by the arm names SG and SET, not by a `--harness` flag. The system prompt is §4.1's unchanged: it has no tool sentence, so the shell is described in the `bash` tool's description (`shell_schema`). Commands allow only pipes between the listed programs: no redirection, `;`, `&`, or command substitution; `sed -i` and `find -exec/-delete/-fprint` are refused; globs expand. Output is stdout and stderr together, "(no output)" when empty. The three structural commands run only as the first stage of a pipeline, in-process, and print exactly the ET tools' outputs. The commands run as an unprivileged user (`locsandbox`) without network, in a read-only snapshot of the task's `.py` files; `loc_agent.py` refuses shell arms without `LOC_SANDBOX` unless `--allow-unsandboxed` is passed (development only), and `setup_instance.sh WORK post` checks the user, the missing network and that the results directory is not writable.
- **Expected effect:** none on H1–H4; the existing arms build the same tool lists and prompts as before (`loc_agent.py --selftest`, `test/edge_cases.py` 39/39, `test/synth_behaviour.py --check`).

**2026-11-01: amendment 1, secondary analyses, before any test result (the test set is drawn and B1–B7 are running; no confirmatory output has been read or analysed).** Added §6.6: S1 (exposure/uptake decomposition of the tool gain), S2 (block B8, tasks created after every model's release), S3 (block B9, the same tools through a shell harness) and S4 (failure taxonomy, `FAILURE_CODEBOOK.md`); B8 and B9 in §13 and the budget in §14.
- **Reason:** to explain the gain rather than only measure it (S1, S4), to rule out training-data exposure directly (S2; §2.2 notes every main task predates every model), and to test the single-harness limitation (S3).
- **Expected effect on H1–H4:** none. Their data, tests, Holm families and criteria are unchanged; S1–S4 are secondary, outside the Holm families, and B8/B9 use tasks or harnesses that no H1–H4 test uses.
- **Status:** S2's collection code and S3's shell harness are written after this entry, without changing it; any implementation detail not fixed here is logged below before B8/B9 run.
- **Manuscript:** the exploratory preprint (reference withheld for anonymous review) is superseded by this study, and Paper B's probing is combined with Paper A into one manuscript after the run (header).

**2026-10-31: verification scope, before any data (no test task drawn, no confirmatory run).** On the instance, only Paper A's checks run before and after the smoke run: compile, the `loc_agent`, `hop_depth`, `testset` and `runner` selftests, `test/edge_cases.py`, `test/synth_behaviour.py`; after the smoke run, the render check on every model's trajectories, the GPU fit checks and the failed-jobs check. The Paper B checks in `test/verify_vm.sh` (synthetic probe analysis, the probe claim-report integration test, tiny-model and exact-replay checks, probe and PR6 outputs, `tooldag_*` and `label_audit` selftests) are not run, since Paper A uses none of that code.
- **Expected effect:** none on H1–H4. Paper B runs its own checks before its own runs.
- **Smoke-run findings (same date):** (i) the render check's prompt-fidelity conditions (no prompt mismatch, no dropped render) gate the run. Its call-boundary count is a probe requirement and is only reported. In 2 of 81 Gemma 4 E2B turns, the model ended the turn after `call:list_dir()` without `<tool_call|>`. In 7 of 90 Qwen3-0.6B turns, the model apparently wrote `</tool_call>` as ordinary text tokens rather than the special token. vLLM still parsed and executed those calls. The other 7 models had no such turns. (ii) On the development split, B6 reuses B1's tasks, so the H3 merge (B1 + B6) has duplicate task keys and the smoke REPORT job fails. The frozen analysis and report were therefore checked on a copy of the smoke results with B6 task ids relabelled as distinct, which completed for H1–H4. On the test split, the extension tasks are disjoint from the main set by construction (`testset.py`). No code changed.
- **Embedding cache (measured 2026-11-01, no change):** the runner keeps one semantic-search embedding cache per block and model (`results/<block>/<model>/emb_cache.npz`). All arms and seeds of a block-model share it, but each block-model builds its own. The embedder runs in fp16 with batch composition depending on order, so rebuilding is not bit-identical. Across the smoke run's 25 caches of the same 18,736 snippets, 0–0.9% of vectors differed, by at most 5×10⁻⁴ per coordinate (cosine ≥ 0.999997). In a stress test of 500 simulated searches over 3,000-snippet repositories packed with the differing vectors, the top-10 list changed in 3 (0.6%). This is unsystematic numerical noise, present between models within B1 as well as between blocks, and much smaller than the sampling variation the seeds already cover.
- **Environment (same date, smoke run):** the instance's Python 3.12 lacked its C headers, so vLLM's compile step failed at server start. `python3.12-dev` was installed (after `apt-get update`; this also moved the system Python 3.12.3 to Ubuntu build 3.12.3-1ubuntu0.15, same version). No code, model or setting changed.

**2026-10-28: amendment before any data (no test task drawn, no confirmatory run).** Added H4 (placebo tools), arm PL and block B7, a causal decomposition of the tool effect.
- **Reason:** the ET − G effect is causal (randomised arm assignment within task) but does not say why tools help. The comparison against a placebo separates the tools' information from their presence.
- **Expected effect on the other hypotheses:** none. H1–H3 are unchanged.
- **Freeze:** re-frozen at the commit tagged `paper-a-freeze-v2` (`FREEZE.md`).

**2026-10-31: re-frozen as v3, before any data (no test task drawn, no confirmatory run).** Changes since v2: the platform change below, and a fix to `corrected_t` (Paper B code). A probe of the tool outputs and its causal test were drafted for Paper A on 2026-10-29 and withdrawn on 2026-10-31 before any data or freeze; they are now Paper B (`DESIGN_PAPER_B.md`). H1–H4 are unchanged from v2.

**2026-10-29: platform change before any data (no test task drawn, no confirmatory run).** The primary platform is one RTX PRO 6000 (96 GB) instead of 2× RTX 5090, because only one GPU instance can be provisioned. All models are served on a single GPU, so Qwen3-14B, Qwen3-32B-FP8 and Gemma 4 12B no longer use tensor parallelism (`code/models.py`). No hypothesis, test, model, arm or sample size changes.

**2026-10-28: implementation fix, no change to any hypothesis or test.** The Holm-adjusted p-values were numpy scalars, so the "supported" flags were written to the results JSON as strings. They are now Python values (`analysis_behaviour.holm`, `jsonable`).
