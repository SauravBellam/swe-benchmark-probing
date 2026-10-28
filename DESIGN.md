# Design and methodology

**Working title:** *Do small coding agents represent the dependencies between their own tool calls, and does it matter? A scale study of tool benefit and internal tool-call structure.*

**Target venue (internal planning only):** ACL via ARR, Interpretability & Analysis of Models for NLP track, January 2027 cycle. Long paper: 8 pages plus Limitations, the Responsible NLP checklist and appendices.

**Status:** DESIGN, not frozen.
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

**Paper structure (8 pages).**
- **Headline:** the relational probe and the causal test (PR1–PR6). The framing is the two confounds this design separates from dependency: string overlap and per-call properties. The published linear probe on [hᵢ; hⱼ] (Sun & Kazakov's V1) runs in the same pipeline as a baseline (§7.8).
- **Second part:** the behavioural scale study (H1–H3).
- **Appendix:** the cross-hardware check (§12) and per-repository and per-hop breakdowns. (The static repository-graph probe of the exploration is not part of this study; its v1 flaws are in `EXPLORATION.md` §1.)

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

### 4.4 Prompt variants (for the wording check, §6.4)
Fixed in `code/loc_agent.py` (`SYSTEM_VARIANTS`: `main`, `p1`, `p2`; flag `--prompt-variant`).
Two alternative system prompts with the same instructions in different wording, written and committed before the freeze.

### 4.5 Logged per episode
- **Results row:** submitted list, scores, and per step: tool, arguments, number of nodes shown, gold nodes shown, characters, prompt and completion tokens, finish reason, timing. Also the first step at which gold was shown, total tokens and any error.
- **Generated tokens:** per request, the generated token ids and their log-probabilities, as returned by vLLM (`logprobs`, `return_tokens_as_token_ids`). These make the probe replay exact (§7.2) and allow a vLLM-vs-HF numerics check.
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
  - GPUs: one RTX 5090 for Qwen3 0.6B–8B, Qwen3-14B-FP8 and Gemma 4 E2B/E4B; both (tensor parallel) for Qwen3-14B, Qwen3-32B-FP8 and Gemma 4 12B. `--gpu-memory-utilization 0.85` leaves room for the embedding model on the same GPU.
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

## 9. Claim criteria (fixed before the runs)
A claim is made only if its criterion holds; otherwise the outcome is reported as it is.

| Claim | Criterion |
|---|---|
| Tools help model m (H1) | Holm-adjusted p < 0.05 and CI > 0; reported with the arm-N flag and the format-conditional estimate |
| Tool gain is larger for small models than for 32B (H2) | one-sided 95% lower bound of [mean(1.7B, 4B) − 32B] ET − G gain > 0 |
| 4B + tools ≈ 32B without (H3) | lower bound > −0.05, and the direction holds under both alternative prompts |
| Dependency decodable beyond order (PR1) | D_pos p (repeated-CV corrected t-test, §10) < 0.05 after Holm, and CI lower bound > 0 |
| Representation is relational and more than string overlap (PR2) | all of (each p from the repeated-CV corrected t-test, Holm across models): matching-AUC gain over the per-call + position probe CI > 0 (the matching AUC alone can exceed 0.5 through position features), also within tool-type strata; D_rel CI > 0; D_lex CI > 0; overlap-matched AUROC CI > 0.5; and the PR5a edge-score change is less than half the PR5b change, with CIs separated |
| Representation and size (PR3) | descriptive only: per-size estimates on the common-input set; no inferential claim |
| Dependency is causally used (PR6) | at some pre-registered depth, the effect on Y2 exceeds controls 2, 3 and 4 (Holm p < 0.05) and the dose-response slope is > 0 |
| Labels are reliable | rule-B precision ≥ 0.8; otherwise a major limitation |
| Replay matches serving | log-prob gap ≤ 0.05 nats; otherwise the measured gap is reported with the probe results |
| Results do not depend on the GPU | §12 equivalence tests pass; otherwise the GPU is stated as a factor for the affected result |

## 10. Statistics
- **Unit and pairing.** The task is the resampling unit. Comparisons are paired within task (Miller 2024; Dror & Reichart 2018), because arms, seeds, trajectories and call pairs of one task are not independent.
- **Behavioural statistics:** percentile bootstrap over tasks (10,000 resamples, seed 0) and sign-flip permutation p (10,000 flips) on per-task paired differences; Wald tests for GEE.
- **Probe estimands** (D_pos, D_rel, D_lex, matching AUC, overlap-matched and stratified AUROC):
  - **Primary:** repeated grouped 10-fold CV with 10 repetitions (different task-to-fold assignments) and the corrected resampled t-test (Nadeau & Bengio 2003). The fold-level values are averaged, and their variance is inflated by n_test / n_train = 1/9 for the overlap between training sets. The 95% CI and two-sided p therefore cover refitting variability as well as test-task variability.
  - **Why:** the synthetic validation (§7.9) showed that a bootstrap of the pooled out-of-fold scores of probes fitted once gives intervals too narrow for comparisons between probes: false positives on null data.
  - **Secondary:** the task-cluster percentile bootstrap (2,000 resamples) of the primary split's pooled out-of-fold scores, reported beside it, conditional on the fitted probes.
- **PR5 and PR6:** task-cluster bootstrap and sign-flip tests on paired differences, since these compare one fitted probe or one model under two inputs.

  Holm uses these p-values.
- **Multiplicity:** Holm within each pre-registered family (H1; PR1; PR2; PR6); none across families.
- **Non-inferiority and equivalence:** one-sided bounds; TOST via a 90% CI inside ±δ (Schuirmann 1987; Lakens 2017; Knopov & Shvai 2026).
- **Sample sizes:** from the power analysis on the development runs (`results/power_analysis/exploration_based.md`, `code/power_analysis.py`). With 500 tasks × 5 seeds, H1's minimum detectable effect at the worst Holm level is 0.026–0.071 by model and arm; H2's is 0.035; H3 needs the 750 extension tasks; probe statistics need 1,000 trajectories per model; PR6 600 units.
- **Probe fits on the instance:** each probe file needs about 10,000 probe fits (10 repetitions of the main probes, 200 Hewitt–Liang and 200 within-trajectory permutations of 10 folds each, per-depth, alternative-position and PCA variants); they run on the GPUs after the extraction blocks.
- **Trends:** descriptive (per-size estimates with CIs and a WLS summary slope labelled as covering task resampling only); no scaling-law claim.
- **Seeds:**

  | Use | Seed |
  |---|---|
  | decoding | 1–5 (no greedy runs) |
  | sampling | `random.Random(0)` |
  | test draw | `random.Random(20261024)` |
  | fits and bootstraps | 0 |
  | CV repetitions | 0–9 |
  | vLLM server | `--seed 0` |

## 11. Data management and reproducibility
- **Pre-registration.** At the freeze, `DESIGN.md`, the claim criteria and the code commit hash are registered on OSF, which gives the independent timestamp a private commit cannot. The repository is made public at submission.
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
  - thinking off in the main runs (thinking on is tested for Qwen3-4B and 14B only);
  - Python only;
  - a test set not screened like Verified;
  - 32B in FP8;
  - probe claims limited to these 9 models;
  - causal claims within trajectories only;
  - label noise per the audit;
  - the cross-hardware results of §12.
- **Responsible NLP checklist:** compute (GPU-hours, hardware), the annotation protocol and annotator status, licenses, and the artifact release.

## 12. Cross-hardware reproducibility (equivalence) check (reported in the appendix)
**Question.** Would the results change on different GPU hardware? All confirmatory numbers come from one platform (2× RTX 5090), which removes hardware as a source of variation *within* the study. This check tests whether the results *reproduce* on a second GPU type, an NVIDIA A100 80 GB VM (CloudRift) set up with the same scripts (`setup_instance.sh`, then `runner.py --platform a100`); no notebooks. GPU type is known to affect numerics (Du et al., TMLR 2026).

**Why an equivalence test.** A non-significant difference does not show equality; it may only reflect low power (Knopov & Shvai 2026). Equality is shown by two one-sided tests (TOST): the 90% CI of the difference must lie inside ±δ, with δ fixed now.

**12.1 Probe level (two-stage design).**
1. **Pilot, a census.** All 1,000 own trajectories of Qwen3-4B (seed 1) are extracted on both GPUs with identical code, pins, BF16 and inputs.
   - Probes are fitted on the 5090 features (main folds). Every held-out pair is scored from both feature sets with the *same* fitted probe, so the comparison is paired.
2. **All models, census.** The same census for each of the other 8 models: all 1,000 own trajectories of the P1 sample, extracted on both GPUs. (An earlier draft sized a smaller sample from the pilot to save compute; compute is not the constraint, so every trajectory is compared.) The pilot is kept as the first model run, so that a pipeline problem on the A100 shows up before the other eight.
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
- **No reduction.** Every model and endpoint is run in full; there is no pre-registered fallback.

## 13. Run blocks (confirmatory; on the test set; after the freeze)
| Block | Content | Size |
|---|---|---|
| B1 | behaviour, 9 models, arms G/E/T/ET, seeds 1–5 | 90,000 episodes |
| B2 | arm N, 9 models, seeds 1–2 | 9,000 single-turn calls |
| B3 | FP8 precision control (Qwen3-14B-FP8), seeds 1–2 | 4,000 episodes |
| B4 | prompt-wording variants (Qwen3-4B, 32B; G, ET; seeds 1–5) | 20,000 episodes |
| B5 | thinking on (Qwen3-4B, 14B; G, ET; seeds 1–5) | 10,000 episodes |
| B6 | H3 extension (Qwen3-4B, 32B; G, ET; 750 tasks; seeds 1–5) | 15,000 episodes |
| P1 | probe extraction, own trajectories, seed 1 | 9 × 1,000 |
| P2 | common-input replay | 9 × 900 |
| P3 | seed replicate (seed 2) and untrained-network control | 9 × 1,000 each |
| P4 | PR5 counterfactual replays | 9 × 1,000 × 2 |
| P5 | PR6 patching | 9 × 600 source calls × every rule-B dependent × 20 partial replays, + Y3 decodes |
| P6 | replay–serving agreement (log-prob gap, token agreement) | computed during P1, no extra runs |
| X1 | cross-hardware probe check (A100) | 9 × 1,000 trajectories (census) |
| X2 | cross-hardware behavioural check (A100) | 2,000 episodes |
| H | human label audit | 300 pairs × 2 annotators |
| A | frozen analysis scripts (`runner.py` job ANALYSIS: behaviour, probe, PR5, PR6, cross-hardware, label-audit sheet, `report.py` claim table) | about 10,000 probe fits per probe file on the GPUs |

## 14. Hardware, software, budget
- **Primary platform:** CloudRift, one instance type, 2× RTX 5090 (32 GB each).
  - Small models run two at a time, one per GPU.
  - 14B and 32B use both GPUs (vLLM tensor parallel; `device_map="auto"` for probing).
  - Memory fit is verified on the card before the freeze (`tooldag_probe.py fitcheck`; vLLM smoke tests).
- **Reproducibility platform:** NVIDIA A100 80 GB, for §12 only.
- **Software:** `code/requirements.txt` pins vLLM 0.32.0, transformers 5.19.0, torch 2.13.0, huggingface_hub 2.2.0, pandas 3.1.0 and pyarrow 26.0.0 (the versions used together in exploration). The fully resolved environment (`requirements.lock`) is written at setup and committed at the freeze; every session records pip freeze, GPU, driver and model commit hashes.
- **Budget (estimates, to be confirmed by the smoke run):**

  | Item | GPU-h |
  |---|---|
  | B1 | ~25 |
  | B2–B4, B6 | ~12 |
  | B5 thinking on (8,192-token turns, 5 seeds) | ~15 |
  | Precompute (main + extension tasks) | ~3 |
  | P1–P4 (n = 1,000) | ~70 |
  | P5 causal patching (600 units, all dependents, Y3 decodes) | ~100 |
  | Probe analysis fits (repeated CV, permutations) | ~150 |
  | X1–X2 on A100 (census of 1,000) | ~30 |
  | Fit checks and reruns | ~25 |
  | **Total** | **~430 GPU-h, about $560 (within the $1,000 CloudRift grant)** |

  The smoke run replaces these estimates with measured ones (`runner.py budget`). The design is not reduced to fit a budget: there is no pre-registered reduction.

  Plus about 4–6 annotator-hours.

## 15. Order of work
**Pre-freeze (development set only):**
1. Code, all written and tested locally (see the code map below):
   - the instance runner and scheduler, environment records and manifests;
   - the Gemma 4 adapter, server-exact rendering, exact replay, the alternative position;
   - every probe control (lexical features, overlap-matched negatives, strata, permutations, PCA, AUPRC, per-depth);
   - common-input (foreign) replay, PR5 and PR6;
   - the label audit, the cross-hardware checks, the behaviour analysis, the claim report;
   - synthetic validation of every analysis component.
2. **Development pilot (Colab, one A100; `code/pilot/make_pilot_notebook.py`).**
   - **What:** the probe at n = 1,000 for Qwen3-0.6B, 4B and 32B, and PR6 on 100 Qwen3-4B units.
   - **Data:** the Verified exploration trajectories only.
   - **Measures:** the within-trajectory score correlation and the real standard errors (`pilot_summary.json`).
   - **Use:** the confirmatory sizes in §7.1 and §8 are confirmed or raised from these numbers before the freeze. Results are saved in `results/power_analysis/pilot/` (`code/pilot/collect_pilot.py`). Its effect estimates are development data (`EXPLORATION.md`) and may motivate changes before the freeze.
   - **Pilot result (2026-10-28; `results/power_analysis/pilot/README.md`): freeze postponed.**
     - Per-call features and position explain the labels; the relational term adds nothing (D_rel ≈ 0 at all three sizes).
     - The matching test was confounded by position; its criterion is now the gain over per-call + position.
     - The single-token PR6 patch has no measurable effect.
     - ρ is 0.32–0.70.
     - The probe headline (PR2) and the causal test (PR6) need a decision before the freeze: see the options in the pilot README and the chat of 2026-10-28.
3. **Remaining:** setup and the end-to-end smoke run on the instance (`setup_instance.sh`, `test/verify_vm.sh pre`, `runner.py all --split dev --smoke`, `test/verify_vm.sh post`; see `BUILD_REPORT.md`). It covers every block on 3 development tasks, the fit checks with real weights, the replay–serving agreement, and the measured budget (`runner.py budget`).

**Code map (`code/`):**

| File | Role |
|---|---|
| `models.py` | the model registry: HF ids, total parameters, GPUs, exact vLLM arguments |
| `testset.py` | data fetch at pinned revisions; the test-set draw and eligibility |
| `hop_depth.py`, `precompute.py` | code graphs, gold targets, hop labels |
| `loc_agent.py` | the harness (arms, tools, prompts, token-id logging, integrity check) |
| `runner.py` | every block on the instance, GPU scheduling, environment records, manifest, budget |
| `tooldag_probe.py` | replay and extraction, probe analysis (all controls), cross-hardware probe check, fit check |
| `tooldag_causal.py` | PR5 perturbations and analysis; PR6 patching and statistics |
| `label_audit.py` | blinded audit sheets; κ, precision, recall, probe vs human |
| `analysis_behaviour.py` | H1–H3 and every behavioural check; cross-hardware behavioural TOST |
| `report.py` | the claim table across models (Holm families, PR3 summaries) |
| `setup_instance.sh`, `requirements.txt` | instance setup |
| `test/` | render check, replay equivalence, server stand-in, tiny models, synthetic validations, CPU causal test |

**Freeze (after external review):**
1. Commit; record the hash; register on OSF.
2. Draw the test set; precompute.
3. B1–B5; P1–P6; X1–X2; H.
4. Frozen analysis; writing.

## 16. Timeline
- **Late October – mid November:** pre-freeze build and smoke tests; external review; freeze.
- **Mid November – mid December:** test-set draw, precompute, all run blocks, label audit.
- **Mid December – January:** analysis and writing.

## 17. Deviations log
(empty)
