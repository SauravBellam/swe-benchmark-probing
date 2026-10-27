# Build report: pre-freeze code (2026-10-24)

What was built, why, how each part was checked, and what is still to be checked on the instance. Design decisions are in `DESIGN.md`; this file records the work. **The design is not frozen.**

## 1. Summary

- **Code.** Every component that DESIGN §15 listed as missing is written:
  - the instance runner and scheduler;
  - the Gemma 4 adapter;
  - server-exact replay;
  - every probe control;
  - common-input replay;
  - PR5 and PR6;
  - the label audit;
  - the cross-hardware checks;
  - the behavioural analysis for the final design;
  - the claim report;
  - instance setup.
- **Fewer runs, not more.** No pre-registered reduction remains. The P5 reduction and the §12 budget fallback are removed, and X1 is a census of all 9 models (it was power-sized).
- **Found and fixed during the build.**
  - Four problems in the design or method:
    - the probe statistics gave false positives on null data;
    - Gemma 4 replay was always one token off;
    - Gemma's history is not append-only;
    - the arm-N flag fires on noise when G is near zero.
  - Several code bugs.
  - All are described in §3.
- **Checked locally.** CPU checks on real exploration trajectories and on tiny random-weight copies of all three architectures, plus synthetic validation of every analysis (§4).
- **Not checked locally.** Anything that needs the GPUs or full weights: vLLM serving, fit checks, extraction with real Gemma or 32B weights, the full smoke run (§5).
- **Interrupted runs.** Two late local reruns stopped when the session ended and were not repeated: the claim-report integration test, and the PR5/PR6 CPU test after a naming fix. The VM verification script runs both.

## 2. What was added or changed (`code/`)

| File | Status | What it does |
|---|---|---|
| `models.py` | new | One registry of the 10 checkpoints. It holds HF ids, family, total parameter counts from safetensors metadata (fetched 2026-10-24), GPUs per model, concurrency, and the exact `vllm serve` arguments (hermes or gemma4 parsers, tensor parallel for 14B / 32B-FP8 / Gemma 12B). |
| `testset.py` | new | `fetch` downloads the two SWE-bench parquet files at pinned revisions. `draw` runs the stratified test-set draw: largest-remainder quotas (django 172 … flask 3) and one `random.Random(20261024)` giving a full random order per repository. `finalize` checks eligibility and replaces ineligible tasks with the next candidate (logged). |
| `loc_agent.py` | changed | `--max-tokens` added; thinking-on runs use 8,192, because reasoning tokens count against the cap. |
| `runner.py` | new | Runs every block (B1–B5, P1–P5, X1/X2, analyses) on the instance. It starts and stops vLLM per job, writes environment records, and schedules jobs over the GPUs: one-GPU jobs in parallel; two-GPU jobs exclusive. Dependencies are hard, or soft for the final report. It also writes an md5 manifest, logs per-job timings, and has `budget` (GPU-hour projection from measured timings), `plan` and `selftest`. |
| `tooldag_probe.py` | rewritten (extraction + analysis) | **Replay:**<br>- server-exact rendering;<br>- per-request prompt-size check;<br>- Gemma 4 adapter (multimodal loading, text-decoder location, family tokens);<br>- exact / canonical / foreign replay;<br>- KV-cache rollback to the longest common prefix;<br>- alternative token position;<br>- call texts stored for the lexical controls;<br>- source-aware trajectory keys for the common-input set.<br>**Analysis:**<br>- lexical features and D_lex;<br>- overlap-matched hard negatives by value length;<br>- tool-pair and distance strata;<br>- same-tool matching;<br>- within-trajectory permutation;<br>- PCA-512;<br>- AUPRC;<br>- per-depth and alternative-position results;<br>- PR3 strata;<br>- PR4 power flag;<br>- the published linear [hᵢ; hⱼ] baseline;<br>- repeated grouped CV with the corrected resampled t-test (§3.1).<br>**Other subcommands:**<br>- `xhw`: cross-hardware probe TOST;<br>- `fitcheck` now works for every family. |
| `tooldag_causal.py` | new | **PR5:**<br>- perturbations: a value swap drawn from the task's code graph, and structural emptying of call m's output;<br>- analysis: edge-score change and decoded-graph change, scored by the fold probe that held the task out, plus the "value change < half the structural change" criterion.<br>**PR6:**<br>- patch site: the closing token of tool response m;<br>- treatment plus 5 controls at 3 depths, a depth-0 zero check, and a 3-point dose-response: 20 conditions per (m, j) pair;<br>- outcomes Y1 (call vectors), Y2 (log-probability of the dependent value) and Y3 (greedy call change);<br>- statistics: cluster sign-flip tests, bootstrap CIs, mixed-model dose-response. |
| `label_audit.py` | new | Blinded annotation sheets: 300 pairs, stratified by model and label, with the key kept separate. Scoring: κ (3-way and yes/no), adjudication, rule-B precision and recall, and probe AUROC against human labels. |
| `analysis_behaviour.py` | rewritten | Reads the runner's layout. Covers:<br>- H1 for all 9 models (canonical, strict, exact-id, hop-0-excluded, valid-only);<br>- the arm-N flag with a G floor;<br>- directional H2 plus the GEE omnibus and the Gemma replication;<br>- H3 and the wording check;<br>- thinking on vs off;<br>- the FP8 control;<br>- format failures;<br>- descriptive tables;<br>- `xhw`, the cross-hardware behavioural TOST. |
| `report.py` | new | The claim table across models:<br>- Holm within PR1, within each PR2 component, and within PR6;<br>- PR2 = all components plus the PR5 criterion;<br>- PR3 descriptive (common-input estimates, WLS summary slope, re-weighted strata);<br>- PR4 power flags;<br>- seed sign agreement;<br>- untrained network;<br>- replay–serving agreement;<br>- cross-hardware;<br>- label audit. |
| `setup_instance.sh`, `requirements.txt` | new | Instance setup: environment with pinned versions and a lock file, HF login check, data, repository clones, self-tests, development-set graphs and hop labels. A separate post-freeze part draws the test set, and refuses to run on an uncommitted tree. |
| `test/*` | new | See §4 and §5. `edge_cases.py` and `verify_vm.sh` are the last additions. |

Documents updated: `DESIGN.md` (§2.2, 5, 6.1, 6.4, 7.2, 7.3, 7.5, 7.8, 7.9, 8, 9, 10, 11, 12, 13, 14, 15), `EXPLORATION.md`, `README.md`, `literature.md` (Nadeau & Bengio 2003) (the proposal was later removed from the repository).

## 3. Problems found during the build, and what changed

### 3.1 The probe statistics gave false positives (design change)
- **How it was found.** The synthetic validation was rebuilt with call texts and five planted cases. On pure noise the original inference reported D_rel +0.010 [0.001, 0.019] and D_lex −0.008 [−0.014, −0.002], both "significant".
- **Cause.** The task-cluster bootstrap resampled the out-of-fold scores of probes fitted once. It covers test-set variability but not refitting variability, so intervals for probe-versus-probe differences are too narrow.
- **Change.** Primary inference is now repeated grouped 10-fold CV (10 repetitions) with the corrected resampled t-test (Nadeau & Bengio 2003). The bootstrap is kept as a secondary interval.
- **Result.** Null D_rel +0.004 [−0.005, 0.014], p = 0.39; null D_lex p = 0.11; the relational case is still strongly detected (DESIGN §7.9).

### 3.2 Gemma 4 replay was always one token off (method fix)
- **Symptom.** Every Gemma turn's rendered prompt was 1 token shorter than the size the server logged, so all Gemma trajectories would have failed the replay check.
- **Diagnosis.** Hypotheses tested in turn on real E2B and 12B trajectories:
  - argument format: no effect;
  - doubled BOS: no;
  - thinking flag: no;
  - message content as lists of text parts: exact.
- **Cause.** vLLM hands Gemma's template every string content as a list of text parts.
- **Change.** The replay renders exactly as vLLM does: content parts for Gemma, and tool-call arguments parsed to objects.

### 3.3 The "3 of 44 prompt mismatches" were a bug in the check
A turn with several tool calls logs one step entry per call, so pairing turns with step entries went out of line. The check now pairs per request, and Qwen3-0.6B matches on all 1,473 turns. The same pairing bug was in `extract` and is fixed there.

### 3.4 Gemma 4's history is not append-only (method fix)
- **Behaviour.** A model turn holding text plus a tool call is closed with `<turn|>` while it is the last message. The template drops that token once the next message exists.
- **Change.** The replay accepts a rewrite of at most 3 trailing tokens and recovers the generated part from the longest common prefix. The KV cache is rolled back to its longest common prefix with each request instead of assuming a pure append.

### 3.5 Turns with unparseable calls
When the model writes tool-call markup that vLLM cannot parse, the harness logs no call. Such turns now get no call boundary instead of failing the boundary check (3 Qwen turns in 200 trajectories).

### 3.6 The arm-N flag fires on noise when G ≈ 0 (design change)
In synthetic data, Qwen3-0.6B was flagged with G = 0.019 and N = 0.010. In exploration, 0.6B's real G was about 0.004. The flag now applies only when G ≥ 0.05, and is reported as not applicable below that.

### 3.7 Other fixes
- **PR6 patch site.** For Qwen3 it is `</tool_response>`, not `<|im_end|>`: consecutive tool responses share one `<|im_end|>`, so that token is not specific to one response.
- **PR6 condition names.** Two naming schemes were in use, so the dose-response silently skipped its α = 1 point and the report would not have found the PR6 comparisons. Now one scheme (`struct@.44` …), and the CPU test asserts it.
- **PR5 pairing.** Value and structural rows were paired by list position; they are now paired by unit.
- **Probe analysis.** Each model × probe-stage file is its own scheduled job. In one job it would have serialised about 45 GPU-hours onto one GPU.
- **Scheduler.** A job needing more GPUs than are visible would wait forever; it now fails at once.
- **Degenerate data.** The bootstrap with no valid resamples, and the PR3 slope with identical sizes, now return NaN or "no slope" instead of crashing.
- **Test-set dry run.** A local dry run of the draw only checked the quotas. Its candidate list was deleted, so no test task was looked at.

## 4. What was verified locally, and how

Python 3.13; transformers 5.19.0, torch 2.13.0 on a CPU-only Mac.

| Check | How | Result |
|---|---|---|
| Server-exact rendering | `test/render_check.py` on exploration trajectories (tokenizer only): every turn's generation prompt size vs the logged `prompt_tokens`, prefix consistency, one boundary per logged call | Qwen3-0.6B: 1,473 / 1,473 prompts, 1,473 / 1,473 boundaries. Gemma 4 E2B: 2,222 / 2,222 prompts (1,449 / 1,449 boundaries in 200 trajectories). Gemma 4 12B: 6,353 / 6,353 prompts (4,050 / 4,050 boundaries) |
| Cache replay = fresh forward passes | `test/tiny_models.py` builds random-weight copies of the real architectures (Qwen3; Gemma 4 E2B with per-layer inputs and KV sharing; Gemma 4 12B, a different class) with the real tokenizers and 8-token sliding windows. `test/replay_equivalence.py` extracts real trajectories with and without the shared cache | Maximum relative difference: Qwen3 2.1e-4, E2B 1.4e-4, 12B 2.9e-4 (float16 storage). Prompts matched on every turn. Both capture positions filled |
| Harness → exact replay | `test/hf_server_sim.py`: real Qwen3-0.6B weights serve the real harness through a Hugging Face stand-in for vLLM, which returns token ids and log-probs and omits the stop token. Then `extract` | Exact mode, 6 / 6 prompt sizes, token agreement 1.000 over 128 generated tokens, mean log-probability gap 3e-6. Arm N ran as specified (one turn, submit only) |
| Probe analysis | `test/synth_tooldag.py --check`: 5 planted cases, 10 CV repetitions | Passed; table in DESIGN §7.9. Only the relational case meets every PR2 criterion. The overlap case is caught by D_lex and the overlap-matched AUROC (0.504) |
| Behavioural analysis | `test/synth_behaviour.py --check`: planted effects in every block, plus A100 copies | Passed: H1; H2 primary +0.19 (lower bound 0.152); Gemma replication; H3 under all prompts; arm-N flag on E2B only; thinking dependence for 14B only; FP8 null; cross-hardware TOST passes for the copy and fails for the +0.10 shift |
| PR5 / PR6 end to end | `test/causal_cpu.py`: real Qwen3-0.6B, 12 real trajectories: P1 → perturbations → re-extraction → PR5; PR6 patching → statistics | Ran through: 3 source calls, 4 (m, j) pairs, every condition; depth-0 zero check exactly 0.0. The PR5 pairing change was re-run on these outputs. **The rerun after the naming fix was interrupted** |
| Self-tests | `test/run_selftests.sh`: compile plus 7 self-tests | All passed |
| Scheduler | `runner.py selftest`, `runner.py plan` | Dependency failure propagation, soft dependencies, GPU exclusivity: passed. The smoke plan lists every block for 9 models |
| Claim report | `test/report_integration.py` | **Written; the run was interrupted, not completed** |
| Edge cases | `test/edge_cases.py` (30 test functions) | **Written, not run locally, at your request**; runs on the VM |

## 5. Still to be verified on the instance

`code/test/verify_vm.sh WORK pre`, after setup, runs:
- self-tests and edge cases;
- both synthetic validations;
- the claim-report integration test;
- the tiny-model builds;
- the harness → exact-replay test with real weights.

`code/test/verify_vm.sh WORK post`, after `runner.py all --split dev --smoke`, runs:
- the render check and the cache-vs-fresh equivalence on the smoke run's own trajectories, which carry logged token ids;
- the replay–serving agreement per model;
- the PR5 / PR6 outputs (zero check, depths, dose-response);
- the fit-check verdicts;
- failed jobs;
- `runner.py budget`.

Specific risks the smoke run settles:
- vLLM 0.32.0 on the RTX 5090;
- Hugging Face loading of Qwen3-32B-FP8 for extraction;
- whether 14B / 12B / 32B fit on two GPUs at 24k tokens;
- the Gemma tool-response closing token in real generations;
- whether vLLM returns the stop token in the logged ids (handled either way);
- the measured budget.

## 6. Edge cases covered by `test/edge_cases.py`

- **Replay:**
  - argument forms (string, empty, invalid, None, object), content parts, no mutation of inputs;
  - duplicate, scripted and error steps;
  - Qwen3's single think block;
  - Gemma's history rewrite, both accepted and rejected;
  - exact / canonical / foreign modes with a stop token missing or present;
  - prompt mismatches;
  - cache rollback bounds;
  - alternative-position skipping;
  - family detection and source keys.
- **Labels:**
  - unanswered calls, nudges and multi-call turns, aligned between `calls_of` and `call_sites`;
  - short values, nested and invalid JSON;
  - values copied from the issue;
  - token boundaries;
  - transitive edges;
  - empty texts.
- **Statistics:**
  - matching AUC with drawn copies, same-tool filtering and no negatives;
  - the corrected t-test with fewer than 2 values, zero variance and NaN folds, and that it widens the naive interval;
  - degenerate bootstraps and strata;
  - permutation cell preservation;
  - fold partitions when there are more folds than tasks.
- **PR5 / PR6:**
  - bounded replacement;
  - an empty swap pool;
  - a missing path argument;
  - unknown tools;
  - value spans;
  - sign-flip extremes.
- **Behaviour:**
  - canonical repair (line numbers, `::`, argument lists, unique and ambiguous short names, unknown files);
  - the top-10 rule and file-only entries;
  - no submission, step cap, context overflow;
  - run-name round trip through the loader;
  - small bootstraps and Holm.
- **Infrastructure:**
  - quota ties and draw order;
  - κ extremes;
  - a job needing too many GPUs, zero-GPU jobs;
  - registry arguments;
  - malformed logprobs;
  - zero-variance slope.

## 7. Cleanup after an over-engineering audit (2026-10-25)

- **Deleted:**
  - `probe_static.py`, `probe2_contexts.py`: the exploration static probe, which nothing called; it is dropped from the DESIGN appendix;
  - `locagent_speed_patch.py`: it patched a package this repo does not install;
  - the potion and sentence-transformers embedders, together with their dependencies (`model2vec`, `sentence-transformers`).
- **Replaced with library code:**
  - Holm correction: statsmodels `multipletests`;
  - Cohen's κ: scikit-learn `cohen_kappa_score`, with the one-category case kept as κ = 1;
  - file md5: `hashlib.file_digest`;
  - `innermost`: imported from `hop_depth`;
  - a single sign-flip test, shared by `analysis_behaviour.boot` and PR6.
- **Probe:** the PCA dimension is a parameter, not a module global.
- **Kept:**
  - `jinja2`: transformers needs it for chat templates;
  - the hand-written WLS slope: `numpy.polyfit` does not return the standard error the PR3 summary uses;
  - the `models.py` accessors: switching to attribute access would touch about 15 call sites without simplifying any of them.
- **Effect on results:** these swaps change no reported number, because nothing has been run on the test set. The edge-case tests pin the exact values (Holm, κ, sign flip), and `verify_vm.sh pre` runs them.

## 8. No greedy runs; sizes from the power analysis (2026-10-26)

- **No greedy runs.** Batched greedy decoding is not reproducible: 27 of 485 tasks differed between two greedy runs in exploration. Every block is sampled at T = 0.7 with fixed seeds:
  - B1: seeds 1–5 (the fifth seed replaces greedy);
  - B2 and B3: seeds 1–2;
  - B4 (wording): seeds 1–5, matching H3;
  - B5 (thinking): seeds 1–5.
- **Replay–serving criterion.** It is the log-probability gap only (≤ 0.05 nats). Token agreement is descriptive, because replayed tokens are sampled, not argmax.
- **Power analysis.** `code/power_analysis.py` on SC1–SC8; results in `results/power_analysis/exploration_based.md` and `.json`. It led to:
  - an H3 extension block (B6): 750 extra test tasks for Qwen3-4B and 32B (`testset.py` continues each repository's order; `setup_instance.sh test` builds their graphs and hop labels);
  - probe samples of 1,000 trajectories per model, with a common-input set of 100 per model;
  - 600 PR6 units per model.
- **Budget:** about 430 GPU-hours, roughly $560.
- **Tests updated:**
  - `synth_behaviour.py`: seeds 1–5, B4 on seeds, B6 extension pooled into H3;
  - `edge_cases.py`: a no-greedy check and a run-name round trip on seeds;
  - `testset.py` selftest: the extension quotas.
- **Not run locally**; `verify_vm.sh pre` runs them.
