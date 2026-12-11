# Design and code review (2026-10-24)

Scope: `DESIGN.md`, `docs/proposal.tex`, `EXPLORATION.md`, `literature.md` and everything under `code/`, read as an ACL ARR (Interpretability & Analysis) reviewer would, before the freeze. Findings are ordered by how likely they are to sink the paper. Each confirmed item says how it was verified.

What was run here: every `--selftest` / `selftest` (all pass); the Qwen3 chat template from the Hub rendered on a harness-style trajectory; `code/test/synth_behaviour.py` followed by `code/analysis_behaviour.py` (runs end to end, recovers the planted effects, the GEE Wald test works); the HF ids of all nine models. Not run here: `tooldag_probe.py analyze` on the planted-structure data (the network policy blocks a CPU torch build), so the probe fitting path beyond its selftest is reviewed by reading only.

---

## A. Confirmed errors (fix before the freeze)

### A1. The probe replay feeds every generated turn with a duplicated empty think block
`code/tooldag_probe.py:89-101` (`views`). The tail is built as `G_k[len(H_k):] + H_{k+1}[len(H_k)+hdr:]`, on the assumption (docstring, and DESIGN §7.2) that the history render drops the empty think block. That is true for a *non-final* assistant message, but `H_{k+1} = render(msgs[:k+1])` renders the assistant turn k as the **last** message, and the Qwen3 template keeps `<think>\n\n</think>\n\n` for the last assistant message after the last user query (`loop.last` branch). Rendered with the current `Qwen/Qwen3-0.6B` template:

```
G_k tail             : '<|im_start|>assistant\n<think>\n\n</think>\n\n'
H_k+1 turn as history: '<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>…</tool_call><|im_end|>\n'
tail the code feeds  : '<|im_start|>assistant\n<think>\n\n</think>\n\n<think>\n\n</think>\n\n<tool_call>…'
```

Every assistant turn in the branch carries two think blocks. None of the existing checks can see it: the prompt-length check compares `len(G_k)` (correct), the prefix assertions hold, and the boundary count only counts `</tool_call>` tokens. So every residual captured in exploration came from a context that differs from generation time a few tokens before the capture position, and the "exact replay" claim is false as coded.

Fix: `tail = H_{k+1}[len(H_k):]` and assert `tail` starts with `G_k[len(H_k):]`; decode the tail in the selftest and assert exactly one `<think>` per turn. (Same correction in DESIGN §7.2, which currently prescribes the buggy construction: "minus H_k and its role header".)

### A2. The causal test (PR6) is a no-op as specified
DESIGN §8 patches "the residual at m's boundary token" with the donor from "the same trajectory replayed with output_m structurally perturbed". The boundary token (§7.3) is the token after `</tool_call>` of call m, i.e. `<|im_end|>` **before** the tool response. With causal attention, the residual there cannot depend on output_m, so `h_donor == h` exactly, `h_donor − h = 0`, and with it: the treatment, the norm-matched random direction (norm 0), the value-swap donor, condition 6 and the whole dose-response. Every τ would be identically 0 and the paper would report "no causal use" as an artefact. The alternative position (last argument token) is also upstream of output_m. PR5 is unaffected (h_j does change).

Fix: patch a position that has read output_m and precedes call j, e.g. the last token of tool response m (the `<|im_end|>` closing its `<tool_response>` block) or the boundary of call m+1, with the donor from the perturbed replay at that position; or patch the span of output_m's token positions. Re-derive the controls for that position.

### A3. "BCa" in the design, percentile bootstrap in the code
DESIGN §6.3, §10 and the proposal promise BCa intervals with 2,000 resamples. `code/analysis_behaviour.py:86-93` (`boot`) and `code/tooldag_probe.py:309-317` (`cluster_boot`) compute plain percentile intervals, and `boot` uses 10,000 resamples for both the CI and the flips. Either implement BCa (e.g. `scipy.stats.bootstrap(method="BCa")` on the per-task vector) or change the text. Pre-registration loses credibility when the frozen code contradicts the frozen design.

### A4. The training-cutoff split is empty
DESIGN §2.2 promises results "split at each model family's documented training-data cutoff". SWE-bench instances are pull requests from 2012–2023 and all nine models were released in 2025–26, so every task is before every cutoff. Keep arm N; replace the split with a hop0-excluded (issue names the target) sensitivity.

### A5. The replay is canonical, not exact, even after A1
The harness re-serialises tool-call arguments (`code/loc_agent.py:391`, and vLLM's hermes parser already does `json.dumps`), so the replayed turn is the template's canonical rendering of the call, not the tokens the model generated (whitespace, key order, escaping). The prompt-length check cannot detect this because vLLM builds the next prompt from the same canonical history. Either log the raw completion token ids (vLLM `return_token_ids` / logprobs) and teacher-force those, or call it a canonical replay in the paper and add a teacher-forced token-agreement check against the greedy runs' logged tokens.

### A6. The live-generation check (§7.2) cannot fail for the reasons that matter
Re-generating with HF hooks and replaying "the same token sequence" compares the same forward pass with itself; it is blind to A1, A5 and to vLLM-vs-HF numerics. A token/log-prob agreement check against the vLLM logs is the check that would actually say something. Note also that during live decoding no forward pass ever processes the token after `</tool_call>` (it is EOS); that state exists only at the next prefill.

### A7. Design/code mismatches that a reviewer with the repo will find
- DESIGN §7.2: "inconsistent turns are dropped and counted"; code: `assert` at `tooldag_probe.py:98` kills the extraction.
- DESIGN §10 "monotone-trend tests" vs §7.7 "WLS slope on log(parameters)" for the same PR3 statistic.
- DESIGN §9 "D_pos CI > 0 after Holm": Holm needs p-values; the bootstrap gives a CI. Specify the p (sign-flip, or 2·min(F(0), 1−F(0)) from the bootstrap).
- `analysis_behaviour.py` tests H1 over Qwen only (DESIGN: 27 tests incl. Gemma); README already lists this as to-do.
- Proposal says ~94 GPU-h / $120; DESIGN says ~98 / $125.
- DESIGN §4.2 omits the 256-token truncation of definition text in the embedder (`loc_agent.py:242`), so "first 40 lines" is not what is embedded.
- Parameter counts for the log-size trend mix conventions (`analysis_behaviour.py:55-58`: 0.6/1.7/4.0 nominal, 8.2/14.8/32.8 total; Hub totals are 0.75/2.0/4.0 B). Pick one convention.
- Code default model is `Qwen/Qwen3-4B-Instruct-2507` (non-hybrid, no think block); DESIGN uses the hybrid checkpoints. The replay logic depends on which; pin it.

---

## B. Design issues most likely to draw a reject or a weak score

### B1. Two papers in eight pages
A pre-specified 9-model behavioural scale study (H1–H3, four built-in checks, five secondary metrics) plus a probing method (PR1–PR6, eight control families, a human audit, synthetic validation) plus a cross-hardware equivalence study. ARR reviewers reliably score this as "unfocused, neither half fully developed". Recommend: the relational probe and its controls are the headline (that is the novel method), the behavioural result is the motivation for Q3, and §12 goes to the appendix in one paragraph.

### B2. Novelty against Sun & Kazakov (arXiv 2605.25310)
They already decode the tool-call DAG with Hewitt–Liang and positional controls, counterfactuals and patching. The paper's distinct claims are (i) the signal may be string overlap, (ii) per-call vs pairwise, (iii) small scale, (iv) behavioural causal outcome. Make (i)–(ii) the framing and run their exact linear probe as a baseline in the same pipeline, so the comparison is direct.

### B3. H2 is nearly unfalsifiable as written
A 5-df omnibus Wald test of arm×size with 500 tasks × 4 seeds rejects for any heterogeneity. The claim the paper wants is directional (gain at 1.7–4B exceeds gain at 32B). Pre-specify that contrast as primary and keep the omnibus as a gate.

### B4. Thinking off for hybrid Qwen3
Reviewers will ask whether tool gains survive thinking mode, especially for the "small model + tools ≈ big model" claim. The optional 100-task check (§6.4) will be read as dodging it. Either make a thinking-on run non-optional for two sizes and arm ET/G, or use the non-hybrid 2507 Instruct checkpoints consistently.

### B5. Test-set quality
The non-Verified SWE-bench split is the part Verified removed; SWE-bench+ documents issue texts that leak the fix and weak tests. For localisation only the leak matters (hop0). Add a hop0-excluded H1 as a listed sensitivity next to arm N, and state the per-repository breakdown is descriptive.

### B6. The nesting match rule is lenient in a direction reviewers will probe
`loc_agent.py:451-452` / `analysis_behaviour.py:45`: submitting a class matches every gold method inside it and submitting a method matches a gold class. Ten large classes can match all gold methods. Arms whose tools print class ids (find_entity, graph_neighbors) benefit. Report an exact-id variant beside canonical and strict.

### B7. PR3 has six points
A slope over six Qwen3 sizes with a task-cluster bootstrap CI: the CI does not contain between-model variance, and model identity is confounded with size. State PR3 as descriptive with all points shown; do not attach a claim criterion to the slope CI.

### B8. Credibility of the advance specification
A git commit in a private repo is not an independently verifiable timestamp. Use an external timestamp for the frozen DESIGN and claim table, and fix A3/A7 first, since reviewers who open the code will compare.

### B9. Compute for P5 is under-sized
§13: 9 × 150 × 6 conditions × 5 α × 3 depths ≈ 120k teacher-forced partial replays plus a decoding run per Y3. At 32B this is tens of GPU-hours on its own; §14 budgets 37 GPU-h for all of P1–P6. If the smoke run forces cuts after the freeze, the causal claim is what goes. Size it now (cache the prefix up to m; α only for the structural donor).

### B10. Items that are unspecified but load-bearing
- Arm N: how free text is parsed into a ranked list (it is the memorisation check).
- Gemma 4: the Hub lists all three as `AutoModelForMultimodalLM`; the 12B is architecture `gemma4_unified`, E2B/E4B are `gemma4`. The extractor's `model.model.embed_tokens` / `model.model.layers` (`tooldag_probe.py:138-139`) and `fitcheck` will not apply; the "second family" is itself two architectures.
- Human audit: whether the annotators are the authors (the Responsible NLP checklist asks).
- Prompt paraphrases: write and commit them before the freeze (§4.4 says so; they are not in the repo).

---

## C. Smaller code and robustness issues
- `code/test/synth_behaviour.py:20` uses `hash(t)` for the bucket, which is randomised per process (`PYTHONHASHSEED`); three runs gave three different bucket columns. Use a stable hash.
- `tooldag_probe.py:166-171`: `X.append` happens before `vecs = vecs[:len(calls)]`, but `pair_data` offsets rows by `len(keep)`. If a call ever lacks an output, every later trajectory's rows misalign silently. Append after truncation or assert equality.
- `tooldag_probe.py:349-351`: the scaffold baseline is sklearn logistic regression with C=0.01 on unstandardised position features next to one-hots, so it is a handicapped baseline; use the same Adam probe or standardise.
- `tooldag_probe.py:194-206`: under the cluster bootstrap, a task drawn twice merges into one `(t, i)` group and its weight quadruples rather than doubles. Key groups by resample index.
- Pooled out-of-fold AUROC across folds with different probes mixes calibrations; also report the per-fold mean.
- `loc_agent.py:123-136`: model-supplied regexes have no timeout; one catastrophic pattern over django stalls a worker for the run. Guard with a timeout or a bounded regex engine.
- `loc_agent.py:88-91`: `resolve` matches by `endswith` without a boundary (`run` resolves to `…overrun` if unique).
- `analysis_behaviour.py:34-42`: repair does no path normalisation (`./x.py`, `/x.py`), which the tools do accept; this residual format effect falls on arm G.
- §5.2 wording: seeded sampling under batched serving is also not reproducible; seeds reduce but do not remove run-to-run variation.
- §12.3 "no multiplicity correction" is the lenient direction for equivalence claims; say it is a secondary check.
- H3's 5-point margin is motivated from strict-metric pilot numbers (0.309 vs 0.320) but tested on canonical, where the 32B-G baseline rises more than 4B-ET.

## D. What is in good shape
The matching test, the lexical and overlap-matched controls, canonical scoring with the format-confound analysis, the integrity rule, the per-task paired statistics and the explicit claim table are all stronger than the typical submission in this track. The synthetic validation design is right; it should be re-run at realistic width (d ≈ 1024–5120, 300 trajectories, PCA-512) because the per-call-only planted case already gives D_rel > 0 at d = 64.
