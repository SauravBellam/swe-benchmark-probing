# What exploration established (development evidence, not findings)

All of this was produced in an earlier, separate exploration (rounds v1, v2, roadmap, SC1–SC7), mostly on the 500 SWE-bench Verified tasks, which are now the development set. These numbers justified design choices in `DESIGN.md`. **None may be reported as a result of the paper.** In the paper they appear only as development, labelled as such.

The scale-curve part of that exploration (SC1–SC8, §2 and §3 below) is summarised in `results/development/` and in the manuscript's development appendix, labelled exploratory (DESIGN §17, 2026-12-10).

Provenance (kept outside this repository):
- the exploration's methods, files and harness bug history;
- its recomputation plan and results;
- its methodology audit summaries.

## 1. Harness and scoring problems found and fixed
- **Path bug.** `list_dir('.')`, `read_file('./x')` and `grep path_prefix='.'` returned empty results. Fixed in `loc_agent.py`; every result before the fix is excluded or rerun (v2 README §1, §4).
- **Strict id scoring confound.** Arms whose tools print exact entity ids score higher under exact-id matching. Shares of submitted entries that are not valid ids (Qwen3-8B): G 45.8%, E 26.6%, T 12.8%, ET 12.6%. Canonical repair roughly halved the T − G gap, e.g. 8B 0.107 → 0.060. Hence canonical scoring is primary.
- **Trace loss.** A network-mounted traces file stopped accepting writes mid-run in 5 of 30 Colab runs, silently. Hence the integrity check.
- **Static probe flaws (v1).**
  - The direct-call signal was mostly lexical: 7,908 of 7,918 positives have the callee's name in the caller.
  - 22% of two-hop positives had an intermediate that was not causally visible.
  - The layer was chosen on test folds.
  - The bootstrap code was not archived.
  - The in-conversation probe's "stated" flag was built by substring matching and is invalid.

## 2. Behavioural scale curve (Verified, one greedy run per size; exploratory)
Strict function Acc@10, Qwen3 hybrid, no-think, 485 tasks:

| Size | G | E | T | ET | ET − G |
|---|---|---|---|---|---|
| 0.6B | 0.004 | 0.072 | 0.066 | 0.039 | +0.035 |
| 1.7B | 0.016 | 0.175 | 0.132 | 0.208 | +0.192 |
| 4B | 0.101 | 0.264 | 0.260 | 0.309 | +0.208 |
| 8B | 0.167 | 0.303 | 0.274 | 0.332 | +0.165 |
| 14B | 0.332 | 0.454 | 0.404 | 0.454 | +0.122 |
| 32B (FP8) | 0.320 | 0.357 | 0.340 | 0.359 | +0.039 |

This motivated H2 (the gain depends on size) and H3 (4B-ET vs 32B-G, here 0.309 vs 0.320). SC1–SC7 then repeated this with greedy + 4 seeds on Verified (Colab A100); those runs are also development data.

**Graph expansions are rarely chained** (`results/exploration/chaining/`). In the greedy T and ET runs on all 500 Verified tasks, an episode contains a `graph_neighbors` call on a node returned by the previous `graph_neighbors` call in 11.2% of Qwen3-4B-Instruct-2507 episodes, 12.5% of Qwen3-8B episodes and 0.7% of Qwen3-32B episodes (1,000 episodes each); 41% of Qwen3-8B's later calls re-expand the entity it just expanded. The graph tool is used as a lookup, not as a walk.

## 3. Power analysis (why 4 seeds and 500 tasks)
- Noise decomposition after Wang (2025), from paired T = 0.7 seed runs: 70–90% of the variance of a per-task arm difference is run-to-run noise. Averaging over seeds therefore pays off.
- Minimum detectable effect (80% power, two-sided α = 0.05) on 485 tasks, from 1 to 5 runs per arm: about 0.056 → 0.033 (Gemma E4B, T − G) and 0.082 → 0.055 (Qwen3-8B, T − G, from 156 tasks).
- Expected tool gains are about 0.10–0.20 at 1.7B–14B and about 0.04 at 32B. Hence greedy + 4 seeds, giving an MDE of about 0.035.
- A subset of 76 tasks cannot support a tight claim at any affordable run count. Hence hop distance is descriptive only.
- Greedy is not deterministic on vLLM: two greedy runs of Qwen3-8B arm T disagreed on 27 of 485 tasks.

Scripts: the exploration's `power_analysis.py` and `run_variability.py`.

The confirmatory design's power analysis (5 seeds, 500 + 750 tasks, 1,000 probe trajectories, 600 PR6 units) is in `results/power_analysis/exploration_based.md`, recomputed from SC1–SC8 with `code/power_analysis.py`.

## 4. Probe pipeline checks
- **Replay exactness.** Per-turn generation-time views with a KV-cache rollback: 33/33 replayed prompts equal the harness's logged sizes (4 real 0.6B trajectories, CPU). Nudged episodes render consistently (25/25).
- **Replay bug found in review.** The exploration turn construction prepended the generation-prompt tail to a history render that already contained it, so every replayed turn had two think blocks. Only the 4 local 0.6B test trajectories were ever extracted with it, and none of them were used for any reported number. Fixed in `code/tooldag_probe.py` with a regression check (204 turns, all with exactly one think block). On 3 further Verified trajectories without logged ids, canonical replay reached token agreement of 0.93–0.97. Hence the harness now logs generated token ids for exact replay.
- **Prompt-size check fixed.** The 3 of 44 "mismatches" in that run came from the check, not the replay: a turn with several tool calls logs one step entry per call, so pairing turns with step entries went out of line. Paired per request, Qwen3-0.6B matches on all 1,473 turns checked.
- **Gemma 4 rendering.** Every Gemma turn was one token short until the replay rendered messages as vLLM does: tool-call arguments as objects and, for Gemma 4, string contents as lists of text parts. Then E2B matches on 2,222 / 2,222 turns and 12B on 6,353 / 6,353. Gemma 4's template also drops a turn-closing token from history once a further message exists (a model turn with text and a tool call), so the replay rolls its cache back to the longest common prefix instead of assuming a pure append.
- **Dependency base rates** (fraction of call pairs that are edges, Verified seed-1 trajectories):

  | | 0.6B | 1.7B | 4B | 8B | 14B | 32B |
  |---|---|---|---|---|---|---|
  | typed rule B | 0.10 | 0.17 | 0.08 | 0.18 | 0.21 | 0.23 |
  | literal rule A | 0.82 | 0.50 | 0.30 | 0.55 | 0.64 | 0.80 |

  Transitive-only edges: 16 / 733 / 595 / 2,340 / 1,020 / 405. Hence rule B is primary, and the 0.6B multi-hop test carries a power warning.
- **Probe form.** A linear probe on [hᵢ; hⱼ] cannot compute a pairwise match: on a planted relational signal, linear 0.49 vs MLP 0.64. Hence the bilinear probe.
- **Bilinear fit.** A joint Adam fit let the bilinear term fit noise: AUROC 0.87 → 0.65 on node-only data. Hence the two-stage fit.
- **Validation on planted synthetic structure** (`code/test/synth_tooldag.py`, 160 trajectories):

  | Planted | D_rel [95% CI] | Matching AUC [95% CI] |
  |---|---|---|
  | relational | +0.241 [0.212, 0.276] | 0.732 [0.672, 0.799] |
  | node-only | +0.022 [0.013, 0.030] | 0.492 [0.435, 0.547] |
  | null | +0.001 [−0.004, 0.007] | 0.500 [0.444, 0.551] |

  D_rel picks up a little from node-level conjunctions; the matching test does not. Hence the matching test decides the relational claim.
- **Memory fit** (computed from model configs, 24k-token replay, `logits_to_keep=1`):
  - one RTX 5090 fits 0.6B–8B in BF16;
  - 14B BF16 needs about 36 GB, and 32B FP8 about 42 GB.

  Hence 2× RTX 5090. To be verified on the card.

## 5. Literature-driven decisions
See `literature.md`, especially Part D:
- run-to-run variance and noise decomposition (Wang; Ariño de la Rubia & Pafka);
- paired / clustered statistics (Miller; Dror & Reichart);
- equivalence testing (Knopov & Shvai);
- precision and hardware sensitivity (Du et al., TMLR);
- tool-call probing (Sun & Kazakov, preprint);
- relational vs categorical readout (Melo et al.);
- layer depth moving with scale (Manek);
- model counts in probing studies, typically 2–4 and up to 11.

## 6. Development pilot (2026-10-27/28; `results/power_analysis/pilot/`)

Probe at n = 1,000 trajectories on Verified (canonical replay), for Qwen3-0.6B, 4B and 32B; PR6 on 98 Qwen3-4B units.

- **Per-call features carry the signal.** Per-call + position AUROC 0.79 / 0.93 / 0.94; D_rel +0.0035 / +0.0004 / −0.0001; D_lex about 0.
- **Matching test.** The full probe and the per-call + position probe give the same matching AUC (position confound).
- **Permutation control.** Within-trajectory permutation AUROC is 0.77 / 0.91 / 0.93, so selectivity is only 0.01–0.02.
- **PR6 (closing-token patch).** No effect on Y2 (0.0004 nats) or Y3 (0 of 98 calls changed); depth-0 zero check exactly 0.
- **Score correlation.** ρ is 0.51 / 0.70 / 0.32.
- **Replay.** Prompt sizes matched on every turn; canonical token agreement 0.95 / 0.98 / 0.99.

Development evidence only, never findings. It led to postponing the freeze and redesigning the probe headline.
