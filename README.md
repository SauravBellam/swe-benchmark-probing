# Swe_Graphs_Prob

A new project: the final, submitted version of Paper 2 (ACL ARR, Interpretability & Analysis track, January 2027). No compute has been spent here yet; every confirmatory run is still to come.

| File | Content |
|---|---|
| `DESIGN.md` | **The authoritative design and methodology**: questions, data (development / test split), models, harness, hypotheses (H1–H3 behaviour; PR1–PR6 probe), statistics, hardware, budget, safeguards, built-in robustness checks and controls, claim criteria (§7), timeline, deviations log. A readable summary for reviewers and advisors is `docs/proposal.pdf`. |
| `EXPLORATION.md` | What the earlier exploration (`../Coding_Graphs/`) established and why it shaped the design. Development evidence only, never findings. |
| `literature.md` | Literature used (Parts C and D of the project literature review, with references). |
| `code/` | Code for the confirmatory runs (below). |

**`code/`**
- `loc_agent.py`: the agent harness (4 arms, path-fixed, end-of-run trace/result integrity check).
- `hop_depth.py`: code graph builder, gold targets, hop labels.
- `precompute.py`, `locagent_speed_patch.py`: graph cache.
- `tooldag_probe.py`: probe pipeline. Subcommands:
  - `extract`: exact generation-time replay;
  - `analyze`: bilinear probe, estimands, matching test, controls;
  - `fitcheck`: GPU memory check;
  - `selftest`.
- `probe2_contexts.py`, `probe_static.py`: secondary static repository-graph probe (appendix).
- `analysis_behaviour.py`: behavioural analysis (H1–H3), carried over from exploration. **Must be adapted** to 9 models, the test set and Holm over 27 before the freeze.
- `test/`: planted-structure synthetic generators for the probe (`synth_tooldag.py`) and the behavioural analysis (`synth_behaviour.py`).

Every script has a `--selftest` / `selftest` mode.

**Status (2026-10-24): design written, not frozen.** Pre-freeze to-do (DESIGN §13):
1. CloudRift behaviour runner (replaces the Colab notebooks).
2. Gemma 4 template adapter for the probe replay.
3. Adapt `analysis_behaviour.py`.
4. Fit checks on the 2× RTX 5090 instance.
5. Probe and behaviour additions listed in DESIGN §13 (lexical controls, common-input replay, stratified scoring, resample ablation, decode-time capture, label-audit sheet, arm N, prompt variants).
6. End-to-end smoke run on development tasks.
7. Freeze commit.
