# Swe_Graphs_Prob

A new project: the final, submitted version of Paper 2. No compute has been spent here yet; every confirmatory run is still to come.

**Two papers share this repository and its code:**
- **Paper A (behaviour; FROZEN 2026-10-28).** How much structural tools help small coding agents, across model size. Design: `DESIGN.md`; freeze record: `FREEZE.md`.
- **Paper B (representation; in development).** How a coding agent represents its tools internally, with a causal test. Draft design: `DESIGN_PAPER_B.md`. It reuses Paper A's test-set trajectories and gets its own pilot and freeze. **It is done after Paper A's confirmatory run is complete**, stays in this repository, and is combined with Paper A into one manuscript.

| File | Content |
|---|---|
| `DESIGN.md` | **Paper A's frozen design and methodology**: question, data (development / test split, H3 extension), models, harness, hypotheses H1–H3, built-in checks, statistics, claim criteria (§9), cross-hardware check, run blocks, budget, deviations log (§17). |
| `EXPLORATION.md` | What the earlier exploration (`../Coding_Graphs/`) established and why it shaped the design. Development evidence only, never findings. |
| `FAILURE_CODEBOOK.md` | Paper A S4: the failure categories (automatic) and the hand-coding scheme, fixed before any test result. |
| `results/paperA/REPORTING_CAVEATS.md` | Caveats the paper must report from the B1–B7 confirmatory run (memorisation flag, format validity, hop-0, Gemma 12B submission rate, H3 prompt dependence, thinking mode, placebo harm, missing cross-hardware check). Not part of the registered design. |
| `results/power_analysis/` | Power analysis behind the sample sizes; the development pilot's measured power goes in `pilot/` (5 seeds, 500 + 750 tasks, 1,000 probe trajectories, 600 PR6 units). |
| `literature.md` | Literature used (Parts C and D of the project literature review, with references). |
| `code/` | Code for the confirmatory runs (below). |

**`code/`** (map and roles in DESIGN §15). Every script has a `selftest`; the `test/` directory holds the checks that were run before the freeze:
- `test/render_check.py`: rendered prompt sizes equal the logged ones; boundaries per turn (real trajectories, tokenizer only);
- `test/replay_equivalence.py` + `test/tiny_models.py`: cached replay = fresh forward passes for Qwen3, Gemma 4 E2B and Gemma 4 12B architectures;
- `test/hf_server_sim.py`: harness → exact replay end to end with a Hugging Face stand-in for vLLM;
- `test/synth_tooldag.py`, `test/synth_behaviour.py`: planted-structure validation of every analysis component;
- `test/causal_cpu.py`: PR5 and PR6 end to end with a real model on CPU;
- `test/edge_cases.py`: 30 edge-case tests across every component (CPU, seconds);
- `test/verify_vm.sh WORK pre|post`: every verification in order on the instance, before and after the smoke run.

What was built and how it was checked: `BUILD_REPORT.md`.

**Running on the instance** (CloudRift, one RTX PRO 6000 96 GB; Ubuntu with an NVIDIA driver and git). Disk: at least 300 GB. The 10 checkpoints take about 160 GB (set `HF_HOME` to the large disk), the 12 repositories about 5 GB, the environment about 15 GB, and outputs the rest.
```bash
git clone https://github.com/SauravBellam/swe-benchmark-probing.git && cd swe-benchmark-probing
hf auth login                                   # Gemma 4 checkpoints are gated
bash code/setup_instance.sh ~/work               # environment, data, repositories, dev graphs and hop labels, selftests
source ~/work/.venv/bin/activate
bash code/test/verify_vm.sh ~/work pre                       # CPU verifications
python code/runner.py all --work ~/work --split dev --smoke --gpus 0 --only B1,B2,B3,B4,B5,B6,B7,A   # smoke run / fit check: every model served on the card, 3 development tasks
bash code/test/verify_vm.sh ~/work post                      # checks on the smoke run's outputs
python code/runner.py budget --work ~/work                    # measured GPU-hour projection of the full study
```
**Paper B pilot (tool-output probe and its causal test; not part of Paper A):** after `verify_vm.sh ~/work pre`, run `bash code/pilot/pilot_h6.sh ~/work` (in tmux; default models Qwen3-0.6B, 4B, 32B-FP8 and Gemma 4 E4B, 150 H6 units each; `UNITS=` and a model list override). It writes `results/power_analysis/pilot_h6/summary.md` in this checkout; commit and push that folder.

Outputs: `~/work/logs/jobs.jsonl` (each job: ok / error / seconds), `~/work/analysis/` (every analysis, `report.json`), `~/work/logs/budget.json`, `~/work/logs/MANIFEST.md5`. After the freeze only: `bash code/setup_instance.sh ~/work test`, then `python code/runner.py all --work ~/work --split test --gpus 0 --only B1,B2,B3,B4,B5,B6,B7,A` (Paper A: behaviour and the placebo arm; Paper B's probe stages and their analysis key `AB` run only after Paper B's freeze).

Cross-hardware part (§12) on the A100: set up the same way (`setup_instance.sh ~/work`, then `setup_instance.sh ~/work test` at the same commit), then `python code/runner.py all --work ~/work --split test --platform a100 --gpus 0 --only X2`. Copy its `results/` into the RTX PRO 6000 work directory as `results_a100/` and rerun `--only A` there for the cross-hardware analysis and the final report.

**Status (2026-10-31): Paper A frozen (v3, `FREEZE.md`).** Next: verify, smoke run, test-set draw, confirmatory runs. Paper B (`DESIGN_PAPER_B.md`) is in development.
