# How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization

Code, frozen design, results and table scripts for the paper above. Licence: MIT (`LICENSE`).

**Status.** The pre-registered study is complete: blocks B1–B7 and the claim analysis A (H1–H4), plus amendment 1 (B8 post-release tasks, B8N, B9 shell harness, secondary analyses S1–S3), all on one NVIDIA RTX PRO 6000. The explanatory Part 2 (block M, activation patching; `PART2.md`, not pre-registered) ran on an AMD MI350X. The revision analyses (file Acc@5, ET − E, cross-vendor comparison, fixed head ablation, Gemma 12B 60-step run, repair check) are in `results/paperA/revision/`. Not carried out: S4 Tier-2 hand coding and the cross-hardware check X2 (both logged in DESIGN §17). A third-family replication (OLMo, `code/analysis_olmo.py`) is separate planned work, and no OLMo result appears here. Results index: `results/paperA/README.md`. Caveats the paper must report: `results/paperA/REPORTING_CAVEATS.md`.

**Scope.** This is one paper, the behavioural study. The companion probing study was withdrawn on 2026-11-04 (DESIGN §17). Probe code remains only where the pipeline imports it, and its tests are not part of this study's checks.

| Path | Content |
|---|---|
| `DESIGN.md` | **Frozen design and methodology** (v3, tagged `paper-a-freeze-v3`, 2026-10-31): question, data (development / test split, H3 extension), models, harness, hypotheses H1–H4, secondary analyses S1–S4 (§6.6, amendment 1), statistics, claim criteria (§9), run blocks, budget, deviations log (§17). |
| `FREEZE.md` | Freeze record: tags, commits, registration status. |
| `PART2.md` | Part 2 (explanatory, not pre-registered): block M and activation patching. |
| `EXPLORATION.md` | What the earlier exploration established and why it shaped the design. Development evidence only, never findings. |
| `FAILURE_CODEBOOK.md` | S4 failure categories (automatic part used; hand-coding not carried out). |
| `results/paperA/` | Results: per-episode outputs for every block, analyses, logs and md5 manifests (index in its `README.md`). |
| `results/power_analysis/` | Power analysis behind the sample sizes. |
| `paper/scripts/` | `make_tables.py` and `make_figures.py`: regenerate every table, inline number (`paper/numbers.tex`) and figure of the paper from `results/`. |
| `design_freeze/` | Byte-identical copies of the frozen design document and failure codebook with their checksums, the timeline in UTC, the commit record of the study period, and a note on what that record does and does not establish. |
| `paper/` | Manuscript source: `main.tex`, `appendix.tex`, `references.bib` (every entry checked against its registry record), the ACL style files, and the generated `tables/`, `figures/` and `numbers.tex`. |
| `results/development/` | Development set (SWE-bench Verified): episode table and summary of the runs from which H1–H4 were written. Exploratory; reported only in the paper's development appendix. |
| `code/` | Harness, runner, analyses and tests (below). |
| `docs/` | Registration PDF, methodology brief, proposal. |
| `literature.md` | Literature used. |

**Regenerating the tables and figures** (CPU, seconds; Python with pandas, numpy, matplotlib), from the repository root:
```bash
python code/analysis_submission_checks.py   # results/paperA/revision/submission_checks.json (post hoc checks, DESIGN §17)
python code/analysis_development.py         # results/development/development_summary.json (development set, exploratory)
python paper/scripts/make_tables.py    # paper/tables/*.tex, paper/numbers.tex
python paper/scripts/make_figures.py   # paper/figures/*.pdf
cd paper && latexmk -pdf main          # paper/main.pdf
```
The manuscript does not present the study as pre-registered and links only this repository. In the review version `\repolink` (top of `paper/main.tex`) is the anonymized mirror, which shows files but not commit history; for the camera-ready, replace it with the public repository URL.

**`code/`** (map and roles in DESIGN §15). Every script has a `selftest`. The study's pre-run checks (DESIGN §17, 2026-10-31 entry): compile, the `loc_agent`, `hop_depth`, `testset` and `runner` selftests, `test/edge_cases.py` (30 edge cases, CPU, seconds), `test/synth_behaviour.py` (planted-structure validation of the behavioural analysis), and after the smoke run `test/render_check.py` (rendered prompt sizes equal the logged ones), the GPU fit checks and the failed-jobs check. `test/verify_vm.sh WORK pre|post` runs them in order on the instance. `test/replay_equivalence.py`, `test/tiny_models.py`, `test/hf_server_sim.py`, `test/synth_tooldag.py` and `test/causal_cpu.py` belong to the withdrawn probing study. What was built and how it was checked: `BUILD_REPORT.md`.

**Running on the instance** (one RTX PRO 6000 96 GB; Ubuntu with an NVIDIA driver and git). Disk: at least 300 GB. The 10 checkpoints take about 160 GB (set `HF_HOME` to the large disk), the 12 repositories about 5 GB, the environment about 15 GB, and outputs the rest.
```bash
git clone <repository URL> repo && cd repo
hf auth login                                   # setup_instance.sh requires a Hugging Face login
bash code/setup_instance.sh ~/work               # environment, data, repositories, dev graphs and hop labels, selftests
source ~/work/.venv/bin/activate
bash code/test/verify_vm.sh ~/work pre                       # CPU verifications
python code/runner.py all --work ~/work --split dev --smoke --gpus 0 --only B1,B2,B3,B4,B5,B6,B7,A   # smoke run / fit check: every model served on the card, 3 development tasks
bash code/test/verify_vm.sh ~/work post                      # checks on the smoke run's outputs
python code/runner.py budget --work ~/work                    # measured GPU-hour projection of the full study
```

Outputs: `~/work/logs/jobs.jsonl` (each job: ok / error / seconds), `~/work/analysis/` (every analysis, `report.json`), `~/work/logs/budget.json`, `~/work/logs/MANIFEST.md5`.
- Test-set run (after the freeze): `bash code/setup_instance.sh ~/work test`, then `python code/runner.py all --work ~/work --split test --gpus 0 --only B1,B2,B3,B4,B5,B6,B7,A`.
- Amendment 1: `bash code/setup_instance.sh ~/work post` (post-release repositories, hop labels, graphs; the shell harness needs a sandbox user, see `setup_instance.sh`), then `python code/runner.py all --work ~/work --split test --only B8,B8N,B9,S`.
- Part 2: `python code/runner.py all --work ~/work --split test --platform mi350x --only M` (see `PART2.md` for patching).
