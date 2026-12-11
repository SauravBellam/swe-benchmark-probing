# Paper A results

Compact results and analysis outputs. Per-episode results for every block are here. Raw trajectories (`traces.jsonl`, about 3 GB in total) and embedding caches are too large for git: they are archived with md5 manifests (the `MANIFEST*.md5` files below list every archived file) and are released on publication.

## `part1_B1-B7/`: pre-specified study, blocks B1–B7 + A
- **Run:** one RTX PRO 6000 (CloudRift), checkout `1465981` + test ids `d334ed3`, 170,500 episodes; finished 2026-11-03.
- `report.json`: claim table (H1–H4).
- `behaviour/behaviour_analysis.json`, `behaviour/behaviour_tables.md`: frozen analysis (`code/analysis_behaviour.py`).
- `behaviour/episodes.csv.gz`: one row per episode.
- `logs/`: `jobs_B1-B7.jsonl` (per-job timings), `MANIFEST_B1-B7.md5` (md5 of every output file), `budget.json`, `env_*.json` (environment record per job).
- Amendment 1 outputs (B8, B8N, B9, secondary analyses): `amendment1_B8-B9/` below.


## `amendment1_B8-B9/`: pre-specified amendment 1 (DESIGN §6.6)
- **Run:** same RTX PRO 6000 instance, checkout `b293eb2`; finished 2026-11-04 (jobs B8, B8N, B9 and SECONDARY all ok, `logs/jobs.jsonl`).
- `B8/`, `B8N/`: S2, 300 tasks created after every model's release (Qwen3-4B, Qwen3-32B-FP8, Gemma 4 E4B; B8 arms G/PL/ET seeds 1–5, B8N arm N seeds 1–2). `B9/`: S3, shell harness (Qwen3-4B, Qwen3-32B-FP8; seeds 1–5). Per model and seed: `results.jsonl.gz` (one row per episode) and `summary.json`.
- `secondary/secondary_analysis.json`: S1 (exposure/uptake), S2, S3 and the automatic S4 tier (`code/analysis_secondary.py`); log in `logs/analysis_secondary.log`. S4 Tier-2 hand coding was not carried out (DESIGN §17).
- `logs/`: `jobs.jsonl` (every job of the run, B1–B9), `env_B8*/env_B9*.json`, `MANIFEST_B8-B9.md5` (md5 of each archived file before compression, including traces and embedding caches).

## `part2_mi350/`: Part 2, explanatory, not pre-specified (`PART2.md`)
- **Run:** one AMD MI350X (CloudRift), image `vllm/vllm-openai-rocm:v0.32.0`; 2026-11-06.
- **Block M** (checkout `f3e0fb6`; 5 models × GI/GIP/ETM/ET × seeds 1–3 × 500 test tasks = 30,000 episodes):
  - `mechanism_part2.json`: E1–E3 (`code/analysis_mechanism.py`, with Part 1's B1/B2/B7 as baselines);
  - `episodes_M.csv.gz`: one row per episode.
- **Activation patching** (`code/patching.py`):
  - **pilot** (checkout `a0a1684`, 50 Verified dev tasks): `patching/pilot_*.jsonl.gz`, `pilot_summary.json`, `pilot_power.json`;
  - **full run** (checkout `d61fa70`, every eligible test task): `patching/full_*.jsonl.gz` (one record per task: clean and corrupted metric, AtP maps, real patching), `full_summary.json`;
  - **head ablation** (checkout `4413297`, 100 test tasks, Qwen3 only): `patching/ablate_*.jsonl.gz`, `ablate_summary.json`.
- `logs/`: `jobs.jsonl`, `MANIFEST.md5`, `env_*.json`.
- **Raw outputs** (`results.jsonl` and `traces.jsonl` per model and seed): Drive `My Drive/Swe_Graphs_Prob_part2_mi350/`, 88 files, md5-checked against the VM (`MANIFEST_vm.md5`).

## `revision/submission_checks.json`: post hoc checks before submission (2026-12-10)
Written by `code/analysis_submission_checks.py` from `part1_B1-B7/behaviour/episodes.csv.gz`: episodes per block, the H3 main/extension split, the FP8 control's 90% CIs against ±0.03, the run-to-run noise share and the E-against-ET count. Read by `paper/scripts/make_tables.py`. See `REPORTING_CAVEATS.md` §15. A third pass the same day added `submit_rates`, `thinking_levels`, `paraphrase_contrast`, `h2_steps`, `cluster`, `per_repo`, `h3_blocks`, `mc_precision`, `generalization` (from the per-episode files of blocks B8 and B9) and `arm_N_buckets` (blocks B2 and B8N); see `REPORTING_CAVEATS.md` §17.

## `../development/`: development set (SWE-bench Verified), exploratory
See `results/development/README.md`.
