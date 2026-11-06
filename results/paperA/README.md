# Paper A results

Compact results and analysis outputs. Raw trajectories (`traces.jsonl`, about 3 GB in total) and embedding caches are too large for git. They are kept in the Google Drive archives listed below, with md5 manifests.

## `part1_B1-B7/`: pre-registered study, blocks B1–B7 + A
- **Run:** one RTX PRO 6000 (CloudRift), checkout `1465981` + test ids `d334ed3`, 170,500 episodes; finished 2026-11-03.
- `report.json`: claim table (H1–H4).
- `behaviour/behaviour_analysis.json`, `behaviour/behaviour_tables.md`: frozen analysis (`code/analysis_behaviour.py`).
- `behaviour/episodes.csv.gz`: one row per episode.
- `logs/`: `jobs_B1-B7.jsonl` (per-job timings), `MANIFEST_B1-B7.md5` (md5 of every output file), `budget.json`, `env_*.json` (environment record per job).
- **Not here yet:** the amendment 1 outputs (B8, B8N, B9 and the secondary analyses S1–S4, checkout `b293eb2`). They are in the Drive archive `Swe_Graphs_Prob_paperA/work/` and are summarised in `REPORTING_CAVEATS.md`.

## `part2_mi350/`: Part 2, explanatory, not pre-registered (`PART2.md`)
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
