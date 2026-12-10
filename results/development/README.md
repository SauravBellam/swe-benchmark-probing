# Development set (SWE-bench Verified): exploratory, never a confirmatory result

The development scale-curve runs from which H1–H4 were written (DESIGN §2.1, `EXPLORATION.md`). Same harness, tool sets (G, E, T, ET), 30-step cap and 32k context as the main study, on all 500 SWE-bench Verified tasks; one A100, vLLM 0.32.0, 2026-10-23/24. Decodings: one greedy run plus T = 0.7 seeds 1–4 for the six Qwen3 sizes; greedy plus seeds 1–2 for the Qwen3-14B-FP8 control and for Gemma 4 E2B and E4B; Gemma 4 12B is a partial greedy run (the session ended).

| File | Content |
|---|---|
| `dev_episodes.csv.gz` | One row per episode: `model`, `dec` (decoding), `task`, `arm`, `strict` (strict function Acc@10), `file5` (file Acc@5), `revealed` (the tools showed every gold definition), `steps`, `submitted`. 79,228 rows. |
| `analysis_SC*.json` | Each run's own sanity analysis, written when it ran: every tool arm against G, strict and canonical function Acc@10 per decoding and pooled (485 tasks with a function-level gold target). |
| `development_summary.json` | Written by `code/analysis_development.py`: the manuscript's development table and the FP8-against-BF16 comparison at Qwen3-14B. |

These numbers are development evidence. The paper reports them only in its development appendix, labelled exploratory. Raw traces of these runs are not part of this repository.
