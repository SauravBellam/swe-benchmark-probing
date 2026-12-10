# Chaining of graph expansions in the exploratory runs

Development evidence from the earlier exploration on SWE-bench Verified (see `EXPLORATION.md`); not a result of the pre-registered study. It backs the paper's statement that small agents rarely chain graph expansions.

**Question.** In the T and ET arms, how often does an agent follow one `graph_neighbors` call with another on a node the first call returned?

**Definition.** An episode chains if it contains a `graph_neighbors` call whose entity was printed by the previous `graph_neighbors` call of the same episode. Re-expanding the entity just expanded does not count.

**Data.** The greedy (temperature 0) T and ET runs of Qwen3-4B-Instruct-2507, Qwen3-8B and Qwen3-32B (FP8) on all 500 Verified tasks: 1,000 episodes per model. `graph_neighbors_calls.jsonl.gz` has one row per episode with every `graph_neighbors` call in order (entity, hops, tool output), extracted from the exploration's trace files with `chaining.py --extract`; `source` names the trace file.

| Model | T/ET episodes | Chained | Share | T | ET | Later calls that re-expand the same entity |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 1,000 | 112 | 11.2% | 13.8% | 8.6% | 8.0% |
| Qwen3-8B | 1,000 | 125 | 12.5% | 16.0% | 9.0% | 41.1% |
| Qwen3-32B (FP8) | 1,000 | 7 | 0.7% | 1.0% | 0.4% | 0.0% |

On the 160-task depth-balanced subset the shares are 12.5% (Qwen3-4B) and 13.4% (Qwen3-8B). The exploration's write-up reported 12% and 14% for that subset, and 0.7% for Qwen3-32B.

**Reproduce.** `python chaining.py` (reads the extract, writes `chaining.json`); `python chaining.py --selftest`.
