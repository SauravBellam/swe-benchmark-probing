# MSR 2027 Registered Report, Stage 1: abstract

**Title.** Does the Benefit of Structural Tools for Small Coding Agents Replicate in a Third Model Family? A registered replication of a pre-registered, placebo-controlled scale study with Olmo 3

**Authors.** Saurav Bellam (The University of Texas at Austin)

**Study type.** Confirmatory (replication).

## Structured abstract

**Background/Context.** Coding agents are given code-graph and embedding tools on the premise that the model lacks repository structure and the tool supplies it. A completed pre-registered study of nine Qwen3 and Gemma 4 models (0.6B to 32B) on 500 held-out SWE-bench tasks found that the tools raise function-level localization accuracy for seven of nine models, that the gain is larger for small models, that it is caused by the tools' information (a placebo arm with random tool output does not help and harms two small models), and that it shrinks with size because large models already find the code without tools. Two families are not enough to call the size trend general, and one of the two had a large model that rarely submitted.

**Objective/Aim.** A confirmatory replication in a third, fully open family: does the tool gain, its causal attribution to tool information and its decrease with size hold for Olmo 3 7B and 32B?

**Method.** The frozen harness, tasks, arms (grep-only, embedding, graph, both, placebo, no-tool), metrics and tests of the completed study are reused unchanged; both Olmo models run every arm on the 500 tasks with five sampled seeds (27,000 episodes). Hypotheses are tested with task-paired bootstrap and sign-flip tests under Holm correction; sample sizes are powered from the completed study's variance; a re-run of Qwen3-4B serves as a positive control.

(205 words)
