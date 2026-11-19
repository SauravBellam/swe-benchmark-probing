# EACL 2027 SRW submission

**Title.** How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization

**Keywords.** coding agents, code localization, tool use, code graphs, embedding retrieval, model scale, pre-registration, placebo control, SWE-bench, evaluation methodology, LLM agents, negative results

**Abstract.** Coding agents are increasingly given tools that expose a repository's structure, such as an embedding index over its definitions or a graph of its call and import relations, on the premise that the model lacks that structure and the tool supplies it. If the premise holds, small open-weight models should gain the most, and a small model with tools might replace a large one. The evidence for this comes mostly from one model at one size, evaluated once, in a setting where re-running the same agent changes the result by as much as the tools do. We test the premise directly with a pre-registered study across nine open-weight models of two families on held-out SWE-bench localization tasks, repeated runs, and a placebo arm whose tools look identical but return random code. We find that the tools do help small models, that the help comes from what the tools return rather than from having them, and that it shrinks with model size for a reason the placebo and an injection experiment make visible: larger models already find the code on their own, while smaller models often fail to act on an answer placed in front of them. The embedding index, not the code graph, accounts for the benefit, and a 4B model with tools does not reach a 32B model without them. We release the registration, harness, episode logs and analyses.

(230 words, 1327 characters)
