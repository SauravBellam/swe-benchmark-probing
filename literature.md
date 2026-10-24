# Paper 2 literature (v2)

Copied from the project literature review (`literature-review/lit_review.md`): Part C (2026-10-20) and Part D (2026-10-23: run-to-run variance, model size, and probing). Bracketed numbers keep the review's numbering. Links are alphaXiv or Consensus pages; "(abstract)" marks sources read only at abstract level.

### Part C. How agents use code graphs and embeddings (added 2026-10-20 for Paper 2)

*Added for the second paper ("How do coding agents use structure?"); the gap analysis lives in `paper2-agent-structure-use/`, not here. Papers already listed above are cross-referenced by number. Read in full: [62], [68], [12], [108], [109], [110], [111]; everything else is abstract only.*

**C1. Graph tools vs. one-shot retrieval as task depth grows.** LocAgent measures difficulty as the shortest hop distance on its code graph between the functions named in the issue and the patched functions (App. C.1.2). Accuracy falls with depth for every method, but embedding retrievers (E5, CodeRankEmbed) and Agentless fall furthest at Hop 3+, while graph-tool agents degrade least [62, Fig. 3, p. 8]. SWE-Explore finds sparse retrievers and a lightweight static-embedding retriever "remain close to Random on most metrics", while all agentic explorers score much higher [12, p. 9]. Other graph-guided localizers: OrcaLoca [112], CoSIL-style iterative code-graph search [113], KGCompass repository-aware KGs [114], RepoLens concept extraction [115], Prometheus long-horizon navigation [116], ToolTrain RL for repo deep search [117], repository memory for localization [118], Multi-CoLoR (multi-language) [119], DeepDiscovery [120], and multi-file exploration structure [121].

**C2. Embeddings that know about structure.** SpIDER adds graph neighbourhood information to dense retrieval for issue localization [122]. Meta-RAG retrieves over LLM summaries of code [123]. ProjAgent retrieves by procedural similarity [124]. CORE-Bench [125] and Agent Retrieval Bench [126] evaluate repository retrieval for agents. One empirical study compares a vector-index semantic search with grep-style deep agentic search for repository QA [127].

**C3. How structure is shown to the agent.** RepoNav reorganizes flat snippet retrieval into a file-centred scaffold. It narrows the file-to-function gap (file Acc@5 minus function Acc@5) from 26.9 to 21.7 points, and it finds that the *organization* of structure helps beyond its volume (File-Only 32.6% → Inline 47.0% → Tree 52.1% function Acc@5) [108]. CodeAnchor [68] and LARGER [67] inject structure into grep results instead of adding tools. Rendering the repo as images also helps [128] (abstract). CodeNib finds incremental code indexes can silently serve wrong graphs [129] (abstract). Context files (CLAUDE.md/AGENTS.md) did not measurably move correctness in a two-agent ablation [130] (abstract). Ontology-grounded project memory exposes design rationale as a KG [131] (abstract). DeepRepoQA [132] and agentic code reasoning with semi-formal certificates [133] target understanding rather than localization (abstracts).

**C4. Do models represent the graph internally?** The Thousand-Graph Hypothesis proposes that an entity-only index suffices because self-attention materializes task-specific relations. Its two-layer index reaches 95.6% on SWE-bench Verified with DeepSeek-V4-Flash, but the author states this "does not directly verify the latent graph realized inside the model" [109, p. 1]. A linear edge probe on Qwen3-32B decodes the agent's *runtime tool-call* dependency graph above random-label and positional controls; the authors note their "claims concern representation, not behavioural control" [110, p. 1]. Neither probes the *repository's* call/import graph.

**C5. Controlled difficulty.** CABRA builds synthetic tasks as call-graph transformations. It finds agents stay near-perfect as task size grows because they offload to tools like grep, and tool-call counts predict SWE-bench Verified accuracy better than lines edited [111]. CodeAnchor notes SWE-bench Lite/Verified "mostly contain 1–2 hop faults", and that testing deeper faults "requires a benchmark that sorts tasks by structural depth" [68, p. 17].

**C6. Graph retrieval for repository-level code *generation*** (adjacent): GraphCodeAgent [134], GRACE [135], partial dependency graphs [136], cross-repository graph retrieval [137], FeatLens dynamic graphs [138]. Knowledge-graphs-as-files lets agents write their own graph tools [139] (abstracts).


### Part D. Run-to-run variance, model size, and probing structure (added 2026-10-23 for Paper 2)

*Added for Paper 2's final design (README §0 of the v2 paper folder). Cross-references use the numbers above. Read in full: [140], [141], [142], [143], [144], [145], [146], [147], [148], [149], [150], [110], [109], [62], [68], [65], [151], [152], [153], [154]; [155], [156] are abstract only.*

**D1. Controlling run-to-run variation in agent evaluations.**
- **Repeat runs.** Repeated identical runs of one coding-agent and model pairing "varied more than the pairings differed from one another". Separating agents would take "tens to more than a hundred runs of each" [140, p. 1]. The same paper summarizes Bjarnason et al.'s SWE-bench power analysis: about 9 runs per task to detect a 2-point pass@1 gain and 36 for 1 point, with SDs above 1.5 points even at temperature 0 [140, p. 3].
- **Noise decomposition.** Wang splits eval noise into prediction noise (re-running a question) and data noise (sampling questions) by the law of total variance. Paired comparison is recommended, and "If we see that prediction noise is dominant, then averaging can be used to greatly increase the power" [141, p. 10]. Changing temperature moves noise between the two components, while total noise stays about the same [141, Fig. 4, p. 8].
- **Comparing more than two models.** A random-effects model with question random effects; an omnibus test before multiplicity-adjusted contrasts. "As in Miller [7], never adjust sampling temperature to reduce variance" [142, p. 5].
- **Greedy is not deterministic.** BF16 and FP16 greedy outputs diverge on 49–100% of prompts on the same hardware. Deterministic PyTorch settings make runs "bit-identical within each precision but [do] not reconcile outputs across precisions" [143, p. 2]. Batch invariance and changing environments add further variation in agents: "Seeding a PRNG addresses sampling randomness; deterministic kernels and batch-invariant serving address numerical and systems-level reproducibility" [144, p. 24].
- **Scaffold dependence.** Model–scaffold systems rank reliably, but underlying models much less so: "test the same models across multiple scaffolds rather than relying on a single implementation" [145, p. 7].

**D2. Hop distance and model size in tool use.**
- **Hop distance.** LocAgent's hop-distance measure shows accuracy falling with hops for every method [62, Fig. 3, p. 8]. Its 1-hop traversal ablation (fine-tuned Qwen2.5-7B, one run, not split by hop) is the main prior claim that multi-hop graph tools help.
- **Exploration drift.** RepoMirage perturbs SWE-bench Verified repositories (multi-hop import proxies, masked runtime targets) and reports "exploration drift, where agents access broader repository context but fail to turn it into effective structure information" [146, p. 1].
- **Structure mostly stabilizes.** Deterministic anchoring finds that static structure mainly makes navigation reproducible; dense multi-hop tags rescue only 15/500 Verified tasks [68, p. 11].
- **Small models.** Colgrep: for an untrained Qwen3-1.7B, semantic search roughly doubles file-level F1 but lowers function-level F1 (5.65 → 2.81). The authors' remedy for small models is SFT + RL [147, Table 1, p. 4; p. 6].
- **Across sizes.** SemNav helps at Gemma 4B, Qwen3.5 9B and 35B-A3B. Its downstream repair gain is larger with the 35B model, which "suggests that a stronger repair model can make effective use of the localized context" [65, p. 7]. No prior work found runs a same-family size sweep with and without structural tools.
- **Does using a tool help?** Skill Following conditions tool effects on actual use: models "frequently show positive aggregate retrieval lift but negative RAE" [148].
- **Distraction does not track scale.** An unnecessary available tool lowers answer rates, and "The magnitude of the effect does not track model scale or general capability" [149].

**D3. Probing code and agent representations for structure.**
- **Closest competitor.** A linear edge probe on Qwen3-32B decodes an agent's *runtime tool-call* dependency DAG above Hewitt–Liang and positional controls. A counterfactual (value corruption vs structural perturbation) and activation patching show the signal tracks topology. Transitive (multi-hop) edges decode *better* than direct ones and co-emerge by about 22% depth [110, Fig. 3, p. 6]. The authors leave scale open: "whether the same linear decodability holds at much smaller scales, or in closed frontier models, is untested" [110, p. 9].
- **The hypothesis a probe can test.** The Thousand-Graph Hypothesis proposes that attention builds task relations among in-context entities, but its evidence is behavioural only [109, p. 1].
- **Encoder-era probes.** These found data-flow edges and syntax decodable. On size: "in three variable related tasks the larger models expectantly perform better than smaller models but in the majority of the tasks the performance is similar" [150, p. 6].
- **Behavioural static analysis.** Code LLMs generate call graphs, ASTs and data flow poorly, and training on these tasks does not transfer to code tasks [151].
- **Probes inside coding agents.** Residual streams encode program properties (parses, passes tests) up to about 25 steps ahead [152].
- **Paired vs global readout.** Vulnerability information in 6.7B–15B code models is "more accessible as a paired relational signal … than as a globally separable categorical label" [153, p. 1]. This supports pairwise / within-anchor probe designs.
- **Layer choice across sizes.** Within-family size sweeps show the best-decoding layer moves with scale and trends can be non-monotonic, so sizes should be compared at a validation-selected relative depth [154].
- **Gap (as of 2026-10-23).** No paper found probes a *static repository* call / inheritance graph in decoder LLMs across a same-family size sweep with lexical controls, or relates that representation to measured tool benefit.

**D4. Also found (abstract only).** Seed pairing for variance reduction in multi-agent simulation [155]; mitigating LLM inference nondeterminism across GPU architectures [156]. CABRA [111] is cross-referenced for tool offloading (agents vs bare LLMs, not model sizes).


**D5. Statistical practice for evaluation and equivalence (added 2026-10-24).**
- **Paired tests.** For two systems on the same data, "one should use the paired version of the statistical significance test (such as the matched-pair t-test)". Parametric tests are recommended only where normality is plausible, for example averages of correct counts; otherwise use bootstrap or permutation [157, p. 1].
- **Standard errors.** Miller recommends CLT standard errors, *clustered* standard errors when items come in related groups, inference on question-level paired differences, and "power analysis to determine whether an eval … is capable of testing a hypothesis of interest" [158, p. 2]. On why clustering matters: "Because the inclusion of questions is non-independent, a key assumption of the Central Limit Theorem (or a bootstrap) is violated" [158, p. 4].
- **Showing that two results are the same.** A non-significant difference is not evidence of equality: "Claims that two training methods perform equally well often rest on a non-significant difference between two or three runs per method." Equivalence is certified by TOST against a pre-specified margin, for example 0.01 AUROC, with run counts set by a power formula [159, p. 1–2].
- **Sample size.** In RL, the sample size (number of seeds) is chosen for statistical power, typically 0.8, and Welch's t, Mann–Whitney, bootstrap and permutation tests are compared [160].

## References

- 7. Xu et al. 2026. [SWE-Bench+: Enhanced LLM Coding Benchmark](https://consensus.app/papers/details/2d2da3ec196b585a89b5d1d5ba3693b6/?utm_source=claude_desktop) (abstract)
- 12. [SWE-Explore: Benchmarking How Coding Agents Explore Repositories](https://www.alphaxiv.org/abs/2606.07297) 2026 (abstract)
- 62. Chen et al. 2025. [LocAgent: Graph-Guided LLM Agents for Code Localization (ACL 2025)](https://www.alphaxiv.org/abs/2503.09089)
- 65. Wei et al. 2026. [SemNav: Semantic Navigation for Issue Localization](https://www.alphaxiv.org/abs/2609.31176)
- 67. Hu et al. 2026. [LARGER: Lexically Anchored Repository Graph Exploration](https://www.alphaxiv.org/abs/2605.16352)
- 68. Lin et al. 2026. [How Much Static Structure Do Code Agents Need? (CodeAnchor, ISSTA 2026)](https://www.alphaxiv.org/abs/2606.26979)
- 108. [RepoNav: From Snippet Retrieval to File-Centered Repository Navigation for Code Agents](https://www.alphaxiv.org/abs/2609.08355) 2026
- 109. Ding 2026. [The Thousand-Graph Hypothesis](https://www.alphaxiv.org/abs/2608.26602) (ICLR 2027)
- 110. Sun & Kazakov 2026. [Tool-Call Dependency Structure is Linearly Decodable in LLM Agent Residual Streams](https://www.alphaxiv.org/abs/2605.25310)
- 111. Balepur, Tomlinson & Schnabel 2026. [Code Understanding is a Bottleneck for Coding Agents (CABRA)](https://www.alphaxiv.org/abs/2610.10610)
- 112. [OrcaLoca: An LLM Agent Framework for Software Issue Localization](https://www.alphaxiv.org/abs/2502.00350) 2025 (abstract)
- 113. [Issue Localization via LLM-Driven Iterative Code Graph Searching](https://www.alphaxiv.org/abs/2503.22424) 2025 (abstract)
- 114. [KGCompass: repository-aware knowledge graphs for repair](https://www.alphaxiv.org/abs/2503.21710) 2025 (abstract)
- 115. [RepoLens: Extracting Conceptual Knowledge to Locate Software Issues](https://www.alphaxiv.org/abs/2509.21427) 2025 (abstract)
- 116. [Prometheus: Long-Horizon Codebase Navigation](https://www.alphaxiv.org/abs/2507.19942) 2025 (abstract)
- 117. [Tool-integrated RL for Repo Deep Search](https://www.alphaxiv.org/abs/2508.03012) 2025 (abstract)
- 118. [Improving Code Localization with Repository Memory](https://www.alphaxiv.org/abs/2510.01003) 2025 (abstract)
- 119. [Multi-CoLoR: Localization across Multi-Language Codebases](https://www.alphaxiv.org/abs/2602.19407) 2026 (abstract)
- 120. [DeepDiscovery: Location-Inference for Task-Level Repository Understanding](https://www.alphaxiv.org/abs/2606.22906) 2026 (abstract)
- 121. [Exploration Structure in LLM Agents for Multi-File Change Localization](https://www.alphaxiv.org/abs/2606.11976) 2026 (abstract)
- 122. [SpIDER: Spatially Informed Dense Embedding Retrieval for Issue Localization](https://www.alphaxiv.org/abs/2512.16956) 2025 (abstract)
- 123. [Meta-RAG on Large Codebases Using Code Summarization](https://www.alphaxiv.org/abs/2508.02611) 2025 (abstract)
- 124. [ProjAgent: Procedural Similarity Retrieval](https://www.alphaxiv.org/abs/2607.08691) 2026 (abstract)
- 125. [CORE-Bench: Code Retrieval in the Era of Agentic Coding](https://www.alphaxiv.org/abs/2606.11864) 2026 (abstract)
- 126. [Agent Retrieval Bench](https://www.alphaxiv.org/abs/2607.24882) 2026 (abstract)
- 127. [Deep Agentic Search for Repository-Level Code QA: An Empirical Study](https://www.alphaxiv.org/abs/2608.01507) 2026 (abstract)
- 128. [LLM Agents Can See Code Repositories](https://www.alphaxiv.org/abs/2606.14061) 2026 (abstract)
- 129. [CodeNib: Multi-View Data System for Serving Repository Context](https://www.alphaxiv.org/abs/2607.25431) 2026 (abstract)
- 130. [Do Context Files Help Coding Agents?](https://www.alphaxiv.org/abs/2607.27250) 2026 (abstract)
- 131. [Ontology-Grounded Project Memory for Coding Agents (MOOSEDev)](https://www.alphaxiv.org/abs/2608.13662) 2026 (abstract)
- 132. [DeepRepoQA](https://www.alphaxiv.org/abs/2608.24221) 2026 (abstract)
- 133. [Agentic Code Reasoning](https://www.alphaxiv.org/abs/2603.01896) 2026 (abstract)
- 134. [GraphCodeAgent: Dual Graph-Guided Agent](https://www.alphaxiv.org/abs/2504.10046) 2025 (abstract)
- 135. [GRACE: Graph-Guided Repository-Aware Code Completion](https://www.alphaxiv.org/abs/2509.05980) 2025 (abstract)
- 136. [Context Retrieval via Partial Dependency Graph](https://www.alphaxiv.org/abs/2608.01927) 2026 (abstract)
- 137. [Cross-Repository Graph Retrieval for Code Generation](https://www.alphaxiv.org/abs/2609.09987) 2026 (abstract)
- 138. [FeatLens: Feature-Guided Dynamic Code Graphs](https://www.alphaxiv.org/abs/2609.26480) 2026 (abstract)
- 139. [Knowledge Graphs as Files](https://www.alphaxiv.org/abs/2610.18616) 2026 (abstract)
- 140. Ariño de la Rubia & Pafka 2026. [Identical Runs, Different Results: Benchmarking AI Coding Agents on Open-Weight Models](https://www.alphaxiv.org/abs/2609.33812)
- 141. Wang 2025. [Measuring all the noises of LLM Evals](https://www.alphaxiv.org/abs/2512.21326)
- 142. Mandujano Reyes 2026. [Statistical Methods for Multiple Language Model Comparison on a Shared Evaluation](https://www.alphaxiv.org/abs/2608.22659)
- 143. Du et al. 2026 (TMLR). [Greedy Decoding Is Not Precision-Invariant](https://www.alphaxiv.org/abs/2609.26621)
- 144. Hydari & Iqbal 2026. [The Token Not Taken: Sampling, State, and the Variability of AI Agent Outputs](https://www.alphaxiv.org/abs/2606.08998)
- 145. Hardy et al. 2026. [Agent Evaluation Reliability: More Tasks Won't (Always) Fix An Agent Leaderboard](https://www.alphaxiv.org/abs/2610.00651)
- 146. Li et al. 2026. [RepoMirage: Probing Repository Context Reasoning in Code Agents with Perturbations](https://www.alphaxiv.org/abs/2605.26177)
- 147. Lasbordes et al. 2026. [Small Agents with Semantic Search: Efficient Multilingual Code Localization](https://www.alphaxiv.org/abs/2610.05099)
- 148. Cho & Park 2026. [Skill Following: Evaluating Actual Skill Use in Retrieval-Enabled LLM Agents](https://www.alphaxiv.org/abs/2609.00549)
- 149. Paturi et al. 2026. [When Tools Get in the Way: The Effect of Unnecessary Tool Availability on LLM Answering](https://www.alphaxiv.org/abs/2609.14157)
- 150. Troshin & Chirkova 2022. [Probing Pretrained Models of Source Codes](https://www.alphaxiv.org/abs/2202.08975)
- 151. Su & McMillan 2025 (EMSE). [Do Code LLMs Do Static Analysis?](https://www.alphaxiv.org/abs/2505.12118)
- 152. Silva, Tu & Monperrus 2026. [Latent Programming Horizons in Coding Agents](https://www.alphaxiv.org/abs/2607.05188)
- 153. Melo et al. 2026. [When Models Know but Can't Linearly Say: Relational Encoding Limits Linear Vulnerability Classification in Code LLMs](https://www.alphaxiv.org/abs/2610.27257)
- 154. Manek 2026. [Representational Depth of Evaluation Awareness Shifts With Scale in Open-Weight Language Models](https://www.alphaxiv.org/abs/2606.29196)
- 155. [When Does Pairing Seeds Reduce Variance? Evidence from a Multi-Agent Economic Simulation](https://www.alphaxiv.org/abs/2512.24145) 2025 (abstract)
- 156. [Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures](https://www.alphaxiv.org/abs/2609.25624) 2026 (abstract)
- 157. Dror & Reichart 2018. [Recommended Statistical Significance Tests for NLP Tasks](https://www.alphaxiv.org/abs/1809.01448)
- 158. Miller 2024. [Adding Error Bars to Evals](https://www.alphaxiv.org/abs/2411.00640)
- 159. Knopov & Shvai 2026. [Equivalence testing and run-count design for stochastic machine-learning experiments](https://www.alphaxiv.org/abs/2610.23700)
- 161. Nadeau & Bengio 2003. Inference for the generalization error. *Machine Learning* 52(3):239–281. The corrected resampled t-test used for probe estimands (DESIGN §10): repeated k-fold CV, variance inflated by n_test/n_train for overlapping training sets.
- 160. Colas, Sigaud & Oudeyer 2019. [A Hitchhiker's Guide to Statistical Comparisons of RL Algorithms](https://www.alphaxiv.org/abs/1904.06979)
