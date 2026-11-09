---
layout: distill
title: "A Placebo Arm for Tool Claims: What Code-Graph Tools Do and Do Not Do for Small Coding Agents"
description: Code-graph and embedding tools are routinely added to coding agents on the premise that the model lacks repository structure and the tool supplies it. This post re-reads the main published claims about structural tools for issue localization through a pre-registered, placebo-controlled size sweep, and argues that the right question is not whether a model needs tools but how often it finds the code without them.
date: 2027-04-30
future: true
htmlwidgets: true

# Anonymized for review; real names and affiliations are added only at camera-ready.
authors:
  - name: Anonymous

# must be the exact same name as your blogpost
bibliography: 2027-04-30-headroom-not-skill.bib

toc:
  - name: The premise behind structural tools
  - name: Three published claims and what they rest on
  - name: Why a single run cannot settle it
  - name: A placebo arm for tools
  - name: What the placebo-controlled sweep found
    subsections:
      - name: Tools help, and they help small models more
      - name: The information causes the gain, and random output can hurt
      - name: A 4B model with tools is not a 32B model
      - name: Embeddings, not graphs
  - name: Headroom, not skill
  - name: What this means for the published claims
  - name: What to ask of the next tool paper
---

<!--
NOTE TO THE AUTHOR (delete before submitting). The ICLR blogposts track expects the text to be written primarily by a
human and may desk-reject AI-generated text; it also requires the post to discuss work published at a top-tier venue
and not to advertise the authors' own publications. This file is a scaffold with the structure, figures, citations and
numbers in place. Rewrite every paragraph in your own words and voice before opening the pull request, keep the
discussion anchored on the published papers (LocAgent, CodeAnchor, the Thousand-Graph Hypothesis, the evaluation-
reliability work), and refer to the pre-registered study only as "a recent pre-registered study" while under review.
-->

## The premise behind structural tools

Agents that resolve repository-level issues have to find the code to change before they can change it. The tools they are given for that job have grown from grep and a file viewer to an embedding index over definitions and a code graph whose edges are containment, import, call and inheritance relations. The premise is simple: the model does not know the repository's structure, and the tool supplies it. The practical hope is just as simple: with the right tools, a small open-weight model can do the work of a large one without fine-tuning.

This post asks what the published evidence for that premise actually shows, why the usual experimental design cannot answer the question, and what changes when the question is asked with a placebo arm and a size sweep.

## Three published claims and what they rest on

**LocAgent** <d-cite key="chen2025locagent"></d-cite> gave an agent a code graph and introduced the hop distance from the entities an issue names to the patched code as a difficulty measure. Accuracy falls with hop distance for every method, and the graph-tool agent degrades least. Its evidence that traversal helps is an ablation on one fine-tuned 7B model, one run.

**CodeAnchor** <d-cite key="lin2026codeanchor"></d-cite> asked how much static structure code agents need and found that deterministic anchoring mostly makes navigation reproducible: dense multi-hop tags rescued 15 of 500 SWE-bench Verified tasks.

**The Thousand-Graph Hypothesis** <d-cite key="ding2026thousandgraph"></d-cite> went further and proposed that an entity-only index suffices, because self-attention materializes the task-specific relations at inference time; its evidence is behavioural and from a single large model.

Three careful papers, three different conclusions, and one shared feature: each measures a tool on one model at one size, with one run per condition, on SWE-bench Verified. None asks whether the benefit comes from what the tool returns or from merely having it.

## Why a single run cannot settle it

Two recent lines of work explain why that design is weaker than it looks. Identical runs of one coding agent on one open-weight model vary by more than the agents differ from each other <d-cite key="arino2026identical"></d-cite>, and leaderboards rank model-scaffold systems reliably but the underlying models much less so <d-cite key="hardy2026reliability"></d-cite>. Evaluation noise splits into prediction noise (re-running the same question) and data noise (sampling questions), and when prediction noise dominates, averaging over runs is what buys power <d-cite key="wang2025noises"></d-cite>. Greedy decoding does not escape this: under batched serving it is not reproducible, and it is not precision-invariant either <d-cite key="du2026greedy"></d-cite>.

In the study discussed below, run-to-run noise was 38 to 89 percent of the variance of a per-task difference between two tool arms. A one-run ablation on 160 tasks is, in that regime, a coin with a thumb on it.

## A placebo arm for tools

The missing control is the one medicine uses. Give the model the same tools, with the same names, schemas, output format and action budget, but make every entity the structural tools return a random definition from the same repository. Call that arm PL. The difference between the real tools (ET) and the placebo isolates the information the tools return; the difference between the placebo and grep alone isolates the effect of having tools at all.

A recent pre-registered study did exactly this across nine open-weight models from two families (Qwen3 0.6B to 32B; Gemma 4 E2B, E4B and 12B), on 500 SWE-bench tasks outside the Verified subset, under four tool sets (grep, read and list; plus embedding search; plus graph tools; both) and the placebo, with five sampled seeds per condition: 170,500 episodes under hypotheses and claim criteria frozen before the runs. The primary metric was function-level Acc@10 after fixed repair rules; file-level Acc@5 was a secondary metric that id formatting cannot inflate.

## What the placebo-controlled sweep found

### Tools help, and they help small models more

{% include figure.liquid path="assets/img/2027-04-30-headroom-not-skill/fig_gain_vs_size.png" class="img-fluid" %}
<div class="caption">
The full tool set's gain over grep alone, per model, with 95% bootstrap intervals; (a) function Acc@10, (b) file Acc@5. Filled markers survive Holm correction.
</div>

The full tool set raised function Acc@10 by 0.06 to 0.10 for every Qwen3 model up to 14B and for the two small Gemma 4 models, by 0.03 at 32B (a near miss after correction), and not at all for Gemma 4 12B, which never submitted in 55 percent of its episodes under any tool set. The pre-registered size contrast, the mean gain at 1.7B and 4B minus the gain at 32B, was +0.06 in Qwen3 and the same in the Gemma replication. On file-level accuracy the gain is significant for all nine models and the size contrast is +0.15.

### The information causes the gain, and random output can hurt

{% include figure.liquid path="assets/img/2027-04-30-headroom-not-skill/fig_placebo.png" class="img-fluid" %}
<div class="caption">
Tool gain (ET minus G), its information component (ET minus placebo) and the effect of tool presence alone (placebo minus G), per model.
</div>

For eight of nine models the real tools beat the placebo, and for most models the placebo is indistinguishable from grep alone: the information share of the gain is close to one. For two small models the placebo is worse than no tools at all. Random tool output misleads Qwen3-1.7B and Gemma 4 E2B. A tool claim measured without a placebo cannot see this effect; it is the tool-side cousin of the finding that an unnecessary tool lowers answer rates <d-cite key="paturi2026tools"></d-cite>.

### A 4B model with tools is not a 32B model

The claim practitioners want most was pre-registered as a non-inferiority test with a margin of five points over 1,250 tasks, and it failed: Qwen3-4B with every tool is about five points below Qwen3-32B with grep alone, and the sign of the comparison depends on which of three paraphrased system prompts is used. A registered negative result is worth stating plainly, because a one-run ablation on the right 160 tasks could have reported either sign.

### Embeddings, not graphs

Adding the graph tools on top of the embedding index changed function Acc@10 by less than 0.04 for every model and significantly for only one of nine after correction; for the smallest model the graph on top of embeddings was significantly negative at the file level. The embedding index carries the gain. This is consistent with CodeAnchor's reading that structure stabilises rather than rescues, and with the observation that agents offload structure to grep as tasks grow <d-cite key="balepur2026cabra"></d-cite>.

## Headroom, not skill

Why does the gain shrink with size? Two explanations are usually run together: large models do not need the tools, or small models cannot use them. The study separated them by intervention. Before the agent's first turn, one scripted grep output listed the definition lines of the gold code among random distractors (GI); a control used the same output with the gold lines replaced by further distractors (GIP). GI minus GIP is the causal effect of one shown answer.

{% include figure.liquid path="assets/img/2027-04-30-headroom-not-skill/fig_mechanism.png" class="img-fluid" %}
<div class="caption">
(a) How often the tools showed every gold definition, with and without the structural tools. (b) The effect of one injected gold line, with the conversion rate per unit of unexposed share.
</div>

Grep alone already showed the gold code in 63 percent of episodes at 32B, against 27 and 37 percent at 1.7B and 4B, so at 32B the structural tools have little left to reveal: they add 5 points of exposure there and 23 points at the small sizes. That is the headroom half, and it explains the size trend on its own. But the injected line raised accuracy more at 32B (+0.21) than at 4B (+0.16) or 1.7B (+0.07); normalised by headroom, the conversion of a shown answer is 0.09, 0.24 and 0.40. Small models act on a shown answer less than half as often as the large model, even when the answer is a single grep line in front of them. The tool gain shrinks with size despite the large model's better use of what it is shown, not because of it.

## What this means for the published claims

LocAgent's hop-distance result survives (accuracy falls with hop distance in every arm of the new study too), but its ablation evidence that traversal helps is a one-run estimate inside the noise band, and on a size sweep the graph tools add nothing beyond an embedding index for most models. CodeAnchor's "structure stabilises, rarely rescues" reading is what a placebo-controlled sweep sees as well. The Thousand-Graph Hypothesis gets partial support in an unexpected place: an entity index (here, embedding search over definitions) is what helps, and the explicit relations are not what small models fail to use; what they fail to do is act on an answer they have already been shown.

## What to ask of the next tool paper

Three things, none expensive. A placebo arm, because it turns a correlational gain into a causal one and is the only design that can see harm. More than one seed per cell and paired, task-level intervals, because run-to-run noise is most of the variance <d-cite key="miller2024errorbars"></d-cite>. And a baseline-exposure number: how often does the model find the code without the tool? The tool gain is a function of that headroom, and headroom depends on the harness as much as on the model. A tool that adds ten points in one harness and three in another has not changed; the baseline has.
