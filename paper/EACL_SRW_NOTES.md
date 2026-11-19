# EACL 2027 SRW submission: notes

## Which track
Submit as a **long research paper (8 content pages), archival**. The SRW has three categories: short research paper (4 pages), long research paper (8 pages) and thesis proposal (PhD students only, title must start with "Thesis Proposal:"). The study is complete, has a pre-registered design, nine models and negative results the SRW explicitly invites, so the long format is right; the short format would force the robustness checks and the mechanism out. Topic areas are the main conference's; on OpenReview pick the area closest to "NLP applications" or "interpretability and analysis of models" (the paper is an evaluation and analysis study of LLM agents on code); there are no SRW-specific tracks. Archival means it cannot later go to ISSTA or ARR as the same paper; the Olmo replication (MSR registered report) and the mechanism part remain available as new papers.

## Requirements and how the build meets them
- First author must be a student (undergraduate allowed): you are the sole author.
- ACL template, PDF, anonymous under the ARR policy: `main_eacl_srw.tex` uses `\usepackage[review]{acl}`, author block "Anonymous EACL SRW submission", OSF link withheld, artifact link is the anonymised mirror, the preprint is cited as related work only. No identifying string is in the PDF (checked for name, affiliation, GitHub and OSF URLs).
- 8 content pages: the Discussion ends on page 8 (Limitations starts near the bottom of page 8 and is outside the limit under ARR rules, as are references and the appendix).
- Mandatory Limitations section: present. Responsible NLP checklist: fill it on OpenReview (data licences SWE-bench MIT, Qwen3 Apache-2.0, Gemma terms; compute as in the ethics statement; no human annotation).
- Direct submission on OpenReview by **December 15, 2026, 11:59 pm UTC-12**: https://openreview.net/group?id=eacl.org/EACL/2027/SRW. Notification January 5, camera-ready January 19, EACL March 9-14 in Athens. Travel grant application by January 21 (full-time students).
- Preprints are allowed under the ARR policy; the arXiv version can stay up.
- Before submitting, scrub the anonymised mirror (its README line 33 still has the GitHub clone URL; BUILD_REPORT.md, EXPLORATION.md and literature.md reference your earlier repository paths).

## What changed from the ARR version
- New abstract (`sections/abstract_srw.tex`): problem, premise, gap, what was done, qualitative findings, why it matters; no numbers, no hypothesis labels, no metric names.
- New introduction opening of the findings (`sections/intro_srw.tex`): "three of four claims held and one did not", plain-language results, numbers deferred to Section 4.
- Framing fixes in the body: H1's heading no longer counts "seven of nine" (32B is a near miss and Gemma 12B is uninterpretable, so the honest statement is "every model that reliably submits, up to 14B"); H4 says the information "accounts for" the gain, with the attribution scoped to this harness and task set; Part 2 states up front that the injected grep line is an artificial intervention, so conversion rates describe use of a standard shown answer only.

## Critical read of the paper as it stands (what a careful SRW reviewer will say)
1. **The headline effects are modest.** Six to ten points of function-level accuracy for small models. The paper's value is the design and the mechanism; the abstract and introduction now say that rather than leading with numbers, but Section 4 still has to carry a lot of them. Keep the claim table (Appendix A) as the reader's anchor.
2. **The size claim rests on flagged models.** Four Qwen3 models trip the memorisation flag, and the Gemma replication's large model rarely submits. The paper reports this in Section 4 and the Limitations; do not soften it in the rebuttal. The file-level contrast and the post-release replication are the supporting evidence.
3. **The non-inferiority failure is the most useful result for practitioners and should be visible.** It is in the abstract and the introduction's third paragraph. Resist moving it to the end.
4. **"Causal" language.** The placebo arm is a within-task randomised comparison, so attribution to the tools' information is sound, but it is attribution within one harness and one task population. The text now says so.
5. **Part 2 is explanatory and post hoc.** It was planned after the main results were read and run on different hardware; every comparison is within one platform. The paper labels it; the conversion gradient should be presented as the explanation offered, not as a registered finding.
6. **Two families, no model above 32B, Python only, localisation only.** All in Limitations. The registered Olmo replication (MSR registered report) is the honest answer to "is this general?"; mention it in the discussion as planned work, not as evidence.
7. **The exploratory preprint.** Cited in the third person as related work. A reviewer who finds it will see the same author; that is permitted under the ARR policy, but the text must never say "our preprint" in the anonymous build.
8. **Reproducibility.** Every table and number is generated from the result files; the appendix states compute, platforms and the deviations log. This is the paper's strongest asset for an SRW audience; the ethics statement already covers it.

## Files
- `main_eacl_srw.tex`, `sections/abstract_srw.tex`, `sections/intro_srw.tex`; everything else shared with the other builds.
- `make srw` builds `build/srw/main_eacl_srw.pdf`; `dist/eacl27_srw_submission.zip` holds the PDF and sources.
