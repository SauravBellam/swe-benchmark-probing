# Manuscript: "How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization"

One set of sources, five LaTeX builds and one blog post. Every table and every inline number is generated from `results/` by `scripts/make_tables.py` (tables and `numbers.tex`) and every figure by `scripts/make_figures.py`; nothing numeric is typed by hand.

**TL;DR.** In a pre-registered, placebo-controlled sweep of nine open-weight models, code-graph and embedding tools help small coding agents localize code because they show the gold code more often, and the gain shrinks with size because large models already find it without tools while small models act on a shown answer less often; the embedding index, not the graph, carries the gain, and a 4B model with tools does not match a 32B model without them.

**Keywords.** coding agents, code localization, tool use, code graphs, embedding retrieval, model scale, pre-registration, placebo control, SWE-bench, activation patching, evaluation methodology, LLM agents

| Deliverable | Zip in `dist/` | Main file | Format | Anonymous | Page budget |
|---|---|---|---|---|---|
| arXiv | `arxiv_submission.zip` (+ `arxiv_source.tar.gz` for upload) | `main_arxiv.tex` | ACL style, final mode | no | 20 pages (8 main + Limitations, ethics, references, appendices) |
| ACL Rolling Review | `acl_arr_submission.zip` | `main_arr.tex` | ACL review mode, line numbers | yes | main text ends at the bottom of page 8; Limitations, ethics, references, appendix after it |
| AAAI-27 Workshop on Agentic Software Engineering | `aaai27_agenticse_workshop_submission.zip` | `main_aaai.tex` | AAAI-27 author kit, submission mode | yes | main text, Limitations and ethics end on page 7 of 8; appendix after the references |
| ICSE 2027 ACM Student Research Competition | `icse27_src_abstract.zip` | `main_icse_src.tex` | IEEE conference | no (single-blind) | 2 pages, references on page 2; under 800 words |
| ISSTA 2027 research papers | `issta27_submission.zip` | `main_issta.tex` | ACM acmart sigconf, review + anonymous | yes | 15 pages including appendix (2026 limit: 18 excluding references) |
| ICLR 2027 Blogposts track | `iclr27_blogpost.zip` | `blogpost/_posts/2027-04-30-headroom-not-skill.md` | Jekyll distill template | yes | no limit |

```bash
cd paper
make tables figures                 # regenerate from results/ (seconds, CPU)
make arxiv arr aaai src issta       # build/<version>/
make dist                           # dist/*.zip (PDF + exact sources per venue) and the blogpost zip
```
Requirements: TeX Live with `texlive-fonts-extra` (newtx for the AAAI kit) and `texlive-publishers` (IEEEtran, acmart), `latexmk`; Python with pandas and matplotlib. `acl.sty`/`acl_natbib.bst` are the official ACL files; `aaai2027.sty`/`aaai2027.bst` are from the AAAI-27 author kit, unmodified as the kit requires.

## Layout
- `sections/`: abstract, intro, related, design, results, mechanism (Part 2, generalisation, inside-the-model summary), discussion, limitations, statements, appendix. Shared by every build through `\ifanon`, `\ifaaai`, `\ifarxiv` and the link macros `\repolink`, `\osflink` defined in each main file. In anonymous builds the OSF link is withheld and the artifact link is the anonymised mirror.
- `tables/*.tex`, `numbers.tex`: generated. `figures/*.pdf`: generated (palette validated for colour-vision deficiency).
- `refs.bib`: arXiv entries from the arXiv API (2026-11-09); venue entries where known.
- `blogpost/`: the ICLR blogposts submission laid out as in the `iclr-blogposts/2027` repository (`_posts/`, `assets/img/`, `assets/bibliography/`).

## Venue strategy under ACL's sustainable-reviewing policy (October 2026 onward)
ARR now caps submissions to reviewer capacity and guarantees review only to papers that bring a *qualified service contributor* (a reviewer-eligible person who registers within 48 h of the deadline and serves for up to two submissions), with OpenReview-profile requirements for every author. A single undergraduate author has no reviewer-eligible co-author to name, so the January 4 cycle gives no guarantee of review. The ARR build is kept, but the recommended order is now:

1. **ICSE 2027 SRC** (13 Nov 2026): `icse27_src_abstract.zip`; needs an ACM student membership number at submission.
2. **AAAI-27 Agentic SE workshop** (20 Nov 2026, non-archival, welcomes work under review elsewhere): `aaai27_agenticse_workshop_submission.zip`.
3. **ICLR 2027 Blogposts** (1 Dec 2026): see the caveat below.
4. **ISSTA 2027 research track** (abstract 8 Jan, paper 11 Jan 2027) as the archival target: no service-contributor rule, CodeAnchor precedent, 18 pages including the appendix, major-revision cycle (initial notification 20 Apr, final 17 Jun 2027). `issta27_submission.zip`; re-check the 2027 call for page limit and the Data Availability section when it is posted.
5. If ISSTA rejects: ICSE 2028 research track (expected ~June 2027), then EMSE or TMLR (rolling). COLM 2027 (~March 31) and ASE 2027 (~late March) fall before ISSTA's decision and cannot be used concurrently.
6. ACL via ARR only if a qualified service contributor (an advisor) will register; otherwise the EACL 2027 Student Research Workshop (direct submission 15 Dec 2026, undergraduate first authors eligible, archival or non-archival) is the ACL-world alternative that does not go through ARR.

## Submission checklists

### arXiv (cs.SE primary; cross-list cs.CL and cs.LG)
- Upload `dist/arxiv_submission.zip` (or the identical `dist/arxiv_source.tar.gz`): a *flat* archive with `main_arxiv.tex`, `main_arxiv.bbl`, the style files and the `sections/`, `tables/`, `figures/` folders at the top level and no PDF. arXiv compiles with the archive root as the working directory, so a `source/` subfolder (as in the other venue zips) makes it fail with `acl.sty not found`; tested with arXiv's exact pdflatex invocation (`-interaction=batchmode -recorder -no-parse-first-line -file-line-error`, three runs, no errors). arXiv does not accept a PDF produced from LaTeX.
- Title: `How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization`.
- Authors: `Saurav Bellam (The University of Texas at Austin)`. arXiv does not accept anonymous submissions.
- Abstract: the plain text of `sections/abstract.tex` with `\nEpisodesPartOne{}` replaced by `170,500` (1,909 characters, under the 1,920 limit).
- Comments: `20 pages, 4 figures. Pre-registered on OSF (https://osf.io/h8zf4/ ). Code, data and analyses: https://github.com/SauravBellam/swe-benchmark-probing`.
- License: CC BY 4.0. Report-no, journal-ref, DOI: empty.

### ACL Rolling Review (4 January 2027 cycle)
- `acl_arr_submission.zip`: 8 content pages, then Limitations, ethics statement, references, appendix.
- Anonymity: author block "Anonymous ACL submission"; OSF link withheld; artifact link is the anonymised mirror; the exploratory preprint is cited only as related work in the third person. **Scrub the mirror first**: its `README.md` still contains `git clone https://github.com/SauravBellam/swe-benchmark-probing.git` (line 33), and `BUILD_REPORT.md`, `EXPLORATION.md` and `literature.md` reference the author's earlier repository paths.
- Policy: name a qualified service contributor at submission (registration form within 48 h), complete OpenReview profiles for every author (affiliation history, career status, emails, ORCID), fill the Responsible NLP checklist. Do not select the "no non-anonymous preprint" pledge if the arXiv version is posted first.

### AAAI-27 Workshop on Agentic Software Engineering (20 November 2026, OpenReview)
- `aaai27_agenticse_workshop_submission.zip`: long paper; main text, Limitations and ethics on pages 1--7; appendix after the references (upload separately as supplementary material if the organisers count it).
- Kit rules respected: no forbidden packages, unmodified style file, `secnumdepth` set as the kit allows. OpenReview fields: use the TL;DR and keywords above.

### ICSE 2027 Student Research Competition (13 November 2026, HotCRP)
- `icse27_src_abstract.zip`: 2 pages including the figure, references on page 2, 721 words of body text (811 with the abstract paragraph); IEEE conference template; single author with name and affiliation (single-blind); supervisors are not co-authors.
- Needs an active ACM student membership number; undergraduate category; registration for ICSE 2027 if selected; poster round in Dublin.

### ISSTA 2027 (abstract 8 January, paper 11 January 2027)
- `issta27_submission.zip`: acmart sigconf in review and anonymous mode, Data Availability section before the references, appendix after. Update `\acmConference` and the CCS concepts to the 2027 call when it is posted, and confirm the page limit (18 including appendix, excluding references, in 2026).
- Double-anonymous: same scrubbing of the mirror as for ARR.

### ICLR 2027 Blogposts track (1 December 2026, OpenReview + pull request)
- `iclr27_blogpost.zip` contains `_posts/2027-04-30-headroom-not-skill.md`, `assets/img/2027-04-30-headroom-not-skill/`, `assets/bibliography/2027-04-30-headroom-not-skill.bib`, laid out for a fork of `github.com/iclr-blogposts/2027` (modify nothing else in that repository; PR title exactly `2027-04-30-headroom-not-skill`; then submit the post name and URL on OpenReview, group `ICLR.cc/2027/BlogPosts`).
- **Two track rules to act on.** (1) The track expects the text to be written primarily by a human and may desk-reject AI-generated text: the file is a scaffold with structure, figures, citations and numbers in place; rewrite every paragraph in your own words before opening the pull request. (2) Posts must discuss work published at a top-tier venue and must not advertise the authors' own publications: the post is framed around LocAgent (ACL 2025), CodeAnchor (ISSTA 2026) and the evaluation-reliability literature, and refers to the pre-registered study only as "a recent pre-registered study" while anonymous; declare any conflict of interest with the discussed papers.
- Anonymity: `authors: Anonymous`; no identifying links; consider a fresh GitHub account for the pull request.

### Facts to keep consistent across versions
- Episode counts: 170,500 (B1--B7), 25,300 (B8, B8N, B9), 30,000 (block M), 2,000 (F1): 227,800 in total, plus the patching and repair runs.
- Platforms: RTX PRO 6000 (pre-registered study), MI350X (Part 2), A100 (revision runs), L40S (repair scoring only).
- Registration: frozen 28 Oct / 31 Oct 2026, amendment 1 on 1 Nov, OSF registration 3 Nov 2026 after the main runs and before any output was opened. The repair check is at floor (2/100 under every condition) and is reported as uninformative.
