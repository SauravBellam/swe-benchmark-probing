# Manuscript: "How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization"

One set of sources, three builds. Every table and every inline number is generated from `results/` by `scripts/make_tables.py` (tables and `numbers.tex`) and every figure by `scripts/make_figures.py`; nothing numeric is typed by hand.

| Build | Main file | Style | Anonymous | Content | Output |
|---|---|---|---|---|---|
| arXiv | `main_arxiv.tex` | ACL (`final` mode) | no | full paper, acknowledgements, 7 appendices | `pdf/arxiv.pdf`, source bundle `pdf/arxiv_source.tar.gz` |
| ACL Rolling Review | `main_arr.tex` | ACL (`review` mode, line numbers) | yes | 8 content pages, then Limitations, Ethics, references, appendix | `pdf/arr_submission.pdf` |
| AAAI-27 Workshop on Agentic Software Engineering | `main_aaai.tex` | AAAI-27 author kit (`submission` mode) | yes | main text + Limitations + Ethics within 8 pages, references, appendix after the references | `pdf/aaai27_agenticse_submission.pdf` |

```bash
cd paper
make tables figures     # regenerate from results/ (seconds, CPU)
make arxiv arr aaai     # build/<version>/main_<version>.pdf
make arxiv-bundle       # build/arxiv_submission.tar.gz (self-contained: .tex, .bbl, .sty, .bst, figures)
```
Requirements: TeX Live with `newtxtext` (texlive-fonts-extra on Debian/Ubuntu), `latexmk`; Python with pandas and matplotlib. The ACL style files (`acl.sty`, `acl_natbib.bst`) are the official ones from acl-org/acl-style-files; `aaai2027.sty` and `aaai2027.bst` are from the AAAI-27 author kit (unmodified, as the kit requires).

## Layout
- `sections/`: abstract, intro, related, design, results, mechanism (Part 2, generalisation, inside-the-model summary), discussion, limitations, statements, appendix. Shared by the three builds through the switches `\ifanon`, `\ifaaai`, `\ifarxiv` and the link macros `\repolink`, `\osflink` defined in each main file.
- `tables/*.tex`, `numbers.tex`: generated. `figures/*.pdf`: generated (palette validated for colour-vision deficiency; categorical slots in fixed order).
- `refs.bib`: arXiv entries with titles, authors and years from the arXiv API (fetched 2026-11-09); venue entries where known.

## Submission checklists

### arXiv (cs.SE primary; cross-list cs.CL and cs.LG)
- Upload `pdf/arxiv_source.tar.gz` (LaTeX source with `main_arxiv.bbl`; compiles standalone with pdflatex; file names contain only `A-Za-z0-9_+-.,=`; no absolute paths). arXiv does not accept a PDF produced from LaTeX.
- Title (mixed case, no TeX): `How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization`.
- Authors: `Saurav Bellam (The University of Texas at Austin)`. arXiv does not accept anonymous submissions.
- Abstract: the plain-text abstract (no `\emph`, no `$`) is under 1,920 characters; it is the text of `sections/abstract.tex` with `\nEpisodesPartOne{}` replaced by `170,500`. Paragraph breaks are not needed.
- Comments: `20 pages, 4 figures. Pre-registered on OSF (https://osf.io/h8zf4/ ). Code, data and analyses: https://github.com/SauravBellam/swe-benchmark-probing` (a space after each URL before punctuation, as arXiv asks).
- License: CC BY 4.0 (consistent with the repository's licence statement for the paper).
- Report-no, journal-ref, DOI: leave empty.
- Announcement: submissions received by 14:00 US Eastern on a weekday are announced at 20:00 Eastern.

### ACL Rolling Review (next cycle deadline: 4 January 2027, 11:59 pm UTC-12, feeding ACL 2027)
- `pdf/arr_submission.pdf`: 8 content pages (the Discussion ends at the bottom of page 8), then the mandatory Limitations section, the ethics/reproducibility statement, references and the appendix, all outside the page limit as ARR allows.
- Double-blind: author block is "Anonymous ACL submission"; links point to the anonymised mirror and say the OSF link is withheld. **Before submitting, scrub the anonymised mirror**: its `README.md` still contains `git clone https://github.com/SauravBellam/swe-benchmark-probing.git` (line 33), and `BUILD_REPORT.md`, `EXPLORATION.md` and `literature.md` reference the author's earlier repository paths. Re-export the mirror after editing those lines, or add them to the anonymisation term list.
- The exploratory preprint is cited in the third person; the `\ifanon` branch of the introduction avoids claiming authorship.
- Fill in the Responsible NLP Research checklist (data licences: SWE-bench MIT, Qwen3 Apache-2.0, Gemma terms; compute as in the ethics statement; no human annotation was carried out since Tier-2 coding was dropped).
- Dual submission: ARR precludes concurrent review at another conference or journal. The AAAI-27 workshop is non-archival and states that work under review elsewhere is welcome; ARR's rule concerns papers under review at a "journal or another conference", so a non-archival workshop submission decided on 2 December 2026 is not under review on 4 January 2027. If in doubt, choose one.
- Optional ARR pledge ("no non-anonymous preprint"): do **not** select it if the arXiv version is posted before the ARR decision.

### AAAI-27 Workshop on Agentic Software Engineering (deadline 20 November 2026, 11:59 pm AoE; OpenReview; non-archival; double-blind)
- `pdf/aaai27_agenticse_submission.pdf`: long paper. Main text, Limitations and the ethics statement end on page 7, under the 8-page limit excluding references. The appendix (pages after the references) is supplementary; if the organisers count it, upload it as a separate supplementary file instead (`\input{sections/appendix}` is the last block of `main_aaai.tex`).
- The AAAI kit's rules are respected: no `hyperref`, `times`, `geometry` or other forbidden packages; `booktabs` and `caption` only; the style file is unmodified; `\setcounter{secnumdepth}{2}` is allowed by the kit.
- Dual submission: the workshop explicitly welcomes work under review or destined for other venues.
- The AAAI reproducibility checklist is not required by the workshop call; the ethics and reproducibility statement covers its content.

### Facts to keep consistent across versions
- Episode counts: 170,500 (B1--B7), 25,300 (B8, B8N, B9), 30,000 (block M), 2,000 (F1): 227,800 in total, plus the patching and repair runs.
- Platforms: RTX PRO 6000 (pre-registered study), MI350X (Part 2), A100 (revision runs), L40S (repair scoring only).
- Registration: frozen 28 Oct / 31 Oct 2026, amendment 1 on 1 Nov, OSF registration 3 Nov 2026 after the main runs and before any output was opened. The repair check is at floor (2/100 under every condition) and is reported as uninformative.
