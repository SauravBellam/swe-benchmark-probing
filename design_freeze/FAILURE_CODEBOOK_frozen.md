# Failure codebook (Paper A, S4; fixed 2026-11-01, before any test result)

Applies to failed episodes (canonical Acc@10 = 0). Terms as in `DESIGN.md`: *gold* = the function-level gold targets (§3.2); *shown* = in `gold_revealed` (§4.5); *matched*, *repaired entry* and *F* (the first 10 entries containing `:`) as in §6.2.

## Tier 1: automatic, every failed episode
The first rule that applies gives the category.

| # | Category | Rule |
|---|---|---|
| T1 | error | the episode ended on a server error or a context overflow |
| T2 | no submission | no `submit` call (step cap reached) |
| T3 | no valid entry | `submit` was called, but no repaired entry is a node id of the graph |
| T4 | not exposed | at least one gold target was never shown |
| T5 | ranked out | every gold target is matched by some repaired entry of the full submitted list, but not all within F |
| T6 | partial | at least one, but not every, gold target is matched within F |
| T7 | exposed, not submitted | every gold target was shown and none is matched within F |

Arm N has no tools, so T4 applies to every N failure that is not T1–T3. N is reported for completeness only.

## Tier 2: hand-coded sample (T4 and T7 only)
Sample: `DESIGN.md` §6.6 S4. One primary code per episode. The coder sees the issue, the gold targets and the trace with tool names replaced by neutral labels, and without the model or arm.

**Not exposed (T4): why the search missed**

| Code | Meaning | Decision rule |
|---|---|---|
| S-VOCAB | vocabulary mismatch | the agent searched mainly for the issue's own words, and the gold code does not contain them |
| S-WRONG | wrong component | the agent settled on a plausible module or class other than the gold one and spent most later steps there |
| S-LOOP | looping | 3 or more calls that are identical or differ only in limits/offsets, with no new location reached |
| S-MISUSE | tool misuse | bad arguments, or a tool output misread (e.g. an entity id treated as a path), that the agent did not recover from |
| S-EARLY | premature submission | submitted within 3 steps of the first tool call, or before opening any candidate's code |
| S-ISSUE | issue misread | the searches target a behaviour the issue does not describe |
| S-OTHER | other | none of the above; one-line note required |

**Exposed, not submitted (T7): why the shown gold code was not used**

| Code | Meaning | Decision rule |
|---|---|---|
| U-NEIGH | neighbour chosen | the submission names a definition in the gold file, or one graph hop from gold, instead of gold |
| U-SKIM | seen, not inspected | gold appeared only as one line of a list (search hit, neighbour list) and was never opened |
| U-ROLE | wrong role | the submission names callers, tests or the symptom site rather than the code to edit |
| U-OTHER | other | none of the above; one-line note required |

**Precedence when several codes fit:** S-MISUSE > S-LOOP > S-EARLY > S-ISSUE > S-WRONG > S-VOCAB; U-ROLE > U-NEIGH > U-SKIM.

## Agreement
Two independent coders code all 300 sampled episodes. Cohen's κ is reported separately for the S codes and the U codes, before discussion. Final codes are set by discussion.
