# Design freeze: frozen text, checksums and commit record

The paper does not present this study as pre-registered. It states that the hypotheses and test criteria were fixed in
a design document before the test tasks were drawn. This folder holds the evidence for that statement and says how far
it can be verified.

## Frozen text

`DESIGN_frozen.md` and `FAILURE_CODEBOOK_frozen.md` are byte-identical copies of `DESIGN.md` and
`FAILURE_CODEBOOK.md` at commit `7ab601b` (2026-11-03 19:39 UTC). Relative to the freeze of 2026-10-31 (`e53529b`)
plus the secondary analyses added on 2026-11-01 (`efde40c`), this text differs only in implementation notes in its
deviations log and in one removed internal-planning line; no hypothesis, test or criterion differs.

| File | MD5 |
|---|---|
| `DESIGN_frozen.md` | `7412f59d5e1cc7be0f8369d57360d9f2` |
| `FAILURE_CODEBOOK_frozen.md` | `648973e1431aada171ec903e598f0c24` |

Check with `md5sum design_freeze/*_frozen.md`. `DESIGN.md` at the repository root is the same design with later
entries added to its deviations log (section 17).

## Timeline (UTC)

| Time | Event | Source |
|---|---|---|
| 2026-10-28 20:41 | design frozen (first version) | commit `2879057` |
| 2026-10-28 21:05 | H4 and the placebo arm added; refrozen | commit `d6e2541` |
| 2026-10-31 20:09 | refrozen for a one-GPU platform (the design tested in the paper) | commit `e53529b` |
| 2026-11-01 04:16 | test tasks drawn and committed on the instance; first episode starts | commit `d334ed3`; job log |
| 2026-11-01 19:26 | secondary analyses added to the design while the main runs were in progress | commit `efde40c` |
| 2026-11-03 16:28 | last block of the main runs ends | `results/paperA/part1_B1-B7/logs/jobs_B1-B7.jsonl` |
| 2026-11-03 16:28-16:43 | automatic analysis job (`REPORT`) writes its output | same log |
| 2026-11-03 19:41 | copy of the design document deposited on OSF | OSF record |
| 2026-11-03 19:48 | first commit that reports results | commit `2a4d652` |
| 2026-11-09 06:31 | design for a replication in a third model family deposited on OSF, before any run of it | OSF record |

`commit_history.txt` lists every commit from 2026-10-24 to 2026-11-09 with its hash, time in UTC and subject. The
instance clock is UTC (the test-set commit made on the instance carries `+0000`).

## What this does and does not establish

- Commit dates are written by the committing machine. The repository was private during the study, so the dates were
  not publicly observable when they were made. They show the order the author recorded; they are not an independent
  timestamp.
- The OSF deposit is independently dated, but it was made after the main runs and after the automatic analysis job
  had written its output. The form submitted with it also contains inaccuracies (it states that no data existed, calls
  the test tasks "verified", gives 155 source repositories for the post-release tasks where the drawn tasks come from
  123, and says error-ended episodes are excluded from scoring, which the design document does not say and the frozen
  code does not do). The design document attached to the deposit is the text in this folder.
- For these reasons the paper makes no pre-registration claim and does not rely on the OSF deposit.
