# Freeze record

| Paper | Frozen | Commit | Tag | Status |
|---|---|---|---|---|
| A (behaviour) | 2026-10-28 | `28790578ccc0e23b5db89ae580307ef20ca2357f` | `paper-a-freeze` | superseded by v3 |
| A, v2 (H4 placebo amendment, before any data) | 2026-10-28 | `d6e25419dc7d003179e42fe250388ca04ea13d23` | `paper-a-freeze-v2` | superseded by v3 |
| A, v3 (platform: one RTX PRO 6000; probing moved to Paper B; before any data) | 2026-10-31 | `e53529b4f487daa99bac631063c36040d1a3f21a` | `paper-a-freeze-v3` | the design tested in the paper |
| A, amendment 1 (secondary analyses S1–S4, blocks B8/B9; test set drawn, B1 running) | 2026-11-01 | `efde40c6c1c9f58c8ad4ff6adeca947f804e2369` | | part of the design tested in the paper (secondary analyses, no claims) |
| A, amendment 2 (exposure-headroom test, block M) | 2026-11-05 | `d8e4498` | | withdrawn as an amendment (2026-11-06); runs as planned analyses outside the design, `PART2.md` |
| A, amendment 3 (replication in a third family, OLMo) | planned | | | waits for a larger GPU and the final code commit; no OLMo test-set episode has been run |
| B (representation) | not frozen | | | |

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

The instance clock is UTC (the test-set commit made on the instance carries `+0000`).

**What this record establishes.** Commit dates are written by the committing machine, and the repository was private
during the study, so the dates were not publicly observable when they were made. They show the order the author
recorded; they are not an independent timestamp. The manuscript says so and calls the tests pre-specified.

The post hoc analyses of 2026-11-06 to 2026-11-09, the dropped S4 Tier-2 coding and the submission checks of
2026-12-10 are logged in `DESIGN.md` §17; none is a pre-specified test.

Any change to Paper A after the freeze goes in `DESIGN.md` §17 (deviations log) with its date, reason and expected effect.
