# Freeze record

| Paper | Frozen | Commit | Tag | OSF |
|---|---|---|---|---|
| A (behaviour) | 2026-10-28 | `28790578ccc0e23b5db89ae580307ef20ca2357f` | `paper-a-freeze` | superseded by v3; not registered separately |
| A, v2 (H4 placebo amendment, before any data) | 2026-10-28 | `d6e25419dc7d003179e42fe250388ca04ea13d23` | `paper-a-freeze-v2` | superseded by v3; not registered separately |
| A, v3 (platform: one RTX PRO 6000; probing moved to Paper B; before any data) | 2026-10-31 | `e53529b4f487daa99bac631063c36040d1a3f21a` | `paper-a-freeze-v3` | registered on OSF together with amendment 1 (one registration, 2026-11-03) |
| A, amendment 1 (secondary analyses S1–S4, blocks B8/B9; test set drawn, B1 running, no output read) | 2026-11-01 | `efde40c6c1c9f58c8ad4ff6adeca947f804e2369` | | registered on OSF 2026-11-03 (registered text: `DESIGN.md` and `FAILURE_CODEBOOK.md` at `7ab601b`); link withheld during anonymous review |
| A, amendment 2 (exposure-headroom test, block M) | 2026-11-05 | `d8e4498` | | withdrawn before registration (2026-11-06); runs as the unregistered explanatory part, `PART2.md` |
| A, amendment 3 (replication in a third family, OLMo) | registered on OSF as an update to the registration, submitted 2026-11-09 06:31 UTC (per the OSF record) | | | waits for a larger GPU and the final code commit; no OLMo test-set episode has been run |
| B (representation) | not frozen | | | |

**Registration link.** The OSF registration link is withheld while the paper is under anonymous review and will be published here and in the paper on acceptance (or on de-anonymization). Until then the registration is identified by the commits above. Byte-identical copies of the frozen text, their MD5 checksums, the timeline in UTC and the commit record are in `design_freeze/`. **The manuscript no longer presents the study as pre-registered (DESIGN §17, 2026-12-10, third entry)**: the freeze commits are in a repository that was private at the time, and the OSF deposit postdates the main runs and the automatic analysis job.

The revision analyses of 2026-11-06 to 2026-11-09 and the dropped S4 Tier-2 coding are logged in `DESIGN.md` §17; none is a registered test.

Any change to Paper A after this commit goes in `DESIGN.md` §17 (deviations log) with its date, reason and expected effect.
