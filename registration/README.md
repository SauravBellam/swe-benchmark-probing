# Registered text

`DESIGN_registered.md` and `FAILURE_CODEBOOK_registered.md` are byte-identical copies of `DESIGN.md` and
`FAILURE_CODEBOOK.md` at commit `7ab601b` (2026-11-03 19:39 UTC), the text that the OSF registration reproduces.

| File | MD5 (as printed in the registered document) |
|---|---|
| `DESIGN_registered.md` | `7412f59d5e1cc7be0f8369d57360d9f2` |
| `FAILURE_CODEBOOK_registered.md` | `648973e1431aada171ec903e598f0c24` |

SHA-256 of the registered document (the PDF attached to the registration):
`9c24eee422b635c3bf95e49ef4d72d02ba9f1245715a745528f84d16acf163ac`

The registration itself is public and names its author, and its attached PDF cannot be changed, so the link is
withheld while the paper is under anonymous review. Check with `md5sum registration/*_registered.md`.

`DESIGN.md` at the repository root is the same design with later entries added to its deviations log (section 17);
no hypothesis, test or criterion differs.

## Timeline (UTC)

| Time | Event | Source |
|---|---|---|
| 2026-10-28 20:41 | design frozen (first version) | commit `2879057` |
| 2026-10-28 21:05 | H4 and the placebo arm added; refrozen | commit `d6e2541` |
| 2026-10-31 20:09 | refrozen for a one-GPU platform (the registered design) | commit `e53529b` |
| 2026-11-01 04:16 | test tasks drawn and committed on the instance; first episode starts | commit `d334ed3`; job log |
| 2026-11-01 19:26 | amendment 1 committed while the main runs were in progress | commit `efde40c` |
| 2026-11-03 16:28 | last block of the main runs ends | `results/paperA/part1_B1-B7/logs/jobs_B1-B7.jsonl` |
| 2026-11-03 16:28-16:43 | automatic analysis job (`REPORT`) writes its output | same log |
| 2026-11-03 19:41 | OSF registration submitted | OSF record |
| 2026-11-03 19:48 | first commit that reports results | commit `2a4d652` |
| 2026-11-09 06:31 | update to the registration submitted: amendment 3, replication in a third model family (OLMo); filed after the B1-B9 results were read, before any OLMo run | OSF record |

The instance clock is UTC (the test-set commit made on the instance carries `+0000`).

## Errors in the registration form

The registration is a form plus the attached design document. The design document is the frozen text; the form's
free-text answers summarise it and contain errors that cannot be corrected after registration:

1. The data-status field selects "data does not yet exist"; the main runs had finished (another answer on the
   same form says so).
2. One answer describes the first run as on "500 verified" SWE-bench tasks; the test tasks are outside Verified.
3. The form gives 155 source repositories for the post-release tasks; 155 had an eligible pull request and the 300
   drawn tasks come from 123.
4. The form says episodes ending on a server error are excluded from scoring; the design document does not, and
   the frozen code scores them 0. Sensitivity: `results/paperA/revision/submission_checks.json`, key `error_rule`.
