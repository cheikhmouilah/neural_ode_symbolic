# Audit of the repository's preregistration chronology

This note records what the Git history currently supports. It does not alter the original declarations in `PREREGISTRATION.json`.

| Event | Declared / recorded time (UTC) | Evidence and interpretation |
|---|---:|---|
| Declared freeze time | 2026-11-11 20:24:05 | Value stored in `PREREGISTRATION.json`; a declared field, not itself a Git timestamp or independent public timestamp |
| Initial ledger commit | 2026-11-22 08:02:25 | Commit `1fd1a41b7748fc7fcea9c218e935d5bd1d71bb17`; first Git commit adding `PREREGISTRATION.json` |
| First amendment commit | 2026-11-22 08:06:36 | Commit `3bd3962ef558bbe3a0345abf2776b8fbee5e63b0`; adds the 40% dropout criterion and erythroid dataset |
| Drop60 results commit | 2026-11-22 08:45:12 | Commit `df187ac4d4c337ca621f4b932d1769f0435c056e`; message records completion of 60% dropout five-seed runs |
| Second amendment declared time | 2026-11-22 14:58:13 | UTC field in the ledger |
| Second amendment Git commit | 2026-11-22 14:59:01 | Commit `41d51e5e59078b8f00cbc658568fe4b71737ef33`; records 40%/60% variants and erythroid dataset |

## Consequences for reporting

1. The manuscript must not say that the ledger was committed to Git on 11 November 2026. The repository supports a declared freeze timestamp of 11 November and a first Git commit on 22 November.
2. The 40% dropout advantage criterion appears in the first amendment. The reported means are 0.212 for distillation and 0.246 for direct finite differences. The criterion required distillation to exceed the latter by more than 0.05; it was not met.
3. The Git commit recording the 60% five-seed runs predates the second amendment that records the 60% variant. The 60% results must therefore be described as post-hoc exploratory, not as pre-specified by that second amendment.
4. Git commit metadata is not an independently trusted timestamping service. The project is internally versioned, not externally time-stamped.

