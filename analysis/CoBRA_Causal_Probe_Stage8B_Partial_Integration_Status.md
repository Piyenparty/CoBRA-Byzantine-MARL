# CoBRA Stage 8B — Partial Integration & Evidence Status (2026-12-15)

## Research status

**PARTIAL; Stage 8B acceptance NOT achieved.** This branch deliberately preserves limited, locally tested, observable-only Stage 8 code without claiming a real CoBRA smoke test, new independent Seed Pilot, full regression suite, actual causal auditing, or Stage 9 fixed-FPR evaluation.

## Verified provenance

- Original base branch: `research/stage7-ranking-generalization`, SHA `413a647165c1358a0737a1723ea7e3d7dbbdbb78`.
- Remote `main` during check: `f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f`.
- New research branch: `research/stage8-candidate-coverage`.
- This remote branch was created from Stage 7 via the GitHub connector.
- The active execution container had no existing local checkout or `.git`; `git ls-remote` failed with `Could not resolve host: github.com`. The GitHub connector could read source and create a branch/commits, but it was not a runnable local CoBRA workspace.

## Files preserved on this branch

- `pymarl2_BC/src/causal_stage8.py`: S0 original Stage 7 candidate/ranking, S1 global distance, S2_e1/e2 expansion and S3 seeded random planner. **This source was verified byte-for-byte by Git blob SHA** against the staged Stage 8B Integration Kit: `8d9408143031494cdd7d264c8dfae251a132c7c8`.
- `pymarl2_BC/src/causal_stage8b.py`: standalone observable event/seed-level aggregation helpers, with no QMIX integration claimed.
- `pymarl2_BC/src/test_stage8b_integration_partial.py`: five standalone tests for S0, expansion, label isolation, repeated submissions per training seed, and empty pools.

## Tests performed in isolated container (NOT full repository)

The existing user-provided Stage 8B Integration Kit was unpacked and independently tested:

`PYTHONPATH=pymarl2_BC/src python -m unittest -v test_causal_stage8 test_causal_stage8b test_causal_stage8b_pilot_mock`

Result: **18 tests passed**, including **2 mock pilot tests**. Mock results are synthetic and do not constitute independent QMIX pilot events.

Additional isolated tests for the partial integration module:

`PYTHONPATH=pymarl2_BC/src python -m unittest -v test_stage8b_integration_partial`

Result: **5 tests passed**.

Not performed: original Stage 5–7 tests in complete checkout, real QMIX/Stag Hunt/Advanced Attack smoke, true full-JSON runner regression under the full original environment, historical seed audit, freeze for a new cohort, real 2–4 seed pilot, per-strategy Tier 1 timing, end-to-end Go/PBFT verification.

## Historical retrospective (previously computed, NOT new evidence)

From previously viewed 16 Stage 7 submission events:

| Method | Candidate malignant coverage | Top-1 audit hits | Top-2 audit hits |
|---|---:|---:|---:|
| S0 | 11/16 | 10/16 | 11/16 |
| S1 | 16/16 | 14/16 | 16/16 |
| S2_e1 | 16/16 | 14/16 | 16/16 |
| S2_e2 | 16/16 | 14/16 | 16/16 |

The data was used in developing Stage 8; these are not independent held-out results. Candidate inclusion and audit ranking are not malicious classification Recall or FPR. No conclusion that Hybrid improves over Global Distance follows from these counts.

## Blocker and next action

1. On a complete Windows/WSL CoBRA checkout, review uncommitted work before pulling/cherry-picking this branch. Do not overwrite local work.
2. Complete integration of the accompanying Stage 8B Integration Kit (remaining runners/fixtures/tests), inspect `scan()` compatibility and execute Stage 5–8 regression.
3. Run original full event historical regression and a real short, non-scored smoke test.
4. Review **all** Stage 1–7 used training seeds, including local unpushed experiment records. Set `verified_all_stage1_to_stage7=true` only with traceable evidence.
5. Freeze a protocol, then execute at most 2–4 truly new short pilot seeds. Save failure details. Separate seed and submission statistical units.
6. Commit and push validated compact results to this research branch. Do not merge into `main`.

**Stage 8B validation status: NOT PASSED. Stage 9 readiness: NOT established.**
