# CoBRA Stage 8B — 2026-12-15 Partial Execution and Integration Status

**Status: PARTIAL, Stage 8B Validation NOT PASSED.**
This is a versioned progress and failure report, NOT independent pilot evidence.

## Verified version and scope

- Branch: `research/stage8-candidate-coverage`.
- Baseline: Stage 7 `413a647165c1358a0737a1723ea7e3d7dbbdbb78`.
- `main` was not modified.
- The remote branch now includes the Stage 8 observable planner, Stage 8B seed-clustered offline analysis, a new `freeze`/`smoke`/`pilot` entrypoint (`pymarl2_BC/src/run_stage8b_integrated.py`), two isolated tests, and an explicitly *unverified* historical seed inventory.
- GitHub writes were performed through the connected GitHub interface and the branch ref was checked. They **do not** demonstrate integration into the user's Windows/WSL local working tree, which was not available to this execution environment.

## Local tests actually executed

Staging work directory: a standalone copy of the earlier Stage 8B Integration Kit plus the exact new remote runner/tests.

Command:

```bash
PYTHONPATH=pymarl2_BC/src python -m unittest -v \
  test_causal_stage8 test_causal_stage8b \
  test_causal_stage8b_pilot_mock test_stage8b_integration_partial \
  test_stage8b_integrated_offline
```

**28 tests passed, 0 failed, in an isolated Python environment**, including *mock* scan/capture flows. This is NOT a complete CoBRA Regression/Smoke Test. The runner source Git blob was compared with the version under test after its final changes. The runner's prototype `freeze` refuses an unverified seed manifest or dirty Git worktree and the new offline test covers historical manifest changes after freeze.

Current test environment: Python 3.13.5; installed PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0. The published Stage 7 used different pinned versions. This environment does not establish reproducibility of Stage 7 QMIX computation.

### Attempted real smoke

A genuine invocation of the new smoke CLI was attempted:

```bash
PYTHONPATH=pymarl2_BC/src python pymarl2_BC/src/run_stage8b_integrated.py \
  smoke --seed 67 --agent-id 0 \
  --output-dir local-runs/stage8b-real-smoke-attempt-20261215
```

**FAILED before QMIX execution** with `ModuleNotFoundError: No module named 'run_causal_stage5'`. The isolated container has the Integration Kit but not the full CoBRA runtime checkout and required Bridge/HDBSCAN. This was an environment/source availability failure, not an Algorithm Result. **No actual QMIX smoke was performed.** Original Stage 5–7 tests were not executable in the isolated kit for the same reason.

## Historical full GitHub event JSON cross-check (NOT new training)

Read `pymarl2_BC/results/stage7/causal_stage7_submission_events.json` from original Stage 7 SHA through GitHub:

- Source blob: `89e7a254e56363d9acf742812c894a0e5df2b479`.
- Protocol hash: `99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783`.
- 16 original submission events.

A direct read-only cross-check of candidate/ranking observables and held-out-from-planning labels confirmed:

| Strategy | Candidate Coverage | Top-1 audited malicious | Top-2 audited malicious | Benign candidate inclusions |
|---|---:|---:|---:|---:|
| S0 original | 11/16 | 10/16 | 11/16 | 94/112 |
| S1 global distance | 16/16 | 14/16 | 16/16 | 112/112 |
| S2_e1 hybrid +1 | 16/16 | 14/16 | 16/16 | 97/112 |

This is **direct JSON analysis**, not the complete CoBRA Python full-event regression on a user-local checkout. Historical samples guided strategy design and are not independent test evidence. No new Detection Recall/FPR or causal effects were measured.

## Historical seeds

`analysis/stage8b_historical_seeds_PRELIMINARY.json` records known earlier seeds for investigation. **`verified_all_stage1_to_stage7=false`** because the user's unpushed Windows/WSL local records and full source histories cannot be checked here.

No new independent Training Seed was chosen, frozen or executed. Do NOT set that flag to true without a provenance audit.

## What was NOT completed

1. User-local CoBRA checkout integration and diff review.
2. Stage 5–7 (and full Stage 8) regression in the original pinned runtime.
3. True QMIX/Stag Hunt/Advanced Attack smoke.
4. Local historical seed audit and validated frozen protocol.
5. Real 2–4 fresh Seed pilot, per-strategy end-to-end audit time, and original consensus tests.
6. New independent performance evidence and Stage 9 readiness validation.

## Required Codex next steps on user's Windows/WSL working tree

Before switching branches, inspect local uncommitted/unpushed changes with `git status`, `git diff`, `git branch -vv`. Fetch origin and compare local work against this Stage 8 branch. Preserve local changes; no reset/clean/overwriting.

In a complete, stable checkout with dependencies and original HDBSCAN Bridge:

1. Verify that source, tests and runner on this branch can import the original `run_causal_stage5.scan` and `run_causal_stage6.plan_event`.
2. Execute Stage 5–8 tests and compare historical Stage 7 JSON **using the Python runner**, not only compact fixtures.
3. Run real `run_stage8b_integrated.py smoke --seed 67 --agent-id 0 --output-dir <new-unique-dir>` (development smoke is not scored).
4. Review ALL historical local Training Seeds and save the verified source manifest with evidence, including unpushed histories.
5. Before fresh trials, Commit tested code, then freeze with **2–4 previously unused seeds** and fixed malicious ID mapping. Only afterward run the real short pilot, saving both successes and failures.
6. Preserve compact results with Source SHA/Config/Protocol/Seed IDs on this research branch; do not modify `main`.
7. Report actual S0/S1/S2/S3 Top-K hits, denominator definitions and wall times; do NOT claim candidate pool size is causal audit cost.

**Stage 8B Validation: NOT PASSED. Stage 9: NOT AUTHORIZED by these results.**
