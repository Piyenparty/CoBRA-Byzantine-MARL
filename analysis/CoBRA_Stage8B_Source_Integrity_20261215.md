# CoBRA Stage 8B — Frozen Source Integrity Fix (2026-12-15)

**Research status: PARTIAL. Stage 8B NOT accepted. Real independent training-seed Pilot: 0.**

## Why this change was necessary

Stage 7's frozen protocol `pymarl2_BC/results/stage7/causal_stage7_protocol.json` explicitly records external source files:

- Bridge: `pymarl2_BC/src/learners/bc_bridge.py`, SHA-256 `dba515520cfd1399506fa9dac46be4d19a79bba52b537552e44e1600a0dba2ea`.
- HDBSCAN: `biscotti/DistSys/our_defense_aggregator.py`, SHA-256 `74cdb2e77fc22b4edad22447211cb5dcff5fc9606ef905a945f8819515a23510`.
- Entire Stage 7 protocol SHA-256: `99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783`.

Before this change, `run_stage8b_integrated.py::_source_hashes()` did not include those two critical files, and the `pilot` check did not compare the actual Python/PyTorch/NumPy/scikit-learn runtime against the frozen versions.

## Changes made

1. `pymarl2_BC/src/run_stage8b_integrated.py`: read the **original Stage 7 protocol bytes**, check its pinned SHA-256, and load its complete `source_sha256` manifest; hash ALL original Stage 7 source paths plus Stage 8B planner/runner dependencies. Refuse missing files or mismatched original source hashes. Do not substitute a diagnostics-modified filter silently.
2. At protocol freeze and pilot, require the original external Bridge/Filter file bytes to match the Stage 7 reference. If exact original sources are unavailable, **fail closed**. A future, separately reviewed controlled-equivalence protocol is required if using a compatibility-modified implementation instead.
3. Capture actual Python/PyTorch/NumPy/scikit-learn versions at freeze and reject a pilot if those versions differ.
4. Add `pymarl2_BC/src/test_stage8b_frozen_source_guard.py`: synthetic, isolated tests cover inclusion of Bridge and filter in the manifest, changed/missing files, changed Stage 7 protocol, changed runtime, and blocking the pilot **before capture** when provenance changes.

No QMIX, Advanced Attack, HDBSCAN, PBFT, Stake, Go consensus or official Stage 1–7 output has been modified. `main` was not modified.

## Real execution and verification performed THIS turn

Environment: isolated ChatGPT Python, **NOT** the user's Windows/WSL repository.

- Python `3.13.5`; PyTorch `2.10.0+cpu`; NumPy `2.3.5`; scikit-learn `1.8.0`.
- Command: `PYTHONPATH=pymarl2_BC/src python -m unittest -v test_causal_stage8 test_causal_stage8b test_causal_stage8b_pilot_mock test_stage8b_integration_partial test_stage8b_integrated_offline test_stage8b_frozen_source_guard`.
- Result: **33 tests run / 33 passed / 0 failed**. These are isolated unit tests, **including 2 historical mock pilot tests**. Generated mock messages such as `PILOT: 2/2 verified` are **NOT real QMIX Pilot results**.
- The tested runner Git blob SHA is `bd16bb2bb9c20c922dde9190a41f0396fca4405e`. The tested source-guard test Git blob SHA is `24896cef5b9284eed7bbc63503a2742ec119be0f`. Both were verified against the newly committed GitHub branch versions.
- In the uploaded prior Linux CPU evidence directory, `analysis/stage8b_20261215_cpu/`, earlier **45 tests** and a real short smoke were reported, but **NOT rerun here**. That smoke used a modified HDBSCAN diagnostics implementation with a different SHA and lacks a same-input controlled equivalence comparison.

## Not completed / STOP conditions

- Cannot inspect user's local `git status`, unpushed files, original Bridge/HDBSCAN bytes, or Conda/WSL runtime through this GitHub-connected session.
- **No** real Stage 5–8 full checkout regression was executed in this turn.
- **No** same-input original-vs-modified HDBSCAN decision equivalence was demonstrated.
- Historical Training Seed audit remains `verified_all_stage1_to_stage7=false`; do NOT override it based on the 29 previously published seeds alone.
- **No** Frozen Protocol was approved for new research, and **no** 2–4 new Seed Pilot was executed.
- **No** Tier-1 comparison demonstrating S2_e1 is cheaper than global S1; candidate pool size does not establish CPU cost.
- Stage 9 readiness **not established**.

## Next required Codex actions (in the user's actual Windows/WSL working tree)

1. Read `git status -sb`, `git branch -vv`, `git diff`, `git diff --cached`, `git stash list`, and review all untracked/ignored historical files before merging remote changes. Protect the local work.
2. Fetch the current `research/stage8-candidate-coverage` head and inspect this source integrity fix. Check actual Bridge and HDBSCAN SHA-256 bytes against the Stage 7 protocol. Recover originals only in isolated worktrees; do not overwrite existing third-party code.
3. If a modified diagnostics filter is the only option, prove decision equivalence using identical Q input (Labels, Accepted/Rejected, Safe Reference, Thresholds, Replacement, Candidate Generation) and explicitly design/review an alternate frozen protocol rather than bypassing the guard.
4. Run Stage 5–8 full tests, full Stage 7 JSON regression, and a real QMIX Stag Hunt Advanced Attack smoke with the selected local environment. Save actual logs and source hashes.
5. Review **all** historical seeds, including local unpushed runs; only then approve and freeze 2–4 truly unseen seeds. The freeze guard intentionally refuses incomplete provenance.
6. Execute only the short frozen-seed Pilot, and record every success/failure, all S0/S1/S2/S3 fixed-budget metrics, and actual time. Commit/push compact evidence to the research branch. Do not merge `main`.

**Final validation: PARTIAL / NOT PASSED.**
