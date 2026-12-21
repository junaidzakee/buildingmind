# S4 autonomous progress (digital twin)

Working record for the owner's 2026-12-21 authorization to complete S4 within the research constraints
(research doc `docs/research/S4_DIGITAL_TWIN.md` 13.15). Update after every milestone. Never mark work
complete that is not merged and verified.

## Overall status (2026-12-21)

| Milestone | State | Branch / PR | Head |
| --- | --- | --- | --- |
| 2b.3 input builder and split policy | implemented, in review, **not merged** | `feat/twin-m3-stage2b3-inputs`, PR #29 → `main` | `822b137` |
| 2b.4 energy and peak KPIs | implemented, in review, **not merged** | `feat/twin-m3-stage2b4-kpis`, PR #30 → PR #29's branch | `0ac7e8b` |
| 2b.5 in-memory orchestrator | implemented, in review, **not merged** | `feat/twin-m3-stage2b5-engine`, PR #31 → PR #30's branch | `2761704` |
| 2b.6 real-data runs | **blocked**: real-building execution paused (13.8, 13.15 part 3) | — | — |
| R4–R7 remediation | **blocked**: real-data experiments and open research decisions (13.8) | — | — |

Nothing has been merged in this effort. `main` is still `88a65a2`.

## Decisions in force (research doc 13.15)
D4 option A; D-2b3-2 to D-2b3-13 as recommended; T2; D-2b3-11 not approved (no SET_SETPOINT in tests,
and the 2b.5 engine refuses SET_SETPOINT). D9 unapplied; D14 and D-ENV deferred; S2 comfort, stored heat,
persistence, HTTP routes, contract changes, manifest entries and allowlist changes not authorized.

## Files
- 2b.3: `ml-services/digital-twin/twin/scenario_split.py`, `twin/scenario_inputs.py`,
  `tests/test_scenario_split.py` (74), `tests/test_scenario_inputs.py` (104).
- 2b.4: `twin/scenario_kpis.py`, `tests/test_scenario_kpis.py` (54).
- 2b.5: `twin/scenario_engine.py`, `tests/test_scenario_engine.py` (36).
- Docs: research doc 13.15 (authorization, decisions, 2b.3 record), 13.16 (2b.4), 13.17 (2b.5), 13.18
  (blocked items); `PROJECT_STATUS.md`.

## Test results (macOS arm64, Python 3.12.13; Linux not tested)
- 2b.3 head `822b137`: 2b.3 tests 178 passed; full digital-twin suite 2,457 passed, 2 skipped, 0 failed.
  Mutations 36/41 caught (survivors masked by another invariant or unreachable).
- 2b.4 head `0ac7e8b`: full suite 2,510 passed, 3 skipped (platform `longdouble`), 0 failed. Mutations
  23/24 caught (one equivalent).
- 2b.5 head `2761704`: full suite 2,546 passed, 3 skipped, 0 failed. Mutations 22/23 caught (survivor duplicates guard
  rule C7).
- Mutation scripts live in the session scratchpad only (not committed).

## Commands
- Tests: `cd ml-services/digital-twin && ../.venv/bin/python -m pytest -q -p no:cacheprovider` (Docker).
- Commit identity: `git -c user.email=143314014+junaidzakee@users.noreply.github.com commit`.

## Next action
All authorized implementation is done. Remaining steps need the owner:
1. Review and merge PR #29 (2b.3) into `main`; then retarget PR #30 (2b.4) to `main`, review, merge; then
   retarget PR #31 (2b.5) to `main`, review, merge. Use merge commits, `--match-head-commit`, keep branches.
2. After each merge: fast-forward local `main`, run the full suite on merged `main`, and record the merge
   SHA in `PROJECT_STATUS.md` (separate docs PR, as before).
3. Blocked until separately approved: 2b.6 real-data runs, R4–R7, S2 comfort, stored heat, D14, D-ENV,
   persistence, CLI/HTTP/contracts (M4), SET_SETPOINT execution (research doc 13.18).
