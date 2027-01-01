# S4 autonomous progress (digital twin)

Working record for the owner's 2026-12-21 authorization to complete S4 within the research constraints
(research doc `docs/research/S4_DIGITAL_TWIN.md` 13.15). Update after every milestone. Never mark work
complete that is not merged and verified.

## Overall status (2026-12-22)

| Milestone | State | Branch / PR | Head |
| --- | --- | --- | --- |
| 2b.3 input builder and split policy | **merged** (audited, owner-approved) | PR #29, merge `5f14b58` | `822b137` |
| 2b.4 energy and peak KPIs | **merged** (audited, owner-approved) | PR #30, merge `945feec` | `0ac7e8b` |
| 2b.5 in-memory orchestrator | **merged** (audited at `2724d7a`; F1 fixed in `d55074b` and N1 in `6ab7f17`, each re-audited; owner-approved) | PR #31, merge `dd2fc6e` | `6ab7f17` |
| 2b.6 real-data runs | **blocked**: real-building execution paused (13.8, 13.15 part 3) | — | — |
| R4–R7 remediation | **blocked**: real-data experiments and open research decisions (13.8) | — | — |

`main` is `dd2fc6e` (2b.3, 2b.4 and 2b.5 merged, each verified on merged `main`; full suite after #31:
2,556 passed, 3 skipped, 0 failed). Full merge SHAs and the audit follow-up register: research doc 13.19.
This completes the authorized synthetic-only engineering (2b.1–2b.5). It is not research or real-world
validation: real-building execution stays paused, the production manifest is empty, the allowlists are
`("m2", "m2.1")`, V11 is the latest migration, and no intervention effect or energy saving is claimed.

## Decisions in force (research doc 13.15)
D4 option A; D-2b3-2 to D-2b3-13 as recommended; T2; D-2b3-11 not approved (no SET_SETPOINT in tests,
and the 2b.5 engine refuses SET_SETPOINT). D9 unapplied; D14 and D-ENV deferred; S2 comfort, stored heat,
persistence, HTTP routes, contract changes, manifest entries and allowlist changes not authorized.

## Files
- 2b.3: `ml-services/digital-twin/twin/scenario_split.py`, `twin/scenario_inputs.py`,
  `tests/test_scenario_split.py` (74), `tests/test_scenario_inputs.py` (104).
- 2b.4: `twin/scenario_kpis.py`, `tests/test_scenario_kpis.py` (54).
- 2b.5: `twin/scenario_engine.py`, `tests/test_scenario_engine.py` (46 with the F1 and N1 tests).
- Docs: research doc 13.15 (authorization, decisions, 2b.3 record), 13.16 (2b.4), 13.17 (2b.5), 13.18
  (blocked items), 13.19 (merge record and audit follow-up register); `PROJECT_STATUS.md`.

## Test results (macOS arm64, Python 3.12.13; Linux not tested)
- 2b.3 head `822b137`: 2b.3 tests 178 passed; full digital-twin suite 2,457 passed, 2 skipped, 0 failed.
  Mutations 36/41 caught (survivors masked by another invariant or unreachable).
- 2b.4 head `0ac7e8b`: full suite 2,510 passed, 3 skipped (platform `longdouble`), 0 failed. Mutations
  23/24 caught (one equivalent).
- 2b.5 head `2761704`: full suite 2,546 passed, 3 skipped, 0 failed. Mutations 22/23 caught (survivor duplicates guard
  rule C7).
- 2b.5 audit of `2724d7a`: 36 engine tests; full suite 2,546 passed, 3 skipped. Mutations 29/37 (8 survivors:
  3 equivalent, 5 test gaps F2–F6). Finding F1 (Medium): `simulate` did not check that the loaded inputs
  have the request's start and exactly the zones to simulate; through the `loader` seam another start was
  accepted and a missing zone without a power model gave an empty UNAVAILABLE result.
- F1 fix (2026-12-22, `d55074b`): `simulate` also requires `inputs.start == request.start` and `set(inputs.zones) ==
  set(simulation_zones(...))`, else the existing broken-invariant `AssertionError` (fixed message) before
  any simulation or KPI. 9 new tests (another start x2, relabelled start, missing zone x3, extra zone,
  missing zone without power model, matching pass-through equals the default path): engine tests 45
  passed; the 8 refusal tests fail on the old engine. Implementer's F1 mutations 8/8 caught (each check removed, both
  removed, one-sided zone checks, action-zones-only, start by day, empty inputs ignored). Valid-path
  outcomes identical before and after on 5 requests (scratch per-field digests; only the session-trained
  model version strings differ between test sessions). Full digital-twin suite 2,555 passed, 3 skipped,
  0 failed (2,546 + 9).
- Re-audit of the F1 head `d55074b` (independent, read-only): pass with non-blocking findings. N1 (Low):
  no test substituted one zone for another with the same count, so a count-only zone check survived its
  mutation run (10/11 caught); N2 (info): the "8/8" above was the implementer's own mutant set only.
- N1 fix (2026-12-22, `6ab7f17`, test only; production code unchanged from `d55074b`): one test where, without a
  power model, the loader returns real inputs for z-2r in place of the requested z-1r (same count); it is
  refused with the fixed message before any simulation or KPI. It fails on the old engine (`2724d7a`: did
  not raise) and passes on the fixed one, and it is the only test that kills the count-only mutant. Engine
  tests 46 passed; full digital-twin suite 2,556 passed, 3 skipped, 0 failed. Implementer's mutations of
  the F1 check 9/9 caught (the earlier 8 plus count-only).
- Re-audit of `6ab7f17` (independent, read-only): pass, no findings; its own F1 mutants 10/10 caught.
  These (46 tests, 2,556 / 3 / 0) are the final 2b.5 figures; PR #31 merged as `dd2fc6e`.
- Mutation scripts live in the session scratchpad only (not committed).

## Commands
- Tests: `cd ml-services/digital-twin && ../.venv/bin/python -m pytest -q -p no:cacheprovider` (Docker).
- Commit identity: `git -c user.email=143314014+junaidzakee@users.noreply.github.com commit`.

## Next action
PRs #29, #30 and #31 are merged; the status reconciliation (#30 audit F1, #31 audit F7) is the docs-only
PR `docs/twin-m3-stage2b5-closure`. Remaining steps need the owner:
1. Audit follow-ups (research doc 13.19; none blocks): PR #29 audit F1 (frozen `data.py` message repeats
   the building id; deferred, needs a frozen-module authorization), F2 (unknown zone reported as
   insufficient history; open, optional), F3 (one mapping problem refuses the building; noted, by design),
   F4 (mutation scripts not committed; open, process). Optional, open: PR #30 audit F2 (64-zone limit test), F3 (zero-step test on its
   own), F4 (per-step |P| energy wording; docs resolved, module docstring unchanged), F5 (longdouble / Linux limitation); PR #31 audit F2–F6 (model
   versions, a power zone without a controller, a step-count mismatch, capability notes, the pairing id
   type check on its own). Each needs its own owner approval; none blocks.
2. Blocked until separately approved: 2b.6 real-data runs, R4–R7, S2 comfort, stored heat, D14, D-ENV,
   persistence, CLI/HTTP/contracts (M4), SET_SETPOINT execution (research doc 13.18).
