# Restructure progress

Branch: `restructure/2026-12-06` (from `main` at 04caf9c). Design: [ARCHITECTURE.md](../ARCHITECTURE.md).
Design approved 2026-12-06. Plan approved 2026-12-06.

Every step is one commit. After each: the full suite (`pytest -q -m "slow or not slow"`, about 16 min
with fixtures) and `ruff check src tests examples validation`. A red step is reverted, not patched.
Nothing is pushed: every push to `main` publishes to PyPI.

## Phase 4: migrate

- [x] 1. **Characterization tests.** `tests/test_characterization.py` + `tests/snapshots/`. For each of the six
      solvers, three small runs: a mild one with history and report, one with `storeHistory=False`
      (or `writeReport=False` where there is no history switch), and a hot one above melting and the
      ablation threshold at 1 MHz, which also raises `Ndiff`. Pins stdout, the report text (XY table
      kept as row count plus first and last rows), every `warnings.warn` message, and the results dict
      (key order exact; scalars, strings and array shape/sum/min/max). Numbers compare to the last
      printed digit plus 1e-6 relative, so CI on another OS does not flake. Timestamps, wall times and
      the temp path are masked. `LASERTTM_UPDATE_SNAPSHOTS=1` rewrites the snapshots.
      Commit: `test: characterize every solver's output before restructure`.
- [x] 2. **Dependency rules as a test.** `tests/test_architecture.py`: rules 1, 3, 4, 5, 6 of ARCHITECTURE.md,
      parsed with `ast`, plus `__init__._SOLVER_EXPORTS` and `__all__` against `runtools._REGISTRY`.
      The code already satisfies every rule, so the test enforces from the start instead of warning.
      Transformation: Add Fitness Test.
- [x] 3. **Remove the unused `noqa: DTZ005`** in `reporting.py:106` so `ruff check` passes.
      Transformation: Remove Dead Suppression.
- [x] 4. **One `trapezoid` shim.** `surface_point.py`, `depth_profile.py`, `single_pulse.py` import
      `physics.trapezoid` and drop their copies. Transformation: Consolidate Duplicate.
- [x] 5. **Inline the `_INV_THRESHOLD_K` aliases** in `depth_profile.py` and `inversion_quantifier.py`;
      use `physics.INV_THRESHOLD_K`. Transformation: Inline Alias.
- [x] 6. **`config.is_empty`.** Extract the empty test from `get_cfg_field`; `schema.py` uses it and drops
      `_is_empty`. Transformation: Extract Function, Consolidate Duplicate.
- [x] 7. **`physics.peak_fluence(pulse_energy, spot_radius)`.** Extract `2 Ep / (pi w^2)` from `derive_laser`;
      `schema._derived` calls it (imported inside the function). Transformation: Extract Function.
- [x] 8. **schema uses `physics.matlab_round` and `physics.coast_substeps`.** Three `_matlab_round` call sites
      and the substep count in `_coast_fourier`; `_matlab_round` goes. Same arithmetic, so the same
      integers. Transformation: Consolidate Duplicate.
- [x] 9. **`physics.coast_steps_diagnostics(n_from, n_to, substeps)`**, a list (empty when not raised). The `coast_steps_raised` notice from
      `surface_point.py`, `depth_profile.py`, `radial_profile.py` (the radial wording says "depth
      substeps"). Transformation: Extract Function.
- [x] 10. **`reporting.plot_switches(cfg, d, store_history=True)`.** The `makePlots`/`saveFigures` resolution
      and the "storeHistory=False: time-history figures disabled." notice from `surface_point.py`,
      `depth_profile.py`, `radial_profile.py`, `single_pulse.py`, `inversion_quantifier.py`.
      `scanning_beam` resolves plots differently and keeps its own. Transformation: Extract Function.
- [x] 11. **`reporting.results_envelope(...)`.** The 15 keys every solver opens its results with
      (`solver` ... `absorbedFluence_J_m2`), from `surface_point.py`, `depth_profile.py`,
      `radial_profile.py`, `single_pulse.py`, `scanning_beam.py`. Key order unchanged; the solver
      spreads it first. `inversion_quantifier` takes these values from the depth results with
      fallbacks and keeps its own. Transformation: Extract Function, Consolidate Duplicate.

Dropped while planning, since each would replace a one- or two-line pattern with a call of the same size:
`reporting.report_path` and `materials.ablation_threshold`. ARCHITECTURE.md updated to match.
No dead code was proven unused, and no import path moves, so there are no re-exports to remove.

## Phase 5: lock it in

- [x] 12. `tests/test_architecture.py` also bans what was removed (plus the storeHistory figure notice outside `reporting`): a `trapezoid` shim outside `physics`,
      a `"contractVersion"` literal outside `reporting` and `inversion_quantifier`, a
      `"coast_steps_raised"` literal outside `physics`.
- [x] 13. Point `AGENTS.md` at `ARCHITECTURE.md` ("Read ARCHITECTURE.md before adding code").
      CI already runs the whole suite, so the architecture test runs on every push and pull request.

## Phase 6: verify and report

- [x] 14. Re-measure against `metrics-start.json`, re-read the full diff against `main`, write `LOG.md`,
      report. Leave the branch unpushed for review.

## Notes

- Not in scope, owner decisions: `assert nz >= 3` to `ValueError` (changes the exception type); the
  `surface_point` crash with `saveFigures=True, writeReport=False` (a bug fix, separate commit);
  splitting the solver functions into phases (revisit after step 11).
- Found during step 6, pre-existing: after anything imports the submodule `laserttm.inversion_quantifier`
  (`runtools.get_solver` does), `from laserttm import inversion_quantifier` returns the module, not the
  function, because the package attribute and the submodule share a name. The suite passed only by test
  order; commit 0222ff8 makes the characterization test restore the attribute. Fixing the package is a
  behavior change for the owner to decide.
