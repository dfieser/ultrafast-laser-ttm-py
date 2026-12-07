# Restructure log

## 2026-12-06: restructure/2026-12-06 (main 04caf9c -> 1c62221, 15 commits, not pushed)

### Before

A flat package that was already mostly layered (no circular imports, every arrow pointing one way),
with the debt concentrated in two places: the end of every solver's run was written out by hand in
each solver (results envelope x5, Ndiff notice x3, plot switches x5, trapezoid shim x4, threshold
alias x2), and `schema.py` re-derived four physics expressions in `math` to stay standard-library
only. Nothing pinned report text or console output, and nothing enforced the import direction.

### After

The same modules at the same import paths, assigned to five layers in ARCHITECTURE.md (contract,
domain, output, solvers, interface). Each consolidated piece has one home: `reporting.results_envelope`,
`reporting.plot_switches`, `physics.coast_steps_diagnostics`, `physics.peak_fluence`,
`physics.trapezoid`, `config.is_empty`; `schema` calls `physics` for rounding, fluence and coast
substeps. `tests/test_architecture.py` enforces the layer rules and fails if a removed copy returns;
`tests/test_characterization.py` pins console output, report text, warnings and results of all six
solvers. AGENTS.md points at ARCHITECTURE.md.

### Metrics (metrics-start.json -> metrics-end.json)

| | Before | After |
| --- | ---: | ---: |
| ruff findings | 1 | 0 |
| radon average complexity | 5.11 (B) | 4.98 (A) |
| `_depth_profile` / `_surface_point` / `_radial_profile` / `_single_pulse` | 75 / 37 / 21 / 30 | 71 / 33 / 17 / 29 |
| functions graded C or worse | 17 | 17 |
| duplicated blocks (pylint, 6+ lines) | 16 | 11 |
| suppressions in src | 3 | 2 |
| broad `except Exception` | 2 | 2 (both deliberate) |
| circular imports | 0 | 0 |
| line coverage | 74% | 74% |
| package lines | 8,705 | 8,678 |
| tests collected | 226 | 257 |

### Verification

Every commit was checked out on its own and passed `ruff check src tests examples validation docs`
and the test suite:

- Through 23df64c: the full suite including the MATLAB scanning fixture, 253 passed.
- 0df904e to ab40f59: the fast suite, 252 passed on each; from b940f05, 256 (the four one-home checks).
- The slow scanning fixture again on f16c509 and ab40f59, passed. The package source at ab40f59 is
  the source at the tip; the last two commits touch only tests and docs.
- Serial run of the fast suite on `main` and on the tip: the same 47 warnings, line for line, all
  solver validity warnings (melting point, ablation threshold, lateral diffusion, grid spacing).
  Under `-n 8` the count reads 48 or 49 from run to run because each worker deduplicates on its own.

The diff against `main` adds public helpers (`config.is_empty`, `physics.peak_fluence`,
`physics.coast_steps_diagnostics`, `reporting.plot_switches`, `reporting.results_envelope`) and
removes only private names (`schema._is_empty`, `schema._matlab_round`, the solver-local `_trapezoid`
shims and `_INV_THRESHOLD_K` aliases). No public signature, results key, report line or output basename
changed.

### Reverted or skipped

- Nothing reverted.
- Dropped while planning: `reporting.report_path` and `materials.ablation_threshold`; each would have
  replaced a one- or two-line pattern with a call of the same size.
- `scanning_beam` keeps its own plot resolution (positional arguments); `inversion_quantifier` keeps
  its own results envelope (values come from the depth results with fallbacks).
- The remaining 11 duplicated blocks are console and report sections shared by two solvers
  (depth_profile and single_pulse), below the three-site threshold for a shared helper.

### Bugs found, not fixed

1. `surface_point_solver({"saveFigures": True, "writeReport": False})` raises TypeError after the
   solve: the figure path is built from the report path, which is None.
2. After anything imports the submodule `laserttm.inversion_quantifier` (`runtools.get_solver` does),
   `from laserttm import inversion_quantifier` returns the module instead of the function: the
   package attribute and the submodule share a name. The suite passed only by test order before;
   commit 0222ff8 keeps the new characterization test from triggering it.
3. `assert nz >= 3` in depth_profile and single_pulse is the only run-time guard when a solver is
   called from Python, and it disappears under `python -O`.

### Not fully reached

- The solver functions are still long (`_depth_profile` complexity 71). Splitting them into phases was
  left out of the design: without a state object each phase would take 20 to 40 arguments. Revisit
  as its own decision.
- Cost of step 8: `pulse_count`, `estimate_run` and `derived_quantities` load NumPy on first call in
  a fresh process, about 0.2 s. `validate_config` already did; `describe` and `list` still load
  nothing numeric.
