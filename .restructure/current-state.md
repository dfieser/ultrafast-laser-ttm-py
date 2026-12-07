# Current state (2026-12-06, branch restructure/2026-12-06 from main 04caf9c)

## Modules: what each one actually does

| Module | Lines | What it does, judged from the code |
| --- | ---: | --- |
| `__init__.py` | 89 | Lazy (PEP 562) re-export of the six solver entry points and ten schema functions; version lookup. |
| `config.py` | 41 | `get_cfg_field` (MATLAB empty-means-default semantics) and `safe_tag`. Stdlib only. |
| `units.py` | 64 | `smart_time/freq/energy/length` display-unit pickers. Stdlib only. |
| `schema.py` | 1802 | Every config key and results key with unit/default/range; per-solver schemas; `effective_config`, `pulse_count`, `derived_quantities`, `estimate_run`, `validate_config`, `json_schema`, `materials_table`. Stdlib only, imports `materials` lazily for the preset table. Re-implements three physics formulas in `math` (see duplication). |
| `materials.py` | 259 | `Material` record, the preset table, per-field overrides, k(T) table choice. Reads cfg. |
| `physics.py` | 331 | Closed-form identities: two-bath energetics, deposit, peak refinement, `derive_laser`, `coast_substeps`, `melt_pulse`, diagnostics builders. NumPy, no package imports. |
| `kernels.py` | 771 | Numba-jitted integrators, line-faithful to MATLAB. Frozen. |
| `reporting.py` | 120 | Report conventions: verbose switch, report sink, output dir, filename slug, case tag, header, XY table. |
| `plotting.py` | 845 | One figure function per solver, each taking 25-45 keyword arguments. |
| `progress.py` | 156 | Optional Tk progress window. |
| `surface_point.py` | 531 | One 464-line function: read cfg, set up grid, frozen pulse loop, stitch history, print summary, write report, diagnostics, results dict, plot. |
| `depth_profile.py` | 893 | Same shape, one 736-line function, plus a radial-view helper. |
| `radial_profile.py` | 757 | Same shape, 357-line function plus two solve-mode functions and two small dataclasses. |
| `single_pulse.py` | 482 | Same shape, one 421-line function. |
| `scanning_beam.py` | 351 | Same shape, one 286-line function. Different entry signature (`params, output_dir, save_plots`). |
| `inversion_quantifier.py` | 346 | Runs `depth_profile` (or takes its results), computes inversion statistics, report, results. |
| `runtools.py` | 117 | Solver registry (id -> module/attr/description), JSON conversion, `.npz` export. |
| `cli.py` | 351 | `laserttm` argparse front end. |
| `mcp_server.py` | 398 | MCP tools; background runs in worker processes with on-disk state. |

Total package: 8,705 lines. Tests: 27 files, 198 test functions, 226 collected; all pass (959 s with fixtures and coverage). Line coverage 74%; kernels 10% and plotting 20% because jitted code is not traced and tests run without plots.

## Import graph (top level; lazy imports in brackets)

```
config, units, kernels, physics, progress, runtools, cli, mcp_server, __init__ : no package imports at load
schema      -> [materials]
materials   -> config  [kernels]
reporting   -> config, units
plotting    -> config
5 solvers   -> config, kernels, materials, physics, progress*, reporting, schema, units  [plotting]
inversion_q -> config, depth_profile, physics, reporting, schema, units  [plotting]
runtools    -> [solvers, by name via importlib]
cli, mcp    -> [runtools, schema]
```
(*single_pulse does not use progress.)

No circular imports. Every arrow points the same way: interface -> solvers -> output helpers -> domain -> contract.
The one upward arrow is `schema -> materials`, lazy and data-only (the preset table).

## Main flows

All six entry points share one shape: `solver(cfg)` -> `console(cfg)` context -> `_solver(cfg)`, which
(1) reads ~20 keys via `get_cfg_field(cfg, key, schema_defaults[key])`, (2) resolves the material and
`derive_laser`, (3) builds grids, (4) runs the frozen pulse loop calling `kernels`, (5) post-processes,
(6) prints a summary, (7) writes the text report, (8) builds diagnostics, (9) builds the results dict,
(10) optionally plots. `cli run` and MCP `run_quick/start_run` reach the same entry points through
`runtools.get_solver`. `validate`/`describe`/`estimate` never import a solver.

## Measurements (details in metrics-start.json)

- ruff (0.17.6): 1 finding, RUF100 unused `noqa: DTZ005` in reporting.py:106. CI does not run ruff.
- radon: average complexity B (5.1). Grade C or worse: 17 functions. Worst: `_depth_profile` F (75),
  `_surface_point` E (37), `validate_config` E (32), `scanning_chunk` D (30, frozen kernel),
  `_single_pulse` D (30), `plot_depth_profile` D (22), `_radial_profile` D (21), `_solve_independent` D (21).
- pylint duplicate-code (6+ lines): 16 duplicated blocks, all between solver modules.
- vulture (60%): 11 candidates, all false positives (MCP tools registered by decorator, PEP 562
  `__getattr__`, names used only by tests).
- Suppressions in src: 3 (`pragma: no cover` on an optional import, `noqa: BLE001` on the progress UI
  guard, the unused `noqa: DTZ005`).
- Broad `except Exception`: 2, both deliberate (progress UI must not kill a run; MCP worker records the
  traceback and re-raises).
- Hotspots, last 6 months: the five solver modules (13-17 commits each), schema (11), mcp_server (9).
  These are also the highest-complexity functions.

## Structural problems found

1. **Each solver is one 286-736 line function** mixing input reading, numerics, console output, report
   writing, diagnostics and results assembly. They are the hotspots: almost every feature since 0.2
   (new results keys, diagnostics, storeHistory, report switches) edited all of them.
2. **The run tail is copied into every solver**:
   - results envelope (`solver` ... `absorbedFluence_J_m2`, 15 keys, same order): 5 copies, a 6th variant
     in inversion_quantifier;
   - validity diagnostics with the `ablationThreshold` lookup: 5 copies;
   - `coast_steps_raised` diagnostic: 3 copies;
   - report path (`report_switches` + `os.path.join` or None): 5 copies;
   - `makePlots`/`saveFigures`/`storeHistory` switch prelude: 5 copies;
   - the NumPy `trapezoid` shim: 4 copies (physics already exports it).
3. **schema.py re-implements physics in `math`** so it can stay standard-library only:
   `_matlab_round` = `physics.matlab_round`, `_derived` = the fluence part of `physics.derive_laser`,
   `_coast_fourier` = `physics.coast_substeps`; `_is_empty` = the test inside `config.get_cfg_field`.
   A change to one copy silently leaves the other behind.
4. **Two ways to read the config**: solvers read keys with `get_cfg_field`, then report
   `effective_config` as `resolvedConfig`. They agree today because both use schema defaults, but nothing
   ties them together.
5. **The solver list lives in three tables**: `schema._SCHEMAS`, `runtools._REGISTRY`,
   `__init__._SOLVER_EXPORTS` (+ `__all__`). A test pins schema against runtools; nothing pins `__init__`.
6. **Input validation by `assert`**: `assert nz >= 3` in depth_profile and single_pulse vanishes
   under `python -O`.

## Bugs noticed, not fixed

- `surface_point_solver({"saveFigures": True, "writeReport": False})` raises
  `TypeError: expected str ... not NoneType` after the solve: the figure path is derived from the report
  path (`os.path.basename(out_path)`), which is None. The other four plotting solvers handle it.
