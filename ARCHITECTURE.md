# Architecture

Read this before adding code. [AGENTS.md](AGENTS.md) holds the invariants (frozen numerics, additive
API, every push to `main` publishes); this file says where code goes.

## Layers

The package stays flat: a layer is a set of modules, not a folder. Moving modules would change
import paths that users and tests rely on, for no gain.

| Layer | Modules | Belongs here | Does not belong here |
| --- | --- | --- | --- |
| 1. Contract | `schema`, `config`, `units` | What a solver accepts and returns, config semantics, display units. | NumPy at import time, physics formulas, I/O. |
| 2. Domain | `physics`, `materials`, `kernels` | Closed-form identities, material records, the jitted integrators. | Printing, files, figures, reading results dicts. |
| 3. Output | `reporting`, `plotting`, `progress` | Console switch, report files, results envelope, figures, progress window. | Physics: anything computed here is lost when `makePlots` is false. |
| 4. Solvers | `surface_point`, `depth_profile`, `radial_profile`, `single_pulse`, `scanning_beam`, `inversion_quantifier` | One entry point each: read config, set up grids, run the frozen pulse loop, hand numbers to layer 3. | A second copy of anything layers 1 to 3 already provide. |
| 5. Interface | `runtools`, `cli`, `mcp_server`, `__init__` | Discovery, the solver registry, JSON conversion, the two front ends. | Physics or report formatting. |

## Dependency rules

1. A module imports only from its own layer or the layers below it.
2. Layer 1 imports no NumPy, SciPy, numba or matplotlib at import time. `schema` may import
   `materials` and `physics` inside a function, for the preset table and the shared formulas.
3. `kernels` imports nothing from the package.
4. Solvers do not import each other, except `inversion_quantifier -> depth_profile`.
5. Solvers import `plotting` only inside the function that plots.
6. Layer 5 reaches a solver only through `runtools.get_solver` or the lazy `__getattr__` in
   `__init__`, so `list`, `describe` and `validate` never load numba.

`tests/test_architecture.py` enforces all six by parsing imports with `ast`, so a wrong-way import
fails the suite; it also requires every module to have a layer and pins the three solver tables
together. The subprocess test in `test_schema.py` checks rule 2 at run time as well.

## Where new code goes

- A new config key: a `ParamSpec` in `schema.py`; the solver reads it with `get_cfg_field(cfg, key, d[key])`.
- A new results key: a `ResultField` in `schema.py`; the solver adds it after the shared envelope.
- A results key every solver returns: `reporting.results_envelope` and `schema.RESULT_ENVELOPE`.
- A new closed-form identity: `physics.py`, once. `schema` calls it, never re-derives it.
- A new run diagnostic: build it with `physics.diagnostic`, name its code in the schema `diagnostics` row.
- A new material: one `Material` row in `materials.MATERIALS`.
- A new report convention (header, table, path rule): `reporting.py`. The body of a report stays with its solver.
- A new solver: a module in layer 4, a `SolverSchema` in `schema.py`, a row in `runtools._REGISTRY`,
  an entry in `__init__._SOLVER_EXPORTS` and `__all__`. A test pins the three tables together.
- A new front end: layer 5, built on `runtools` and `schema`.

## One source of truth

| What | Where |
| --- | --- |
| Config defaults, ranges, units | `schema.PARAMS` and each `SolverSchema` |
| Results keys and their axes | `schema.RESULTS`, `schema.RESULT_ENVELOPE` |
| Empty-means-default semantics | `config.get_cfg_field` (`schema` uses the same test) |
| Pulse-train arithmetic (energy, fluence, period, pulse count, coast substeps) | `physics` |
| Material numbers | `materials.MATERIALS` |
| Inversion threshold | `physics.INV_THRESHOLD_K` |
| Report filename stem, header, XY table | `reporting` |
| Version | the `VERSION` file |

## How errors flow

- **Bad config, before running:** `schema.validate_config` returns every problem with a suggestion.
  The CLI prints them and exits 2; MCP returns them in one message.
- **Bad config, at run time:** the solver raises `ValueError` with the fix in the message
  (`require_pulses`, `resolve_material`). Nothing catches it inside the package.
- **A run that leaves the model's validity:** a diagnostic dict from `physics.diagnostic`, returned under
  `diagnostics`; warning-level ones also go to `warnings` and `warnings.warn`. Never an exception.
- **Deliberate broad catches, two only:** the progress window (a UI failure must not kill a run) and the
  MCP worker, which writes the traceback to disk and re-raises.

## Module map, current to target

Every module keeps its name and import path. What changes:

| Module | Change |
| --- | --- |
| `reporting` | Gains the shared run tail: `results_envelope`, `plot_switches`. |
| `physics` | Gains `peak_fluence` and `coast_steps_diagnostics`. Its `trapezoid` becomes the only NumPy shim. |
| `config` | Exports `is_empty`, the test `get_cfg_field` applies; `schema._is_empty` goes. |
| `schema` | `_matlab_round`, `_derived`'s fluence and `_coast_fourier`'s substep count call `physics` lazily instead of re-deriving. |
| five solvers | Use the shared tail and shim; lose their copies. The pulse loops do not change. |
| `inversion_quantifier` | Uses `plot_switches` and `physics.INV_THRESHOLD_K`; keeps its own envelope, built from the depth results with fallbacks. |
| `tests/test_architecture.py` | New: the dependency rules above. |
| `tests/test_characterization.py` | New: console output, report text and results keys of every solver, pinned before any move. |
| everything else | Unchanged. |
