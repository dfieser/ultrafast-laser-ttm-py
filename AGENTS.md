# AGENTS.md

Guidance for AI coding agents working on this repository. Written to be tool
agnostic. Human contributors should read [CONTRIBUTING.md](CONTRIBUTING.md)
first; this file covers the constraints an agent is most likely to violate.
Read [ARCHITECTURE.md](ARCHITECTURE.md) before adding code: it says which
layer a change belongs in and which imports are allowed, and
`tests/test_architecture.py` enforces it.

laserttm is a Python port of the Ultrafast Laser TTM Toolbox (MATLAB),
backing doi:10.1007/s11665-026-14738-6. Six two-temperature-model solvers for
ultrafast pulsed-laser heating of metals, published to PyPI as `laserttm`.
The MATLAB repository is the naming ancestor: config field names carry over
one to one, and that correspondence is a documented feature.

## Three invariants

**Numerics are frozen.** `tests/` assert solver output against MATLAB golden
fixtures in `validation/fixtures/` down to rtol 1e-6. Do not change
arithmetic, arithmetic order, loop structure, or accumulation order in
`kernels.py` or inside any solver's pulse loop. Refactors there must be
provable code moves. Run the full suite before and after. The one
sanctioned deviation is the energy-conserving pulse deposit in
`physics.deposit_pulse` (0.2.0): the fixtures pin the MATLAB behavior
through `legacyDeposit: True`, and
`tests/test_energy_conserving_deposit.py` pins the default. Do not add a
second deviation without the owner's explicit decision. Two 0.4.0 changes
sit next to that rule and are documented so nobody undoes them by
accident: `physics.refine_peak` fits the inversion peak parabola in time
relative to the middle sample, because the MATLAB form in absolute time
cancelled catastrophically a millisecond into a train and produced
spikes of exactly 256 K and 512 K; and `Ndiff` is a floor in
`surface_point` and `depth_profile`, as it always was in
`radial_profile`, raised to hold the coast Fourier number at 0.5. The
fixture cases still pass at their tolerances, 1e-6 relative for the 0D
solvers, because the end-of-period state is insensitive to the count.
`scanning_beam` keeps the exact count; do not extend the floor there.

**The public API is additive only.** The six entry points, the config-dict
convention, and every existing results key are consumed by PyPI users, the
CLI, the MCP server, `docs/` and `examples/`. Add keys and deprecation
aliases. Never rename or remove.

**`main` auto-publishes to PyPI on every push.** Every commit must be
individually releasable: tests green, no half-finished migration on `main`.

## Output basenames asserted by tests

Do not change these strings: `TTM_` (surface_point), `TTM_Radial_Result_`
(radial_profile), `TTMmov_` (scanning_beam), `Inversion_Analysis_`
(inversion_quantifier). `TTM_1D_Result_` and `TTM1D_` are not asserted but
are user visible.

## Where things live

| Module | Owns |
| --- | --- |
| `schema.py` | The contract, both directions: every config key and every results key with unit, default, range and meaning. Standard library only, so discovery never pays the numba import. |
| `materials.py` | One `Material` record per metal, plus per-field overrides and the k(T) table choice. |
| `config.py` | MATLAB `getCfgField` semantics: missing, None and empty fall back to the default. |
| `physics.py` | The shared closed-form identities: two-bath energetics, the pulse deposit, derived pulse-train quantities. One home each, so a correction lands everywhere at once. |
| `kernels.py` | Numba-jitted numerics, line-faithful to MATLAB. Treat as frozen. |
| `reporting.py` | The output conventions: output directory, filename slug, caseTag prefix, banner header, XY table, plot switches, and the results envelope every solver opens its results with. The basenames tests assert are built here. |
| `runtools.py` | Solver registry and result serialization. |
| `cli.py`, `mcp_server.py` | The two machine-facing front ends. |
| `plotting.py`, `progress.py`, `units.py` | Figures, the progress window, display-unit selection. |
| six solver modules | One solver each. |

## Rules that keep getting broken

**Defaults live in the schema.** Never hardcode a default at a
`get_cfg_field` call site. A new config key needs a `ParamSpec` in
`schema.py` in the same commit. `tests/test_schema.py` pins every default
against a snapshot of the original source, which is what makes schema
changes provable rather than hopeful.

**Key spellings follow MATLAB even when the style is inconsistent.** `Pavg`,
`tau_FWHM`, `T0_C`, `f_rep` and `spotRadius` coexist by design. Units belong
in the schema, not in renamed keys. Any rename ships with an alias and a
justification in the commit message.

**There is no steady state.** The surface temperature of a substrate under
a pulse train in this model keeps rising with the pulse count. The 1D depth
model has no mechanism that would make it level off, so any projected
steady-state temperature, extrapolated baseline, characteristic pulse count
or "percent of steady state reached" is a fitted artifact, not a result.
Release 0.3.0 removed the exponential envelope fit from `surface_point` on
the owner's decision. Do not reintroduce a fit, a projection, a results key,
a report line, a figure annotation or a sentence in the docs that speaks of
steady state. Report what was simulated: `TresidVals_C` and `finalResid_C`.

**Every array key declares its axes.** A `ResultField` of kind `array`
carries `dims`, one results key per axis: an array key is the coordinate
along that axis, the scalar `nPulses` is a length. `tests/test_contract_axes.py`
holds every live array to its declaration for every gating combination,
so an array without a grid, or a 2D map whose axis order is only prose,
fails the suite. Add the coordinate key in the same commit as the array.

**Run diagnostics carry codes.** Build them with `physics.diagnostic` and
`physics.validity_diagnostics`, never as bare strings. `diagnostics` is
the list of dicts, `warnings` is derived from it, and an `info` level
entry such as `coast_steps_raised` never becomes a warning or a
`warnings.warn`. The codes are named in the schema's `diagnostics` row;
add a new one there in the same commit.

**Console and report switches go through `reporting.py`.** `console`
implements `verbose`, `report_file` implements `writeReport`, and the XY
table checks `reportHistory`. Never add a bare `open()` for a report or
an unconditional per-pulse print: `showProgress: False` silences those
lines.

**Physics does not belong in `plotting.py`.** Anything computed there is
silently lost whenever `makePlots` is false, which is the default for both
the CLI and the MCP server. This has already caused one real bug.

**Shared identities live in `physics.py`, once.** The two-bath
equilibration, the depth deposit, and the derived laser quantities used to
exist as up to five inline copies, which is how a defect in one of them
cost four extra fixes. Never re-inline one; call the helper, and put any
new closed-form identity there in the same commit.

**All physical inputs are SI.** Display conversion happens only in
`units.py`. Open report files with an explicit `encoding`; the headers
contain an em dash. Use `os.path.join`, never a literal `/`.

## Discovering the API instead of reading source

Every solver describes itself. Prefer these over grepping for key names:

```bash
laserttm list                      # solvers, and which one answers which question
laserttm describe depth_profile    # every config and results key, with units
laserttm describe depth_profile --section results   # results keys alone
laserttm materials                 # material presets
laserttm validate cfg.json         # check a config, see its fluence and pulse count
laserttm run cfg.json --dry-run    # validate and report the cost
laserttm schema depth_profile      # JSON Schema, for typed consumers
```

The same surface exists in Python as `describe_solver`, `describe_results`,
`validate_config`, `derived_quantities`, `pulse_count`, `estimate_run`,
`json_schema` and `list_solvers`, and
over MCP as tools of those names. `docs/results-contract.md` is generated
from the same registry. If `describe` does not show a key, that is a schema
bug to fix, not a lookup to work around; a solver key without a
`ResultField` row fails the contract test.

## Commands

```bash
python -m pytest -q                        # fast suite
python -m pytest -q -m "slow or not slow"  # including the MATLAB fixtures
ruff check src tests examples validation
```

On Windows the development environment is PowerShell, and the interpreter is
`.venv\Scripts\python.exe`. The progress window disables itself when there is
no usable display, so batch and CI runs stay headless.

## Before touching a solver

1. Does this change a computed number? If yes, stop and reconsider.
2. Is it additive for every published name?
3. Does a new or changed config key need a `ParamSpec`?
4. Does a test-asserted output basename move?
5. Is the commit releasable on its own?

## Attribution

Do not add AI attribution of any kind to this repository: no co-author
trailers, no generated-by notes in commits, pull requests, code comments,
documentation or release notes.
