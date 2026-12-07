"""Output conventions shared by every solver.

Each solver writes one human-readable text report. The pieces that are
the same convention in all of them live here: resolving the output
directory, the filename slug the tests assert basenames against, the
``caseTag`` prefix, the banner header with its wall-clock line, and the
three-column XY time-series table. The body of each report is genuinely
solver-specific and stays with its solver. The console and plot switches
and the keys every results dict opens with live here too.

Every helper reproduces byte-for-byte the text the inline copies wrote,
because report files are user-visible output that people diff and parse.
"""

import contextlib
import io
import os
from datetime import datetime

from .config import get_cfg_field, safe_tag
from .physics import diagnostic_messages
from .units import smart_freq, smart_length, smart_time

_RULE = "=" * 60 + "\n"

NO_HISTORY_NOTE = ("  storeHistory=False: the per-sample time series was "
                   "not retained,\n  so no XY table is written.\n")

NO_TABLE_NOTE = ("  reportHistory=False: the per-sample XY table was "
                 "left out of this report.\n")


def console(cfg: dict):
    """Context that silences the solver's console output when ``verbose``
    is False. Warnings still go to stderr and the results are unchanged."""
    if bool(get_cfg_field(cfg, "verbose", True)):
        return contextlib.nullcontext()
    return contextlib.redirect_stdout(io.StringIO())


class _NullReport:
    """Swallows a report that writeReport turned off."""

    def write(self, _text) -> None:
        pass

    def writelines(self, _lines) -> None:
        pass


@contextlib.contextmanager
def report_file(path: str | None):
    """Open the text report for writing, or a sink when ``path`` is None."""
    if path is None:
        yield _NullReport()
        return
    with open(path, "w", encoding="utf-8") as fid:
        yield fid


def report_switches(cfg: dict) -> tuple[bool, bool]:
    """``(writeReport, reportHistory)`` as the config resolves them."""
    return (bool(get_cfg_field(cfg, "writeReport", True)),
            bool(get_cfg_field(cfg, "reportHistory", True)))


def plot_switches(cfg: dict, defaults: dict,
                  store_history: bool = True) -> tuple:
    """``(makePlots, saveFigures)`` as the solver applies them.

    saveFigures implies makePlots. A run that keeps no time history has
    nothing to draw, so it turns both off and says so on the console.
    The values come back as the config gave them, not coerced to bool.
    """
    make_plots = get_cfg_field(cfg, "makePlots", defaults["makePlots"])
    save_figures = get_cfg_field(cfg, "saveFigures", defaults["saveFigures"])
    if save_figures:
        make_plots = True
    if not store_history and make_plots:
        print("  storeHistory=False: time-history figures disabled.")
        make_plots = False
        save_figures = False
    return make_plots, save_figures


def resolve_output_dir(cfg: dict) -> str:
    """``outputDir`` from the config, defaulting to ``./outputs``, created."""
    default_out = os.path.join(os.getcwd(), "outputs")
    output_dir = get_cfg_field(cfg, "outputDir", default_out)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def filename_slug(f_rep: float, tau_fwhm: float, pavg: float,
                  spot_radius: float) -> str:
    """The ``{rate}_{width}_{power}_{spot}`` middle of every report
    filename, in display units with ``.`` spelled ``p`` so the name
    survives any filesystem."""
    frep_v, frep_u = smart_freq(f_rep)
    tau_v, tau_u = smart_time(tau_fwhm)
    spot_v, spot_u = smart_length(spot_radius)
    freq_str = (f"{frep_v:.4g}_{frep_u}").replace(".", "p")
    pulse_str = (f"{tau_v:.4g}_{tau_u}").replace(".", "p")
    power_str = (f"{pavg:.4g}_W").replace(".", "p")
    spot_str = (f"{spot_v:.4g}_{spot_u}").replace(".", "p")
    return f"{freq_str}_{pulse_str}_{power_str}_{spot_str}"


def case_tag(cfg: dict) -> str:
    """The sanitized ``caseTag``, or an empty string when unset."""
    return safe_tag(get_cfg_field(cfg, "caseTag", ""))


def apply_case_tag(cfg: dict, filename: str) -> str:
    """Prefix ``caseTag__`` when the config carries a case tag."""
    tag = case_tag(cfg)
    if tag:
        return f"{tag}__{filename}"
    return filename


def results_envelope(solver: str, solver_id: str, *, cfg: dict, material,
                     resolved: dict, mat, k_model: str, diagnostics: list,
                     melt_p: int, laser) -> dict:
    """The keys every solver's results open with, in contract order.

    schema.RESULT_ENVELOPE documents them. The solver spreads this dict
    first and adds its own keys after it. ``mat`` is the resolved
    materials.Material, ``k_model`` the conductivity model the solver
    actually ran, and ``laser`` its physics.DerivedLaser.
    """
    return {
        "solver": solver,
        "solverId": solver_id,
        "contractVersion": "v1",
        "material": material,
        "caseTag": case_tag(cfg),
        "resolvedConfig": resolved,
        "materialProps": mat.props(k_model),
        "warnings": diagnostic_messages(diagnostics),
        "diagnostics": diagnostics,
        "Tmelt_C": mat.t_melt_c,
        "meltDetected": melt_p > 0,
        "meltPulse": melt_p,
        "pulseEnergy_J": laser.pulse_energy,
        "peakFluence_J_m2": laser.peak_fluence,
        "absorbedFluence_J_m2": laser.absorbed_fluence,
    }


def write_header(fid, title: str, *extra_lines: str) -> None:
    """The report banner: rule, title, timestamp, extras, rule."""
    fid.write(_RULE)
    fid.write(f"  {title}\n")
    # Local wall-clock on purpose, matching the MATLAB reference output
    fid.write(f"  Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    for line in extra_lines:
        fid.write(line + "\n")
    fid.write(_RULE + "\n")


def write_xy_table(fid, heading: str, columns: tuple[str, str, str],
                   rows) -> None:
    """The banner-framed time-series table: one ``(t, a, b)`` row per
    sample, time in ``%20.12e`` and both temperatures in ``%16.6f``."""
    fid.write(_RULE)
    fid.write(heading + "\n")
    fid.write(_RULE)
    fid.write(f"{columns[0]:>20}  {columns[1]:>16}  {columns[2]:>16}\n")
    fid.writelines(f"{t:20.12e}  {a:16.6f}  {b:16.6f}\n" for t, a, b in rows)
