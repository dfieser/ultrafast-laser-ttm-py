"""Pins everything a user sees from each solver: console, report, warnings, results.

Written before the 2026-12 restructure so that each refactoring step can show
it changed nothing visible. Every solver runs three small cases; the console
output, the report files, the warnings and the results dict are rendered to
text and compared with tests/snapshots/characterization/.

Numbers compare to their last printed digit plus 1e-6 relative, so platform
rounding cannot fail the test; everything else, spacing included, must match
exactly. Timestamps, wall times and the temporary directory are masked.

After a deliberate change to the output, regenerate with
LASERTTM_UPDATE_SNAPSHOTS=1 and review the snapshot diff like code.
"""

from __future__ import annotations

import contextlib
import difflib
import io
import os
import re
import warnings
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pytest

import laserttm
from laserttm.runtools import get_solver

SNAP_DIR = Path(__file__).parent / "snapshots" / "characterization"
UPDATE = os.environ.get("LASERTTM_UPDATE_SNAPSHOTS") == "1"

_BASE = {"material": "W", "tau_FWHM": 500e-15, "spotRadius": 80e-6,
         "makePlots": False, "showProgress": False}
MILD = {**_BASE, "Pavg": 1.0, "f_rep": 5e6}
# Above melting and the ablation threshold, and slow enough that the coast
# needs more Ndiff substeps than the default.
HOT = {**_BASE, "Pavg": 50.0, "f_rep": 1e6}

SIZE = {
    "surface_point": {"nPulses": 2},
    "depth_profile": {"nPulses": 2, "Nz": 60, "Lz": 400e-9},
    "radial_profile": {"nPulses": 2, "Nr": 8},
    "single_pulse": {"Nz": 60, "Lz": 400e-9},
    "inversion_quantifier": {"nPulses": 2, "Nz": 60, "Lz": 400e-9},
    "scanning_beam": {"v_scan": 1.0, "scanLength": 4e-6},
}
_HAS_HISTORY = ("surface_point", "depth_profile", "radial_profile")

# The second case drops the history (and asks for figures, which that turns
# off) where the solver has the switch, and the report where it does not.
VARIANTS = {
    "mild": lambda sid: {**MILD, "storeHistory": True} if sid in _HAS_HISTORY else MILD,
    "lean": lambda sid: ({**MILD, "storeHistory": False, "saveFigures": True}
                         if sid in _HAS_HISTORY else {**MILD, "writeReport": False}),
    "hot": lambda sid: HOT,
}

CASES = [(sid, var) for sid in SIZE for var in VARIANTS]

_MASKED_KEYS = ("wallTime_s", "wallTime")
_XY_ROW = re.compile(r"^\s*[-+]?\d\.\d{12}e[-+]\d{2}\s")
_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _render_value(path: str, value, out: list[str]) -> None:
    if path.rsplit(".", 1)[-1] in _MASKED_KEYS:
        out.append(f"{path} = <T>")
    elif isinstance(value, dict):
        out.append(f"{path} = dict[{len(value)}]")
        for key, item in value.items():
            _render_value(f"{path}.{key}", item, out)
    elif isinstance(value, (list, tuple)):
        out.append(f"{path} = {type(value).__name__}[{len(value)}]")
        for i, item in enumerate(value):
            _render_value(f"{path}[{i}]", item, out)
    elif isinstance(value, np.ndarray):
        line = f"{path} = ndarray{value.shape} {value.dtype.kind}"
        if value.size and value.dtype.kind in "biuf":
            finite = value[np.isfinite(value)] if value.dtype.kind == "f" else value
            nonfinite = value.size - finite.size
            if finite.size:
                line += (f" sum={float(finite.sum())!r} min={float(finite.min())!r}"
                         f" max={float(finite.max())!r}")
            if nonfinite:
                line += f" nonfinite={nonfinite}"
        out.append(line)
    elif isinstance(value, np.generic):
        out.append(f"{path} = {type(value).__name__} {value.item()!r}")
    elif isinstance(value, str):
        # Path separators normalized before repr, which would double them.
        out.append(f"{path} = str {value.replace(chr(92), '/')!r}")
    else:
        out.append(f"{path} = {type(value).__name__} {value!r}")


def _compress_xy(text: str) -> str:
    """Keep the first and last three rows of each XY table, and the count."""
    lines, out, run = text.splitlines(), [], []

    def flush():
        if len(run) > 8:
            out.extend(run[:3] + [f"<... {len(run) - 6} rows ...>"] + run[-3:])
        else:
            out.extend(run)
        run.clear()

    for line in lines:
        if _XY_ROW.match(line):
            run.append(line)
            continue
        flush()
        out.append(line)
    flush()
    return "\n".join(out)


def _mask(text: str, tmp: Path) -> str:
    for form in (str(tmp), str(tmp).replace("\\", "/")):
        text = text.replace(form, "<OUT>")
    text = text.replace("\\", "/")
    text = re.sub(r"Generated: \d{4}-\d\d-\d\d \d\d:\d\d:\d\d", "Generated: <DATE>", text)
    return re.sub(r"([Ww]all time:\s*)[\d.]+", r"\1<T>", text)


def _run_case(solver_id: str, variant: str, tmp: Path) -> str:
    cfg = {**VARIANTS[variant](solver_id), **SIZE[solver_id], "outputDir": str(tmp)}
    stdout = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, \
            contextlib.redirect_stdout(stdout):
        warnings.simplefilter("always")
        results = get_solver(solver_id)(cfg)

    parts = ["##### stdout", stdout.getvalue()]
    parts.append("##### warnings")
    parts += [f"{w.category.__name__}: {w.message}" for w in caught
              if "laserttm" in w.filename.replace("\\", "/")
              and not w.category.__module__.startswith("numba")]
    for path in sorted(tmp.iterdir()):
        parts.append(f"##### file {path.name}")
        if path.suffix == ".txt":
            parts.append(_compress_xy(path.read_text(encoding="utf-8")))
    parts.append("##### results")
    _render_value("results", results, parts)
    return _mask("\n".join(parts) + "\n", tmp)


def _last_digit(token: str) -> Decimal:
    exponent = Decimal(token).as_tuple().exponent
    return Decimal(1).scaleb(exponent) if isinstance(exponent, int) else Decimal(0)


def _numbers_match(expected: str, actual: str) -> bool:
    if expected == actual:
        return True
    try:
        e, a = Decimal(expected), Decimal(actual)
    except InvalidOperation:
        return False
    if not (e.is_finite() and a.is_finite()):
        return False
    if "." not in expected and "e" not in expected.lower():
        return abs(e - a) <= Decimal("1e-6") * abs(e)
    return abs(e - a) <= _last_digit(expected) + Decimal("1e-6") * abs(e)


def _first_mismatch(expected: str, actual: str) -> str | None:
    e_lines, a_lines = expected.splitlines(), actual.splitlines()
    for i, (e, a) in enumerate(zip(e_lines, a_lines), 1):
        same = (_NUM.split(e) == _NUM.split(a)
                and len(_NUM.findall(e)) == len(_NUM.findall(a))
                and all(_numbers_match(x, y)
                        for x, y in zip(_NUM.findall(e), _NUM.findall(a))))
        if not same:
            return f"line {i}:\n  expected: {e}\n  actual:   {a}"
    if len(e_lines) != len(a_lines):
        diff = difflib.unified_diff(e_lines, a_lines, "snapshot", "actual",
                                    lineterm="", n=1)
        return "line count differs:\n" + "\n".join(list(diff)[:40])
    return None


@pytest.fixture(autouse=True)
def _package_exports_as_found():
    """Leave laserttm's lazy solver exports as this test found them.

    get_solver imports laserttm.inversion_quantifier as a module, and the
    import system then rebinds the package attribute of the same name from
    the function to the module. Without this, a later test in the same
    process doing ``from laserttm import inversion_quantifier`` would get
    the module.
    """
    before = {name: laserttm.__dict__[name] for name in laserttm._SOLVER_EXPORTS
              if name in laserttm.__dict__}
    yield
    for name in laserttm._SOLVER_EXPORTS:
        if name in before:
            setattr(laserttm, name, before[name])
        else:
            laserttm.__dict__.pop(name, None)


@pytest.mark.parametrize("solver_id, variant", CASES,
                         ids=[f"{s}-{v}" for s, v in CASES])
def test_output_matches_snapshot(solver_id, variant, tmp_path):
    actual = _run_case(solver_id, variant, tmp_path)
    snap = SNAP_DIR / f"{solver_id}-{variant}.txt"
    if UPDATE or not snap.exists():
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(actual, encoding="utf-8", newline="\n")
        if not UPDATE:
            pytest.fail(f"no snapshot yet; wrote {snap.name}, review and commit it")
        return
    problem = _first_mismatch(snap.read_text(encoding="utf-8"), actual)
    assert problem is None, f"{snap.name} changed at {problem}"


def test_numbers_compare_to_their_last_printed_digit():
    assert _numbers_match("1.234", "1.235")
    assert not _numbers_match("1.234", "1.236")
    assert _numbers_match("1.234567890123e+05", "1.234567890124e+05")
    assert not _numbers_match("120", "121")
    assert _first_mismatch("a 1.0 b", "a 1.0 c") is not None
    assert _first_mismatch("Pulse 1: 2.50", "Pulse 1: 2.51") is None
