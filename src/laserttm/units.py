"""Human-readable unit formatting helpers.

Direct ports of the smartTime/smartFreq/smartEnergy/smartLength helpers that
are duplicated across the MATLAB solvers; this module is their single home.
Each returns ``(value, unit)``.
"""

from __future__ import annotations

# (below this magnitude, multiply by, prefix), smallest first
_SUB_UNIT = ((1e-9, 1e12, "p"), (1e-6, 1e9, "n"), (1e-3, 1e6, "u"), (1, 1e3, "m"))


def _scaled(x: float, unit: str, ladder=_SUB_UNIT) -> tuple[float, str]:
    for limit, factor, prefix in ladder:
        if abs(x) < limit:
            return x * factor, prefix + unit
    return x, unit


def smart_time(t_s: float) -> tuple[float, str]:
    """Convert a time in seconds to a value and display unit."""
    return _scaled(t_s, "s", ((1e-12, 1e15, "f"), *_SUB_UNIT))


def smart_freq(f_hz: float) -> tuple[float, str]:
    """Convert a frequency in Hz to a value and display unit."""
    abs_f = abs(f_hz)
    if abs_f < 1e3:
        return f_hz, "Hz"
    if abs_f < 1e6:
        return f_hz / 1e3, "kHz"
    if abs_f < 1e9:
        return f_hz / 1e6, "MHz"
    return f_hz / 1e9, "GHz"


def smart_energy(e_j: float) -> tuple[float, str]:
    """Convert an energy in joules to a value and display unit."""
    return _scaled(e_j, "J")


def smart_length(l_m: float) -> tuple[float, str]:
    """Convert a length in metres to a value and display unit."""
    return _scaled(l_m, "m")
