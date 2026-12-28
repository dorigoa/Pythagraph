"""Grid step, tick positions and tick label formatting for the 2D plane.

Ticks are generated as ``k * step`` with integer ``k`` only, never by
adding the step repeatedly, so no rounding error accumulates.
"""

from __future__ import annotations

import math

import numpy as np

# Minimum number of *logical* pixels between two main grid lines.
MIN_PX_BETWEEN_LINES = 80.0

# Labels outside this world range are written in scientific notation.
_PLAIN_MIN = 1e-4
_PLAIN_MAX = 1e6


def nice_step(units_per_logical_px: float, min_px: float = MIN_PX_BETWEEN_LINES) -> float:
    """Main grid step from the 1, 2, 5 x 10^k series, at least ``min_px`` apart."""
    raw = min_px * units_per_logical_px
    if not math.isfinite(raw) or raw <= 0.0:
        return 1.0
    exp = math.floor(math.log10(raw))
    base = 10.0**exp
    for mantissa in (1.0, 2.0, 5.0):
        if mantissa * base >= raw * (1.0 - 1e-12):
            return mantissa * base
    return 10.0 * base


def minor_divisions(step: float) -> int:
    """How many minor lines fit in a main cell: 4 for step 2, 5 for step 1 and 5."""
    mantissa = step / 10.0 ** math.floor(math.log10(step))
    return 4 if abs(mantissa - 2.0) < 1e-6 * max(mantissa, 1.0) else 5


def tick_values(lo: float, hi: float, step: float) -> np.ndarray:
    """All multiples ``k * step`` inside ``[lo, hi]`` as a float64 array."""
    if not math.isfinite(lo) or not math.isfinite(hi) or step <= 0.0:
        return np.zeros(0, dtype=np.float64)
    kmin = math.ceil(lo / step - 1e-9)
    kmax = math.floor(hi / step + 1e-9)
    if kmax < kmin:
        return np.zeros(0, dtype=np.float64)
    ks = np.arange(kmin, kmax + 1, dtype=np.float64)
    return ks * step


def format_number(value: float, step: float) -> str:
    """Tick label: decimals consistent with ``step``, no ``-0``, sci-notation
    outside [1e-4, 1e6)."""
    if value == 0.0:
        return "0"
    if not _PLAIN_MIN <= abs(value) < _PLAIN_MAX:
        return _scientific(value)
    decimals = max(0, math.ceil(-math.log10(step) - 1e-9))
    text = f"{value:.{decimals}f}"
    if float(text) == 0.0:  # kills "-0.0"
        text = f"{0.0:.{decimals}f}"
    return text


def _scientific(value: float) -> str:
    mantissa, exponent = f"{value:.2e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


# -- logarithmic axes (phase 8) ------------------------------------------------


def log_major(xmin: float, xmax: float) -> np.ndarray:
    """Powers of ten inside ``[xmin, xmax]`` (both assumed positive)."""
    if not (math.isfinite(xmin) and math.isfinite(xmax)) or xmin <= 0.0:
        return np.zeros(0, dtype=np.float64)
    kmin = math.floor(math.log10(xmin) + 1e-9)
    kmax = math.ceil(math.log10(xmax) - 1e-9)
    if kmax - kmin > 60:
        kmin = kmax - 60  # guard against absurd zoom
    ks = np.arange(kmin, kmax + 1, dtype=np.float64)
    return np.power(10.0, ks)


def log_minor(xmin: float, xmax: float) -> np.ndarray:
    """The 2..9 multiples of each decade between the majors."""
    majors = log_major(xmin, xmax)
    if majors.size == 0:
        return np.zeros(0, dtype=np.float64)
    parts = []
    for power in majors:
        k = round(math.log10(power))
        for m in range(2, 10):
            parts.append(m * 10.0**k)
    values = np.array(sorted(parts), dtype=np.float64)
    return values[(values >= xmin * (1.0 - 1e-12)) & (values <= xmax * (1.0 + 1e-12))]


def log_label(value: float) -> str:
    """Label of a power of ten: ``0.01``, ``1``, ``100``, ``1e-7``."""
    exponent = round(math.log10(value)) if value > 0.0 else 0
    if 1e-4 <= 10.0**exponent < 1e6:
        if exponent >= 0:
            return str(10**exponent)
        return f"{10.0**exponent:.{exponent * -1}f}"
    return f"1e{exponent}"


# -- multiples of pi -----------------------------------------------------------


def pi_fraction(value: float, tol: float = 1e-9):
    """``Fraction(value/pi)`` when the value is a simple multiple of pi."""
    from fractions import Fraction

    ratio = value / math.pi
    if not math.isfinite(ratio):
        return None
    frac = Fraction(ratio).limit_denominator(48)
    if abs(float(frac) - ratio) > max(tol, abs(ratio) * 1e-9):
        return None
    return frac


def pi_label(value: float) -> str:
    """Label of a multiple of pi: ``π/2``, ``π``, ``3π/2``, ``-2π``, ``0``."""
    frac = pi_fraction(value)
    if frac is None:
        return format_number(value, 1.0)
    num, den = frac.numerator, frac.denominator
    if num == 0:
        return "0"
    sign = "-" if num < 0 else ""
    num = abs(num)
    head = "π" if num == 1 else f"{num}π"
    return f"{sign}{head}" if den == 1 else f"{sign}{head}/{den}"
