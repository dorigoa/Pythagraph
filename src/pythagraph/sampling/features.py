"""Notable points of explicit curves (phase 9).

Zeros, axis intercepts, local maxima and minima, domain endpoints, holes
like ``(x^2-1)/(x-1)`` at 1 and curve-curve intersections.  The search
starts from sign changes of ``f``, ``f'`` or ``f-g`` on a grid of about
two pixels, then refines with combined bisection and Newton steps in
float64.  Poles are rejected because ``|f|`` does not decrease toward a
sign change there; double roots come from extrema whose ``|f|`` is below
tolerance.  Points closer than three pixels merge (priority: intersections
and axis points, then extrema, then ends and holes) and at most 100 points
are kept per curve.

All functions here are pure: ``f``, ``df`` and ``g`` are vectorized
callables over float64 arrays, and ``to_xy`` maps the curve's own
``(t, h)`` coordinates to world points, so the same code serves
``y = f(x)`` and ``x = g(y)`` curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

ZERO = "zero"
YINT = "yint"
MAXIMUM = "max"
MINIMUM = "min"
END = "end"
HOLE = "hole"
CROSS = "cross"

_PRIORITY = {CROSS: 0, ZERO: 0, YINT: 0, MAXIMUM: 1, MINIMUM: 1, END: 2, HOLE: 2}

MAX_FEATURES = 100
MERGE_PX = 3.0
_STEP_PX = 2.0
_MAX_GRID = 4096
_TINY = 1e-12

Fn = Callable[[np.ndarray], np.ndarray]
XY = Callable[[float, float], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Feature:
    kind: str
    x: float  # world coordinates of the point
    y: float
    text: str  # "(x, y)" with recognized exact forms appended after ≈


def identity_xy(t: float, h: float) -> tuple[float, float]:
    return t, h


def swap_xy(t: float, h: float) -> tuple[float, float]:
    return h, t


# -- number recognition ------------------------------------------------------


def _pretty(v: float) -> str | None:
    """Exact-looking form when ``v`` is within 1e-12 relative of an
    integer, a fraction with denominator <= 100 or a simple multiple of π.
    Numerical recognition, not a proof."""
    if not math.isfinite(v):
        return None
    nearest = round(v)
    if abs(v - nearest) <= _TINY * max(1.0, abs(v)) and abs(nearest) < 1e15:
        return str(int(nearest))
    if v == 0.0:
        return "0"
    frac = Fraction(v).limit_denominator(100)
    if frac.denominator > 1 and abs(v - float(frac)) <= _TINY * max(1.0, abs(v)):
        return f"{frac.numerator}/{frac.denominator}"
    m = v / math.pi
    fm = Fraction(m).limit_denominator(12)
    if (
        fm.numerator != 0
        and fm.denominator <= 12
        and abs(m - float(fm)) <= _TINY * max(1.0, abs(m))
    ):
        sign = "-" if fm.numerator < 0 else ""
        num = abs(fm.numerator)
        core = "π" if num == 1 else f"{num}π"
        return f"{sign}{core}" + (f"/{fm.denominator}" if fm.denominator > 1 else "")
    return None


def format_number(v: float) -> str:
    decimal = f"{v:.6g}"
    pretty = _pretty(v)
    if pretty is None or pretty == decimal:
        return decimal
    return f"{decimal} ≈ {pretty}"


def point_text(x: float, y: float) -> str:
    return f"({format_number(x)}, {format_number(y)})"


# -- refinement --------------------------------------------------------------


def _scalar(fn: Fn) -> Callable[[float], float]:
    def one(t: float) -> float:
        with np.errstate(all="ignore"):
            data = np.asarray(fn(np.array([t], dtype=np.float64)), dtype=np.float64)
        flat = data.reshape(-1)
        return float(flat[0]) if flat.size else math.nan

    return one


def _refine_root(
    h: Callable[[float], float],
    a: float,
    b: float,
    ha: float,
    hb: float,
    dh: Callable[[float], float] | None,
) -> tuple[float, float]:
    """Bisect to machine precision, then polish with Newton steps."""
    if ha == 0.0:
        return a, 0.0
    if hb == 0.0:
        return b, 0.0
    for _ in range(80):
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        hm = h(m)
        if not math.isfinite(hm):
            b = m  # keep the finite side (pole or gap)
            continue
        if math.copysign(1.0, hm) != math.copysign(1.0, ha):
            b, hb = m, hm
        else:
            a, ha = m, hm
    r = 0.5 * (a + b)
    best_v = h(r)
    if dh is not None:
        width = abs(b - a)
        for _ in range(2):
            d = dh(r)
            if not math.isfinite(d) or d == 0.0 or not math.isfinite(best_v):
                break
            step = best_v / d
            r2 = r - step
            if not math.isfinite(r2) or abs(step) > width + 1e-300:
                break
            v2 = h(r2)
            if not math.isfinite(v2) or abs(v2) > abs(best_v):
                break
            r, best_v = r2, v2
    return r, best_v


def _bisect_finite(f1: Callable[[float], float], lo: float, hi: float, lo_finite: bool) -> float:
    """Domain boundary: ``f1`` is finite at ``lo`` (``lo_finite``) or at
    ``hi``; returns the last abscissa on the finite side."""
    a, b = (lo, hi) if lo_finite else (hi, lo)  # a: finite side
    for _ in range(60):
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        if math.isfinite(f1(m)):
            a = m
        else:
            b = m
    return a


def _yscale(values: np.ndarray) -> float:
    finite = np.abs(values[np.isfinite(values)])
    if finite.size == 0:
        return 1.0
    top = float(np.max(finite))
    return min(top if top > 0.0 else 1.0, 1e100)


def _grid(tmin: float, tmax: float, px: float) -> np.ndarray:
    """Samples of ``[tmin, tmax]`` about every ``_STEP_PX`` screen pixels."""
    steps = int(min(_MAX_GRID, max(64.0, px / _STEP_PX)))
    return np.linspace(tmin, tmax, steps + 1)


def _per_px(tmin: float, tmax: float, px: float) -> float:
    """World units of the parameter per screen pixel."""
    return (tmax - tmin) / max(px, 1.0)


def _make(kind: str, t: float, h: float, to_xy: XY) -> Feature:
    x, y = to_xy(t, h)
    return Feature(kind, x, y, point_text(x, y))


def _merge(items: list[tuple[float, Feature]], tol: float) -> list[Feature]:
    """``items`` are ``(parameter, feature)``; points closer than ``tol``
    parameter units merge, the higher-priority kind wins."""
    items.sort(key=lambda item: item[0])
    out: list[tuple[float, Feature]] = []
    for t, item in items:
        if out and abs(t - out[-1][0]) <= tol:
            if _PRIORITY[item.kind] < _PRIORITY[out[-1][1].kind]:
                out[-1] = (t, item)
        else:
            out.append((t, item))
    return [item for _, item in out[:MAX_FEATURES]]


# -- search -------------------------------------------------------------------


def find_curve_features(
    f: Fn,
    df: Fn | None,
    tmin: float,
    tmax: float,
    px: float,
    to_xy: XY = identity_xy,
) -> list[Feature]:
    """All notable points of one explicit curve in ``[tmin, tmax]``."""
    xs = _grid(tmin, tmax, px)
    with np.errstate(all="ignore"):
        ys = np.asarray(f(xs), dtype=np.float64).reshape(-1)
    if ys.size != xs.size:  # safety: only a plain 1-1 curve is analyzed
        return []
    fin = np.isfinite(ys)
    scale = _yscale(ys)
    f1 = _scalar(f)
    d1 = _scalar(df) if df is not None else None
    tol = MERGE_PX * _per_px(tmin, tmax, px)
    found: list[tuple[float, Feature]] = []

    def add(kind: str, t: float, h: float) -> None:
        found.append((t, _make(kind, t, h, to_xy)))

    # Axis intercepts: exact zeros, then sign changes (poles rejected).
    for i in np.nonzero(fin & (ys == 0.0))[0]:
        add(ZERO, float(xs[i]), 0.0)
    s = np.sign(ys)
    crossings = np.nonzero(fin[:-1] & fin[1:] & (s[:-1] * s[1:] < 0.0))[0]
    for i in crossings:
        r, v = _refine_root(f1, float(xs[i]), float(xs[i + 1]),
                            float(ys[i]), float(ys[i + 1]), d1)
        if abs(v) <= _TINY * scale and abs(v) <= max(abs(float(ys[i])), abs(float(ys[i + 1]))):
            add(ZERO, r, v)
    if xs[0] < 0.0 < xs[-1]:
        y0 = f1(0.0)
        if math.isfinite(y0):
            add(YINT, 0.0, y0)

    # Extrema from f' sign changes; a |f| below tolerance is also a root.
    if df is not None and d1 is not None:
        with np.errstate(all="ignore"):
            dys = np.asarray(df(xs), dtype=np.float64).reshape(-1)
        if dys.size == xs.size:
            dfin = np.isfinite(dys)
            ds = np.sign(dys)
            for i in np.nonzero(dfin[:-1] & dfin[1:] & (ds[:-1] * ds[1:] < 0.0))[0]:
                r, _ = _refine_root(d1, float(xs[i]), float(xs[i + 1]),
                                    float(dys[i]), float(dys[i + 1]), None)
                v = f1(r)
                if not math.isfinite(v):
                    continue
                add(MAXIMUM if dys[i] > 0.0 else MINIMUM, r, v)
                if abs(v) <= _TINY * scale:
                    add(ZERO, r, v)

    # Domain ends: transitions finite <-> undefined.
    ends = np.nonzero(fin[:-1] & ~fin[1:])[0]
    starts = np.nonzero(~fin[:-1] & fin[1:])[0]
    for i in ends:
        xb = _bisect_finite(f1, float(xs[i]), float(xs[i + 1]), True)
        vb = f1(xb)
        if math.isfinite(vb):
            add(END, xb, vb)
    for i in starts:
        xb = _bisect_finite(f1, float(xs[i]), float(xs[i + 1]), False)
        vb = f1(xb)
        if math.isfinite(vb):
            add(END, xb, vb)

    # Holes: a single undefined sample between two finite ones.
    holes = np.nonzero(fin[:-2] & ~fin[1:-1] & fin[2:])[0]
    for i in holes:
        xl = _bisect_finite(f1, float(xs[i]), float(xs[i + 1]), True)
        xr = _bisect_finite(f1, float(xs[i + 1]), float(xs[i + 2]), False)
        if xr - xl <= tol:
            yl, yr = f1(xl), f1(xr)
            if math.isfinite(yl) and math.isfinite(yr):
                add(HOLE, 0.5 * (xl + xr), 0.5 * (yl + yr))

    return _merge(found, tol)


def find_intersections(
    f: Fn,
    g: Fn,
    tmin: float,
    tmax: float,
    px: float,
    to_xy: XY = identity_xy,
) -> list[Feature]:
    """Points where two explicit curves over the same parameter cross."""
    xs = _grid(tmin, tmax, px)
    with np.errstate(all="ignore"):
        fv = np.asarray(f(xs), dtype=np.float64).reshape(-1)
        gv = np.asarray(g(xs), dtype=np.float64).reshape(-1)
        dv = fv - gv
    if fv.size != xs.size or gv.size != xs.size:
        return []
    both = np.isfinite(fv) & np.isfinite(gv)
    scale = max(_yscale(dv[both]), 1.0)
    f1 = _scalar(f)
    g1 = _scalar(g)

    def h1(t: float) -> float:
        a, b = f1(t), g1(t)
        return a - b if math.isfinite(a) and math.isfinite(b) else math.nan

    tol = MERGE_PX * _per_px(tmin, tmax, px)
    found: list[tuple[float, Feature]] = []
    s = np.sign(dv)
    idx = np.nonzero(both[:-1] & both[1:] & (s[:-1] * s[1:] < 0.0))[0]
    for i in idx:
        r, v = _refine_root(h1, float(xs[i]), float(xs[i + 1]),
                            float(dv[i]), float(dv[i + 1]), None)
        yr = f1(r)
        if abs(v) <= _TINY * scale and math.isfinite(yr):
            found.append((r, _make(CROSS, r, yr, to_xy)))
    exact = np.nonzero(both & (dv == 0.0))[0]
    for i in exact:
        t = float(xs[i])
        found.append((t, _make(CROSS, t, float(fv[i]), to_xy)))
    return _merge(found, tol)
