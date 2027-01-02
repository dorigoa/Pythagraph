"""Shared representation of evaluated values (phase 3 convention).

``S`` is the sample axis (1 or N).  Numbers and booleans are ``(S,)``
arrays (booleans with ``dtype=bool``), lists are ``(n, S)`` with axis 0
holding the elements, points are tuples of 2 or 3 arrays (rows ``(n, S)``
for a list of points), colors are ``(r, g, b)`` float tuples in 0..1.
``FUNCTION`` is an internal kind carrying a user-defined function.

A number combines with a list by natural broadcasting; two lists of
different lengths are truncated to the shorter one.  Arithmetic never
returns infinities: anything non-finite becomes ``NaN`` (undefined).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .ast import Node
from .errors import MathError

KIND_NUMBER = "number"
KIND_POINT = "point"
KIND_COLOR = "color"
KIND_FUNCTION = "function"
KIND_DIST = "dist"  # probability distribution (phase 7)
KIND_STATPLOT = "statplot"  # histogram / dotplot / boxplot geometry
KIND_GEOMETRY = "geometry"  # a single 2D geometric object (phase 14a)

POINT_ERROR = "con i punti puoi solo sommare, sottrarre o moltiplicare per un numero"


@dataclass(slots=True)
class Value:
    """A computed value: kind, payload, and whether axis 0 is a list."""

    kind: str
    data: Any
    is_list: bool


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    """Internal payload of a user-defined function value."""

    params: tuple[str, ...]
    body: Node


@dataclass(frozen=True, slots=True)
class DistSpec:
    """A probability distribution: ``name`` is a scipy-backed distribution
    id and ``params`` maps scipy keyword names to ``float64`` arrays."""

    name: str
    params: tuple[tuple[str, np.ndarray], ...]

    def keywords(self) -> dict[str, np.ndarray]:
        return {key: value for key, value in self.params}


@dataclass(frozen=True, slots=True)
class StatPlotSpec:
    """World geometry of a statistical plot: scatter points plus polyline
    segments with contiguous run ids (both may be empty)."""

    points: np.ndarray  # (n, 2) float64
    segs: np.ndarray  # (n, 2, 2) float64
    groups: np.ndarray  # (n,) int32
    kind: str  # "histogram" | "dotplot" | "boxplot"


@dataclass(frozen=True, slots=True)
class GeometrySpec:
    """A single 2D geometric object (phase 14a).

    ``shape`` is one of ``segment line ray vector circle arc polygon``.
    ``coords`` holds the float64 coordinate arrays of the defining points,
    one entry per coordinate; ``extra`` holds the other numbers the shape
    needs (the circle radius).  Layouts:

    - ``segment``/``line``/``ray``/``vector``: ``(x1, y1, x2, y2)``;
    - ``circle``: ``(cx, cy)`` plus ``extra = (r,)``;
    - ``arc`` (from P to R through Q): ``(px, py, qx, qy, rx, ry, cx, cy)``
      plus ``extra = (r,)``;
    - ``polygon``: ``(xs, ys)``, one array of the vertices (the only
      list-shaped geometry).

    An object is never a list and its coordinates are always scalars:
    the constructors raise ``MathError`` otherwise.  ``NaN`` in any
    coordinate makes the whole object undefined (the figure vanishes).
    """

    shape: str
    coords: tuple[np.ndarray, ...]
    extra: tuple[np.ndarray, ...] = ()


def geometry(
    shape: str, coords: tuple[np.ndarray, ...], extra: tuple[np.ndarray, ...] = ()
) -> Value:
    """One geometry value.  A single undefined number makes all of them
    undefined, so no measure survives on half an object."""
    c = tuple(np.asarray(one, dtype=np.float64) for one in coords)
    e = tuple(np.asarray(one, dtype=np.float64) for one in extra)
    if not all(np.isfinite(one).all() for one in c + e):
        c = tuple(np.full(one.shape, np.nan) for one in c)
        e = tuple(np.full(one.shape, np.nan) for one in e)
    return Value(KIND_GEOMETRY, GeometrySpec(shape, c, e), False)


def expect_geometry(v: Value, what: str = "il valore") -> GeometrySpec:
    if v.kind != KIND_GEOMETRY:
        raise MathError(f"{what} non è un oggetto geometrico")
    return v.data


def distribution(name: str, params: dict[str, np.ndarray]) -> Value:
    items = tuple(
        (key, np.asarray(value, dtype=np.float64)) for key, value in params.items()
    )
    return Value(KIND_DIST, DistSpec(name, items), False)


def statplot(kind: str, points: np.ndarray, segs: np.ndarray, groups: np.ndarray) -> Value:
    return Value(
        KIND_STATPLOT,
        StatPlotSpec(
            np.asarray(points, dtype=np.float64),
            np.asarray(segs, dtype=np.float64),
            np.asarray(groups, dtype=np.int32),
            kind,
        ),
        False,
    )


def expect_dist(v: Value, what: str = "il valore") -> DistSpec:
    if v.kind != KIND_DIST:
        raise MathError(f"{what} non è una distribuzione")
    return v.data


def expect_statplot(v: Value, what: str = "il valore") -> StatPlotSpec:
    if v.kind != KIND_STATPLOT:
        raise MathError(f"{what} non è un grafico statistico")
    return v.data


def number(data: np.ndarray) -> Value:
    return Value(KIND_NUMBER, np.asarray(data, dtype=np.float64), False)


def boolean(mask: np.ndarray) -> Value:
    arr = np.asarray(mask, dtype=bool)
    return Value(KIND_NUMBER, arr, arr.ndim >= 2)


def numeric(data: np.ndarray) -> Value:
    arr = np.asarray(data, dtype=np.float64)
    return Value(KIND_NUMBER, arr, arr.ndim >= 2)


def point(coords: tuple[np.ndarray, ...], is_list: bool = False) -> Value:
    return Value(
        KIND_POINT,
        tuple(np.asarray(c, dtype=np.float64) for c in coords),
        is_list,
    )


def color(rgb: tuple[float, float, float]) -> Value:
    return Value(KIND_COLOR, (float(rgb[0]), float(rgb[1]), float(rgb[2])), False)


def function(params: tuple[str, ...], body: Node) -> Value:
    return Value(KIND_FUNCTION, FunctionSpec(params, body), False)


def expect_number(v: Value, what: str = "il valore") -> np.ndarray:
    """Number data as ``float64``; a clear error for points and colors."""
    if v.kind != KIND_NUMBER:
        raise MathError(f"{what} non è un numero")
    return np.asarray(v.data, dtype=np.float64)


def expect_point(v: Value, what: str = "il valore") -> tuple[np.ndarray, ...]:
    if v.kind != KIND_POINT:
        raise MathError(f"{what} non è un punto")
    return v.data


def truth(v: Value) -> np.ndarray:
    """Boolean mask of a value; ``NaN`` is false."""
    arr = expect_number(v)
    if arr.dtype == bool:
        return arr
    return np.isfinite(arr) & (arr != 0)


def sample_count(v: Value) -> int:
    """Length ``S`` of the sample axis."""
    if v.kind == KIND_GEOMETRY:
        raise MathError("gli oggetti geometrici non hanno un asse di campioni")
    if v.kind == KIND_POINT:
        return int(v.data[0].shape[-1])
    return int(np.asarray(v.data).shape[-1])


def align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Truncate two lists to the shorter one, else pass them through."""
    if a.ndim >= 2 and b.ndim >= 2 and a.shape[0] != b.shape[0]:
        n = min(a.shape[0], b.shape[0])
        return a[:n], b[:n]
    return a, b


def _clean(out: np.ndarray) -> np.ndarray:
    """Turn infinities into NaN: they mean undefined everywhere here."""
    out = np.asarray(out, dtype=np.float64)
    return np.where(np.isinf(out), np.nan, out)


def combine(
    a: Value, b: Value, op: str, func: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> Value:
    """Elementwise binary operation with broadcasting and truncation."""
    if KIND_GEOMETRY in (a.kind, b.kind):
        raise MathError(
            "gli oggetti geometrici non partecipano alle operazioni aritmetiche"
        )
    if KIND_POINT in (a.kind, b.kind):
        return _combine_points(a, b, op, func)
    if KIND_COLOR in (a.kind, b.kind):
        raise MathError("i colori non partecipano alle operazioni aritmetiche")
    A, B = align(expect_number(a), expect_number(b))
    with np.errstate(all="ignore"):
        out = _clean(func(A, B))
    return Value(KIND_NUMBER, out, out.ndim >= 2)


def divide(a: Value, b: Value) -> Value:
    if KIND_GEOMETRY in (a.kind, b.kind):
        raise MathError(
            "gli oggetti geometrici non partecipano alle operazioni aritmetiche"
        )
    if KIND_COLOR in (a.kind, b.kind):
        raise MathError("i colori non partecipano alle operazioni aritmetiche")
    A, B = align(expect_number(a), expect_number(b))
    with np.errstate(all="ignore"):
        out = np.divide(A, B)
    out = np.where((B != 0) & np.isfinite(out), out, np.nan)
    return Value(KIND_NUMBER, out, out.ndim >= 2)


def power(a: Value, b: Value, fraction: tuple[int, int] | None) -> Value:
    """``a^b``: a negative base is defined when the exponent is an integer
    or ``fraction`` is a constant odd-denominator fraction ``(p, q)``.
    ``0^0`` is 1; everything else undefined stays ``NaN``."""
    if KIND_GEOMETRY in (a.kind, b.kind):
        raise MathError(
            "gli oggetti geometrici non partecipano alle operazioni aritmetiche"
        )
    if KIND_COLOR in (a.kind, b.kind):
        raise MathError("i colori non partecipano alle operazioni aritmetiche")
    A, B = align(expect_number(a), expect_number(b))
    with np.errstate(all="ignore"):
        out = np.full(np.broadcast(A, B).shape, np.nan)
        raw = np.power(A, B)
        pos = A >= 0
        out = np.where(pos & np.isfinite(raw), raw, out)
        int_b = np.isfinite(B) & (B == np.floor(B))
        out = np.where((~pos) & int_b, raw, out)
        if fraction is not None:
            magnitude = np.power(np.abs(A), B)
            signed = magnitude if fraction[0] % 2 == 0 else np.sign(A) * magnitude
            frac = (~pos) & (~int_b) & np.isfinite(signed)
            out = np.where(frac, signed, out)
    return Value(KIND_NUMBER, out, out.ndim >= 2)


def compare(a: Value, b: Value, func: Callable[..., np.ndarray]) -> Value:
    """Comparison: any NaN makes the result false."""
    if a.kind != KIND_NUMBER or b.kind != KIND_NUMBER:
        raise MathError("puoi confrontare solo numeri")
    A, B = align(expect_number(a), expect_number(b))
    mask = np.asarray(func(A, B), dtype=bool)
    return Value(KIND_NUMBER, mask, mask.ndim >= 2)


def _align_coords(
    ca: tuple[np.ndarray, ...], cb: tuple[np.ndarray, ...]
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    if len(ca) != len(cb):
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    pairs = [align(a, b) for a, b in zip(ca, cb)]
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def _combine_points(
    a: Value, b: Value, op: str, func: Callable[..., np.ndarray]
) -> Value:
    pa = a if a.kind == KIND_POINT else None
    pb = b if b.kind == KIND_POINT else None
    if op in ("+", "-") and pa is not None and pb is not None:
        ca, cb = _align_coords(pa.data, pb.data)
        with np.errstate(all="ignore"):
            coords = tuple(_clean(func(x, y)) for x, y in zip(ca, cb))
        return point(coords, a.is_list or b.is_list)
    if op == "*" and (pa is None) != (pb is None):
        pv = pa if pa is not None else pb
        assert pv is not None
        scalar = expect_number(pb if pa is not None else a)
        with np.errstate(all="ignore"):
            coords = tuple(_clean(func(c, scalar)) for c in pv.data)
        return point(coords, pv.is_list)
    raise MathError(POINT_ERROR)
