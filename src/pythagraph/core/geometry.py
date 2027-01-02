"""Geometric objects: constructors, constructions, measures,
transformations and intersections (phase 14a).

Every entry of ``GEOMETRY_FNS`` takes already-evaluated arguments and a
context (like the other builtins) and returns a ``Value``.  Pure float64
maths on single 2D objects; user errors are ``MathError``, while an
undefined input (a ``NaN`` coordinate) makes the whole object undefined
without raising: the figure simply vanishes and comes back.

An object is **one single thing**: points given as lists, or coordinates
depending on a sampled variable, raise a clear ``MathError``.  The only
list-shaped exception is ``polygon(L)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .errors import MathError
from .values import (
    KIND_GEOMETRY,
    KIND_NUMBER,
    KIND_POINT,
    GeometrySpec,
    Value,
    expect_number,
    expect_point,
    geometry as geo,
    number,
    point,
)

if TYPE_CHECKING:
    from .builtins import BuiltinCtx, BuiltinFn

NAN = np.array([math.nan])

# Shapes that behave like a straight line through two points.
LINE_LIKE = ("segment", "vector", "line", "ray")
CIRCLE_LIKE = ("circle", "arc")
# Intersections among these; a polygon is a MathError (phase 14a).
INTERSECTABLE = LINE_LIKE + CIRCLE_LIKE

_TOL = 1e-12  # relative tolerance for tangency and degeneracy


def _arity(args: list[Value], n: int) -> None:
    if len(args) != n:
        raise MathError(f"la funzione richiede {n} argomenti")


def _arity_in(args: list[Value], low: int, high: int) -> None:
    if not low <= len(args) <= high:
        raise MathError(f"la funzione richiede da {low} a {high} argomenti")


def _angle_scale() -> float:
    """Radians per user angle unit, read at call time (``builtins`` owns
    the setting; imported here lazily to avoid a circular import)."""
    from .builtins import angle_scale

    return angle_scale()


def _scalar(v: Value, what: str) -> float:
    """One scalar number (first entry); NaN stays NaN."""
    arr = np.asarray(expect_number(v), dtype=np.float64).reshape(-1)
    if v.is_list:
        raise MathError(f"{what} non può essere una lista")
    if arr.size == 0:
        return math.nan
    return float(arr[0])


def _point(v: Value, what: str) -> tuple[np.ndarray, np.ndarray]:
    """A single 2D point as two one-entry float64 arrays."""
    if v.kind != KIND_POINT:
        raise MathError(f"{what} richiede un punto")
    coords = v.data
    if len(coords) != 2:
        raise MathError(f"{what} richiede un punto del piano (2 coordinate)")
    if v.is_list:
        raise MathError(f"{what} ammette un solo punto, non una lista")
    out: list[np.ndarray] = []
    for c in coords:
        arr = np.asarray(c, dtype=np.float64).reshape(-1)
        if arr.size != 1:
            raise MathError(
                f"un oggetto geometrico usa un punto solo: le coordinate di "
                f"{what} non possono dipendere da x, y o t"
            )
        out.append(arr)
    return out[0], out[1]


def _floats(*arrays: np.ndarray) -> tuple[float, ...]:
    out = tuple(float(np.asarray(a, dtype=np.float64).reshape(-1)[0]) for a in arrays)
    return out


def _undefined(shape: str, n_coords: int, n_extra: int = 0) -> Value:
    """An object whose every number is NaN: undefined everywhere."""
    return geo(shape, (NAN,) * n_coords, (NAN,) * n_extra)


def _spec(v: Value, what: str, shapes: tuple[str, ...]) -> GeometrySpec:
    """The geometry of ``v``, with the right shape or a clear error."""
    if v.kind != KIND_GEOMETRY:
        raise MathError(f"{what} richiede {_what_list(shapes)}")
    spec = v.data
    if spec.shape not in shapes:
        raise MathError(f"{what} richiede {_what_list(shapes)}")
    return spec


_ARTICLES = {
    "segment": "un segmento",
    "vector": "un vettore",
    "line": "una retta",
    "ray": "una semiretta",
    "circle": "una circonferenza",
    "arc": "un arco",
    "polygon": "un poligono",
}


def _what_list(shapes: tuple[str, ...]) -> str:
    named = [_ARTICLES.get(s, s) for s in shapes]
    if len(named) == 1:
        return named[0]
    return ", ".join(named[:-1]) + " o " + named[-1]


def _line_points(spec: GeometrySpec) -> tuple[float, float, float, float]:
    """The two defining points of a line-like object as floats."""
    x1, y1, x2, y2 = _floats(*spec.coords)
    return x1, y1, x2, y2


def _circle_data(spec: GeometrySpec) -> tuple[float, float, float]:
    cx, cy = _floats(*spec.coords[:2])
    r = float(np.asarray(spec.extra[0], dtype=np.float64).reshape(-1)[0])
    return cx, cy, r


def _arc_angles(spec: GeometrySpec) -> tuple[float, float, float] | None:
    """``(start, sweep, radius)`` of the arc in radians: the sweep runs
    from P to R through Q and is positive counter-clockwise.  ``None``
    when an input is undefined."""
    px, py, qx, qy, rx, ry, cx, cy = _floats(*spec.coords)
    r = float(np.asarray(spec.extra[0], dtype=np.float64).reshape(-1)[0])
    vals = (px, py, qx, qy, rx, ry, cx, cy, r)
    if not all(math.isfinite(v) for v in vals):
        return None
    tp = math.atan2(py - cy, px - cx)
    tq = math.atan2(qy - cy, qx - cx)
    tr = math.atan2(ry - cy, rx - cx)
    two_pi = 2.0 * math.pi
    ccw = ((tq - tp) % two_pi) <= ((tr - tp) % two_pi)
    sweep = (tr - tp) % two_pi if ccw else ((tr - tp) % two_pi) - two_pi
    return tp, sweep, r


# -- constructors --------------------------------------------------------------


def _segment_or_vector(shape: str) -> BuiltinFn:
    """``segment(P, Q)`` / ``vector(P, Q)``.  With two single 2D points the
    result is a geometry object; with 3D points (or lists) it stays the
    list of two points the 3D sampler already knows (phases 10 and 14a)."""

    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 2)
        for a in args:
            if a.kind != KIND_POINT:
                raise MathError(f"{shape} richiede due punti")
        if len(args[0].data) != len(args[1].data):
            raise MathError("i punti devono avere lo stesso numero di coordinate")
        if len(args[0].data) == 2 and not (args[0].is_list or args[1].is_list):
            x1, y1 = _point(args[0], shape)
            x2, y2 = _point(args[1], shape)
            fx1, fy1, fx2, fy2 = _floats(x1, y1, x2, y2)
            if not all(math.isfinite(v) for v in (fx1, fy1, fx2, fy2)):
                return _undefined(shape, 4)
            if fx1 == fx2 and fy1 == fy2:
                return _undefined(shape, 4)  # P = Q: undefined
            return geo(shape, (x1, y1, x2, y2))
        coords = tuple(
            np.stack([ca, cb], axis=0) for ca, cb in zip(args[0].data, args[1].data)
        )
        return point(tuple(np.atleast_2d(c) for c in coords), True)

    return call


def _line(shape: str) -> BuiltinFn:
    """``line(P, Q)`` / ``ray(P, Q)``: plane only, undefined for P = Q."""

    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 2)
        for a in args:
            if a.kind != KIND_POINT:
                raise MathError(f"{shape} richiede due punti")
            if len(a.data) != 2:
                raise MathError(f"{shape} richiede punti del piano (2 coordinate)")
        x1, y1 = _point(args[0], shape)
        x2, y2 = _point(args[1], shape)
        fx1, fy1, fx2, fy2 = _floats(x1, y1, x2, y2)
        if not all(math.isfinite(v) for v in (fx1, fy1, fx2, fy2)):
            return _undefined(shape, 4)
        if fx1 == fx2 and fy1 == fy2:
            return _undefined(shape, 4)
        return geo(shape, (x1, y1, x2, y2))

    return call


def _circle(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``circle(C, P)`` or ``circle(C, r)``: the second argument decides.
    Radius <= 0 (or undefined) makes the object undefined."""
    _arity(args, 2)
    cx, cy = _point(args[0], "circle")
    second = args[1]
    if second.kind == KIND_POINT:
        px, py = _point(second, "circle")
        with np.errstate(all="ignore"):
            r_arr = np.hypot(cx - px, cy - py)
    elif second.kind == KIND_NUMBER:
        if second.is_list:
            raise MathError("circle(C, r): il raggio non può essere una lista")
        r_arr = np.asarray(expect_number(second), dtype=np.float64).reshape(-1)[:1]
        if r_arr.size == 0:
            r_arr = NAN
    else:
        raise MathError("circle(C, P) oppure circle(C, r): il secondo argomento "
                        "è un punto o un numero")
    fcx, fcy = _floats(cx, cy)
    fr = float(r_arr.reshape(-1)[0])
    if not math.isfinite(fcx) or not math.isfinite(fcy) or not (fr > 0.0):
        return _undefined("circle", 2, 1)
    return geo("circle", (cx, cy), r_arr.reshape(1))


def _arc(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``arc(P, Q, R)``: the arc from P to R that passes through Q.
    Collinear points (or P = R): undefined."""
    _arity(args, 3)
    px, py = _point(args[0], "arc")
    qx, qy = _point(args[1], "arc")
    rx, ry = _point(args[2], "arc")
    fxp, fyp, fxq, fyq, fxr, fyr = _floats(px, py, qx, qy, rx, ry)
    if not all(math.isfinite(v) for v in (fxp, fyp, fxq, fyq, fxr, fyr)):
        return _undefined("arc", 8, 1)
    if fxp == fxr and fyp == fyr:
        return _undefined("arc", 8, 1)
    det = 2.0 * (fxp * (fyq - fyr) + fxq * (fyr - fyp) + fxr * (fyp - fyq))
    scale = max(abs(det), 1e-300)
    if abs(det) <= _TOL * scale:
        return _undefined("arc", 8, 1)  # collinear
    s2 = fxp * fxp + fyp * fyp
    t2 = fxq * fxq + fyq * fyq
    u2 = fxr * fxr + fyr * fyr
    ux = (s2 * (fyq - fyr) + t2 * (fyr - fyp) + u2 * (fyp - fyq)) / det
    uy = (s2 * (fxr - fxq) + t2 * (fxp - fxr) + u2 * (fxq - fxp)) / det
    r = math.hypot(fxp - ux, fyp - uy)
    if not math.isfinite(r) or r <= 0.0:
        return _undefined("arc", 8, 1)
    return geo(
        "arc", (px, py, qx, qy, rx, ry, np.array([ux]), np.array([uy])),
        (np.array([r]),),
    )


def _polygon(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``polygon(P, Q, R, ...)`` or ``polygon(L)``: at least 3 points."""
    if not args:
        raise MathError("polygon richiede almeno 3 punti")
    if len(args) == 1:
        v = args[0]
        if v.kind == KIND_POINT and v.is_list and len(v.data) == 2:
            xs, ys = (np.asarray(c, dtype=np.float64).reshape(-1) for c in v.data)
            if xs.size < 3:
                raise MathError("polygon richiede almeno 3 punti")
            return geo("polygon", (xs, ys))
        raise MathError("polygon(L) richiede una lista di punti")
    pts = [_point(a, "polygon") for a in args]
    if len(pts) < 3:
        raise MathError("polygon richiede almeno 3 punti")
    xs = np.array([float(p[0].reshape(-1)[0]) for p in pts])
    ys = np.array([float(p[1].reshape(-1)[0]) for p in pts])
    return geo("polygon", (xs, ys))


def _angle(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``angle(P, V, Q)``: the convex angle 0..pi at V, in the unit set
    in the settings, as a plain number usable in calculations."""
    _arity(args, 3)
    px, py = _point(args[0], "angle")
    vx, vy = _point(args[1], "angle")
    qx, qy = _point(args[2], "angle")
    with np.errstate(all="ignore"):
        ux, uy = px - vx, py - vy
        wx, wy = qx - vx, qy - vy
        cross = ux * wy - uy * wx
        dot = ux * wx + uy * wy
        rad = np.abs(np.arctan2(cross, dot))
        out = rad / _angle_scale()
    return number(np.where(np.isfinite(out), out, np.nan))


# -- constructions ---------------------------------------------------------------


def _midpoint_fn(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``midpoint(P, Q)`` of two points, or ``midpoint(s)`` of a segment."""
    if len(args) == 1:
        spec = _spec(args[0], "midpoint", ("segment",))
        x1, y1, x2, y2 = _point_arrays(spec)
        with np.errstate(all="ignore"):
            return point((((x1 + x2) / 2.0), ((y1 + y2) / 2.0)))
    _arity(args, 2)
    pa = expect_point(args[0], "midpoint")
    pb = expect_point(args[1], "midpoint")
    if len(pa) != len(pb):
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    coords = tuple((ca + cb) / 2.0 for ca, cb in zip(pa, pb))
    return point(coords, args[0].is_list or args[1].is_list)


def _point_arrays(spec: GeometrySpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = (np.asarray(c, dtype=np.float64).reshape(1) for c in spec.coords)
    return x1, y1, x2, y2


def _line_through(
    p: tuple[np.ndarray, np.ndarray], direction: tuple[np.ndarray, np.ndarray]
) -> Value:
    px, py = p
    dx, dy = direction
    with np.errstate(all="ignore"):
        ex, ey = px + dx, py + dy
    return geo("line", (px, py, ex, ey))


def _direction_of(spec: GeometrySpec) -> tuple[np.ndarray, np.ndarray] | None:
    """The direction vector of a line-like object, or ``None`` when
    undefined (zero length)."""
    x1, y1, x2, y2 = _point_arrays(spec)
    with np.errstate(all="ignore"):
        dx, dy = x2 - x1, y2 - y1
    vals = _floats(dx, dy)
    if not all(math.isfinite(v) for v in vals) or vals == (0.0, 0.0):
        return None
    return dx, dy


def _parallel(args: list[Value], ctx: BuiltinCtx, sign: float) -> Value:
    """``parallel(l, P)`` / ``perpendicular(l, P)``: ``sign`` is +1 for
    the same direction, -1 to rotate it by 90 degrees."""
    _arity(args, 2)
    spec = _spec(args[0], "parallel/perpendicular", LINE_LIKE)
    px, py = _point(args[1], "parallel/perpendicular")
    d = _direction_of(spec)
    if d is None:
        return _undefined("line", 4)
    dx, dy = d
    with np.errstate(all="ignore"):
        nx, ny = sign * -dy, sign * dx
    return _line_through((px, py), (nx, ny))


def _bisector(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``bisector(P, V, Q)``: the line through V that halves the angle."""
    _arity(args, 3)
    px, py = _point(args[0], "bisector")
    vx, vy = _point(args[1], "bisector")
    qx, qy = _point(args[2], "bisector")
    with np.errstate(all="ignore"):
        ux, uy = px - vx, py - vy
        wx, wy = qx - vx, qy - vy
    lu = math.hypot(*_floats(ux, uy))
    lw = math.hypot(*_floats(wx, wy))
    if not (lu > 0.0) or not (lw > 0.0):
        return _undefined("line", 4)
    with np.errstate(all="ignore"):
        bx, by = ux / lu + wx / lw, uy / lu + wy / lw
    if math.hypot(*_floats(bx, by)) <= _TOL:
        return _undefined("line", 4)  # opposite rays: no bisector
    return _line_through((vx, vy), (bx, by))


# -- intersections (block 4) ------------------------------------------------------


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _on_support(shape: str, spec: GeometrySpec, x: float, y: float) -> bool:
    """Is the point inside the segment / ray / arc (lines and circles
    hold everywhere on their support)?"""
    if shape in ("line", "circle"):
        return True
    if not all(math.isfinite(v) for v in (x, y)):
        return False
    if shape == "ray":
        x1, y1, x2, y2 = _line_points(spec)
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        if length2 <= 0.0:
            return False
        t = ((x - x1) * dx + (y - y1) * dy) / length2
        return t >= -_TOL
    if shape in ("segment", "vector"):
        x1, y1, x2, y2 = _line_points(spec)
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        if length2 <= 0.0:
            return False
        t = ((x - x1) * dx + (y - y1) * dy) / length2
        return -_TOL <= t <= 1.0 + _TOL
    if shape == "arc":
        angles = _arc_angles(spec)
        if angles is None:
            return False
        start, sweep, radius = angles
        tx = math.atan2(y - spec.coords[6], x - spec.coords[7])
        delta = (tx - start) % (2.0 * math.pi)
        if sweep >= 0.0:
            return delta <= sweep + _TOL
        return delta >= sweep - _TOL
    return False


def _line_line(a: GeometrySpec, b: GeometrySpec) -> list[tuple[float, float]]:
    ax, ay, bx0, by0 = _line_points(a)
    cx, cy, dx0, dy0 = _line_points(b)
    d1x, d1y = bx0 - ax, by0 - ay
    d2x, d2y = dx0 - cx, dy0 - cy
    denom = _cross(d1x, d1y, d2x, d2y)
    scale = math.hypot(d1x, d1y) * math.hypot(d2x, d2y)
    if scale <= 0.0 or abs(denom) <= _TOL * scale:
        return []  # parallel or coincident: undefined
    t = _cross(cx - ax, cy - ay, d2x, d2y) / denom
    return [(ax + t * d1x, ay + t * d1y)]


def _line_circle(line_spec: GeometrySpec, circle_spec: GeometrySpec) -> list[tuple[float, float]]:
    """Solutions on the whole line, ordered along the line direction."""
    lx, ly, lx2, ly2 = _line_points(line_spec)
    ccx, ccy, r = _circle_data(circle_spec)
    dx, dy = lx2 - lx, ly2 - ly
    qa = dx * dx + dy * dy
    if qa <= 0.0:
        return []
    qx, qy = lx - ccx, ly - ccy
    qb = 2.0 * (dx * qx + dy * qy)
    qc = qx * qx + qy * qy - r * r
    disc = qb * qb - 4.0 * qa * qc
    scale = max(qb * qb, 4.0 * abs(qa * qc))
    if scale <= 0.0:
        return []
    if disc < -_TOL * scale:
        return []
    if disc <= _TOL * scale:
        t = -qb / (2.0 * qa)  # tangent: the two solutions coincide
        return [(lx + t * dx, ly + t * dy)]
    root = math.sqrt(disc)
    t1 = (-qb - root) / (2.0 * qa)
    t2 = (-qb + root) / (2.0 * qa)
    return [(lx + t1 * dx, ly + t1 * dy), (lx + t2 * dx, ly + t2 * dy)]


def _circle_circle(a: GeometrySpec, b: GeometrySpec) -> list[tuple[float, float]]:
    """Ordered along the left of the vector from the center of ``a`` to
    the center of ``b`` (never by x coordinate)."""
    ax, ay, ra = _circle_data(a)
    bx, by, rb = _circle_data(b)
    dx, dy = bx - ax, by - ay
    dist = math.hypot(dx, dy)
    if dist <= 0.0 or ra <= 0.0 or rb <= 0.0:
        return []  # coincident centers or degenerate: undefined
    along = (ra * ra - rb * rb + dist * dist) / (2.0 * dist)
    h2 = ra * ra - along * along
    scale = max(ra * ra, rb * rb, dist * dist, along * along)
    if scale <= 0.0:
        return []
    if h2 < -_TOL * scale:
        return []
    ux, uy = dx / dist, dy / dist
    px, py = ax + along * ux, ay + along * uy
    if h2 <= _TOL * scale:
        return [(px, py)]  # tangent
    h = math.sqrt(h2)
    nx, ny = -uy, ux  # the left normal of a->b
    return [(px + h * nx, py + h * ny), (px - h * nx, py - h * ny)]


def _support_solutions(a: GeometrySpec, b: GeometrySpec) -> list[tuple[float, float]]:
    if a.shape in ("polygon",) or b.shape in ("polygon",):
        raise MathError("con i poligoni non si calcolano intersezioni")
    if a.shape in LINE_LIKE and b.shape in LINE_LIKE:
        return _line_line(a, b)
    if a.shape in LINE_LIKE and b.shape in CIRCLE_LIKE:
        return _line_circle(a, b)
    if a.shape in CIRCLE_LIKE and b.shape in LINE_LIKE:
        return _line_circle(b, a)  # the order follows the line direction
    if a.shape in CIRCLE_LIKE and b.shape in CIRCLE_LIKE:
        return _circle_circle(a, b)
    return []


def _intersection(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``intersection(a, b)`` and ``intersection(a, b, n)``: the nth point
    where the two supports meet, if it lies inside both objects."""
    _arity_in(args, 2, 3)
    for a in args[:2]:
        if a.kind != KIND_GEOMETRY or a.data.shape not in INTERSECTABLE:
            raise MathError(f"intersection richiede {_what_list(INTERSECTABLE)}")
    a, b = a.data, b.data
    n = 1
    if len(args) == 3:
        nv = _scalar(args[2], "n dell'intersezione")
        if math.isfinite(nv):
            rounded = int(round(nv))
            if rounded != nv or rounded not in (1, 2):
                raise MathError("l'intersezione accetta n = 1 o n = 2")
            n = rounded
    solutions = _support_solutions(a, b)
    if n > len(solutions):
        return point((NAN, NAN))
    x, y = solutions[n - 1]
    if not (_on_support(a.shape, a, x, y) and _on_support(b.shape, b, x, y)):
        return point((NAN, NAN))  # outside the segment/ray/arc: undefined
    return point((np.array([x]), np.array([y])))


# -- glider ------------------------------------------------------------------------


def _glider(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``glider(oggetto, t)``: a point constrained to the object.

    Segment, vector and arc: ``t`` from 0 to 1, clamped to the ends.
    Line: ``P + t(Q-P)`` anywhere.  Ray: like the line with ``t >= 0``.
    Circle: ``t`` in turns from the +x direction.  Polygon: fraction of
    the perimeter."""
    _arity(args, 2)
    obj = args[0]
    if obj.kind != KIND_GEOMETRY:
        raise MathError("glider richiede un oggetto geometrico")
    t = _scalar(args[1], "il parametro del glider")
    spec = obj.data
    shape = spec.shape
    if not math.isfinite(t):
        return point((NAN, NAN))
    if shape in ("segment", "vector", "line", "ray"):
        x1, y1, x2, y2 = _floats(*spec.coords)
        if shape in ("segment", "vector"):
            t = min(max(t, 0.0), 1.0)
        elif shape == "ray":
            t = max(t, 0.0)
        with np.errstate(all="ignore"):
            gx = np.array([x1 + t * (x2 - x1)])
            gy = np.array([y1 + t * (y2 - y1)])
        if not np.isfinite(gx[0]) or not np.isfinite(gy[0]):
            return point((NAN, NAN))
        return point((gx, gy))
    if shape == "circle":
        cx, cy, r = _circle_data(spec)
        if not all(math.isfinite(v) for v in (cx, cy, r)):
            return point((NAN, NAN))
        theta = 2.0 * math.pi * t
        return point(
            (np.array([cx + r * math.cos(theta)]), np.array([cy + r * math.sin(theta)]))
        )
    if shape == "arc":
        angles = _arc_angles(spec)
        if angles is None:
            return point((NAN, NAN))
        start, sweep, r = angles
        t = min(max(t, 0.0), 1.0)
        theta = start + t * sweep
        cx, cy = float(spec.coords[6].reshape(-1)[0]), float(spec.coords[7].reshape(-1)[0])
        return point(
            (np.array([cx + r * math.cos(theta)]), np.array([cy + r * math.sin(theta)]))
        )
    if shape == "polygon":
        return _polygon_glider(spec, t)
    raise MathError("glider richiede un segmento, un vettore, una retta, "
                    "una semiretta, una circonferenza, un arco o un poligono")


def _polygon_glider(spec: GeometrySpec, t: float) -> Value:
    xs = np.asarray(spec.coords[0], dtype=np.float64).reshape(-1)
    ys = np.asarray(spec.coords[1], dtype=np.float64).reshape(-1)
    n = xs.size
    t = min(max(t, 0.0), 1.0)
    if n == 0 or not all(math.isfinite(xs).all() and math.isfinite(ys).all()):
        return point((NAN, NAN))
    lengths = np.hypot(np.roll(xs, -1) - xs, np.roll(ys, -1) - ys)
    total = float(lengths.sum())
    if total <= 0.0:
        return point((NAN, NAN))
    target = t * total
    acc = 0.0
    for i in range(n):
        edge = float(lengths[i])
        if target <= acc + edge or i == n - 1:
            f = 0.0 if edge <= 0.0 else (target - acc) / edge
            gx = float(xs[i]) + f * (float(np.roll(xs, -1)[i]) - float(xs[i]))
            gy = float(ys[i]) + f * (float(np.roll(ys, -1)[i]) - float(ys[i]))
            return point((np.array([gx]), np.array([gy])))
        acc += edge
    return point((NAN, NAN))


# -- measures ------------------------------------------------------------------------


def _length_fn(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``length`` of a segment, vector or arc; on a list of numbers it
    stays the list length (the choice follows ``args[0].kind``)."""
    _arity(args, 1)
    v = args[0]
    if v.kind == KIND_NUMBER:
        arr = expect_number(v)
        if arr.ndim < 2:
            raise MathError("length vuole una lista")
        return number(np.full(ctx.size, float(arr.shape[0])))
    spec = _spec(v, "length", ("segment", "vector", "arc"))
    if spec.shape == "arc":
        angles = _arc_angles(spec)
        if angles is None:
            return number(NAN)
        _, sweep, r = angles
        return number(np.array([abs(sweep) * r]))
    x1, y1, x2, y2 = _floats(*spec.coords)
    with np.errstate(all="ignore"):
        out = math.hypot(x2 - x1, y2 - y1)
    return number(np.array([out]) if math.isfinite(out) else NAN)


def _perimeter(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``perimeter`` of a polygon (all sides, closing one included) or of
    a circle (its circumference)."""
    _arity(args, 1)
    spec = _spec(args[0], "perimeter", ("polygon", "circle"))
    if spec.shape == "circle":
        _, _, r = _circle_data(spec)
        out = math.tau * r
        return number(np.array([out]) if math.isfinite(out) else NAN)
    xs = np.asarray(spec.coords[0], dtype=np.float64).reshape(-1)
    ys = np.asarray(spec.coords[1], dtype=np.float64).reshape(-1)
    if xs.size == 0 or not (math.isfinite(xs).all() and math.isfinite(ys).all()):
        return number(NAN)
    lengths = np.hypot(np.roll(xs, -1) - xs, np.roll(ys, -1) - ys)
    out = float(lengths.sum())
    return number(np.array([out]) if math.isfinite(out) else NAN)


def _area(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``area`` of a circle or of a polygon (shoelace, orientation free)."""
    _arity(args, 1)
    spec = _spec(args[0], "area", ("polygon", "circle"))
    if spec.shape == "circle":
        _, _, r = _circle_data(spec)
        out = math.pi * r * r
        return number(np.array([out]) if math.isfinite(out) else NAN)
    xs = np.asarray(spec.coords[0], dtype=np.float64).reshape(-1)
    ys = np.asarray(spec.coords[1], dtype=np.float64).reshape(-1)
    if xs.size == 0 or not (math.isfinite(xs).all() and math.isfinite(ys).all()):
        return number(NAN)
    crossed = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    out = abs(crossed) / 2.0
    return number(np.array([out]) if math.isfinite(out) else NAN)


def _radius(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``radius`` of a circle or of an arc."""
    _arity(args, 1)
    spec = _spec(args[0], "radius", CIRCLE_LIKE)
    if spec.shape == "arc":
        _, _, r = _arc_angles(spec)
        if r is None:
            return number(NAN)
        return number(np.array([r]))
    _, _, r = _circle_data(spec)
    return number(np.array([r]) if math.isfinite(r) else NAN)


def _slope(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``slope`` of a line, segment, ray or vector; vertical: undefined."""
    _arity(args, 1)
    spec = _spec(args[0], "slope", LINE_LIKE)
    x1, y1, x2, y2 = _line_points(spec)
    dx, dy = x2 - x1, y2 - y1
    if dx == 0.0 or not math.isfinite(dx) or not math.isfinite(dy):
        return number(NAN)
    return number(np.array([dy / dx]))


# -- transformations --------------------------------------------------------------------


def _apply_to_value(
    v: Value, what: str, move: "Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]",
    scale: float = 1.0, center: tuple[np.ndarray, np.ndarray] | None = None,
) -> Value:
    """Apply ``move`` (plus an optional dilation about ``center``) to every
    defining point of a point value or of a geometry object.  The result
    has the same kind and shape as the argument."""
    if v.kind == KIND_POINT:
        coords = list(v.data)
        if len(coords) >= 2:
            coords[0], coords[1] = _move_point(
                coords[0], coords[1], move, scale, center
            )
        return point(tuple(coords), v.is_list)
    spec = _expect_any_geometry(v, what)
    shapes = spec.shape
    if shapes in LINE_LIKE:
        x1, y1, x2, y2 = (np.asarray(c, dtype=np.float64).reshape(1) for c in spec.coords)
        nx1, ny1 = _move_point(x1, y1, move, scale, center)
        nx2, ny2 = _move_point(x2, y2, move, scale, center)
        return geo(shapes, (nx1, ny1, nx2, ny2))
    if shapes == "circle":
        cx, cy = (np.asarray(c, dtype=np.float64).reshape(1) for c in spec.coords[:2])
        r = np.asarray(spec.extra[0], dtype=np.float64).reshape(1)
        ncx, ncy = _move_point(cx, cy, move, scale, center)
        return geo(shapes, (ncx, ncy), (r * abs(scale) if scale != 1.0 else r,))
    if shapes == "arc":
        arrs = [np.asarray(c, dtype=np.float64).reshape(1) for c in spec.coords]
        moved: list[np.ndarray] = []
        for i in range(0, 8, 2):
            mx, my = _move_point(arrs[i], arrs[i + 1], move, scale, center)
            moved.extend((mx, my))
        r = np.asarray(spec.extra[0], dtype=np.float64).reshape(1)
        return geo(shapes, tuple(moved), (r * abs(scale) if scale != 1.0 else r,))
    if shapes == "polygon":
        xs = np.asarray(spec.coords[0], dtype=np.float64)
        ys = np.asarray(spec.coords[1], dtype=np.float64)
        nxs, nys = _move_point(xs, ys, move, scale, center)
        return geo(shapes, (nxs, nys))
    raise MathError(f"{what} non può trasformare questo oggetto")


def _move_point(
    x: np.ndarray, y: np.ndarray,
    move: "Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]",
    scale: float, center: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(all="ignore"):
        if scale != 1.0 and center is not None:
            x, y = center[0] + scale * (x - center[0]), center[1] + scale * (y - center[1])
        return move(x, y)


def _expect_any_geometry(v: Value, what: str) -> GeometrySpec:
    if v.kind != KIND_GEOMETRY:
        raise MathError(f"{what} richiede un punto o un oggetto geometrico")
    return v.data


def _translate(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``translate(o, v)`` with ``v`` a vector or a point."""
    _arity(args, 2)
    o = args[0]
    if o.kind not in (KIND_POINT, KIND_GEOMETRY):
        raise MathError("translate richiede un punto o un oggetto geometrico")
    v = args[1]
    if v.kind == KIND_POINT:
        vx, vy = _point(v, "translate")
    elif v.kind == KIND_GEOMETRY and v.data.shape == "vector":
        spec = v.data
        vx, vy = np.asarray(spec.coords[2], dtype=np.float64) - np.asarray(spec.coords[0], dtype=np.float64), \
                 np.asarray(spec.coords[3], dtype=np.float64) - np.asarray(spec.coords[1], dtype=np.float64)
    else:
        raise MathError("translate(O, v) richiede un vettore o un punto")

    def move(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x + vx, y + vy

    return _apply_to_value(o, "translate", move)


def _rotate(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``rotate(o, C, angle)``: counter-clockwise, in the unit set in the
    settings."""
    _arity(args, 3)
    o = args[0]
    if o.kind not in (KIND_POINT, KIND_GEOMETRY):
        raise MathError("rotate richiede un punto o un oggetto geometrico")
    cx, cy = _point(args[1], "rotate")
    deg = _scalar(args[2], "l'angolo di rotate")
    rad = deg * _angle_scale()
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    def move(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(all="ignore"):
            dx, dy = x - cx, y - cy
            return cx + cos_a * dx - sin_a * dy, cy + sin_a * dx + cos_a * dy

    return _apply_to_value(o, "rotate", move)


def _reflect(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``reflect(o, l)``: mirror across the line through ``l``."""
    _arity(args, 2)
    o = args[0]
    if o.kind not in (KIND_POINT, KIND_GEOMETRY):
        raise MathError("reflect richiede un punto o un oggetto geometrico")
    spec = _spec(args[1], "reflect", LINE_LIKE)
    x1, y1, x2, y2 = _point_arrays(spec)
    with np.errstate(all="ignore"):
        dx, dy = x2 - x1, y2 - y1
    length2 = float((dx * dx + dy * dy).reshape(-1)[0])
    if not math.isfinite(length2) or length2 <= 0.0:
        raise MathError("reflect richiede una retta, un segmento, una semiretta "
                        "o un vettore con due punti distinti")
    ddx, ddy = float(dx.reshape(-1)[0]), float(dy.reshape(-1)[0])
    px, py = float(x1.reshape(-1)[0]), float(y1.reshape(-1)[0])

    def move(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(all="ignore"):
            wx, wy = x - px, y - py
            proj = (wx * ddx + wy * ddy) / length2
            fx, fy = px + proj * ddx, py + proj * ddy
            return 2.0 * fx - x, 2.0 * fy - y

    return _apply_to_value(o, "reflect", move)


def _dilate(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``dilate(o, C, k)``: scale about C; ``k`` negative is allowed,
    ``k = 0`` is undefined for objects (a point becomes C)."""
    _arity(args, 3)
    o = args[0]
    if o.kind not in (KIND_POINT, KIND_GEOMETRY):
        raise MathError("dilate richiede un punto o un oggetto geometrico")
    cx, cy = _point(args[1], "dilate")
    k = _scalar(args[2], "il fattore di dilatazione")
    if o.kind == KIND_GEOMETRY:
        spec = o.data
        if not math.isfinite(k) or k == 0.0:
            return _undefined(spec.shape, len(spec.coords), len(spec.extra))
    elif not math.isfinite(k):
        return point((NAN, NAN))

    def move(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x, y

    return _apply_to_value(o, "dilate", move, scale=k, center=(cx, cy))


# -- the dispatch table ---------------------------------------------------------------

GEOMETRY_FNS: dict[str, BuiltinFn] = {
    "segment": _segment_or_vector("segment"),
    "vector": _segment_or_vector("vector"),
    "line": _line("line"),
    "ray": _line("ray"),
    "circle": _circle,
    "arc": _arc,
    "polygon": _polygon,
    "angle": _angle,
    "midpoint": _midpoint_fn,
    "parallel": lambda args, ctx: _parallel(args, ctx, 1.0),
    "perpendicular": lambda args, ctx: _parallel(args, ctx, -1.0),
    "bisector": _bisector,
    "intersection": _intersection,
    "glider": _glider,
    "length": _length_fn,
    "perimeter": _perimeter,
    "area": _area,
    "radius": _radius,
    "slope": _slope,
    "translate": _translate,
    "rotate": _rotate,
    "reflect": _reflect,
    "dilate": _dilate,
}