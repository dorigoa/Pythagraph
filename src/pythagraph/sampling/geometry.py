"""From a geometry object to canvas segments (phase 14a).

Pure float64, no Qt and no wgpu: the controller calls
:func:`geometry_segments` on the interface thread (these rows are cheap
and must follow the mouse), the figures are rebuilt when the view
changes.  Segments and polygon sides come as they are; lines and rays
are cut at the view bounds extended by one screen per side; circles and
arcs become 256-segment polylines.  An undefined object (any ``NaN``)
gives no segments at all.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.values import GeometrySpec

ARC_SEGMENTS = 256

# World bounds the sampler clips to: (xmin, ymin, xmax, ymax).
Bounds = tuple[float, float, float, float]


def geometry_segments(spec: GeometrySpec, bounds: Bounds) -> tuple[np.ndarray, np.ndarray]:
    """``(segs, groups)``: ``(n, 2, 2)`` float64 world points and the
    contiguous-run ids (one polyline per shape, so all zeros)."""
    if spec.shape == "segment" or spec.shape == "vector":
        return _two_point(spec)
    if spec.shape == "polygon":
        return _polygon(spec)
    if spec.shape == "circle":
        return _circle_arc(spec, full=True)
    if spec.shape == "arc":
        return _circle_arc(spec, full=False)
    if spec.shape == "line":
        return _clipped(spec, bounds, ray=False)
    if spec.shape == "ray":
        return _clipped(spec, bounds, ray=True)
    return _empty()


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((0, 2, 2), dtype=np.float64),
        np.zeros(0, dtype=np.int32),
    )


def _coords(spec: GeometrySpec) -> tuple[float, ...] | None:
    vals = tuple(float(c.reshape(-1)[0]) for c in spec.coords)
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _polyline(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 2)`` points to ``(n - 1, 2, 2)`` segments, one group."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] < 2:
        return _empty()
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    groups = np.zeros(segs.shape[0], dtype=np.int32)
    return segs, groups


def _two_point(spec: GeometrySpec) -> tuple[np.ndarray, np.ndarray]:
    vals = _coords(spec)
    if vals is None:
        return _empty()
    x1, y1, x2, y2 = vals
    return _polyline(np.array([[x1, y1], [x2, y2]]))


def _polygon(spec: GeometrySpec) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(spec.coords[0], dtype=np.float64).reshape(-1)
    ys = np.asarray(spec.coords[1], dtype=np.float64).reshape(-1)
    if xs.size < 2 or not (math.isfinite(xs).all() and math.isfinite(ys).all()):
        return _empty()
    pts = np.stack([xs, ys], axis=1)
    closed = np.vstack([pts, pts[:1]])  # the closing side is included
    return _polyline(closed)


def _circle_arc(spec: GeometrySpec, full: bool) -> tuple[np.ndarray, np.ndarray]:
    vals = tuple(float(c.reshape(-1)[0]) for c in spec.coords)
    extra = float(spec.extra[0].reshape(-1)[0]) if spec.extra else math.nan
    if full:
        if len(vals) < 2 or not all(math.isfinite(v) for v in vals[:2]):
            return _empty()
        if not math.isfinite(extra) or extra <= 0.0:
            return _empty()
        cx, cy = vals[0], vals[1]
        theta = np.linspace(0.0, 2.0 * math.pi, ARC_SEGMENTS + 1)
    else:
        if len(vals) < 8 or not all(math.isfinite(v) for v in vals + [extra]):
            return _empty()
        if extra <= 0.0:
            return _empty()
        px, py, qx, qy, rx, ry, cx, cy = vals
        tp = math.atan2(py - cy, px - cx)
        tq = math.atan2(qy - cy, qx - cx)
        tr = math.atan2(ry - cy, rx - cx)
        two_pi = 2.0 * math.pi
        ccw = ((tq - tp) % two_pi) <= ((tr - tp) % two_pi)
        sweep = (tr - tp) % two_pi if ccw else ((tr - tp) % two_pi) - two_pi
        theta = tp + np.linspace(0.0, sweep, ARC_SEGMENTS + 1)
    pts = np.stack(
        [cx + extra * np.cos(theta), cy + extra * np.sin(theta)], axis=1
    )
    return _polyline(pts)


def _clipped(spec: GeometrySpec, bounds: Bounds, ray: bool) -> tuple[np.ndarray, np.ndarray]:
    """A line or a ray cut at the (extended) view box, in float64: the
    parametric slab method on both axes."""
    vals = _coords(spec)
    if vals is None:
        return _empty()
    x1, y1, x2, y2 = vals
    dx, dy = x2 - x1, y2 - y1
    if dx == 0.0 and dy == 0.0:
        return _empty()
    xmin, ymin, xmax, ymax = bounds
    t0, t1 = -math.inf, math.inf
    for p, d, lo, hi in (
        (x1, dx, xmin, xmax),
        (y1, dy, ymin, ymax),
    ):
        if d == 0.0:
            if p < lo or p > hi:
                return _empty()  # parallel and outside: nothing to draw
            continue
        a, b = (lo - p) / d, (hi - p) / d
        if a > b:
            a, b = b, a
        t0 = max(t0, a)
        t1 = min(t1, b)
    if ray:
        t0 = max(t0, 0.0)
    if t0 > t1:
        return _empty()
    return _polyline(
        np.array([[x1 + t0 * dx, y1 + t0 * dy], [x1 + t1 * dx, y1 + t1 * dy]])
    )