"""Ear clipping triangulation of simple polygons.

Used to fill polygon point-lists, concave ones included.  Simple ear
clipping: at every step the first convex vertex whose triangle contains no
other vertex is cut off.  A simple polygon always has at least two ears,
so the loop ends; if no ear is found (self-intersecting input) the
remaining fan is dropped rather than producing wrong triangles.
"""

from __future__ import annotations

import numpy as np

MAX_VERTICES = 2000


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _point_in_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    d1 = _cross(a, b, p)
    d2 = _cross(b, c, p)
    d3 = _cross(c, a, p)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    return not (has_pos and has_neg)


def triangulate_polygon(vertices: np.ndarray) -> np.ndarray:
    """Triangles ``(m, 3)`` int32 indexing ``vertices (n, 2)`` float64.

    Returns an empty array when the polygon is too small, too large or
    contains a vertex repeated in a way that blocks the clipping.
    """
    v = np.asarray(vertices, dtype=np.float64)
    n = v.shape[0]
    if n < 3 or n > MAX_VERTICES or not np.isfinite(v).all():
        return np.zeros((0, 3), np.int32)
    signed = 0.0
    for i in range(n):
        x0, y0 = v[i]
        x1, y1 = v[(i + 1) % n]
        signed += x0 * y1 - x1 * y0
    order = list(range(n)) if signed > 0 else list(range(n - 1, -1, -1))

    triangles: list[tuple[int, int, int]] = []
    while len(order) > 3:
        ear = -1
        m = len(order)
        for j in range(m):
            ia, ib, ic = order[(j - 1) % m], order[j], order[(j + 1) % m]
            a, b, c = v[ia], v[ib], v[ic]
            if _cross(a, b, c) <= 0.0:
                continue  # reflex vertex: never an ear tip
            lo = np.minimum(np.minimum(a, b), c)
            hi = np.maximum(np.maximum(a, b), c)
            cand = [
                k for k in order
                if k not in (ia, ib, ic)
                and np.all(v[k] >= lo) and np.all(v[k] <= hi)
            ]
            if all(not _point_in_triangle(v[k], a, b, c) for k in cand):
                ear = j
                break
        if ear < 0:
            break  # not a simple polygon: keep what we have
        m = len(order)
        ia, ib, ic = order[(ear - 1) % m], order[ear], order[(ear + 1) % m]
        triangles.append((ia, ib, ic))
        order.pop(ear)
    if len(order) == 3:
        triangles.append((order[0], order[1], order[2]))
    return np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
