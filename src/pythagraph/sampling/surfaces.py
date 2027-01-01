"""Triangular meshes for 3D surfaces and adaptive sampling of 3D curves.

Pure NumPy (no Qt, no GPU, no ``core``): the caller passes a *position*
callback ``position(u, v)`` returning ``(X, Y, Z)`` float64 arrays, plus
the box center and half-extents.  Normals come from central differences
in *normalized* space, so axes with very different world scales still
light up correctly.

Quad handling:

* four valid corners: the quad center is evaluated once (vectorized).
  A small deviation from the corner mean keeps two triangles; a larger
  one (a fold or cliff that *does* smooth out) keeps four triangles
  around the quad center; a deviation that does not shrink marks a
  branch jump and the quad is discarded;
* one to three valid corners: ten bisections along the parameter edges
  running into an invalid corner place a vertex as close to the domain
  border as possible, so surfaces like ``sqrt(4 - x^2 - y^2)`` reach the
  edge of their domain;
* no valid corner: skipped.

The mesh has no cracks: two neighbouring quads always share the whole
edge, so no quad may add a vertex in the middle of an edge with two
valid ends, and no border quad may be left out.

The special quads are handled in batches, never point by point: a dome
has thousands of them along its rim.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .adaptive import SamplingCancelled

F = Callable[..., np.ndarray]

# Bisections along a parameter edge heading into the invalid corner.
BISECTIONS = 10
# Center deviation (relative to the corner spread) for plain triangles.
FLAT_DEV = 0.15
# Above this relative deviation the quad is a jump, not a slope.
JUMP_DEV = 0.5
# Safety cap on the fan quads and on the border quads of one mesh.
MAX_SPECIAL_QUADS = 20_000
# Adaptive curve: split intervals whose projected endpoints are farther.
CURVE_TOL_PX = 2.0
CURVE_LEVELS = 6
CURVE_MAX_POINTS = 400_000


class SurfaceCancelled(SamplingCancelled):
    """Raised when the worker must drop the current mesh (the worker
    treats it like the 2D :class:`SamplingCancelled`: job dropped, no error)."""


class _Extra:
    """Vertices appended after the ``base`` ones of the regular grid."""

    def __init__(self, base: int) -> None:
        self.count = base
        self.verts: list[np.ndarray] = []  # (n, 3) world
        self.norms: list[np.ndarray] = []  # (n, 3) unit or zero, cube space
        self.params: list[np.ndarray] = []  # (n, 2)

    def add(
        self, verts: np.ndarray, norms: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> np.ndarray:
        """Append one batch and return the indices of its vertices."""
        ids = np.arange(self.count, self.count + verts.shape[0], dtype=np.int64)
        self.count += verts.shape[0]
        self.verts.append(verts)
        self.norms.append(norms)
        self.params.append(np.stack([u, v], axis=1))
        return ids


def surface_mesh(
    position: F,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    nu: int,
    nv: int,
    center: np.ndarray,
    half: np.ndarray,
    cancel: Callable[[], bool] | None = None,
    clip: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mesh of ``position`` over ``[u_lo,u_hi] x [v_lo,v_hi]``.

    ``nu x nv`` grid points (endpoints included).  Returns
    ``(verts, norms, params, idx)``: world vertices ``(n, 3)``, unit
    normals ``(n, 3)``, parameters ``(n, 2)`` (used by the shader for
    the mesh-line step) and ``int32`` triangle indices ``(m, 3)``.

    ``clip(pts)`` returns the boolean mask of the world points that
    belong to the region: every triangle is cut against it with
    bisections along its edges (phase 11), so ``z = f(x, y) {x^2 + y^2
    < 4}`` ends exactly on the border instead of dropping whole
    triangles.
    """
    us = np.linspace(u_lo, u_hi, nu, dtype=np.float64)
    vs = np.linspace(v_lo, v_hi, nv, dtype=np.float64)
    U, V = np.meshgrid(us, vs, indexing="ij")
    with np.errstate(all="ignore"):
        X, Y, Z = position(U, V)
    shape = U.shape
    X = np.broadcast_to(np.asarray(X, dtype=np.float64), shape)
    Y = np.broadcast_to(np.asarray(Y, dtype=np.float64), shape)
    Z = np.broadcast_to(np.asarray(Z, dtype=np.float64), shape)
    verts = np.stack([X, Y, Z], axis=-1)  # (nu, nv, 3)
    valid = np.isfinite(verts).all(axis=-1)
    if cancel is not None and cancel():
        raise SurfaceCancelled()
    norms = _normals(verts, valid, center, half)
    params = np.stack([U, V], axis=-1)

    extra = _Extra(nu * nv)
    idx = _triangles(verts, valid, U, V, position, half, extra, cancel)
    grid_verts = np.concatenate([verts.reshape(-1, 3), *extra.verts])
    grid_norms = np.concatenate([norms.reshape(-1, 3), *extra.norms])
    grid_params = np.concatenate([params.reshape(-1, 2), *extra.params])
    _fill_normals(grid_verts, grid_norms, idx, half)
    if clip is not None:
        return _clip_mesh(grid_verts, grid_norms, grid_params, idx, clip, cancel)
    return grid_verts, grid_norms, grid_params, idx


# -- restriction clipping (phase 11) ---------------------------------------------

CLIP_BISECTIONS = 12  # bisection steps along a cut edge
CLIP_CHUNK = 1_000_000


def _clip_mask(clip: F, pts: np.ndarray, cancel: Callable[[], bool] | None) -> np.ndarray:
    out = np.ones(pts.shape[0], dtype=bool)
    for start in range(0, pts.shape[0], CLIP_CHUNK):
        if cancel is not None and cancel():
            raise SurfaceCancelled()
        sl = slice(start, min(start + CLIP_CHUNK, pts.shape[0]))
        with np.errstate(all="ignore"):
            out[sl] = np.asarray(clip(pts[sl]), dtype=bool).reshape(-1)
    return out


def _clip_mesh(
    verts: np.ndarray,
    norms: np.ndarray,
    params: np.ndarray,
    idx: np.ndarray,
    clip: F,
    cancel: Callable[[], bool] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut every triangle against ``clip`` with bisections along its
    edges: one true corner keeps a triangle ``(a, P0, P1)``, two true
    corners keep the quad ``(t0, t1, P1, P0)`` split in two triangles.
    New vertices interpolate the normals and parameters of their edge."""
    if idx.size == 0:
        return verts, norms, params, idx
    kv = _clip_mask(clip, verts, cancel)
    b = kv[idx]  # (m, 3)
    ntrue = b.sum(axis=1)
    parts = [idx[ntrue == 3]]
    sel = np.flatnonzero((ntrue == 1) | (ntrue == 2))
    if sel.size > MAX_SPECIAL_QUADS:
        sel = sel[:MAX_SPECIAL_QUADS]
    if sel.size == 0:
        return verts, norms, params, np.concatenate(parts).astype(np.int32)
    tri = idx[sel]  # (K, 3) corner indices
    bt = b[sel]
    one = bt.sum(axis=1) == 1
    rows = np.arange(sel.size)
    # Cut edges: from the true corner towards the two false ones (one
    # true corner), or from the two true corners towards the false one.
    a = np.argmax(bt, axis=1)
    f = np.argmin(bt, axis=1)
    src0 = np.where(one, a, (f + 1) % 3)
    dst0 = np.where(one, (a + 1) % 3, f)
    src1 = np.where(one, a, (f + 2) % 3)
    dst1 = np.where(one, (a + 2) % 3, f)
    p0, n0, q0 = _bisect_edge(clip, verts, norms, params, tri, src0, dst0, cancel)
    p1, n1, q1 = _bisect_edge(clip, verts, norms, params, tri, src1, dst1, cancel)
    base = verts.shape[0]
    new_v = np.empty((2 * sel.size, 3))
    new_n = np.empty((2 * sel.size, 3))
    new_q = np.empty((2 * sel.size, 2))
    new_v[0::2], new_v[1::2] = p0, p1
    new_n[0::2], new_n[1::2] = n0, n1
    new_q[0::2], new_q[1::2] = q0, q1
    i0 = base + 2 * rows
    i1 = i0 + 1
    # One true corner: (a, P0, P1); two: quad (t0, t1, P1, P0).
    parts.append(np.stack([tri[rows, a], i0, i1], axis=1)[one])
    t0 = tri[rows, (f + 1) % 3]
    t1 = tri[rows, (f + 2) % 3]
    parts.append(np.stack([t0, t1, i1], axis=1)[~one])
    parts.append(np.stack([t0, i1, i0], axis=1)[~one])
    return (
        np.concatenate([verts, new_v]),
        np.concatenate([norms, new_n]),
        np.concatenate([params, new_q]),
        np.concatenate(parts).astype(np.int32),
    )


def _bisect_edge(
    clip: F,
    verts: np.ndarray,
    norms: np.ndarray,
    params: np.ndarray,
    tri: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    cancel: Callable[[], bool] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bisect the edge ``src -> dst`` of every selected triangle (the
    source corner is inside the region).  Returns the boundary points
    and the interpolated normals/parameters."""
    rows = np.arange(tri.shape[0])
    va = verts[tri[rows, src]]
    vb = verts[tri[rows, dst]]
    na = norms[tri[rows, src]]
    nb = norms[tri[rows, dst]]
    qa = params[tri[rows, src]]
    qb = params[tri[rows, dst]]
    lo = np.zeros(va.shape[0])
    hi = np.ones(va.shape[0])
    for it in range(CLIP_BISECTIONS):
        if cancel is not None and (it & 3) == 0 and cancel():
            raise SurfaceCancelled()
        mid = 0.5 * (lo + hi)
        p = va + (vb - va) * mid[:, None]
        with np.errstate(all="ignore"):
            ok = np.asarray(clip(p), dtype=bool).reshape(-1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, mid, hi)
    t = 0.5 * (lo + hi)
    p = va + (vb - va) * t[:, None]
    n = na + (nb - na) * t[:, None]
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(nn > 1e-300, n / np.where(nn > 1e-300, nn, 1.0), 0.0)
    q = qa + (qb - qa) * t[:, None]
    return p, n, q


def _normals(
    verts: np.ndarray, valid: np.ndarray, center: np.ndarray, half: np.ndarray
) -> np.ndarray:
    """Central differences of the normalized grid (one-sided at the border)."""
    pos = (verts - center) / half  # cube coordinates: equal foreshortening
    order = 2 if min(pos.shape[:2]) >= 3 else 1
    du = np.gradient(pos, axis=0, edge_order=order)
    dv = np.gradient(pos, axis=1, edge_order=order)
    with np.errstate(all="ignore"):
        n = np.cross(du, dv)
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        out = np.where(norm > 1e-300, n / np.where(norm > 1e-300, norm, 1.0), 0.0)
    out[~valid] = 0.0
    return out


def _fill_normals(
    verts: np.ndarray, norms: np.ndarray, idx: np.ndarray, half: np.ndarray
) -> None:
    """Give the vertices left without a normal the average of their faces.

    The differences fail next to the domain border (a neighbour is
    undefined) and where the parametrization degenerates; a zero normal
    cannot be normalized by the shader.  ``norms`` is modified in place.
    """
    if idx.size == 0:
        return
    missing = ~norms.any(axis=1)
    tri = idx[missing[idx].any(axis=1)]
    if tri.size == 0:
        return
    pos = verts[tri] / half  # (m, 3, 3), cube proportions
    face = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    total = np.zeros_like(norms)
    for k in range(3):
        np.add.at(total, tri[:, k], face)
    length = np.linalg.norm(total, axis=1)
    ok = missing & (length > 1e-300)
    norms[ok] = total[ok] / length[ok, None]


def _points(position: F, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``position`` on 1-D parameters as ``(n, 3)`` world points."""
    with np.errstate(all="ignore"):
        xyz = position(u, v)
    return np.stack(
        [np.broadcast_to(np.asarray(c, dtype=np.float64), u.shape) for c in xyz],
        axis=1,
    )


def _normals_at(
    position: F, base: np.ndarray, u: np.ndarray, v: np.ndarray,
    du: np.ndarray, dv: np.ndarray, half: np.ndarray,
) -> np.ndarray:
    """Cube-space unit normals at the points ``base = position(u, v)``,
    from small differences, one-sided next to the domain border; zero
    where they do not exist (see :func:`_fill_normals`)."""

    def slope(su: np.ndarray | float, sv: np.ndarray | float) -> np.ndarray:
        plus = _points(position, u + su, v + sv)
        minus = _points(position, u - su, v - sv)
        has_plus = np.isfinite(plus).all(axis=1)[:, None]
        has_minus = np.isfinite(minus).all(axis=1)[:, None]
        # Only the direction matters, not the length of the step.
        return np.where(has_plus, plus, base) - np.where(has_minus, minus, base)

    with np.errstate(all="ignore"):
        n = np.cross(slope(du, 0.0) / half, slope(0.0, dv) / half)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        good = np.isfinite(length) & (length > 1e-300)
        return np.where(good, n / np.where(good, length, 1.0), 0.0)


# -- triangle construction ---------------------------------------------------------


def _triangles(
    verts: np.ndarray, valid: np.ndarray, U: np.ndarray, V: np.ndarray,
    position: F, half: np.ndarray, extra: _Extra,
    cancel: Callable[[], bool] | None,
) -> np.ndarray:
    """``int32`` indices into the flattened grid followed by ``extra``."""
    c00 = valid[:-1, :-1]
    c10 = valid[1:, :-1]
    c11 = valid[1:, 1:]
    c01 = valid[:-1, 1:]
    nvalid = c00.astype(np.int8) + c10 + c11 + c01
    tris: list[np.ndarray] = []
    _four_corner_quads(verts, nvalid == 4, position, U, V, half, extra, tris, cancel)
    diagonal = (nvalid == 2) & ((c00 & c11) | (c10 & c01))
    border = (nvalid == 3) | ((nvalid == 2) & ~diagonal)
    if border.any():
        _border_quads(valid, border, position, U, V, half, extra, tris, cancel)
    tips = (nvalid == 1) | diagonal
    if tips.any():
        _border_tips(valid, tips, position, U, V, half, extra, tris, cancel)
    if not tris:
        return np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(tris, axis=0).astype(np.int32)


def _quad_corners(
    i: np.ndarray, j: np.ndarray, U: np.ndarray, V: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid index, ``u`` and ``v`` of the corners of each quad, ``(m, 4)``
    each, counterclockwise in the parameter plane."""
    ci = np.stack([i, i + 1, i + 1, i], axis=1)
    cj = np.stack([j, j, j + 1, j + 1], axis=1)
    return ci * U.shape[1] + cj, U[ci, cj], V[ci, cj]


def _quad_spread(verts: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    a = verts[i, j]
    b = verts[i + 1, j]
    c = verts[i + 1, j + 1]
    d = verts[i, j + 1]
    return np.maximum.reduce([
        np.linalg.norm(a - c, axis=-1), np.linalg.norm(b - d, axis=-1),
        np.linalg.norm(a - b, axis=-1), np.linalg.norm(b - c, axis=-1),
        np.linalg.norm(c - d, axis=-1), np.linalg.norm(d - a, axis=-1),
    ])


def _four_corner_quads(
    verts: np.ndarray, four: np.ndarray, position: F,
    U: np.ndarray, V: np.ndarray, half: np.ndarray, extra: _Extra,
    tris: list[np.ndarray], cancel: Callable[[], bool] | None,
) -> None:
    if not four.any():
        return
    i, j = np.nonzero(four)
    uc = 0.25 * (U[i, j] + U[i + 1, j] + U[i + 1, j + 1] + U[i, j + 1])
    vc = 0.25 * (V[i, j] + V[i + 1, j] + V[i + 1, j + 1] + V[i, j + 1])
    with np.errstate(all="ignore"):
        xc, yc, zc = position(uc, vc)
    xc = np.broadcast_to(np.asarray(xc, dtype=np.float64), uc.shape)
    yc = np.broadcast_to(np.asarray(yc, dtype=np.float64), uc.shape)
    zc = np.broadcast_to(np.asarray(zc, dtype=np.float64), uc.shape)
    corners = np.stack([verts[i, j], verts[i + 1, j], verts[i + 1, j + 1],
                        verts[i, j + 1]], axis=1)  # (K, 4, 3)
    centers = np.stack([xc, yc, zc], axis=1)  # (K, 3)
    ok = np.isfinite(centers).all(axis=1)
    spread = np.maximum(_quad_spread(verts, i, j), 1e-300)
    dev = np.full(i.shape, np.inf)
    dev[ok] = np.linalg.norm(centers[ok] - corners[ok].mean(axis=1), axis=1) / spread[ok]
    plain = ok & (dev <= FLAT_DEV)
    fan = ok & (dev > FLAT_DEV) & (dev <= JUMP_DEV)
    if plain.any():
        nv = U.shape[1]
        pi, pj = i[plain], j[plain]
        a = pi * nv + pj
        b = (pi + 1) * nv + pj
        c = (pi + 1) * nv + pj + 1
        d = pi * nv + pj + 1
        tris.append(np.stack([np.stack([a, b, c], axis=1),
                              np.stack([a, c, d], axis=1)], axis=1).reshape(-1, 3))
    fan_sel = np.flatnonzero(fan)
    if fan_sel.size > MAX_SPECIAL_QUADS:
        fan_sel = fan_sel[:MAX_SPECIAL_QUADS]
    if fan_sel.size:
        if cancel is not None and cancel():
            raise SurfaceCancelled()
        _fans(i[fan_sel], j[fan_sel], position, U, V, half, extra, tris)


def _fans(
    i: np.ndarray, j: np.ndarray, position: F, U: np.ndarray, V: np.ndarray,
    half: np.ndarray, extra: _Extra, tris: list[np.ndarray],
) -> None:
    """Four triangles around each quad center; the edges stay whole."""
    ids, u4, v4 = _quad_corners(i, j, U, V)
    du = 0.5 * np.abs(u4[:, 1] - u4[:, 0])
    dv = 0.5 * np.abs(v4[:, 3] - v4[:, 0])
    u, v = u4.mean(axis=1), v4.mean(axis=1)
    pts = _points(position, u, v)
    ok = np.isfinite(pts).all(axis=1)
    center = extra.add(pts, _normals_at(position, pts, u, v, du, dv, half), u, v)
    for k in range(4):
        tris.append(np.stack([center, ids[:, k], ids[:, (k + 1) % 4]], axis=1)[ok])


def _border_points(
    position: F, u4: np.ndarray, v4: np.ndarray, good: np.ndarray,
    nan: np.ndarray, half: np.ndarray, extra: _Extra,
    cancel: Callable[[], bool] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Border vertex on the edge ``good -> nan`` (corner numbers) of each
    quad: its index and whether it is defined."""
    if cancel is not None and cancel():
        raise SurfaceCancelled()
    rows = np.arange(good.size)
    u, v = _bisect_params(
        position, u4[rows, good], v4[rows, good], u4[rows, nan], v4[rows, nan]
    )
    pts = _points(position, u, v)
    # Thousandth of a cell: small, but meaningful at any zoom.
    du = 1e-3 * np.abs(u4[:, 1] - u4[:, 0])
    dv = 1e-3 * np.abs(v4[:, 3] - v4[:, 0])
    norms = _normals_at(position, pts, u, v, du, dv, half)
    return extra.add(pts, norms, u, v), np.isfinite(pts).all(axis=1)


def _border_quads(
    valid: np.ndarray, border: np.ndarray, position: F,
    U: np.ndarray, V: np.ndarray, half: np.ndarray, extra: _Extra,
    tris: list[np.ndarray], cancel: Callable[[], bool] | None,
) -> None:
    """Quads crossed by the domain border: the invalid corners are replaced
    by points bisected along the edges that lead to them.

    One invalid corner gives the pentagon ``q0, q1, q2, Q, P`` (``P`` on
    ``q0 -> nan``, ``Q`` on ``q2 -> nan``); two adjacent ones, ``ka`` and
    ``kb`` counterclockwise, give the quad ``q1, q0, P, Q`` (``P`` on
    ``q0 -> ka``, ``Q`` on ``q1 -> kb``).
    """
    i, j = np.nonzero(border)
    i, j = i[:MAX_SPECIAL_QUADS], j[:MAX_SPECIAL_QUADS]
    ids, u4, v4 = _quad_corners(i, j, U, V)
    bad = ~valid.reshape(-1)[ids]
    single = bad.sum(axis=1) == 1
    rows = np.arange(i.size)
    # First invalid corner, counterclockwise, and the one after it.
    first = np.where(
        single, np.argmax(bad, axis=1), np.argmax(bad & np.roll(bad, -1, axis=1), axis=1)
    )
    last = np.where(single, first, (first + 1) % 4)
    before, after = (first - 1) % 4, (last + 1) % 4
    after_id, after_ok = _border_points(
        position, u4, v4, after, last, half, extra, cancel
    )
    before_id, before_ok = _border_points(
        position, u4, v4, before, first, half, extra, cancel
    )
    ok = after_ok & before_ok
    a, b = ids[rows, after], ids[rows, before]
    middle = ids[rows, (first + 2) % 4]  # the corner opposite to a single one
    # The polygon is ``after, (middle), before, before_id, after_id``.
    tris.append(np.stack([a, middle, b], axis=1)[single])
    tris.append(np.stack([a, b, before_id], axis=1)[ok])
    tris.append(np.stack([a, before_id, after_id], axis=1)[ok])


def _border_tips(
    valid: np.ndarray, tips: np.ndarray, position: F,
    U: np.ndarray, V: np.ndarray, half: np.ndarray, extra: _Extra,
    tris: list[np.ndarray], cancel: Callable[[], bool] | None,
) -> None:
    """Quads whose valid corners have two invalid neighbours (a single
    valid corner, or two opposite ones): one triangle per valid corner,
    closed by the border points of its two edges."""
    i, j = np.nonzero(tips)
    i, j = i[:MAX_SPECIAL_QUADS], j[:MAX_SPECIAL_QUADS]
    ids, u4, v4 = _quad_corners(i, j, U, V)
    quad, k = np.nonzero(valid.reshape(-1)[ids])
    ids, u4, v4 = ids[quad], u4[quad], v4[quad]
    next_id, next_ok = _border_points(
        position, u4, v4, k, (k + 1) % 4, half, extra, cancel
    )
    prev_id, prev_ok = _border_points(
        position, u4, v4, k, (k - 1) % 4, half, extra, cancel
    )
    corner = ids[np.arange(k.size), k]
    tris.append(np.stack([corner, next_id, prev_id], axis=1)[next_ok & prev_ok])


def _bisect_params(
    position: F, ua: np.ndarray, va: np.ndarray, ub: np.ndarray, vb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Last valid parameters on each segment ``a`` (valid) -> ``b``."""
    lo, hi = np.zeros(ua.shape), np.ones(ua.shape)
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        pts = _points(position, ua + (ub - ua) * mid, va + (vb - va) * mid)
        ok = np.isfinite(pts).all(axis=1)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return ua + (ub - ua) * lo, va + (vb - va) * lo


# -- adaptive 3D curves -------------------------------------------------------------


def sample_curve3d(
    position: F,
    t_lo: float,
    t_hi: float,
    project: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    samples: int = 512,
    tol_px: float = CURVE_TOL_PX,
    levels: int = CURVE_LEVELS,
    cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segments of a space curve refined against the *projected* picture.

    ``position(t)`` returns a ``(3, n)`` float64 array; ``project`` maps
    ``(n, 3)`` world points to ``(n, 2)`` physical pixels and a boolean
    visibility flag.  Intervals whose visible endpoints are more than
    ``tol_px`` pixels apart get their midpoint inserted, up to
    ``CURVE_MAX_POINTS`` samples and ``levels`` rounds.  Returns
    ``(segs, groups)``: ``(m, 2, 3)`` world segments and an ``int32``
    component index per segment (a new component starts at every break).
    """
    ts = np.linspace(t_lo, t_hi, samples, dtype=np.float64)
    for _level in range(levels):
        pts = np.asarray(position(ts), dtype=np.float64)
        finite = np.isfinite(pts).all(axis=0)
        px, vis = project(pts.T)
        d = np.linalg.norm(px[1:] - px[:-1], axis=1)
        both = finite[1:] & finite[:-1] & vis[1:] & vis[:-1]
        split = both & (d > tol_px)
        if not split.any():
            break
        mids = 0.5 * (ts[:-1] + ts[1:])[split]
        ts = np.unique(np.concatenate([ts, mids]))
        if ts.size > CURVE_MAX_POINTS:
            break
        if cancel is not None and cancel():
            raise SurfaceCancelled()
    pts = np.asarray(position(ts), dtype=np.float64)
    finite = np.isfinite(pts).all(axis=0)
    pairs = np.stack([pts[:, :-1], pts[:, 1:]], axis=2)  # (3, n-1, 2)
    keep = finite[:-1] & finite[1:]
    if not keep.any():
        return np.zeros((0, 2, 3), np.float64), np.zeros(0, np.int32)
    segs = np.ascontiguousarray(pairs.transpose(1, 2, 0)[keep])  # (m, 2, 3)
    kept_idx = np.flatnonzero(keep)
    starts = np.ones(kept_idx.size, dtype=np.int64)
    starts[1:] = np.diff(kept_idx) > 1
    groups = np.cumsum(starts, dtype=np.int32) - 1  # one per kept segment
    return segs, groups
