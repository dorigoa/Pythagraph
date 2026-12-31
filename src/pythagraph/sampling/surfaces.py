"""Triangular meshes for 3D surfaces and adaptive sampling of 3D curves.

Pure NumPy (no Qt, no GPU, no ``core``): the caller passes a *position*
callback ``position(u, v)`` returning ``(X, Y, Z)`` float64 arrays, plus
the box center and half-extents.  Normals come from central differences
in *normalized* space, so axes with very different world scales still
light up correctly.

Quad handling:

* four valid corners: the quad center is evaluated once (vectorized).
  A small deviation from the corner mean keeps two triangles; a larger
  one (a fold or cliff that *does* smooth out) keeps an eight-triangle
  center fan through the edge midpoints; a deviation that does not
  shrink marks a branch jump and the quad is discarded;
* three valid corners or two adjacent valid corners: ten bisections
  along the parameter edges running into the invalid corner place a
  vertex as close to the domain border as possible, so surfaces like
  ``sqrt(4 - x^2 - y^2)`` reach the edge of their domain;
* anything else is skipped.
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
# Safety cap on fan/border quads handled one by one in Python.
MAX_SPECIAL_QUADS = 20_000
# Adaptive curve: split intervals whose projected endpoints are farther.
CURVE_TOL_PX = 2.0
CURVE_LEVELS = 6
CURVE_MAX_POINTS = 400_000


class SurfaceCancelled(SamplingCancelled):
    """Raised when the worker must drop the current mesh (the worker
    treats it like the 2D :class:`SamplingCancelled`: job dropped, no error)."""


Extra = list[tuple[np.ndarray, np.ndarray, np.ndarray]]  # (world, normal, param)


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

    def pos1(u: float, v: float) -> np.ndarray:
        with np.errstate(all="ignore"):
            x, y, z = position(np.array([[u]]), np.array([[v]]))
        return np.array([np.asarray(x).ravel()[0], np.asarray(y).ravel()[0],
                         np.asarray(z).ravel()[0]], dtype=np.float64)

    idx, extra = _triangles(verts, valid, U, V, pos1, position, nu, nv, cancel)
    grid_verts = verts.reshape(-1, 3)
    grid_norms = norms.reshape(-1, 3)
    grid_params = params.reshape(-1, 2)
    if extra:
        ex = np.asarray(extra)
        grid_verts = np.concatenate([grid_verts, ex[:, 0]])
        grid_norms = np.concatenate([grid_norms, ex[:, 1]])
        grid_params = np.concatenate([grid_params, ex[:, 2]])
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


def _normal_at(pos1: F, u: float, v: float, du: float, dv: float) -> np.ndarray:
    """Unit normal at a single refined point, from small differences."""
    base = pos1(u, v)
    if not np.isfinite(base).all():
        return np.zeros(3)

    def axis_step(d: float, along_u: bool) -> np.ndarray | None:
        pp = pos1(u + d, v) if along_u else pos1(u, v + d)
        pm = pos1(u - d, v) if along_u else pos1(u, v - d)
        fp = np.isfinite(pp).all()
        fm = np.isfinite(pm).all()
        if fp and fm:
            return (pp - pm) / (2.0 * d)
        if fp:
            return (pp - base) / d
        if fm:
            return (base - pm) / d
        return None

    pu, pv = axis_step(du, True), axis_step(dv, False)
    if pu is None or pv is None:
        return np.zeros(3)
    # Positive per-axis step scalings do not change the cross direction.
    n = np.cross(pu, pv)
    norm = float(np.linalg.norm(n))
    return n / norm if norm > 1e-300 else np.zeros(3)


# -- triangle construction ---------------------------------------------------------


def _triangles(
    verts: np.ndarray, valid: np.ndarray, U: np.ndarray, V: np.ndarray,
    pos1: F, position: F, nu: int, nv: int, cancel: Callable[[], bool] | None,
) -> tuple[np.ndarray, Extra]:
    """Indices into the flattened grid, plus appended extra vertices.

    An extra vertex is ``(world, normal, param)``; its index is
    ``nu * nv + order_of_apparition``.
    """
    base = nu * nv
    extra: Extra = []
    c00 = valid[:-1, :-1]
    c10 = valid[1:, :-1]
    c11 = valid[1:, 1:]
    c01 = valid[:-1, 1:]
    nvalid = c00.astype(np.int8) + c10 + c11 + c01
    tris: list[np.ndarray] = []
    _four_corner_quads(verts, nvalid == 4, pos1, position, U, V, nv, base,
                       extra, tris, cancel)
    two = nvalid == 2
    diagonal = two & ((c00 & c11) | (c10 & c01))
    border = (nvalid == 3) | (two & ~diagonal)
    if border.any():
        _border_quads(verts, U, V, c00, c10, c11, c01, border, pos1, nv,
                      base, extra, tris, cancel)
    if tris:
        idx = np.concatenate(tris, axis=0).astype(np.int32)
    else:
        idx = np.zeros((0, 3), dtype=np.int32)
    return idx, extra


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
    verts: np.ndarray, four: np.ndarray, pos1: F, position: F,
    U: np.ndarray, V: np.ndarray, nv: int, base: int, extra: Extra,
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
    for n, k in enumerate(fan_sel):
        if cancel is not None and (n & 63) == 0 and cancel():
            raise SurfaceCancelled()
        ii, jj = int(i[k]), int(j[k])
        ids = [ii * nv + jj, (ii + 1) * nv + jj, (ii + 1) * nv + jj + 1, ii * nv + jj + 1]
        _emit_fan(ii, jj, ids, U, V, pos1, nv, base, extra, tris)


def _emit_fan(
    i: int, j: int, ids: list[int], U: np.ndarray,
    V: np.ndarray, pos1: F, nv: int, base: int, extra: Extra,
    tris: list[np.ndarray],
) -> None:
    """Eight triangles around the quad center, through the edge midpoints."""
    um = 0.25 * (U[i, j] + U[i + 1, j] + U[i + 1, j + 1] + U[i, j + 1])
    vm = 0.25 * (V[i, j] + V[i + 1, j] + V[i + 1, j + 1] + V[i, j + 1])
    du = abs(U[i + 1, j] - U[i, j]) * 0.5 or 1e-9
    dv = abs(V[i, j + 1] - V[i, j]) * 0.5 or 1e-9
    mid_params = [
        (0.5 * (U[i, j] + U[i + 1, j]), V[i, j]),
        (U[i + 1, j], 0.5 * (V[i + 1, j] + V[i + 1, j + 1])),
        (0.5 * (U[i + 1, j + 1] + U[i, j + 1]), V[i + 1, j + 1]),
        (U[i, j], 0.5 * (V[i, j] + V[i, j + 1])),
    ]
    mids: list[int] = []
    for (uu, vv) in mid_params:
        pid = _add_point((uu, vv), pos1, base, extra, du, dv)
        if pid is None:
            return  # a midpoint is undefined: keep the whole quad out
        mids.append(pid)
    c_id = _add_point((um, vm), pos1, base, extra, du, dv)
    if c_id is None:
        return
    t = []
    for k in range(4):
        nxt = ids[(k + 1) % 4]
        t.append([c_id, mids[k], nxt])
        t.append([c_id, nxt, mids[(k + 1) % 4]])
    tris.append(np.asarray(t, dtype=np.int64))


def _border_quads(
    verts: np.ndarray, U: np.ndarray, V: np.ndarray, c00: np.ndarray,
    c10: np.ndarray, c11: np.ndarray, c01: np.ndarray, border: np.ndarray,
    pos1: F, nv: int, base: int, extra: Extra, tris: list[np.ndarray],
    cancel: Callable[[], bool] | None,
) -> None:
    ij = np.argwhere(border)
    if ij.shape[0] > MAX_SPECIAL_QUADS:
        ij = ij[:MAX_SPECIAL_QUADS]
    ok_stack = np.stack([c00, c10, c11, c01], axis=0)  # (4, nu-1, nv-1)
    for n, (i, j) in enumerate(ij):
        if cancel is not None and (n & 255) == 0 and cancel():
            raise SurfaceCancelled()
        i, j = int(i), int(j)
        corners = [verts[i, j], verts[i + 1, j], verts[i + 1, j + 1], verts[i, j + 1]]
        ids = [i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1]
        params = [(float(U[i, j]), float(V[i, j])), (float(U[i + 1, j]), float(V[i + 1, j])),
                  (float(U[i + 1, j + 1]), float(V[i + 1, j + 1])), (float(U[i, j + 1]), float(V[i, j + 1]))]
        bad = [k for k in range(4) if not ok_stack[k, i, j]]
        if len(bad) == 1:
            _three_corner_fill(ids, params, bad[0], pos1, base, extra, tris)
        elif len(bad) == 2:
            if (bad[1] - bad[0]) % 4 != 1:
                bad = [bad[1], bad[0]]
            _two_corner_fill(ids, params, bad, pos1, base, extra, tris)


def _add_point(
    param: tuple[float, float], pos1: F, base: int, extra: Extra,
    du: float = 0.0, dv: float = 0.0,
) -> int | None:
    u, v = param
    p = pos1(u, v)
    if not np.isfinite(p).all():
        return None
    nrm = _normal_at(pos1, u, v, du or 1e-6, dv or 1e-6)
    extra.append((p, nrm, np.array([u, v], dtype=np.float64)))
    return base + len(extra) - 1


def _bisect_param(pa: tuple[float, float], pb: tuple[float, float], pos1: F
                  ) -> tuple[float, float]:
    """Parameter of the last valid point on the segment pa (valid) -> pb."""
    lo, hi = 0.0, 1.0
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        u = pa[0] + (pb[0] - pa[0]) * mid
        v = pa[1] + (pb[1] - pa[1]) * mid
        if np.isfinite(pos1(u, v)).all():
            lo = mid
        else:
            hi = mid
    return (pa[0] + (pb[0] - pa[0]) * lo, pa[1] + (pb[1] - pa[1]) * lo)


def _three_corner_fill(
    ids: list[int], params: list[tuple[float, float]], k_nan: int, pos1: F,
    base: int, extra: Extra, tris: list[np.ndarray],
) -> None:
    """Pentagon ``q0,q1,q2,Q,P`` replacing the invalid corner ``q3``.

    ``q0,q1,q2`` are the valid corners in counterclockwise order; ``P``
    bisects the edge ``q0 -> nan`` and ``Q`` the edge ``q2 -> nan``.
    """
    order = [(k_nan + 1) % 4, (k_nan + 2) % 4, (k_nan + 3) % 4]
    i0, i1, i2 = (ids[k] for k in order)
    p0, p2 = params[order[0]], params[order[2]]
    pn = params[k_nan]
    tri = [[i0, i1, i2]]
    qp = _add_point(_bisect_param(p2, pn, pos1), pos1, base, extra)
    pp = _add_point(_bisect_param(p0, pn, pos1), pos1, base, extra)
    if qp is not None and pp is not None:
        tri.append([i0, i2, qp])
        tri.append([i0, qp, pp])
    elif qp is not None:
        tri.append([i0, i2, qp])
    elif pp is not None:
        tri.append([i0, pp, i2])
    tris.append(np.asarray(tri, dtype=np.int64))


def _two_corner_fill(
    ids: list[int], params: list[tuple[float, float]], bad: list[int], pos1: F,
    base: int, extra: Extra, tris: list[np.ndarray],
) -> None:
    """Quad ``q0,q1,Q,P`` stretching the valid edge to the domain border.

    ``bad = [ka, kb]`` with ``kb`` counterclockwise after ``ka``; the
    valid corners are ``q0 = ka - 1`` and ``q1 = kb + 1``; ``Q`` bisects
    ``q1 -> kb`` and ``P`` bisects ``q0 -> ka``.
    """
    ka, kb = bad
    q0, q1 = (ka - 1) % 4, (kb + 1) % 4
    pn = _add_point(_bisect_param(params[q0], params[ka], pos1), pos1, base, extra)
    qn = _add_point(_bisect_param(params[q1], params[kb], pos1), pos1, base, extra)
    if pn is None or qn is None:
        return
    tris.append(np.asarray([[ids[q0], ids[q1], pn], [ids[q1], qn, pn]], dtype=np.int64))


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
        mids = (ts[:-1] + ts[1:])[split]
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
    groups = np.cumsum(starts, dtype=np.int32)[keep] - 1
    return segs, groups
