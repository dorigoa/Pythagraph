"""Implicit curves ``F(x, y) = 0`` by marching squares with refinement.

A dense lattice of corner values (initial cells of ``CELL_PX0`` physical
pixels, anchored to integer multiples of the step and widened by one cell
of margin) is refined level by level: cells where ``F`` changes sign,
mixes defined corners with ``NaN`` ones, or is "near zero" (the smallest
``|F|`` on the corners is below the variation of ``F`` across the cell)
are split in four, and only the new edge midpoints and centers are
evaluated.  One cell of dilation around the selected band keeps the
neighbourhood of the curve at a uniform size, so segments do not crack
where two resolutions meet.

The final cells run marching squares through a 16-case lookup table; the
two ambiguous cases use the sign of ``F`` at the cell center.  Edge
crossings are placed by linear interpolation plus ``FALSI_STEPS - 1``
regula falsi steps, then tested for false zeros: when ``|F|`` at the
found point is larger than the smallest ``|F|`` of the two edge endpoints
the crossing sits on a pole (``1 / x = y`` flips sign across ``x = 0``)
and is dropped.

Level sets without a sign change (``(x - y)^2 = 0``, ``x^2 + y^2 = 0``)
are found by ``GN_STEPS`` Gauss-Newton steps from the centers of the
near-zero cells; accepted points in touching cells are joined into
segments and isolated ones returned as dots.

Segments are returned in path order (``chains.py``), one group per path,
so dashes and exported paths follow the curve.  A corner where ``F`` is
exactly zero counts as negative when both signs exist around it: a curve
running through the lattice points (``x - y = 0``) stays whole.

Everything is vectorized (no Python loop over cells) and vertex identity
is decided by integer lattice keys, never by float comparison.  Cell and
grid caps make extreme views fall back to larger cells instead of
stalling.  Status strings: ``"ok"``, ``"identity"`` (``F`` is zero
everywhere) and ``"undefined"`` (``F`` is never defined).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from .adaptive import SamplingCancelled
from .chains import chain_segments

CELL_PX0 = 8.0  # side of the initial grid cells, physical pixels
FINAL_CELL_PX = 1.0  # target side at rest
DRAG_CELL_PX = 2.0  # target side while sliding or panning
MAX_FINAL_CELLS = 400_000
MAX_GRID_POINTS = 12_000_000  # dense float64 grid cap
FALSI_STEPS = 4  # linear interpolation + 3 regula falsi steps
GN_STEPS = 12  # Gauss-Newton steps for degenerate cells (a double root
               # like (x-y)^2 only halves the distance each step)
GN_TOL_REL = 1e-9  # accepted |F| relative to the scale of F
# Crossing accepted when |F| is below this fraction of its jump on the edge,
# even if an endpoint is closer to zero (rounding noise on a corner that
# lies on the curve); at a pole |F| is never that small.
CROSSING_TOL_REL = 1e-9
ZERO_LENGTH_REL = 1e-9  # segments shorter than this part of a cell are dropped

CancelCheck = Callable[[], bool]
Ffun = Callable[[np.ndarray, np.ndarray], np.ndarray]

# Corner bits: c0 bottom-left, c1 bottom-right, c2 top-right, c3 top-left.
# Edge ids: e0 bottom (c0-c1), e1 right (c1-c2), e2 top (c2-c3),
# e3 left (c3-c0).  Each case lists up to two edge pairs.
_TABLE = np.array(
    [
        [[-1, -1], [-1, -1]],  # 0
        [[0, 3], [-1, -1]],  # 1   c0 positive
        [[0, 1], [-1, -1]],  # 2   c1
        [[1, 3], [-1, -1]],  # 3   c0 c1
        [[1, 2], [-1, -1]],  # 4   c2
        [[0, 0], [0, 0]],  # 5   c0 c2  ambiguous, resolved by the center
        [[0, 2], [-1, -1]],  # 6   c1 c2
        [[2, 3], [-1, -1]],  # 7   only c3 negative
        [[2, 3], [-1, -1]],  # 8   c3
        [[0, 2], [-1, -1]],  # 9   c0 c3
        [[0, 0], [0, 0]],  # 10  c1 c3  ambiguous, resolved by the center
        [[1, 2], [-1, -1]],  # 11  only c2 negative
        [[1, 3], [-1, -1]],  # 12  c2 c3
        [[0, 1], [-1, -1]],  # 13  only c1 negative
        [[0, 3], [-1, -1]],  # 14  only c0 negative
        [[-1, -1], [-1, -1]],  # 15
    ],
    dtype=np.int64,
)
# Ambiguous cases: center on the side of the positive corners or not.
_CASE5_SAME = np.array([[0, 3], [1, 2]])
_CASE5_DIFF = np.array([[0, 1], [2, 3]])
_CASE10_SAME = np.array([[0, 1], [2, 3]])
_CASE10_DIFF = np.array([[0, 3], [1, 2]])


def sample_implicit(
    F: Ffun,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    sx: float,
    sy: float,
    *,
    target_px: float = FINAL_CELL_PX,
    cancel: CancelCheck | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Segments and dots of ``F(x, y) = 0`` inside the view.

    ``F(xs, ys)`` evaluates the difference left minus right on float64
    arrays of any shape and returns one float64 value per point (``NaN``
    = undefined).  Returns ``(segs, groups, points, status)`` where
    ``segs`` is ``(n, 2, 2)`` world float64, ``groups`` holds contiguous
    runs (int32) and ``points`` are isolated degenerate solutions.
    """
    with np.errstate(all="ignore"):
        return _sample(F, xmin, ymin, xmax, ymax, sx, sy, target_px, cancel)


def _empty() -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    return (
        np.zeros((0, 2, 2)),
        np.zeros(0, np.int32),
        np.zeros((0, 2)),
        "ok",
    )


def _clean(v: np.ndarray) -> np.ndarray:
    """Infinities are undefined while drawing: turn them into NaN."""
    return np.where(np.isinf(v), np.nan, v)


def _evaluate(F: Ffun, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return _clean(np.asarray(F(xs, ys), dtype=np.float64))


def _sample(
    F: Ffun,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    sx: float,
    sy: float,
    target_px: float,
    cancel: CancelCheck | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    step_x = CELL_PX0 * sx
    step_y = CELL_PX0 * sy
    k0x = int(np.floor(xmin / step_x)) - 1
    k1x = int(np.ceil(xmax / step_x)) + 1
    k0y = int(np.floor(ymin / step_y)) - 1
    k1y = int(np.ceil(ymax / step_y)) + 1
    anchor_x = k0x * step_x
    anchor_y = k0y * step_y
    xs = np.broadcast_to(
        anchor_x + np.arange(k1x - k0x + 1, dtype=np.float64)[:, None] * step_x,
        (k1x - k0x + 1, k1y - k0y + 1),
    )
    ys = np.broadcast_to(
        anchor_y + np.arange(k1y - k0y + 1, dtype=np.float64)[None, :] * step_y,
        (k1x - k0x + 1, k1y - k0y + 1),
    )
    V = _evaluate(F, xs, ys)

    fin = np.isfinite(V)
    if not fin.any():
        return (*_empty()[:3], "undefined")
    if bool(fin.all()) and bool(np.all(V == 0.0)):
        return (*_empty()[:3], "identity")
    abs_fin = np.abs(V[fin])
    scale = float(np.median(abs_fin)) if abs_fin.size else 1.0
    tol = GN_TOL_REL * max(scale, 1e-30)

    cell_px = CELL_PX0
    sel, sign, mixed, near = _select(V)
    while int(sel.sum()) > 0:
        if cancel is not None and cancel():
            raise SamplingCancelled
        count = int(sel.sum())
        nx, ny = V.shape
        stop = (
            cell_px <= target_px
            or 4 * count > MAX_FINAL_CELLS
            or (2 * nx - 1) * (2 * ny - 1) > MAX_GRID_POINTS
        )
        if stop:
            break
        V = _refine(F, V, sel, anchor_x, anchor_y, step_x / 2.0, step_y / 2.0)
        step_x /= 2.0
        step_y /= 2.0
        cell_px /= 2.0
        sel, sign, mixed, near = _select(V)
    if int(sel.sum()) == 0:
        return _empty()
    return _extract(
        F, V, sel, sign, mixed, near, anchor_x, anchor_y, cell_px, sx, sy, tol
    )


def _grow(cells: np.ndarray) -> np.ndarray:
    """Cells plus their eight neighbours."""
    pad = np.pad(cells, 1)
    return (
        pad[:-2, :-2] | pad[1:-1, :-2] | pad[2:, :-2]
        | pad[:-2, 1:-1] | pad[1:-1, 1:-1] | pad[2:, 1:-1]
        | pad[:-2, 2:] | pad[1:-1, 2:] | pad[2:, 2:]
    )


def _any_corner(corners: np.ndarray) -> np.ndarray:
    """Cells with at least one true corner."""
    return corners[:-1, :-1] | corners[1:, :-1] | corners[1:, 1:] | corners[:-1, 1:]


def _edge_keys(
    i: np.ndarray, j: np.ndarray, edges: np.ndarray, ny: int
) -> np.ndarray:
    """Integer identity of the lattice edges ``edges`` (``(n, 2)`` ids 0-3)
    of the cells ``(i, j)``; the two cells sharing an edge agree on it."""
    col = i[:, None] + (edges == 1)
    row = j[:, None] + (edges == 2)
    return 2 * (col.astype(np.int64) * ny + row) + (edges & 1)


def _select(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(dilated cells, sign change, mixed, near zero)`` over cells."""
    c = np.stack([V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]], axis=0)
    fin = np.isfinite(c)
    with np.errstate(all="ignore"):
        v_min = np.where(fin, c, np.inf).min(axis=0)
        v_max = np.where(fin, c, -np.inf).max(axis=0)
        min_abs = np.abs(np.where(fin, c, np.inf)).min(axis=0)
    spread = v_max - v_min
    count_fin = fin.sum(axis=0)
    sign = (v_min < 0.0) & (v_max > 0.0)
    mixed = (count_fin >= 1) & (count_fin <= 3)
    near = min_abs < spread
    sel = sign | mixed | near
    pad = np.pad(sel, 1)
    dil = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    return dil, sign, mixed, near


def _refine(
    F: Ffun,
    V: np.ndarray,
    sel: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    step_x: float,
    step_y: float,
) -> np.ndarray:
    """Split selected cells in four; evaluate only the new lattice points."""
    nx, ny = V.shape
    Vn = np.full((2 * nx - 1, 2 * ny - 1), np.nan)
    Vn[::2, ::2] = V
    i, j = np.nonzero(sel)
    if i.size == 0:
        return Vn
    ny_new = 2 * ny - 1
    ax = 2 * i
    ay = 2 * j
    xs = np.concatenate([ax + 1, ax + 1, ax, ax + 2, ax + 1])  # lattice indices
    ys = np.concatenate([ay, ay + 2, ay + 1, ay + 1, ay + 1])
    keys = xs.astype(np.int64) * ny_new + ys.astype(np.int64)
    unique = np.unique(keys)  # dedup shared corners and edges by integer key
    ux = unique // ny_new
    uy = unique % ny_new
    Vn[ux, uy] = _evaluate(
        F, anchor_x + ux * step_x, anchor_y + uy * step_y
    )
    return Vn


def _extract(
    F: Ffun,
    V: np.ndarray,
    sel: np.ndarray,
    sign: np.ndarray,
    mixed: np.ndarray,
    near: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    cell_px: float,
    sx: float,
    sy: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    step_x = cell_px * sx
    step_y = cell_px * sy
    i, j = np.nonzero(sel)
    m = i.size
    if m == 0:
        return _empty()
    X = anchor_x + i * step_x  # world position of corner c0 per cell
    Y = anchor_y + j * step_y
    v00 = V[i, j]
    v10 = V[i + 1, j]
    v11 = V[i + 1, j + 1]
    v01 = V[i, j + 1]
    vc = _evaluate(F, X + 0.5 * step_x, Y + 0.5 * step_y)

    # Zero corners are crossings only where F really takes both signs
    # nearby; a double root ((x - y)^2) is left to the degenerate search.
    both_signs = _grow(_any_corner(V < 0.0)) & _grow(_any_corner(V > 0.0))
    segs, cell_idx, edges, used = _marching(
        F, v00, v10, v11, v01, vc, X, Y, step_x, step_y, both_signs[i, j]
    )
    crossed = np.zeros(sel.shape, dtype=bool)
    crossed[sel] = used
    groups = np.zeros(0, dtype=np.int32)
    if segs.shape[0]:
        order, flip, groups = chain_segments(
            _edge_keys(i[cell_idx], j[cell_idx], edges, V.shape[1])
        )
        segs = segs[order]
        segs[flip] = segs[flip][:, ::-1]
        # A curve through a corner leaves points there, useful only to
        # link the path.
        size = np.abs(segs[:, 1] - segs[:, 0])
        long = (size[:, 0] > ZERO_LENGTH_REL * step_x) | (
            size[:, 1] > ZERO_LENGTH_REL * step_y
        )
        segs, groups = segs[long], groups[long]

    # Degenerate search only where no sign-change cell touches: near-zero
    # cells on the edge of the marching-squares band would add stray dots
    # along an already-drawn curve.
    sgm = _grow(sign | mixed | crossed)
    d_segs, d_groups, dots = _degenerate(
        F, near & ~sgm, anchor_x, anchor_y, step_x, step_y, tol
    )
    if d_segs.shape[0]:
        offset = int(groups.max()) + 1 if groups.size else 0
        segs = np.concatenate([segs, d_segs])
        groups = np.concatenate([groups, d_groups + offset])
    if segs.shape[0] == 0 and dots.shape[0] == 0:
        return _empty()
    return segs, groups.astype(np.int32), dots, "ok"


def _refine_crossing(
    F: Ffun,
    p0: np.ndarray,
    p1: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    zero_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For edges with a sign change: refined point and keep mask (poles
    rejected).  ``zero_ok`` marks the edges where an endpoint exactly on
    the curve counts as negative.  Returns ``(positions, indices, keep)``
    with ``keep`` over ``indices``."""
    with np.errstate(all="ignore"):
        nonzero = (f0 != 0.0) & (f1 != 0.0)
        valid = (
            np.isfinite(f0) & np.isfinite(f1)
            & ((f0 > 0.0) != (f1 > 0.0)) & (nonzero | zero_ok)
        )
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            return np.zeros((0, 2)), idx, np.zeros(0, dtype=bool)
        a0, a1 = p0[idx], p1[idx]
        fa, fb = f0[idx], f1[idx]
        mag_min = np.minimum(np.abs(f0[idx]), np.abs(f1[idx]))
        ta = np.zeros(idx.shape)
        tb = np.ones(idx.shape)
        p = a0.copy()
        fv = fa.copy()
        for _ in range(FALSI_STEPS):
            t = np.where(fa != fb, ta + (tb - ta) * fa / (fa - fb), tb)
            t = np.clip(t, 0.0, 1.0)
            p = a0 + (a1 - a0) * t[:, None]
            fv = _evaluate(F, p[:, 0], p[:, 1])
            same = fv * fa > 0.0
            fa = np.where(same, fv, fa)
            ta = np.where(same, t, ta)
            fb = np.where(same, fb, fv)
            tb = np.where(same, tb, t)
        noise = CROSSING_TOL_REL * np.abs(f0[idx] - f1[idx])
        keep = np.isfinite(fv) & (np.abs(fv) <= np.maximum(mag_min, noise))
    return p, idx, keep


def _marching(
    F: Ffun,
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    vc: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    step_x: float,
    step_y: float,
    zero_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segments from the 16-case table.

    Returns ``(segs, cell index per segment, cell edges of its two ends,
    cells that produced one)``.
    """
    m = v00.size
    xs = (X, X + step_x, X + step_x, X)
    ys = (Y, Y, Y + step_y, Y + step_y)
    corners = (v00, v10, v11, v01)
    pos = np.zeros((4, m, 2))
    keep = np.zeros((4, m), dtype=bool)
    for e in range(4):
        n = (e + 1) % 4
        p0 = np.stack([xs[e], ys[e]], axis=1)
        p1 = np.stack([xs[n], ys[n]], axis=1)
        p, idx, k = _refine_crossing(
            F, p0, p1, corners[e], corners[n], zero_ok
        )
        if idx.size:
            pos[e, idx] = p
            keep[e, idx] = k

    with np.errstate(all="ignore"):
        bits = (
            (v00 > 0.0).astype(np.int64)
            + 2 * (v10 > 0.0)
            + 4 * (v11 > 0.0)
            + 8 * (v01 > 0.0)
        )
    table = _TABLE[bits]
    cb = vc > 0.0
    m5 = bits == 5
    m10 = bits == 10
    table = np.where(m5[:, None, None] & cb[:, None, None], _CASE5_SAME, table)
    table = np.where(m5[:, None, None] & ~cb[:, None, None], _CASE5_DIFF, table)
    table = np.where(m10[:, None, None] & cb[:, None, None], _CASE10_SAME, table)
    table = np.where(m10[:, None, None] & ~cb[:, None, None], _CASE10_DIFF, table)

    ea = np.maximum(table[:, :, 0], 0)
    eb = np.maximum(table[:, :, 1], 0)
    ar = np.arange(m)[:, None]
    pa = pos[ea, ar]  # (m, 2, 2) crossing positions of each pair end
    pb = pos[eb, ar]
    ka = keep[ea, ar]
    kb = keep[eb, ar]
    has = table[:, :, 0] >= 0
    valid = has & ka & kb & np.isfinite(pa).all(axis=2) & np.isfinite(pb).all(axis=2)

    segs = np.stack([pa, pb], axis=2).reshape(-1, 2, 2)  # (cells, pairs, 2, 2)
    valid_f = valid.reshape(-1)
    cell_idx = np.repeat(np.arange(m), 2)[valid_f]
    used = valid.any(axis=1)
    edges = np.stack([ea, eb], axis=2).reshape(-1, 2)[valid_f]
    return segs[valid_f], cell_idx, edges, used


def _shift(a: np.ndarray, di: int, dj: int) -> np.ndarray:
    """a translated by (di, dj) cells, zero (False) where it falls off."""
    out = np.zeros_like(a)
    n, m = a.shape
    r_dst = slice(max(di, 0), n + min(di, 0))
    r_src = slice(max(-di, 0), n + min(-di, 0))
    c_dst = slice(max(dj, 0), m + min(dj, 0))
    c_src = slice(max(-dj, 0), m + min(-dj, 0))
    out[r_dst, c_dst] = a[r_src, c_src]
    return out


def _degenerate(
    F: Ffun,
    gn: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    step_x: float,
    step_y: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton refinement of near-zero cells without a sign change.

    ``gn`` is the dense candidate cell mask.  Accepted points in touching
    cells become segments (one group per connected chain), isolated ones
    are returned as dots.
    """
    if not gn.any():
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32), np.zeros((0, 2))
    gi, gj = np.nonzero(gn)
    p = np.column_stack(
        [anchor_x + (gi + 0.5) * step_x, anchor_y + (gj + 0.5) * step_y]
    )
    origin = p.copy()
    with np.errstate(all="ignore"):
        for _ in range(GN_STEPS):
            f = _evaluate(F, p[:, 0], p[:, 1])
            gx = (
                _evaluate(F, p[:, 0] + step_x, p[:, 1])
                - _evaluate(F, p[:, 0] - step_x, p[:, 1])
            ) / (2.0 * step_x)
            gy = (
                _evaluate(F, p[:, 0], p[:, 1] + step_y)
                - _evaluate(F, p[:, 0], p[:, 1] - step_y)
            ) / (2.0 * step_y)
            den = gx * gx + gy * gy
            f = np.where(np.isfinite(f), f, 0.0)
            gx = np.where(np.isfinite(gx), gx, 0.0)
            gy = np.where(np.isfinite(gy), gy, 0.0)
            p = p - (f / np.where(den > 0.0, den, np.inf))[:, None] * np.stack(
                [gx, gy], axis=1
            )
        f = _evaluate(F, p[:, 0], p[:, 1])
    ok = (
        np.isfinite(f)
        & (np.abs(f) < tol)
        & (np.abs(p[:, 0] - origin[:, 0]) <= step_x)
        & (np.abs(p[:, 1] - origin[:, 1]) <= step_y)
    )
    if not ok.any():
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32), np.zeros((0, 2))
    gi, gj, p = gi[ok], gj[ok], p[ok]

    acc = np.zeros(gn.shape, dtype=bool)
    idx = np.full(gn.shape, -1, dtype=np.int64)
    acc[gi, gj] = True
    idx[gi, gj] = np.arange(gi.size)

    offsets = ((1, 0), (0, 1), (1, 1), (1, -1))
    segs_parts: list[np.ndarray] = []
    owner_parts: list[np.ndarray] = []
    for di, dj in offsets:
        # m[ii, jj] true when (ii, jj) and (ii - di, jj - dj) are accepted.
        m = acc & _shift(acc, di, dj)
        if not m.any():
            continue
        ii, jj = np.nonzero(m)
        k1 = idx[ii, jj]
        k0 = idx[ii - di, jj - dj]
        segs_parts.append(np.stack([p[k0], p[k1]], axis=1))
        owner_parts.append((ii - di) * gn.shape[1] + (jj - dj))
    if not segs_parts:
        return (
            np.zeros((0, 2, 2)),
            np.zeros(0, np.int32),
            _isolated_dots(acc, idx, p),
        )
    all_segs = np.concatenate(segs_parts)
    labels, _ = ndimage.label(acc, structure=np.ones((3, 3), dtype=int))
    owner_groups = labels.ravel()[np.concatenate(owner_parts)].astype(np.int32)
    order = np.argsort(owner_groups, kind="stable")
    return (
        all_segs[order],
        owner_groups[order],
        _isolated_dots(acc, idx, p),
    )


def _isolated_dots(acc: np.ndarray, idx: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Accepted points whose cell has no accepted neighbour."""
    pad = np.pad(acc, 1)
    neigh = (
        pad[:-2, :-2] | pad[1:-1, :-2] | pad[2:, :-2]
        | pad[:-2, 1:-1] | pad[2:, 1:-1]
        | pad[:-2, 2:] | pad[1:-1, 2:] | pad[2:, 2:]
    )
    iso = acc & ~neigh
    if not iso.any():
        return np.zeros((0, 2))
    ii, ij = np.nonzero(iso)
    return p[idx[ii, ij]]
