"""Implicit 3D surfaces ``F(x, y, z) = 0`` by marching tetrahedra.

A coarse lattice of ``COARSE_CELLS`` cells per axis covers the visible
box.  Cells where ``F`` changes sign, mixes defined corners with ``NaN``
ones or is "near zero" (the phase-6 criterion: the smallest ``|F|`` on
the corners is below the variation of ``F`` across the cell) are
selected together with one cell of dilation; the selected blocks are
subdivided (each axis doubled) up to ``REFINE_LEVELS`` times, so the
finest lattice is equivalent to ``192^3``.  Only the children of the
selected cells are looked at in the next round: the other points of the
fine lattice were never evaluated, and their ``NaN`` placeholder must
not be mistaken for an undefined value of ``F``.  While a slider drags
(``coarse=True``) the grid stays coarse.

Each cube is split into six tetrahedra around the same main diagonal
(the six permutations of the axes): this decomposition has no ambiguous
cases and needs a table of only 16 sign patterns, generated here
programmatically (never memorised).  Crossings live on lattice edges;
vertex identity is decided by integer edge keys (``np.unique`` on
``int64``), then ``FALSI_STEPS`` regula falsi steps refine every
crossing.  A crossing whose ``|F|`` is larger than the smallest ``|F|``
of its two endpoints sits on a pole and is dropped (phase-6 criterion).

Normals come from the gradient of ``F`` (``grad`` callable: symbolic
when the caller can build one, numeric central differences otherwise);
where the gradient is nearly zero the average of the incident face
normals is used instead.  Triangles are wound so their normal follows
the gradient.

Also here: ``sample_caps`` builds the semi-transparent "lids" of a 3D
inequality on the six faces of the box (the condition is evaluated on a
2D grid per face and every cell where it holds at all four corners
becomes two triangles), and ``clip_triangles`` cuts a triangle mesh
with a plane, returning the intersection segments (section curves).

Everything is vectorized; evaluations run in blocks of at most
``EVAL_BATCH`` points with a cancellation check between blocks.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .adaptive import SamplingCancelled

COARSE_CELLS = 48  # cells per axis of the coarse lattice
REFINE_LEVELS = 2  # 48 -> 96 -> 192 equivalent
EVAL_BATCH = 2_000_000  # max F evaluations per block
FALSI_STEPS = 2  # regula falsi steps after the linear interpolation
MAX_REFINE_POINTS = 8_500_000  # lattice cap: stop refining above this
CAP_GRID = 160  # samples per axis of each box face for the caps
MAX_CAP_QUADS = 150_000  # quads per face before truncation

CancelCheck = Callable[[], bool]
Ffun = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
GradFun = Callable[[np.ndarray], np.ndarray]
CondFun = Callable[[np.ndarray], np.ndarray]

# Indices (i, j, k) of a list of lattice cells.
Cells = tuple[np.ndarray, np.ndarray, np.ndarray]

# Bounds: (xmin, xmax, ymin, ymax, zmin, zmax), world units.
Bounds = tuple[float, float, float, float, float, float]

# Corner bits of a cube cell: bit0 = +x, bit1 = +y, bit2 = +z.
_CORNERS = np.array(
    [[b & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)], dtype=np.int64
)
# The six tetrahedra around the main diagonal 0-7, one per axis
# permutation (a, b, _): vertices 0, 1<<a, (1<<a)|(1<<b), 7.
_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
_TETS = np.array(
    [[0, 1 << a, (1 << a) | (1 << b), 7] for a, b, _c in _PERMS], dtype=np.int64
)
# Local edges of a tetrahedron (corner pairs) and their ids.
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_EDGE_ID = {pair: k for k, pair in enumerate(_TET_EDGES)}


def _build_case_table() -> np.ndarray:
    """``(16, 3, 3)`` int64: edge ids of up to three triangles per sign
    pattern (bit i of the mask = corner i positive); ``-1`` = unused.

    One or three positive corners give a single triangle on the three
    edges around the odd corner; two positive and two negative corners
    give a quadrilateral (four crossing edges) split in two triangles.
    """
    table = np.full((16, 3, 3), -1, dtype=np.int64)
    for mask in range(16):
        pos = [i for i in range(4) if (mask >> i) & 1]
        tris: list[list[int]] = []
        if len(pos) in (1, 3):
            if len(pos) == 1:
                odd = pos[0]
            else:
                odd = next(i for i in range(4) if not (mask >> i) & 1)
            tris.append(
                [_EDGE_ID[tuple(sorted((odd, q)))] for q in range(4) if q != odd]
            )
        elif len(pos) == 2:
            a, b = pos
            c, d = (q for q in range(4) if q not in (a, b))

            def eid(i: int, j: int) -> int:
                return _EDGE_ID[tuple(sorted((i, j)))]

            # Quad a-c-b-d-a split in two triangles.
            tris.append([eid(a, c), eid(c, b), eid(b, d)])
            tris.append([eid(a, c), eid(b, d), eid(d, a)])
        for k, tri in enumerate(tris):
            table[mask, k] = tri
    return table


_CASES = _build_case_table()


@dataclass
class Implicit3DMesh:
    """World-space triangle mesh of a level set (or of the caps)."""

    verts: np.ndarray  # (n, 3) float64
    norms: np.ndarray  # (n, 3) unit float64 (world)
    idx: np.ndarray  # (m, 3) int32
    status: str  # "ok" | "empty" | "undefined" | "identity"


def _empty(status: str = "empty") -> Implicit3DMesh:
    return Implicit3DMesh(
        np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int32), status
    )


def _clean(v: np.ndarray) -> np.ndarray:
    """Infinities are undefined while drawing: turn them into NaN."""
    return np.where(np.isinf(v), np.nan, v)


def _check(cancel: CancelCheck | None) -> None:
    """Leave between two heavy steps when the job is superseded."""
    if cancel is not None and cancel():
        raise SamplingCancelled


def _evaluate(
    F: Ffun,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    cancel: CancelCheck | None,
) -> np.ndarray:
    """Evaluate ``F`` in blocks of at most ``EVAL_BATCH`` points."""
    n = xs.size
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, EVAL_BATCH):
        if cancel is not None and cancel():
            raise SamplingCancelled
        sl = slice(start, min(start + EVAL_BATCH, n))
        with np.errstate(all="ignore"):
            out[sl] = _clean(
                np.asarray(F(xs[sl], ys[sl], zs[sl]), dtype=np.float64)
            ).reshape(-1)
    return out


def _signs(v: np.ndarray) -> np.ndarray:
    """``+1`` for finite positive values, ``-1`` for everything else
    (NaN and non-positive are "negative": a NaN corner simply produces
    no crossing on the edges that touch it)."""
    return np.where(np.isfinite(v) & (v > 0.0), 1.0, -1.0)


def sample_implicit3d(
    F: Ffun,
    bounds: Bounds,
    *,
    coarse: bool = False,
    grad: GradFun | None = None,
    cancel: CancelCheck | None = None,
) -> Implicit3DMesh:
    """Triangles of ``F = 0`` inside the box ``bounds``.

    ``F(xs, ys, zs)`` evaluates the left minus right side on float64
    arrays and returns one value per point (``NaN`` = undefined).
    ``grad(pts)`` returns the gradient ``(n, 3)`` at world points; when
    ``None`` central differences of ``F`` on the cell scale are used.
    """
    with np.errstate(all="ignore"):
        return _sample(F, bounds, coarse, grad, cancel)


def _sample(
    F: Ffun,
    bounds: Bounds,
    coarse: bool,
    grad: GradFun | None,
    cancel: CancelCheck | None,
) -> Implicit3DMesh:
    lo = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64)
    hi = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64)
    span = hi - lo
    if not (span > 0.0).all():
        return _empty()
    n = COARSE_CELLS
    axes = [lo[k] + np.arange(n + 1, dtype=np.float64) * (span[k] / n) for k in range(3)]
    V = _lattice_values(F, axes, cancel)
    fin = np.isfinite(V)
    if not fin.any():
        return _empty("undefined")
    if bool(fin.all()) and bool(np.all(V == 0.0)):
        return _empty("identity")

    cells: Cells = np.nonzero(_select(V))
    if not coarse:
        for level in range(REFINE_LEVELS):
            if cells[0].size == 0:
                break
            shape = V.shape
            if (2 * shape[0] - 1) * (2 * shape[1] - 1) * (2 * shape[2] - 1) > MAX_REFINE_POINTS:
                break
            V, axes, cells = _refine(F, V, cells, axes, cancel)
            if level + 1 < REFINE_LEVELS:
                cells = _select_children(V, cells)
    if cells[0].size == 0:
        return _empty()
    return _extract(F, V, cells, axes, span / n, grad, cancel)


def _lattice_values(
    F: Ffun, axes: list[np.ndarray], cancel: CancelCheck | None
) -> np.ndarray:
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    return _evaluate(F, gx.ravel(), gy.ravel(), gz.ravel(), cancel).reshape(gx.shape)


def _select(V: np.ndarray) -> np.ndarray:
    """Dilated cells to extract: sign change, mixed defined/NaN corners
    or near zero (phase-6 criterion).  The eight corner shifts are
    accumulated one at a time to keep the memory bounded."""
    nx, ny, nz = V.shape
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    v_min = np.full((cx, cy, cz), np.inf)
    v_max = np.full((cx, cy, cz), -np.inf)
    min_abs = np.full((cx, cy, cz), np.inf)
    count = np.zeros((cx, cy, cz), dtype=np.int16)
    for di, dj, dk in itertools.product((0, 1), repeat=3):
        src = V[di : di + cx, dj : dj + cy, dk : dk + cz]
        fin = np.isfinite(src)
        v_min = np.minimum(v_min, np.where(fin, src, np.inf))
        v_max = np.maximum(v_max, np.where(fin, src, -np.inf))
        min_abs = np.minimum(min_abs, np.where(fin, np.abs(src), np.inf))
        count += fin.astype(np.int16)
    return _dilate(_criterion(v_min, v_max, min_abs, count))


def _criterion(
    v_min: np.ndarray, v_max: np.ndarray, min_abs: np.ndarray, count: np.ndarray
) -> np.ndarray:
    """Phase-6 test on the corner statistics of each cell."""
    sign = (v_min < 0.0) & (v_max > 0.0)
    mixed = (count >= 1) & (count <= 7)
    near = min_abs < (v_max - v_min)
    return sign | mixed | near


def _corner_index(cells: Cells, shape: tuple[int, ...]) -> np.ndarray:
    """Flat lattice index of the eight corners of every cell: (m, 8)."""
    ii, jj, kk = cells
    ci = ii[:, None] + _CORNERS[None, :, 0]
    cj = jj[:, None] + _CORNERS[None, :, 1]
    ck = kk[:, None] + _CORNERS[None, :, 2]
    return (ci * shape[1] + cj) * shape[2] + ck


def _select_children(V: np.ndarray, cells: Cells) -> Cells:
    """:func:`_select` restricted to ``cells``, whose corners have all
    been evaluated; the dilation never leaves that set."""
    vals = V.reshape(-1)[_corner_index(cells, V.shape)]
    fin = np.isfinite(vals)
    hit = _criterion(
        np.where(fin, vals, np.inf).min(axis=1),
        np.where(fin, vals, -np.inf).max(axis=1),
        np.where(fin, np.abs(vals), np.inf).min(axis=1),
        fin.sum(axis=1),
    )
    shape = tuple(s - 1 for s in V.shape)
    covered = np.zeros(shape, dtype=bool)
    covered[cells] = True
    sel = np.zeros(shape, dtype=bool)
    sel[tuple(c[hit] for c in cells)] = True
    return np.nonzero(_dilate(sel) & covered)


def _dilate(sel: np.ndarray) -> np.ndarray:
    pad = np.pad(sel, 1)
    out = np.zeros_like(sel)
    for di, dj, dk in itertools.product((-1, 0, 1), repeat=3):
        out |= pad[
            1 + di : 1 + di + sel.shape[0],
            1 + dj : 1 + dj + sel.shape[1],
            1 + dk : 1 + dk + sel.shape[2],
        ]
    return out


def _refine(
    F: Ffun,
    V: np.ndarray,
    cells: Cells,
    axes: list[np.ndarray],
    cancel: CancelCheck | None,
) -> tuple[np.ndarray, list[np.ndarray], Cells]:
    """Double every axis; evaluate only the new points of ``cells`` and
    return the new lattice, its axes and the eight children per cell."""
    nx, ny, nz = V.shape
    Vn = np.full((2 * nx - 1, 2 * ny - 1, 2 * nz - 1), np.nan)
    Vn[::2, ::2, ::2] = V
    ii, jj, kk = cells
    # All 27 points of the subdivided cell, including edge midpoints and
    # face centres.  The all-even corners already contain the old values.
    # The three offset axes must form a Cartesian product: indexing each
    # coordinate with the same offset axis would evaluate only the main
    # diagonal of the subdivided cell.
    offs = np.array(list(itertools.product((0, 1, 2), repeat=3)), dtype=np.int64)
    ix = (2 * ii[:, None] + offs[None, :, 0]).ravel()
    iy = (2 * jj[:, None] + offs[None, :, 1]).ravel()
    iz = (2 * kk[:, None] + offs[None, :, 2]).ravel()
    ny2, nz2 = 2 * ny - 1, 2 * nz - 1
    keys = np.unique(ix * (ny2 * nz2) + iy * nz2 + iz)
    ux = keys // (ny2 * nz2)
    rem = keys % (ny2 * nz2)
    uy = rem // nz2
    uz = rem % nz2
    # Keep the points inside the new lattice and with at least one
    # odd coordinate (the all-even ones already hold old values).
    inside = (
        (ux >= 0) & (ux < Vn.shape[0])
        & (uy >= 0) & (uy < ny2)
        & (uz >= 0) & (uz < nz2)
        & (((ux & 1) != 0) | ((uy & 1) != 0) | ((uz & 1) != 0))
    )
    ux, uy, uz = ux[inside], uy[inside], uz[inside]
    if ux.size:
        step = [(axes[k][-1] - axes[k][0]) / (2.0 * (axes[k].size - 1)) for k in range(3)]
        lo = [axes[k][0] for k in range(3)]
        vals = _evaluate(
            F,
            lo[0] + ux * step[0],
            lo[1] + uy * step[1],
            lo[2] + uz * step[2],
            cancel,
        )
        Vn[ux, uy, uz] = vals
    new_axes = [
        np.linspace(axes[k][0], axes[k][-1], 2 * axes[k].size - 1) for k in range(3)
    ]
    children = (
        (2 * ii[:, None] + _CORNERS[None, :, 0]).ravel(),
        (2 * jj[:, None] + _CORNERS[None, :, 1]).ravel(),
        (2 * kk[:, None] + _CORNERS[None, :, 2]).ravel(),
    )
    return Vn, new_axes, children


# -- extraction ----------------------------------------------------------------


def _extract(
    F: Ffun,
    V: np.ndarray,
    cells: Cells,
    axes: list[np.ndarray],
    base_step: np.ndarray,
    grad: GradFun | None,
    cancel: CancelCheck | None,
) -> Implicit3DMesh:
    ny, nz = V.shape[1], V.shape[2]
    lin = _corner_index(cells, V.shape)
    # Most cells only surround the surface: keep those it goes through.
    positive = _signs(V.reshape(-1)[lin]) > 0.0
    active = positive.any(axis=1) & ~positive.all(axis=1)
    lin, positive = lin[active], positive[active]
    m = lin.shape[0]
    if m == 0:
        return _empty()
    lin_tet = lin[:, _TETS.reshape(-1)].reshape(m, 6, 4)
    pos_tet = positive[:, _TETS.reshape(-1)].reshape(m, 6, 4)
    mask = (pos_tet * np.array([1, 2, 4, 8], dtype=np.int64)).sum(axis=-1)
    cases = _CASES[mask]  # (m, 6, 3, 3), -1 = unused slot

    # Global key of every local edge of every tetrahedron: the two
    # endpoint lattice indices packed in one int64.
    lmax = V.size
    edge_keys = np.empty((m, 6, 6), dtype=np.int64)
    for e, (ca, cb) in enumerate(_TET_EDGES):
        la = lin_tet[..., ca]
        lb = lin_tet[..., cb]
        edge_keys[..., e] = np.minimum(la, lb) * lmax + np.maximum(la, lb)

    # Every triangle references three edges; flatten and deduplicate the
    # keys so each crossing is computed once and shared by all triangles.
    # ``cases`` has shape (m, 6, 3, 3): cube, tetrahedron, triangle,
    # edge.  Flatten to one row per triangle, keeping the tetrahedron row
    # for the edge-key lookup (three triangles per tetrahedron).
    tri_edges = np.where(cases >= 0, cases, 0).reshape(-1, 3)
    tri_used = (cases >= 0).reshape(-1, 3)
    tet_rows = np.repeat(np.arange(m * 6, dtype=np.int64), 3)[:, None]
    keys = edge_keys.reshape(m * 6, 6)[tet_rows, tri_edges]
    keys = np.where(tri_used, keys, -1)
    flat = keys.ravel()
    good = flat >= 0
    _check(cancel)
    uniq, inv = np.unique(flat[good], return_inverse=True)
    if uniq.size == 0:
        return _empty()
    inv_full = np.full(flat.shape, -1, dtype=np.int64)
    inv_full[good] = inv

    verts, keep = _edge_crossings(F, V, uniq, axes, ny, nz, cancel)
    tri_vert = inv_full.reshape(-1, 3)
    n_verts = max(verts.shape[0], 1)
    tri_ok = (
        (tri_vert >= 0).all(axis=1)
        & keep[np.clip(tri_vert, 0, n_verts - 1)].all(axis=1)
    )
    # Degenerate slivers (two identical vertices) are dropped.
    same = (
        (tri_vert[:, 0] == tri_vert[:, 1])
        | (tri_vert[:, 1] == tri_vert[:, 2])
        | (tri_vert[:, 0] == tri_vert[:, 2])
    )
    tri_ok &= ~same
    if not tri_ok.any():
        return _empty()
    tri = tri_vert[tri_ok].astype(np.int32)

    _check(cancel)
    # Winding: the face normal must follow the gradient.
    centers = verts[tri].mean(axis=1)
    g = _gradient(F, grad, centers, base_step)
    face_n = np.cross(
        verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]]
    )
    flip = (np.einsum("ij,ij->i", face_n, g) < 0.0) & (np.linalg.norm(g, axis=1) > 0.0)
    tri = np.where(flip[:, None], tri[:, ::-1], tri).astype(np.int32)

    _check(cancel)
    norms = _vertex_normals(F, grad, verts, tri, base_step)
    return Implicit3DMesh(verts=verts, norms=norms, idx=tri, status="ok")


def _edge_crossings(
    F: Ffun,
    V: np.ndarray,
    keys: np.ndarray,
    axes: list[np.ndarray],
    ny: int,
    nz: int,
    cancel: CancelCheck | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Position of every unique lattice-edge crossing (linear
    interpolation + ``FALSI_STEPS`` regula falsi) and the keep mask
    (poles rejected with the phase-6 ``|F|`` criterion)."""
    lmax = V.size
    lo_ = keys // lmax
    hi_ = keys % lmax
    ia, ja, ka = _unlinear(lo_, ny, nz)
    ib, jb, kb = _unlinear(hi_, ny, nz)
    v0 = V[ia, ja, ka]
    v1 = V[ib, jb, kb]
    s0, s1 = _signs(v0), _signs(v1)
    crossing = s0 != s1
    fin0, fin1 = np.isfinite(v0), np.isfinite(v1)
    both = fin0 & fin1
    p0 = np.stack([axes[0][ia], axes[1][ja], axes[2][ka]], axis=1)
    p1 = np.stack([axes[0][ib], axes[1][jb], axes[2][kb]], axis=1)
    with np.errstate(all="ignore"):
        t = np.where(both, v0 / np.where(both, v0 - v1, 1.0), 0.5)
        # A NaN end with a positive neighbour: the surface reaches the
        # domain border, place the crossing on the defined endpoint.
        t = np.where(fin0 & ~fin1 & (s0 > 0), 0.0, t)
        t = np.where(fin1 & ~fin0 & (s1 > 0), 1.0, t)
        t = np.clip(t, 0.0, 1.0)
    p = p0 + (p1 - p0) * t[:, None]
    # Regula falsi on the segments with two finite ends.
    ta = np.zeros(p.shape[0])
    tb = np.ones(p.shape[0])
    fa = np.where(both, v0, np.nan)
    fb = np.where(both, v1, np.nan)
    for _ in range(FALSI_STEPS):
        act = both & np.isfinite(fa) & np.isfinite(fb) & (fa != fb)
        if not act.any():
            break
        idx = np.flatnonzero(act)
        t_new = np.clip(
            (ta[idx] * fb[idx] - tb[idx] * fa[idx]) / (fb[idx] - fa[idx]), 0.0, 1.0
        )
        pts = p0[idx] + (p1[idx] - p0[idx]) * t_new[:, None]
        fv = _evaluate(F, pts[:, 0], pts[:, 1], pts[:, 2], cancel)
        same = np.isfinite(fv) & (fv * fa[idx] > 0.0)
        ta[idx] = np.where(same, t_new, ta[idx])
        fa[idx] = np.where(same, fv, fa[idx])
        tb[idx] = np.where(same, tb[idx], t_new)
        fb[idx] = np.where(same, fb[idx], fv)
        p[idx] = pts
    fp = _evaluate(F, p[:, 0], p[:, 1], p[:, 2], cancel)
    mag_min = np.minimum(
        np.abs(np.where(fin0, v0, np.inf)), np.abs(np.where(fin1, v1, np.inf))
    )
    keep = crossing & np.isfinite(fp) & (np.abs(fp) <= np.maximum(mag_min, 1e-300))
    # Edges without a crossing get an arbitrary position; the keep mask
    # drops every triangle that references them.
    p = np.where(crossing[:, None], p, p0)
    return p, keep


def _unlinear(
    lin: np.ndarray, ny: int, nz: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ix = lin // (ny * nz)
    rem = lin % (ny * nz)
    return ix, rem // nz, rem % nz


def _gradient(
    F: Ffun,
    grad: GradFun | None,
    pts: np.ndarray,
    base_step: np.ndarray,
) -> np.ndarray:
    """Gradient ``(n, 3)`` at world points: the supplied callable when
    there is one, else central differences of ``F`` on half a coarse
    cell."""
    if grad is not None:
        with np.errstate(all="ignore"):
            out = np.asarray(grad(pts), dtype=np.float64)
        return np.where(np.isfinite(out), out, 0.0)
    out = np.empty(pts.shape, dtype=np.float64)
    for k in range(3):
        shift = np.zeros(3)
        shift[k] = 0.5 * base_step[k]
        plus = pts + shift
        minus = pts - shift
        with np.errstate(all="ignore"):
            fp = _clean(np.asarray(F(plus[:, 0], plus[:, 1], plus[:, 2]), dtype=np.float64))
            fm = _clean(np.asarray(F(minus[:, 0], minus[:, 1], minus[:, 2]), dtype=np.float64))
        out[:, k] = (fp - fm) / (2.0 * shift[k])
    return np.where(np.isfinite(out), out, 0.0)


def _vertex_normals(
    F: Ffun,
    grad: GradFun | None,
    verts: np.ndarray,
    tri: np.ndarray,
    base_step: np.ndarray,
) -> np.ndarray:
    """Unit normals from the gradient; where the gradient is nearly zero
    the average of the incident (oriented) face normals is used."""
    n = verts.shape[0]
    g = _gradient(F, grad, verts, base_step)
    norm = np.linalg.norm(g, axis=1)
    strong = norm > 0.0
    scale = float(np.median(norm[strong])) if strong.any() else 1.0
    weak = norm <= 1e-6 * max(scale, 1e-300)
    face_n = np.cross(
        verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]]
    )
    acc = np.zeros((n, 3))
    np.add.at(acc, tri[:, 0], face_n)
    np.add.at(acc, tri[:, 1], face_n)
    np.add.at(acc, tri[:, 2], face_n)
    acc_norm = np.linalg.norm(acc, axis=1, keepdims=True)
    face_unit = np.where(
        acc_norm > 1e-300, acc / np.where(acc_norm > 1e-300, acc_norm, 1.0), 0.0
    )
    g_unit = np.where(
        norm[:, None] > 1e-300, g / np.where(norm[:, None] > 1e-300, norm[:, None], 1.0), 0.0
    )
    out = np.where(weak[:, None], face_unit, g_unit)
    out_norm = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(
        out_norm > 1e-300, out / np.where(out_norm > 1e-300, out_norm, 1.0), 0.0
    )


# -- caps and plane clipping ---------------------------------------------------


def sample_caps(
    cond: CondFun,
    bounds: Bounds,
    *,
    grid: int = CAP_GRID,
    cancel: CancelCheck | None = None,
) -> Implicit3DMesh:
    """Lids of a 3D inequality on the six faces of the box: every cell
    of the 2D grid where the condition holds at all four corners becomes
    two triangles wound with the outward normal."""
    lo = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64)
    hi = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64)
    span = hi - lo
    if not (span > 0.0).all():
        return _empty()
    verts_parts: list[np.ndarray] = []
    norms_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    base = 0
    # (fixed axis, sign of the outward normal, two free axes in order).
    faces = (
        (0, -1.0, (1, 2)), (0, 1.0, (1, 2)),
        (1, -1.0, (0, 2)), (1, 1.0, (0, 2)),
        (2, -1.0, (0, 1)), (2, 1.0, (0, 1)),
    )
    for axis, outward, (fa, fb) in faces:
        us = np.linspace(lo[fa], hi[fa], grid + 1)
        vs = np.linspace(lo[fb], hi[fb], grid + 1)
        U, W = np.meshgrid(us, vs, indexing="ij")
        pts = np.zeros((U.size, 3))
        pts[:, axis] = lo[axis] if outward < 0 else hi[axis]
        pts[:, fa] = U.ravel()
        pts[:, fb] = W.ravel()
        ok = _eval_cond(cond, pts, cancel).reshape(U.shape)
        quad = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
        if not quad.any():
            continue
        qi, qj = np.nonzero(quad)
        if qi.size > MAX_CAP_QUADS:
            qi, qj = qi[:MAX_CAP_QUADS], qj[:MAX_CAP_QUADS]
        corner_pts = []
        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = np.zeros((qi.size, 3))
            p[:, axis] = pts[0, axis]
            p[:, fa] = U[qi + di, qj + dj]
            p[:, fb] = W[qi + di, qj + dj]
            corner_pts.append(p)
        # Winding: reverse the corner order when the cross product would
        # point inside the box.
        nrm = np.cross(
            corner_pts[1] - corner_pts[0], corner_pts[2] - corner_pts[0]
        )
        outward_vec = np.zeros(3)
        outward_vec[axis] = outward
        if float((nrm * outward_vec).sum(axis=1).mean()) < 0.0:
            corner_pts = corner_pts[::-1]
        a, b, c, d = corner_pts
        quad_verts = np.stack([a, b, c, d], axis=1)  # (K, 4, 3)
        flat = quad_verts.reshape(-1, 3)
        k = qi.size
        local = np.arange(k) * 4
        tris = np.stack(
            [
                np.stack([local, local + 1, local + 2], axis=1),
                np.stack([local, local + 2, local + 3], axis=1),
            ],
            axis=1,
        ).reshape(-1, 3)
        verts_parts.append(flat)
        norms_parts.append(np.tile(outward_vec, (flat.shape[0], 1)))
        idx_parts.append((tris + base).astype(np.int32))
        base += flat.shape[0]
    if not verts_parts:
        return _empty()
    return Implicit3DMesh(
        verts=np.concatenate(verts_parts),
        norms=np.concatenate(norms_parts),
        idx=np.concatenate(idx_parts),
        status="ok",
    )


def _eval_cond(
    cond: CondFun, pts: np.ndarray, cancel: CancelCheck | None
) -> np.ndarray:
    out = np.ones(pts.shape[0], dtype=bool)
    for start in range(0, pts.shape[0], EVAL_BATCH):
        if cancel is not None and cancel():
            raise SamplingCancelled
        sl = slice(start, min(start + EVAL_BATCH, pts.shape[0]))
        with np.errstate(all="ignore"):
            out[sl] = np.asarray(cond(pts[sl]), dtype=bool).reshape(-1)
    return out


def clip_triangles(
    verts: np.ndarray, idx: np.ndarray, normal: np.ndarray, offset: float
) -> np.ndarray:
    """Intersection segments of the plane ``normal . p = offset`` with a
    triangle mesh (world coordinates).  Triangles touching the plane on
    a vertex or edge are skipped; only clean two-edge crossings yield a
    segment."""
    verts = np.asarray(verts, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0 or verts.size == 0:
        return np.zeros((0, 2, 3))
    normal = np.asarray(normal, dtype=np.float64)
    nn = float(np.linalg.norm(normal))
    if nn <= 0.0:
        return np.zeros((0, 2, 3))
    normal = normal / nn
    d = verts @ normal - offset
    d0, d1, d2 = d[idx[:, 0]], d[idx[:, 1]], d[idx[:, 2]]
    ok = np.isfinite(d0) & np.isfinite(d1) & np.isfinite(d2)
    if not ok.any():
        return np.zeros((0, 2, 3))
    s0, s1, s2 = d0 >= 0.0, d1 >= 0.0, d2 >= 0.0
    # Only the few triangles astride the plane go through the heavy part:
    # the curve is recomputed at every wheel or drag event.
    ok &= (s0 != s1) | (s1 != s2)
    if not ok.any():
        return np.zeros((0, 2, 3))
    idx, d0, d1, d2 = idx[ok], d0[ok], d1[ok], d2[ok]
    s0, s1, s2 = s0[ok], s1[ok], s2[ok]
    cross01 = s0 != s1
    cross12 = s1 != s2
    cross20 = s2 != s0
    p0 = _edge_point(verts[idx[:, 0]], verts[idx[:, 1]], d0, d1, cross01)
    p1 = _edge_point(verts[idx[:, 1]], verts[idx[:, 2]], d1, d2, cross12)
    p2 = _edge_point(verts[idx[:, 2]], verts[idx[:, 0]], d2, d0, cross20)
    pts = np.stack([p0, p1, p2], axis=1)  # (m, 3, 3)
    valid = np.isfinite(pts).all(axis=2)
    count = valid.sum(axis=1)
    sel = count == 2
    if not sel.any():
        return np.zeros((0, 2, 3))
    order = np.argsort(~valid[sel], axis=1, kind="stable")
    gathered = np.take_along_axis(pts[sel], order[:, :, None], axis=1)
    return np.ascontiguousarray(gathered[:, :2])


def _edge_point(
    a: np.ndarray, b: np.ndarray, da: np.ndarray, db: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    with np.errstate(all="ignore"):
        t = np.where(cross, da / np.where(cross, da - db, 1.0), np.nan)
    return a + (b - a) * t[:, None]