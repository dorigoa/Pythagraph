"""Vectorized multi-level refinement shared by all 2D curves.

The grid starts coarse and is refined level by level: at every level the
midpoints of all still-active intervals are evaluated in ONE call of ``f``.
An interval stays active when its midpoint deviates from the chord by more
than ``FLAT_TOL_PX`` pixels, or when the definition changes (``NaN`` on one
side, a value on the other).  Comparisons are written as ``not (d <= tol)``
so a ``NaN`` distance keeps the interval active instead of silently
dropping it.

After the levels, three fixes run on the final grid:

* intervals mixing defined and undefined samples are closed with 20
  vectorized bisections, so a curve like ``sqrt(x)`` touches the exact
  border of its domain;
* a tiny interval with a big vertical jump is probed at a quarter and
  three quarters: the jump stays put (``floor``) or grows with opposite
  signs (``1/x``, ``tan(x)``) -> the polyline breaks there, and with
  ``extend`` each branch is prolonged in vertical to the view border;
  the jump shrinks instead (``atan(1000x)``) -> the segment stays;
* intervals that ran out of levels oscillate faster than a pixel: one
  vertical segment from minimum to maximum is emitted per pixel column.

Everything is float64 and expressed in *world* coordinates on input and
output; pixel distances are computed on the fly with the units-per-pixel
``sx`` and ``sy`` (the axes may have different scales).  The result is a
segment array ``(n, 2, 2)`` plus a ``groups`` array (int32, contiguous
runs): segments sharing a group form one polyline.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

PX_PER_SAMPLE = 2.0  # spacing of the initial grid, in pixels
MARGIN_PX = 2.0  # samples taken outside the view, in pixels
MAX_LEVELS = 8
MAX_SAMPLES = 200_000
FLAT_TOL_PX = 0.25
JUMP_WIDTH_PX = 0.02
JUMP_MIN_PX = 2.0
EDGE_BISECTIONS = 20
EDGE_MAX_PAIRS = 60_000
STEP_FRACTION = 0.3  # quarters still this close to their endpoint = step
STEP_PLATEAU_PX = 0.05  # a quarter equal to its endpoint = flat plateau side

CancelCheck = Callable[[], bool]


class SamplingCancelled(Exception):
    """Raised when a fresher request superseded this computation."""


def _clean(v: np.ndarray) -> np.ndarray:
    """Infinities are undefined while drawing: turn them into NaN."""
    return np.where(np.isinf(v), np.nan, v)


def refine(
    f: Callable[[np.ndarray], np.ndarray],
    t0: np.ndarray,
    sx: float,
    sy: float,
    *,
    extend: tuple[int, float, float] | None = None,
    param_is_x: bool = True,
    dep_axis: int | None = None,
    cancel: CancelCheck | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refine ``f`` over the sorted parameter grid ``t0``.

    ``f`` maps a ``(S,)`` array of parameters to world coordinates
    ``(k, 2, S)`` (one call, all samples; ``k`` rows for families).
    ``extend`` ``(axis, edge_lo, edge_hi)`` prolongs asymptote branches
    along ``axis`` to the given world edges.  ``param_is_x`` says whether
    the parameter is the x coordinate (``y = f(x)``) or the y one
    (``x = g(y)``).  ``dep_axis`` (for explicit curves) also tests the
    midpoint deviation from the chord measured along that coordinate: the
    perpendicular distance alone cannot see an asymptote inside a
    near-vertical interval.  ``cancel`` is checked at every level and
    every few bisections.  Returns ``(segs, groups, t)`` where ``t`` is
    the final parameter grid.
    """
    t = np.asarray(t0, dtype=np.float64)
    if t.size < 2:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32), t
    with np.errstate(all="ignore"):
        coords = _clean(np.asarray(f(t), dtype=np.float64))
    scale = np.array([1.0 / sx, 1.0 / sy], dtype=np.float64).reshape(1, 2, 1)
    defined = np.isfinite(coords).all(axis=1)  # (k, M)
    active = np.ones(t.size - 1, dtype=bool)

    for level in range(MAX_LEVELS):
        if not active.any():
            break
        if cancel is not None and cancel():
            raise SamplingCancelled
        idx = np.flatnonzero(active)
        budget = MAX_SAMPLES - t.size
        if budget <= 0:
            break
        if idx.size > budget:
            idx = idx[:budget]
        mid = 0.5 * (t[idx] + t[idx + 1])
        with np.errstate(all="ignore"):
            vm = _clean(np.asarray(f(mid), dtype=np.float64))
        a_px = coords[:, :, idx] * scale
        b_px = coords[:, :, idx + 1] * scale
        p_px = vm * scale
        d = b_px - a_px
        l2 = (d * d).sum(axis=1)
        rel = p_px - a_px
        cross = rel[:, 0, :] * d[:, 1, :] - rel[:, 1, :] * d[:, 0, :]
        with np.errstate(all="ignore"):
            dist = np.abs(cross) / np.sqrt(np.maximum(l2, 1e-300))
            if dep_axis is not None:
                # Deviation of the midpoint from the chord at the same value
                # of the parameter-independent coordinate; blows up when the
                # interval straddles an asymptote (tan(x) stays active until
                # the jump classifier handles it).
                dev = np.abs(cross) / np.maximum(np.abs(d[:, 1 - dep_axis, :]), 1e-300)
                dist = np.maximum(dist, dev)
            defm = np.isfinite(vm).all(axis=1)
            defa = defined[:, idx]
            defb = defined[:, idx + 1]
            # An interval whose endpoints and midpoint are all undefined has
            # nothing left to discover (the border lives in the neighbouring
            # mixed interval), so it must not burn the eight levels.
            all_undef = ~defa & ~defb & ~defm
            bad = ~all_undef & (
                ~(dist <= FLAT_TOL_PX) | (defm != defa) | (defm != defb)
            )
        need = bad.any(axis=0)

        allx = np.concatenate([t, mid])
        allc = np.concatenate([coords, vm], axis=2)
        # ``defined`` must follow the insertions: the next level indexes it
        # with positions in the NEW grid.
        alld = np.concatenate([defined, defm], axis=1)
        order = np.argsort(allx, kind="stable")
        m0 = t.size
        is_mid = order >= m0
        pos_mid = np.empty(mid.size, dtype=np.intp)
        pos_mid[order[is_mid] - m0] = np.flatnonzero(is_mid)
        pos_old = np.empty(m0, dtype=np.intp)
        pos_old[order[~is_mid]] = np.flatnonzero(~is_mid)
        t = allx[order]
        coords = allc[:, :, order]
        defined = alld[:, order]

        next_active = np.zeros(t.size - 1, dtype=bool)
        if need.any():
            next_active[pos_old[idx][need]] = True
            next_active[pos_mid[need]] = True
        processed = np.zeros(active.size, dtype=bool)
        processed[idx] = True
        rest = np.flatnonzero(active)[~processed[np.flatnonzero(active)]]
        ra = pos_old[rest]
        rb = pos_old[rest + 1]
        next_active[ra[rb == ra + 1]] = True
        active = next_active
    capped = active

    with np.errstate(all="ignore"):
        defined = np.isfinite(coords).all(axis=1)
        breakmask, asymmask = _classify_jumps(
            f, t, coords, defined, sx, sy, extend, param_is_x
        )
        segs, groups = _polylines(coords, defined, breakmask)
        next_group = int(groups.max()) + 1 if groups.size else 0
        e_segs, e_groups = _edge_segments(f, t, coords, defined, next_group, cancel)
        next_group += len(e_groups)
        x_segs, x_groups = _asymptote_extensions(
            coords, defined, asymmask, extend, next_group
        )
        next_group += len(x_groups)
        b_segs, b_groups = _oscillation_bands(coords, capped, sx, sy, next_group)

    parts_s = [segs, e_segs, x_segs, b_segs]
    parts_g = [groups, e_groups, x_groups, b_groups]
    keep = [p for p in zip(parts_s, parts_g) if p[0].shape[0]]
    if not keep:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32), t
    return (
        np.concatenate([p[0] for p in keep]),
        np.concatenate([p[1] for p in keep]),
        t,
    )


def _classify_jumps(
    f: Callable[[np.ndarray], np.ndarray],
    t: np.ndarray,
    coords: np.ndarray,
    defined: np.ndarray,
    sx: float,
    sy: float,
    extend: tuple[int, float, float] | None,
    param_is_x: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """``(break, asymptote)`` masks over ``(k, M-1)`` intervals."""
    k, _, m = coords.shape
    breaks = np.zeros((k, max(m - 1, 0)), dtype=bool)
    asym = np.zeros_like(breaks)
    if m < 3:
        return breaks, asym
    both = defined[:, :-1] & defined[:, 1:]
    width = np.abs(t[1:] - t[:-1]) / (sx if param_is_x else sy)
    c_ext = extend[0] if extend else 1
    s = np.array([sx, sy], dtype=np.float64).reshape(1, 2, 1)
    with np.errstate(all="ignore"):
        jump = np.max(np.abs(coords[:, :, 1:] - coords[:, :, :-1]) / s, axis=1)
        suspect = both & (width[None, :] < JUMP_WIDTH_PX) & (jump > JUMP_MIN_PX)
    rows, cols = np.nonzero(suspect)
    if rows.size == 0:
        return breaks, asym
    rows, cols = rows[:EDGE_MAX_PAIRS], cols[:EDGE_MAX_PAIRS]
    ar = np.arange(rows.size)
    dt = t[cols + 1] - t[cols]
    with np.errstate(all="ignore"):
        v1 = _clean(np.asarray(f(t[cols] + 0.25 * dt), np.float64))[rows, :, ar]
        v3 = _clean(np.asarray(f(t[cols] + 0.75 * dt), np.float64))[rows, :, ar]
    va = coords[rows, :, cols]
    vb = coords[rows, :, cols + 1]
    s2 = np.array([sx, sy], dtype=np.float64).reshape(1, 2)
    with np.errstate(all="ignore"):
        jd = np.abs(vb - va) / s2
        d1 = np.abs(v1 - va) / s2
        d3 = np.abs(v3 - vb) / s2
        known = np.isfinite(v1).all(axis=1) & np.isfinite(v3).all(axis=1)
        # Either both quarters hug their endpoint (jump centered), or one of
        # them EQUALS its endpoint: a probe on the same branch proves the
        # jump is real even when it sits at the very edge of the interval
        # (the grid often lands exactly on the discontinuity of floor(x)).
        step = (jd > JUMP_MIN_PX) & (
            (np.maximum(d1, d3) < STEP_FRACTION * jd)
            | (np.minimum(d1, d3) < STEP_PLATEAU_PX)
        )
        grow = (
            (np.abs(v1[:, c_ext]) > np.abs(va[:, c_ext]))
            & (np.abs(v3[:, c_ext]) > np.abs(vb[:, c_ext]))
            & (va[:, c_ext] * vb[:, c_ext] < 0)
        )
        asymptote = grow | ~known
    breaks[rows, cols] = step.any(axis=1) | asymptote
    asym[rows, cols] = asymptote
    return breaks, asym


def _polylines(
    coords: np.ndarray, defined: np.ndarray, breakmask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    segs_list: list[np.ndarray] = []
    groups_list: list[np.ndarray] = []
    offset = 0
    for r in range(coords.shape[0]):
        pts = coords[r].T  # (M, 2)
        keep = defined[r, :-1] & defined[r, 1:] & ~breakmask[r]
        if not keep.any():
            continue
        starts = keep & ~np.concatenate([[False], keep[:-1]])
        gid = np.cumsum(starts) - 1 + offset
        segs = np.stack([pts[:-1], pts[1:]], axis=1)[keep]
        groups_list.append(gid[keep].astype(np.int32))
        segs_list.append(segs)
        offset = int(groups_list[-1].max()) + 1
    if not segs_list:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    return np.concatenate(segs_list), np.concatenate(groups_list)


def _edge_segments(
    f: Callable[[np.ndarray], np.ndarray],
    t: np.ndarray,
    coords: np.ndarray,
    defined: np.ndarray,
    next_group: int,
    cancel: CancelCheck | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bisect defined/undefined borders and close the curves on them."""
    with np.errstate(all="ignore"):
        mism = defined[:, :-1] != defined[:, 1:]
    rows, cols = np.nonzero(mism)
    if rows.size == 0:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    rows, cols = rows[:EDGE_MAX_PAIRS], cols[:EDGE_MAX_PAIRS]
    left_def = defined[rows, cols]
    a = np.where(left_def, t[cols], t[cols + 1])
    b = np.where(left_def, t[cols + 1], t[cols])
    ar = np.arange(rows.size)
    for step in range(EDGE_BISECTIONS):
        if cancel is not None and step % 5 == 4 and cancel():
            raise SamplingCancelled
        m = 0.5 * (a + b)
        with np.errstate(all="ignore"):
            vm = np.asarray(f(m), np.float64)
            ok = np.isfinite(vm[rows, :, ar]).all(axis=1)
        a = np.where(ok, m, a)
        b = np.where(ok, b, m)
    with np.errstate(all="ignore"):
        va = np.asarray(f(a), np.float64)[rows, :, ar]  # (E, 2) edge coords
    src = np.where(left_def, cols, cols + 1)
    start = coords[rows, :, src]  # (E, 2) via advanced indexing
    # The bisected point is already a full world position (for y = f(x)
    # the x coordinate equals the parameter a): sqrt(x) really touches 0.
    segs = np.stack([start, va], axis=1)
    with np.errstate(all="ignore"):
        good = np.isfinite(segs).all(axis=(1, 2)) & (
            np.linalg.norm(segs[:, 1] - start, axis=1) > 0
        )
    groups = next_group + np.arange(rows.size, dtype=np.int32)
    return segs[good], groups[good]


def _asymptote_extensions(
    coords: np.ndarray,
    defined: np.ndarray,
    asymmask: np.ndarray,
    extend: tuple[int, float, float] | None,
    next_group: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vertical (or horizontal) spikes to the view border at asymptotes."""
    if extend is None or not asymmask.any():
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    axis, edge_lo, edge_hi = extend
    other = 1 - axis
    segs_list: list[np.ndarray] = []
    gid = next_group
    rows, cols = np.nonzero(asymmask)
    for r, i in zip(rows, cols, strict=True):
        for e, nb in ((i, i - 1), (i + 1, i + 2)):
            if not (0 <= e < coords.shape[2]):
                continue
            start = coords[r, :, e]
            if nb >= 0 and nb < coords.shape[2] and defined[r, nb]:
                direction = start[axis] - coords[r, axis, nb]
            else:
                direction = start[axis]
            if direction == 0.0 or not np.isfinite(direction):
                continue
            end = start.copy()
            end[axis] = edge_hi if direction > 0 else edge_lo
            segs_list.append(np.stack([start, end]))
            gid += 1
    if not segs_list:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    groups = np.arange(next_group, gid, dtype=np.int32)
    return np.stack(segs_list), groups


def _oscillation_bands(
    coords: np.ndarray,
    capped: np.ndarray,
    sx: float,
    sy: float,
    next_group: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Faster-than-a-pixel oscillations: one vertical spike per column."""
    if not capped.any():
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    segs_list: list[np.ndarray] = []
    gid = next_group
    starts = np.flatnonzero(capped & ~np.concatenate([[False], capped[:-1]]))
    ends = np.flatnonzero(capped & ~np.concatenate([capped[1:], [False]]))
    scale = np.array([sx, sy], dtype=np.float64).reshape(2, 1)
    for r in range(coords.shape[0]):
        for i0, i1 in zip(starts, ends, strict=True):
            pts = coords[r][:, i0 : i1 + 2] / scale  # (2, span) in pixels
            valid = np.isfinite(pts).all(axis=0)
            if not valid.any():
                continue
            col = np.floor(pts[0][valid]).astype(np.int64)
            ypx = pts[1][valid]
            ucol, inv = np.unique(col, return_inverse=True)
            ylo = np.full(ucol.size, np.inf)
            yhi = np.full(ucol.size, -np.inf)
            np.minimum.at(ylo, inv, ypx)
            np.maximum.at(yhi, inv, ypx)
            ok = np.isfinite(ylo) & np.isfinite(yhi) & (yhi > ylo)
            for c, lo, hi in zip(ucol[ok], ylo[ok], yhi[ok], strict=True):
                x = (float(c) + 0.5) * sx
                segs_list.append(
                    np.array([[x, lo * sy], [x, hi * sy]], dtype=np.float64)
                )
                gid += 1
    if not segs_list:
        return np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    groups = np.arange(next_group, gid, dtype=np.int32)
    return np.stack(segs_list), groups
