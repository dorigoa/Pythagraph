"""Filled regions and borders for inequalities.

Pure-numerics helpers used by the UI thread's snapshot jobs (no Qt, no
AST): a *condition* is a callable mapping world points ``(N, 2)`` float64
to a bool mask.

* :func:`bands` fills between an explicit curve (already sampled as
  polylines) and one view edge with triangles.
* :func:`mask_grid` samples a general condition on cells of two physical
  pixels and returns an ``r8unorm``-ready 0/255 mask.
* :func:`clip_segments` cuts the pieces of a polyline that leave the
  region, closing the edge with bisections on the condition.
* :func:`border_keep` keeps the border segments that really separate
  filled from empty area (checking the condition at +-1.5 px along the
  normal), so borders inside a region are not drawn.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .chains import split_groups

Cond = Callable[[np.ndarray], np.ndarray]
Ffun = Callable[[np.ndarray, np.ndarray], np.ndarray]

CLIP_BISECTIONS = 10
BORDER_OFFSET_PX = 1.5


def _runs(groups: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous ``(start, end)`` index runs of equal group id."""
    n = int(groups.size)
    if n == 0:
        return []
    change = np.r_[True, groups[1:] != groups[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def bands(
    segs: np.ndarray, groups: np.ndarray, axis: int, edge: float
) -> np.ndarray:
    """Triangles between each polyline and ``edge``.

    ``axis`` is 1 for ``y OP g(x)`` (fills down to ``ymin`` or up to
    ``ymax``) and 0 for ``x OP g(y)`` (fills left or right).  Returns
    ``(m, 3, 2)`` world float64.
    """
    parts: list[np.ndarray] = []
    for start, end in _runs(groups):
        run = segs[start:end]
        if not np.isfinite(run).all():
            continue
        p0 = run[:, 0, :]
        p1 = run[:, 1, :]
        n = run.shape[0]
        fill = np.full(n, float(edge))
        if axis == 1:
            c1 = np.column_stack([p1[:, 0], fill])
            d0 = np.column_stack([p0[:, 0], fill])
        else:
            c1 = np.column_stack([fill, p1[:, 1]])
            d0 = np.column_stack([fill, p0[:, 1]])
        parts.append(np.stack([p0, p1, c1], axis=1))
        parts.append(np.stack([p0, c1, d0], axis=1))
    if not parts:
        return np.zeros((0, 3, 2))
    return np.concatenate(parts).astype(np.float64)


def mask_grid(
    cond: Cond,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    width_px: int,
    height_px: int,
    log_x: bool = False,
    log_y: bool = False,
    cell_px: float = 2.0,
) -> np.ndarray:
    """Condition sampled at the center of ``cell_px``-sized square cells.

    Row 0 is the top of the view.  Returns ``(h, w)`` uint8 with 0/255;
    the default 2-px cells are the fill mask, wider cells (phase 12b) the
    coarse "always true / never true" state check.  On a logarithmic axis
    the cell centers are uniform in ``log10`` space (one step is one pixel
    on screen); ``cx`` / ``cy`` stay world centers and are converted
    inside.
    """
    mw = max(int(math.ceil(width_px / cell_px)), 1)
    mh = max(int(math.ceil(height_px / cell_px)), 1)
    px = (np.arange(mw, dtype=np.float64) + 0.5) * cell_px
    py = (np.arange(mh, dtype=np.float64) + 0.5) * cell_px
    xs = cx + (px - width_px / 2.0) * sx
    ys = cy - (py - height_px / 2.0) * sy
    if log_x:
        with np.errstate(all="ignore"):
            xs = np.power(10.0, math.log10(cx) + (px - width_px / 2.0) * sx)
    if log_y:
        with np.errstate(all="ignore"):
            ys = np.power(10.0, math.log10(cy) - (py - height_px / 2.0) * sy)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    inside = np.asarray(cond(pts), dtype=bool).reshape(mh, mw)
    return (inside.astype(np.uint8)) * 255


def clip_segments(
    segs: np.ndarray,
    groups: np.ndarray,
    cond: Cond,
    steps: int = CLIP_BISECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the part of every segment where ``cond`` holds.

    Segments fully outside are dropped; straddling ones are shortened
    with ``steps`` vectorized bisections.  Output preserves the input
    order and direction; a path cut in the middle becomes two groups.
    """
    n = int(segs.shape[0])
    if n == 0:
        return segs, groups
    flat = segs.reshape(-1, 2)
    inside = np.asarray(cond(flat), dtype=bool).reshape(n, 2)
    c0, c1 = inside[:, 0], inside[:, 1]
    both = c0 & c1
    straddle = c0 ^ c1
    if straddle.any():
        s = segs[straddle]
        left_ok = c0[straddle]
        pa = np.where(left_ok[:, None], s[:, 0, :], s[:, 1, :])
        pb = np.where(left_ok[:, None], s[:, 1, :], s[:, 0, :])
        m = pa
        for _ in range(steps):
            m = 0.5 * (pa + pb)
            ok = np.asarray(cond(m), dtype=bool)
            pa = np.where(ok[:, None], m, pa)
            pb = np.where(ok[:, None], pb, m)
        clipped = segs.copy()
        clipped[straddle] = np.where(
            left_ok[:, None, None],
            np.stack([pa, m], axis=1),
            np.stack([m, pa], axis=1),
        )
    else:
        clipped = segs
    keep = both | straddle
    return clipped[keep], split_groups(groups, keep)


def border_keep(
    segs: np.ndarray,
    cond: Cond,
    F: Ffun,
    sx: float,
    sy: float,
    offset_px: float = BORDER_OFFSET_PX,
) -> np.ndarray:
    """Border segments adjacent to the region on exactly one side.

    The normal comes from the numerical gradient of ``F`` (the border's
    implicit function); the full condition is sampled at ``offset_px``
    on both sides, in physical pixels along the normal.
    """
    n = int(segs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=bool)
    mid = 0.5 * (segs[:, 0, :] + segs[:, 1, :])
    hx, hy = float(sx), float(sy)
    with np.errstate(all="ignore"):
        gx = (F(mid[:, 0] + hx, mid[:, 1]) - F(mid[:, 0] - hx, mid[:, 1])) / (2.0 * hx)
        gy = (F(mid[:, 0], mid[:, 1] + hy) - F(mid[:, 0], mid[:, 1] - hy)) / (2.0 * hy)
        nx_ = gx * sx
        ny_ = gy * sy
        norm = np.hypot(nx_, ny_)
        usable = np.isfinite(norm) & (norm > 1e-300)
        ux = np.where(usable, nx_ / np.where(norm > 0, norm, 1.0), 0.0)
        uy = np.where(usable, ny_ / np.where(norm > 0, norm, 1.0), 0.0)
        wx = ux * offset_px * sx
        wy = uy * offset_px * sy
    a = np.asarray(cond(mid + np.column_stack([wx, wy])), dtype=bool)
    b = np.asarray(cond(mid - np.column_stack([wx, wy])), dtype=bool)
    return np.where(usable, a != b, True)
