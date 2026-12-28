"""Adaptive sampling of explicit curves: ``y = f(x)`` and ``x = g(y)``.

The initial grid has one sample every ``PX_PER_SAMPLE`` pixels, anchored to
integer multiples of the step in world coordinates so the curve does not
"shimmer" while the view pans; the view edges and the endpoints of constant
restrictions (``sqrt(x) {x >= 0}``) are added as extra samples.  Refinement,
asymptote handling and oscillation bands live in :mod:`.adaptive`.

Results are segments ``(n, 2, 2)`` in *world* float64 coordinates plus a
``groups`` array (int32): consecutive segments sharing a group form one
polyline.  A list value ``(k, S)`` produces one family of polylines.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .adaptive import MARGIN_PX, PX_PER_SAMPLE, refine

__all__ = ["MARGIN_PX", "PX_PER_SAMPLE", "sample_explicit_x", "sample_explicit_y"]

F = Callable[[np.ndarray], np.ndarray]


def _anchored_grid(
    lo: float, hi: float, step: float, anchors: tuple[float, ...]
) -> np.ndarray:
    """Multiples of ``step`` inside ``[lo, hi]`` plus edges and anchors."""
    parts = [np.array([lo, hi], dtype=np.float64)]
    if math.isfinite(step) and step > 0.0 and math.isfinite(lo) and math.isfinite(hi):
        k0 = math.ceil(lo / step - 1e-9)
        k1 = math.floor(hi / step + 1e-9)
        if k1 >= k0:
            parts.append(np.arange(k0, k1 + 1, dtype=np.float64) * step)
    extra = [a for a in anchors if math.isfinite(a) and lo <= a <= hi]
    if extra:
        parts.append(np.asarray(extra, dtype=np.float64))
    return np.unique(np.concatenate(parts))


def _pow(axis: np.ndarray, log: bool) -> np.ndarray:
    """Axis coordinate back to world (``10**axis`` on a log axis)."""
    if not log:
        return np.asarray(axis, dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.power(10.0, np.asarray(axis, dtype=np.float64))


def _log_out(values: np.ndarray, log: bool) -> np.ndarray:
    """World values to axis values: non-positive become ``NaN`` (empty)."""
    arr = np.asarray(values, dtype=np.float64)
    if not log:
        return arr
    with np.errstate(all="ignore"):
        return np.where(arr > 0.0, np.log10(arr), np.nan)


def _to_world(
    segs: np.ndarray, log_x: bool, log_y: bool
) -> np.ndarray:
    if not (log_x or log_y) or segs.size == 0:
        return segs
    out = segs.copy()
    if log_x:
        out[..., 0] = _pow(out[..., 0], True)
    if log_y:
        out[..., 1] = _pow(out[..., 1], True)
    return out


def sample_explicit_y(
    f: F,
    x_lo: float,
    x_hi: float,
    sx: float,
    sy: float,
    ymin: float,
    ymax: float,
    anchors: tuple[float, ...] = (),
    cancel: Callable[[], bool] | None = None,
    log_x: bool = False,
    log_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``y = f(x)``; ``f`` returns ``(S,)`` or ``(k, S)``.

    ``ymin``/``ymax`` are the visible y edges (axis units when log) used to
    prolong the branches around asymptotes.  With ``log_x``/``log_y`` the
    bounds, the grid and ``anchors`` are in ``log10`` space (uniform pixel
    steps) and the result is converted back to world; y values ``<= 0`` on
    a log axis are empty.
    """

    def world(t: np.ndarray) -> np.ndarray:
        y = np.asarray(f(_pow(t, log_x)), dtype=np.float64)
        y = y.reshape(1, -1) if y.ndim == 1 else y
        v = _log_out(y, log_y)
        return np.stack([np.broadcast_to(t, v.shape), v], axis=1)

    t0 = _anchored_grid(x_lo, x_hi, PX_PER_SAMPLE * sx, anchors)
    segs, groups, t = refine(
        world, t0, sx, sy, extend=(1, ymin, ymax), param_is_x=True,
        dep_axis=1, cancel=cancel,
    )
    return _to_world(segs, log_x, log_y), groups, _pow(t, log_x)


def sample_explicit_x(
    g: F,
    y_lo: float,
    y_hi: float,
    sx: float,
    sy: float,
    xmin: float,
    xmax: float,
    anchors: tuple[float, ...] = (),
    cancel: Callable[[], bool] | None = None,
    log_y: bool = False,
    log_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``x = g(y)``; mirror image of :func:`sample_explicit_y`."""

    def world(t: np.ndarray) -> np.ndarray:
        x = np.asarray(g(_pow(t, log_y)), dtype=np.float64)
        x = x.reshape(1, -1) if x.ndim == 1 else x
        u = _log_out(x, log_x)
        return np.stack([u, np.broadcast_to(t, u.shape)], axis=1)

    t0 = _anchored_grid(y_lo, y_hi, PX_PER_SAMPLE * sy, anchors)
    segs, groups, t = refine(
        world, t0, sx, sy, extend=(0, xmin, xmax), param_is_x=False,
        dep_axis=0, cancel=cancel,
    )
    return _to_world(segs, log_x, log_y), groups, _pow(t, log_y)
