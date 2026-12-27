"""Uniform sampling of explicit curves: ``y = f(x)`` and ``x = g(y)``.

Phase 4 uses a fixed grid of ``SAMPLES_PER_PX`` samples per physical pixel
plus a small margin outside the view; phase 5 will make this adaptive.

The result is a segment array ``(n, 2, 2)`` in *world* coordinates plus a
parallel ``groups`` array (int32): consecutive segments sharing a group
index form one polyline.  A segment is dropped when any endpoint is
``NaN`` or infinite, so the curve breaks exactly where it is undefined.
A list value ``(k, S)`` produces one polyline per element (families).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

SAMPLES_PER_PX = 2
MARGIN_PX = 2.0


def sample_uniform_y(
    f: Callable[[np.ndarray], np.ndarray],
    x_lo: float,
    x_hi: float,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Segments of ``y = f(x)`` for ``x`` uniform in ``[x_lo, x_hi]``."""
    par = np.linspace(x_lo, x_hi, max(int(n_samples), 2), dtype=np.float64)
    with np.errstate(all="ignore"):
        dep = np.asarray(f(par), dtype=np.float64)
    return _polyline_segments(par, dep)


def sample_uniform_x(
    f: Callable[[np.ndarray], np.ndarray],
    y_lo: float,
    y_hi: float,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Segments of ``x = f(y)`` for ``y`` uniform in ``[y_lo, y_hi]``."""
    par = np.linspace(y_lo, y_hi, max(int(n_samples), 2), dtype=np.float64)
    with np.errstate(all="ignore"):
        dep = np.asarray(f(par), dtype=np.float64)
    return _polyline_segments(par, dep, param_is_x=False)


def _polyline_segments(
    par: np.ndarray, dep: np.ndarray, *, param_is_x: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Parameter/dependent arrays ``(S,)`` or ``(k, S)`` to world segments."""
    if dep.ndim == 0:
        dep = dep.reshape(1)
    if dep.ndim == 1:
        dep = dep.reshape(1, -1)
    if par.ndim != 1 or dep.shape[-1] != par.shape[0]:
        return np.zeros((0, 2, 2), np.float64), np.zeros(0, np.int32)
    rows = dep.shape[0]
    if rows == 0 or par.shape[0] < 2:
        return np.zeros((0, 2, 2), np.float64), np.zeros(0, np.int32)

    par2 = np.broadcast_to(par.reshape(1, -1), (rows, par.shape[0]))
    if param_is_x:
        pts = np.stack([par2, dep], axis=-1)  # (k, S, 2)
    else:
        pts = np.stack([dep, par2], axis=-1)

    segs = np.stack([pts[:, :-1], pts[:, 1:]], axis=2)  # (k, S-1, 2, 2)
    finite = np.isfinite(segs).all(axis=(2, 3))  # both endpoints finite
    groups = np.repeat(np.arange(rows, dtype=np.int32), segs.shape[1])
    keep = finite.reshape(-1)
    return segs.reshape(-1, 2, 2)[keep], groups[keep]
