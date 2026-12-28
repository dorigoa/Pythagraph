"""Adaptive sampling of parametric ``(f(t), g(t))`` and polar ``r(theta)``.

Both use the shared refinement of :mod:`.adaptive`: chord distance in
pixels, level limits, edge bisections and jump breaks (no vertical
prolongation: a parametric branch can escape in any direction).  The
initial grid is 512 values over the parameter interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .adaptive import refine

INITIAL_SAMPLES = 512
F = Callable[[np.ndarray], np.ndarray]


def _two_rows(
    a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Two ``(S,)`` or ``(k, S)`` arrays to ``(k, 2, S)`` broadcast."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    n = max(a.shape[0], b.shape[0])
    if a.shape[0] not in (1, n) or b.shape[0] not in (1, n):
        n = min(a.shape[0], b.shape[0])
        a, b = a[:n], b[:n]
    a = np.broadcast_to(a, (n, a.shape[1]))
    b = np.broadcast_to(b, (n, b.shape[1]))
    return np.stack([a, b], axis=1)


def sample_parametric(
    fx: F,
    gy: F,
    t_lo: float,
    t_hi: float,
    sx: float,
    sy: float,
    cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``(f(t), g(t))`` for ``t`` in ``[t_lo, t_hi]``."""

    def world(t: np.ndarray) -> np.ndarray:
        return _two_rows(fx(t), gy(t))

    t0 = np.linspace(t_lo, t_hi, INITIAL_SAMPLES, dtype=np.float64)
    return refine(world, t0, sx, sy, extend=None, param_is_x=False, cancel=cancel)


def sample_polar(
    rf: F,
    t_lo: float,
    t_hi: float,
    sx: float,
    sy: float,
    cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``r = f(theta)`` as a parametric curve ``(x, y)``."""

    def world(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            r = np.atleast_2d(np.asarray(rf(t), dtype=np.float64))
            cos_t = np.cos(t)
            sin_t = np.sin(t)
            x = r * cos_t[None, :]
            y = r * sin_t[None, :]
        return _two_rows(x, y)

    t0 = np.linspace(t_lo, t_hi, INITIAL_SAMPLES, dtype=np.float64)
    return refine(world, t0, sx, sy, extend=None, param_is_x=False, cancel=cancel)


def polar_period(rf: F, samples: int = 64) -> float | None:
    """``2*pi`` or ``4*pi`` when ``rf`` repeats there, else ``None``.

    Compares ``samples`` values of ``rf`` on ``[0, 2*pi)`` shifted by the
    period; both ``NaN`` counts as equal.  Errors mean "unknown".
    """

    def shift_matches(shift: float) -> bool:
        ts = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
        with np.errstate(all="ignore"):
            a = np.atleast_2d(np.asarray(rf(ts), dtype=np.float64))
            b = np.atleast_2d(np.asarray(rf(ts + shift), dtype=np.float64))
        a, b = np.broadcast_arrays(a, b)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-6, atol=1e-9)
        return bool(np.all(both_nan | close))

    try:
        if shift_matches(2.0 * math.pi):
            return 2.0 * math.pi
        if shift_matches(4.0 * math.pi):
            return 4.0 * math.pi
    except Exception:
        return None
    return None
