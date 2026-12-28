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


def _pow(axis: np.ndarray, log: bool) -> np.ndarray:
    if not log:
        return np.asarray(axis, dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.power(10.0, np.asarray(axis, dtype=np.float64))


def _log_out(values: np.ndarray, log: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not log:
        return arr
    with np.errstate(all="ignore"):
        return np.where(arr > 0.0, np.log10(arr), np.nan)


def sample_parametric(
    fx: F,
    gy: F,
    t_lo: float,
    t_hi: float,
    sx: float,
    sy: float,
    cancel: Callable[[], bool] | None = None,
    log_x: bool = False,
    log_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``(f(t), g(t))`` for ``t`` in ``[t_lo, t_hi]``.

    On log axes refinement happens in ``log10`` space (uniform pixel
    steps); coordinates that are not positive are empty there.
    """

    def world(t: np.ndarray) -> np.ndarray:
        rows = _two_rows(fx(t), gy(t))
        rows = rows.copy()
        if log_x:
            rows[:, 0, :] = _log_out(rows[:, 0, :], True)
        if log_y:
            rows[:, 1, :] = _log_out(rows[:, 1, :], True)
        return rows

    t0 = np.linspace(t_lo, t_hi, INITIAL_SAMPLES, dtype=np.float64)
    segs, groups, t = refine(
        world, t0, sx, sy, extend=None, param_is_x=False, cancel=cancel
    )
    if segs.size and (log_x or log_y):
        segs = segs.copy()
        if log_x:
            segs[..., 0] = _pow(segs[..., 0], True)
        if log_y:
            segs[..., 1] = _pow(segs[..., 1], True)
    return segs, groups, t


def sample_polar(
    rf: F,
    t_lo: float,
    t_hi: float,
    sx: float,
    sy: float,
    cancel: Callable[[], bool] | None = None,
    angle_scale: float = 1.0,
    log_x: bool = False,
    log_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of ``r = f(theta)`` as a parametric curve ``(x, y)``.

    ``theta`` and the interval are in the user's angle unit; ``angle_scale``
    is the radians per unit (1.0 for radians).  Log axes work as in
    :func:`sample_parametric`.
    """

    def world(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            r = np.atleast_2d(np.asarray(rf(t), dtype=np.float64))
            rad = t * angle_scale
            cos_t = np.cos(rad)
            sin_t = np.sin(rad)
            x = r * cos_t[None, :]
            y = r * sin_t[None, :]
        rows = _two_rows(x, y)
        rows = rows.copy()
        if log_x:
            rows[:, 0, :] = _log_out(rows[:, 0, :], True)
        if log_y:
            rows[:, 1, :] = _log_out(rows[:, 1, :], True)
        return rows

    t0 = np.linspace(t_lo, t_hi, INITIAL_SAMPLES, dtype=np.float64)
    segs, groups, t = refine(
        world, t0, sx, sy, extend=None, param_is_x=False, cancel=cancel
    )
    if segs.size and (log_x or log_y):
        segs = segs.copy()
        if log_x:
            segs[..., 0] = _pow(segs[..., 0], True)
        if log_y:
            segs[..., 1] = _pow(segs[..., 1], True)
    return segs, groups, t


def polar_period(rf: F, samples: int = 64, angle_scale: float = 1.0) -> float | None:
    """One or two full turns in the user's unit when ``rf`` repeats there,
    else ``None``.

    Compares ``samples`` values of ``rf`` over one full turn shifted by the
    period; both ``NaN`` counts as equal.  Errors mean "unknown".
    """
    turn = 2.0 * math.pi / angle_scale

    def shift_matches(shift: float) -> bool:
        ts = np.linspace(0.0, turn, samples, endpoint=False)
        with np.errstate(all="ignore"):
            a = np.atleast_2d(np.asarray(rf(ts), dtype=np.float64))
            b = np.atleast_2d(np.asarray(rf(ts + shift), dtype=np.float64))
        a, b = np.broadcast_arrays(a, b)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-6, atol=1e-9)
        return bool(np.all(both_nan | close))

    try:
        if shift_matches(turn):
            return turn
        if shift_matches(2.0 * turn):
            return 2.0 * turn
    except Exception:
        return None
    return None
