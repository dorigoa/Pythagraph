"""Probability distributions and statistical-plot geometry (phase 7).

Pure NumPy/SciPy: no Qt, no wgpu.  ``DIST_FUNCTIONS`` maps the reserved
language names to the ``scipy.stats`` objects and to the scipy keyword
names of their parameters.  Plot functions collapse a ``(k, S)`` list to
world geometry: histogram bars and boxplot strokes as polyline segments,
dotplot stacks as scatter points.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats as sstats

from .errors import MathError

# language name -> (scipy frozen generator, parameter keywords)
DIST_FUNCTIONS: dict[str, tuple[object, tuple[str, ...]]] = {
    "normal": (sstats.norm, ("loc", "scale")),
    "uniform": (sstats.uniform, ("loc", "scale")),
    "binomial": (sstats.binom, ("n", "p")),
    "poisson": (sstats.poisson, ("mu",)),
    "tdist": (sstats.t, ("df",)),
}


def _generator(name: str, params: dict[str, np.ndarray]):
    """Frozen scipy generator, or its unfrozen form when parameters are
    still arrays of the sample axis (evaluated one column at a time)."""
    dist, keywords = DIST_FUNCTIONS[name]
    missing = [key for key in keywords if key not in params]
    if missing:
        raise MathError(f"parametri mancanti per la distribuzione: {name}")
    values = [np.asarray(params[key], dtype=np.float64) for key in keywords]
    sizes = {int(np.size(v)) for v in values}
    if sizes - {1}:
        raise MathError("i parametri di una distribuzione sono numeri singoli")
    kwargs = {key: float(np.asarray(v).reshape(-1)[0]) for key, v in zip(keywords, values)}
    return dist(**kwargs)


def dist_pdf(name: str, params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    gen = _generator(name, params)
    with np.errstate(all="ignore"):
        out = np.asarray(gen.pdf(x), dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


def dist_cdf(name: str, params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    gen = _generator(name, params)
    with np.errstate(all="ignore"):
        out = np.asarray(gen.cdf(x), dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


def dist_random(
    name: str, params: dict[str, np.ndarray], n: int, rng: np.random.Generator
) -> np.ndarray:
    gen = _generator(name, params)
    with np.errstate(all="ignore"):
        out = np.asarray(gen.rvs(size=n, random_state=rng), dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


def _finite_column(data: np.ndarray) -> np.ndarray:
    """Finite entries of a ``(k, S)`` list, column 0 (S == 1 for lists)."""
    flat = np.asarray(data, dtype=np.float64).reshape(-1)
    return flat[np.isfinite(flat)]


def histogram_geometry(data: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bars of ``width`` covering the data: each bar is one polyline group
    (left edge, top, right edge) from ``y = 0`` to the bin count."""
    vals = _finite_column(data)
    if not np.isfinite(width) or width <= 0 or vals.size == 0:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    lo, hi = float(vals.min()), float(vals.max())
    edges = np.arange(lo, hi + width, width)
    if edges.size < 2:
        edges = np.array([lo, lo + width])
    counts, _ = np.histogram(vals, bins=edges)
    segs: list[list[float]] = []
    groups: list[int] = []
    for index in range(edges.size - 1):
        count = float(counts[index])
        if count <= 0:
            continue
        x0, x1 = float(edges[index]), float(edges[index + 1])
        segs.append([[x0, 0.0], [x0, count]])
        segs.append([[x0, count], [x1, count]])
        segs.append([[x1, count], [x1, 0.0]])
        groups.extend([index] * 3)
    return (
        np.zeros((0, 2)),
        np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2),
        np.asarray(groups, dtype=np.int32),
    )


def dotplot_geometry(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dots stacked at ``x = value``; the k-th copy of a value sits at
    ``y = k``.  Values equal within a relative tolerance share a stack."""
    vals = _finite_column(data)
    if vals.size == 0:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    order = np.sort(vals)
    tol = 1e-12 * max(float(np.max(np.abs(order))), 1.0)
    points: list[tuple[float, float]] = []
    run: list[float] = [float(order[0])]
    for value in order[1:]:
        if abs(value - run[-1]) <= tol:
            run.append(float(value))
        else:
            _push_stack(points, run)
            run = [float(value)]
    _push_stack(points, run)
    return (
        np.asarray(points, dtype=np.float64).reshape(-1, 2),
        np.zeros((0, 2, 2)),
        np.zeros(0, np.int32),
    )


def _push_stack(points: list[tuple[float, float]], run: list[float]) -> None:
    value = float(np.mean(run))
    for level in range(len(run)):
        points.append((value, float(level + 1)))


def boxplot_geometry(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tukey boxplot on ``y = 0``: box from Q1 to Q3 with the median line,
    whiskers to the last points inside 1.5 IQR, outliers as dots."""
    vals = _finite_column(data)
    if vals.size == 0:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, np.int32)
    q1, med, q3 = np.quantile(vals, (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = vals[(vals >= lo_fence) & (vals <= hi_fence)]
    outliers = vals[(vals < lo_fence) | (vals > hi_fence)]
    whisk_lo = float(inside.min()) if inside.size else float(q1)
    whisk_hi = float(inside.max()) if inside.size else float(q3)
    half = max(0.18 * iqr, 1e-9)
    segs = [
        [[q1, -half], [q1, half]],
        [[q1, half], [q3, half]],
        [[q3, half], [q3, -half]],
        [[q3, -half], [q1, -half]],
        [[med, -half], [med, half]],
        [[whisk_lo, 0.0], [q1, 0.0]],
        [[whisk_lo, -half * 0.6], [whisk_lo, half * 0.6]],
        [[q3, 0.0], [whisk_hi, 0.0]],
        [[whisk_hi, -half * 0.6], [whisk_hi, half * 0.6]],
    ]
    groups = [0, 1, 1, 1, 2, 3, 3, 4, 4]
    points = np.column_stack([outliers, np.zeros(outliers.size)])
    return (
        points.astype(np.float64).reshape(-1, 2),
        np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2),
        np.asarray(groups, dtype=np.int32),
    )


# language name -> geometry function (``histogram`` takes a width)
PLOT_FUNCTIONS: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "histogram": histogram_geometry,
    "dotplot": dotplot_geometry,
    "boxplot": boxplot_geometry,
}
