"""Fitting a ``y ~ model`` regression line (phase 7).

The caller (``ui/compute.py``) supplies closures so this module stays free
of the workspace:

* ``const(node)`` evaluates a constant sub-expression to a float;
* ``model_fn(values)`` evaluates the model AST with the given parameter
  values (scalars) and the data lists already present as samples, and
  returns one float per data row.

Linear models (every parameter only in sums and as a factor of terms
without other parameters) go to ``numpy.linalg.lstsq``; everything else
to ``scipy.optimize.least_squares`` from many start points.  Raises
``MathError`` with an Italian message for the user-facing failures.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .ast import (
    Binary,
    Call,
    CallOrMul,
    Compare,
    Name,
    Node,
    Num,
    Restrict,
    Unary,
    is_node,
    transform,
    walk,
)
from .errors import MathError

# One start point of all ones plus 20 log-uniform draws with random sign.
N_STARTS = 20
START_SEED = 20251228
START_LOG_RANGE = (-3.0, 3.0)


@dataclass
class RegressionFit:
    params: dict[str, float]
    r2: float | None
    rmse: float
    linear: bool


def strip_restrictions(node: Node) -> Node:
    """Drop ``{ ... }`` wrappers from the model body."""
    return transform(node, lambda n: n.expr if isinstance(n, Restrict) else n)


def _used_params(node: Any, params: frozenset[str]) -> set[str]:
    """Parameter names occurring anywhere below ``node``."""
    if node is None:
        return set()
    return {n.name for n in walk(node) if isinstance(n, Name) and n.name in params}


def is_linear(node: Node, params: frozenset[str]) -> bool:
    """True when every parameter only appears in sums and as a factor of
    terms that contain no other parameter (checked on the AST)."""

    def uses(n: Any) -> set[str]:
        return _used_params(n, params)

    def walk_linear(n: Any) -> bool:
        if n is None or isinstance(n, (Num, Name)):
            return True
        if isinstance(n, Unary):
            return walk_linear(n.operand)
        if isinstance(n, Restrict):
            return walk_linear(n.expr)
        if isinstance(n, Binary):
            if n.op in ("+", "-"):
                return walk_linear(n.left) and walk_linear(n.right)
            if n.op == "*":
                # A product is linear when at most one side uses parameters
                # (both sides would make m*b or m^2 terms).
                if uses(n.left) and uses(n.right):
                    return False
                return walk_linear(n.left) and walk_linear(n.right)
            if n.op == "/":
                # Dividing by a parameter is not linear; dividing by a
                # parameter-free term keeps the parameter a plain factor.
                return walk_linear(n.left) and not uses(n.right)
            if n.op == "^":
                if uses(n.left):
                    return False
                return walk_linear(n.right)
            return False
        if isinstance(n, (Call, CallOrMul)):
            # A parameter inside any function call makes the model nonlinear.
            return not uses(n) and all(walk_linear(a) for a in n.args)
        if isinstance(n, Compare):
            return False
        if is_node(n):
            # Every other node type: linear only if it hides no parameter.
            return not uses(n)
        return True

    return walk_linear(node)


def parameter_bounds(
    node: Node, params: frozenset[str], const: Callable[[Node], float]
) -> dict[str, tuple[float, float]]:
    """Constant restrictions like ``{b > 0}`` become ``(low, high)`` per
    parameter; ``-inf``/``inf`` when a side is missing."""
    bounds: dict[str, list[float]] = {}
    for n in walk(node):
        if not isinstance(n, Restrict) or not isinstance(n.condition, Compare):
            continue
        cond = n.condition
        if len(cond.ops) != 1:
            continue
        op = cond.ops[0]
        left, right = cond.operands
        pairs = [(left, right, True), (right, left, False)]
        for known, other, known_first in pairs:
            if not (isinstance(known, Name) and known.name in params):
                continue
            if _used_params(other, params) or _has_restriction(other):
                continue
            value = const(other)
            lo, hi = bounds.setdefault(known.name, [-np.inf, np.inf])
            greater = op in (">", ">=")
            if not known_first:
                greater = not greater  # ``value > b`` restricts the upper side
            if greater:
                lo = max(lo, value)
            else:
                hi = min(hi, value)
    return {name: (lo, hi) for name, (lo, hi) in bounds.items()}


def _has_restriction(node: Node) -> bool:
    return any(isinstance(n, Restrict) for n in walk(node))


def fit(
    model: Node,
    param_names: tuple[str, ...],
    y: np.ndarray,
    model_fn: Callable[[Mapping[str, float]], np.ndarray],
    bounds: Mapping[str, tuple[float, float]],
    cancel: Callable[[], None],
) -> RegressionFit:
    """Least-squares fit of ``model``; ``model_fn(values)`` returns one
    value per row with the given parameters substituted.  Rows where the
    observed ``y`` is not finite are excluded."""
    params = frozenset(param_names)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    finite = np.isfinite(y)
    y_clean = np.where(finite, y, 0.0)
    p = len(param_names)
    n = int(finite.sum())
    if p == 0:
        raise MathError("nessun parametro da determinare")
    if n < p:
        raise MathError(f"dati insufficienti: {n} valori per {p} parametri")

    if is_linear(model, params):
        fitted = _fit_linear(param_names, y_clean, finite, model_fn)
    else:
        fitted = _fit_nonlinear(param_names, y_clean, finite, model_fn, bounds, cancel)
    residuals = (y_clean - np.asarray(model_fn(fitted.params), dtype=np.float64))[finite]
    residuals = residuals[np.isfinite(residuals)]
    rmse = float(np.sqrt(np.mean(residuals**2))) if residuals.size else 0.0
    r2: float | None = None
    if fitted.linear and fitted.constant and n > 1:
        mean_y = float(np.mean(y_clean[finite]))
        ss_tot = float(np.sum((y_clean[finite] - mean_y) ** 2))
        if ss_tot > 0:
            r2 = 1.0 - float(np.sum(residuals**2)) / ss_tot
    return RegressionFit(params=fitted.params, r2=r2, rmse=rmse, linear=fitted.linear)


@dataclass
class _FitOut:
    params: dict[str, float]
    linear: bool
    constant: bool


def _fit_linear(
    param_names: tuple[str, ...],
    y_clean: np.ndarray,
    finite: np.ndarray,
    model_fn: Callable[[Mapping[str, float]], np.ndarray],
) -> _FitOut:
    """Model = base + sum p_i * col_i: the columns come from evaluating the
    model at each unit vector (linearity makes this exact)."""
    zero = {name: 0.0 for name in param_names}
    base = np.asarray(model_fn(zero), dtype=np.float64).reshape(-1)
    columns: list[np.ndarray] = []
    for name in param_names:
        values = dict(zero)
        values[name] = 1.0
        col = np.asarray(model_fn(values), dtype=np.float64).reshape(-1) - base
        columns.append(col)
    A = np.column_stack(columns)
    ok = finite & np.isfinite(A).all(axis=1) & np.isfinite(base)
    A_ok = A[ok]
    target = (y_clean - base)[ok]
    if A_ok.shape[0] < A_ok.shape[1] or np.linalg.matrix_rank(A_ok) < A_ok.shape[1]:
        raise MathError("matrice singolare: i dati non determinano i parametri")
    solution, *_ = np.linalg.lstsq(A_ok, target, rcond=None)
    if not np.isfinite(solution).all():
        raise MathError("matrice singolare: i dati non determinano i parametri")
    params = dict(zip(param_names, (float(v) for v in solution)))
    constant = any(
        np.all(np.abs(col[ok] - 1.0) < 1e-9) for col in columns if col[ok].size
    )
    return _FitOut(params=params, linear=True, constant=bool(constant))


def _fit_nonlinear(
    param_names: tuple[str, ...],
    y_clean: np.ndarray,
    finite: np.ndarray,
    model_fn: Callable[[Mapping[str, float]], np.ndarray],
    bounds: Mapping[str, tuple[float, float]],
    cancel: Callable[[], None],
) -> _FitOut:
    low = np.array([bounds.get(name, (-np.inf, np.inf))[0] for name in param_names])
    high = np.array([bounds.get(name, (-np.inf, np.inf))[1] for name in param_names])
    starts: list[np.ndarray] = [np.ones(len(param_names))]
    rng = np.random.default_rng(START_SEED)
    for _ in range(N_STARTS):
        magnitude = 10.0 ** rng.uniform(*START_LOG_RANGE, size=len(param_names))
        signs = np.where(rng.random(len(param_names)) < 0.5, -1.0, 1.0)
        starts.append(magnitude * signs)

    def residual(values: np.ndarray) -> np.ndarray:
        out = np.asarray(
            model_fn(dict(zip(param_names, (float(v) for v in values)))),
            dtype=np.float64,
        ).reshape(-1)
        diff = y_clean - out
        return np.where(np.isfinite(diff) & finite, diff, 1e6)

    lo_vec = np.where(np.isfinite(low), low, -np.inf)
    hi_vec = np.where(np.isfinite(high), high, np.inf)
    best: tuple[float, np.ndarray] | None = None
    for start in starts:
        cancel()
        x0 = np.clip(
            start,
            np.where(np.isfinite(low), low, -1e12),
            np.where(np.isfinite(high), high, 1e12),
        )
        try:
            result = least_squares(residual, x0, bounds=(lo_vec, hi_vec), max_nfev=400)
        except (ValueError, FloatingPointError):
            continue
        if not np.isfinite(result.cost):
            continue
        if best is None or result.cost < best[0]:
            best = (float(result.cost), np.asarray(result.x, dtype=np.float64))
    if best is None:
        raise MathError("il modello non converge: prova valori iniziali diversi")
    params = dict(zip(param_names, (float(v) for v in best[1])))
    return _FitOut(params=params, linear=False, constant=False)
