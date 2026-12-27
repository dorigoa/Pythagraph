"""Numerical derivative and integral (phase 3 stopgaps).

Phase 9 will replace both, so they are isolated here.  Derivatives use
central differences with ``h = cbrt(eps) * max(1, |x|)``; integrals use
32-node Gauss-Legendre quadrature.  ``evaluate`` is injected by the
evaluator to avoid a circular import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from .errors import MathError
from .values import Value, number, numeric

if TYPE_CHECKING:
    from .ast import Node
    from .evaluator import Env

_DERIV_FN = Callable[["Node", "Env", str, int], Value]

_H_SCALE = np.cbrt(np.finfo(np.float64).eps)


def _wrap(data: np.ndarray) -> Value:
    return numeric(np.where(np.isfinite(data), data, np.nan))

_LEGENDRE = np.polynomial.legendre.leggauss(32)  # nodes, weights on [-1, 1]


def _base_array(env: "Env", var: str) -> np.ndarray:
    local = env.local.get(var)
    if local is not None:
        return local.data if isinstance(local, Value) else local
    sample = env.samples.get(var)
    if sample is None:
        raise MathError(f"per derivare serve un campione di {var}")
    return np.asarray(sample, dtype=np.float64)


def central_derivative(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
    order: int,
) -> Value:
    """Derivative of ``body`` with respect to ``var`` at the current points."""
    if order < 1:
        raise MathError("l'ordine della derivata deve essere almeno 1")
    x = _base_array(env, var)
    h = _H_SCALE * np.maximum(1.0, np.abs(x))

    def at(shift: float) -> Value:
        return _eval_shifted(evaluate, body, var, env, x + shift * h)

    if order == 1:
        with np.errstate(all="ignore"):
            out = (at(1.0).data - at(-1.0).data) / (2.0 * h)
        return _wrap(out)
    if order == 2:
        with np.errstate(all="ignore"):
            out = (at(1.0).data - 2.0 * at(0.0).data + at(-1.0).data) / (h * h)
        return _wrap(out)
    raise MathError("ordine di derivata supportato: 1 o 2")


def _eval_shifted(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
    x: np.ndarray,
) -> Value:
    return evaluate(body, env.child(local={var: number(x)}))


def gauss_integral(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
    low: Value,
    high: Value,
) -> Value:
    """Definite integral of ``body`` over ``var`` from ``low`` to ``high``."""
    from .values import expect_number

    a = np.broadcast_arrays(
        expect_number(low), expect_number(high)
    )
    nodes, weights = _LEGENDRE
    lo = np.minimum(a[0], a[1])
    hi = np.maximum(a[0], a[1])
    half = (hi - lo) / 2.0
    mid = (hi + lo) / 2.0
    acc: np.ndarray | None = None
    shape = np.broadcast(lo, hi).shape
    for t, w in zip(nodes, weights):
        xs = mid + half * t
        val = evaluate(body, env.child(local={var: numeric(np.broadcast_to(xs, shape))}))
        data = expect_number(val)
        with np.errstate(all="ignore"):
            term = w * data
        acc = term if acc is None else acc + term
        env.spend(term.size)
    with np.errstate(all="ignore"):
        out = half * acc if acc is not None else np.zeros(shape)
    return numeric(np.where(a[0] <= a[1], out, -out))
