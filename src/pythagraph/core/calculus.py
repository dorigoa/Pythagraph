"""Accurate integrals and the numeric derivative fallback (phase 9).

Integrals use adaptive Gauss-Kronrod 7-15: refinement is vectorized over
intervals, and samples are processed in small blocks that share the
vectorized loop.  Infinite limits are mapped with ``t = u / (1 - u^2)``
(or its one-sided variant); swapped limits flip the sign.  Samples that
converge slowly fall back to a tanh-sinh (double exponential) rule, good
with integrable endpoint singularities like ``1/sqrt(t)``.  A sample that
still does not converge becomes ``NaN``; when no sample converges a
``MathError`` is raised, so a divergent integral never shows a wrong
number.

When the integrand does not depend on x and the upper limit is a sorted
array of samples (``y = int(t=0, x, f(t))``), each consecutive pair is
integrated once and the results are summed, instead of restarting the
whole integral at every sample.

The derivative fallback is a central-difference stencil refined by one
Richardson extrapolation, for orders 1 to 4.  ``evaluate`` is injected
by the evaluator to avoid a circular import.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from .errors import MathError
from .values import Value, expect_number, number, numeric

if TYPE_CHECKING:
    from .ast import Node
    from .evaluator import Env

TOL_ABS = 1e-12
TOL_REL = 1e-10
MAX_INTERVALS = 2_000  # subdivision budget per sample
BLOCK = 8  # samples evaluated together
_DE_LEVELS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)

# Gauss-Kronrod 7-15 rule (QUADPACK) on [-1, 1].
_XGK = np.array(
    [
        0.9914553714702032906, 0.9491079123427585245,
        0.8648644233597690728, 0.7415311855993944399,
        0.5860872354676911303, 0.4058451513773971669,
        0.2077849550078984681,
    ],
    dtype=np.float64,
)
_WGK = np.array(
    [
        0.0229353220105292243, 0.0630920926299785533,
        0.1047900103222501524, 0.1406532597155259187,
        0.1690047266392679028, 0.1903505780647854099,
        0.2044329400752988536,
    ],
    dtype=np.float64,
)
_W7 = np.array(
    [0.1294849661688696932, 0.2797053914892776679,
     0.3818300505051189449, 0.4179591836734693878],
    dtype=np.float64,
)
# Full 15-point vectors: nodes descending, weights aligned.
NODES = np.concatenate([_XGK, [0.0], -_XGK[::-1]])
W15 = np.concatenate([_WGK, [0.2094821410847278281], _WGK[::-1]])
W7 = np.zeros(15)
W7[[1, 3, 5, 7, 9, 11, 13]] = [_W7[0], _W7[1], _W7[2], _W7[3],
                                _W7[2], _W7[1], _W7[0]]

# Central-difference stencils: offsets and coefficients divided by h**order.
_STENCILS: dict[int, tuple[np.ndarray, np.ndarray]] = {
    1: (np.array([-1.0, 1.0]), np.array([-0.5, 0.5])),
    2: (np.array([-1.0, 0.0, 1.0]), np.array([1.0, -2.0, 1.0])),
    3: (np.array([-2.0, -1.0, 1.0, 2.0]),
        np.array([-0.5, 1.0, -1.0, 0.5])),
    4: (np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        np.array([1.0, -4.0, 6.0, -4.0, 1.0])),
}


# -- integrand evaluation --------------------------------------------------


def _make_evaluator(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
) -> Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray]:
    """Return ``t`` of shape ``(M, B)`` to integrand values ``(k, M, B)``.

    The block samples are tiled along the evaluator's sample axis so that
    list-valued integrands keep their (rows, samples) convention.
    """

    def eval_t(t: np.ndarray, samples: dict[str, np.ndarray]) -> np.ndarray:
        from .evaluator import Env as EnvCls

        m, b = t.shape
        flat = t.reshape(-1)
        tiled = {name: np.tile(data, m) for name, data in samples.items()}
        sub = EnvCls(
            tiled, env.globals, {var: number(flat)},
            np.ones(flat.shape, dtype=bool), env.state, env.rng,
        )
        data = np.asarray(expect_number(evaluate(body, sub)), dtype=np.float64)
        if data.ndim == 0:
            return np.full((1, m, b), float(data))
        if data.ndim == 1:
            return data.reshape(1, m, b)
        return data.reshape(data.shape[0], m, b)

    return eval_t


def _transform(
    kind: int, a: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map u-grid ``(M, B)`` to t and Jacobian for the limit kind.

    Kind 0: finite ``t = u``; 1: whole line ``t = u / (1 - u^2)``;
    2: ``[a, inf)``; 3: ``(-inf, a]`` with ``t = a +/- (1 + u) / (1 - u)``.
    """
    if kind == 0:
        return u, np.ones_like(u)
    with np.errstate(all="ignore"):
        if kind == 1:
            den = 1.0 - u * u
            t = u / den
            w = (1.0 + u * u) / (den * den)
            return t, np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        s = (u + 1.0) / (1.0 - u)
        w = 2.0 / (1.0 - u) ** 2
    t = a[None, :] + s if kind == 2 else a[None, :] - s
    return t, w


# -- adaptive Gauss-Kronrod --------------------------------------------------


def _adaptive_block(
    eval_nodes: Callable[[np.ndarray], np.ndarray],
    lo0: np.ndarray,
    hi0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate over ``(lo0[s], hi0[s])`` for ``s`` in ``range(B)``.

    Returns ``(sums, slow)`` with sums of shape ``(k, B)``: converged
    intervals are accumulated and dropped, the others are split in two
    each round as vectors.  ``slow[s]`` marks samples out of budget.
    """
    b = lo0.shape[0]
    los = lo0[None, :].astype(np.float64).copy()
    his = hi0[None, :].astype(np.float64).copy()
    acc: np.ndarray | None = None
    slow = np.zeros(b, dtype=bool)
    ever = np.zeros(b, dtype=bool)
    used = np.zeros(b, dtype=np.int64)
    for round_index in range(40):
        if not np.isfinite(los).any():
            break
        m = los.shape[0]
        mid = 0.5 * (los + his)
        half = 0.5 * (his - los)
        t = mid[None, :, :] + NODES[:, None, None] * half[None, :, :]
        with np.errstate(all="ignore"):
            vals = eval_nodes(t)  # (k, 15*m, B)
            k = vals.shape[0]
            v = vals.reshape(k, 15, m, b)
            i15 = np.einsum("n,knmb->kmb", W15, v)
            i7 = np.einsum("n,knmb->kmb", W7, v)
            err = np.abs(i15 - i7) * np.abs(half)
        tol = np.maximum(TOL_ABS, TOL_REL * np.abs(i15))
        good = np.all(
            np.isfinite(err) & (err <= tol) & np.isfinite(i15), axis=0
        )  # (m, B)
        if acc is None:
            acc = np.zeros((k, b))
        acc += np.sum(
            np.where(
                good[None], np.nan_to_num(i15, nan=0.0, posinf=0.0, neginf=0.0), 0.0
            ),
            axis=1,
        )
        ever |= np.any(good, axis=0)
        bad = ~good & np.isfinite(los) & np.isfinite(his)
        nsplit = np.sum(bad, axis=0)
        cols_bad = nsplit > 0
        if not cols_bad.any():
            break
        slow |= cols_bad & (used + nsplit > MAX_INTERVALS)
        # Nothing accumulated after a few rounds: pole or gap, let DE try.
        hopeless = cols_bad & ~slow & ~ever & (round_index >= 4)
        slow |= hopeless
        live = cols_bad & ~slow
        if not live.any():
            break
        used += np.where(live, nsplit, 0)
        split = bad & live[None, :]
        rows, cols = np.nonzero(split)
        slots = np.cumsum(split, axis=0) - 1
        maxn = int(nsplit[live].max())
        new_lo = np.full((2 * maxn, b), np.nan)
        new_hi = np.full((2 * maxn, b), np.nan)
        r = 2 * slots[rows, cols]
        new_lo[r, cols] = los[rows, cols]
        new_hi[r, cols] = mid[rows, cols]
        new_lo[r + 1, cols] = mid[rows, cols]
        new_hi[r + 1, cols] = his[rows, cols]
        los, his = new_lo, new_hi
    if acc is None:
        acc = np.zeros((1, b))
    return acc, slow


def _tanh_sinh(
    eval_nodes: Callable[[np.ndarray], np.ndarray],
    lo0: np.ndarray,
    hi0: np.ndarray,
) -> np.ndarray:
    """Double-exponential rule over ``(lo0[s], hi0[s])``; NaN when two
    consecutive levels disagree (divergent integrals)."""
    b = lo0.shape[0]
    mid = 0.5 * (lo0 + hi0)
    half = 0.5 * (hi0 - lo0)
    res: np.ndarray | None = None
    prev: np.ndarray | None = None
    conv = np.zeros(b, dtype=bool)
    out = np.zeros((1, b))
    for h in _DE_LEVELS:
        j = max(int(3.2 / h), 2)
        ts = np.arange(-j, j + 1, dtype=np.float64) * h
        with np.errstate(all="ignore"):
            sh = np.sinh(ts)
            phi = np.tanh(0.5 * math.pi * sh)
            w = 0.5 * math.pi * np.cosh(ts) / np.cosh(0.5 * math.pi * sh) ** 2
        u = mid[None, :] + half[None, :] * phi[:, None]
        with np.errstate(all="ignore"):
            vals = eval_nodes(u)  # (k, M, B)
            prod = np.nan_to_num(w[None, :, None] * vals, nan=0.0, posinf=0.0, neginf=0.0)
            out = (h * half)[None, :] * np.sum(prod, axis=1)
        if prev is not None:
            with np.errstate(all="ignore"):
                ok = (
                    np.isfinite(out)
                    & np.isfinite(prev)
                    & (np.abs(out - prev) <= TOL_ABS + TOL_REL * np.abs(out))
                )
            if res is None:
                res = np.full(out.shape, np.nan)
            res[:, ok] = out[:, ok]
            conv |= ok
        prev = out
        if conv.all():
            break
    if res is None:
        res = np.full(out.shape, np.nan)
    return res


def _run_block(
    eval_t: Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray],
    samples: dict[str, np.ndarray],
    kind: int,
    cols: np.ndarray,
    lo_u: np.ndarray,
    hi_u: np.ndarray,
    param: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sub = {
        name: np.take(data, cols, axis=data.ndim - 1)
        for name, data in samples.items()
    }

    def eval_nodes(t: np.ndarray) -> np.ndarray:
        tt, w = _transform(kind, param, t)
        return eval_t(tt, sub) * w[None, :, :]

    acc, slow = _adaptive_block(eval_nodes, lo_u, hi_u)
    if slow.any():
        acc[:, slow] = _tanh_sinh(eval_nodes, lo_u[slow], hi_u[slow])
    return acc, slow


# -- cumulative fast path ----------------------------------------------------


def _try_cumulative(
    eval_t: Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray],
    body: "Node",
    var: str,
    lo: np.ndarray,
    hi: np.ndarray,
    env: "Env",
) -> np.ndarray | None:
    """Sum consecutive intervals when ``low`` is constant, ``high`` is a
    sorted sample array and the integrand only mentions ``var``."""
    from .classify import free_names
    from .names import CONSTANTS

    n = lo.size
    if n <= 2:
        return None
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return None
    if not (np.all(lo == lo[0]) and np.isfinite(lo[0])):
        return None
    d = np.diff(hi)
    if not (np.all(d > 0) or np.all(d < 0)):
        return None
    if not free_names(body) <= {var} | set(CONSTANTS):
        return None

    dummy = {name: np.arange(n, dtype=np.float64) for name in env.samples}

    def eval_nodes(t: np.ndarray) -> np.ndarray:
        return eval_t(t, dummy)

    a0 = float(lo[0])
    order = np.argsort(hi, kind="stable")
    ps = hi[order]
    seg, slow_s = _adaptive_block(eval_nodes, ps[:-1].copy(), ps[1:].copy())
    if slow_s.any():
        seg[:, slow_s] = _tanh_sinh(eval_nodes, ps[:-1][slow_s], ps[1:][slow_s])
    base, slow_b = _adaptive_block(
        eval_nodes,
        np.array([min(a0, float(ps[0]))]),
        np.array([max(a0, float(ps[0]))]),
    )
    sign = -1.0 if a0 > ps[0] else 1.0
    if slow_b.any():
        base[:] = np.nan
    csum = np.cumsum(seg, axis=1)
    sorted_c = sign * base + np.concatenate(
        [np.zeros((seg.shape[0], 1)), csum], axis=1
    )[:, : ps.size]
    out = np.full((seg.shape[0], n), np.nan)
    out[:, order] = sorted_c
    return out


# -- public API --------------------------------------------------------------


def kronrod_integral(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
    low: Value,
    high: Value,
) -> Value:
    """Definite integral of ``body`` over ``var`` from ``low`` to ``high``."""
    a_lo, a_hi = np.broadcast_arrays(expect_number(low), expect_number(high))
    shape = a_lo.shape
    if a_lo.size == 0:
        return numeric(np.empty(shape, dtype=np.float64))
    lo = np.ascontiguousarray(a_lo).reshape(-1)
    hi = np.ascontiguousarray(a_hi).reshape(-1)
    n = lo.size
    eval_t = _make_evaluator(evaluate, body, var, env)

    cum = _try_cumulative(eval_t, body, var, lo, hi, env)
    if cum is not None:
        out: np.ndarray | None = cum
    else:
        swapped = lo > hi
        w_lo = np.where(swapped, hi, lo)
        w_hi = np.where(swapped, lo, hi)
        sign = np.where(swapped, -1.0, 1.0)
        fin = np.isfinite(w_lo) & np.isfinite(w_hi)
        bi = ~fin & np.isneginf(w_lo) & np.isposinf(w_hi)
        pi_ = ~fin & ~bi & np.isfinite(w_lo) & np.isposinf(w_hi)
        ni = ~fin & ~bi & np.isneginf(w_lo) & np.isfinite(w_hi)
        groups = [
            (0, np.nonzero(fin)[0], None),
            (1, np.nonzero(bi)[0], None),
            (2, np.nonzero(pi_)[0], w_lo),
            (3, np.nonzero(ni)[0], w_hi),
        ]
        out = None
        for kind, cols, par in groups:
            if cols.size == 0:
                continue
            for start in range(0, cols.size, BLOCK):
                cb = cols[start : start + BLOCK]
                if kind == 0:
                    lo_u, hi_u = w_lo[cb].copy(), w_hi[cb].copy()
                else:
                    lo_u = np.full(cb.size, -1.0)
                    hi_u = np.ones(cb.size)
                param = np.zeros(cb.size) if par is None else par[cb]
                acc, _ = _run_block(eval_t, env.samples, kind, cb, lo_u, hi_u, param)
                if out is None:
                    out = np.full((acc.shape[0], n), np.nan)
                out[:, cb] = acc * sign[cb]
        if out is None:
            out = np.zeros((1, n))
    if not np.any(np.isfinite(out)):
        raise MathError("l'integrale non converge")
    return numeric(out.reshape((out.shape[0],) + shape))


def numerical_derivative(
    evaluate: Callable[["Node", "Env"], Value],
    body: "Node",
    var: str,
    env: "Env",
    order: int,
) -> Value:
    """Central differences with Richardson extrapolation, orders 1 to 4."""
    if order < 1 or order > 4:
        raise MathError("l'ordine della derivata al massimo e 4")
    local = env.local.get(var)
    x: np.ndarray | None
    if local is not None:
        x = local.data if isinstance(local, Value) else np.asarray(local)
    else:
        sample = env.samples.get(var)
        x = None if sample is None else np.asarray(sample, dtype=np.float64)
    if x is None:
        raise MathError(f"per derivare serve un campione di {var}")
    x = np.asarray(x, dtype=np.float64)
    offsets, coefs = _STENCILS[order]

    def dd(h: np.ndarray) -> np.ndarray:
        total: np.ndarray | None = None
        for off, coef in zip(offsets, coefs):
            data = np.asarray(
                expect_number(
                    evaluate(body, env.child(local={var: number(x + off * h)}))
                ),
                dtype=np.float64,
            )
            if data.ndim == 0:
                data = data.reshape(1)
            term = coef * data
            total = term if total is None else total + term
        assert total is not None
        return total / h**order

    h0 = np.finfo(np.float64).eps ** (1.0 / (order + 2)) * np.maximum(1.0, np.abs(x))
    with np.errstate(all="ignore"):
        d1 = dd(h0)
        d2 = dd(0.5 * h0)
        out = (4.0 * d2 - d1) / 3.0
    return numeric(np.where(np.isfinite(out), out, np.nan))
