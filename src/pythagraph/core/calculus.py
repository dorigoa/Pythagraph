"""Accurate integrals and the numeric derivative fallback (phase 9).

Integrals use adaptive Gauss-Kronrod 7-15 on a flat list of intervals,
each tagged with the column (one upper/lower limit pair) it belongs to:
converged intervals are added to their column, the others are split in
two.  Infinite limits are mapped with ``t = u / (1 - u^2)`` (or its
one-sided variant); swapped limits flip the sign.

After ``ROUNDS`` halvings what is left is a tiny interval around a
singular point, and a tanh-sinh (double exponential) rule finishes it:
good with integrable singularities like ``1/sqrt(t)``.  Where that does
not converge either the column is ``NaN``, and when no column converges a
``MathError`` is raised: a divergent integral never shows a number.

When the integrand depends on the integration variable only and the lower
limit is constant (``y = int(t=0, x, f(t))``), the integrals between
consecutive samples are summed, moving away from the lower limit, instead
of restarting at every sample.

The derivative fallback is a central-difference stencil refined by one
Richardson extrapolation, for orders 1 to 4.  ``evaluate`` is injected
by the evaluator to avoid a circular import.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from .errors import MathError
from .values import KIND_NUMBER, KIND_POINT, Value, expect_number, number, numeric

if TYPE_CHECKING:
    from .ast import Node
    from .evaluator import Env

TOL_ABS = 1e-12
TOL_REL = 1e-10
TOL_NOISE = 1e-14  # rounding floor, relative to the integral of |f|
TOL_TAIL = 1e-7  # agreement asked to tanh-sinh around a singular point
MAX_INTERVALS = 2_000  # subdivision budget per column
MAX_TAIL = 64  # leftover intervals per column tanh-sinh may finish
ROUNDS = 24  # halvings: further on, rounding of t spoils 1/sqrt(1-t)
BLOCK = 128  # columns integrated together
_DE_LEVELS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
_DE_RANGE = 4.0

# Gauss-Kronrod 7-15 rule (QUADPACK) on [-1, 1].
_XGK = np.array(
    [
        0.9914553711208126392, 0.9491079123427585245,
        0.8648644233597690728, 0.7415311855993944399,
        0.5860872354676911303, 0.4058451513773971669,
        0.2077849550078984676,
    ],
    dtype=np.float64,
)
_WGK = np.array(
    [
        0.0229353220105292250, 0.0630920926299785533,
        0.1047900103222501838, 0.1406532597155259187,
        0.1690047266392679028, 0.1903505780647854099,
        0.2044329400752988924,
    ],
    dtype=np.float64,
)
_W7 = np.array(
    [0.1294849661688696933, 0.2797053914892766679,
     0.3818300505051189449, 0.4179591836734693878],
    dtype=np.float64,
)
# Full 15-point vectors: nodes descending, weights aligned.
NODES = np.concatenate([_XGK, [0.0], -_XGK[::-1]])
W15 = np.concatenate([_WGK, [0.2094821410847278280], _WGK[::-1]])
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

#: ``f(t, cols)``: ``t`` of shape ``(J, M)`` and the column of each of the
#: ``M`` intervals, to values of shape ``(k, J, M)`` (``k`` list elements).
Integrand = Callable[[np.ndarray, np.ndarray], np.ndarray]


# -- integrand evaluation --------------------------------------------------


def _pick(v: Value, index: np.ndarray, size: int) -> Value:
    """``v`` with its sample axis re-indexed; one-sample values broadcast."""

    def take(data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data)
        if arr.ndim == 0 or arr.shape[-1] == 1 or arr.shape[-1] != size:
            return arr
        return np.take(arr, index, axis=-1)

    if v.kind == KIND_NUMBER:
        return Value(v.kind, take(v.data), v.is_list)
    if v.kind == KIND_POINT:
        return Value(v.kind, tuple(take(c) for c in v.data), v.is_list)
    return v


class _PickedGlobals(dict):  # type: ignore[type-arg]
    """The workspace globals seen from the integration nodes."""

    def __init__(self, base: object, index: np.ndarray, size: int) -> None:
        super().__init__()
        self._base = base
        self._index = index
        self._size = size

    def get(self, name: str, default: object = None) -> object:
        if name not in self:
            v = self._base.get(name)  # type: ignore[attr-defined]
            self[name] = None if v is None else _pick(v, self._index, self._size)
        found = self[name]
        return default if found is None else found


class _Body:
    """The integrand on many nodes at once.

    Each node remembers the sample of its column, so samples, local names
    (function parameters, outer integration variables) and globals keep
    the value they have in that sample."""

    def __init__(
        self,
        evaluate: Callable[["Node", "Env"], Value],
        body: "Node",
        var: str,
        env: "Env",
        size: int,
    ) -> None:
        self._evaluate = evaluate
        self._body = body
        self._var = var
        self._env = env
        self._size = size
        self.is_list = False

    def __call__(self, t: np.ndarray, samples: np.ndarray) -> np.ndarray:
        from .evaluator import Env as EnvCls

        env = self._env
        flat = t.reshape(-1)
        index = np.tile(samples, t.shape[0])
        local = {
            name: _pick(v, index, self._size) for name, v in env.local.items()
        }
        local[self._var] = number(flat)
        sub = EnvCls(
            {
                name: _pick(number(data), index, self._size).data
                for name, data in env.samples.items()
            },
            _PickedGlobals(env.globals, index, self._size),
            local,
            np.ones(flat.shape, dtype=bool),
            env.state,
            env.rng,
            env.deriver,
        )
        # Function calls of one evaluation are over when it returns: only
        # a real recursion may exhaust the budget.
        calls = env.state.calls
        data = expect_number(self._evaluate(self._body, sub))
        env.state.calls = calls
        if data.ndim >= 2:
            self.is_list = True
        else:
            data = data.reshape(1, -1)
        data = np.broadcast_to(data, (data.shape[0], flat.size))
        return data.reshape((data.shape[0],) + t.shape)


def _transform(
    kind: int, a: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map the u-grid ``(J, M)`` to t and Jacobian for the limit kind.

    Kind 0: finite ``t = u``; 1: whole line ``t = u / (1 - u^2)``;
    2: ``[a, inf)``; 3: ``(-inf, a]`` with ``t = a +/- (1 + u) / (1 - u)``.
    """
    if kind == 0:
        return u, np.ones_like(u)
    with np.errstate(all="ignore"):
        if kind == 1:
            den = (1.0 - u) * (1.0 + u)
            return u / den, (1.0 + u * u) / (den * den)
        s = (1.0 + u) / (1.0 - u)
        w = 2.0 / (1.0 - u) ** 2
    return (a[None, :] + s if kind == 2 else a[None, :] - s), w


# -- adaptive Gauss-Kronrod --------------------------------------------------


def _add_columns(acc: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
    """``acc[:, cols] += values`` with repeated columns; NaN spreads."""
    for row in range(acc.shape[0]):
        acc[row] += np.bincount(cols, weights=values[row], minlength=acc.shape[1])


def _adaptive(f: Integrand, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Integrals over ``(lo[c], hi[c])``: shape ``(k, B)``, NaN where the
    integral does not converge."""
    b = lo.size
    left, right, cols = lo, hi, np.arange(b)
    acc: np.ndarray | None = None
    failed = np.zeros(b, dtype=bool)
    defined = np.zeros(b, dtype=bool)
    used = np.ones(b, dtype=np.int64)
    for round_index in range(ROUNDS):
        mid = 0.5 * (left + right)
        half = 0.5 * (right - left)
        with np.errstate(all="ignore"):
            vals = f(mid + NODES[:, None] * half, cols)  # (k, 15, M)
            i15 = np.einsum("n,knm->km", W15, vals) * half
            i7 = np.einsum("n,knm->km", W7, vals) * half
            size = np.einsum("n,knm->km", W15, np.abs(vals)) * half
            tol = np.maximum(TOL_ABS, TOL_REL * np.abs(i15))
            tol = np.maximum(tol, TOL_NOISE * size)
            good = np.all(np.isfinite(i15) & (np.abs(i15 - i7) <= tol), axis=0)
        if acc is None:
            acc = np.zeros((vals.shape[0], b))
        _add_columns(acc, cols[good], i15[:, good])
        bad = ~good
        if not bad.any():
            break
        defined[cols[np.isfinite(vals).any(axis=(0, 1))]] = True
        if round_index >= 3:  # undefined everywhere: do not insist
            failed |= ~defined
        used += np.bincount(cols[bad], minlength=b)
        failed |= used > MAX_INTERVALS
        keep = bad & ~failed[cols]
        if not keep.any():
            break
        a, m, z, c = left[keep], mid[keep], right[keep], cols[keep]
        left = np.concatenate([a, m])
        right = np.concatenate([m, z])
        cols = np.concatenate([c, c])
    else:
        assert acc is not None
        failed |= np.bincount(cols, minlength=b) > MAX_TAIL
        keep = ~failed[cols]
        if keep.any():
            cols = cols[keep]
            scale = np.maximum(1.0, np.abs(acc[:, cols]))
            tail = _tanh_sinh(f, left[keep], right[keep], cols, TOL_TAIL * scale)
            _add_columns(acc, cols, tail)
    assert acc is not None
    acc[:, failed] = np.nan
    return acc


def _tanh_sinh(
    f: Integrand,
    lo: np.ndarray,
    hi: np.ndarray,
    cols: np.ndarray,
    tol: np.ndarray,
) -> np.ndarray:
    """Double-exponential rule over ``(lo[m], hi[m])``, shape ``(k, M)``.

    NaN when no two consecutive levels agree (divergent integrals) or when
    the integrand is undefined strictly inside the interval."""
    width = hi - lo
    res = np.full(tol.shape, np.nan)
    prev: np.ndarray | None = None
    for h in _DE_LEVELS:
        j = int(_DE_RANGE / h)
        ts = np.arange(-j, j + 1, dtype=np.float64) * h
        # Distance from the nearest end, as a fraction of the width: no
        # cancellation, so a singularity at t = 0 is sampled accurately.
        near = 1.0 / (1.0 + np.exp(math.pi * np.sinh(np.abs(ts))))
        weight = math.pi * np.cosh(ts) * near * (1.0 - near)
        step = near[:, None] * width
        u = np.where(ts[:, None] < 0, lo + step, hi - step)
        with np.errstate(all="ignore"):
            vals = f(u, cols)
            at_end = (u <= lo) | (u >= hi)
            vals = np.where(at_end & ~np.isfinite(vals), 0.0, vals)
            out = h * width * np.einsum("j,kjm->km", weight, vals)
            if prev is not None:
                ok = np.isnan(res) & (np.abs(out - prev) <= tol)
                res = np.where(ok, out, res)
        if np.isfinite(res).all() or not np.isfinite(out).any():
            break
        prev = out
    return res


def _solve(
    f: Integrand,
    kind: int,
    lo: np.ndarray,
    hi: np.ndarray,
    param: np.ndarray,
    samples: np.ndarray,
) -> np.ndarray:
    """Integrate every column, ``BLOCK`` at a time: shape ``(k, n)``."""
    parts: list[np.ndarray] = []
    for start in range(0, lo.size, BLOCK):
        block = slice(start, start + BLOCK)
        par, idx = param[block], samples[block]

        def g(
            u: np.ndarray,
            cols: np.ndarray,
            par: np.ndarray = par,
            idx: np.ndarray = idx,
        ) -> np.ndarray:
            t, w = _transform(kind, par[cols], u)
            return f(t, idx[cols]) * w

        parts.append(_adaptive(g, lo[block], hi[block]))
    return np.concatenate(parts, axis=1)


# -- cumulative fast path ----------------------------------------------------


def _only_depends_on(body: "Node", var: str) -> bool:
    from .classify import free_names
    from .names import CONSTANTS, FUNCTIONS

    return free_names(body) <= {var} | CONSTANTS | FUNCTIONS


def _cumulative(
    f: Integrand, start: float, ends: np.ndarray, samples: np.ndarray
) -> np.ndarray:
    """Integrals from ``start`` to each of ``ends``, summing consecutive
    intervals away from ``start``: a pole on one side leaves the samples
    on the other side alone."""
    order = np.argsort(ends, kind="stable")
    split = int(np.searchsorted(ends[order], start))
    out: np.ndarray | None = None
    for side, sign in ((order[split:], 1.0), (order[:split][::-1], -1.0)):
        if side.size == 0:
            continue
        far = ends[side]
        near = np.concatenate([[start], far[:-1]])
        lo, hi = (near, far) if sign > 0 else (far, near)
        seg = np.zeros((1, side.size))
        wide = hi > lo
        if wide.any():
            part = _solve(f, 0, lo[wide], hi[wide], lo[wide], samples[side][wide])
            seg = np.zeros((part.shape[0], side.size))
            seg[:, wide] = part
        total = sign * np.cumsum(seg, axis=1)
        if out is None or out.shape[0] < total.shape[0]:
            grown = np.zeros((total.shape[0], ends.size))
            if out is not None:
                grown[:] = out
            out = grown
        out[:, side] = total
    assert out is not None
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
    if a_lo.shape[-1] == 1 and env.size > 1:
        # Constant limits, but the integrand may depend on the sample.
        wide = a_lo.shape[:-1] + (env.size,)
        a_lo, a_hi = np.broadcast_to(a_lo, wide), np.broadcast_to(a_hi, wide)
    shape = a_lo.shape
    if a_lo.size == 0:
        return numeric(np.empty(shape, dtype=np.float64))
    lo, hi = a_lo.reshape(-1), a_hi.reshape(-1)
    n = lo.size
    samples = np.arange(n) % shape[-1]
    f = _Body(evaluate, body, var, env, shape[-1])

    swapped = lo > hi
    w_lo, w_hi = np.where(swapped, hi, lo), np.where(swapped, lo, hi)
    sign = np.where(swapped, -1.0, 1.0)
    fin = np.isfinite(lo) & np.isfinite(hi)
    low_inf, high_inf = np.isneginf(w_lo), np.isposinf(w_hi)
    groups: list[tuple[int, np.ndarray, np.ndarray]] = []  # kind, columns, t0
    pieces: list[tuple[np.ndarray, np.ndarray]] = []  # columns, integrals

    finite = np.nonzero(fin)[0]
    if (
        finite.size > 2
        and np.all(lo[finite] == lo[finite[0]])
        and _only_depends_on(body, var)
    ):
        total = _cumulative(f, float(lo[finite[0]]), hi[finite], samples[finite])
        pieces.append((finite, total))
    else:
        groups.append((0, np.nonzero(fin & (lo != hi))[0], w_lo))
        pieces.append((np.nonzero(fin & (lo == hi))[0], np.zeros((1, 1))))
    groups.append((1, np.nonzero(low_inf & high_inf)[0], w_lo))
    groups.append((2, np.nonzero(np.isfinite(w_lo) & high_inf)[0], w_lo))
    groups.append((3, np.nonzero(low_inf & np.isfinite(w_hi))[0], w_hi))
    for kind, cols, origin in groups:
        if cols.size == 0:
            continue
        if kind == 0:
            u_lo, u_hi = w_lo[cols], w_hi[cols]
        else:
            u_lo, u_hi = np.full(cols.size, -1.0), np.ones(cols.size)
        part = _solve(f, kind, u_lo, u_hi, origin[cols], samples[cols])
        pieces.append((cols, part * sign[cols]))

    out = np.full((max(p.shape[0] for _, p in pieces), n), np.nan)
    for cols, part in pieces:
        if cols.size:
            out[:, cols] = part
    if not np.any(np.isfinite(out)):
        raise MathError("l'integrale non converge")
    if not f.is_list:
        return numeric(out[0].reshape(shape))
    if len(shape) > 1:
        raise MathError(
            "in un integrale l'elenco può stare negli estremi o nella funzione,"
            " non in entrambi"
        )
    return numeric(out)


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
