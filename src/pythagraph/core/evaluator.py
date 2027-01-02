"""Vectorized evaluation of an AST over sampled points.

``evaluate(node, env)`` turns any expression into a ``Value`` whose arrays
live on the sample axis ``S``.  The environment carries the sampled
variables, local bindings, access to the workspace globals, an ``active``
mask (which samples are still computing) and shared counters that bound
recursion depth and total work.

Piecewise values drive the active mask: a branch is evaluated only when at
least one still-active sample chooses it, which is what lets recursive
functions like ``f(n) = {n<=1: 1, n f(n-1)}`` terminate.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .ast import (
    Action,
    ActionList,
    Binary,
    Call,
    CallOrMul,
    Compare,
    Derivative,
    Empty,
    Equation,
    Factorial,
    Index,
    Integral,
    ListComp,
    ListLit,
    ListRange,
    Member,
    Name,
    Node,
    Num,
    Piecewise,
    Point,
    Prime,
    Reduce,
    Regression,
    Restrict,
    Unary,
    With,
)
from .builtins import BUILTINS, BuiltinCtx
from .calculus import kronrod_integral, numerical_derivative
from .errors import MathError
from .names import CONSTANTS
from .values import (
    FunctionSpec,
    Value,
    boolean,
    combine,
    compare,
    divide,
    expect_dist,
    expect_number,
    expect_point,
    number,
    numeric,
    point,
    power,
    truth,
)

# Variables the UI samples: always available, never definable.
SAMPLED_NAMES: tuple[str, ...] = ("x", "y", "z", "t", "u", "v", "r", "theta")
SAMPLED_SET = frozenset(SAMPLED_NAMES)

MAX_CALLS = 500
MAX_OPS = 25_000_000
MAX_REDUCE_TERMS = 1_000_000
MAX_LIST_ELEMENTS = 10_000

_LOG_BASE_RE = re.compile(r"^(?:ln|log)_([A-Za-z0-9]+)$")

_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "infinity": math.inf,
}

# Recursion budget for ~500 evaluate() chains; raised once, at import.
if sys.getrecursionlimit() < 30_000:
    sys.setrecursionlimit(30_000)


# Symbolic derivative hook: (expr, var, order) -> derivative node or None.
Deriver = Callable[[Node, str, int], "Node | None"]


@dataclass
class _State:
    ops: int = 0
    calls: int = 0


class Env:
    """Evaluation environment: samples, locals, globals, active mask."""

    def __init__(
        self,
        samples: Mapping[str, np.ndarray] | None = None,
        globals: Mapping[str, Value] | None = None,
        local: Mapping[str, Value] | None = None,
        active: np.ndarray | None = None,
        state: _State | None = None,
        rng: np.random.Generator | None = None,
        deriver: Deriver | None = None,
    ) -> None:
        self.samples: dict[str, np.ndarray] = {
            name: np.asarray(data, dtype=np.float64)
            for name, data in (samples or {}).items()
        }
        self.globals: Mapping[str, Value] = globals if globals is not None else {}
        self.local: dict[str, Value] = dict(local or {})
        self.state = state if state is not None else _State()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.deriver = deriver
        if active is not None:
            self.active = np.asarray(active, dtype=bool)
        else:
            self.active = np.ones(self._count_samples(), dtype=bool)

    def _count_samples(self) -> int:
        for data in self.samples.values():
            if data.ndim >= 1:
                return int(data.shape[-1])
        return 1

    @property
    def size(self) -> int:
        return int(self.active.shape[-1])

    def child(self, local: Mapping[str, Value] | None = None) -> Env:
        return Env(
            self.samples,
            self.globals,
            {**self.local, **(local or {})},
            self.active,
            self.state,
            self.rng,
            self.deriver,
        )

    def spend(self, n: int) -> None:
        self.state.ops += int(n)
        if self.state.ops > MAX_OPS:
            raise MathError("espressione troppo pesante")

    def enter_call(self) -> None:
        self.state.calls += 1
        if self.state.calls > MAX_CALLS:
            raise MathError("ricorsione troppo profonda")

    def lookup(self, name: str) -> Value | None:
        v = self.local.get(name)
        if v is not None:
            return v
        if name in self.samples:
            return number(self.samples[name])
        v = self.globals.get(name)
        if v is not None:
            return v
        if name in CONSTANTS:
            return number(np.full(self.size, _CONSTANTS[name]))
        return None

    def ctx(self) -> BuiltinCtx:
        return BuiltinCtx(size=self.size, rng=self.rng)


def _size(v: Value) -> int:
    """Number of scalar entries in a value (point data is a tuple).

    A geometry object counts as one entry: it is built by a builtin and
    ``env.spend(_size(out))`` runs right after, so raising here would
    break every geometry call (phase 14a)."""
    if v.kind == "geometry":
        return 1
    if isinstance(v.data, tuple):
        return sum(int(np.size(c)) for c in v.data)
    return int(np.size(v.data))


def _missing(name: str) -> MathError:
    err = MathError(f"nome sconosciuto: {name}")
    err.missing = [name]  # type: ignore[attr-defined]
    return err


def evaluate(node: Node, env: Env) -> Value:
    """Evaluate ``node`` in ``env``; raises ``MathError`` for user errors."""
    if isinstance(node, Num):
        return number(np.full(env.size, node.value))
    if isinstance(node, Name):
        v = env.lookup(node.name)
        if v is None:
            raise _missing(node.name)
        return v
    if isinstance(node, Empty):
        raise MathError("la riga è vuota", node.start, node.end)
    if isinstance(node, Unary):
        return _unary(node, env)
    if isinstance(node, Binary):
        return _binary(node, env)
    if isinstance(node, Compare):
        return _compare(node, env)
    if isinstance(node, Call):
        return _call(node.func, node.args, env, node)
    if isinstance(node, CallOrMul):
        return _call_or_mul(node, env)
    if isinstance(node, Point):
        return _point_value(node, env)
    if isinstance(node, ListLit):
        return _stack([evaluate(item, env) for item in node.items], env)
    if isinstance(node, ListRange):
        return _list_range(node, env)
    if isinstance(node, ListComp):
        return _list_comp(node, env)
    if isinstance(node, Index):
        return _index(node, env)
    if isinstance(node, Member):
        v = evaluate(node.target, env)
        if node.axis in ("pdf", "cdf"):
            raise MathError(
                "dopo pdf e cdf serve una parentesi con l'argomento",
                node.start,
                node.end,
            )
        coords = expect_point(v)
        return number(coords["xyz".index(node.axis)])
    if isinstance(node, Piecewise):
        return _piecewise(node, env)
    if isinstance(node, Restrict):
        return _restrict(node, env)
    if isinstance(node, Reduce):
        return _reduce(node, env)
    if isinstance(node, Integral):
        low = _limit(node.low, env)
        high = _limit(node.high, env)
        return kronrod_integral(evaluate, node.body, node.variable.name, env, low, high)
    if isinstance(node, Derivative):
        return _derive(node.variable.name, node.expr, 1, env)
    if isinstance(node, Prime):
        if node.order > 4:
            raise MathError(
                "l'ordine della derivata al massimo e 4", node.start, node.end
            )
        return _derive("x", node.expr, node.order, env)
    if isinstance(node, With):
        return _with(node, env)
    if isinstance(node, Factorial):
        return _factorial(node, env)
    if isinstance(node, (Equation, Regression, Action, ActionList)):
        raise MathError("questa riga non è un valore da calcolare")
    raise MathError("espressione non supportata")


def _limit(node: Node, env: Env) -> Value:
    """A limit of integration: here "-infinity" is a value, while in any
    other expression an infinite result means undefined."""
    if (
        isinstance(node, Unary)
        and node.op == "-"
        and isinstance(node.operand, Name)
        and node.operand.name == "infinity"
    ):
        return number(np.full(env.size, -np.inf))
    return evaluate(node, env)


def _derive(var: str, expr: Node, order: int, env: Env) -> Value:
    """Symbolic derivative when the workspace provides one, else numeric."""
    if env.deriver is not None:
        sym = env.deriver(expr, var, order)
        if sym is not None:
            return evaluate(sym, env)
    return numerical_derivative(evaluate, expr, var, env, order)


# -- operators --------------------------------------------------------------


def _unary(node: Unary, env: Env) -> Value:
    v = evaluate(node.operand, env)
    if node.op == "-":
        if v.kind == "point":
            minus = number(np.full(env.size, -1.0))
            out = combine(minus, v, "*", np.multiply)
            env.spend(_size(out))
            return out
        return _wrap(env, -expect_number(v))
    with np.errstate(all="ignore"):
        data = expect_number(v)
        return _wrap(env, np.sqrt(np.where(data >= 0, data, np.nan)))


def _wrap(env: Env, data: np.ndarray) -> Value:
    arr = np.where(np.isfinite(data), data, np.nan)
    env.spend(arr.size)
    return numeric(arr)


def _arith(env: Env, a: Value, b: Value, op: str, fn: object) -> Value:
    out = combine(a, b, op, fn)  # type: ignore[arg-type]
    env.spend(_size(out))
    return out


def _binary(node: Binary, env: Env) -> Value:
    a = evaluate(node.left, env)
    b = evaluate(node.right, env)
    if node.op == "+":
        return _arith(env, a, b, "+", np.add)
    if node.op == "-":
        return _arith(env, a, b, "-", np.subtract)
    if node.op == "*":
        return _arith(env, a, b, "*", np.multiply)
    if node.op == "/":
        out = divide(a, b)
        env.spend(_size(out))
        return out
    if node.op == "^":
        out = power(a, b, _odd_fraction(node.right))
        env.spend(_size(out))
        return out
    raise MathError("operatore non supportato", node.start, node.end)


_COMPARE_OPS = {
    "<": np.less,
    ">": np.greater,
    "<=": np.less_equal,
    ">=": np.greater_equal,
}


def _compare(node: Compare, env: Env) -> Value:
    result: np.ndarray | None = None
    for op, left, right in zip(node.ops, node.operands, node.operands[1:]):
        mask = compare(evaluate(left, env), evaluate(right, env), _COMPARE_OPS[op]).data
        result = mask if result is None else (result & mask)
        env.spend(np.size(result))
    if result is None:
        raise MathError("confronto senza operatori", node.start, node.end)
    return boolean(result)


def _odd_fraction(node: Node) -> tuple[int, int] | None:
    """``(p, q)`` when the AST exponent is a constant fraction with q odd."""

    def fold(n: Node) -> int | None:
        if isinstance(n, Num):
            return int(n.value) if float(n.value).is_integer() else None
        if isinstance(n, Unary) and n.op == "-":
            inner = fold(n.operand)
            return -inner if inner is not None else None
        if isinstance(n, Binary):
            left, right = fold(n.left), fold(n.right)
            if left is None or right is None:
                return None
            if n.op == "+":
                return left + right
            if n.op == "-":
                return left - right
            if n.op == "*":
                return left * right
            if n.op == "^" and right >= 0:
                return left**right
            return None
        return None

    if isinstance(node, Binary) and node.op == "/":
        num, den = fold(node.left), fold(node.right)
        if num is None or den is None or den == 0:
            return None
        common = math.gcd(abs(num), abs(den))
        sign = 1 if den > 0 else -1
        p, q = sign * (num // common), abs(den) // common
        return (p, q) if q % 2 == 1 else None
    if isinstance(node, Unary) and node.op == "-":
        return _odd_fraction(node.operand)
    return None


# -- calls ------------------------------------------------------------------


def _call(func: Node, args: tuple[Node, ...], env: Env, node: Node) -> Value:
    if isinstance(func, Member) and func.axis in ("pdf", "cdf"):
        return _dist_method(func, args, env, node)
    if isinstance(func, Name):
        name = func.name
        base = _log_base(name, env)
        if base is not None:
            vals = [evaluate(a, env) for a in args]
            if len(vals) != 1:
                raise MathError(f"{name} richiede 1 argomento", node.start, node.end)
            with np.errstate(all="ignore"):
                out = np.log(expect_number(vals[0])) / math.log(base)
            return _wrap(env, out)
        builtin = BUILTINS.get(name)
        if builtin is not None:
            vals = [evaluate(a, env) for a in args]
            out = builtin(vals, env.ctx())
            env.spend(_size(out))
            return out
        if name in CONSTANTS:
            raise MathError(f"{name} non è una funzione", node.start, node.end)
    callee = evaluate(func, env)
    if callee.kind != "function":
        what = getattr(func, "name", "?")
        raise MathError(f"non puoi chiamare {what}", node.start, node.end)
    values = [evaluate(a, env) for a in args]
    return _call_spec(callee.data, values, env, node)


def _call_spec(
    spec: FunctionSpec, values: list[Value], env: Env, node: Node
) -> Value:
    env.enter_call()
    if len(values) != len(spec.params):
        raise MathError(
            f"la funzione accetta {len(spec.params)} argomenti",
            node.start,
            node.end,
        )
    local = dict(zip(spec.params, values))
    return evaluate(spec.body, env.child(local))


def _dist_method(func: Member, args: tuple[Node, ...], env: Env, node: Node) -> Value:
    """``dist.pdf(x)`` / ``dist.cdf(x)`` over any array of quantiles."""
    from .stats import dist_cdf, dist_pdf

    spec = expect_dist(evaluate(func.target, env), "una distribuzione")
    if len(args) != 1:
        raise MathError(f"{func.axis} richiede 1 argomento", node.start, node.end)
    x = expect_number(evaluate(args[0], env))
    fn = dist_pdf if func.axis == "pdf" else dist_cdf
    with np.errstate(all="ignore"):
        out = fn(spec.name, spec.keywords(), x)
    env.spend(np.size(out))
    return numeric(out)


def _call_or_mul(node: CallOrMul, env: Env) -> Value:
    if (
        node.args
        and isinstance(node.func, Member)
        and node.func.axis in ("pdf", "cdf")
    ):
        return _dist_method(node.func, node.args, env, node)
    first = evaluate(node.func, env)
    if first.kind == "function" or not node.args:
        return _call_spec(first.data, [evaluate(a, env) for a in node.args], env, node)
    out = first
    for arg in node.args:
        out = _arith(env, out, evaluate(arg, env), "*", np.multiply)
    return out


def _log_base(name: str, env: Env) -> float | None:
    match = _LOG_BASE_RE.match(name)
    if match is None:
        return None
    raw = match.group(1)
    try:
        return float(raw)
    except ValueError:
        v = env.lookup(raw)
        if v is None:
            raise _missing(raw) from None
        arr = expect_number(v)
        if arr.size == 0:
            raise MathError(f"base del log non definita: {raw}")
        return float(arr.flat[0])


# -- points and lists --------------------------------------------------------


def _point_value(node: Point, env: Env) -> Value:
    arrays = [expect_number(evaluate(c, env), "una coordinata") for c in node.coords]
    is_list = any(a.ndim >= 2 for a in arrays)
    return point(arrays, is_list)


def _stack(values: list[Value], env: Env) -> Value:
    """Join evaluated items along a new axis 0 (lists of numbers/points)."""
    if not values:
        return numeric(np.zeros((0, env.size)))
    if all(v.kind == "point" for v in values):
        coords = tuple(
            np.concatenate([v.data[c].reshape(-1, v.data[c].shape[-1]) for v in values], 0)
            for c in range(len(values[0].data))
        )
        return point(coords, True)
    if all(v.kind == "number" for v in values):
        arrays = []
        for v in values:
            a = expect_number(v)
            arrays.append(a[None, :] if a.ndim == 1 else a)
        return numeric(np.concatenate(arrays, axis=0))
    raise MathError("non puoi mettere valori diversi in una lista")


def _list_range(node: ListRange, env: Env) -> Value:
    low = expect_number(evaluate(node.start_node, env))
    high = expect_number(evaluate(node.end_node, env))
    second = (
        expect_number(evaluate(node.step_node, env))
        if node.step_node is not None
        else None
    )
    with np.errstate(all="ignore"):
        step = np.ones_like(low) if second is None else second - low
        count = np.floor((high - low) / step + 1e-9) + 1.0
        if np.isfinite(count).any() and np.nanmax(count) > MAX_LIST_ELEMENTS:
            raise MathError("lista troppo lunga")
        n = int(max(np.ceil(np.nanmax(count)) if np.isfinite(count).any() else 0, 0))
        rows = np.arange(n, dtype=np.float64)[:, None]
        out = low + rows * step
        valid = rows <= count - 1.0
        out = np.where(valid & np.isfinite(step) & (step != 0), out, np.nan)
    env.spend(out.size)
    return numeric(out)


def _list_comp(node: ListComp, env: Env) -> Value:
    bindings: list[tuple[str, np.ndarray]] = []
    total = 1
    for name_node, value_node in node.bindings:
        data = np.atleast_2d(expect_number(evaluate(value_node, env)))
        bindings.append((name_node.name, data))
        total *= data.shape[0]
        if total > MAX_LIST_ELEMENTS:
            raise MathError("lista per comprensione troppo lunga")
    results: list[Value] = []
    for index in range(total):
        local: dict[str, Value] = {}
        rest = index
        for name, data in bindings:
            local[name] = number(data[rest % data.shape[0]])
            rest //= data.shape[0]
        results.append(evaluate(node.expr, env.child(local)))
    return _stack(results, env)


def _index(node: Index, env: Env) -> Value:
    target = evaluate(node.target, env)
    idx = evaluate(node.index, env)
    if target.kind == "number":
        data = expect_number(target)
        if data.ndim < 2:
            raise MathError("non puoi usare indici su un numero")
        return numeric(_pick_rows(data, idx, env))
    if target.kind == "point":
        return point(
            tuple(_pick_rows(c, idx, env) for c in target.data), target.is_list
        )
    raise MathError("non puoi usare indici su questo valore")


def _pick_rows(data: np.ndarray, idx: Value, env: Env) -> np.ndarray:
    """Select rows of ``(n, S)`` by per-sample number or boolean mask."""
    n, s = data.shape
    values = np.asarray(idx.data)
    if values.dtype == bool:
        mask = np.broadcast_to(np.atleast_2d(values), (n, s)) if values.ndim == 1 else np.broadcast_to(values, (n, s))
        cols: list[np.ndarray] = []
        for k in range(s):
            kept = data[mask[:, k], k]
            pad = np.full(n - kept.size, np.nan)
            cols.append(np.concatenate([kept.astype(np.float64, copy=False), pad]))
        env.spend(n * s)
        return np.stack(cols, axis=1)
    k = np.round(expect_number(idx))
    rows = np.arange(1, n + 1, dtype=np.float64)[:, None]
    with np.errstate(all="ignore"):
        sel = k[None, :] == rows
        picked = np.sum(data * sel, axis=0)
        valid = (k >= 1) & (k <= n)
    env.spend(data.size)
    return np.where(valid, picked, np.nan)


# -- piecewise, restrict, reduce, with ---------------------------------------


def _piecewise(node: Piecewise, env: Env) -> Value:
    active = env.active
    remaining = active.copy()
    out: np.ndarray | None = None
    for cond_node, val_node in node.branches:
        if not remaining.any():
            break
        if val_node is None:
            continue
        if cond_node is not None:
            cond = truth(evaluate(cond_node, env))
            sel = remaining & np.broadcast_to(cond, active.shape)
        else:
            sel = remaining
        if not sel.any():
            continue
        data = expect_number(evaluate(val_node, env), "un ramo di { }")
        sel_b = sel[None, :] if np.ndim(data) >= 2 else sel
        with np.errstate(all="ignore"):
            branch = np.where(sel_b, data, np.nan)
            if out is not None:
                o, b, s = np.broadcast_arrays(out, branch, sel_b)
                branch = np.where(s, b, o)
        out = branch
        env.spend(np.size(branch))
        remaining = remaining & ~sel
    if out is None:
        out = np.full(active.shape, np.nan)
    return numeric(out)


def _restrict(node: Restrict, env: Env) -> Value:
    data = expect_number(evaluate(node.expr, env))
    cond = truth(evaluate(node.condition, env))
    with np.errstate(all="ignore"):
        out = np.where(np.broadcast_to(cond, data.shape), data, np.nan)
    env.spend(np.size(out))
    return numeric(out)


def _reduce(node: Reduce, env: Env) -> Value:
    low = np.round(expect_number(evaluate(node.low, env)))
    high = np.round(expect_number(evaluate(node.high, env)))
    lo, hi = np.broadcast_arrays(low, high)
    with np.errstate(all="ignore"):
        counts = hi - lo + 1.0
    valid_bounds = np.isfinite(lo) & np.isfinite(hi)
    max_count = int(np.nanmax(counts)) if np.isfinite(counts).any() else 0
    if max_count > MAX_REDUCE_TERMS:
        raise MathError("somatoria troppo lunga")
    is_sum = node.op == "sum"
    neutral = 0.0 if is_sum else 1.0
    if max_count <= 0:
        return number(np.full(lo.shape, float(neutral)))
    var = node.variable.name
    acc: np.ndarray | None = None
    for k in range(max_count):
        with np.errstate(all="ignore"):
            pos = lo + k
            ok = (pos <= hi) & valid_bounds
        data = expect_number(evaluate(node.body, env.child({var: number(pos)})))
        term = np.where(ok, data, neutral)
        acc = term if acc is None else (acc + term if is_sum else acc * term)
        env.spend(term.size)
    assert acc is not None
    out = np.where(valid_bounds, acc, np.nan)
    return numeric(out)


def _with(node: With, env: Env) -> Value:
    local: dict[str, Value] = {}
    for name_node, value_node in node.bindings:
        local[name_node.name] = evaluate(value_node, env)
    return evaluate(node.expr, env.child(local))


def _factorial(node: Factorial, env: Env) -> Value:
    from scipy.special import gamma

    x = expect_number(evaluate(node.operand, env))
    with np.errstate(all="ignore"):
        out = gamma(x + 1.0)
        bad = (x < 0) & (x == np.floor(x))
        out = np.where(bad | ~np.isfinite(out), np.nan, out)
    env.spend(out.size)
    return numeric(out)
