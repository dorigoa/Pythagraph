"""Reserved functions evaluated with NumPy.

Every entry of ``BUILTINS`` takes the already-evaluated arguments and a
context (sample count, random generator) and returns a ``Value``.  Out of
domain means ``NaN``: complex numbers never appear.  Math functions keep
the list shape of their argument (elementwise); list functions collapse
axis 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import gammaln

from .errors import MathError
from .values import (
    KIND_DIST,
    Value,
    align,
    color,
    distribution,
    expect_number,
    expect_point,
    number,
    numeric,
    point,
    statplot,
)

MAX_RANDOM_DRAW = 1_000_000


@dataclass(slots=True)
class BuiltinCtx:
    size: int
    rng: np.random.Generator


BuiltinFn = Callable[[list[Value], "BuiltinCtx"], Value]


def _arr(v: Value) -> np.ndarray:
    return expect_number(v)


def _out(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(x), x, np.nan)


def _num_fn(fn: Callable[[np.ndarray], np.ndarray]) -> BuiltinFn:
    """Wrap a plain elementwise function on number values."""

    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 1)
        with np.errstate(all="ignore"):
            return numeric(_out(fn(_arr(args[0]))))

    return call


def _arity(args: list[Value], n: int) -> None:
    if len(args) != n:
        raise MathError(f"la funzione richiede {n} argomenti")


def _arity_in(args: list[Value], low: int, high: int) -> None:
    if not low <= len(args) <= high:
        raise MathError(f"la funzione richiede da {low} a {high} argomenti")


# -- trigonometric -------------------------------------------------------

# Angle unit of the trigonometric functions, their inverses and ``theta``
# (phase 8 setting): radians per angle unit.  The wrappers below read the
# global at *call* time, so changing the unit never rebuilds ``BUILTINS``.
_ANGLE_SCALE = 1.0
_ANGLE_INPUT = {"sin", "cos", "tan", "sec", "csc", "cot"}
_ANGLE_OUTPUT = {"asin", "acos", "atan", "asec", "acsc", "acot"}


def angle_scale() -> float:
    """Multiply a user angle by this to get radians (1.0 in radians mode)."""
    return _ANGLE_SCALE


def set_angle_unit(unit: str) -> None:
    """``"rad"`` or ``"deg"``: unit of trig inputs and inverse outputs."""
    global _ANGLE_SCALE
    _ANGLE_SCALE = math.pi / 180.0 if unit == "deg" else 1.0


def _angle_aware(name: str, fn: Callable) -> Callable:
    def take_degrees(x: np.ndarray, _fn: Callable = fn) -> np.ndarray:
        return _fn(np.asarray(x, dtype=np.float64) * _ANGLE_SCALE)

    def return_degrees(x: np.ndarray, _fn: Callable = fn) -> np.ndarray:
        return _fn(np.asarray(x, dtype=np.float64)) / _ANGLE_SCALE

    if name in _ANGLE_INPUT:
        return take_degrees
    if name in _ANGLE_OUTPUT or (
        name.startswith("arc") and "a" + name[3:] in _ANGLE_OUTPUT
    ):
        return return_degrees
    return fn


_RECIP_BASE = {"sec": np.cos, "csc": np.sin}
_ARC_TRIG: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "asin": lambda x: np.arcsin(x),
    "acos": lambda x: np.arccos(x),
    "atan": lambda x: np.arctan(x),
    "asec": lambda x: np.arccos(1.0 / x),
    "acsc": lambda x: np.arcsin(1.0 / x),
    "acot": lambda x: np.arctan(1.0 / x),
    "asinh": lambda x: np.arcsinh(x),
    "acosh": lambda x: np.arccosh(x),
    "atanh": lambda x: np.arctanh(x),
    "asech": lambda x: np.arccosh(1.0 / x),
    "acsch": lambda x: np.arcsinh(1.0 / x),
    "acoth": lambda x: np.arctanh(1.0 / x),
}

_TRIG_TABLE: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    **{base: (lambda f: (lambda x: 1.0 / f(x)))(_RECIP_BASE[base])
       for base in _RECIP_BASE},
    "sech": lambda x: 1.0 / np.cosh(x),
    "csch": lambda x: 1.0 / np.sinh(x),
    "cot": lambda x: np.cos(x) / np.sin(x),
    "coth": lambda x: np.cosh(x) / np.sinh(x),
    **_ARC_TRIG,
}
# "arcsin" and friends behave like "asin".
for _name in list(_ARC_TRIG):
    _TRIG_TABLE["arc" + _name[1:]] = _ARC_TRIG[_name]

BUILTINS: dict[str, BuiltinFn] = {
    name: _num_fn(_angle_aware(name, fn)) for name, fn in _TRIG_TABLE.items()
}


# -- exponential / roots / rounding ---------------------------------------

BUILTINS["exp"] = _num_fn(np.exp)
BUILTINS["ln"] = _num_fn(lambda x: np.log(x))
BUILTINS["sqrt"] = _num_fn(lambda x: np.sqrt(np.where(x >= 0, x, np.nan)))
BUILTINS["cbrt"] = _num_fn(np.cbrt)
BUILTINS["abs"] = _num_fn(np.abs)
BUILTINS["sign"] = _num_fn(np.sign)
BUILTINS["floor"] = _num_fn(np.floor)
BUILTINS["ceil"] = _num_fn(np.ceil)
BUILTINS["round"] = _num_fn(
    lambda x: np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))
)

def _log10(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 1)
    with np.errstate(all="ignore"):
        return numeric(_out(np.log10(_arr(args[0]))))


BUILTINS["log"] = _log10


def _nthroot(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 2)
    n, x = _arr(args[0]), _arr(args[1])
    with np.errstate(all="ignore"):
        odd = np.isfinite(n) & (np.floor(n) == n) & (np.mod(n, 2) != 0)
        val = np.sign(x) * np.power(np.abs(x), 1.0 / n)
        out = np.where(odd, val, np.power(x, 1.0 / n))
    return numeric(_out(out))


BUILTINS["nthroot"] = _nthroot


# -- integer / two-argument ----------------------------------------------

def _mod(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 2)
    with np.errstate(all="ignore"):
        out = np.mod(_arr(args[0]), _arr(args[1]))
    return numeric(_out(out))


def _gcd_like(fn: Callable[..., np.ndarray]) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 2)
        a, b = _arr(args[0]), _arr(args[1])
        ok = np.isfinite(a) & np.isfinite(b)
        ai = np.abs(np.nan_to_num(a, nan=0.0).astype(np.int64))
        bi = np.abs(np.nan_to_num(b, nan=0.0).astype(np.int64))
        with np.errstate(all="ignore"):
            out = fn(ai, bi).astype(np.float64)
        return numeric(np.where(ok, _out(out), np.nan))

    return call


def _minmax(
    fn: Callable[..., np.ndarray], pair: Callable[..., np.ndarray]
) -> BuiltinFn:
    """``fn`` reduces a list, ``pair`` compares two values."""

    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity_in(args, 1, 2)
        if len(args) == 1:
            a = _arr(args[0])
            if a.ndim < 2:
                return number(a)
            with np.errstate(all="ignore"):
                return number(_out(fn(a, axis=0)))
        from .values import align

        a, b = align(_arr(args[0]), _arr(args[1]))
        with np.errstate(all="ignore"):
            return numeric(_out(pair(a, b)))

    return call


def _ncr_npr(perm: bool) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 2)
        n, r = _arr(args[0]), _arr(args[1])
        ni, ri = np.floor(n), np.floor(r)
        ok = np.isfinite(n) & np.isfinite(r) & (ni >= 0) & (ri >= 0) & (ri <= ni)
        if not perm:
            ok &= ni - ri >= 0
        with np.errstate(all="ignore"):
            logv = gammaln(ni + 1) - gammaln(ri + 1)
            if not perm:
                logv = logv - gammaln(ni - ri + 1)
            out = np.round(np.exp(logv))
        return numeric(np.where(ok & np.isfinite(out), out, np.nan))

    return call


BUILTINS["mod"] = _mod
BUILTINS["gcd"] = _gcd_like(np.gcd)
BUILTINS["lcm"] = _gcd_like(np.lcm)
BUILTINS["min"] = _minmax(np.nanmin, np.minimum)
BUILTINS["max"] = _minmax(np.nanmax, np.maximum)
BUILTINS["nCr"] = _ncr_npr(perm=False)
BUILTINS["nPr"] = _ncr_npr(perm=True)


# -- list functions -------------------------------------------------------

def _list_arg(v: Value, name: str) -> np.ndarray:
    arr = _arr(v)
    if arr.ndim < 2:
        raise MathError(f"{name} vuole una lista")
    return arr


def _reduce_axis(fn: Callable[..., np.ndarray]) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 1)
        with np.errstate(all="ignore"):
            return number(_out(fn(_list_arg(args[0], "?"), axis=0)))

    return call


def _total(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 1)
    with np.errstate(all="ignore"):
        return number(np.nansum(_list_arg(args[0], "total"), axis=0))


def _length(count: bool) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 1)
        n = _list_arg(args[0], "length").shape[0]
        return number(np.full(ctx.size, float(n)))

    return call


def _var(ddof: int) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 1)
        with np.errstate(all="ignore"):
            out = np.nanvar(_list_arg(args[0], "var"), axis=0, ddof=ddof)
        return number(_out(out))

    return call


def _quantile(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 2)
    data = _list_arg(args[0], "quantile")
    q_arr = _arr(args[1])
    if q_arr.ndim >= 2:
        raise MathError("la posizione del quantile non può essere una lista")
    q = np.broadcast_to(q_arr, (data.shape[-1],))
    out = np.full(data.shape[-1], np.nan)
    for s in range(data.shape[-1]):
        vals = data[:, s]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[s] = np.quantile(vals, np.clip(q[s], 0.0, 1.0))
    return number(out)


def _sort(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 1)
    return numeric(np.sort(_list_arg(args[0], "sort"), axis=0))


def _unique(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 1)
    data = _list_arg(args[0], "unique")
    n, s = data.shape
    out = np.full_like(data, np.nan)
    for k in range(s):
        vals = np.unique(data[np.isfinite(data[:, k]), k])
        out[: vals.size, k] = vals
    counts = np.count_nonzero(np.isfinite(out), axis=0)
    keep = max(int(counts.max()) if counts.size else 0, 1)
    return numeric(out[:keep])


def _shuffle(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 1)
    data = _list_arg(args[0], "shuffle")
    out = np.full_like(data, np.nan)
    for k in range(data.shape[1]):
        vals = data[:, k]
        vals = vals[np.isfinite(vals)]
        ctx.rng.shuffle(vals)
        out[: vals.size, k] = vals
    return numeric(out)


def _random(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity_in(args, 0, 2)
    if not args:
        return number(ctx.rng.random(ctx.size))
    if args[0].kind == KIND_DIST:
        # random(dist, n): a list of n draws, one column per sample.
        _arity(args, 2)
        n_arr = _arr(args[1])
        finite = n_arr[np.isfinite(n_arr)]
        if finite.size == 0:
            raise MathError("random(dist, n): n non è definito")
        n = int(round(float(finite.reshape(-1)[0])))
        if n < 0 or n > MAX_RANDOM_DRAW:
            raise MathError(f"random(dist, n): n deve essere tra 0 e {MAX_RANDOM_DRAW}")
        from .stats import dist_random

        spec = args[0].data
        out = dist_random(spec.name, spec.keywords(), n, ctx.rng)
        return numeric(out[:, None] if ctx.size == 1 else out[:, None].repeat(ctx.size, axis=1))
    if len(args) == 1:
        lo = _arr(args[0])
        hi = lo + 1.0
    else:
        lo, hi = _arr(args[0]), _arr(args[1])
    with np.errstate(all="ignore"):
        out = lo + (hi - lo) * ctx.rng.random(np.broadcast(lo, hi).shape)
    return numeric(out)


def _corr(args: list[Value], ctx: BuiltinCtx) -> Value:
    from .values import align

    _arity(args, 2)
    a, b = align(_list_arg(args[0], "corr"), _list_arg(args[1], "corr"))
    out = np.full(a.shape[1], np.nan)
    for s in range(a.shape[1]):
        ok = np.isfinite(a[:, s]) & np.isfinite(b[:, s])
        xa, xb = a[ok, s], b[ok, s]
        if xa.size >= 2 and xa.std() > 0 and xb.std() > 0:
            out[s] = np.corrcoef(xa, xb)[0, 1]
    return number(out)


def _join(args: list[Value], ctx: BuiltinCtx) -> Value:
    """join(L1, L2, ...): the lists one after the other (NaN gaps kept)."""
    _arity_in(args, 1, 64)
    arrays = [_list_arg(v, "join") for v in args]
    return numeric(np.concatenate(arrays, axis=0))


BUILTINS["mean"] = _reduce_axis(np.nanmean)
BUILTINS["median"] = _reduce_axis(np.nanmedian)
BUILTINS["total"] = _total
BUILTINS["length"] = _length(False)
BUILTINS["count"] = _length(True)
BUILTINS["stdev"] = _var(1)
BUILTINS["stdevp"] = _var(0)
BUILTINS["var"] = _var(1)
BUILTINS["quantile"] = _quantile
BUILTINS["sort"] = _sort
BUILTINS["unique"] = _unique
BUILTINS["shuffle"] = _shuffle
BUILTINS["random"] = _random
BUILTINS["corr"] = _corr
BUILTINS["join"] = _join


# -- distributions and statistical plots ------------------------------------

def _scalar_channel(v: Value, name: str) -> np.ndarray:
    arr = _arr(v)
    flat = arr.reshape(-1)
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        raise MathError(f"{name} della distribuzione non è definito")
    return np.asarray(finite[0], dtype=np.float64)


def _distribution(fn_name: str, names: tuple[str, ...]) -> BuiltinFn:
    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        if len(args) != len(names):
            raise MathError(f"la distribuzione richiede {len(names)} parametri")
        values = [_scalar_channel(arg, key) for key, arg in zip(names, args)]
        if fn_name == "uniform":  # uniform(a, b) -> loc=a, scale=b-a
            values[1] = values[1] - values[0]
        return distribution(fn_name, dict(zip(names, values)))

    return call


BUILTINS["normal"] = _distribution("normal", ("loc", "scale"))
BUILTINS["uniform"] = _distribution("uniform", ("loc", "scale"))
BUILTINS["binomial"] = _distribution("binomial", ("n", "p"))
BUILTINS["poisson"] = _distribution("poisson", ("mu",))
BUILTINS["tdist"] = _distribution("tdist", ("df",))


def _stat_plot(kind: str, needs_width: bool) -> BuiltinFn:
    from .stats import PLOT_FUNCTIONS

    def call(args: list[Value], ctx: BuiltinCtx) -> Value:
        _arity(args, 2 if needs_width else 1)
        data = _list_arg(args[0], kind)
        width = 1.0
        if needs_width:
            w_arr = _arr(args[1]).reshape(-1)
            finite = w_arr[np.isfinite(w_arr)]
            if finite.size == 0:
                raise MathError("la larghezza delle classi non è definita")
            width = float(finite[0])
        if needs_width:
            points, segs, groups = PLOT_FUNCTIONS[kind](data, width)
        else:
            points, segs, groups = PLOT_FUNCTIONS[kind](data)
        return statplot(kind, points, segs, groups)

    return call


BUILTINS["histogram"] = _stat_plot("histogram", True)
BUILTINS["dotplot"] = _stat_plot("dotplot", False)
BUILTINS["boxplot"] = _stat_plot("boxplot", False)


# -- point / color functions ----------------------------------------------

def _distance(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 2)
    # expect_point returns the coordinate tuple itself: no ``.data`` here
    # (phase 14a fix: the old ``pa.data`` raised AttributeError).
    pa, pb = expect_point(args[0], "distance"), expect_point(args[1], "distance")
    if len(pa) != len(pb):
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    total = np.zeros(np.broadcast(*[c for c in pa + pb]).shape)
    for ca, cb in zip(pa, pb):
        with np.errstate(all="ignore"):
            total = total + (ca - cb) ** 2
    with np.errstate(all="ignore"):
        out = np.sqrt(total)
    return numeric(out)


def _midpoint(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 2)
    pa, pb = expect_point(args[0], "midpoint"), expect_point(args[1], "midpoint")
    if len(pa) != len(pb):
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    coords = tuple((ca + cb) / 2.0 for ca, cb in zip(pa, pb))
    return point(coords, args[0].is_list or args[1].is_list)


def _segment(args: list[Value], ctx: BuiltinCtx) -> Value:
    """The segment from point A to point B: a list of two 2D or 3D points.

    ``segment((1, 2), (4, 6))`` and ``vector((0, 0), (1, 1))`` evaluate the
    same way; the difference is only how the UI draws them (phase 10)."""
    _arity(args, 2)
    pa, pb = expect_point(args[0], "segment"), expect_point(args[1], "segment")
    if len(pa) != len(pb):
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    coords = tuple(np.stack([ca, cb], axis=0) for ca, cb in zip(pa, pb))
    return point(tuple(np.atleast_2d(c) for c in coords), True)


def _sphere(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``sphere(center, radius)``: the 3D sampler builds the mesh from
    the two arguments (phase 11); as a value the row keeps its center
    point, so the line never fails for lack of a builtin."""
    _arity(args, 2)
    expect_point(args[0], "sphere")
    expect_number(args[1], "il raggio")
    return args[0]


def _triangle(args: list[Value], ctx: BuiltinCtx) -> Value:
    """``triangle(p, q, r)``: a list of the three corners; the 3D
    sampler draws the single triangle between them (phase 11)."""
    _arity(args, 3)
    pts = [expect_point(a, "triangle") for a in args]
    if len({len(p) for p in pts}) != 1:
        raise MathError("i punti devono avere lo stesso numero di coordinate")
    coords = tuple(np.stack([p[k] for p in pts], axis=0) for k in range(len(pts[0])))
    return point(
        tuple(np.atleast_2d(c) for c in coords), args[0].is_list or args[1].is_list
        or args[2].is_list
    )


def _channel(x: np.ndarray, name: str) -> float:
    arr = _arr(x)
    if arr.ndim >= 2:
        raise MathError(f"{name} del colore non può essere una lista")
    if arr.size == 0:
        raise MathError(f"{name} del colore non è definito")
    return float(arr[0])


def _rgb(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 3)
    r, g, b = (_channel(args[i], "rosso, verde o blu") for i in range(3))
    return color((min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0)))


def _hsv(args: list[Value], ctx: BuiltinCtx) -> Value:
    _arity(args, 3)
    h, s, v = (_channel(args[i], "colore") for i in range(3))
    h = (h % 360.0) / 60.0
    i, f = int(h), h - int(h)
    s = min(max(s, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    rgb = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[i % 6]
    return color(rgb)


BUILTINS["distance"] = _distance
BUILTINS["midpoint"] = _midpoint
BUILTINS["segment"] = _segment
BUILTINS["vector"] = _segment
BUILTINS["sphere"] = _sphere
BUILTINS["triangle"] = _triangle
BUILTINS["rgb"] = _rgb
BUILTINS["hsv"] = _hsv
