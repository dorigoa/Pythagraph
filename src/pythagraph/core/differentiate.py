"""Symbolic differentiation of the AST (phase 9).

``differentiate(node, var, context)`` returns a new node for the derivative
or ``None`` when the expression cannot be handled (recursion, randomness,
list functions, factorials): the caller falls back to numerics.

``context`` is a mapping ``name -> (params, body)`` of user definitions
(variables are definitions with no parameters); a ``Workspace`` is also
accepted (duck-typed ``function_defs()``).  Definitions are substituted, so
a slider or a regression parameter (a definition of a number) derives to
zero and a variable defined from ``x`` derives correctly.

Rules kept light on purpose; :func:`core.simplify.simplify` cleans the
result.  With the degree angle unit the trigonometric rules carry the
``pi/180`` factor read at build time from ``builtins.angle_scale()``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from . import builtins
from .ast import (
    Binary,
    Call,
    CallOrMul,
    Derivative,
    Equation,
    Index,
    Integral,
    ListComp,
    Member,
    Name,
    Node,
    Num,
    Piecewise,
    Point,
    Prime,
    Reduce,
    Restrict,
    Unary,
    With,
)
from .names import CONSTANTS
from .simplify import fold_constant, node_count, simplify

MAX_DERIV_NODES = 5_000
_MAX_BUILT = 40_000

Defs = Mapping[str, tuple[tuple[str, ...], Node]]

_LOG_BASE_RE = re.compile(r"^(?:ln|log)_([0-9]+(?:\.[0-9]+)?)$")


class _TooBig(Exception):
    pass


class _State:
    """Budget for nodes built during one differentiation."""

    def __init__(self) -> None:
        self.built = 0

    def grew(self) -> None:
        self.built += 1
        if self.built > _MAX_BUILT:
            raise _TooBig


# -- node builders ----------------------------------------------------------


def _c(value: float, pos: Any = None) -> Node:
    start, end = _pos(pos)
    return Num(float(value), start, end)


def _pos(pos: Any) -> tuple[int, int]:
    return (getattr(pos, "start", 0), getattr(pos, "end", 0))


def _mk(cls: type, args: tuple, pos: Any) -> Any:
    start, end = _pos(pos)
    return cls(*args, start, end)


def _neg(n: Node, st: _State) -> Node:
    st.grew()
    if isinstance(n, Num):
        return Num(-n.value, n.start, n.end)
    return _mk(Unary, ("-", n), n)


def _add(*parts: Node, st: _State | None = None) -> Node:
    state = st or _State()
    out = parts[0]
    for part in parts[1:]:
        if _is_zero_num(part):
            continue
        if _is_zero_num(out):
            out = part
            continue
        state.grew()
        out = simplify(_mk(Binary, ("+", out, part), out))
    return out


def _sum(parts: list[Node], st: _State) -> Node:
    if not parts:
        return _c(0.0, st)
    return _add(*parts, st=st)


def _mul(a: Node, b: Node, st: _State) -> Node:
    st.grew()
    if _is_zero_num(a) or _is_zero_num(b):
        return _c(0.0, a)
    return simplify(_mk(Binary, ("*", a, b), a))


def _div(a: Node, b: Node, st: _State) -> Node:
    st.grew()
    if isinstance(b, Num) and b.value == 1.0:
        return a
    return simplify(_mk(Binary, ("/", a, b), a))


def _pow(b: Node, e: Node, st: _State) -> Node:
    st.grew()
    return simplify(_mk(Binary, ("^", b, e), b))


def _call(name: str, arg: Node, st: _State, pos: Any = None) -> Node:
    st.grew()
    return _mk(Call, (Name(name, *_pos(pos or arg)), (arg,)), pos or arg)


def _is_zero_num(n: Node) -> bool:
    return isinstance(n, Num) and n.value == 0.0


def _one(pos: Any, st: _State) -> Node:
    return _c(1.0, pos)


# -- substitution (respects binders) -----------------------------------------


def _subst(node: Node, mapping: Mapping[str, Node]) -> Node:
    """Replace free ``Name`` occurrences of ``mapping`` keys."""
    return _subst_in(node, mapping, frozenset())


def _subst_in(value: object, mapping: Mapping[str, Node], bound: frozenset) -> object:
    if isinstance(value, Name):
        if value.name in bound:
            return value
        return mapping.get(value.name, value)
    if isinstance(value, (Reduce, Integral)):
        low = _subst_in(value.low, mapping, bound)
        high = _subst_in(value.high, mapping, bound)
        inner = bound | {value.variable.name}
        body = _subst_in(value.body, mapping, inner)
        return _replace(value, low=low, high=high, body=body)
    if isinstance(value, (ListComp, With)):
        bindings = tuple(
            (n, _subst_in(v, mapping, bound)) for n, v in value.bindings
        )
        inner = bound | {n.name for n, _ in value.bindings}
        expr = _subst_in(value.expr, mapping, inner)
        if isinstance(value, ListComp):
            return _replace(value, bindings=bindings, expr=expr)
        return _replace(value, bindings=bindings, expr=expr)
    if isinstance(value, Equation):
        left = _subst_in(value.left, mapping, bound)
        inner = bound
        if isinstance(value.left, (Call, CallOrMul)):
            inner = bound | {
                a.name for a in value.left.args if isinstance(a, Name)
            }
        right = _subst_in(value.right, mapping, inner)
        return _replace(value, left=left, right=right)
    if isinstance(value, tuple):
        new = tuple(_subst_in(item, mapping, bound) for item in value)
        return new if any(a is not b for a, b in zip(value, new)) else value
    if hasattr(value, "__dataclass_fields__") and hasattr(value, "start"):
        updates = {}
        changed = False
        for f in value.__dataclass_fields__.values():
            if not f.compare:
                continue
            old = getattr(value, f.name)
            new = _subst_in(old, mapping, bound)
            if new is not old:
                updates[f.name] = new
                changed = True
        return _replace(value, **updates) if changed else value
    return value


def _replace(node: Any, **updates: object) -> Any:
    import dataclasses

    if not updates:
        return node
    clean = {k: v for k, v in updates.items() if v is not None}
    if not dataclasses.is_dataclass(node):
        return node
    try:
        return dataclasses.replace(node, **clean)
    except TypeError:
        return node


# -- built-in derivative rules ------------------------------------------------


def _rule_sin(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_c(k, u), _mul(_call("cos", u, st), du, st), st)


def _rule_cos(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_neg(_c(k, u), st), _mul(_call("sin", u, st), du, st), st)


def _rule_tan(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_c(k, u), _mul(_pow(_call("sec", u, st), _c(2, u), st), du, st), st)


def _rule_sec(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(
        _c(k, u), _mul(_call("sec", u, st), _mul(_call("tan", u, st), du, st), st), st
    )


def _rule_csc(u: Node, du: Node, k: float, st: _State) -> Node:
    inner = _mul(_pow(_call("csc", u, st), _c(2, u), st), du, st)
    return _neg(_mul(_c(k, u), inner, st), st)


def _rule_cot(u: Node, du: Node, k: float, st: _State) -> Node:
    inner = _mul(_pow(_call("csc", u, st), _c(2, u), st), du, st)
    return _neg(_mul(_c(k, u), inner, st), st)


def _rule_sinh(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_call("cosh", u, st), du, st)


def _rule_cosh(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_call("sinh", u, st), du, st)


def _rule_tanh(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_pow(_call("sech", u, st), _c(2, u), st), du, st)


def _rule_sech(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(_mul(_call("sech", u, st), _mul(_call("tanh", u, st), du, st), st), st)


def _rule_csch(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(
        _mul(_call("csch", u, st), _mul(_call("coth", u, st), du, st), st), st
    )


def _rule_coth(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(
        _mul(_pow(_call("csch", u, st), _c(2, u), st), du, st), st
    )


def _sqrt_of(n: Node, st: _State) -> Node:
    return _call("sqrt", n, st)


def _rule_asin(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _mul(_c(k, u), _sqrt_of(_add(_c(1, u), _neg(_pow(u, _c(2, u), st), st), st=st), st), st)
    return _div(du, den, st)


def _rule_acos(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(_rule_asin(u, du, k, st), st)


def _rule_atan(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _mul(_c(k, u), _add(_c(1, u), _pow(u, _c(2, u), st), st=st), st)
    return _div(du, den, st)


def _rule_acot(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(_rule_atan(u, du, k, st), st)


def _abs_u(u: Node, st: _State) -> Node:
    return _call("abs", u, st)


def _rule_asec(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _mul(
        _c(k, u),
        _mul(
            _abs_u(u, st),
            _sqrt_of(_add(_pow(u, _c(2, u), st), _c(-1, u), st=st), st),
            st,
        ),
        st,
    )
    return _div(du, den, st)


def _rule_acsc(u: Node, du: Node, k: float, st: _State) -> Node:
    return _neg(_rule_asec(u, du, k, st), st)


def _rule_asinh(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _sqrt_of(_add(_c(1, u), _pow(u, _c(2, u), st), st=st), st)
    return _div(du, den, st)


def _rule_acosh(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _sqrt_of(_add(_pow(u, _c(2, u), st), _c(-1, u), st=st), st)
    return _div(du, den, st)


def _rule_atanh(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _add(_c(1, u), _neg(_pow(u, _c(2, u), st), st), st=st)
    return _div(du, den, st)


def _rule_acoth(u: Node, du: Node, k: float, st: _State) -> Node:
    return _rule_atanh(u, du, k, st)


def _rule_asech(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _mul(
        u,
        _sqrt_of(_add(_c(1, u), _neg(_pow(u, _c(2, u), st), st), st=st), st),
        st,
    )
    return _neg(_div(du, den, st), st)


def _rule_acsch(u: Node, du: Node, k: float, st: _State) -> Node:
    den = _mul(
        _abs_u(u, st), _sqrt_of(_add(_c(1, u), _pow(u, _c(2, u), st), st=st), st), st
    )
    return _neg(_div(du, den, st), st)


def _rule_exp(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_call("exp", u, st), du, st)


def _rule_ln(u: Node, du: Node, k: float, st: _State) -> Node:
    return _div(du, u, st)


def _rule_log(u: Node, du: Node, k: float, st: _State) -> Node:
    import math

    return _div(du, _mul(u, _c(math.log(10.0), u), st), st)


def _rule_sqrt(u: Node, du: Node, k: float, st: _State) -> Node:
    return _div(du, _mul(_c(2, u), _sqrt_of(u, st), st), st)


def _rule_cbrt(u: Node, du: Node, k: float, st: _State) -> Node:
    return _div(du, _mul(_c(3, u), _pow(_call("cbrt", u, st), _c(2, u), st), st), st)


def _rule_abs(u: Node, du: Node, k: float, st: _State) -> Node:
    return _mul(_call("sign", u, st), du, st)


def _rule_zero(u: Node, du: Node, k: float, st: _State) -> Node:
    return _c(0.0, u)


# name -> rule of the one-argument reserved functions
_RULES: dict[str, Callable[[Node, Node, float, _State], Node]] = {
    "sin": _rule_sin,
    "cos": _rule_cos,
    "tan": _rule_tan,
    "sec": _rule_sec,
    "csc": _rule_csc,
    "cot": _rule_cot,
    "sinh": _rule_sinh,
    "cosh": _rule_cosh,
    "tanh": _rule_tanh,
    "sech": _rule_sech,
    "csch": _rule_csch,
    "coth": _rule_coth,
    "asin": _rule_asin,
    "arcsin": _rule_asin,
    "acos": _rule_acos,
    "arccos": _rule_acos,
    "atan": _rule_atan,
    "arctan": _rule_atan,
    "acot": _rule_acot,
    "arccot": _rule_acot,
    "asec": _rule_asec,
    "arcsec": _rule_asec,
    "acsc": _rule_acsc,
    "arccsc": _rule_acsc,
    "asinh": _rule_asinh,
    "arcsinh": _rule_asinh,
    "acosh": _rule_acosh,
    "arccosh": _rule_acosh,
    "atanh": _rule_atanh,
    "arctanh": _rule_atanh,
    "acoth": _rule_acoth,
    "arccoth": _rule_acoth,
    "asech": _rule_asech,
    "arcsech": _rule_asech,
    "acsch": _rule_acsch,
    "arcsch": _rule_acsch,
    "exp": _rule_exp,
    "ln": _rule_ln,
    "log": _rule_log,
    "sqrt": _rule_sqrt,
    "cbrt": _rule_cbrt,
    "abs": _rule_abs,
    "sign": _rule_zero,
    "floor": _rule_zero,
    "ceil": _rule_zero,
    "round": _rule_zero,
}

# Reserved names whose derivative is simply not expressible: numerics take
# over for the whole expression.
_NOT_DIFFERENTIABLE = frozenset(
    {
        "mod", "gcd", "lcm", "min", "max", "nCr", "nPr", "nthroot", "random",
        "mean", "median", "total", "length", "count", "stdev", "stdevp",
        "var", "quantile", "sort", "unique", "shuffle", "corr", "join",
        "normal", "uniform", "binomial", "poisson", "tdist",
        "histogram", "dotplot", "boxplot", "distance", "midpoint",
        "rgb", "hsv",
        # phase 14a: geometric objects, constructions, measures,
        # transformations (the numeric derivative takes over)
        "segment", "vector", "line", "ray", "circle", "arc", "polygon",
        "angle", "parallel", "perpendicular", "bisector", "intersection",
        "glider", "perimeter", "area", "radius", "slope",
        "translate", "rotate", "reflect", "dilate",
    }
)


# -- the recursive worker ------------------------------------------------------


class _Deriver:
    def __init__(self, defs: Defs, order_scale: float) -> None:
        self.defs = defs
        self.k = order_scale
        self.st = _State()

    def d(self, node: Node, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        try:
            return self._d(node, var, bound, stack)
        except _TooBig:
            return None

    def _d(self, node: Node, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        st = self.st
        if isinstance(node, Num):
            return _c(0.0, node)
        if isinstance(node, Name):
            return self._d_name(node, var, bound, stack)
        if isinstance(node, Unary):
            du = self._d(node.operand, var, bound, stack)
            if du is None:
                return None
            if node.op == "-":
                return _neg(du, st)
            # sqrt(u)
            return _div(du, _mul(_c(2, node), _sqrt_of(node.operand, st), st), st)
        if isinstance(node, Binary):
            return self._d_binary(node, var, bound, stack)
        if isinstance(node, Restrict):
            de = self._d(node.expr, var, bound, stack)
            if de is None:
                return None
            st.grew()
            return _mk(Restrict, (de, node.condition), node)
        if isinstance(node, Piecewise):
            branches = []
            for cond, value in node.branches:
                if value is None:
                    branches.append((cond, None))
                    continue
                dv = self._d(value, var, bound, stack)
                if dv is None:
                    return None
                branches.append((cond, dv))
            st.grew()
            return _mk(Piecewise, (tuple(branches),), node)
        if isinstance(node, Reduce):
            return self._d_reduce(node, var, bound, stack)
        if isinstance(node, Integral):
            return self._d_integral(node, var, bound, stack)
        if isinstance(node, With):
            return self._d_with(node, var, bound, stack)
        if isinstance(node, Derivative):
            inner = self._d(node.expr, node.variable.name, bound, stack)
            if inner is None:
                return None
            return self._d(inner, var, bound, stack)
        if isinstance(node, Prime):
            cur: Node = node.expr
            for _ in range(node.order):
                nxt = self._d(cur, "x", bound, stack)
                if nxt is None:
                    return None
                cur = nxt
            return self._d(cur, var, bound, stack)
        if isinstance(node, Point):
            coords = []
            for cnode in node.coords:
                dc = self._d(cnode, var, bound, stack)
                if dc is None:
                    return None
                coords.append(dc)
            st.grew()
            return _mk(Point, (tuple(coords),), node)
        if isinstance(node, Member):
            if node.axis not in ("x", "y", "z"):
                return None
            dt = self._d(node.target, var, bound, stack)
            if dt is None:
                return None
            st.grew()
            return _mk(Member, (dt, node.axis), node)
        if isinstance(node, Index):
            dt = self._d(node.target, var, bound, stack)
            if dt is None:
                return None
            st.grew()
            return _mk(Index, (dt, node.index), node)
        if isinstance(node, (Call, CallOrMul)):
            return self._d_call(node, var, bound, stack)
        return None  # Compare, lists, equations, empty, ...

    # -- leaves and composites ------------------------------------------------

    def _d_name(self, node: Name, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        if node.name == var and node.name not in bound:
            return _c(1.0, node)
        if node.name in bound or node.name in CONSTANTS:
            return _c(0.0, node)
        definition = self.defs.get(node.name)
        if definition is not None:
            params, body = definition
            if not params:
                return self._d(body, var, bound, stack | {node.name})
            return _c(0.0, node)
        return _c(0.0, node)

    def _d_binary(self, node: Binary, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        st = self.st
        a, b = node.left, node.right
        if node.op in ("+", "-"):
            da = self._d(a, var, bound, stack)
            db = self._d(b, var, bound, stack)
            if da is None or db is None:
                return None
            if node.op == "+":
                return _add(da, db, st=st)
            return simplify(_mk(Binary, ("-", da, db), node))
        if node.op == "*":
            da = self._d(a, var, bound, stack)
            db = self._d(b, var, bound, stack)
            if da is None or db is None:
                return None
            return _add(_mul(da, b, st), _mul(a, db, st), st=st)
        if node.op == "/":
            da = self._d(a, var, bound, stack)
            db = self._d(b, var, bound, stack)
            if da is None or db is None:
                return None
            top = _add(_mul(da, b, st), _neg(_mul(a, db, st), st), st=st)
            return _div(top, _pow(b, _c(2, b), st), st)
        # power, the three cases
        eb = fold_constant(b)
        ea = fold_constant(a)
        da = self._d(a, var, bound, stack)
        db = None if eb is not None else self._d(b, var, bound, stack)
        if eb is not None:  # u(x)^c
            if eb == 0.0:
                return _c(0.0, node)
            if eb == 1.0:
                assert da is not None
                return da
            assert da is not None
            return _mul(
                _c(eb, b), _mul(_pow(a, _c(eb - 1.0, b), st), da, st), st
            )
        if ea is not None:  # c^v(x)
            assert db is not None
            if ea <= 0.0:
                return None  # complex for generic exponents
            ln_c = _call("ln", _c(ea, a), st)
            return _mul(_pow(_c(ea, a), b, st), _mul(ln_c, db, st), st)
        assert da is not None and db is not None
        # u^v = u^v * (v' ln u + v u' / u)
        term1 = _mul(db, _call("ln", a, st), st)
        term2 = _div(_mul(b, da, st), a, st)
        return _mul(_pow(a, b, st), _add(term1, term2, st=st), st)

    def _d_reduce(self, node: Reduce, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        if node.op != "sum":
            return None  # a product derivative is not expressible here
        from .classify import free_names

        inner = bound | {node.variable.name}
        if var in (free_names(node.low) | free_names(node.high)) - bound:
            return None  # variable summation bounds
        body = self._d(node.body, var, inner, stack)
        if body is None:
            return None
        self.st.grew()
        return _mk(Reduce, ("sum", node.variable, node.low, node.high, body), node)

    def _d_integral(self, node: Integral, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        st = self.st
        tv = node.variable.name
        if tv == var:
            return None
        inner = bound | {tv}
        df = self._d(node.body, var, inner, stack)
        db = self._d(node.high, var, bound, stack)
        da = self._d(node.low, var, bound, stack)
        if df is None or db is None or da is None:
            return None
        parts: list[Node] = []
        if not _is_zero_num(db):
            fb = _subst(node.body, {tv: node.high})
            parts.append(_mul(fb, db, st))
        if not _is_zero_num(da):
            fa = _subst(node.body, {tv: node.low})
            parts.append(_neg(_mul(fa, da, st), st))
        if not _is_zero_num(df):
            st.grew()
            parts.append(_mk(Integral, (node.variable, node.low, node.high, df), node))
        return _sum(parts, st)

    def _d_with(self, node: With, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        subs: dict[str, Node] = {}
        for name_node, value in node.bindings:
            subs[name_node.name] = _subst(value, subs)
        expanded = _subst(node.expr, subs)
        return self._d(expanded, var, bound, stack)

    def _d_call(self, node: Any, var: str, bound: frozenset, stack: frozenset) -> Node | None:
        st = self.st
        if isinstance(node.func, Member):
            return None  # dist.pdf / dist.cdf
        if not isinstance(node.func, Name):
            return None
        name = node.func.name
        if not node.args:
            return self._d(node.func, var, bound, stack)
        das = [self._d(arg, var, bound, stack) for arg in node.args]
        if any(d is None for d in das):
            return None
        if name in _NOT_DIFFERENTIABLE:
            return None
        if name == "nthroot":
            if len(node.args) != 2 or das[0] is None:
                return None
            order = fold_constant(node.args[0])
            if order is None or order == 0.0:
                return None
            u, du = node.args[1], das[1]
            assert du is not None
            return _mul(
                _c(1.0 / order, node), _mul(_pow(u, _c(1.0 / order - 1.0, u), st), du, st), st
            )
        match = _LOG_BASE_RE.match(name)
        if match is not None:
            base = float(match.group(1))
            u, du = node.args[0], das[0]
            assert du is not None
            import math

            return _div(du, _mul(u, _c(math.log(base), node), st), st)
        rule = _RULES.get(name)
        if rule is not None:
            if len(node.args) != 1:
                return None
            du = das[0]
            assert du is not None
            return rule(node.args[0], du, self.k, st)
        definition = self.defs.get(name)
        if definition is not None:
            params, body = definition
            if name in stack or len(node.args) != len(params):
                return None
            if any(isinstance(a, Name) and a.name == name for a in node.args):
                return None
            expanded = _subst(body, dict(zip(params, node.args)))
            if node_count(expanded) > MAX_DERIV_NODES:
                return None
            return self._d(expanded, var, bound, stack | {name})
        if name in CONSTANTS:
            return None  # calling a constant is an evaluation error anyway
        return None  # unknown: let numerics answer


# -- public API ----------------------------------------------------------------


def _as_defs(context: object) -> Defs:
    if context is None:
        return {}
    getter = getattr(context, "function_defs", None)
    if callable(getter):
        return getter()  # type: ignore[no-any-return]
    return context  # type: ignore[return-value]


def _defs_sig(defs: Defs) -> tuple:
    return tuple(sorted((name, params, body) for name, (params, body) in defs.items()))


_CACHE: dict[tuple, Node | None] = {}
_CACHE_MAX = 512


def differentiate(node: Node, var: str, context: object = None, order: int = 1) -> Node | None:
    """``order``-th derivative of ``node`` wrt ``var``; ``None`` = numerics.

    ``context``: user definitions (``name -> (params, body)``) or a
    ``Workspace``.  Results are cached per (node, var, definitions, angle
    unit).
    """
    if order < 1 or order > 4:
        return None
    defs = _as_defs(context)
    key = (node, var, order, _defs_sig(defs), builtins.angle_scale())
    cached = _CACHE.get(key)
    if key in _CACHE:
        return cached
    result = _differentiate(node, var, defs, order)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = result
    return result


def _differentiate(node: Node, var: str, defs: Defs, order: int) -> Node | None:
    if node_count(node) > MAX_DERIV_NODES:
        return None
    deriver = _Deriver(defs, builtins.angle_scale())
    current = node
    for _ in range(order):
        derived = deriver.d(current, var, frozenset(), frozenset())
        if derived is None:
            return None
        if node_count(derived) > MAX_DERIV_NODES:
            return None
        current = simplify(derived)
        deriver.st = _State()
    return current
