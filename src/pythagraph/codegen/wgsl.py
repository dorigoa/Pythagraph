"""Translate the resolved AST into a WGSL function (phase 12a).

``compile_expr`` emits ``fn f(x, y, z) -> vec2f`` (value and validity);
``compile_condition`` emits ``fn cond(x, y, z) -> bool`` as the conjunction
of the atomic comparisons.  The shape is SSA: every subexpression becomes a
pair ``vN`` (value) and ``kN`` (validity), because WGSL may assume that NaN
and infinities do not exist.  Sliders (``NUMBER_DEF`` lines) are read from
the ``params`` uniform, never written into the text; every other definition
is inlined.  Anything the GPU model cannot express raises ``Unsupported``
with an Italian reason for the user.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..core import builtins as core_builtins
from ..core.ast import (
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
from ..core.builtins import _ANGLE_INPUT, _ANGLE_OUTPUT
from ..core.errors import MathError
from ..core.evaluator import SAMPLED_SET, _odd_fraction
from ..core.names import FUNCTIONS
from ..core.workspace import Workspace
from .runtime import RUNTIME

MAX_SLIDERS = 64  # params has 16 rows of 4 floats
MAX_NODES = 20_000  # inlined expansion budget
MAX_REDUCE_TERMS = 256  # unrolled terms of one sum/product
MAX_REDUCE_TOTAL = 1_024  # unrolled terms across nested sums
MAX_INT_EXP = 16  # constant integer exponents expanded by multiplication

# Constants with a float64 value; "infinity" is not translatable.
_CONST_VALUES = {"pi": math.pi, "e": math.e, "tau": math.tau}

_LOG_BASE_RE = re.compile(r"^(?:ln|log)_([A-Za-z0-9]+)$")


def _arc_alias(name: str) -> str | None:
    """``"arcsin" -> "asin"`` and friends; ``None`` when not an alias."""
    if name.startswith("arc") and ("a" + name[3:]) in _TRANSLATABLE:
        return "a" + name[3:]
    return None

_ONE_ARG = (
    "exp", "ln", "log", "sqrt", "cbrt", "abs", "sign", "floor", "ceil",
    "round", "sin", "cos", "tan", "sec", "csc", "cot",
    "sinh", "cosh", "tanh", "sech", "csch", "coth",
    "asin", "acos", "atan", "asec", "acsc", "acot",
    "asinh", "acosh", "atanh", "asech", "acsch", "acoth",
)
_TWO_ARG = ("mod", "min", "max", "nthroot")
_TRANSLATABLE = frozenset(_ONE_ARG + _TWO_ARG)


@dataclass(frozen=True)
class CompiledShader:
    """Generated WGSL, ready for the compile check and (later) the GPU."""

    source: str  # runtime necessario + funzioni generate, senza entry point
    uniforms: tuple[str, ...]  # nomi degli slider, nell'ordine dell'uniform
    node_count: int


@dataclass(frozen=True)
class Unsupported:
    """The line cannot be translated; ``reason`` is Italian, per l'utente."""

    reason: str


class _Nope(Exception):
    """Internal carrier of an ``Unsupported`` reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _Val:
    """One SSA subexpression: value name and validity expression."""

    v: str
    k: str


def _lit(value: float) -> str:
    """A WGSL float literal with exponent and suffix, e.g. ``1.5e0f``."""
    return f"{value:e}f"


def _const(node: Any) -> tuple[bool, float]:
    """``(is_constant, value)`` for subtrees of pure numbers and pi/e/tau.

    Constant arithmetic runs here in float64 so the WGSL text never holds a
    constant division by zero; an invalid constant raises ``_Nope``.
    """
    if isinstance(node, Num):
        value = float(node.value)
        if not math.isfinite(value) or abs(value) > 1e30:
            raise _Nope("valore costante troppo grande (oltre 1e30)")
        return True, value
    if isinstance(node, Name):
        if node.name in _CONST_VALUES:
            return True, _CONST_VALUES[node.name]
        if node.name == "infinity":
            raise _Nope("infinity non si traduce in shader")
        return False, 0.0
    if isinstance(node, Unary) and node.op == "-":
        ok, value = _const(node.operand)
        return ok, -value
    if isinstance(node, Binary) and node.op in ("+", "-", "*", "/", "^"):
        ok_l, left = _const(node.left)
        ok_r, right = _const(node.right)
        if not (ok_l and ok_r):
            return False, 0.0
        value: float
        try:
            if node.op == "+":
                value = left + right
            elif node.op == "-":
                value = left - right
            elif node.op == "*":
                value = left * right
            elif node.op == "/":
                if right == 0.0:
                    raise _Nope("divisione per zero")
                value = left / right
            else:
                value = left ** right  # type: ignore[operator]
        except (OverflowError, ZeroDivisionError, ValueError, TypeError):
            raise _Nope("il valore costante non e definito") from None
        if isinstance(value, complex):
            raise _Nope("potenza non definita con base negativa")
        if not math.isfinite(value) or abs(value) > 1e30:
            raise _Nope("valore costante troppo grande (oltre 1e30)")
        return True, value
    return False, 0.0


class _Gen:
    """Emits the SSA pairs of one function; raises ``_Nope`` when stuck."""

    def __init__(self, ws: Workspace, variables: tuple[str, ...]) -> None:
        self.ws = ws
        self.variables = frozenset(variables)
        self.sliders = _collect_sliders(ws)
        if len(self.sliders) > MAX_SLIDERS:
            raise _Nope(f"troppe slider (massimo {MAX_SLIDERS})")
        self.slider_index = {name: i for i, name in enumerate(self.sliders)}
        self.defs = ws.function_defs()
        self.derive = ws.deriver()
        self.angle = core_builtins.angle_scale()
        self.lines: list[str] = []
        self.count = 0
        self.memo: dict[tuple[Any, int], _Val] = {}
        self.gen = 0  # bumped whenever the local scope changes
        self.locals: dict[str, _Val] = {}
        self.stack: list[str] = []  # user functions being expanded
        self.reduce_terms = 0

    # -- emission -----------------------------------------------------------

    def _emit(self, v_expr: str, k_expr: str) -> _Val:
        self.count += 1
        if self.count > MAX_NODES:
            raise _Nope("espressione troppo grande per la GPU")
        n = self.count
        self.lines.append(f"    let v{n} = {v_expr};")
        self.lines.append(f"    let k{n} = {k_expr};")
        return _Val(f"v{n}", f"k{n}")

    def _checked(self, raw: str, *ks: str) -> _Val:
        """Value with the 1e30 rule: beyond it the result is invalid, 0.0."""
        return self._emit(
            f"_fin({raw})", " && ".join((*ks, f"_ok({raw})"))
        )

    def expr(self, node: Any) -> _Val:
        key = (node, self.gen)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        val = self._expr(node)
        self.memo[key] = val
        return val

    def _expr(self, node: Any) -> _Val:
        const, value = _const(node)
        if const:
            return _Val(_lit(value), "true")
        if isinstance(node, Name):
            return self._name(node)
        if isinstance(node, Unary):
            return self._unary(node)
        if isinstance(node, Binary):
            return self._binary(node)
        if isinstance(node, Compare):
            return self._compare(node)
        if isinstance(node, (Call, CallOrMul)):
            return self._call(node)
        if isinstance(node, Prime):
            return self._derive(node.expr, "x", node.order)
        if isinstance(node, Derivative):
            var = node.variable.name if isinstance(node.variable, Name) else ""
            return self._derive(node.expr, var, 1)
        if isinstance(node, Equation):
            left, right = self.expr(node.left), self.expr(node.right)
            return self._checked(f"({left.v} - {right.v})", left.k, right.k)
        if isinstance(node, Piecewise):
            return self._piecewise(node)
        if isinstance(node, Restrict):
            return self._restrict(node)
        if isinstance(node, Reduce):
            return self._reduce(node)
        if isinstance(node, With):
            return self._with(node)
        if isinstance(node, (ListLit, ListRange, ListComp, Index, Point)):
            raise _Nope("liste e punti non si traducono in shader")
        if isinstance(node, Member):
            raise _Nope("pdf e cdf non si traducono in shader")
        if isinstance(node, Integral):
            raise _Nope("gli integrali non si traducono in shader")
        if isinstance(node, Factorial):
            raise _Nope("il fattoriale non si traduce in shader")
        if isinstance(node, Regression):
            raise _Nope("la regressione si calcola su CPU")
        if isinstance(node, (Action, ActionList, Empty)):
            raise _Nope("questa riga non e un valore da calcolare")
        raise _Nope("espressione non supportata")

    # -- leaves -------------------------------------------------------------

    def _name(self, node: Name) -> _Val:
        name = node.name
        local = self.locals.get(name)
        if local is not None:
            return local
        if name in self.variables:
            return self._emit(name, "true")
        index = self.slider_index.get(name)
        if index is not None:
            return self._emit(f"_slider({index}u)", "true")
        if name in self.defs:
            params, body = self.defs[name]
            if params:
                raise _Nope(f"«{name}» e una funzione: serve una chiamata")
            return self._expand(name, (), body)
        if name in ("x", "y", "z") or name in SAMPLED_SET:
            raise _Nope(f"la variabile {name} non e disponibile in questa riga")
        raise _Nope(f"nome sconosciuto: {name}")

    def _expand(self, name: str, args: tuple[Any, ...], body: Any) -> _Val:
        """Inline a user function or variable; recursion is refused."""
        if name in self.stack:
            raise _Nope(f"la funzione {name} e ricorsiva: non si traduce")
        params, body = self.defs[name]
        if len(args) != len(params):
            raise _Nope(f"la funzione {name} accetta {len(params)} argomenti")
        arg_vals = [self.expr(a) for a in args]
        saved = dict(self.locals)
        self.gen += 1
        self.stack.append(name)
        try:
            for param, val in zip(params, arg_vals):
                self.locals[param] = val
            return self.expr(body)
        finally:
            self.stack.pop()
            self.locals = saved

    # -- operators ----------------------------------------------------------

    def _unary(self, node: Unary) -> _Val:
        a = self.expr(node.operand)
        if node.op == "-":
            return self._checked(f"(-({a.v}))", a.k)
        if node.op == "sqrt":
            # Safe argument: sqrt of max(v, 0); negative input is invalid.
            return self._emit(f"sqrt(max({a.v}, 0.0f))", f"{a.k} && ({a.v} >= 0.0f)")
        raise _Nope("operatore non supportato")

    def _binary(self, node: Binary) -> _Val:
        a = self.expr(node.left)
        if node.op == "^":
            return self._power(a, node.right)
        b = self.expr(node.right)
        if node.op == "+":
            return self._checked(f"({a.v} + {b.v})", a.k, b.k)
        if node.op == "-":
            return self._checked(f"({a.v} - {b.v})", a.k, b.k)
        if node.op == "*":
            return self._checked(f"({a.v} * {b.v})", a.k, b.k)
        if node.op == "/":
            # Safe argument: divide by 1.0 when the denominator is zero.
            raw = f"({a.v} / select({b.v}, 1.0f, {b.v} == 0.0f))"
            return self._checked(raw, a.k, b.k, f"({b.v} != 0.0f)")
        raise _Nope("operatore non supportato")

    def _power(self, a: _Val, right: Any) -> _Val:
        """``a^right`` with the rules of ``core/values.power``."""
        const, value = _const(right)
        if const and float(value).is_integer():
            n = int(value)
            if 0 <= n <= MAX_INT_EXP:
                return self._int_power(a, n)
            if -MAX_INT_EXP <= n < 0:
                # Zero with a negative exponent is not valid: the safe
                # division turns it invalid instead of an infinity.
                pos = self._int_power(a, -n)
                return self._checked(
                    f"(1.0f / select(({pos.v}), 1.0f, {pos.v} == 0.0f))",
                    a.k,
                )
            raise _Nope("esponente intero troppo grande")
        frac = _odd_fraction(right)
        if frac is not None:
            return self._fraction_power(a, frac)
        b = self.expr(right)
        # Generic pow: negative base only with an integer exponent.  The
        # sign factor keeps every intermediate finite (abs base, +-1 sign).
        odd = f"(({b.v} - 2.0f * floor({b.v} * 0.5f)) != 0.0f)"
        sgn = f"select(1.0f, select(-1.0f, 1.0f, {odd}), {a.v} < 0.0f)"
        raw = f"(pow(abs({a.v}), {b.v}) * {sgn})"
        integer = f"({b.v} == floor({b.v}))"
        return self._checked(raw, a.k, b.k, f"(({a.v} >= 0.0f) || {integer})")

    def _int_power(self, a: _Val, n: int) -> _Val:
        """Constant integer exponent up to 16: repeated multiplications."""
        if n == 0:
            return _Val("1.0f", "true")  # 0^0 = 1
        result = a
        for _ in range(n - 1):
            result = self._checked(f"({result.v} * {a.v})", result.k, a.k)
        return result

    def _fraction_power(self, a: _Val, frac: tuple[int, int]) -> _Val:
        """Constant fraction with odd denominator: sign of the base."""
        p, q = frac
        exponent = p / q
        base = f"abs({a.v})"
        if exponent < 0.0:
            # Keep the pow base away from zero: 0^negative would be inf.
            base = f"select(abs({a.v}), 1.0f, {a.v} == 0.0f)"
        magnitude = f"pow({base}, {_lit(exponent)})"
        sign = f"sign({a.v})" if p % 2 != 0 else "1.0f"
        raw = f"({magnitude} * {sign})"
        ks = [a.k, f"_ok({raw})"]
        if exponent < 0.0:
            ks.append(f"({a.v} != 0.0f)")
        return self._checked(raw, *ks)

    def _compare(self, node: Compare) -> _Val:
        """Boolean as 0.0/1.0; an invalid side makes it false, as on CPU."""
        if not node.ops:
            raise _Nope("confronto senza operatori")
        conds = []
        for op, left, right in zip(node.ops, node.operands, node.operands[1:]):
            a, b = self.expr(left), self.expr(right)
            conds.append(f"({a.k} && {b.k} && ({a.v} {op} {b.v}))")
        cond = " && ".join(conds)
        return self._emit(f"select(0.0f, 1.0f, {cond})", "true")

    # -- calls ---------------------------------------------------------------

    def _call(self, node: Call | CallOrMul) -> _Val:
        func, args = node.func, node.args
        if isinstance(func, Member):
            raise _Nope("pdf e cdf non si traducono in shader")
        if isinstance(func, Name):
            name = func.name
            if _LOG_BASE_RE.match(name):
                return self._log_base_call(name, args)
            if name in _TRANSLATABLE or _arc_alias(name):
                return self._builtin(name, args)
            if name in FUNCTIONS:
                raise _Nope(f"«{name}» non si traduce in shader")
            if name in _CONST_VALUES or name == "infinity":
                raise _Nope(f"«{name}» non e una funzione")
            if name in self.defs:
                return self._expand(name, tuple(args), self.defs[name][1])
            raise _Nope(f"nome sconosciuto: {name}")
        if isinstance(node, CallOrMul):
            # Not a function name: an explicit product, like _call_or_mul.
            acc = self.expr(func)
            for arg in args:
                b = self.expr(arg)
                acc = self._checked(f"({acc.v} * {b.v})", acc.k, b.k)
            return acc
        raise _Nope("chiamata non supportata")

    def _log_base_call(self, name: str, args: tuple[Any, ...]) -> _Val:
        if len(args) != 1:
            raise _Nope(f"{name} richiede 1 argomento")
        try:
            base = float(_LOG_BASE_RE.match(name).group(1))  # type: ignore[union-attr]
        except ValueError:
            raise _Nope("la base del log deve essere un numero") from None
        if base <= 0.0 or base == 1.0:
            raise _Nope("base del log non valida")
        a = self.expr(args[0])
        factor = _lit(1.0 / math.log(base))
        raw = f"(log(select({a.v}, 1.0f, {a.v} <= 0.0f)) * {factor})"
        return self._checked(raw, a.k, f"({a.v} > 0.0f)")

    def _recip(self, a: _Val) -> _Val:
        raw = f"(1.0f / select({a.v}, 1.0f, {a.v} == 0.0f))"
        return self._checked(raw, a.k, f"({a.v} != 0.0f)")

    def _builtin(self, name: str, args: tuple[Any, ...]) -> _Val:
        canonical = _arc_alias(name) or name  # "arcsin" behaves like "asin"
        if name in ("min", "max") and len(args) == 1:
            raise _Nope(f"{name} su una lista non si traduce in shader")
        if canonical in _TWO_ARG and len(args) != 2:
            raise _Nope(f"{canonical} richiede 2 argomenti")
        if canonical in _ONE_ARG and len(args) != 1:
            raise _Nope(f"{canonical} richiede 1 argomento")
        scale = self.angle

        def scaled(expr: str) -> str:
            return expr if scale == 1.0 else f"({expr} * {_lit(scale)})"

        def unscaled(expr: str) -> str:
            return expr if scale == 1.0 else f"({expr} / {_lit(scale)})"

        if name in _TWO_ARG:
            return self._builtin2(canonical, args)
        a = self.expr(args[0])
        v = a.v
        if canonical in _ANGLE_INPUT:
            inp = scaled(v)
            if canonical == "sin":
                return self._checked(f"sin({inp})", a.k)
            if canonical == "cos":
                return self._checked(f"cos({inp})", a.k)
            if canonical == "tan":
                return self._checked(f"tan({inp})", a.k)
            if canonical == "sec":
                return self._recip(self._checked(f"cos({inp})", a.k))
            if canonical == "csc":
                return self._recip(self._checked(f"sin({inp})", a.k))
            c = self._checked(f"cos({inp})", a.k)
            s = self._checked(f"sin({inp})", a.k)
            raw = f"({c.v} / select({s.v}, 1.0f, {s.v} == 0.0f))"
            return self._checked(raw, c.k, s.k, f"({s.v} != 0.0f)")
        if canonical in ("sinh", "cosh", "tanh", "sech", "csch", "coth"):
            if canonical == "tanh":
                return self._checked(f"tanh(clamp({v}, -20.0f, 20.0f))", a.k)
            if canonical in ("sinh", "csch"):
                sh = self._checked(
                    f"sinh(clamp({v}, -80.0f, 80.0f))", a.k, f"({v} <= 80.0f)"
                )
                return self._recip(sh) if canonical == "csch" else sh
            if canonical == "cosh":
                return self._checked(
                    f"cosh(clamp({v}, -80.0f, 80.0f))", a.k, f"({v} <= 80.0f)"
                )
            if canonical == "sech":
                return self._recip(self._checked(f"cosh({v})", a.k))
            ch = self._checked(f"cosh({v})", a.k)
            sh = self._checked(
                f"sinh(clamp({v}, -80.0f, 80.0f))", a.k, f"({v} <= 80.0f)"
            )
            raw = f"({ch.v} / select({sh.v}, 1.0f, {sh.v} == 0.0f))"
            return self._checked(raw, ch.k, sh.k, f"({sh.v} != 0.0f)")
        if canonical == "exp":
            return self._checked(
                f"exp(clamp({v}, -80.0f, 80.0f))", a.k, f"({v} <= 80.0f)"
            )
        if canonical in ("ln", "log"):
            factor = 1.0 if canonical == "ln" else 1.0 / math.log(10.0)
            inner = f"log(select({v}, 1.0f, {v} <= 0.0f))"
            raw = inner if factor == 1.0 else f"({inner} * {_lit(factor)})"
            return self._checked(raw, a.k, f"({v} > 0.0f)")
        if canonical == "sqrt":
            return self._emit(f"sqrt(max({v}, 0.0f))", f"{a.k} && ({v} >= 0.0f)")
        if canonical in ("cbrt", "abs", "sign", "floor", "ceil"):
            return self._emit(f"{canonical}({v})", a.k)
        if canonical == "round":
            return self._emit(f"_round({v})", a.k)
        return self._inverse(a, canonical, unscaled)

    def _inverse(self, a: _Val, name: str, unscale: Any) -> _Val:
        v = a.v
        out: str
        k: str
        if name == "asin":
            out, k = f"asin(clamp({v}, -1.0f, 1.0f))", f"({v} >= -1.0f) && ({v} <= 1.0f)"
        elif name == "acos":
            out, k = f"acos(clamp({v}, -1.0f, 1.0f))", f"({v} >= -1.0f) && ({v} <= 1.0f)"
        elif name == "atan":
            out, k = f"atan({v})", "true"
        elif name in ("asec", "acsc", "acot", "asech", "acsch", "acoth"):
            safe = f"select({v}, 1.0f, {v} == 0.0f)"
            if name == "asec":
                out = f"acos(clamp(1.0f / {safe}, -1.0f, 1.0f))"
            elif name == "acsc":
                out = f"asin(clamp(1.0f / {safe}, -1.0f, 1.0f))"
            elif name == "acot":
                out = f"atan(1.0f / {safe})"
            elif name == "asech":
                out = f"acosh(max(1.0f / {safe}, 1.0f))"
            elif name == "acsch":
                out = f"asinh(1.0f / {safe})"
            else:
                out = f"atanh(clamp(1.0f / {safe}, -1.0f, 1.0f))"
            if name == "acot":
                k = f"({v} != 0.0f)"
            elif name == "acsch":
                k = f"({v} != 0.0f)"
            elif name == "asech":
                k = f"({v} > 0.0f) && ({v} <= 1.0f)"
            elif name == "acoth":
                k = f"(abs({v}) > 1.0f)"
            else:
                k = f"({v} != 0.0f) && (abs({v}) >= 1.0f)"
        elif name == "asinh":
            out, k = f"asinh({v})", "true"
        elif name == "acosh":
            out, k = f"acosh(max({v}, 1.0f))", f"({v} >= 1.0f)"
        elif name == "atanh":
            out, k = f"atanh(clamp({v}, -1.0f, 1.0f))", f"(abs({v}) < 1.0f)"
        else:
            raise _Nope(f"«{name}» non si traduce in shader")
        return self._checked(unscale(out), a.k, k)

    def _builtin2(self, name: str, args: tuple[Any, ...]) -> _Val:
        a, b = self.expr(args[0]), self.expr(args[1])
        if name == "min":
            return self._checked(f"min({a.v}, {b.v})", a.k, b.k)
        if name == "max":
            return self._checked(f"max({a.v}, {b.v})", a.k, b.k)
        if name == "mod":
            # a - b * floor(a / b): never the "%" operator.
            raw = (
                f"({a.v} - {b.v} * floor({a.v} / select({b.v}, 1.0f,"
                f" {b.v} == 0.0f)))"
            )
            return self._checked(raw, a.k, b.k, f"({b.v} != 0.0f)")
        # nthroot(n, x): args[0] is the order, args[1] the radicand; an
        # odd integer order keeps the sign of the radicand.
        n, x = a, b
        safe_n = f"select({n.v}, 1.0f, {n.v} == 0.0f)"
        odd = (
            f"(({n.v} == floor({n.v})) && "
            f"(({n.v} - 2.0f * floor({n.v} * 0.5f)) != 0.0f))"
        )
        base = f"select(abs({x.v}), 1.0f, abs({x.v}) == 0.0f)"
        raw = f"(pow({base}, 1.0f / {safe_n}) * sign({x.v}))"
        return self._checked(
            raw, n.k, x.k, f"({n.v} != 0.0f)", f"({odd} || {x.v} >= 0.0f)"
        )

    # -- branches, sums, local bindings, derivatives --------------------------

    def _piecewise(self, node: Piecewise) -> _Val:
        """Nested selects; the first true branch wins, all are evaluated."""
        rem = "true"
        acc_v, acc_k = "0.0f", "false"  # nessun ramo vero: non valido
        for cond, val in node.branches:
            if val is None:
                continue
            if cond is None:
                sel = rem
            else:
                c = self.expr(cond)
                sel = f"({rem} && {c.k} && ({c.v} != 0.0f))"
            b = self.expr(val)
            acc_v = f"select({acc_v}, {b.v}, {sel})"
            acc_k = f"select({acc_k}, {b.k}, {sel})"
            rem = f"({rem} && !({sel}))"
        return self._emit(acc_v, acc_k)

    def _restrict(self, node: Restrict) -> _Val:
        a = self.expr(node.expr)
        c = self.expr(node.condition)
        return self._emit(a.v, f"({a.k} && {c.k} && ({c.v} != 0.0f))")

    def _reduce(self, node: Reduce) -> _Val:
        """Sums and products with constant bounds, unrolled."""
        ok_lo, lo = _const(node.low)
        ok_hi, hi = _const(node.high)
        if not (ok_lo and ok_hi):
            raise _Nope("gli estremi della sommatoria devono essere numeri")
        if not (float(lo).is_integer() and float(hi).is_integer()):
            raise _Nope("gli estremi della sommatoria devono essere interi")
        lo_i, hi_i = int(lo), int(hi)
        if lo_i > hi_i:  # estremi invertiti: elemento neutro
            return _Val(_lit(0.0 if node.op == "sum" else 1.0), "true")
        count = hi_i - lo_i + 1
        if count > MAX_REDUCE_TERMS:
            raise _Nope(f"sommatoria troppo lunga (massimo {MAX_REDUCE_TERMS} termini)")
        if self.reduce_terms + count > MAX_REDUCE_TOTAL:
            raise _Nope(
                f"troppe sommatorie annidate (massimo {MAX_REDUCE_TOTAL} termini)"
            )
        self.reduce_terms += count
        is_sum = node.op == "sum"
        acc: _Val | None = None
        saved = dict(self.locals)
        try:
            for step in range(count):
                self.gen += 1  # il corpo cambia a ogni termine
                self.locals[node.variable.name] = _Val(
                    _lit(float(lo_i + step)), "true"
                )
                term = self.expr(node.body)
                if acc is None:
                    acc = term
                elif is_sum:
                    acc = self._checked(f"({acc.v} + {term.v})", acc.k, term.k)
                else:
                    acc = self._checked(f"({acc.v} * {term.v})", acc.k, term.k)
        finally:
            self.locals = saved
        assert acc is not None
        return acc

    def _with(self, node: With) -> _Val:
        saved = dict(self.locals)
        self.gen += 1
        try:
            values = [
                (name_node.name, self.expr(value_node))
                for name_node, value_node in node.bindings
            ]
            for name, val in values:
                self.locals[name] = val
            return self.expr(node.expr)
        finally:
            self.locals = saved

    def _derive(self, expr_node: Any, var: str, order: int) -> _Val:
        """Symbolic derivative only; the numeric fallback stays on CPU."""
        if not var:
            raise _Nope("variabile della derivata non valida")
        sym = self.derive(expr_node, var, order)
        if sym is None:
            raise _Nope("la derivata numerica non si traduce in shader")
        return self.expr(sym)


def _collect_sliders(ws: Workspace) -> list[str]:
    """Slider names in line order: the uniform buffer layout."""
    names: list[str] = []
    for line_id in ws.order():
        info = ws.info(line_id)
        if info is None or not info.slider or info.node is None:
            continue
        node = info.node
        if isinstance(node, Equation) and isinstance(node.left, Name):
            names.append(node.left.name)
    return names


def compile_expr(
    node: Any, variables: tuple[str, ...], ws: Workspace
) -> CompiledShader | Unsupported:
    """``fn f(x, y, z) -> vec2f``: value and validity of ``node``."""
    gen = _Gen(ws, tuple(variables))
    try:
        val = gen.expr(node)
        body = "\n".join(gen.lines)
        func = (
            "fn f(x: f32, y: f32, z: f32) -> vec2f {\n"
            f"{body}\n"
            f"    return vec2f(select(0.0f, {val.v}, {val.k}),"
            f" select(0.0f, 1.0f, {val.k}));\n"
            "}\n"
        )
    except _Nope as nope:
        return Unsupported(nope.reason)
    return CompiledShader(
        source=RUNTIME + "\n" + func,
        uniforms=tuple(gen.sliders),
        node_count=gen.count,
    )


def compile_condition(
    atomics: list[tuple[Any, Any, str]],
    variables: tuple[str, ...],
    ws: Workspace,
) -> CompiledShader | Unsupported:
    """``fn cond(x, y, z) -> bool``: conjunction of the atomic comparisons.

    ``atomics`` are the triples ``(left, right, op)`` of
    ``ui/compute._atomic_comparisons``; a comparison with an invalid side
    is false, like in ``core/values.compare``.
    """
    gen = _Gen(ws, tuple(variables))
    try:
        conds: list[str] = []
        for left, right, op in atomics:
            a, b = gen.expr(left), gen.expr(right)
            conds.append(f"({a.k} && {b.k} && ({a.v} {op} {b.v}))")
        body = "\n".join(gen.lines)
        result = " && ".join(conds) if conds else "true"
        func = (
            "fn cond(x: f32, y: f32, z: f32) -> bool {\n"
            f"{body}\n"
            f"    return {result};\n"
            "}\n"
        )
    except _Nope as nope:
        return Unsupported(nope.reason)
    return CompiledShader(
        source=RUNTIME + "\n" + func,
        uniforms=tuple(gen.sliders),
        node_count=gen.count,
    )


def uniform_values(compiled: CompiledShader, ws: Workspace) -> list[float]:
    """Current slider values, in the order of the uniform buffer."""
    out: list[float] = []
    for name in compiled.uniforms:
        value = 0.0
        line = ws.symbols.get(name)
        if line is not None:
            try:
                data = ws.value(line).data
                value = float(data.reshape(-1)[0])
            except (MathError, IndexError, ValueError):
                value = 0.0
        out.append(value)
    return out