"""Light, safe simplification of ASTs produced by differentiation.

Only rules that cannot change the value of an expression on any input are
applied: constant folding, ``0 + a``, ``1 * a``, ``a^1``.  The one rule
that can shrink a domain, ``0 * a -> 0``, is applied only when ``a`` is
certainly defined; otherwise the zero is wrapped in a restriction that
keeps exactly the points where ``a`` is defined (``a <= a`` is false for
NaN).
"""

from __future__ import annotations

import math

from .ast import (
    Binary,
    Call,
    CallOrMul,
    Compare,
    Empty,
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
    Reduce,
    Restrict,
    Unary,
    With,
    transform,
    walk,
)
from .names import CONSTANTS

# Names that are plain arithmetic for the folding rules.
_FOLD_OPS = {"+", "-", "*", "/", "^"}


def node_count(node: Node) -> int:
    """Number of AST nodes below and including ``node``."""
    return sum(1 for _ in walk(node))


def is_constant(node: Node) -> bool:
    """True when the subtree is arithmetic over literals and constants."""
    for n in walk(node):
        if isinstance(n, Num):
            continue
        if isinstance(n, Name):
            if n.name not in CONSTANTS:
                return False
            continue
        if isinstance(n, Unary):
            if n.op == "-":
                continue
            return False
        if isinstance(n, Binary):
            if n.op in _FOLD_OPS:
                continue
            return False
        return False
    return True


def fold_constant(node: Node) -> float | None:
    """Numeric value when the subtree is constant and evaluable."""
    if not is_constant(node):
        return None
    try:
        return _fold(node)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def _fold(node: Node) -> float:
    if isinstance(node, Num):
        return float(node.value)
    if isinstance(node, Name):
        return _CONST_VALUES[node.name]
    if isinstance(node, Unary):
        return -_fold(node.operand)
    if isinstance(node, Binary):
        a = _fold(node.left)
        b = _fold(node.right)
        if node.op == "+":
            return a + b
        if node.op == "-":
            return a - b
        if node.op == "*":
            return a * b
        if node.op == "/":
            return a / b
        return a ** b
    raise ValueError(node)


_CONST_VALUES = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "infinity": math.inf,
}


def _is_zero(node: Node) -> bool:
    return isinstance(node, Num) and node.value == 0.0


def _is_one(node: Node) -> bool:
    return isinstance(node, Num) and node.value == 1.0


def _certainly_defined(node: Node) -> bool:
    """True when the subtree cannot be NaN: no names, calls, branches."""
    for n in walk(node):
        if isinstance(n, (Num,)):
            continue
        if isinstance(n, Name):
            return False
        if isinstance(n, Unary) and n.op == "sqrt":
            return False  # sqrt of a negative number is undefined
        if isinstance(
            n,
            (
                Call,
                CallOrMul,
                Piecewise,
                Restrict,
                Reduce,
                Integral,
                ListLit,
                ListRange,
                ListComp,
                Index,
                Member,
                With,
                Factorial,
                Compare,
                Empty,
            ),
        ):
            return False
    return True


def _zero_like(node: Node) -> Node:
    """``0`` that exists exactly where ``node`` exists."""
    if _certainly_defined(node):
        return Num(0.0, node.start, node.end)
    cond = Compare((node, node), ("<=",), node.start, node.end)
    return Restrict(Num(0.0, node.start, node.end), cond, node.start, node.end)


def _rule(node: Node) -> Node:
    """One bottom-up simplification step on an already-simplified node."""
    if (
        isinstance(node, Unary)
        and node.op == "-"
        and isinstance(node.operand, Num)
    ):
        return Num(-node.operand.value, node.start, node.end)
    if not isinstance(node, Binary):
        return node
    left, right, op = node.left, node.right, node.op
    if op in _FOLD_OPS and is_constant(node):
        value = fold_constant(node)
        if value is not None:
            return Num(value, node.start, node.end)
    if op == "+":
        if _is_zero(left):
            return right
        if _is_zero(right):
            return left
    elif op == "-":
        if _is_zero(right):
            return left
    elif op == "*":
        if _is_zero(left):
            return _zero_like(right)
        if _is_zero(right):
            return _zero_like(left)
        if _is_one(left):
            return right
        if _is_one(right):
            return left
    elif op == "/":
        if _is_one(right):
            return left
    elif op == "^":
        if _is_one(right):
            return left
    return node


def simplify(node: Node) -> Node:
    """Apply the light rules bottom-up; the result has the same value."""
    return transform(node, _rule)
