"""AST back to text with the minimum number of parentheses.

Guarantee: ``parse(to_text(parse(text))) == parse(text)`` (positions aside).
"""

from __future__ import annotations

from . import ast as A
from .names import FUNCTIONS, GREEK_LOWER
from .parser import _ARC_BASE, _is_minus_one

# Precedence levels (low = needs parentheses sooner).
_LINE = 0
_COMPARE = 1
_ADD = 2
_MUL = 3
_UNARY = 4
_POW = 5
_ATOM = 6

# "d/dθ" is a derivative but "d/dtheta" is not: the lexer wants one letter.
# Later spellings of the same name (ϑ, ϕ) are not accepted there.
_GREEK_LETTER: dict[str, str] = {}
for _letter, _word in GREEK_LOWER.items():
    _GREEK_LETTER.setdefault(_word, _letter)


def to_text(node: A.Node) -> str:
    return _emit(node, 0)


def _emit(node: A.Node, min_prec: int) -> str:
    text, prec = _format(node)
    if prec < min_prec:
        return f"({text})"
    return text


def _join(nodes: tuple[A.Node, ...]) -> str:
    return ", ".join(_emit(node, 0) for node in nodes)


def _range_inner(node: A.ListRange) -> str:
    """Text of a range without its brackets (only valid inside ``L[...]``)."""
    start = _emit(node.start_node, 0)
    end = _emit(node.end_node, 0)
    if node.step_node is not None:
        return f"{start}, {_emit(node.step_node, 0)}...{end}"
    return f"{start}...{end}"


def _format(node: A.Node) -> tuple[str, int]:  # noqa: C901 - one branch per node
    if isinstance(node, A.Empty):
        return "", _LINE
    if isinstance(node, A.Num):
        return _format_number(node.value), _ATOM
    if isinstance(node, A.Name):
        return node.name, _ATOM
    if isinstance(node, A.Unary):
        return node.op + _emit(node.operand, _UNARY), _UNARY
    if isinstance(node, A.Binary):
        return _format_binary(node)
    if isinstance(node, A.Compare):
        parts = [_emit(node.operands[0], _ADD)]
        for op, operand in zip(node.ops, node.operands[1:], strict=True):
            parts.append(op)
            parts.append(_emit(operand, _ADD))
        return " ".join(parts), _COMPARE
    if isinstance(node, A.Call):
        return f"{_callee(node.func)}({_join(node.args)})", _ATOM
    if isinstance(node, A.CallOrMul):
        return f"{_callee(node.func)}({_join(node.args)})", _ATOM
    if isinstance(node, A.Prime):
        return _emit(node.expr, _ATOM) + "'" * node.order, _ATOM
    if isinstance(node, A.Derivative):
        assert isinstance(node.variable, A.Name)
        base, sep, sub = node.variable.name.partition("_")
        variable = _GREEK_LETTER.get(base, base) + sep + sub
        return f"d/d{variable} {_emit(node.expr, _MUL)}", _MUL
    if isinstance(node, A.Point):
        return f"({_join(node.coords)})", _ATOM
    if isinstance(node, A.ListLit):
        return f"[{_join(node.items)}]", _ATOM
    if isinstance(node, A.ListRange):
        return f"[{_range_inner(node)}]", _ATOM
    if isinstance(node, A.ListComp):
        binds = ", ".join(
            f"{name.name} = {_emit(value, 0)}" for name, value in node.bindings
        )
        return f"[{_emit(node.expr, 0)} for {binds}]", _ATOM
    if isinstance(node, A.Index):
        if isinstance(node.index, A.ListRange):
            inner = _range_inner(node.index)  # L[1...3] keeps a single bracket
        else:
            inner = _emit(node.index, 0)
        return f"{_emit(node.target, _ATOM)}[{inner}]", _ATOM
    if isinstance(node, A.Member):
        return f"{_emit(node.target, _ATOM)}.{node.axis}", _ATOM
    if isinstance(node, A.Piecewise):
        branches: list[str] = []
        for condition, value in node.branches:
            if condition is None:
                assert value is not None
                branches.append(_emit(value, 0))
            elif value is None:
                branches.append(_emit(condition, 0))
            else:
                branches.append(f"{_emit(condition, 0)}: {_emit(value, 0)}")
        return "{" + ", ".join(branches) + "}", _ATOM
    if isinstance(node, A.Restrict):
        return f"{_emit(node.expr, _ATOM)} {{{_emit(node.condition, 0)}}}", _ATOM
    if isinstance(node, (A.Reduce, A.Integral)):
        assert isinstance(node.variable, A.Name)
        head = "int" if isinstance(node, A.Integral) else node.op
        body = _emit(node.body, _COMPARE)
        text = (
            f"{head}({node.variable.name} = {_emit(node.low, 0)},"
            f" {_emit(node.high, 0)}, {body})"
        )
        return text, _ATOM
    if isinstance(node, A.With):
        binds = ", ".join(
            f"{name.name} = {_emit(value, 1)}" for name, value in node.bindings
        )
        return f"{_emit(node.expr, 0)} with {binds}", _LINE
    if isinstance(node, A.Factorial):
        return f"{_emit(node.operand, _ATOM)}!", _ATOM
    if isinstance(node, A.Equation):
        return f"{_emit(node.left, _ADD)} = {_emit(node.right, _ADD)}", _LINE
    if isinstance(node, A.Regression):
        return f"{_emit(node.left, _ADD)} ~ {_emit(node.right, _ADD)}", _LINE
    if isinstance(node, A.Action):
        return f"{_emit(node.target, _ADD)} -> {_emit(node.value, _ADD)}", _LINE
    if isinstance(node, A.ActionList):
        return ", ".join(_emit(action, 0) for action in node.actions), _LINE
    raise TypeError(f"nodo sconosciuto: {type(node).__name__}")


def _callee(func: A.Node) -> str:
    if isinstance(func, A.Name):
        return func.name
    return _emit(func, _ATOM)


def _format_binary(node: A.Binary) -> tuple[str, int]:
    if node.op == "^" and _function_power_candidate(node):
        assert isinstance(node.left, A.Call) and isinstance(node.left.func, A.Name)
        if node.left.func.name in _ARC_BASE and _is_minus_one(node.right):
            # "sin^-1(x)" would read back as asin(x): keep the power apart.
            args = _join(node.left.args)
            return f"({node.left.func.name}({args})) ^ (-1)", _POW
        args = _join(node.left.args)
        exponent = _emit(node.right, 0)
        if not isinstance(node.right, (A.Num, A.Name)):
            # "sin^f(2)(x)" would take "(2)" as the argument of sin.
            exponent = f"({exponent})"
        return f"{node.left.func.name}^{exponent}({args})", _ATOM
    if node.op == "^":
        return f"{_emit(node.left, _ATOM)} ^ {_emit(node.right, _POW)}", _POW
    if node.op in ("+", "-"):
        return (
            f"{_emit(node.left, _ADD)} {node.op} {_emit(node.right, _MUL)}",
            _ADD,
        )
    left = _emit(node.left, _MUL)
    if isinstance(node.left, A.Derivative):
        # "d/dx x * 2" would read back as a derivative of "x * 2".
        left = f"({left})"
    return f"{left} {node.op} {_emit(node.right, _UNARY)}", _MUL


def _function_power_candidate(node: A.Binary) -> bool:
    return (
        isinstance(node.left, A.Call)
        and isinstance(node.left.func, A.Name)
        and node.left.func.name in FUNCTIONS
    )


def _format_number(value: float) -> str:
    text = repr(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text
