"""AST to LaTeX.

Guarantee: ``parse_latex(to_latex(parse(text))) == parse(text)`` (positions
aside); the single exception is ``√x``, which becomes ``\\sqrt{x}`` and reads
back as ``sqrt(x)``: different nodes, same drawing.

The structure mirrors ``core/printer.py``: the same precedence levels decide
where parentheses (``\\left( … \\right)``) are needed.
"""

from __future__ import annotations

import math
from decimal import Decimal

from . import ast as A
from .errors import MathError
from .names import FUNCTIONS, GREEK_WORDS
from .parser import _ARC_BASE, _is_minus_one

# Precedence levels (low = needs parentheses sooner), as in printer.py.
_LINE = 0
_COMPARE = 1
_ADD = 2
_MUL = 3
_UNARY = 4
_POW = 5
_ATOM = 6

# LaTeX commands for the functions whose name matches one.  "asin" and
# "arcsin" are different names: only the second has a command.
_FUNC_COMMANDS = {
    "sin": "\\sin",
    "cos": "\\cos",
    "tan": "\\tan",
    "sec": "\\sec",
    "csc": "\\csc",
    "cot": "\\cot",
    "sinh": "\\sinh",
    "cosh": "\\cosh",
    "tanh": "\\tanh",
    "arcsin": "\\arcsin",
    "arccos": "\\arccos",
    "arctan": "\\arctan",
    "ln": "\\ln",
    "log": "\\log",
    "exp": "\\exp",
    "min": "\\min",
    "max": "\\max",
}

_COMPARE_TEX = {"<": "<", ">": ">", "<=": "\\le", ">=": "\\ge"}


def to_latex(node: A.Node) -> str:
    return _emit(node, 0)


def _emit(node: A.Node, min_prec: int) -> str:
    text, prec = _format(node)
    if prec < min_prec:
        return f"\\left({text}\\right)"
    return text


def _join(nodes: tuple[A.Node, ...]) -> str:
    return ", ".join(_emit(node, 0) for node in nodes)


def _range_inner(node: A.ListRange) -> str:
    """LaTeX of a range without its brackets (only inside ``L[...]``)."""
    start = _emit(node.start_node, 0)
    end = _emit(node.end_node, 0)
    if node.step_node is not None:
        return f"{start}, {_emit(node.step_node, 0)} \\ldots {end}"
    return f"{start} \\ldots {end}"


def _format(node: A.Node) -> tuple[str, int]:  # noqa: C901 - one branch per node
    if isinstance(node, A.Empty):
        return "", _LINE
    if isinstance(node, A.Num):
        return _format_number(node.value), _ATOM
    if isinstance(node, A.Name):
        return _format_name(node.name), _ATOM
    if isinstance(node, A.Unary):
        if node.op == "√":
            # The exception of the fidelity rule: reads back as sqrt(x).
            return f"\\sqrt{{{_emit(node.operand, 0)}}}", _ATOM
        return "-" + _emit(node.operand, _UNARY), _UNARY
    if isinstance(node, A.Binary):
        return _format_binary(node)
    if isinstance(node, A.Compare):
        parts = [_emit(node.operands[0], _ADD)]
        for op, operand in zip(node.ops, node.operands[1:], strict=True):
            parts.append(_COMPARE_TEX[op])
            parts.append(_emit(operand, _ADD))
        return " ".join(parts), _COMPARE
    if isinstance(node, (A.Call, A.CallOrMul)):
        return _format_call(node), _ATOM
    if isinstance(node, A.Prime):
        return _emit(node.expr, _ATOM) + "'" * node.order, _ATOM
    if isinstance(node, A.Derivative):
        assert isinstance(node.variable, A.Name)
        # The body stops at the fraction, so no parentheses are needed
        # around it; a body weaker than a product gets them.
        return (
            f"\\frac{{d}}{{d{_format_name(node.variable.name)}}} "
            + _emit(node.expr, _MUL),
            _MUL,
        )
    if isinstance(node, A.Point):
        return "\\left(" + _join(node.coords) + "\\right)", _ATOM
    if isinstance(node, A.ListLit):
        return "\\left[" + _join(node.items) + "\\right]", _ATOM
    if isinstance(node, A.ListRange):
        return "\\left[" + _range_inner(node) + "\\right]", _ATOM
    if isinstance(node, A.ListComp):
        binds = ", ".join(
            f"{_format_name(name.name)} = {_emit(value, 0)}"
            for name, value in node.bindings
        )
        return (
            "\\left[" + _emit(node.expr, 0) + " \\operatorname{for} " + binds + "\\right]",
            _ATOM,
        )
    if isinstance(node, A.Index):
        if isinstance(node.index, A.ListRange):
            inner = _range_inner(node.index)  # L[1...3] keeps a single bracket
        else:
            inner = _emit(node.index, 0)
        return _emit(node.target, _ATOM) + "\\left[" + inner + "\\right]", _ATOM
    if isinstance(node, A.Member):
        if node.axis in ("pdf", "cdf"):
            return _emit(node.target, _ATOM) + ".\\operatorname{" + node.axis + "}", _ATOM
        return _emit(node.target, _ATOM) + "." + node.axis, _ATOM
    if isinstance(node, A.Piecewise):
        rows: list[str] = []
        for condition, value in node.branches:
            first = "" if value is None else _emit(value, 0)
            second = "" if condition is None else _emit(condition, 0)
            rows.append(f"{first} & {second}")
        return "\\begin{cases} " + " \\\\ ".join(rows) + " \\end{cases}", _ATOM
    if isinstance(node, A.Restrict):
        return (
            _emit(node.expr, _ATOM)
            + " \\left\\lbrace "
            + _emit(node.condition, 0)
            + "\\right\\rbrace",
            _ATOM,
        )
    if isinstance(node, A.Reduce):
        assert isinstance(node.variable, A.Name)
        head = "\\sum" if node.op == "sum" else "\\prod"
        var = _format_name(node.variable.name)
        # The body is read greedily up to the product: weaker bodies and a
        # sum used as a left factor need parentheses (see _format_binary).
        return (
            f"{head}_{{{var}={_emit(node.low, 0)}}}^{{{_emit(node.high, 0)}}} "
            + _emit(node.body, _MUL),
            _MUL,
        )
    if isinstance(node, A.Integral):
        assert isinstance(node.variable, A.Name)
        # The differential "\,dt" closes the integral: the body may be a
        # full comparison, delimited at the right by the differential.
        return (
            f"\\int_{{{_emit(node.low, 0)}}}^{{{_emit(node.high, 0)}}} "
            + _emit(node.body, _COMPARE)
            + f" \\,\\mathrm{{d}}{_format_name(node.variable.name)}",
            _ATOM,
        )
    if isinstance(node, A.With):
        binds = ", ".join(
            f"{_format_name(name.name)} = {_emit(value, 0)}"
            for name, value in node.bindings
        )
        return _emit(node.expr, 0) + " \\operatorname{with} " + binds, _LINE
    if isinstance(node, A.Factorial):
        return _emit(node.operand, _ATOM) + "!", _ATOM
    if isinstance(node, A.Equation):
        return f"{_emit(node.left, _ADD)} = {_emit(node.right, _ADD)}", _LINE
    if isinstance(node, A.Regression):
        return f"{_emit(node.left, _ADD)} \\sim {_emit(node.right, _ADD)}", _LINE
    if isinstance(node, A.Action):
        return f"{_emit(node.target, _ADD)} \\to {_emit(node.value, _ADD)}", _LINE
    if isinstance(node, A.ActionList):
        return ", ".join(_emit(action, 0) for action in node.actions), _LINE
    raise TypeError(f"nodo sconosciuto: {type(node).__name__}")


def _format_binary(node: A.Binary) -> tuple[str, int]:
    if node.op == "^":
        if _function_power_candidate(node):
            assert isinstance(node.left, A.Call) and isinstance(node.left.func, A.Name)
            if node.left.func.name in _ARC_BASE and _is_minus_one(node.right):
                # "\sin^{-1}(x)" would read back as asin(x).
                return (
                    "\\left(" + _format_call(node.left) + "\\right)^{"
                    + _emit(node.right, 0)
                    + "}",
                    _POW,
                )
            return (
                _function_tex(node.left.func.name)
                + "^{"
                + _emit(node.right, 0)
                + "}"
                + "\\left("
                + _join(node.left.args)
                + "\\right)",
                _POW,
            )
        # A power as base is wrapped by _emit: "a^{b}^{c}" would read back
        # right-associative.
        left = _emit(node.left, _ATOM)
        return f"{left}^{{{_emit(node.right, 0)}}}", _POW
    if node.op in ("+", "-"):
        return (
            f"{_emit(node.left, _ADD)} {node.op} {_emit(node.right, _MUL)}",
            _ADD,
        )
    if node.op == "/":
        # The braces of \frac delimit numerator and denominator: as a factor
        # it needs no parentheses, only as the base of a power.
        return "\\frac{" + _emit(node.left, 0) + "}{" + _emit(node.right, 0) + "}", _POW
    left = _emit(node.left, _MUL)
    # A sum or a derivative read greedily up to the product: as a left
    # factor they need parentheses; on the right the precedence levels of
    # _emit add them already (their level is below _UNARY).
    if isinstance(node.left, (A.Reduce, A.Derivative)):
        left = f"\\left({left}\\right)"
    right = _emit(node.right, _UNARY)
    if _juxtapose(node.left, node.right):
        return f"{left}{right}", _MUL
    return f"{left} \\cdot {right}", _MUL


def _function_power_candidate(node: A.Binary) -> bool:
    """``\\sin^{2}(x)``; roots and ``|x|`` keep the exponent outside."""
    return (
        isinstance(node.left, A.Call)
        and isinstance(node.left.func, A.Name)
        and node.left.func.name in FUNCTIONS
        and _call_special(node.left.func.name, node.left.args) is None
    )


def _juxtapose(left: A.Node, right: A.Node) -> bool:
    """``2x`` and ``3\\sin(x)``: only a number may hug what follows.

    Two letters would fuse into a command (``s``, ``i``, ``n`` into
    ``\\sin``) and a name next to a parenthesis would become a call.
    """
    if not isinstance(left, A.Num):
        return False
    return _starts_word(right)


def _starts_word(node: A.Node) -> bool:
    if isinstance(node, A.Name):
        return True
    if isinstance(node, (A.Call, A.CallOrMul)):
        return _starts_word(node.func)
    if isinstance(node, A.Unary):
        return node.op == "√"  # "\sqrt{...}" starts with a command
    if isinstance(node, A.Binary) and node.op == "^":
        return _starts_word(node.left)
    return False


def _format_call(node: A.Call | A.CallOrMul) -> str:
    func = node.func
    if isinstance(node, A.Call) and isinstance(func, A.Name):
        special = _call_special(func.name, node.args)
        if special is not None:
            return special
    if isinstance(node, A.CallOrMul) and isinstance(func, A.Name):
        # A user call: the name is printed like a variable, never as a
        # function command, so "f(x)" never becomes something else.
        head = _format_name(func.name)
    elif isinstance(func, A.Name):
        head = _function_tex(func.name)
    else:
        head = _emit(func, _ATOM)
    return head + "\\left(" + _join(node.args) + "\\right)"


def _call_special(name: str, args: tuple[A.Node, ...]) -> str | None:
    if name == "nthroot" and len(args) == 2:
        # The index is the first argument (see _nthroot in builtins).
        return "\\sqrt[" + _emit(args[0], 0) + "]{" + _emit(args[1], 0) + "}"
    if name == "sqrt" and len(args) == 1:
        return "\\sqrt{" + _emit(args[0], 0) + "}"
    if name == "abs" and len(args) == 1:
        return "\\left|" + _emit(args[0], 0) + "\\right|"
    return None


def _function_tex(name: str) -> str:
    r"""``\sin``, ``\log_{2}``, ``\operatorname{cbrt}``."""
    base, sep, sub = name.partition("_")
    if base in _FUNC_COMMANDS:
        text = _FUNC_COMMANDS[base]
    else:
        text = "\\operatorname{" + base + "}"
    if sep:
        text += "_{" + sub + "}"
    return text


def _format_name(name: str) -> str:
    """A variable name: ``\\theta``, ``a_{12}``, plain letters."""
    base, sep, sub = name.partition("_")
    if base == "infinity":
        text = "\\infty"
    elif base in GREEK_WORDS:
        text = "\\" + base
    elif base in _FUNC_COMMANDS:
        text = _FUNC_COMMANDS[base]  # defensive: not produced by the parser
    else:
        text = base
    if sep:
        text += "_{" + sub + "}"
    return text


def _format_number(value: float) -> str:
    # Never exponential notation: "1e-7" in LaTeX is a product with "e".
    if not math.isfinite(value):
        raise MathError("numero non rappresentato in LaTeX")
    text = format(Decimal(repr(value)), "f")
    if text.endswith(".0"):
        text = text[:-2]
    return text