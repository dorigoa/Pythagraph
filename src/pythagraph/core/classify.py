"""What each line represents: kind, plot hint and inequality direction.

The classifier works on the resolved AST and a mapping of already-defined
names to ``"variable"`` or ``"function"`` (from the workspace).  It also
exposes ``free_names``: the names an expression still needs from outside,
used by the workspace to detect missing symbols and dependencies.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from enum import Enum
from typing import Any

from .ast import (
    Action,
    ActionList,
    Call,
    CallOrMul,
    Compare,
    Empty,
    Equation,
    Integral,
    ListComp,
    Name,
    Node,
    Num,
    Point,
    Reduce,
    Regression,
    Restrict,
    Unary,
    With,
)
from .names import (
    DIST_NAMES,
    FUNCTIONS,
    GEOMETRY_NAMES,
    STAT_PLOT_NAMES,
    is_function_name,
)

LINE_SAMPLED = frozenset({"x", "y", "z", "t", "u", "v", "r", "theta", "rho", "phi"})
_LINE_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}


class LineKind(str, Enum):
    EMPTY = "empty"
    NUMBER_DEF = "number_def"
    VALUE_DEF = "value_def"
    FUNCTION_DEF = "function_def"
    VALUE = "value"
    EXPLICIT_Y = "explicit_y"
    EXPLICIT_X = "explicit_x"
    POLAR = "polar"
    PARAMETRIC = "parametric"
    POINT = "point"
    IMPLICIT = "implicit"
    INEQUALITY = "inequality"
    REGRESSION = "regression"
    DISTRIBUTION = "distribution"  # density curve of normal(...) & friends
    STAT_PLOT = "stat_plot"  # histogram / dotplot / boxplot
    ACTION = "action"
    SURFACE_Z = "surface_z"  # z = f(x, y)
    SURFACE_Y = "surface_y"  # y = f(x, z)
    SURFACE_X = "surface_x"  # x = f(y, z)
    SEGMENT_3D = "segment_3d"  # segment((..), (..)) and vector((..), (..))
    PARAMETRIC_CURVE_3D = "parametric_curve_3d"
    PARAMETRIC_SURFACE = "parametric_surface"
    IMPLICIT_3D = "implicit_3d"
    POINT_3D = "point_3d"
    # Phase 11.
    INEQUALITY_3D = "inequality_3d"  # a comparison involving z
    CYL_R = "cyl_r"  # r = f(theta, z)
    CYL_Z = "cyl_z"  # z = f(r, theta)
    SPH_RHO = "sph_rho"  # rho = f(theta, phi)
    SPHERE_3D = "sphere_3d"  # sphere(center, radius)
    TRIANGLE_3D = "triangle_3d"  # triangle(p, q, r)
    # Phase 14a: a row whose right side (or the whole row) is a call to a
    # geometric object, a construction or a transformation.  The value
    # decides the drawing: a point or an object (measures stay values).
    GEOMETRY = "geometry"
    ERROR = "error"

# Top-level reserved calls that draw a segment or a vector in space.
SEGMENT_NAMES = frozenset({"segment", "vector"})
# Phase 11: solid primitives (3D only).
SOLID_NAMES = frozenset({"sphere", "triangle"})


@dataclasses.dataclass(frozen=True, slots=True)
class ClassResult:
    kind: LineKind
    plot_as: LineKind | None = None  # e.g. FUNCTION_DEF plotted as EXPLICIT_Y
    inequality: str | None = None  # explicit "y < g(x)" operator
    slider: bool = False  # NUMBER_DEF with a literal value


def free_names(node: Node | tuple[Node, ...]) -> set[str]:
    """Names the expression needs from outside its own bindings."""
    refs: set[str] = set()
    if isinstance(node, tuple):
        for item in node:
            _free(item, frozenset(), refs)
    else:
        _free(node, frozenset(), refs)
    return refs


def _free(node: Any, bound: frozenset[str], refs: set[str]) -> None:
    if isinstance(node, Name):
        if node.name not in bound:
            refs.add(node.name)
        return
    if not dataclasses.is_dataclass(node):
        return
    if isinstance(node, With):
        for var, value in node.bindings:
            _free(value, bound, refs)
        inner = bound | {v.name for v, _ in node.bindings}
        _free(node.expr, inner, refs)
        return
    if isinstance(node, (Reduce, Integral)):
        _free(node.low, bound, refs)
        _free(node.high, bound, refs)
        _free(node.body, bound | {node.variable.name}, refs)
        return
    if isinstance(node, ListComp):
        for var, value in node.bindings:
            _free(value, bound, refs)
        _free(node.expr, bound | {v.name for v, _ in node.bindings}, refs)
        return
    if isinstance(node, Equation):
        params = _def_params(node)
        if params is not None:
            _free(node.right, bound | frozenset(params), refs)
            return
        _free(node.left, bound, refs)
        _free(node.right, bound, refs)
        return
    for f in dataclasses.fields(node):
        if not f.compare:
            continue
        _descend(getattr(node, f.name), bound, refs)


def _descend(value: Any, bound: frozenset[str], refs: set[str]) -> None:
    if dataclasses.is_dataclass(value):
        _free(value, bound, refs)
    elif isinstance(value, tuple):
        for item in value:
            _descend(item, bound, refs)


def _def_params(node: Equation) -> tuple[str, ...] | None:
    """Parameter names of a ``f(x, y) = ...`` definition, else None."""
    lhs = node.left
    if isinstance(lhs, (CallOrMul, Call)) and isinstance(lhs.func, Name):
        if lhs.func.name in FUNCTIONS or is_function_name(lhs.func.name):
            return None  # ``sin(x y) = cos(x)`` is a relation, not a head
        if lhs.args and all(isinstance(a, Name) for a in lhs.args):
            return tuple(a.name for a in lhs.args if isinstance(a, Name))
    return None


def _is_literal(node: Node) -> bool:
    if isinstance(node, Num):
        return True
    return isinstance(node, Unary) and node.op == "-" and isinstance(node.operand, Num)


def classify(node: Node, defined: Mapping[str, str] | None = None) -> ClassResult:
    """Decide what ``node`` is; ``defined`` maps names to kind strings."""
    if isinstance(node, Empty):
        return ClassResult(LineKind.EMPTY)
    if isinstance(node, (Action, ActionList)):
        return ClassResult(LineKind.ACTION)
    if isinstance(node, Regression):
        return ClassResult(LineKind.REGRESSION)
    if isinstance(node, Restrict):
        # ``y > x {x < 2}`` is an inequality; ``x^2 + y^2 = 4 {y > 0}`` a
        # restricted implicit curve; anything else keeps its own kind.
        inner = node.expr
        if isinstance(inner, Compare):
            return _classify_compare(inner)
        if isinstance(inner, Equation):
            return _classify_equation(inner, defined or {})
        if isinstance(inner, Point):
            return _classify_coords(inner)
    if isinstance(node, Compare):
        return _classify_compare(node)
    if isinstance(node, Equation):
        return _classify_equation(node, defined or {})
    if isinstance(node, Point):
        return _classify_coords(node)
    head = _reserved_call_head(node)
    if head in DIST_NAMES:
        return ClassResult(LineKind.DISTRIBUTION)
    if head in STAT_PLOT_NAMES:
        return ClassResult(LineKind.STAT_PLOT)
    if head in SEGMENT_NAMES:
        return ClassResult(LineKind.SEGMENT_3D)
    if head == "sphere":
        return ClassResult(LineKind.SPHERE_3D)
    if head == "triangle":
        return ClassResult(LineKind.TRIANGLE_3D)
    if head in GEOMETRY_NAMES:
        return ClassResult(LineKind.GEOMETRY)
    if _bare_function_name(node, defined or {}) is not None:
        params = tuple(a.name for a in node.args if isinstance(a, Name))
        plot = LineKind.EXPLICIT_Y if params == ("x",) else None
        return ClassResult(LineKind.FUNCTION_DEF, plot_as=plot)
    return _classify_expression(node)


def _reserved_call_head(node: Node) -> str | None:
    """Name of a top-level reserved call like ``histogram(L, 1)``."""
    if isinstance(node, (Call, CallOrMul)) and isinstance(node.func, Name):
        if node.func.name in FUNCTIONS or is_function_name(node.func.name):
            return node.func.name
    return None


def _bare_function_name(
    node: Node, defined: Mapping[str, str]
) -> str | None:
    if not isinstance(node, (CallOrMul, Call)) or not isinstance(node.func, Name):
        return None
    if node.args and all(isinstance(a, Name) for a in node.args):
        if defined.get(node.func.name) == "function":
            return node.func.name
    return None


def _classify_compare(node: Compare) -> ClassResult:
    free = free_names(node)
    if "z" in (LINE_SAMPLED & free):
        # A comparison involving z is a 3D region: boundary surfaces and
        # caps on the box faces (phase 11), never a 2D fill.
        return ClassResult(LineKind.INEQUALITY_3D)
    if LINE_SAMPLED & {"x", "y"} & free:
        return ClassResult(LineKind.INEQUALITY, inequality=_inequality(node))
    return ClassResult(LineKind.INEQUALITY)


def _inequality(node: Compare) -> str | None:
    """Operator of the explicit form ``y OP g(x)``, else None."""
    if len(node.operands) != 2:
        return None
    op = node.ops[0]
    left, right = node.operands
    left_y = isinstance(left, Name) and left.name == "y"
    right_y = isinstance(right, Name) and right.name == "y"
    if left_y and "y" not in free_names(right):
        return op
    if right_y and "y" not in free_names(left):
        return _LINE_FLIP[op]
    return None


def _classify_equation(node: Equation, defined: Mapping[str, str]) -> ClassResult:
    params = _def_params(node)
    if params is not None and isinstance(node.left, (CallOrMul, Call)):
        plot = LineKind.EXPLICIT_Y if params == ("x",) else None
        return ClassResult(LineKind.FUNCTION_DEF, plot_as=plot)
    if isinstance(node.right, Point):
        return _classify_coords(node.right)
    if isinstance(node.left, Name):
        return _classify_named(node.left.name, node.right)
    # General relation like ``x^2 + y^2 = 1``.
    free = free_names((node.left, node.right)) & LINE_SAMPLED
    if "z" in free:
        return ClassResult(LineKind.IMPLICIT_3D)
    if free & {"x", "y"}:
        return ClassResult(LineKind.IMPLICIT)
    if free and free <= {"r", "theta"}:
        return ClassResult(LineKind.POLAR)
    return ClassResult(LineKind.VALUE)


def _classify_named(name: str, rhs: Node) -> ClassResult:
    free = free_names(rhs)
    if name == "y":
        if "y" in free:
            return ClassResult(LineKind.IMPLICIT)
        if "z" in free:
            # y = f(x, z) is a height surface along y; only x and z may vary.
            if free <= {"x", "z"}:
                return ClassResult(LineKind.SURFACE_Y)
            return ClassResult(LineKind.IMPLICIT_3D)
        return ClassResult(LineKind.EXPLICIT_Y)
    if name == "x":
        if "x" in free:
            return ClassResult(LineKind.IMPLICIT)
        if "z" in free:
            if free <= {"y", "z"}:
                return ClassResult(LineKind.SURFACE_X)
            return ClassResult(LineKind.IMPLICIT_3D)
        return ClassResult(LineKind.EXPLICIT_X)
    if name == "r":
        if "r" in free:
            return ClassResult(LineKind.IMPLICIT)
        if "z" in free:
            # r = f(theta, z): a surface of revolution around z (phase 11).
            if free <= {"theta", "z"}:
                return ClassResult(LineKind.CYL_R)
        return ClassResult(LineKind.POLAR)
    if name == "rho":
        if "rho" in free:
            return ClassResult(LineKind.IMPLICIT)
        if free <= {"theta", "phi"}:
            return ClassResult(LineKind.SPH_RHO)
        return ClassResult(LineKind.VALUE)
    if name == "z":
        if "z" in free:
            return ClassResult(LineKind.IMPLICIT_3D)
        if "r" in free:
            # z = f(r, theta): cylindrical height surface (phase 11).
            if free <= {"r", "theta"}:
                return ClassResult(LineKind.CYL_Z)
            return ClassResult(LineKind.IMPLICIT_3D)
        return ClassResult(LineKind.SURFACE_Z)
    if _reserved_call_head(rhs) in GEOMETRY_NAMES:
        # ``c_1 = circle(P_1, P_2)``: a geometry row, point or object.
        return ClassResult(LineKind.GEOMETRY)
    if _is_literal(rhs):
        return ClassResult(LineKind.NUMBER_DEF, slider=True)
    return ClassResult(LineKind.VALUE_DEF)


def _classify_coords(point: Point) -> ClassResult:
    free = free_names(point.coords) & LINE_SAMPLED
    if len(point.coords) == 2:
        return ClassResult(LineKind.PARAMETRIC if "t" in free else LineKind.POINT)
    if {"u", "v"} <= free:
        return ClassResult(LineKind.PARAMETRIC_SURFACE)
    if free == set():
        return ClassResult(LineKind.POINT_3D)
    return ClassResult(LineKind.PARAMETRIC_CURVE_3D)


def _classify_expression(node: Node) -> ClassResult:
    free = free_names(node) & LINE_SAMPLED
    if "z" in free:
        return ClassResult(LineKind.IMPLICIT_3D)
    if "y" in free:
        return ClassResult(LineKind.IMPLICIT)
    if "x" in free:
        return ClassResult(LineKind.EXPLICIT_Y)
    if free <= {"r", "theta"} and ("theta" in free or "r" in free):
        return ClassResult(LineKind.POLAR)
    return ClassResult(LineKind.VALUE)
