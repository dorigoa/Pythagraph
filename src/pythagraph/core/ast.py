"""AST node types for parsed math text.

Every node carries ``start`` / ``end`` offsets into the source text; both
fields are excluded from ``==`` so two identical formulas compare equal
regardless of position.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Empty:
    """Result of parsing an empty or blank line."""

    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Num:
    value: float
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Name:
    name: str
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Unary:
    op: str  # "-" or "sqrt"
    operand: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Binary:
    op: str  # + - * / ^
    left: Any
    right: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Compare:
    operands: tuple[Any, ...]
    ops: tuple[str, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Call:
    func: Any
    args: tuple[Any, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class CallOrMul:
    """``f(x)``: a call or a product, decided in phase 3."""

    func: Any
    args: tuple[Any, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Prime:
    expr: Any
    order: int = 1
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Derivative:
    variable: Any
    expr: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Point:
    coords: tuple[Any, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class ListLit:
    items: tuple[Any, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class ListRange:
    """``[start...end]`` or ``[start, second...end]`` (``step`` is the
    second item as written)."""

    start_node: Any
    end_node: Any
    step_node: Any = None
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class ListComp:
    expr: Any
    bindings: tuple[Any, ...]  # tuples (Name, Node)
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Index:
    target: Any
    index: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Member:
    target: Any
    axis: str  # "x", "y", "z"
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Piecewise:
    branches: tuple[Any, ...]  # tuples (condition | None, value | None)
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Restrict:
    expr: Any
    condition: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Reduce:
    op: str  # "sum" or "prod"
    variable: Any
    low: Any
    high: Any
    body: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Integral:
    variable: Any
    low: Any
    high: Any
    body: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class With:
    expr: Any
    bindings: tuple[Any, ...]  # tuples (Name, Node)
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Factorial:
    operand: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Equation:
    left: Any
    right: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Regression:
    left: Any
    right: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Action:
    target: Any
    value: Any
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class ActionList:
    actions: tuple[Any, ...]
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


Node = (
    Empty
    | Num
    | Name
    | Unary
    | Binary
    | Compare
    | Call
    | CallOrMul
    | Prime
    | Derivative
    | Point
    | ListLit
    | ListRange
    | ListComp
    | Index
    | Member
    | Piecewise
    | Restrict
    | Reduce
    | Integral
    | With
    | Factorial
    | Equation
    | Regression
    | Action
    | ActionList
)

POSITION_ONLY = (Empty,)


def is_node(value: object) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type) and hasattr(
        value, "start"
    ) and value.__class__.__module__ == __name__


def _children(node: object) -> Iterator[object]:
    """Direct child nodes, in source order."""
    if not dataclasses.is_dataclass(node) or not hasattr(node, "start"):
        return
    for f in dataclasses.fields(node):  # type: ignore[arg-type]
        if not f.compare:
            continue
        yield from _walk_value(getattr(node, f.name))


def _walk_value(value: object) -> Iterator[object]:
    if is_node(value):
        yield value
    elif isinstance(value, tuple):
        for item in value:
            yield from _walk_value(item)


def walk(node: Node) -> Iterator[Node]:
    """Yield ``node`` and every node below it, in source order."""
    yield node
    for child in _children(node):
        yield from walk(child)  # type: ignore[misc]


def _map_children(node: Node, fn: Callable[[Node], Node]) -> Node:
    changed = False
    updates: dict[str, object] = {}
    for f in dataclasses.fields(node):
        if not f.compare:
            continue
        old = getattr(node, f.name)
        new = _map_value(old, fn)
        if new is not old:
            updates[f.name] = new
            changed = True
    result = dataclasses.replace(node, **updates) if changed else node
    return fn(result)


def _map_value(value: object, fn: Callable[[Node], Node]) -> object:
    if is_node(value):
        return _map_children(value, fn)
    if isinstance(value, tuple):
        new_items = tuple(_map_value(item, fn) for item in value)
        return new_items if any(a is not b for a, b in zip(value, new_items)) else value
    return value


def transform(node: Node, fn: Callable[[Node], Node]) -> Node:
    """Apply ``fn`` bottom-up: children first, then the rebuilt parent."""
    return _map_children(node, fn)
