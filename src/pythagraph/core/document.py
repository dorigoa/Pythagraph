"""Saveable data model of the notebook: items, styles, sliders.

No Qt here.  An ``Item`` is one row of the panel.  New row types (tables,
notes, folders) are added by defining another dataclass with an ``id`` field
and appending it to the ``Item`` union below: all code that stores or moves
rows works on ``id`` only, so it keeps working unchanged.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LineStyle:
    color: str = "#0072B2"  # hex "#rrggbb"
    width: float = 2.5
    opacity: float = 1.0
    dash: str = "solid"  # "solid" | "dashed" | "dotted"
    visible: bool = True
    # Point rows only (phase 5): marker shape and list options.
    point_shape: str = "circle"  # "circle" | "ring" | "cross" | "square" | "diamond"
    point_join: bool = False
    point_fill: bool = False


@dataclass
class SliderSpec:
    min: float = -10.0
    max: float = 10.0
    step: float | None = None
    playing: bool = False
    mode: str = "bounce"  # "bounce" | "loop" | "once"
    speed: float = 1.0  # full min->max run every 3 s at speed 1


@dataclass
class ExpressionItem:
    id: int
    text: str = ""
    style: LineStyle = field(default_factory=LineStyle)
    slider: SliderSpec | None = None
    # Parameter interval of parametric/polar rows, as expression texts
    # ("2pi" is fine); None means the default (0..1, or 0..period/12pi).
    t_min: str | None = None
    t_max: str | None = None
    # Optional point label; ${name} is replaced by the value of `name`.
    label: str | None = None


Item = ExpressionItem


def item_id(item: Item) -> int:
    """Identifier of any row type."""
    return int(item.id)


@dataclass
class View2DState:
    """Camera saved with the document (physical pixels not stored)."""

    cx: float = 0.0
    cy: float = 0.0
    sx: float = 0.02
    sy: float = 0.02


@dataclass
class Document:
    items: list[Item] = field(default_factory=list)
    view2d: View2DState = field(default_factory=View2DState)
    next_id: int = 1

    # -- items ---------------------------------------------------------------

    def add_expression(self, index: int | None = None, text: str = "") -> ExpressionItem:
        item = ExpressionItem(id=self.next_id, text=text)
        self.next_id += 1
        if index is None:
            self.items.append(item)
        else:
            self.items.insert(max(0, min(index, len(self.items))), item)
        return item

    def item(self, id: int) -> Item | None:
        for it in self.items:
            if item_id(it) == id:
                return it
        return None

    def remove(self, id: int) -> None:
        self.items = [it for it in self.items if item_id(it) != id]

    def index(self, id: int) -> int:
        for i, it in enumerate(self.items):
            if item_id(it) == id:
                return i
        return -1

    def ids(self) -> list[int]:
        return [item_id(it) for it in self.items]

    def move(self, id: int, to_index: int) -> None:
        i = self.index(id)
        if i < 0:
            return
        item = self.items.pop(i)
        self.items.insert(max(0, min(to_index, len(self.items))), item)

    # -- save / load ----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def from_dict(self, data: dict[str, Any]) -> None:
        self.items = [_item_from_dict(d) for d in data.get("items", [])]
        view = data.get("view2d") or {}
        self.view2d = View2DState(**view)
        self.next_id = int(data.get("next_id", 1))


def _item_from_dict(data: dict[str, Any]) -> Item:
    slider = data.get("slider")
    return ExpressionItem(
        id=int(data["id"]),
        text=str(data.get("text", "")),
        style=LineStyle(**(data.get("style") or {})),
        slider=SliderSpec(**slider) if slider else None,
        t_min=data.get("t_min"),
        t_max=data.get("t_max"),
        label=data.get("label"),
    )
