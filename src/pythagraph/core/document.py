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
    # Surface rows only (phase 10): world-step mesh lines and z color scale.
    mesh: bool = False
    colormap: bool = False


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
    #: LaTeX of a formula that does not parse yet (phase 13b, visual
    #: editor).  Set only while ``parse_latex`` fails: ``text`` keeps the
    #: last valid formula, and both are saved and undone together.  When
    #: the formula becomes valid again it goes back to ``None``.
    latex: str | None = None
    # Parameter interval of parametric/polar rows, as expression texts
    # ("2pi" is fine); None means the default (0..1, or 0..period/12pi).
    t_min: str | None = None
    t_max: str | None = None
    # Second parameter interval (u, v) of 3D parametric surfaces (phase 10).
    v_min: str | None = None
    v_max: str | None = None
    # Optional point label; ${name} is replaced by the value of `name`.
    label: str | None = None


@dataclass
class TableColumn:
    """One column of a table: the header is a name (a list) or an
    expression (read-only computed column).  ``plot`` picks how the column
    is drawn against the first one; ``lock`` freezes dragged points."""

    id: int
    header: str = ""
    plot: str = "points"  # "none" | "points" | "lines" | "both"
    lock: str = "none"  # "none" | "x" | "y" | "both"
    style: LineStyle = field(default_factory=LineStyle)


@dataclass
class TableItem:
    id: int
    columns: list[TableColumn] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)

    def cell(self, row: int, col: int) -> str:
        if 0 <= row < len(self.rows) and 0 <= col < len(self.rows[row]):
            return self.rows[row][col]
        return ""

    def set_cell(self, row: int, col: int, text: str) -> None:
        while len(self.rows) <= row:
            self.rows.append([""] * len(self.columns))
        while len(self.rows[row]) <= col:
            self.rows[row].append("")
        self.rows[row][col] = text

    def add_column(self, column: TableColumn) -> None:
        self.columns.append(column)
        for row in self.rows:
            row.append("")


Item = ExpressionItem | TableItem


@dataclass
class GraphSettings:
    """Plot settings saved inside the document (phase 8).

    Limits and grid steps are *expression texts* so they can use ``pi`` and
    the other names of the language; an empty text means "automatic".
    Theme and window layout are not here: they go to ``QSettings``.
    """

    show_grid: bool = True
    show_numbers: bool = True
    show_axes: bool = True
    show_arrows: bool = False
    x_label: str = ""
    y_label: str = ""
    x_min: str = ""
    x_max: str = ""
    y_min: str = ""
    y_max: str = ""
    same_scale: bool = False
    lock_view: bool = False
    step_x: str = ""
    step_y: str = ""
    log_x: bool = False
    log_y: bool = False
    polar: bool = False
    polar_deg: bool = False  # polar angle labels in degrees instead of pi
    angle_unit: str = "rad"  # "rad" | "deg": input of trig functions
    text_scale: float = 1.0
    width_scale: float = 1.0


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
class View3DState:
    """3D camera and box limits saved with the document (phase 10).

    Angles are radians; the limits are world units.  The defaults are the
    same as ``render.view3d.View3D``'s initial camera.
    """

    xmin: float = -5.0
    xmax: float = 5.0
    ymin: float = -5.0
    ymax: float = 5.0
    zmin: float = -5.0
    zmax: float = 5.0
    azimuth: float = -0.9
    elevation: float = 0.35
    distance: float = 4.6


@dataclass
class Document:
    items: list[Item] = field(default_factory=list)
    view2d: View2DState = field(default_factory=View2DState)
    view3d: View3DState = field(default_factory=View3DState)
    #: Which canvas the document opens on: "2d" or "3d" (phase 10).
    mode: str = "2d"
    next_id: int = 1
    # Seed of ``random(dist, n)``: the "new random numbers" command raises it.
    random_seed: int = 1
    settings: GraphSettings = field(default_factory=GraphSettings)
    # Round-trip of files written by newer versions: unknown top-level keys,
    # unknown fields of known items (by id) and items this version cannot
    # model are kept here and written back untouched (see core/serialize.py).
    reserved: dict[str, Any] = field(default_factory=dict)
    item_extras: dict[int, dict[str, Any]] = field(default_factory=dict)
    foreign_items: list[dict[str, Any]] = field(default_factory=list)

    # -- items ---------------------------------------------------------------

    def add_expression(self, index: int | None = None, text: str = "") -> ExpressionItem:
        item = ExpressionItem(id=self.next_id, text=text)
        self.next_id += 1
        if index is None:
            self.items.append(item)
        else:
            self.items.insert(max(0, min(index, len(self.items))), item)
        return item

    def add_table(
        self, index: int | None = None, columns: int = 2, rows: int = 0
    ) -> TableItem:
        """Empty table with ``columns`` unnamed columns and ``rows`` rows."""
        item = TableItem(id=self.next_id)
        self.next_id += 1
        item.columns = [
            TableColumn(id=self.next_id + i) for i in range(columns)
        ]
        self.next_id += columns
        item.rows = [[""] * columns for _ in range(rows)]
        if index is None:
            self.items.append(item)
        else:
            self.items.insert(max(0, min(index, len(self.items))), item)
        return item

    def new_column_id(self) -> int:
        id = self.next_id
        self.next_id += 1
        return id

    def column(self, id: int) -> TableColumn | None:
        for item in self.items:
            if isinstance(item, TableItem):
                for column in item.columns:
                    if column.id == id:
                        return column
        return None

    def table_of_column(self, id: int) -> TableItem | None:
        for item in self.items:
            if isinstance(item, TableItem):
                if any(column.id == id for column in item.columns):
                    return item
        return None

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
    #
    # The ``.pygraph`` JSON lives in ``core/serialize.py``: this module only
    # models the data.  ``new_document`` is used when opening a file or when
    # undoing: fields are replaced in place so other code keeps its
    # ``Document`` reference.

    def adopt(self, other: Document) -> None:
        """Copy every field of ``other`` into this document (in place)."""
        for field_spec in dataclasses.fields(self):
            setattr(self, field_spec.name, getattr(other, field_spec.name))
