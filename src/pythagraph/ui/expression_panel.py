"""Scrollable vertical list of expression rows.

The panel owns the widgets, the controller owns the data: ``sync_rows``
aligns one row per document item, the methods below update one row.
All signals carry the row id.  Dragging a handle reorders the rows and
emits ``order_changed`` with the new list of ids.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ..core.document import (
    Document,
    ExpressionItem,
    Item,
    LineStyle,
    SliderSpec,
    TableItem,
)
from .expression_row import DRAG_MIME, ExpressionRow, _drag_source_id
from .slider_row import SliderRow
from .table_row import TableRow


class ExpressionPanel(QtWidgets.QScrollArea):
    """The notebook lines on the left of the window."""

    text_changed = QtCore.Signal(int, str)
    line_enter = QtCore.Signal(int)
    lines_pasted = QtCore.Signal(int, list)  # id, list[str]
    line_backspace_empty = QtCore.Signal(int)
    line_delete = QtCore.Signal(int)
    visibility_toggled = QtCore.Signal(int)
    style_requested = QtCore.Signal(int)
    style_applied = QtCore.Signal(int, object)  # LineStyle
    create_slider = QtCore.Signal(int, object)  # id, name or None
    order_changed = QtCore.Signal(list)  # list[int]
    slider_value = QtCore.Signal(int, float)
    slider_limits = QtCore.Signal(int)  # the limits are in the SliderSpec
    slider_play = QtCore.Signal(int, bool)
    slider_mode = QtCore.Signal(int, str)
    slider_speed = QtCore.Signal(int, float)
    slider_drag = QtCore.Signal(int, bool)  # id, grabbed
    t_range_changed = QtCore.Signal(int, str, str)
    uv_range_changed = QtCore.Signal(int, str, str, str, str)
    surface_options_changed = QtCore.Signal(int, bool, bool)
    label_changed = QtCore.Signal(int, str)
    point_options_changed = QtCore.Signal(int, str, bool, bool)
    table_changed = QtCore.Signal(int)
    #: Emitted *before* a table cell changes (phase 13c): the controller
    #: snapshots the document here, so the first edit can be undone.
    table_will_change = QtCore.Signal(int)
    regression_residuals = QtCore.Signal(int)
    #: Declared for the :class:`~.panel_api.PanelApi` contract; the text
    #: panel never emits it (only the visual web panel does, phase 13b).
    latex_invalid = QtCore.Signal(int, str, str)
    #: This panel shows texts only: an unfinished LaTeX formula is dropped.
    edits_latex = False

    def __init__(
        self, document: Document | None = None, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._document = document
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._rows: dict[int, ExpressionRow] = {}
        self._order: list[int] = []
        # Phase 12a: the row whose editor had focus most recently, for the
        # "Calcolo della riga…" action of the Aiuto menu.
        self._last_focus: int | None = None
        self._watched: dict[int, QtWidgets.QWidget] = {}
        # QAbstractScrollArea::setWidget installs the scroll area as event
        # filter on the widget: all attributes used by eventFilter must
        # already exist before the call.
        body = QtWidgets.QWidget()
        self._body = body
        self._rows_layout = QtWidgets.QVBoxLayout(body)
        self._rows_layout.setContentsMargins(4, 6, 8, 6)
        self._rows_layout.setSpacing(2)
        self._rows_layout.addStretch(1)
        self.setWidget(body)
        body.setAcceptDrops(True)
        body.installEventFilter(self)

    # -- structure -----------------------------------------------------------

    def sync_rows(self, items: list[Item]) -> None:
        """One row per item, same order; existing rows are kept."""
        wanted = {item.id for item in items}
        for id in [i for i in self._order if i not in wanted]:
            row = self._rows.pop(id)
            self._rows_layout.removeWidget(row)
            self._watched.pop(id, None)
            if self._last_focus == id:
                self._last_focus = None
            row.deleteLater()
        index = 0
        for item in items:
            row = self._rows.get(item.id)
            if row is None:
                row = (
                    self._make_table_row(item)
                    if isinstance(item, TableItem)
                    else self._make_row(item.id)
                )
            self._rows[item.id] = row
            if self._rows_layout.indexOf(row) != index:
                self._rows_layout.insertWidget(index, row)
            index += 1
            if isinstance(item, TableItem):
                assert isinstance(row, TableRow)
                row.set_item(item)
            else:
                assert isinstance(row, ExpressionRow)
                if row.editor_text() != item.text:
                    row.set_text(item.text)  # undo: only the changed rows
                row.set_style(item.style)
        self._order = [item.id for item in items]

    def _make_table_row(self, item: TableItem) -> TableRow:
        document = self._document
        assert document is not None  # created by the window before the rows
        row = TableRow(item.id, item, document)
        row.changed.connect(lambda i=item.id: self.table_changed.emit(i))
        row.about_to_change.connect(lambda i=item.id: self.table_will_change.emit(i))
        row.delete_clicked.connect(lambda i=item.id: self.line_delete.emit(i))
        row.drop_requested.connect(self._on_drop)
        # Table cells count as row focus too (focused_id, last_focus).
        self._watched[item.id] = row.view
        row.view.installEventFilter(self)
        return row

    def _make_row(self, id: int) -> ExpressionRow:
        row = ExpressionRow(id)
        row.changed.connect(lambda text, i=id: self.text_changed.emit(i, text))
        row.enter_pressed.connect(lambda i=id: self.line_enter.emit(i))
        row.lines_pasted.connect(lambda ls, i=id: self.lines_pasted.emit(i, ls))
        row.backspace_empty_pressed.connect(lambda i=id: self.line_backspace_empty.emit(i))
        row.delete_clicked.connect(lambda i=id: self.line_delete.emit(i))
        row.visibility_clicked.connect(lambda i=id: self.visibility_toggled.emit(i))
        row.style_requested.connect(lambda i=id: self.style_requested.emit(i))
        row.style_applied.connect(lambda s, i=id: self.style_applied.emit(i, s))
        row.create_slider_clicked.connect(lambda n, i=id: self.create_slider.emit(i, n))
        row.drop_requested.connect(self._on_drop)
        row.move_up_pressed.connect(lambda i=id: self._move_focus(i, -1))
        row.move_down_pressed.connect(lambda i=id: self._move_focus(i, +1))
        row.slider_value.connect(lambda v, i=id: self.slider_value.emit(i, v))
        row.slider_limits.connect(lambda i=id: self.slider_limits.emit(i))
        row.slider_play.connect(lambda p, i=id: self.slider_play.emit(i, p))
        row.slider_mode.connect(lambda m, i=id: self.slider_mode.emit(i, m))
        row.slider_speed.connect(lambda s, i=id: self.slider_speed.emit(i, s))
        row.slider_drag.connect(lambda d, i=id: self.slider_drag.emit(i, d))
        row.t_range_changed.connect(lambda a, b, i=id: self.t_range_changed.emit(i, a, b))
        row.uv_range_changed.connect(
            lambda a, b, c, d, i=id: self.uv_range_changed.emit(i, a, b, c, d)
        )
        row.surface_options_changed.connect(
            lambda m, c, i=id: self.surface_options_changed.emit(i, m, c)
        )
        row.label_changed.connect(lambda text, i=id: self.label_changed.emit(i, text))
        row.point_options_changed.connect(
            lambda s, j, f, i=id: self.point_options_changed.emit(i, s, j, f)
        )
        row.regression_residuals.connect(lambda i=id: self.regression_residuals.emit(i))
        # Remember which row had focus last: the editor widget of a future
        # implementation may not be a QWidget, so check before watching.
        editor = getattr(row, "_editor", None)
        if isinstance(editor, QtWidgets.QWidget):
            self._watched[id] = editor
            editor.installEventFilter(self)
        return row

    def _on_drop(self, source: int, target: int, before: bool) -> None:
        if source not in self._order:
            return
        order = [i for i in self._order if i != source]
        pos = order.index(target) + (0 if before else 1)
        order.insert(pos, source)
        self._order = order
        self.order_changed.emit(list(order))

    # -- per-row updates -------------------------------------------------------

    def row(self, id: int) -> ExpressionRow | None:
        row = self._rows.get(id)
        return row if isinstance(row, ExpressionRow) else None

    def table_row(self, id: int) -> TableRow | None:
        row = self._rows.get(id)
        return row if isinstance(row, TableRow) else None

    def set_regression(self, id: int, text: str, is_error: bool, show_button: bool) -> None:
        row = self.row(id)
        if row is not None:
            row.set_regression(text, is_error, show_button)

    def set_table_errors(
        self,
        id: int,
        header_errors: dict[int, str],
        cell_errors: dict[tuple[int, int], str],
    ) -> None:
        row = self.table_row(id)
        if row is not None:
            row.set_errors(header_errors, cell_errors)

    def set_text(self, id: int, text: str) -> None:
        row = self._rows.get(id)
        if row is not None:
            row.set_text(text)

    def set_info(self, id: int, text: str, is_error: bool, missing: tuple[str, ...]) -> None:
        row = self._rows.get(id)
        if row is not None:
            row.set_info(text, is_error)
            row.set_missing(missing)

    def set_style(self, id: int, style: LineStyle) -> None:
        row = self._rows.get(id)
        if row is not None:
            row.set_style(style)

    def set_slider(self, id: int, spec: SliderSpec | None, value: float | None = None) -> None:
        row = self._rows.get(id)
        if row is not None:
            row.set_slider(spec, value)

    def slider_row(self, id: int) -> SliderRow | None:
        row = self._rows.get(id)
        return row.slider_row() if row is not None else None

    def set_options(
        self,
        id: int,
        t_range: tuple[str, str] | None = None,
        label: str | None = None,
        point: tuple[str, bool, bool] | None = None,
        t_hint: tuple[str, str] = ("0", "1"),
        surface: tuple[str, str, str, str, bool, bool] | None = None,
    ) -> None:
        row = self._rows.get(id)
        if row is not None:
            row.set_options(t_range, label, point, t_hint, surface)

    def set_surface_options(
        self, id: int, u_min: str, u_max: str, v_min: str, v_max: str,
        mesh: bool, colormap: bool,
    ) -> None:
        """Fill the u/v edits and the surface checkboxes of a 3D row."""
        row = self.row(id)
        if row is not None:
            row.set_options(surface=(u_min, u_max, v_min, v_max, mesh, colormap))

    def focus_row(self, id: int) -> None:
        row = self._rows.get(id)
        if row is None:
            return
        if isinstance(row, TableRow):
            row.view.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        else:
            row.editor.focus_end()
        self.ensureWidgetVisible(row)

    # -- PanelApi methods (phase 13b): the controllers never touch a widget ---

    def focused_id(self) -> int | None:
        """Id of the row that has focus right now (editor or table cells)."""
        for row_id, widget in self._watched.items():
            if widget is not None and widget.hasFocus():
                return row_id
        return None

    def open_style(self, id: int, style: LineStyle) -> None:
        row = self.row(id)
        if row is not None:
            row.open_style_popup(style)

    def format_slider(self, id: int, value: float) -> str:
        row = self.row(id)
        if row is not None:
            return row.slider_row().format_value(value)
        return f"{value:g}"

    def set_slider_playing(self, id: int, playing: bool) -> None:
        row = self.row(id)
        if row is not None:
            row.slider_row().set_playing(playing)

    def move_slider(self, id: int, value: float) -> None:
        row = self.row(id)
        if row is not None:
            row.slider_row().follow_value(value)

    def refresh_table(self, id: int) -> None:
        """Repaint a table after the controller wrote cells from outside."""
        row = self.table_row(id)
        if row is not None:
            row.refresh_cells()

    # -- drop on empty space: append at the end -------------------------------

    def last_focus(self) -> int | None:
        """Id of the row whose editor had focus most recently."""
        return self._last_focus

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.FocusIn:
            for row_id, widget in self._watched.items():
                if widget is watched:
                    self._last_focus = row_id
                    break
        if watched is self._body and event.type() in (
            QtCore.QEvent.Type.DragEnter,
            QtCore.QEvent.Type.DragMove,
        ):
            if event.mimeData().hasFormat(DRAG_MIME):  # type: ignore[attr-defined]
                event.acceptProposedAction()  # type: ignore[attr-defined]
                return True
        elif watched is self._body and event.type() == QtCore.QEvent.Type.Drop:
            drop_event = event  # QDropEvent: mimeData is read only on drop
            source = _drag_source_id(drop_event.mimeData())
            if source is not None and source in self._order:
                order = [i for i in self._order if i != source]
                order.append(source)
                self._order = order
                self.order_changed.emit(list(order))
                event.acceptProposedAction()  # type: ignore[attr-defined]
                return True
        return super().eventFilter(watched, event)

    # -- keyboard navigation -----------------------------------------------------

    def _move_focus(self, id: int, delta: int) -> None:
        if id not in self._order:
            return
        index = self._order.index(id) + delta
        if 0 <= index < len(self._order):
            self.focus_row(self._order[index])
