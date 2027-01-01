"""Table row of the expression panel (phase 7).

One ``TableItem`` is edited by a ``QTableView`` over a model (never one
widget per cell: tables can reach 10.000 rows).  Row 0 of the grid is the
header (a name or an expression); the grid always shows one extra empty
row and one extra empty column.  Tab, Enter and the arrows move through
the cells; Ctrl+V pastes from a spreadsheet (tab, semicolon or comma
separated, decimal comma recognised).

No math here: the model only reads and writes the ``TableItem`` texts;
the workspace computes the values and the controller draws them.
"""

from __future__ import annotations

import re
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.document import Document, TableItem, TableColumn
from ..core.tables import split_header
from . import strings

DRAG_MIME = "application/x-pythagraph-row"
MAX_TABLE_ROWS = 10_000

_DECIMAL_COMMA = re.compile(r"^\s*[+-]?\d+([.,]\d+)?([eE][+-]?\d+)?\s*$")


def parse_paste(text: str) -> list[list[str]]:
    """Spreadsheet clipboard text to a grid of cell strings.

    Separator: tab, else semicolon, else comma.  When the separator is
    not a comma, a decimal comma inside a cell becomes a dot.
    """
    lines = [line for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []
    first = lines[0]
    if "\t" in first:
        sep = "\t"
    elif ";" in first:
        sep = ";"
    elif "," in first:
        sep = ","
    else:
        sep = "\t"
    grid: list[list[str]] = []
    for line in lines:
        if not line.strip():
            grid.append([])
            continue
        parts = line.split(sep)
        if sep != ",":
            parts = [
                part.replace(",", ".") if _DECIMAL_COMMA.match(part) else part
                for part in parts
            ]
        grid.append([part.strip() for part in parts])
    return grid


def looks_numeric(text: str) -> bool:
    try:
        float(text.replace(",", "."))
    except ValueError:
        return False
    return True


def split_csv(text: str) -> tuple[list[str], list[list[str]]]:
    """CSV text to (headers, rows); the first line is a header unless all
    its fields are numbers."""
    grid = parse_paste(text)
    if not grid:
        return [], []
    first = grid[0]
    if first and all(field.strip() and looks_numeric(field) for field in first):
        return [], grid
    return first, grid[1:]


class TableValueModel(QtCore.QAbstractTableModel):
    """Header row plus the stored cells; errors paint the cell red."""

    changed = QtCore.Signal()

    def __init__(
        self,
        item: TableItem,
        column_id_factory: "Callable[[], int] | None" = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.item = item
        self._new_column_id = column_id_factory
        self.header_errors: dict[int, str] = {}
        self.cell_errors: dict[tuple[int, int], str] = {}  # (col, row)

    # -- Qt model ------------------------------------------------------------

    def rowCount(self, parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = None) -> int:  # type: ignore[assignment]
        if parent.isValid():
            return 0
        return len(self.item.rows) + 2  # header, data, one spare row

    def columnCount(self, parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = None) -> int:  # type: ignore[assignment]
        if parent.isValid():
            return 0
        return len(self.item.columns) + 1  # one spare column

    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        base = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
        if not index.isValid():
            return base
        col, row = index.column(), index.row()
        if row == 0 or col < len(self.item.columns):
            if row > 0 and col < len(self.item.columns):
                if self._is_expression(col):
                    return base  # computed column: read-only
            return base | QtCore.Qt.ItemFlag.ItemIsEditable
        return base

    def data(
        self, index: QtCore.QModelIndex, role: int = QtCore.Qt.ItemDataRole.DisplayRole
    ) -> object:
        if not index.isValid():
            return None
        col, row = index.column(), index.row()
        if role in (QtCore.Qt.ItemDataRole.DisplayRole, QtCore.Qt.ItemDataRole.EditRole):
            if row == 0:
                if col < len(self.item.columns):
                    return self.item.columns[col].header
                return ""
            return self.item.cell(row - 1, col)
        if role == QtCore.Qt.ItemDataRole.BackgroundRole:
            message = self._error_at(col, row)
            if message is not None:
                return QtGui.QBrush(QtGui.QColor("#fbd9d4"))
        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            return self._error_at(col, row)
        return None

    def setData(
        self, index: QtCore.QModelIndex, value: object, role: int = QtCore.Qt.ItemDataRole.EditRole
    ) -> bool:
        if role != QtCore.Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        col, row = index.column(), index.row()
        text = str(value)
        if row == 0:
            if col >= len(self.item.columns):
                self.append_column()
            if col >= len(self.item.columns):
                return False
            self.item.columns[col].header = text
            self.changed.emit()
            self.headerDataChanged.emit(QtCore.Qt.Orientation.Horizontal, col, col)
            return True
        if col >= len(self.item.columns):
            self.append_column()
            if col >= len(self.item.columns):
                return False
        if row - 1 > len(self.item.rows):
            return False
        if row - 1 == len(self.item.rows):
            if len(self.item.rows) >= MAX_TABLE_ROWS:
                return False
            self.item.rows.append([""] * len(self.item.columns))
        self.item.set_cell(row - 1, col, text)
        self.changed.emit()
        return True

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ) -> object:
        if role == QtCore.Qt.ItemDataRole.DisplayRole and orientation == QtCore.Qt.Orientation.Vertical:
            return "" if section == 0 else str(section)
        return None

    # -- helpers ---------------------------------------------------------------

    def _is_expression(self, col: int) -> bool:
        header = self.item.columns[col].header.strip()
        if not header:
            return False
        kind, _error = split_header(header)
        return kind is not None and kind[0] == "expr"

    def append_column(self) -> None:
        if self._new_column_id is None:
            return
        self.item.add_column(TableColumn(id=self._new_column_id()))
        self.beginResetModel()
        self.endResetModel()

    def _error_at(self, col: int, row: int) -> str | None:
        if row == 0:
            if col < len(self.item.columns):
                return self.header_errors.get(self.item.columns[col].id)
            return None
        if col < len(self.item.columns):
            return self.cell_errors.get((self.item.columns[col].id, row - 1))
        return None


class TableRow(QtWidgets.QWidget):
    """The widget shown in the panel for one ``TableItem``."""

    changed = QtCore.Signal()
    delete_clicked = QtCore.Signal()
    drop_requested = QtCore.Signal(int, int, bool)
    move_up_pressed = QtCore.Signal()
    move_down_pressed = QtCore.Signal()

    def __init__(
        self,
        row_id: int,
        item: TableItem,
        document: Document,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.row_id = row_id
        self.item = item
        self.setAcceptDrops(True)
        self._drag_indicator = ""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 4)
        layout.setSpacing(2)

        self.model = TableValueModel(item, document.new_column_id, self)
        self.model.changed.connect(self.changed)
        self.view = QtWidgets.QTableView(self)
        self.view.setModel(self.model)
        self.view.horizontalHeader().setVisible(False)
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.view.verticalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Fixed
        )
        self.view.horizontalHeader().setDefaultSectionSize(96)
        self.view.setWordWrap(False)
        self.view.setMinimumHeight(140)
        self.view.setMaximumHeight(260)
        self.view.installEventFilter(self)
        layout.addWidget(self.view)

        layout.addWidget(self._make_toolbar())
        self._error_label = QtWidgets.QLabel()
        self._error_label.setStyleSheet("color: #c0392b;")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        layout.addWidget(self._error_label)

        self._sync_toolbar()

    # -- toolbar ------------------------------------------------------------

    def _make_toolbar(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._delete = QtWidgets.QToolButton()
        self._delete.setText("✕")
        self._delete.setAutoRaise(True)
        self._delete.setToolTip(strings.TABLE_DELETE)
        self._delete.clicked.connect(self.delete_clicked)
        layout.addWidget(self._delete)

        self._add_row = QtWidgets.QToolButton()
        self._add_row.setText("+ riga")
        self._add_row.setAutoRaise(True)
        self._add_row.clicked.connect(self._on_add_row)
        layout.addWidget(self._add_row)

        self._add_column = QtWidgets.QToolButton()
        self._add_column.setText("+ colonna")
        self._add_column.setAutoRaise(True)
        self._add_column.clicked.connect(self._on_add_column)
        layout.addWidget(self._add_column)

        layout.addSpacing(8)
        layout.addWidget(QtWidgets.QLabel(strings.TABLE_COLUMN_CAPTION))
        self._column_combo = QtWidgets.QComboBox()
        self._column_combo.currentIndexChanged.connect(self._sync_column_options)
        layout.addWidget(self._column_combo)

        self._plot_combo = QtWidgets.QComboBox()
        for key, label in strings.TABLE_PLOT_MODES:
            self._plot_combo.addItem(label, key)
        self._plot_combo.currentIndexChanged.connect(self._apply_column_options)
        layout.addWidget(self._plot_combo)

        self._lock_combo = QtWidgets.QComboBox()
        for key, label in strings.TABLE_LOCKS:
            self._lock_combo.addItem(label, key)
        self._lock_combo.currentIndexChanged.connect(self._apply_column_options)
        layout.addWidget(self._lock_combo)
        layout.addStretch(1)
        return bar

    def _on_add_row(self) -> None:
        if len(self.item.rows) >= MAX_TABLE_ROWS:
            return
        self.item.rows.append([""] * len(self.item.columns))
        self.model.beginResetModel()
        self.model.endResetModel()
        self.changed.emit()

    def _on_add_column(self) -> None:
        self.model.append_column()
        self._sync_toolbar()
        self.changed.emit()

    def _sync_toolbar(self) -> None:
        current = self._column_combo.currentData()
        self._column_combo.blockSignals(True)
        self._column_combo.clear()
        self._column_combo.addItem(strings.TABLE_NO_COLUMN, None)
        for column in self.item.columns:
            name = column.header.strip() or f"#{column.id}"
            self._column_combo.addItem(name, column.id)
        if current is not None:
            index = self._column_combo.findData(current)
            self._column_combo.setCurrentIndex(max(index, 0))
        self._column_combo.blockSignals(False)
        self._sync_column_options()

    def _selected_column(self) -> int | None:
        return self._column_combo.currentData()

    def _sync_column_options(self) -> None:
        col_id = self._selected_column()
        column = next((c for c in self.item.columns if c.id == col_id), None)
        for combo, value in (
            (self._plot_combo, column.plot if column else "points"),
            (self._lock_combo, column.lock if column else "none"),
        ):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(combo.findData(value), 0))
            combo.setEnabled(column is not None)
            combo.blockSignals(False)

    def _apply_column_options(self) -> None:
        col_id = self._selected_column()
        column = next((c for c in self.item.columns if c.id == col_id), None)
        if column is None:
            return
        plot = self._plot_combo.currentData()
        lock = self._lock_combo.currentData()
        if plot is None or lock is None:
            return
        if column.plot == str(plot) and column.lock == str(lock):
            return
        column.plot = str(plot)
        column.lock = str(lock)
        self.changed.emit()

    # -- errors from the workspace -------------------------------------------

    def set_errors(
        self,
        header_errors: dict[int, str],
        cell_errors: dict[tuple[int, int], str],
    ) -> None:
        changed = header_errors != self.model.header_errors or (
            cell_errors != self.model.cell_errors
        )
        self.model.header_errors = header_errors
        self.model.cell_errors = cell_errors
        first = ""
        if header_errors:
            first = next(iter(header_errors.values()))
        elif cell_errors:
            first = f"{len(cell_errors)} celle con errore"
        if first:
            self._error_label.setText(first)
            self._error_label.show()
        else:
            self._error_label.hide()
        if changed:
            self.model.dataChanged.emit(
                self.model.index(0, 0),
                self.model.index(max(self.model.rowCount() - 1, 0), max(self.model.columnCount() - 1, 0)),
            )

    def refresh(self) -> None:
        self.model.beginResetModel()
        self.model.endResetModel()
        self._sync_toolbar()

    def refresh_cells(self) -> None:
        """Repaint every cell (the controller wrote some from outside)."""
        self.model.dataChanged.emit(
            self.model.index(0, 0),
            self.model.index(
                max(self.model.rowCount() - 1, 0),
                max(self.model.columnCount() - 1, 0),
            ),
        )

    # -- paste ---------------------------------------------------------------

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt method
        if (
            event.matches(QtGui.QKeySequence.StandardKey.Paste)
            and self.view.hasFocus()
            and self._paste_from_clipboard()
        ):
            event.accept()
            return
        super().keyPressEvent(event)

    def _paste_from_clipboard(self) -> bool:
        text = QtWidgets.QApplication.clipboard().text()
        if not text:
            return False
        grid = parse_paste(text)
        if not grid:
            return False
        start = self.view.currentIndex()
        row0 = start.row() if start.isValid() else 0
        col0 = start.column() if start.isValid() else 0
        self._apply_paste(grid, row0, col0)
        return True

    def _apply_paste(self, grid: list[list[str]], row0: int, col0: int) -> None:
        if row0 == 0:  # pasting onto the header row: fill headers then data
            headers = grid[0]
            for offset, text in enumerate(headers):
                col = col0 + offset
                while col >= len(self.item.columns):
                    self.model.append_column()
                self.item.columns[col].header = text
            grid = grid[1:]
            row0 = 1
        for row_offset, parts in enumerate(grid):
            row = row0 - 1 + row_offset  # model row -> stored row
            if row >= MAX_TABLE_ROWS:
                break
            for col_offset, text in enumerate(parts):
                col = col0 + col_offset
                while col >= len(self.item.columns):
                    self.model.append_column()
                self.item.set_cell(row, col, text)
        self.model.beginResetModel()
        self.model.endResetModel()
        self._sync_toolbar()
        self.changed.emit()

    # -- row drag & drop (same mime as expression rows) ------------------------

    def start_drag(self) -> None:
        drag = QtGui.QDrag(self)
        mime = QtCore.QMimeData()
        mime.setData(DRAG_MIME, str(self.row_id).encode("ascii"))
        mime.setText(str(self.row_id))
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.exec(QtCore.Qt.DropAction.MoveAction)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(DRAG_MIME):
            event.acceptProposedAction()
            self._set_indicator(self._drop_above(event))

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(DRAG_MIME):
            event.acceptProposedAction()
            self._set_indicator(self._drop_above(event))

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:  # noqa: N802
        self._set_indicator("")

    def dropEvent(self, event: QtGui.QDropEvent) -> None:  # noqa: N802
        self._set_indicator("")
        if not event.mimeData().hasFormat(DRAG_MIME):
            return
        try:
            source = int(bytes(event.mimeData().data(DRAG_MIME)).decode("ascii"))
        except ValueError:
            return
        if source == self.row_id:
            return
        self.drop_requested.emit(source, self.row_id, self._drop_above(event))
        event.acceptProposedAction()

    def _drop_above(self, event: QtGui.QDropEvent) -> bool:
        return event.position().y() < self.height() / 2.0

    def _set_indicator(self, where: str) -> None:
        if where == self._drag_indicator:
            return
        self._drag_indicator = where
        border = ""
        if where == "above":
            border = "border-top: 2px solid #0072B2;"
        elif where == "below":
            border = "border-bottom: 2px solid #0072B2;"
        self.setStyleSheet(f"TableRow {{ {border} }}")
