"""One line of the expression panel.

Layout: drag handle, color pill (click = show/hide, right click or long
press = style), the editor, a delete button visible on hover, then the
info row (error in red, or the computed value, or the "create slider"
buttons) and the optional slider row.

The editor sits behind the small :class:`FormulaEditor` interface: phase
13 will replace the implementation without touching this widget.
"""

from __future__ import annotations

from typing import Protocol

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.document import LineStyle, SliderSpec
from . import strings
from .panel_api import pasted_lines
from .regression_view import RegressionView
from .slider_row import SliderRow
from .style_popup import StylePopup

DRAG_MIME = "application/x-pythagraph-row"


class FormulaEditor(Protocol):
    """Interface expected from the line editor (implementation in ``_Editor``).

    Signals it must expose: ``changed()``, ``enter()``,
    ``lines_pasted(list[str])``, ``backspace_empty()``, ``move_up()``,
    ``move_down()``.
    """

    def text(self) -> str: ...
    def set_text(self, text: str) -> None: ...
    def focus_end(self) -> None: ...


class _Editor(QtWidgets.QPlainTextEdit):
    """Single logical line that wraps and grows; the FormulaEditor signals."""

    changed = QtCore.Signal()
    enter = QtCore.Signal()
    lines_pasted = QtCore.Signal(list)  # the lines after the first one
    backspace_empty = QtCore.Signal()
    move_up = QtCore.Signal()
    move_down = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWordWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setTabChangesFocus(True)
        # Ctrl+Z is the application's history, not the widget's internal one.
        self.setUndoRedoEnabled(False)
        self.document().setDocumentMargin(2)
        self.textChanged.connect(self.changed)
        self.document().documentLayout().documentSizeChanged.connect(
            lambda _s: self._adjust_height()
        )
        self._adjust_height()

    # -- FormulaEditor API ------------------------------------------------------

    def text(self) -> str:  # noqa: N802 - matches the protocol name
        return self.toPlainText()

    def set_text(self, text: str) -> None:
        if self.toPlainText() != text:
            self.setPlainText(text)
        self.document().setModified(False)

    def focus_end(self) -> None:
        self.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        cursor = self.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        self.setTextCursor(cursor)

    # -- internals ---------------------------------------------------------------

    def _adjust_height(self) -> None:
        doc_h = max(self.document().size().height(), self.fontMetrics().height())
        self.setFixedHeight(int(doc_h) + 6)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt method
        key = event.key()
        if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            self.enter.emit()
            return
        if key == QtCore.Qt.Key.Key_Backspace and self.toPlainText() == "":
            self.backspace_empty.emit()
            return
        if key == QtCore.Qt.Key.Key_Up:
            self.move_up.emit()
            return
        if key == QtCore.Qt.Key.Key_Down:
            self.move_down.emit()
            return
        super().keyPressEvent(event)

    def insertFromMimeData(self, source: QtCore.QMimeData) -> None:  # noqa: N802
        """Paste: a row is one formula, so the first line goes at the
        cursor and each of the others asks for a row of its own."""
        text = source.text()
        if "\n" not in text and "\r" not in text:
            super().insertFromMimeData(source)
            return
        lines = pasted_lines(text)
        if not lines:
            return
        self.textCursor().insertText(lines[0])
        if len(lines) > 1:
            self.lines_pasted.emit(lines[1:])


def make_editor() -> FormulaEditor:
    """Factory used by the panel; phase 13 swaps the implementation here."""
    return _Editor()  # type: ignore[return-value]


class _PillButton(QtWidgets.QToolButton):
    """Color dot: short click and long/right click are different signals."""

    short_clicked = QtCore.Signal()
    long_clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self.setAutoRaise(True)
        self._long_fired = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._fire_long)

    def set_color(self, hexcolor: str, visible: bool) -> None:
        color = hexcolor if visible else "#c8c8c8"
        self.setStyleSheet(
            f"background-color: {color}; border: 1px solid #888; border-radius: 7px;"
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self._fire_long()
            return
        self._long_fired = False
        self._timer.start()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        self._timer.stop()
        if not self._long_fired and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.short_clicked.emit()
        super().mouseReleaseEvent(event)

    def _fire_long(self) -> None:
        if not self._long_fired:
            self._long_fired = True
            self.long_clicked.emit()


class _DragHandle(QtWidgets.QToolButton):
    """Left grip that starts a drag of the whole row."""

    def __init__(self, row: "ExpressionRow") -> None:
        super().__init__(row)
        self._row = row
        self.setText("⋮⋮")
        self.setAutoRaise(True)
        self.setFixedWidth(22)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.setToolTip(strings.ROW_HANDLE)
        self._press_y = 0.0
        self._dragging = False

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._press_y = event.position().y()
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if (
            not self._dragging
            and event.buttons() & QtCore.Qt.MouseButton.LeftButton
            and abs(event.position().y() - self._press_y)
            > QtWidgets.QApplication.startDragDistance()
        ):
            self._dragging = True
            self._row.start_drag()
        super().mouseMoveEvent(event)


class ExpressionRow(QtWidgets.QWidget):
    """Signals re-emitted by the panel with the row id attached."""

    changed = QtCore.Signal(str)
    enter_pressed = QtCore.Signal()
    lines_pasted = QtCore.Signal(list)  # list[str]
    backspace_empty_pressed = QtCore.Signal()
    move_up_pressed = QtCore.Signal()
    move_down_pressed = QtCore.Signal()
    delete_clicked = QtCore.Signal()
    visibility_clicked = QtCore.Signal()
    style_requested = QtCore.Signal()
    style_applied = QtCore.Signal(object)  # LineStyle
    create_slider_clicked = QtCore.Signal(object)  # name or None for all
    drop_requested = QtCore.Signal(int, int, bool)  # source, target, before
    slider_value = QtCore.Signal(float)
    slider_limits = QtCore.Signal()
    slider_play = QtCore.Signal(bool)
    slider_mode = QtCore.Signal(str)
    slider_speed = QtCore.Signal(float)
    slider_drag = QtCore.Signal(bool)  # grabbed / released
    t_range_changed = QtCore.Signal(str, str)  # min, max texts
    uv_range_changed = QtCore.Signal(str, str, str, str)  # u min/max, v min/max
    surface_options_changed = QtCore.Signal(bool, bool)  # mesh, colormap
    label_changed = QtCore.Signal(str)
    point_options_changed = QtCore.Signal(str, bool, bool)  # shape, join, fill
    regression_residuals = QtCore.Signal()  # "show residuals" button

    def __init__(self, row_id: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.row_id = row_id
        self.setAcceptDrops(True)
        self._drag_indicator = ""

        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(2, 3, 2, 3)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(1)

        self._handle = _DragHandle(self)
        self._pill = _PillButton()
        self._pill.setToolTip(strings.ROW_PILL_STYLE)
        self._pill.short_clicked.connect(self.visibility_clicked)
        self._pill.long_clicked.connect(self.style_requested)

        self._editor = make_editor()
        editor = self._editor
        editor.changed.connect(lambda: self.changed.emit(editor.text()))
        editor.enter.connect(self.enter_pressed)
        editor.lines_pasted.connect(self.lines_pasted)
        editor.backspace_empty.connect(self.backspace_empty_pressed)
        editor.move_up.connect(self.move_up_pressed)
        editor.move_down.connect(self.move_down_pressed)

        self._delete = QtWidgets.QToolButton()
        self._delete.setText("✕")
        self._delete.setAutoRaise(True)
        self._delete.setToolTip(strings.ROW_DELETE)
        self._delete.setFixedWidth(22)
        self._delete.clicked.connect(self.delete_clicked)
        self._delete.hide()

        grid.addWidget(self._handle, 0, 0)
        grid.addWidget(self._pill, 0, 1)
        grid.addWidget(self._editor, 0, 2)
        grid.addWidget(self._delete, 0, 3)

        self._info = QtWidgets.QLabel()
        self._info.setWordWrap(True)
        self._info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._info.hide()
        grid.addWidget(self._info, 1, 1, 1, 3)

        self._missing_bar = QtWidgets.QWidget()
        self._missing_layout = QtWidgets.QHBoxLayout(self._missing_bar)
        self._missing_layout.setContentsMargins(0, 0, 0, 0)
        self._missing_layout.setSpacing(4)
        self._missing_bar.hide()
        grid.addWidget(self._missing_bar, 2, 1, 1, 3)

        self._slider = SliderRow()
        self._slider.value_dragged.connect(self.slider_value)
        self._slider.limits_edited.connect(self.slider_limits)
        self._slider.play_toggled.connect(self.slider_play)
        self._slider.mode_changed.connect(self.slider_mode)
        self._slider.speed_changed.connect(self.slider_speed)
        self._slider.drag_started.connect(lambda: self.slider_drag.emit(True))
        self._slider.drag_finished.connect(lambda: self.slider_drag.emit(False))
        self._slider.hide()
        grid.addWidget(self._slider, 3, 1, 1, 3)

        self._options = self._make_options_bar()
        grid.addWidget(self._options, 4, 1, 1, 3)

        self._regression = RegressionView()
        self._regression.residuals_requested.connect(self.regression_residuals)
        self._regression.hide()
        grid.addWidget(self._regression, 5, 1, 1, 3)

        grid.setRowStretch(6, 1)
        grid.setColumnStretch(2, 1)

        self._popup: StylePopup | None = None

    def _make_options_bar(self) -> QtWidgets.QWidget:
        """Parameter interval, label and point options; shown per kind."""
        bar = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._t_caption = QtWidgets.QLabel(strings.ROW_T_RANGE + ":")
        self._t_min = QtWidgets.QLineEdit()
        self._t_min.setPlaceholderText("0")
        self._t_min.setFixedWidth(64)
        self._t_max = QtWidgets.QLineEdit()
        self._t_max.setPlaceholderText("1")
        self._t_max.setFixedWidth(64)
        self._t_min.editingFinished.connect(self._emit_range)
        self._t_max.editingFinished.connect(self._emit_range)
        layout.addWidget(self._t_caption)
        layout.addWidget(self._t_min)
        self._t_dash = QtWidgets.QLabel("…")
        layout.addWidget(self._t_dash)
        layout.addWidget(self._t_max)

        self._uv_widgets: list[QtWidgets.QWidget] = []
        for caption, ph in ((strings.ROW_U_RANGE, "0…1"), (strings.ROW_V_RANGE, "0…1")):
            cap = QtWidgets.QLabel(caption + ":")
            lo = QtWidgets.QLineEdit()
            lo.setPlaceholderText(ph.split("…")[0])
            lo.setFixedWidth(56)
            dash = QtWidgets.QLabel("…")
            hi = QtWidgets.QLineEdit()
            hi.setPlaceholderText(ph.split("…")[1])
            hi.setFixedWidth(56)
            lo.editingFinished.connect(self._emit_uv)
            hi.editingFinished.connect(self._emit_uv)
            for w in (cap, lo, dash, hi):
                layout.addWidget(w)
                self._uv_widgets.append(w)
            if caption == strings.ROW_U_RANGE:
                self._u_min, self._u_max = lo, hi
            else:
                self._v_min, self._v_max = lo, hi

        self._mesh_check = QtWidgets.QCheckBox(strings.SURFACE_MESH)
        self._colormap_check = QtWidgets.QCheckBox(strings.SURFACE_COLORMAP)
        for w in (self._mesh_check, self._colormap_check):
            w.setStyleSheet("QCheckBox { color: #555; }")
            w.stateChanged.connect(self._emit_surface_options)
            layout.addWidget(w)
            self._uv_widgets.append(w)

        self._label_caption = QtWidgets.QLabel(strings.ROW_LABEL + ":")
        self._label_edit = QtWidgets.QLineEdit()
        self._label_edit.setPlaceholderText("${a}")
        self._label_edit.editingFinished.connect(
            lambda: self.label_changed.emit(self._label_edit.text())
        )
        layout.addWidget(self._label_caption)
        layout.addWidget(self._label_edit, 1)

        self._join_check = QtWidgets.QCheckBox(strings.POINT_JOIN)
        self._fill_check = QtWidgets.QCheckBox(strings.POINT_FILL)
        self._shape_combo = QtWidgets.QComboBox()
        for key, label in strings.POINT_SHAPES:
            self._shape_combo.addItem(label, key)
        for widget in (self._join_check, self._fill_check, self._shape_combo):
            widget.setStyleSheet("QCheckBox, QComboBox { color: #555; }")
        self._join_check.stateChanged.connect(self._emit_point_options)
        self._fill_check.stateChanged.connect(self._emit_point_options)
        self._shape_combo.currentIndexChanged.connect(self._emit_point_options)
        layout.addWidget(self._join_check)
        layout.addWidget(self._fill_check)
        layout.addWidget(self._shape_combo)

        bar.hide()
        return bar

    def _emit_range(self) -> None:
        self.t_range_changed.emit(self._t_min.text(), self._t_max.text())

    def _emit_uv(self) -> None:
        self.uv_range_changed.emit(
            self._u_min.text(), self._u_max.text(),
            self._v_min.text(), self._v_max.text(),
        )

    def _emit_surface_options(self) -> None:
        self.surface_options_changed.emit(
            self._mesh_check.isChecked(), self._colormap_check.isChecked()
        )

    def _emit_point_options(self) -> None:
        shape = self._shape_combo.currentData() or "circle"
        self.point_options_changed.emit(
            str(shape), self._join_check.isChecked(), self._fill_check.isChecked()
        )

    # -- public -----------------------------------------------------------------

    @property
    def editor(self) -> FormulaEditor:
        return self._editor  # type: ignore[return-value]

    def editor_text(self) -> str:
        return self._editor.text()

    def set_text(self, text: str) -> None:
        self._editor.set_text(text)

    def set_style(self, style: LineStyle) -> None:
        self._pill.set_color(style.color, style.visible)
        action = strings.ROW_PILL_HIDE if style.visible else strings.ROW_PILL_SHOW
        self._pill.setToolTip(f"{action} — {strings.ROW_PILL_STYLE}")

    def set_info(self, text: str, is_error: bool) -> None:
        if text:
            self._info.setText(text)
            self._info.setStyleSheet(f"color: {'#c0392b' if is_error else '#555'};")
            self._info.setToolTip(text)
            self._info.show()
        else:
            self._info.hide()

    def set_missing(self, names: tuple[str, ...]) -> None:
        while self._missing_layout.count():
            item = self._missing_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if names:
            label = QtWidgets.QLabel(strings.ROW_CREATE_SLIDER + ":")
            self._missing_layout.addWidget(label)
            for name in names:
                button = QtWidgets.QPushButton(name)
                button.clicked.connect(lambda _=False, n=name: self.create_slider_clicked.emit(n))
                self._missing_layout.addWidget(button)
            if len(names) > 1:
                button = QtWidgets.QPushButton(strings.ROW_CREATE_SLIDER_ALL)
                button.clicked.connect(lambda: self.create_slider_clicked.emit(None))
                self._missing_layout.addWidget(button)
            self._missing_layout.addStretch(1)
            self._missing_bar.show()
        else:
            self._missing_bar.hide()

    def set_slider(self, spec: SliderSpec | None, value: float | None = None) -> None:
        if spec is None:
            self._slider.hide()
        else:
            self._slider.set_spec(spec, value)
            self._slider.show()

    def set_options(
        self,
        t_range: tuple[str, str] | None = None,
        label: str | None = None,
        point: tuple[str, bool, bool] | None = None,
        t_hint: tuple[str, str] = ("0", "1"),
        surface: tuple[str, str, str, str, bool, bool] | None = None,
    ) -> None:
        """Show the parameter interval (parametric/polar), the label editor
        (points), the point options or the u/v interval with the surface
        checkboxes (3D rows); ``None`` hides each group.  ``t_hint`` is the
        placeholder pair shown when the limits are empty."""
        widgets = [
            (
                t_range is not None,
                [self._t_caption, self._t_min, self._t_dash, self._t_max],
            ),
            (label is not None, [self._label_caption, self._label_edit]),
            (
                point is not None,
                [self._join_check, self._fill_check, self._shape_combo],
            ),
            (surface is not None, self._uv_widgets),
        ]
        any_visible = False
        for visible, group in widgets:
            for w in group:
                w.setVisible(visible)
            any_visible = any_visible or visible
        if t_range is not None:
            for w, text, hint in (
                (self._t_min, t_range[0], t_hint[0]),
                (self._t_max, t_range[1], t_hint[1]),
            ):
                w.setPlaceholderText(hint)
                w.blockSignals(True)
                if w.text() != text:
                    w.setText(text)
                w.blockSignals(False)
        if label is not None:
            self._label_edit.blockSignals(True)
            if self._label_edit.text() != label:
                self._label_edit.setText(label)
            self._label_edit.blockSignals(False)
        if point is not None:
            shape, join, fill = point
            self._shape_combo.blockSignals(True)
            index = self._shape_combo.findData(shape)
            self._shape_combo.setCurrentIndex(max(index, 0))
            self._shape_combo.blockSignals(False)
            for check, checked in ((self._join_check, join), (self._fill_check, fill)):
                check.blockSignals(True)
                check.setChecked(checked)
                check.blockSignals(False)
        if surface is not None:
            edits = (self._u_min, self._u_max, self._v_min, self._v_max)
            for w, text in zip(edits, surface[:4], strict=True):
                w.blockSignals(True)
                if w.text() != text:
                    w.setText(text)
                w.blockSignals(False)
            for check, checked in (
                (self._mesh_check, surface[4]), (self._colormap_check, surface[5])
            ):
                check.blockSignals(True)
                check.setChecked(checked)
                check.blockSignals(False)
        self._options.setVisible(any_visible)

    def set_regression(self, text: str, is_error: bool, show_button: bool) -> None:
        self._regression.set_result(text, is_error, show_button)

    def slider_row(self) -> SliderRow:
        return self._slider

    def start_drag(self) -> None:
        drag = QtGui.QDrag(self)
        mime = QtCore.QMimeData()
        mime.setData(DRAG_MIME, str(self.row_id).encode("ascii"))
        mime.setText(str(self.row_id))
        drag.setMimeData(mime)
        pixmap = self.grab()
        drag.setPixmap(pixmap)
        drag.exec(QtCore.Qt.DropAction.MoveAction)

    # -- drop indicator -----------------------------------------------------------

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
        source = _drag_source_id(event.mimeData())
        if source is None or source == self.row_id:
            return
        before = self._drop_above(event)
        self.drop_requested.emit(source, self.row_id, before)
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
        self.setStyleSheet(f"ExpressionRow {{ {border} }}")

    # -- hover: delete button --------------------------------------------------------

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:  # noqa: N802
        self._delete.show()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        self._delete.hide()
        super().leaveEvent(event)

    # -- style popup ------------------------------------------------------------------

    def open_style_popup(self, style: LineStyle) -> None:
        if self._popup is not None:
            self._popup.deleteLater()
        self._popup = StylePopup(self, style)
        self._popup.applied.connect(self.style_applied)
        self._popup.show_at(
            self._pill.mapToGlobal(QtCore.QPoint(0, self._pill.height()))
        )


def _drag_source_id(mime: QtCore.QMimeData) -> int | None:
    if not mime.hasFormat(DRAG_MIME):
        return None
    try:
        return int(bytes(mime.data(DRAG_MIME)).decode("ascii"))
    except ValueError:
        return None
