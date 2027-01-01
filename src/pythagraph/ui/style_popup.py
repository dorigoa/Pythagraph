"""Style popup for a row: palette, width, opacity, dash.

The 8-color palette is the Okabe-Ito color-blind-safe scheme with the
yellow darkened so it stays readable on the white canvas; new rows take
the colors in order.
"""

from __future__ import annotations

import dataclasses

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.document import LineStyle
from . import strings

PALETTE = [
    "#D55E00",  # vermillion
    "#0072B2",  # blue
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#9B8700",  # dark yellow
    "#404040",  # near black
]

_DASHES = [
    ("solid", strings.STYLE_DASH_SOLID),
    ("dashed", strings.STYLE_DASH_DASHED),
    ("dotted", strings.STYLE_DASH_DOTTED),
]


def parse_hex(color: str) -> tuple[float, float, float]:
    """``#rrggbb`` to 0..1 floats; anything wrong falls back to blue."""
    try:
        r = int(color[1:3], 16) / 255.0
        g = int(color[3:5], 16) / 255.0
        b = int(color[5:7], 16) / 255.0
        return r, g, b
    except (ValueError, IndexError):
        return 0.0, 0.45, 0.7


class StylePopup(QtWidgets.QWidget):
    """Frameless popup: pick a style, every change is emitted immediately."""

    applied = QtCore.Signal(object)  # LineStyle

    def __init__(self, parent: QtWidgets.QWidget, style: LineStyle) -> None:
        super().__init__(
            parent,
            QtCore.Qt.WindowType.Popup | QtCore.Qt.WindowType.FramelessWindowHint,
        )
        self.setWindowTitle(strings.STYLE_TITLE)
        self._style = LineStyle(
            color=style.color,
            width=style.width,
            opacity=style.opacity,
            dash=style.dash,
            visible=style.visible,
        )

        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.addWidget(QtWidgets.QLabel(strings.STYLE_COLOR), 0, 0, 1, 2)

        buttons: list[QtWidgets.QPushButton] = []
        for i, hexcolor in enumerate(PALETTE):
            button = QtWidgets.QPushButton()
            button.setCheckable(True)
            button.setFixedSize(26, 18)
            button.setStyleSheet(
                f"background-color: {hexcolor}; border: 1px solid #555;"
            )
            button.setChecked(hexcolor.lower() == self._style.color.lower())
            button.clicked.connect(lambda _=False, c=hexcolor: self._pick_color(c))
            grid.addWidget(button, 1 + i // 4, i % 4)
            buttons.append(button)
        self._swatches = buttons
        row = 3

        grid.addWidget(QtWidgets.QLabel(strings.STYLE_WIDTH), row, 0)
        self._width = QtWidgets.QDoubleSpinBox()
        self._width.setRange(0.5, 20.0)
        self._width.setSingleStep(0.5)
        self._width.setDecimals(1)
        self._width.setValue(self._style.width)
        self._width.valueChanged.connect(self._emit)
        grid.addWidget(self._width, row, 1)
        row += 1

        grid.addWidget(QtWidgets.QLabel(strings.STYLE_OPACITY), row, 0)
        self._opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._opacity.setRange(5, 100)
        self._opacity.setValue(int(round(self._style.opacity * 100)))
        self._opacity.valueChanged.connect(self._emit)
        grid.addWidget(self._opacity, row, 1)
        row += 1

        grid.addWidget(QtWidgets.QLabel(strings.STYLE_DASH), row, 0)
        self._dash = QtWidgets.QComboBox()
        for value, name in _DASHES:
            self._dash.addItem(name, value)
        index = self._dash.findData(self._style.dash)
        self._dash.setCurrentIndex(max(index, 0))
        self._dash.currentIndexChanged.connect(self._emit)
        grid.addWidget(self._dash, row, 1)

    def show_at(self, pos: QtCore.QPoint) -> None:
        """Open with the top left corner at ``pos``, kept inside the screen."""
        self.adjustSize()
        screen = QtGui.QGuiApplication.screenAt(pos) or self.screen()
        area = screen.availableGeometry()
        x = max(area.left(), min(pos.x(), area.right() - self.width()))
        y = max(area.top(), min(pos.y(), area.bottom() - self.height()))
        self.move(x, y)
        self.show()

    def _pick_color(self, hexcolor: str) -> None:
        self._style.color = hexcolor
        for button, candidate in zip(self._swatches, PALETTE):
            button.setChecked(candidate == hexcolor)
        self._emit()

    def _emit(self) -> None:
        self._style.width = float(self._width.value())
        self._style.opacity = self._opacity.value() / 100.0
        dash = self._dash.currentData()
        if dash:
            self._style.dash = str(dash)
        # A copy: the document keeps it, and undo needs the old one intact.
        self.applied.emit(dataclasses.replace(self._style))
