"""Main window: collapsible empty panel on the left, 2D canvas on the right."""

from __future__ import annotations

# PySide6 must be imported before rendercanvas.qt (imported via canvas2d).
from PySide6 import QtCore, QtWidgets

from . import strings
from .canvas2d import Canvas2D

_PANEL_WIDTH = 360
_TOGGLE_WIDTH = 22


class MainWindow(QtWidgets.QMainWindow):
    """Top level window of the application."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(strings.APP_TITLE)
        self.resize(1100, 680)

        self.canvas = Canvas2D(self)
        self._panel = QtWidgets.QWidget()
        self._panel.setMinimumWidth(0)

        self._toggle = QtWidgets.QToolButton()
        self._toggle.setFixedWidth(_TOGGLE_WIDTH)
        self._toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._toggle.setText("❯")
        self._toggle.setToolTip(strings.PANEL_TOGGLE_HIDE)
        self._toggle.clicked.connect(self._toggle_panel)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(self._panel)
        splitter.addWidget(self._toggle)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([_PANEL_WIDTH, _TOGGLE_WIDTH, 1100 - _PANEL_WIDTH - _TOGGLE_WIDTH])

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(splitter)
        self.setCentralWidget(central)

        self._make_menus()

    def _make_menus(self) -> None:
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu(strings.MENU_FILE)
        exit_action = file_menu.addAction(strings.MENU_EXIT)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(QtWidgets.QApplication.quit)

        view_menu = menu_bar.addMenu(strings.MENU_VIEW)
        reset_action = view_menu.addAction(strings.MENU_RESET_VIEW)
        reset_action.triggered.connect(self.canvas.reset_view)

    def _toggle_panel(self) -> None:
        visible = not self._panel.isVisible()
        self._panel.setVisible(visible)
        self._toggle.setText("❯" if visible else "❮")
        self._toggle.setToolTip(
            strings.PANEL_TOGGLE_HIDE if visible else strings.PANEL_TOGGLE_SHOW
        )
