"""Main window: expression panel on the left, 2D canvas on the right."""

from __future__ import annotations

# PySide6 must be imported before rendercanvas.qt (imported via canvas2d).
from PySide6 import QtCore, QtWidgets

from ..core.document import Document
from ..core.workspace import Workspace
from . import strings
from .canvas2d import Canvas2D
from .controller import Controller
from .expression_panel import ExpressionPanel

_PANEL_WIDTH = 360
_TOGGLE_WIDTH = 22


class MainWindow(QtWidgets.QMainWindow):
    """Top level window of the application."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(strings.APP_TITLE)
        self.resize(1100, 680)

        expanding = QtWidgets.QSizePolicy.Policy.Expanding

        self.canvas = Canvas2D(self)
        self.canvas.setSizePolicy(expanding, expanding)

        self.document = Document()
        self.panel = ExpressionPanel(document=self.document)

        self._panel_container = QtWidgets.QWidget()
        container_layout = QtWidgets.QVBoxLayout(self._panel_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        container_layout.addWidget(self.panel)
        self._panel_container.setMinimumWidth(0)
        self._panel_container.setSizePolicy(expanding, expanding)

        # A plain fixed-width column: the vertical policy must stay Ignored,
        # otherwise this button dictates the height of the whole splitter.
        self._toggle = QtWidgets.QToolButton()
        self._toggle.setFixedWidth(_TOGGLE_WIDTH)
        self._toggle.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Ignored
        )
        self._toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._toggle.setText("❯")
        self._toggle.setToolTip(strings.PANEL_TOGGLE_HIDE)
        self._toggle.clicked.connect(self._toggle_panel)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self._splitter.setSizePolicy(expanding, expanding)
        self._splitter.addWidget(self._panel_container)
        self._splitter.addWidget(self._toggle)
        self._splitter.addWidget(self.canvas)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setStretchFactor(2, 1)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._splitter, 1)
        self.setCentralWidget(central)

        self.controller = Controller(
            self.document, Workspace(), self.panel, self.canvas, self
        )

        self._sizes_applied = False
        self._make_menus()
        self.controller.start()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt method
        super().showEvent(event)
        if not self._sizes_applied:
            self._sizes_applied = True
            # The panel opens at startup, 360 px wide: apply the split once
            # the window has a real size, so Qt does not scale it away.
            total = self._splitter.width()
            canvas_width = max(total - _PANEL_WIDTH - _TOGGLE_WIDTH, 200)
            self._splitter.setSizes([_PANEL_WIDTH, _TOGGLE_WIDTH, canvas_width])

    def _make_menus(self) -> None:
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu(strings.MENU_FILE)
        csv_action = file_menu.addAction(strings.MENU_IMPORT_CSV)
        csv_action.triggered.connect(self._import_csv)
        file_menu.addSeparator()
        exit_action = file_menu.addAction(strings.MENU_EXIT)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(QtWidgets.QApplication.quit)

        table_menu = menu_bar.addMenu(strings.MENU_TABLE)
        new_table_action = table_menu.addAction(strings.MENU_NEW_TABLE)
        new_table_action.setShortcut("Ctrl+T")
        new_table_action.triggered.connect(self.controller.new_table)

        data_menu = menu_bar.addMenu(strings.MENU_DATA)
        random_action = data_menu.addAction(strings.MENU_NEW_RANDOM)
        random_action.setShortcut("Ctrl+Shift+R")
        random_action.triggered.connect(self.controller.randomize_numbers)

        view_menu = menu_bar.addMenu(strings.MENU_VIEW)
        reset_action = view_menu.addAction(strings.MENU_RESET_VIEW)
        reset_action.triggered.connect(self.canvas.reset_view)

    def _import_csv(self) -> None:
        title = strings.MENU_IMPORT_CSV.replace("&", "")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, "", strings.TABLE_IMPORT_FILTER
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
                text = handle.read()
        except OSError:
            return
        self.controller.import_csv(text)

    def _toggle_panel(self) -> None:
        visible = not self._panel_container.isVisible()
        self._panel_container.setVisible(visible)
        self._toggle.setText("❯" if visible else "❮")
        self._toggle.setToolTip(
            strings.PANEL_TOGGLE_HIDE if visible else strings.PANEL_TOGGLE_SHOW
        )
