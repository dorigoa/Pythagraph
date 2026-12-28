"""Summary row shown under a regression line (phase 7).

Plain label with the fitted parameters plus R² or RMSE, and one button
that creates the residuals list ``e_1``.  The controller owns the text.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from . import strings


class RegressionView(QtWidgets.QWidget):
    """One line of fit results with the "show residuals" button."""

    residuals_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._label = QtWidgets.QLabel()
        self._label.setWordWrap(True)
        self._label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self._label, 1)
        self._button = QtWidgets.QPushButton(strings.REG_RESIDUALS_BUTTON)
        self._button.clicked.connect(self.residuals_requested)
        layout.addWidget(self._button)
        layout.addStretch(0)
        self.hide()

    def set_result(self, text: str, is_error: bool, show_button: bool) -> None:
        if not text:
            self.hide()
            return
        self._label.setText(text)
        self._label.setStyleSheet(f"color: {'#c0392b' if is_error else '#555'};")
        self._label.setToolTip(text)
        self._button.setVisible(show_button)
        self.show()
