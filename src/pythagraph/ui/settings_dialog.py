"""Graph settings dialog: everything stored in ``GraphSettings``."""

from __future__ import annotations

import copy

from PySide6 import QtWidgets

from ..core.document import GraphSettings
from . import strings


class SettingsDialog(QtWidgets.QDialog):
    """Edits a copy of the document settings; ``settings()`` after accept."""

    def __init__(self, settings: GraphSettings,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(strings.SETTINGS_TITLE)
        self._source = copy.deepcopy(settings)
        self._build()
        self.resize(420, 560)

    # -- construction ----------------------------------------------------------

    def _build(self) -> None:
        s = self._source
        root = QtWidgets.QVBoxLayout(self)

        appearance = QtWidgets.QGroupBox("Aspetto")
        form = QtWidgets.QFormLayout(appearance)
        self.show_grid = QtWidgets.QCheckBox(strings.SET_SHOW_GRID)
        self.show_numbers = QtWidgets.QCheckBox(strings.SET_SHOW_NUMBERS)
        self.show_axes = QtWidgets.QCheckBox(strings.SET_SHOW_AXES)
        self.show_arrows = QtWidgets.QCheckBox(strings.SET_SHOW_ARROWS)
        self.show_grid.setChecked(s.show_grid)
        self.show_numbers.setChecked(s.show_numbers)
        self.show_axes.setChecked(s.show_axes)
        self.show_arrows.setChecked(s.show_arrows)
        self.x_label = QtWidgets.QLineEdit(s.x_label)
        self.y_label = QtWidgets.QLineEdit(s.y_label)
        self.x_label.setPlaceholderText("x")
        self.y_label.setPlaceholderText("y")
        self.text_scale = self._spin(s.text_scale, 0.5, 2.5)
        self.width_scale = self._spin(s.width_scale, 0.5, 3.0)
        for box in (self.show_grid, self.show_numbers, self.show_axes,
                    self.show_arrows):
            form.addRow(box)
        form.addRow(strings.SET_X_LABEL, self.x_label)
        form.addRow(strings.SET_Y_LABEL, self.y_label)
        form.addRow(strings.SET_TEXT_SCALE, self.text_scale)
        form.addRow(strings.SET_WIDTH_SCALE, self.width_scale)
        root.addWidget(appearance)

        axes = QtWidgets.QGroupBox("Assi")
        info = QtWidgets.QVBoxLayout(axes)
        self.log_x = QtWidgets.QCheckBox(strings.SET_LOG_X)
        self.log_y = QtWidgets.QCheckBox(strings.SET_LOG_Y)
        self.same_scale = QtWidgets.QCheckBox(strings.SET_SAME_SCALE)
        self.lock_view = QtWidgets.QCheckBox(strings.SET_LOCK_VIEW)
        self.log_x.setChecked(s.log_x)
        self.log_y.setChecked(s.log_y)
        self.same_scale.setChecked(s.same_scale)
        self.lock_view.setChecked(s.lock_view)
        info.addWidget(self.log_x)
        info.addWidget(self.log_y)
        info.addWidget(self.same_scale)
        info.addWidget(self.lock_view)
        limits = QtWidgets.QGroupBox(strings.SET_LIMITS_GROUP)
        grid = QtWidgets.QGridLayout(limits)
        self.x_min = QtWidgets.QLineEdit(s.x_min)
        self.x_max = QtWidgets.QLineEdit(s.x_max)
        self.y_min = QtWidgets.QLineEdit(s.y_min)
        self.y_max = QtWidgets.QLineEdit(s.y_max)
        grid.addWidget(QtWidgets.QLabel(strings.SET_X_MIN), 0, 0)
        grid.addWidget(self.x_min, 0, 1)
        grid.addWidget(QtWidgets.QLabel(strings.SET_X_MAX), 0, 2)
        grid.addWidget(self.x_max, 0, 3)
        grid.addWidget(QtWidgets.QLabel(strings.SET_Y_MIN), 1, 0)
        grid.addWidget(self.y_min, 1, 1)
        grid.addWidget(QtWidgets.QLabel(strings.SET_Y_MAX), 1, 2)
        grid.addWidget(self.y_max, 1, 3)
        info.addWidget(limits)
        steps = QtWidgets.QGroupBox(strings.SET_STEP_GROUP)
        sform = QtWidgets.QFormLayout(steps)
        self.step_x = QtWidgets.QLineEdit(s.step_x)
        self.step_y = QtWidgets.QLineEdit(s.step_y)
        self.step_x.setPlaceholderText("pi/2")
        self.step_y.setPlaceholderText("0.5")
        sform.addRow(strings.SET_STEP_X, self.step_x)
        sform.addRow(strings.SET_STEP_Y, self.step_y)
        info.addWidget(steps)
        root.addWidget(axes)

        polar = QtWidgets.QGroupBox("Polare e angoli")
        pform = QtWidgets.QFormLayout(polar)
        self.polar = QtWidgets.QCheckBox(strings.SET_POLAR)
        self.polar_deg = QtWidgets.QCheckBox(strings.SET_POLAR_DEG)
        self.polar.setChecked(s.polar)
        self.polar_deg.setChecked(s.polar_deg)
        pform.addRow(self.polar)
        pform.addRow(self.polar_deg)
        unit_row = QtWidgets.QHBoxLayout()
        self.unit_rad = QtWidgets.QRadioButton(strings.SET_ANGLE_RAD)
        self.unit_deg = QtWidgets.QRadioButton(strings.SET_ANGLE_DEG)
        (self.unit_deg if s.angle_unit == "deg" else self.unit_rad).setChecked(
            True
        )
        unit_row.addWidget(self.unit_rad)
        unit_row.addWidget(self.unit_deg)
        pform.addRow(strings.SET_ANGLE_UNIT, unit_row)
        root.addWidget(polar)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText(
            strings.SET_OK
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    @staticmethod
    def _spin(value: float, lo: float, hi: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(0.1)
        spin.setDecimals(2)
        spin.setValue(min(max(value, lo), hi))
        return spin

    # -- result ------------------------------------------------------------------

    def settings(self) -> GraphSettings:
        out = copy.deepcopy(self._source)
        out.show_grid = self.show_grid.isChecked()
        out.show_numbers = self.show_numbers.isChecked()
        out.show_axes = self.show_axes.isChecked()
        out.show_arrows = self.show_arrows.isChecked()
        out.x_label = self.x_label.text().strip()
        out.y_label = self.y_label.text().strip()
        out.x_min = self.x_min.text().strip()
        out.x_max = self.x_max.text().strip()
        out.y_min = self.y_min.text().strip()
        out.y_max = self.y_max.text().strip()
        out.same_scale = self.same_scale.isChecked()
        out.lock_view = self.lock_view.isChecked()
        out.step_x = self.step_x.text().strip()
        out.step_y = self.step_y.text().strip()
        out.log_x = self.log_x.isChecked()
        out.log_y = self.log_y.isChecked()
        out.polar = self.polar.isChecked()
        out.polar_deg = self.polar_deg.isChecked()
        out.angle_unit = "deg" if self.unit_deg.isChecked() else "rad"
        out.text_scale = self.text_scale.value()
        out.width_scale = self.width_scale.value()
        return out
