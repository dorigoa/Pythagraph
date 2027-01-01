"""Slider under a NUMBER_DEF line: limits, step, playback controls."""

from __future__ import annotations

import math

from PySide6 import QtCore, QtWidgets

from ..core.document import SliderSpec
from . import strings


def suggest_decimals(run: float, step: float | None) -> int:
    """Digits meaningful for the slider travel."""
    unit = step if step and step > 0.0 else run / 1000.0
    if unit <= 0.0 or not math.isfinite(unit):
        return 4
    return max(0, min(10, int(math.ceil(-math.log10(unit)))))


class SliderRow(QtWidgets.QWidget):
    """Controls of one slider; the value itself lives in the line text."""

    value_dragged = QtCore.Signal(float)
    #: The limits were edited; carries the value left on the handle, so
    #: the controller never reads it back from the widget (phase 13b).
    limits_edited = QtCore.Signal(float)
    play_toggled = QtCore.Signal(bool)
    mode_changed = QtCore.Signal(str)
    speed_changed = QtCore.Signal(float)
    drag_started = QtCore.Signal()  # handle grabbed (one undo step per drag)
    drag_finished = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec = SliderSpec()
        self._decimals = 3
        self._programmatic = False

        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)

        def line_edit(placeholder: str) -> QtWidgets.QLineEdit:
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.setFixedWidth(56)
            return edit

        self._min_edit = line_edit(strings.SLIDER_MIN)
        self._max_edit = line_edit(strings.SLIDER_MAX)
        self._step_edit = line_edit(strings.SLIDER_STEP)
        for edit in (self._min_edit, self._max_edit, self._step_edit):
            edit.editingFinished.connect(self._on_limits_edited)
            top.addWidget(edit)

        self._play_button = QtWidgets.QToolButton()
        self._play_button.setText("▶")
        self._play_button.setToolTip(strings.SLIDER_PLAY)
        self._play_button.clicked.connect(self._on_play_clicked)
        top.addWidget(self._play_button)

        self._mode_combo = QtWidgets.QComboBox()
        for name, data in (
            (strings.MODE_BOUNCE, "bounce"),
            (strings.MODE_LOOP, "loop"),
            (strings.MODE_ONCE, "once"),
        ):
            self._mode_combo.addItem(name, data)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top.addWidget(self._mode_combo)

        self._speed_spin = QtWidgets.QDoubleSpinBox()
        self._speed_spin.setRange(0.1, 20.0)
        self._speed_spin.setSingleStep(0.1)
        self._speed_spin.setDecimals(1)
        self._speed_spin.setValue(1.0)
        self._speed_spin.setToolTip(strings.SLIDER_SPEED)
        self._speed_spin.valueChanged.connect(self.speed_changed)
        top.addWidget(self._speed_spin)
        top.addStretch(1)

        self._slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._slider.setRange(0, 1000)
        self._slider.sliderMoved.connect(self._on_moved)
        self._slider.sliderPressed.connect(self.drag_started)
        self._slider.sliderReleased.connect(self.drag_finished)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(top)
        layout.addWidget(self._slider)

    # -- public ---------------------------------------------------------------

    def set_spec(self, spec: SliderSpec, value: float | None = None) -> None:
        """Push the model into the widgets (no signals emitted)."""
        self._spec = spec
        self._decimals = suggest_decimals(self._travel(), spec.step)
        self._programmatic = True
        self._min_edit.setText(_fmt(spec.min, self._decimals))
        self._max_edit.setText(_fmt(spec.max, self._decimals))
        self._step_edit.setText("" if spec.step is None else _fmt(spec.step, self._decimals))
        self._set_mode_index(spec.mode)
        self._speed_spin.setValue(spec.speed)
        if value is not None:
            self.set_value(value)
        else:
            self._slider.setRange(0, max(self._divisions(), 1))
        self._programmatic = False

    def set_value(self, value: float) -> None:
        """Move the handle to ``value`` (programmatic, no signal)."""
        self._slider.setRange(0, max(self._divisions(), 1))
        self._programmatic = True
        self._slider.setValue(self._value_to_pos(value))
        self._programmatic = False

    def set_playing(self, playing: bool) -> None:
        self._spec.playing = playing
        self._play_button.setText("⏸" if playing else "▶")
        self._play_button.setToolTip(strings.SLIDER_PAUSE if playing else strings.SLIDER_PLAY)

    def format_value(self, value: float) -> str:
        return _fmt(value, self._decimals)

    # -- internals ------------------------------------------------------------

    def _travel(self) -> float:
        return max(self._spec.max - self._spec.min, 1e-12)

    def _divisions(self) -> int:
        if self._spec.step and self._spec.step > 0.0:
            return max(1, min(100000, int(round(self._travel() / self._spec.step))))
        return 1000

    def _value_to_pos(self, value: float) -> int:
        frac = (value - self._spec.min) / self._travel()
        return int(round(min(max(frac, 0.0), 1.0) * self._slider.maximum()))

    def _pos_to_value(self, pos: int) -> float:
        maximum = max(self._slider.maximum(), 1)
        return self._spec.min + pos / maximum * self._travel()

    def _on_moved(self, pos: int) -> None:
        if not self._programmatic:
            self.value_dragged.emit(self._pos_to_value(pos))

    def _on_play_clicked(self) -> None:
        playing = not self._spec.playing
        self.set_playing(playing)
        self.play_toggled.emit(playing)

    def _on_mode_changed(self) -> None:
        data = self._mode_combo.currentData()
        self._spec.mode = str(data)
        self._programmatic = True
        self._mode_combo.setCurrentIndex(self._mode_index(str(data)))
        self._programmatic = False
        self.mode_changed.emit(str(data))

    def _set_mode_index(self, mode: str) -> None:
        self._mode_combo.setCurrentIndex(self._mode_index(mode))

    def _mode_index(self, mode: str) -> int:
        for i in range(self._mode_combo.count()):
            if self._mode_combo.itemData(i) == mode:
                return i
        return 0

    def _on_limits_edited(self) -> None:
        edit = self.sender()
        assert isinstance(edit, QtWidgets.QLineEdit)
        value, ok = _parse(edit.text())
        if edit is self._step_edit:
            if edit.text().strip() == "":
                self._spec.step = None
            elif ok and value > 0.0:
                self._spec.step = value
            else:
                self._step_edit.setText("" if self._spec.step is None else _fmt(self._spec.step, self._decimals))
                return
        elif ok and edit is self._min_edit:
            if value < self._spec.max:
                self._spec.min = value
            self._min_edit.setText(_fmt(self._spec.min, self._decimals))
        elif ok and edit is self._max_edit:
            if value > self._spec.min:
                self._spec.max = value
            self._max_edit.setText(_fmt(self._spec.max, self._decimals))
        else:
            edit.setText(_fmt(self._spec.max if edit is self._max_edit else self._spec.min, self._decimals))
        self._decimals = suggest_decimals(self._travel(), self._spec.step)
        self.limits_edited.emit(self._pos_to_value(self._slider.value()))


def _fmt(value: float, decimals: int) -> str:
    if abs(value) >= 1e6 or (value != 0.0 and abs(value) < 1e-6):
        return f"{value:.4g}"
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".") or "0"


def _parse(text: str) -> tuple[float, bool]:
    try:
        return float(text.replace(",", ".")), True
    except ValueError:
        return 0.0, False
