"""Slider under a NUMBER_DEF line: limits, step, playback controls.

The arithmetic (track, step rounding, decimals) lives in
:mod:`core.slider_math`, shared with the visual panel (phase 13c)."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ..core import slider_math
from ..core.document import SliderSpec
from . import strings


class SliderRow(QtWidgets.QWidget):
    """Controls of one slider; the value itself lives in the line text."""

    value_dragged = QtCore.Signal(float)
    #: The limits were edited: they are already in the ``SliderSpec``.
    limits_edited = QtCore.Signal()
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
        self._decimals = slider_math.suggest_decimals(
            slider_math.travel(spec), spec.step
        )
        self._programmatic = True
        self._min_edit.setText(slider_math.fmt(spec.min, self._decimals))
        self._max_edit.setText(slider_math.fmt(spec.max, self._decimals))
        self._step_edit.setText(
            "" if spec.step is None else slider_math.fmt(spec.step, self._decimals)
        )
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

    def follow_value(self, value: float) -> None:
        """Playback: the handle follows, unless the user is holding it."""
        if not self._slider.isSliderDown():
            self.set_value(value)

    def set_playing(self, playing: bool) -> None:
        self._spec.playing = playing
        self._play_button.setText("⏸" if playing else "▶")
        self._play_button.setToolTip(strings.SLIDER_PAUSE if playing else strings.SLIDER_PLAY)

    def format_value(self, value: float) -> str:
        return slider_math.fmt(value, self._decimals)

    # -- internals ------------------------------------------------------------

    def _divisions(self) -> int:
        return slider_math.divisions(self._spec)

    def _value_to_pos(self, value: float) -> int:
        return slider_math.value_to_pos(value, self._spec, self._slider.maximum())

    def _pos_to_value(self, pos: int) -> float:
        return slider_math.pos_to_value(pos, self._spec, self._slider.maximum())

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
        if edit is self._step_edit:
            field = "step"
        elif edit is self._min_edit:
            field = "min"
        else:
            field = "max"
        accepted, echo = slider_math.edit_limits(
            self._spec, field, edit.text(), self._decimals
        )
        edit.setText(echo)
        if field == "step" and not accepted:
            return  # a wrong step changes nothing, not even the limits
        self._decimals = slider_math.suggest_decimals(
            slider_math.travel(self._spec), self._spec.step
        )
        self.limits_edited.emit()
