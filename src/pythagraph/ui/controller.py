"""Glues document, workspace, sampling and canvas together.

The panel edits the ``Document``; the document feeds the ``Workspace``;
lines classified as curves are sampled uniformly and handed to the canvas
as ``CurveSpec`` batches.  Typing refreshes 60 ms after the last key,
slider drags refresh at most once per frame, pan and zoom resample every
visible curve.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6 import QtCore

from ..core.ast import Equation, Name
from ..core.classify import LineKind
from ..core.document import Document, ExpressionItem, LineStyle, SliderSpec
from ..core.errors import MathError
from ..core.values import (
    KIND_COLOR,
    KIND_FUNCTION,
    KIND_NUMBER,
    KIND_POINT,
    Value,
    expect_number,
)
from ..core.workspace import LineInfo, Workspace
from ..render.lines2d import CurveSpec
from ..sampling.explicit import MARGIN_PX, SAMPLES_PER_PX, sample_uniform_x, sample_uniform_y
from . import strings
from .canvas2d import Canvas2D
from .expression_panel import ExpressionPanel
from .style_popup import PALETTE, parse_hex

DEBOUNCE_MS = 60
PLAY_INTERVAL_MS = 16
PLAY_RUN_SECONDS = 3.0  # a speed-1 slider takes min -> max in 3 s

DRAWABLE = {LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X, LineKind.FUNCTION_DEF}


class Controller(QtCore.QObject):
    """Owns the application state below the window."""

    def __init__(
        self,
        document: Document,
        workspace: Workspace,
        panel: ExpressionPanel,
        canvas: Canvas2D,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.doc = document
        self.ws = workspace
        self.panel = panel
        self.canvas = canvas

        self._specs: dict[int, CurveSpec] = {}
        self._color_index = 0
        self._play_dirs: dict[int, int] = {}
        self._play_last = 0.0

        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._sync_workspace)

        self._draw_timer = QtCore.QTimer(self)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.timeout.connect(self._emit_curves)

        self._play_timer = QtCore.QTimer(self)
        self._play_timer.setInterval(PLAY_INTERVAL_MS)
        self._play_timer.timeout.connect(self._play_tick)

        self._wire()

    # -- wiring -----------------------------------------------------------------

    def _wire(self) -> None:
        p = self.panel
        p.text_changed.connect(self._on_text)
        p.line_enter.connect(self._on_enter)
        p.line_backspace_empty.connect(self._on_delete)
        p.line_delete.connect(self._on_delete)
        p.visibility_toggled.connect(self._on_visibility)
        p.style_requested.connect(self._on_style_requested)
        p.style_applied.connect(self._on_style_applied)
        p.create_slider.connect(self._on_create_slider)
        p.order_changed.connect(self._on_order_changed)
        p.slider_value.connect(self._on_slider_value)
        p.slider_limits.connect(self._on_slider_limits)
        p.slider_play.connect(self._on_slider_play)
        p.slider_mode.connect(self._on_slider_mode)
        p.slider_speed.connect(self._on_slider_speed)
        self.canvas.view_changed.connect(self._on_view_changed)

    def start(self) -> None:
        """Push the initial document into the workspace and draw."""
        if not self.doc.items:
            self._new_item()
        self.panel.sync_rows(self.doc.items)
        self._sync_workspace()
        self.panel.focus_row(self.doc.items[-1].id)

    # -- document editing ---------------------------------------------------------

    def _new_item(self, index: int | None = None, text: str = "") -> ExpressionItem:
        item = self.doc.add_expression(index=index, text=text)
        item.style.color = PALETTE[self._color_index % len(PALETTE)]
        self._color_index += 1
        return item

    def _on_text(self, id: int, text: str) -> None:
        item = self.doc.item(id)
        if item is not None:
            item.text = text
        self._sync_timer.start(DEBOUNCE_MS)

    def _sync_workspace(self) -> None:
        self._sync_timer.stop()
        for item in self.doc.items:
            self.ws.set_line(item.id, item.text)
        changed = self.ws.update()
        self._after_update(changed)

    def _after_update(self, changed: set[int]) -> None:
        self._ensure_sliders()
        for id in changed:
            self._refresh_row(id)
        self._resample(changed)
        self._schedule_curves()

    def _on_enter(self, id: int) -> None:
        self._sync_workspace()
        index = self.doc.index(id)
        item = self._new_item(index=index + 1)
        self._ensure_trailing_blank()
        for line in self.doc.items:
            self.ws.set_line(line.id, line.text)
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed)
        self.panel.focus_row(item.id)

    def _on_delete(self, id: int) -> None:
        if len(self.doc.items) <= 1:
            item = self.doc.items[0] if self.doc.items else None
            if item is None or item.text != "":
                self._clear_line(id)
            return
        index = self.doc.index(id)
        self.doc.remove(id)
        self.ws.remove_line(id)
        self._ensure_trailing_blank()
        for item in self.doc.items:
            self.ws.set_line(item.id, item.text)
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed)
        if self.doc.items:
            self.panel.focus_row(self.doc.items[max(index - 1, 0)].id)

    def _clear_line(self, id: int) -> None:
        item = self.doc.item(id)
        if item is not None and item.text != "":
            item.text = ""
            self._sync_workspace()
            self.panel.set_text(id, "")

    def _ensure_trailing_blank(self) -> None:
        if not self.doc.items or self.doc.items[-1].text != "":
            self._new_item()

    def _on_order_changed(self, ids: list[int]) -> None:
        by_id = {item.id: item for item in self.doc.items}
        self.doc.items = [by_id[i] for i in ids if i in by_id]
        self.ws.set_order(self.doc.ids())
        self._sync_workspace()

    # -- style / visibility ---------------------------------------------------------

    def _on_visibility(self, id: int) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        item.style.visible = not item.style.visible
        self.panel.set_style(id, item.style)
        self._resample({id})
        self._emit_curves()

    def _on_style_requested(self, id: int) -> None:
        item = self.doc.item(id)
        row = self.panel.row(id)
        if item is None or row is None:
            return
        row.open_style_popup(item.style)

    def _on_style_applied(self, id: int, style) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        style.visible = item.style.visible
        item.style = style
        self.panel.set_style(id, item.style)
        self._resample({id})
        self._emit_curves()

    # -- create-slider buttons -------------------------------------------------------

    def _on_create_slider(self, id: int, name) -> None:
        info = self.ws.info(id)
        if info is None:
            return
        names = [name] if isinstance(name, str) else list(info.missing)
        self._sync_workspace()
        for missing_name in names:
            item = self._new_item(text=f"{missing_name} = 1")
            self.ws.set_line(item.id, item.text)
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed | {it.id for it in self.doc.items[-len(names):]})

    # -- slider rows -------------------------------------------------------------------

    def _ensure_sliders(self) -> None:
        """Every NUMBER_DEF line gets a SliderSpec in the document."""
        for item in self.doc.items:
            info = self.ws.info(item.id)
            if info is not None and info.slider and item.slider is None:
                item.slider = SliderSpec()
                self._play_dirs[item.id] = 1

    def _slider_value(self, id: int) -> float | None:
        try:
            value = self.ws.value(id)
            arr = expect_number(value).reshape(-1)
            return float(arr[0]) if arr.size else None
        except MathError:
            return None

    def _slider_name(self, id: int) -> str | None:
        info = self.ws.info(id)
        if info is None or info.node is None:
            return None
        if isinstance(info.node, Equation) and isinstance(info.node.left, Name):
            return info.node.left.name
        return None

    def _on_slider_value(self, id: int, value: float) -> None:
        self.ws.set_number(id, value)
        name = self._slider_name(id)
        row = self.panel.row(id)
        item = self.doc.item(id)
        if name is not None and item is not None and row is not None:
            formatted = row.slider_row().format_value(value)
            item.text = f"{name} = {formatted}"
            self.panel.set_text(id, item.text)
        self._expand_limits(id)
        self._refresh_all_infos()
        self._resample_all()
        self._schedule_curves()

    def _expand_limits(self, id: int) -> None:
        item = self.doc.item(id)
        if item is None or item.slider is None:
            return
        value = self._slider_value(id)
        if value is None:
            return
        spec = item.slider
        changed = False
        if value < spec.min:
            spec.min, changed = value, True
        if value > spec.max:
            spec.max, changed = value, True
        if changed:
            slider_row = self.panel.slider_row(id)
            if slider_row is not None:
                slider_row.set_spec(spec, value)

    def _on_slider_limits(self, id: int) -> None:
        item = self.doc.item(id)
        slider_row = self.panel.slider_row(id)
        if item is None or item.slider is None or slider_row is None:
            return
        value = self._slider_value(id)
        if value is None:
            return
        spec = item.slider
        if value < spec.min or value > spec.max:
            value = min(max(value, spec.min), spec.max)
            self._on_slider_value(id, value)
        slider_row.set_spec(spec, self._slider_value(id))

    def _on_slider_play(self, id: int, playing: bool) -> None:
        item = self.doc.item(id)
        if item is None or item.slider is None:
            return
        item.slider.playing = playing
        if playing:
            self._play_dirs[id] = 1
            self._play_last = time.monotonic()
            if not self._play_timer.isActive():
                self._play_timer.start()

    def _on_slider_mode(self, id: int, mode: str) -> None:
        item = self.doc.item(id)
        if item is not None and item.slider is not None:
            item.slider.mode = mode

    def _on_slider_speed(self, id: int, speed: float) -> None:
        item = self.doc.item(id)
        if item is not None and item.slider is not None:
            item.slider.speed = speed

    def _play_tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self._play_last, 0.1)
        self._play_last = now
        still_playing = False
        for item in self.doc.items:
            spec = item.slider
            if spec is None or not spec.playing:
                continue
            value = self._slider_value(item.id)
            if value is None:
                continue
            run = max(spec.max - spec.min, 1e-12)
            direction = self._play_dirs.get(item.id, 1)
            value += direction * run * spec.speed * dt / PLAY_RUN_SECONDS
            if spec.mode == "loop":
                value = spec.min + (value - spec.min) % run
            elif value >= spec.max:
                value = spec.max
                if spec.mode == "once":
                    spec.playing = False
                    slider_row = self.panel.slider_row(item.id)
                    if slider_row is not None:
                        slider_row.set_playing(False)
                else:
                    direction = -1
            elif value <= spec.min:
                value = spec.min
                direction = 1
            self._play_dirs[item.id] = direction
            self._on_slider_value(item.id, value)
            still_playing = still_playing or spec.playing
        if not still_playing:
            self._play_timer.stop()

    # -- info labels -------------------------------------------------------------------

    def _refresh_all(self) -> None:
        for item in self.doc.items:
            self._refresh_row(item.id)

    def _refresh_all_infos(self) -> None:
        for item in self.doc.items:
            info = self.ws.info(item.id)
            if info is None or info.error is None:
                text, is_error = self._value_text(item.id)
                self.panel.set_info(item.id, text, is_error, ())

    def _refresh_row(self, id: int) -> None:
        info = self.ws.info(id)
        item = self.doc.item(id)
        if info is None or item is None:
            return
        if info.error is not None:
            self.panel.set_info(id, info.error.message, True, tuple(info.missing))
        else:
            text, is_error = self._kind_text(id, info)
            self.panel.set_info(id, text, is_error, ())
        if info.slider:
            value = self._slider_value(id)
            self.panel.set_slider(id, item.slider, value)
            self._expand_limits(id)
        else:
            self.panel.set_slider(id, None)

    def _kind_text(self, id: int, info: LineInfo) -> tuple[str, bool]:
        kind = info.result.plot_as or info.kind
        if kind in (LineKind.VALUE, LineKind.VALUE_DEF):
            return self._value_text(id)
        if kind in DRAWABLE or kind is LineKind.EMPTY:
            return "", False
        return strings.ROW_NOT_DRAWN, False

    def _value_text(self, id: int) -> tuple[str, bool]:
        try:
            value = self.ws.value(id)
        except MathError as error:
            return error.message, True
        return self._format_value(value), False

    def _format_value(self, value: Value) -> str:
        if value.kind == KIND_NUMBER:
            arr = np.asarray(value.data, dtype=np.float64)
            if arr.ndim >= 2:
                flat = arr.reshape(-1)
                finite = flat[np.isfinite(flat)]
                shown = ", ".join(
                    self._format_number(v) for v in finite[:10]
                )
                more = ", …" if finite.size > 10 else ""
                return f"= {shown}{more} (n = {int(finite.size)})"
            scalar = arr.reshape(-1)
            if scalar.size == 0:
                return "= —"
            return f"= {self._format_number(float(scalar[0]))}"
        if value.kind == KIND_POINT:
            if value.is_list:
                return f"= elenco di {int(np.asarray(value.data[0]).shape[0])} punti"
            parts = ", ".join(
                self._format_number(float(np.asarray(c).reshape(-1)[0])) for c in value.data
            )
            return f"= ({parts})"
        if value.kind == KIND_COLOR:
            return f"= colore ({', '.join(str(round(c, 3)) for c in value.data)})"
        if value.kind == KIND_FUNCTION:
            return "= funzione"
        return ""

    @staticmethod
    def _format_number(v: float) -> str:
        if not np.isfinite(v):
            return "—"
        if abs(v) >= 1e6:
            return f"{v:.6g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")

    # -- curves ------------------------------------------------------------------------

    def _is_drawable(self, info: LineInfo | None) -> bool:
        if info is None or info.error is not None:
            return False
        return (info.result.plot_as or info.kind) in DRAWABLE

    def _resample(self, ids: set[int]) -> None:
        for id in ids:
            self._specs.pop(id, None)
            info = self.ws.info(id)
            item = self.doc.item(id)
            if not self._is_drawable(info) or item is None or not item.style.visible:
                continue
            spec = self._build_spec(id, info, item)
            if spec is not None:
                self._specs[id] = spec

    def _resample_all(self) -> None:
        self._resample(set(self.ws.order()))

    def _on_view_changed(self) -> None:
        self._resample_all()
        self._emit_curves()

    def _schedule_curves(self) -> None:
        if not self._draw_timer.isActive():
            self._draw_timer.start()

    def _emit_curves(self) -> None:
        self._draw_timer.stop()
        specs = [self._specs[i] for i in self.ws.order() if i in self._specs]
        self.canvas.set_curves(specs)

    def _build_spec(
        self, id: int, info: LineInfo, item: ExpressionItem
    ) -> CurveSpec | None:
        view = self.canvas.view
        kind = info.result.plot_as or info.kind
        n_samples = SAMPLES_PER_PX * (view.width_px + 2 * MARGIN_PX) + 1
        xmin, ymin, xmax, ymax = view.bounds()
        try:
            if kind is LineKind.EXPLICIT_Y:
                margin = MARGIN_PX * view.sx
                segs, groups = sample_uniform_y(
                    lambda x: expect_number(self.ws.plot_value(id, {"x": x})),
                    xmin - margin,
                    xmax + margin,
                    n_samples,
                )
            elif kind is LineKind.EXPLICIT_X:
                margin = MARGIN_PX * view.sy
                segs, groups = sample_uniform_x(
                    lambda y: expect_number(self.ws.plot_value(id, {"y": y})),
                    ymin - margin,
                    ymax + margin,
                    n_samples,
                )
            else:
                return None
        except (MathError, ValueError, ZeroDivisionError):
            return None
        if segs.shape[0] == 0:
            return None
        dash_on, dash_off = _dash_params(item.style)
        return CurveSpec(
            segs=segs,
            groups=groups,
            color=parse_hex(item.style.color),
            width_px=item.style.width,
            opacity=item.style.opacity,
            dash_on=dash_on,
            dash_off=dash_off,
        )


def _dash_params(style: LineStyle) -> tuple[float, float]:
    if style.dash == "dashed":
        return 9.0, 6.0
    if style.dash == "dotted":
        return max(1.2, 0.8 * style.width), max(3.0, 1.5 * style.width)
    return 0.0, 0.0
