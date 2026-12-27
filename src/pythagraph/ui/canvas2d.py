"""Interactive 2D cartesian plane widget.

Grid, axes and labels over a wgpu canvas: drag to pan, wheel to zoom at the
cursor (Shift = only x, Ctrl = only y), double click to reset the view.
Redraws only on request, never in a continuous loop.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

# PySide6 must be imported before rendercanvas.qt.
from PySide6 import QtCore, QtGui, QtWidgets

if TYPE_CHECKING:
    import wgpu
    from wgpu.gpu import GPUEncoder, GPURenderPassEncoder

import numpy as np
from rendercanvas.qt import QRenderWidget

from ..render import grid2d
from ..render.composite2d import Composite2D
from ..render.gpu import get_adapter, get_device
from ..render.lines2d import CurveSpec, LineRenderer
from ..render.view2d import View2D

CLEAR_COLOR = (1.0, 1.0, 1.0, 1.0)
MINOR_COLOR = (0.87, 0.87, 0.89, 1.0)
MAJOR_COLOR = (0.70, 0.70, 0.74, 1.0)
AXIS_COLOR = (0.16, 0.16, 0.20, 1.0)
MINOR_WIDTH_PX = 1.0
MAJOR_WIDTH_PX = 1.2
AXIS_WIDTH_PX = 1.8

# Wheel zoom: exponential in dy (one mouse notch is about 120 units).
ZOOM_RATE = 0.002

_LABEL_PX = 12
_LABEL_COLOR = QtGui.QColor(90, 90, 95)

# Label alignments.
_LEFT, _CENTER, _RIGHT = 0, 1, 2
_TOP, _MIDDLE, _BOTTOM = 0, 1, 2


class _LabelOverlay(QtWidgets.QWidget):
    """Transparent widget over the canvas that paints tick labels.

    Mouse events pass straight through to the canvas underneath.
    """

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        # Each label: (x, y, text, halign, valign) in logical pixels.
        self._labels: list[tuple[float, float, str, int, int]] = []

    def set_labels(self, labels: list[tuple[float, float, str, int, int]]) -> None:
        self._labels = labels
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt method
        painter = QtGui.QPainter(self)
        font = painter.font()
        font.setPixelSize(_LABEL_PX)
        painter.setFont(font)
        painter.setPen(_LABEL_COLOR)
        metrics = QtGui.QFontMetrics(font)
        for x, y, text, halign, valign in self._labels:
            tw = metrics.horizontalAdvance(text)
            th = metrics.height()
            left = {
                _LEFT: x,
                _CENTER: x - tw / 2.0,
                _RIGHT: x - tw,
            }[halign]
            top = {
                _TOP: y,
                _MIDDLE: y - th / 2.0,
                _BOTTOM: y - th,
            }[valign]
            painter.drawText(QtCore.QRectF(left, top, tw, th), 0, text)
        painter.end()


class Canvas2D(QRenderWidget):
    """The cartesian plane: grid, axes, labels and curves, drawn with wgpu."""

    # Emitted after the view actually changed (pan, zoom, resize): the
    # controller resamples every visible curve and calls ``set_curves``.
    view_changed = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent, update_mode="ondemand")
        adapter = get_adapter()
        assert adapter is not None  # checked in __main__ before any window
        self._device = get_device()
        self.ctx = self.get_wgpu_context()
        self._fmt = self.ctx.get_preferred_format(adapter).removesuffix("-srgb")
        self.ctx.configure(device=self._device, format=self._fmt)
        self._lines = LineRenderer(self._device, self._fmt)
        self._composite = Composite2D(self._device, self._fmt)

        width_px, height_px = self.get_physical_size()
        self.view = View2D(width_px, height_px)
        self._overlay = _LabelOverlay(self)

        self._curves: list[CurveSpec] = []
        self._drag_last: tuple[float, float] | None = None

        self.add_event_handler(self._on_wheel, "wheel")
        self.add_event_handler(self._on_pointer_down, "pointer_down")
        self.add_event_handler(self._on_pointer_move, "pointer_move")
        self.add_event_handler(self._on_pointer_up, "pointer_up")
        self.add_event_handler(self._on_double_click, "double_click")
        self.add_event_handler(self._on_resize, "resize")
        self.request_draw(self.draw)

    # -- public API used by the window and the controller ---------------------

    def reset_view(self) -> None:
        self.view.reset()
        self.view_changed.emit()
        self.request_draw()

    def set_curves(self, specs: list[CurveSpec]) -> None:
        """Curve batches in world coordinates; redraws immediately."""
        self._curves = specs
        self.request_draw()

    # -- event handlers ------------------------------------------------------

    def _on_resize(self, event: dict) -> None:
        self.request_draw()

    def _on_wheel(self, event: dict) -> None:
        dy = float(event.get("dy", 0.0))
        if dy == 0.0:
            return
        factor = math.exp(-dy * ZOOM_RATE)
        modifiers = event.get("modifiers", ())
        if "Shift" in modifiers:
            axis = "x"
        elif "Control" in modifiers:
            axis = "y"
        else:
            axis = "both"
        ratio = self.get_pixel_ratio()
        self.view.zoom_at(event["x"] * ratio, event["y"] * ratio, factor, axis=axis)
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_down(self, event: dict) -> None:
        self._drag_last = (float(event["x"]), float(event["y"]))
        # setFocus() takes a Qt.FocusReason; Qt.FocusPolicy is only for
        # setFocusPolicy().
        self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)

    def _on_pointer_move(self, event: dict) -> None:
        if self._drag_last is None or 1 not in event.get("buttons", ()):
            return
        ratio = self.get_pixel_ratio()
        x, y = float(event["x"]), float(event["y"])
        self.view.pan((x - self._drag_last[0]) * ratio, (y - self._drag_last[1]) * ratio)
        self._drag_last = (x, y)
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_up(self, event: dict) -> None:
        self._drag_last = None

    def _on_double_click(self, event: dict) -> None:
        self.view.reset()
        self.view_changed.emit()
        self.request_draw()

    # -- drawing -------------------------------------------------------------

    def draw(self) -> None:
        ratio = self._sync_size()
        minor, major, axes, labels = self._build_scene(ratio)
        w_px, h_px = self.view.width_px, self.view.height_px

        self._lines.begin_frame()
        self._composite.begin_frame()
        self._composite.ensure_size(w_px, h_px)
        enc = self._device.create_command_encoder()

        # Render passes cannot nest: the canvas target is opened again with
        # load "load" between the grid pass and every offscreen pass.
        texture = self.ctx.get_current_texture()
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "clear",
                    "store_op": "store",
                    "clear_value": CLEAR_COLOR,
                }
            ]
        )
        self._lines.set_size(w_px, h_px)
        self._lines.draw(rp, minor, MINOR_COLOR, MINOR_WIDTH_PX)
        self._lines.draw(rp, major, MAJOR_COLOR, MAJOR_WIDTH_PX)
        self._lines.draw(rp, axes, AXIS_COLOR, AXIS_WIDTH_PX)
        rp.end()

        for spec in self._curves:
            prepared = self._prepare_curve(spec, w_px, h_px)
            if prepared is None:
                continue
            segs32, arc32 = prepared
            self._draw_curve(enc, texture, spec, segs32, arc32)
        self._device.queue.submit([enc.finish()])
        self._overlay.set_labels(labels)

    def _prepare_curve(
        self, spec: CurveSpec, w_px: int, h_px: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Pixel segments in float64, culling beyond one screen, then float32."""
        if spec.segs.size == 0:
            return None
        px = self.view.world_to_px(spec.segs)  # (n, 2, 2) float64
        culled = _cull(px, spec.groups, w_px, h_px)
        if culled is None:
            return None
        segs, groups = culled
        arc = _arc_lengths(segs, groups)
        return (
            np.ascontiguousarray(segs, np.float32),
            np.ascontiguousarray(arc, np.float32),
        )

    def _draw_curve(
        self,
        enc: wgpu.GPUCommandEncoder,
        texture: wgpu.GPUTexture,
        spec: CurveSpec,
        segs32: np.ndarray,
        arc32: np.ndarray,
    ) -> None:
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            ]
        )
        if spec.opacity >= 1.0:
            self._lines.draw(
                rp, segs32, (*spec.color, 1.0), spec.width_px, arc32,
                spec.dash_on, spec.dash_off,
            )
            rp.end()
            return
        # Opaque into the offscreen texture, then the whole texture at the
        # requested opacity: joints between segments stay flat.
        op = self._composite.begin_pass(enc)
        self._lines.draw(
            op, segs32, (*spec.color, 1.0), spec.width_px, arc32,
            spec.dash_on, spec.dash_off,
        )
        op.end()
        self._composite.blit(rp, spec.opacity)
        rp.end()

    def _sync_size(self) -> float:
        """Keep view and overlay in step with the widget; return pixel ratio."""
        ratio = self.get_pixel_ratio()
        width_px, height_px = self.get_physical_size()
        if (width_px, height_px) != (self.view.width_px, self.view.height_px):
            self.view.resize(width_px, height_px)
            self.view_changed.emit()
        logical_w, logical_h = self.get_logical_size()
        self._overlay.setGeometry(0, 0, int(logical_w), int(logical_h))
        self._overlay.raise_()
        return ratio

    def _build_scene(
        self, ratio: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, str, int, int]]]:
        """Segments in physical pixels plus labels in logical pixels."""
        view = self.view
        w_px, h_px = view.width_px, view.height_px
        w_lw, h_lw = w_px / ratio, h_px / ratio
        xmin, ymin, xmax, ymax = view.bounds()

        step_x = grid2d.nice_step(view.sx * ratio)
        step_y = grid2d.nice_step(view.sy * ratio)
        major_x = grid2d.tick_values(xmin, xmax, step_x)
        major_y = grid2d.tick_values(ymin, ymax, step_y)
        minor_x = _minor_ticks(xmin, xmax, step_x, grid2d.minor_divisions(step_x))
        minor_y = _minor_ticks(ymin, ymax, step_y, grid2d.minor_divisions(step_y))

        def px_of_x(values: np.ndarray) -> np.ndarray:
            return (values - view.cx) / view.sx + w_px / 2.0

        def px_of_y(values: np.ndarray) -> np.ndarray:
            return (view.cy - values) / view.sy + h_px / 2.0

        def vertical_segs(values: np.ndarray) -> np.ndarray:
            px = px_of_x(values)
            return np.stack(
                [np.column_stack([px, np.zeros_like(px)]),
                 np.column_stack([px, np.full_like(px, h_px)])],
                axis=1,
            ).astype(np.float32)

        def horizontal_segs(values: np.ndarray) -> np.ndarray:
            py = px_of_y(values)
            return np.stack(
                [np.column_stack([np.zeros_like(py), py]),
                 np.column_stack([np.full_like(py, w_px), py])],
                axis=1,
            ).astype(np.float32)

        minor = np.concatenate([vertical_segs(minor_x), horizontal_segs(minor_y)], axis=0)
        major = np.concatenate([vertical_segs(major_x), horizontal_segs(major_y)], axis=0)

        axis_segments = []
        axis_x_px = px_of_y(np.array([0.0]))[0]  # horizontal axis pixel row
        axis_y_px = px_of_x(np.array([0.0]))[0]  # vertical axis pixel column
        if ymin <= 0.0 <= ymax:
            axis_segments.append([[0.0, axis_x_px], [float(w_px), axis_x_px]])
        if xmin <= 0.0 <= xmax:
            axis_segments.append([[axis_y_px, 0.0], [axis_y_px, float(h_px)]])
        axes = np.array(axis_segments, dtype=np.float32).reshape(-1, 2, 2)

        labels = self._build_labels(major_x, major_y, step_x, step_y, ratio, w_lw, h_lw)
        return minor, major, axes, labels

    def _build_labels(
        self,
        major_x: np.ndarray,
        major_y: np.ndarray,
        step_x: float,
        step_y: float,
        ratio: float,
        width_lw: float,
        height_lw: float,
    ) -> list[tuple[float, float, str, int, int]]:
        view = self.view
        labels: list[tuple[float, float, str, int, int]] = []
        axis_y_lx = (view.cy / view.sy + view.height_px / 2.0) / ratio  # logical y of x axis
        axis_x_lx = (-view.cx / view.sx + view.width_px / 2.0) / ratio  # logical x of y axis
        pad = _LABEL_PX + 3

        # Numbers along the x axis; they stick to the top/bottom edge when the
        # axis itself is out of view.
        if axis_y_lx >= height_lw - 2.0:
            line_y, valign = height_lw - 2.0, _BOTTOM
        else:
            line_y, valign = max(axis_y_lx, 2.0) + 3.0, _TOP
        for value in major_x:
            if value == 0.0:
                continue
            x = ((float(value) - view.cx) / view.sx + view.width_px / 2.0) / ratio
            labels.append((x, line_y, grid2d.format_number(float(value), step_x), _CENTER, valign))

        # Numbers along the y axis, stuck to the edges when it is out of view.
        if axis_x_lx <= 2.0:
            line_x, halign = 4.0, _LEFT
        elif axis_x_lx >= width_lw - 2.0:
            line_x, halign = width_lw - 4.0, _RIGHT
        else:
            line_x, halign = axis_x_lx - 5.0, _RIGHT
        for value in major_y:
            if value == 0.0:
                continue
            y = ((view.cy - float(value)) / view.sy + view.height_px / 2.0) / ratio
            labels.append((line_x, y, grid2d.format_number(float(value), step_y), halign, _MIDDLE))

        # A single "0" at the origin, only when both axes are visible.
        if 0.0 <= axis_x_lx <= width_lw and 2.0 <= axis_y_lx <= height_lw - 2.0:
            labels.append(
                (axis_x_lx - 4.0, min(axis_y_lx + 3.0, height_lw - pad), "0", _RIGHT, _TOP)
            )
        return labels


def _minor_ticks(lo: float, hi: float, step: float, divisions: int) -> np.ndarray:
    """Minor ticks: the subdivision lines that do not coincide with majors."""
    minor_step = step / divisions
    values = grid2d.tick_values(lo, hi, minor_step)
    if values.size:
        k = np.rint(values / minor_step).astype(np.int64)
        values = values[k % divisions != 0]
    return values


def _cull(
    px_segs: np.ndarray, groups: np.ndarray, width_px: int, height_px: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Drop pixel segments lying more than one full screen outside the view.

    Returns ``(segs, groups)`` or ``None`` when nothing survives.
    """
    if px_segs.size == 0:
        return None
    xmin = np.minimum(px_segs[:, 0, 0], px_segs[:, 1, 0])
    xmax = np.maximum(px_segs[:, 0, 0], px_segs[:, 1, 0])
    ymin = np.minimum(px_segs[:, 0, 1], px_segs[:, 1, 1])
    ymax = np.maximum(px_segs[:, 0, 1], px_segs[:, 1, 1])
    keep = (
        (xmax >= -float(width_px))
        & (xmin <= 2.0 * width_px)
        & (ymax >= -float(height_px))
        & (ymin <= 2.0 * height_px)
    )
    if not keep.any():
        return None
    if not keep.all():
        return px_segs[keep], groups[keep]
    return px_segs, groups


def _arc_lengths(px_segs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-segment ``(start, end)`` arc length in px, reset on each polyline.

    ``groups`` must be sorted (contiguous runs): true for segments coming
    out of sampling and preserved by culling.
    """
    seglen = np.linalg.norm(px_segs[:, 1] - px_segs[:, 0], axis=1)
    cum = np.cumsum(seglen) - seglen  # global start offset of each segment
    new_group = np.r_[True, groups[1:] != groups[:-1]]
    group_no = np.cumsum(new_group) - 1  # 0-based index of each run
    starts = cum - cum[np.nonzero(new_group)[0]][group_no]
    return np.stack([starts, starts + seglen], axis=1)
