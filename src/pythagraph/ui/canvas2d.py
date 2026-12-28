"""Interactive 2D cartesian plane widget.

Grid, inequality regions, curves and points over a wgpu canvas: drag to
pan, wheel to zoom at the cursor (Shift = only x, Ctrl = only y), double
click to reset the view.
Redraws only on request, never in a continuous loop.

Pointer priority: a press inside ``GRAB_PX`` logical pixels of a point
handle starts a point drag (``handle_grabbed``/``handle_moved``/
``handle_released``); a press that stays still for ``HOLD_MS`` on a curve
(checked by the controller's ``press_fn``) starts the trace, which follows
the cursor until release.  Only then does plain dragging pan the view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

# PySide6 must be imported before rendercanvas.qt.
from PySide6 import QtCore, QtGui, QtWidgets

if TYPE_CHECKING:
    import wgpu
    from wgpu.gpu import GPUEncoder, GPURenderPassEncoder

import numpy as np
from rendercanvas.qt import QRenderWidget

from ..render import grid2d
from ..render.composite2d import Composite2D
from ..render.fill2d import RegionRenderer, RegionSpec, mask_uv_transform
from ..render.gpu import get_adapter, get_device
from ..render.lines2d import CurveSpec, LineRenderer
from ..render.points2d import FillRenderer, PointRenderer, PointSpec, shape_id
from ..render.view2d import View2D

CLEAR_COLOR = (1.0, 1.0, 1.0, 1.0)
MINOR_COLOR = (0.87, 0.87, 0.89, 1.0)
MAJOR_COLOR = (0.70, 0.70, 0.74, 1.0)
AXIS_COLOR = (0.16, 0.16, 0.20, 1.0)
TRACE_COLOR = (0.13, 0.13, 0.16, 1.0)
MINOR_WIDTH_PX = 1.0
MAJOR_WIDTH_PX = 1.2
AXIS_WIDTH_PX = 1.8

# Wheel zoom: exponential in dy (one mouse notch is about 120 units).
ZOOM_RATE = 0.002

GRAB_PX = 12.0  # logical pixels around a draggable point
HOLD_MS = 350  # still press that turns into a trace
HOLD_MOVE_PX = 6.0  # motion that cancels the hold

_LABEL_PX = 12
_LABEL_COLOR = QtGui.QColor(90, 90, 95)
_TRACE_LABEL_COLOR = QtGui.QColor(20, 20, 26)

# Label alignments.
_LEFT, _CENTER, _RIGHT = 0, 1, 2
_TOP, _MIDDLE, _BOTTOM = 0, 1, 2


@dataclass(frozen=True, slots=True)
class Handle:
    """A draggable point the canvas can hit-test (world coordinates)."""

    key: object
    x: float
    y: float


class _LabelOverlay(QtWidgets.QWidget):
    """Transparent widget over the canvas that paints tick labels.

    Mouse events pass straight through to the canvas underneath.
    """

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        # Each label: (x, y, text, halign, valign, color) in logical pixels.
        self._labels: list[tuple[float, float, str, int, int, QtGui.QColor]] = []

    def set_labels(self, labels: list[tuple[float, float, str, int, int, QtGui.QColor]]) -> None:
        self._labels = labels
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt method
        painter = QtGui.QPainter(self)
        font = painter.font()
        font.setPixelSize(_LABEL_PX)
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        for x, y, text, halign, valign, color in self._labels:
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
            painter.setPen(color)
            painter.drawText(QtCore.QRectF(left, top, tw, th), 0, text)
        painter.end()


class Canvas2D(QRenderWidget):
    """The cartesian plane: grid, axes, labels, curves and points, wgpu."""

    # Emitted after the view actually changed (pan, zoom, resize): the
    # controller resamples every visible curve and calls ``set_curves``.
    view_changed = QtCore.Signal()
    handle_grabbed = QtCore.Signal(object)
    handle_moved = QtCore.Signal(object, float, float)  # key, world x, world y
    handle_released = QtCore.Signal(object)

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
        self._markers = PointRenderer(self._device, self._fmt)
        self._fills = FillRenderer(self._device, self._fmt)
        self._regions_gpu = RegionRenderer(self._device, self._fmt)
        # One r8unorm texture per inequality row, reused across frames.
        self._mask_texs: list[tuple[int, int, wgpu.GPUTexture]] = []

        width_px, height_px = self.get_physical_size()
        self.view = View2D(width_px, height_px)
        self._overlay = _LabelOverlay(self)

        self._curves: list[CurveSpec] = []
        self._regions: list[RegionSpec] = []
        self._points: list[PointSpec] = []
        self._point_labels: list[tuple[float, float, str]] = []  # world x, y
        self._handles: list[Handle] = []
        self._trace: tuple[float, float, str] | None = None  # physical px

        self._drag_last: tuple[float, float] | None = None
        self._drag_handle: object | None = None
        self._tracing = False
        self._hold_press: tuple[float, float] | None = None
        self._hold_timer = QtCore.QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(HOLD_MS)
        self._hold_timer.timeout.connect(self._on_hold_fired)

        # Controller callbacks: press_fn(px, py) -> took the press (trace),
        # trace_fn(px, py) updates the trace point, trace_end_fn() closes it.
        self.press_fn: Callable[[float, float], bool] | None = None
        self.trace_fn: Callable[[float, float], None] | None = None
        self.trace_end_fn: Callable[[], None] | None = None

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

    def set_regions(self, specs: list[RegionSpec]) -> None:
        """Inequality regions (triangles or mask snapshots) under curves."""
        self._regions = specs
        self.request_draw()

    def set_points(self, specs: list[PointSpec]) -> None:
        """Point rows in world coordinates; redraws immediately."""
        self._points = specs
        self.request_draw()

    def set_point_labels(self, labels: list[tuple[float, float, str]]) -> None:
        self._point_labels = labels
        self.request_draw()

    def set_handles(self, handles: list[Handle]) -> None:
        self._handles = handles

    def set_trace(self, px: float | None, py: float = 0.0, text: str = "") -> None:
        """The trace marker at physical pixel coordinates, or ``None``."""
        self._trace = None if px is None else (float(px), float(py), text)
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
        x, y = float(event["x"]), float(event["y"])
        self._drag_last = (x, y)
        self._hold_press = (x, y)
        self._hold_timer.stop()
        self._tracing = False
        # setFocus() takes a Qt.FocusReason; Qt.FocusPolicy is only for
        # setFocusPolicy().
        self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        key = self._nearest_handle(x, y)
        if key is not None:
            self._drag_handle = key
            self.handle_grabbed.emit(key)
            return
        self._drag_handle = None
        if self.press_fn is not None:
            self._hold_timer.start(HOLD_MS)

    def _on_pointer_move(self, event: dict) -> None:
        ratio = self.get_pixel_ratio()
        x, y = float(event["x"]), float(event["y"])
        if self._drag_handle is not None:
            wx, wy = self.view.px_to_world((x * ratio, y * ratio))
            self.handle_moved.emit(self._drag_handle, float(wx), float(wy))
            return
        if self._tracing:
            if self.trace_fn is not None:
                self.trace_fn(x * ratio, y * ratio)
            return
        if self._drag_last is None or 1 not in event.get("buttons", ()):
            return
        if self._hold_timer.isActive() and self._hold_press is not None:
            moved = math.hypot(x - self._hold_press[0], y - self._hold_press[1])
            if moved > HOLD_MOVE_PX:
                self._hold_timer.stop()
        self.view.pan((x - self._drag_last[0]) * ratio, (y - self._drag_last[1]) * ratio)
        self._drag_last = (x, y)
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_up(self, event: dict) -> None:
        self._hold_timer.stop()
        if self._drag_handle is not None:
            self.handle_released.emit(self._drag_handle)
            self._drag_handle = None
        if self._tracing:
            self._tracing = False
            self._trace = None
            if self.trace_end_fn is not None:
                self.trace_end_fn()
            self.request_draw()
        self._drag_last = None

    def _on_double_click(self, event: dict) -> None:
        self.view.reset()
        self.view_changed.emit()
        self.request_draw()

    def _on_hold_fired(self) -> None:
        if self._hold_press is None or self.press_fn is None:
            return
        ratio = self.get_pixel_ratio()
        x, y = self._hold_press
        if self.press_fn(x * ratio, y * ratio):
            self._tracing = True

    def _nearest_handle(self, x_logical: float, y_logical: float) -> object | None:
        if not self._handles:
            return None
        ratio = self.get_pixel_ratio()
        world = np.array([[h.x, h.y] for h in self._handles], dtype=np.float64)
        px = self.view.world_to_px(world)
        target = np.array([x_logical * ratio, y_logical * ratio], dtype=np.float64)
        d = np.linalg.norm(px - target, axis=1)
        best = int(np.argmin(d))
        return self._handles[best].key if d[best] <= GRAB_PX * ratio else None

    # -- drawing -------------------------------------------------------------

    def draw(self) -> None:
        ratio = self._sync_size()
        minor, major, axes, labels = self._build_scene(ratio)
        w_px, h_px = self.view.width_px, self.view.height_px

        self._lines.begin_frame()
        self._composite.begin_frame()
        self._markers.begin_frame()
        self._fills.begin_frame()
        self._regions_gpu.begin_frame()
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

        self._draw_regions(enc, texture, w_px, h_px)

        for spec in self._curves:
            prepared = self._prepare_curve(spec, w_px, h_px)
            if prepared is None:
                continue
            segs32, arc32 = prepared
            self._draw_curve(enc, texture, spec, segs32, arc32)

        self._draw_points(enc, texture, w_px, h_px)
        self._device.queue.submit([enc.finish()])
        self._overlay.set_labels(labels)

    def _draw_regions(
        self,
        enc: GPUEncoder,
        texture: wgpu.GPUTexture,
        w_px: int,
        h_px: int,
    ) -> None:
        if not self._regions:
            return
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            ]
        )
        self._fills.set_size(w_px, h_px)
        view = self.view
        for index, spec in enumerate(self._regions):
            if spec.tri is not None and spec.tri.size:
                pts_px = view.world_to_px(spec.tri.reshape(-1, 2))
                keep = np.isfinite(pts_px).all(axis=1)
                if keep.any():
                    self._fills.draw(
                        rp,
                        np.ascontiguousarray(pts_px[keep], np.float32),
                        (*spec.color, spec.opacity),
                    )
            if spec.mask is not None and spec.snap is not None:
                texture_mask = self._ensure_mask_texture(index, spec.mask)
                base, slope = mask_uv_transform(
                    spec.snap,
                    view.cx,
                    view.cy,
                    view.sx,
                    view.sy,
                    float(view.width_px),
                    float(view.height_px),
                )
                self._regions_gpu.draw_mask(
                    rp, texture_mask, base, slope, (*spec.color, spec.opacity)
                )
        rp.end()

    def _ensure_mask_texture(self, index: int, mask: np.ndarray) -> wgpu.GPUTexture:
        """One cached r8unorm texture per region slot, refilled each frame."""
        h, w = int(mask.shape[0]), int(mask.shape[1])
        entry = self._mask_texs[index] if index < len(self._mask_texs) else None
        if entry is None or entry[0] != w or entry[1] != h:
            texture = self._regions_gpu.create_mask_texture(w, h)
            if entry is None:
                self._mask_texs.append((w, h, texture))
            else:
                self._mask_texs[index] = (w, h, texture)
            entry = self._mask_texs[index]
        data = np.ascontiguousarray(mask, np.uint8)
        self._device.queue.write_texture(
            {"texture": entry[2], "origin": (0, 0, 0)},
            data,
            {"bytes_per_row": w},
            (w, h, 1),
        )
        return entry[2]

    def _draw_points(
        self,
        enc: GPUEncoder,
        texture: wgpu.GPUTexture,
        w_px: int,
        h_px: int,
    ) -> None:
        if not self._points and self._trace is None:
            return
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            ]
        )
        self._markers.set_size(w_px, h_px)
        self._fills.set_size(w_px, h_px)
        for spec in self._points:
            self._draw_point_spec(rp, spec)
        if self._trace is not None:
            tx, ty, _text = self._trace
            radius = 4.0 * self.get_pixel_ratio()
            self._markers.draw(
                rp, np.array([[tx, ty]], np.float32), 0, (*TRACE_COLOR[:3], 1.0), radius
            )
        rp.end()

    def _draw_point_spec(self, rp: GPURenderPassEncoder, spec: PointSpec) -> None:
        pts_px = self.view.world_to_px(spec.points)  # (n, 2) float64 physical
        keep = np.isfinite(pts_px).all(axis=1)
        if not keep.any():
            return
        pts32 = np.ascontiguousarray(pts_px[keep], np.float32)
        color = (*spec.color, spec.opacity)
        if spec.tri is not None and spec.tri.size:
            idx = spec.tri
            valid = idx[(idx < pts32.shape[0]).all(axis=1)]
            if valid.size:
                tri = pts32[valid].reshape(-1, 2)
                self._fills.draw(rp, tri, color)
        if spec.join is not None:
            prepared = self._prepare_curve(spec.join, self.view.width_px, self.view.height_px)
            if prepared is not None:
                segs32, arc32 = prepared
                self._lines.set_size(self.view.width_px, self.view.height_px)
                self._lines.draw(
                    rp, segs32, (*spec.join.color, 1.0), spec.join.width_px,
                    arc32, spec.join.dash_on, spec.join.dash_off,
                )
        radius = max(spec.radius_px * self.get_pixel_ratio(), 2.0)
        self._markers.draw(rp, pts32, shape_id(spec.shape), color, radius)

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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, str, int, int, QtGui.QColor]]]:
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
    ) -> list[tuple[float, float, str, int, int, QtGui.QColor]]:
        view = self.view
        labels: list[tuple[float, float, str, int, int, QtGui.QColor]] = []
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
            labels.append(
                (x, line_y, grid2d.format_number(float(value), step_x), _CENTER, valign,
                 _LABEL_COLOR)
            )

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
            labels.append(
                (line_x, y, grid2d.format_number(float(value), step_y), halign, _MIDDLE,
                 _LABEL_COLOR)
            )

        # A single "0" at the origin, only when both axes are visible.
        if 0.0 <= axis_x_lx <= width_lw and 2.0 <= axis_y_lx <= height_lw - 2.0:
            labels.append(
                (axis_x_lx - 4.0, min(axis_y_lx + 3.0, height_lw - pad), "0", _RIGHT, _TOP,
                 _LABEL_COLOR)
            )

        # Point labels and the trace coordinates.
        for wx, wy, text in self._point_labels:
            x = ((wx - view.cx) / view.sx + view.width_px / 2.0) / ratio + 8.0
            y = ((view.cy - wy) / view.sy + view.height_px / 2.0) / ratio - 8.0
            labels.append((x, y, text, _LEFT, _BOTTOM, _LABEL_COLOR))
        if self._trace is not None:
            tx, ty, text = self._trace
            labels.append(
                (tx / ratio + 10.0, ty / ratio - 10.0, text, _LEFT, _BOTTOM,
                 _TRACE_LABEL_COLOR)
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
