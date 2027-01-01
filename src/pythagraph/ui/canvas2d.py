"""Interactive 2D cartesian plane widget.

Grid, inequality regions, curves and points over a wgpu canvas: drag to
pan, wheel to zoom at the cursor (Shift = only x, Ctrl = only y), double
click to reset the view.
Redraws only on request, never in a continuous loop.

The same render code serves the window and the PNG export: everything the
GPU does lives in :meth:`Canvas2D._render_target`, which takes the target
texture, the view and the pixel ratio as arguments.

Pointer priority: a press inside ``GRAB_PX`` logical pixels of a point
handle starts a point drag (``handle_grabbed``/``handle_moved``/
``handle_released``); a press that stays still for ``HOLD_MS`` on a curve
(checked by the controller's ``press_fn``) starts the trace, which follows
the cursor until release.  Only then does plain dragging pan the view.
A short click (pressed and released without moving, hold not fired) calls
``click_fn`` so the controller can select a curve or pin a label.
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
import wgpu
from rendercanvas.qt import QRenderWidget

from ..render import scene2d
from ..render.composite2d import Composite2D
from ..render.fill2d import (
    RegionRenderer,
    RegionSpec,
    ShaderFillRenderer,
    mask_uv_transform,
    region_precision_ok,
)
from ..render.gpu import get_adapter, get_device
from ..render.lines2d import CurveSpec, LineRenderer
from ..render.points2d import FillRenderer, PointRenderer, PointSpec, shape_id
from ..render.view2d import View2D

MINOR_WIDTH_PX = 1.0
MAJOR_WIDTH_PX = 1.2
AXIS_WIDTH_PX = 1.8

# Wheel zoom: exponential in dy (one mouse notch is about 120 units).
ZOOM_RATE = 0.002

GRAB_PX = 12.0  # logical pixels around a draggable point
HOLD_MS = 350  # still press that turns into a trace
HOLD_MOVE_PX = 6.0  # motion that cancels the hold

_LABEL_PX = 12

FEATURE_RING_PX = 4.5  # radius of the notable-point rings
FEATURE_PX = 8.0  # click tolerance around a notable point, logical pixels

# Theme-dependent colors: (clear, minor, major, axis, tick, trace, feature).
_LIGHT = {
    "clear": (1.0, 1.0, 1.0, 1.0),
    "minor": (0.87, 0.87, 0.89, 1.0),
    "major": (0.70, 0.70, 0.74, 1.0),
    "axis": (0.16, 0.16, 0.20, 1.0),
    "tick": QtGui.QColor(90, 90, 95),
    "trace": QtGui.QColor(20, 20, 26),
    "feature": (0.42, 0.42, 0.46, 1.0),
}
_DARK = {
    "clear": (0.11, 0.11, 0.13, 1.0),
    "minor": (0.24, 0.24, 0.28, 1.0),
    "major": (0.38, 0.38, 0.43, 1.0),
    "axis": (0.85, 0.85, 0.88, 1.0),
    "tick": QtGui.QColor(170, 170, 178),
    "trace": QtGui.QColor(235, 235, 240),
    "feature": (0.62, 0.62, 0.67, 1.0),
}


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
        self._scale = 1.0

    def set_labels(
        self, labels: list[tuple[float, float, str, int, int, QtGui.QColor]], scale: float
    ) -> None:
        self._labels = labels
        self._scale = scale
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt method
        if not self._labels:
            return
        painter = QtGui.QPainter(self)
        font = painter.font()
        font.setPixelSize(max(6, round(_LABEL_PX * self._scale)))
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        for x, y, text, halign, valign, color in self._labels:
            tw = metrics.horizontalAdvance(text)
            th = metrics.height()
            left = {0: x, 1: x - tw / 2.0, 2: x - tw}[halign]
            top = {0: y, 1: y - th / 2.0, 2: y - th}[valign]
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

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        present_method: str | None = None,
    ) -> None:
        # ``--present bitmap`` (phase 13b): systems where the picture
        # next to Qt WebEngine comes out black or flickers.
        super().__init__(parent, update_mode="ondemand",
                         present_method=present_method)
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
        # Phase 12b: per-pixel fills of the generated inequality conditions.
        self._shader_fills = ShaderFillRenderer(self._device)
        # Sources whose fill the driver refused; the controller is asked
        # once per source to resample (the CPU mask takes over).
        self._fill_failed: set[str] = set()
        self.region_fill_failed: Callable[[], None] | None = None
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
        # Phase 9: notable points of the selected curve (world) and the
        # coordinate labels the user pinned with a click.
        self._features: list[tuple[float, float]] = []
        self._feature_labels: list[tuple[float, float, str]] = []

        # Phase-8 display options (applied by the controller from settings).
        self.options = scene2d.SceneOptions()
        self._dark = False
        self._text_scale = 1.0
        self._width_scale = 1.0
        self._same_scale = False
        self._lock_view = False

        self._drag_last: tuple[float, float] | None = None
        self._drag_handle: object | None = None
        self._tracing = False
        self._hold_press: tuple[float, float] | None = None
        self._press_pos: tuple[float, float] | None = None
        self._hold_fired = False
        self._hold_timer = QtCore.QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(HOLD_MS)
        self._hold_timer.timeout.connect(self._on_hold_fired)

        # Controller callbacks: press_fn(px, py) -> took the press (trace),
        # trace_fn(px, py) updates the trace point, trace_end_fn() closes
        # it, click_fn(px, py) -> took a short click (selection, pins).
        self.press_fn: Callable[[float, float], bool] | None = None
        self.trace_fn: Callable[[float, float], None] | None = None
        self.trace_end_fn: Callable[[], None] | None = None
        self.click_fn: Callable[[float, float], bool] | None = None

        self.add_event_handler(self._on_wheel, "wheel")
        self.add_event_handler(self._on_pointer_down, "pointer_down")
        self.add_event_handler(self._on_pointer_move, "pointer_move")
        self.add_event_handler(self._on_pointer_up, "pointer_up")
        self.add_event_handler(self._on_double_click, "double_click")
        self.add_event_handler(self._on_resize, "resize")
        self.request_draw(self.draw)

    # -- public API used by the window and the controller ---------------------

    def set_dark(self, dark: bool) -> None:
        """Background, grid and label colors for a light or dark theme."""
        self._dark = dark
        self.request_draw()

    def set_display_options(
        self,
        options: scene2d.SceneOptions,
        text_scale: float,
        width_scale: float,
        same_scale: bool,
        lock_view: bool,
    ) -> None:
        """Push the plot settings into the canvas and redraw."""
        self.options = options
        self._text_scale = max(0.5, min(text_scale, 2.5))
        self._width_scale = max(0.5, min(width_scale, 3.0))
        self._same_scale = same_scale
        self._lock_view = lock_view
        if same_scale:
            self.view.force_same_scale()
        self.request_draw()

    # -- read access for the export writers -----------------------------------

    @property
    def text_scale(self) -> float:
        return self._text_scale

    @property
    def width_scale(self) -> float:
        return self._width_scale

    def theme_colors(self) -> dict:
        """Palette used for grid, axes and tick labels (light or dark)."""
        return self._colors()

    def reset_view(self) -> None:
        self.view.reset()
        self.view_changed.emit()
        self.request_draw()

    def apply_view(self, cx: float, cy: float, sx: float, sy: float) -> None:
        """Set camera from a saved document and redraw."""
        self.view.cx, self.view.cy = float(cx), float(cy)
        self.view.sx, self.view.sy = float(sx), float(sy)
        self.view_changed.emit()
        self.request_draw()

    def set_curves(self, specs: list[CurveSpec]) -> None:
        """Curve batches in world coordinates; redraws immediately."""
        self._curves = specs
        self.request_draw()

    def set_regions(self, specs: list[RegionSpec]) -> None:
        """Inequality regions (triangles, mask snapshots or shaders)."""
        self._regions = specs
        self.request_draw()

    def gpu_shader_rejected(self, source: str) -> bool:
        """True when the driver already refused this generated WGSL."""
        return self._shader_fills.rejected(source)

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

    def set_features(self, points: list[tuple[float, float]]) -> None:
        """Grey rings on the notable points (world coordinates)."""
        self._features = points
        self.request_draw()

    def set_feature_labels(self, labels: list[tuple[float, float, str]]) -> None:
        """Pinned coordinate labels (world x, y, text)."""
        self._feature_labels = labels
        self.request_draw()

    def feature_at(self, px: float, py: float) -> int | None:
        """Index of the notable point within ``FEATURE_PX`` of a press
        given in physical pixels, or ``None``."""
        if not self._features:
            return None
        pts = self.view.world_to_px(np.asarray(self._features, dtype=np.float64))
        d = np.linalg.norm(pts - np.array([px, py], dtype=np.float64), axis=1)
        best = int(np.argmin(d))
        limit = FEATURE_PX * self.get_pixel_ratio()
        return best if d[best] <= limit else None

    # -- event handlers ------------------------------------------------------

    def _on_resize(self, event: dict) -> None:
        self.request_draw()

    def _on_wheel(self, event: dict) -> None:
        if self._lock_view:
            return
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
        if self._same_scale:
            self.view.force_same_scale()
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_down(self, event: dict) -> None:
        x, y = float(event["x"]), float(event["y"])
        self._drag_last = (x, y)
        self._hold_press = (x, y)
        self._press_pos = (x, y)
        self._hold_fired = False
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
        if self._hold_timer.isActive() and self._hold_press is not None:
            moved = math.hypot(x - self._hold_press[0], y - self._hold_press[1])
            if moved <= HOLD_MOVE_PX:
                return  # holding still: keep the view fixed, a trace may start
            self._hold_timer.stop()  # clear drag intent: pan from here
        if self._drag_last is None or 1 not in event.get("buttons", ()) or self._lock_view:
            return
        self.view.pan((x - self._drag_last[0]) * ratio, (y - self._drag_last[1]) * ratio)
        self._drag_last = (x, y)
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_up(self, event: dict) -> None:
        self._hold_timer.stop()
        was_tracing = self._tracing
        if self._drag_handle is not None:
            self.handle_released.emit(self._drag_handle)
            self._drag_handle = None
        if self._tracing:
            self._tracing = False
            self._trace = None
            if self.trace_end_fn is not None:
                self.trace_end_fn()
            self.request_draw()
        if (
            self.click_fn is not None
            and self._drag_handle is None
            and not was_tracing
            and not self._hold_fired
            and self._press_pos is not None
        ):
            x, y = float(event["x"]), float(event["y"])
            if math.hypot(x - self._press_pos[0], y - self._press_pos[1]) <= HOLD_MOVE_PX:
                ratio = self.get_pixel_ratio()
                self.click_fn(x * ratio, y * ratio)
        self._press_pos = None
        self._drag_last = None

    def _on_double_click(self, event: dict) -> None:
        self.view.reset()
        self.view_changed.emit()
        self.request_draw()

    def _on_hold_fired(self) -> None:
        if self._hold_press is None or self.press_fn is None:
            return
        self._hold_fired = True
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

    def _colors(self) -> dict:
        return _DARK if self._dark else _LIGHT

    def _extra_labels(self, view: object, ratio: float) -> list[scene2d.Label]:
        labels: list[scene2d.Label] = []
        for wx, wy, text in self._point_labels:
            p = view.world_to_px(np.array([wx, wy]))
            labels.append(
                scene2d.Label(float(p[0]) / ratio + 8.0, float(p[1]) / ratio - 8.0,
                              text, scene2d.LEFT, scene2d.BOTTOM, scene2d.KIND_POINT)
            )
        if self._trace is not None and view is self.view:
            tx, ty, text = self._trace
            labels.append(
                scene2d.Label(tx / ratio + 10.0, ty / ratio - 10.0, text,
                              scene2d.LEFT, scene2d.BOTTOM, scene2d.KIND_TRACE)
            )
        for wx, wy, text in self._feature_labels:
            p = view.world_to_px(np.array([wx, wy]))
            labels.append(
                scene2d.Label(float(p[0]) / ratio + 10.0, float(p[1]) / ratio - 10.0,
                              text, scene2d.LEFT, scene2d.BOTTOM, scene2d.KIND_TRACE)
            )
        return labels

    def _draw_features(
        self,
        enc: GPUEncoder,
        texture: wgpu.GPUTexture,
        view: View2D,
        w_px: int,
        h_px: int,
    ) -> None:
        """Grey rings for notable points, drawn after curves and points."""
        if not self._features:
            return
        pts = view.world_to_px(np.asarray(self._features, dtype=np.float64))
        pts = pts[np.isfinite(pts).all(axis=1)]
        if pts.shape[0] == 0:
            return
        radius = FEATURE_RING_PX * self.get_pixel_ratio()
        steps = 24
        ang = np.linspace(0.0, 2.0 * math.pi, steps + 1)
        offsets = np.stack([np.cos(ang), np.sin(ang)], axis=1) * radius  # (s+1, 2)
        rings = pts[:, None, :] + offsets[None, :, :]  # (n, s+1, 2)
        segs = np.stack([rings[:, :-1], rings[:, 1:]], axis=2)  # (n, s, 2, 2)
        flat = segs.reshape(-1, 2, 2)
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            ]
        )
        self._lines.set_size(w_px, h_px)
        self._lines.draw(
            rp,
            np.ascontiguousarray(flat, np.float32),
            self._colors()["feature"],
            1.4 * self.get_pixel_ratio(),
        )
        rp.end()

    def draw(self) -> None:
        ratio = self._sync_size()
        colors = self._colors()
        scene = scene2d.build_scene(
            self.view, ratio, self.options, self._extra_labels(self.view, ratio)
        )
        texture = self.ctx.get_current_texture()
        self._render_target(
            texture, scene, self.view, ratio, colors, False, self._fmt
        )
        overlay_labels = [
            (label.x, label.y, label.text, label.halign, label.valign,
             colors["trace"] if label.kind == scene2d.KIND_TRACE else colors["tick"])
            for label in scene.labels
        ]
        self._overlay.set_labels(overlay_labels, self._text_scale)

    def _render_target(
        self,
        texture: wgpu.GPUTexture,
        scene: scene2d.Scene,
        view: View2D,
        ratio: float,
        colors: dict,
        transparent: bool,
        target_format: str,
    ) -> None:
        """Render one frame of ``scene`` into ``texture`` for camera ``view``.

        Shared by the window (current canvas texture) and the PNG export
        (offscreen texture, possibly a different format).  Render passes
        cannot nest: the target is opened again with load "load" between
        the grid pass and every following pass.
        """
        w_px, h_px = int(view.width_px), int(view.height_px)
        self._lines.begin_frame()
        self._composite.begin_frame()
        self._markers.begin_frame()
        self._fills.begin_frame()
        self._regions_gpu.begin_frame()
        self._shader_fills.begin_frame()
        self._composite.ensure_size(w_px, h_px)
        enc = self._device.create_command_encoder()

        clear = (0.0, 0.0, 0.0, 0.0) if transparent else colors["clear"]
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "load_op": "clear",
                    "store_op": "store",
                    "clear_value": clear,
                }
            ]
        )
        self._lines.set_size(w_px, h_px)
        self._lines.draw(rp, scene.minor, colors["minor"], MINOR_WIDTH_PX * self._width_scale)
        self._lines.draw(rp, scene.major, colors["major"], MAJOR_WIDTH_PX * self._width_scale)
        self._lines.draw(rp, scene.axes, colors["axis"], AXIS_WIDTH_PX * self._width_scale)
        rp.end()

        self._draw_regions(enc, texture, view, w_px, h_px, target_format)

        for spec in self._curves:
            prepared = self._prepare_curve(spec, view, w_px, h_px)
            if prepared is None:
                continue
            segs32, arc32 = prepared
            self._draw_curve(enc, texture, spec, segs32, arc32, view, w_px, h_px)

        self._draw_points(enc, texture, view, w_px, h_px)
        self._draw_features(enc, texture, view, w_px, h_px)
        self._device.queue.submit([enc.finish()])

    def _draw_regions(
        self,
        enc: GPUEncoder,
        texture: wgpu.GPUTexture,
        view: View2D,
        w_px: int,
        h_px: int,
        target_format: str,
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
        # Phase 12b: the per-pixel fill needs float32 precision; checked
        # every frame, below the threshold the CPU mask takes over.  The
        # shader maps pixels linearly: never on a logarithmic axis.
        precise = not (view.log_x or view.log_y) and region_precision_ok(
            view.sx, view.sy, view.bounds()
        )
        for index, spec in enumerate(self._regions):
            if spec.shader is not None and precise:
                params = spec.param_fn() if spec.param_fn is not None else ()
                drawn = self._shader_fills.draw(
                    rp,
                    spec.shader,
                    (view.cx, view.cy),
                    (view.sx, view.sy),
                    (w_px, h_px),
                    (*spec.color, spec.opacity),
                    params,
                    target_format,
                )
                if drawn:
                    continue
                # Refused by the driver: fall through to the CPU paths and
                # ask the controller once to resample with the CPU mask.
                if spec.shader not in self._fill_failed:
                    self._fill_failed.add(spec.shader)
                    if self.region_fill_failed is not None:
                        self.region_fill_failed()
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
                    view.axis_cx(),
                    view.axis_cy(),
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
        view: View2D,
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
            self._draw_point_spec(rp, spec, view)
        if self._trace is not None:
            tx, ty, _text = self._trace
            radius = 4.0 * self.get_pixel_ratio()
            self._markers.draw(
                rp, np.array([[tx, ty]], np.float32), 0, (0.13, 0.13, 0.16, 1.0), radius
            )
        rp.end()

    def _draw_point_spec(
        self, rp: GPURenderPassEncoder, spec: PointSpec, view: View2D
    ) -> None:
        pts_px = view.world_to_px(spec.points)  # (n, 2) float64 physical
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
            prepared = self._prepare_curve(spec.join, view, view.width_px, view.height_px)
            if prepared is not None:
                segs32, arc32 = prepared
                self._lines.set_size(view.width_px, view.height_px)
                self._lines.draw(
                    rp, segs32, (*spec.join.color, 1.0),
                    spec.join.width_px * self._width_scale,
                    arc32, spec.join.dash_on, spec.join.dash_off,
                )
        radius = max(spec.radius_px * self.get_pixel_ratio(), 2.0)
        self._markers.draw(rp, pts32, shape_id(spec.shape), color, radius)

    def _prepare_curve(
        self, spec: CurveSpec, view: View2D, w_px: int, h_px: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Pixel segments in float64, culling beyond one screen, then float32."""
        if spec.segs.size == 0:
            return None
        px = view.world_to_px(spec.segs)  # (n, 2, 2) float64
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
        view: View2D,
        w_px: int,
        h_px: int,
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
        width = spec.width_px * self._width_scale
        if spec.opacity >= 1.0:
            self._lines.draw(
                rp, segs32, (*spec.color, 1.0), width, arc32,
                spec.dash_on, spec.dash_off,
            )
            rp.end()
            return
        # Opaque into the offscreen texture, then the whole texture at the
        # requested opacity: joints between segments stay flat.
        op = self._composite.begin_pass(enc)
        self._lines.draw(
            op, segs32, (*spec.color, 1.0), width, arc32,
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

    # -- PNG export ------------------------------------------------------------

    def render_offscreen(self, width_px: int, height_px: int, ratio: float,
                         transparent: bool) -> QtGui.QImage:
        """Redraw the current scene into a ``width_px x height_px`` image.

        ``ratio`` is the export's logical-pixel ratio (the zoom multiplier):
        grid steps and label sizes stay the same on screen.  Returns an
        RGBA ``QImage``; tick labels are painted with QPainter over the
        pixels read back from the GPU.
        """
        limit = int(self._device.limits.get("max_texture_dimension_2d", 8192))
        width_px = max(16, min(int(width_px), limit))
        height_px = max(16, min(int(height_px), limit))
        view = self.view.clone_size(width_px, height_px)
        colors = self._colors()
        scene = scene2d.build_scene(view, ratio, self.options,
                                    self._extra_labels(view, ratio))
        texture = self._device.create_texture(
            label="export",
            size=(width_px, height_px, 1),
            sample_count=1,
            dimension="2d",
            format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        self._render_target(
            texture, scene, view, ratio, colors, transparent, "rgba8unorm"
        )

        bytes_per_row = ((width_px * 4) + 255) // 256 * 256  # wgpu copy align
        buffer = self._device.create_buffer(
            size=bytes_per_row * height_px,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
        )
        enc = self._device.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {
                "buffer": buffer,
                "bytes_per_row": bytes_per_row,
                "rows_per_image": height_px,
            },
            (width_px, height_px, 1),
        )
        self._device.queue.submit([enc.finish()])
        buffer.map_sync("READ")
        try:
            raw = bytes(buffer.read_mapped())
        finally:
            buffer.unmap()
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height_px, bytes_per_row)
        pixels = np.ascontiguousarray(pixels[:, : width_px * 4].reshape(height_px, width_px, 4))
        image = QtGui.QImage(pixels.tobytes(), width_px, height_px,
                             QtGui.QImage.Format.Format_RGBA8888).copy()
        painter = QtGui.QPainter(image)
        font = painter.font()
        font.setPixelSize(max(6, round(_LABEL_PX * self._text_scale * ratio)))
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        for label in scene.labels:
            text = label.text
            tw = metrics.horizontalAdvance(text)
            th = metrics.height()
            left = {0: label.x, 1: label.x - tw / 2.0, 2: label.x - tw}[label.halign]
            top = {0: label.y, 1: label.y - th / 2.0, 2: label.y - th}[label.valign]
            color = (colors["trace"] if label.kind == scene2d.KIND_TRACE
                     else colors["tick"])
            painter.setPen(color)
            painter.drawText(
                QtCore.QRectF(left * ratio, top * ratio, tw, th), 0, text
            )
        painter.end()
        return image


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
