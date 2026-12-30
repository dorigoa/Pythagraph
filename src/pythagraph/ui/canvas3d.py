"""Interactive 3D scene widget: orbital camera, box, surfaces, curves.

Drag rotates the camera, Shift+drag pans the box, the wheel scales the
box about its center, double click resets everything, and the keys
``f``/``l``/``a`` jump to the front, side and top views.  Releasing a
fast rotation leaves a short inertia spin (switchable from the Vista
menu).  Rotation moves only the camera — the geometry stays on the GPU
and the frame is redrawn from the new matrix; panning and zooming
change the box limits and emit ``view_changed`` so the controller
resamples.

Drawing goes through one render pass with 4x multisampling: the pass
writes into an internal sample_count=4 texture and resolves into the
current canvas texture (``rendercanvas`` configures the context without
MSAA, so the extra textures are ours to manage).  A depth32float
texture with the same sample count is recreated on every resize.

When the widget is hidden (the stacked window shows the 2D canvas)
``draw`` returns without touching the GPU.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

# PySide6 must be imported before rendercanvas.qt.
from PySide6 import QtCore, QtGui, QtWidgets

if TYPE_CHECKING:
    import wgpu

import numpy as np
import wgpu
from rendercanvas.qt import QRenderWidget

from ..render.box3d import build_box3d
from ..render.gpu import get_adapter, get_device
from ..render.lines3d import Line3DRenderer, Line3DSpec, Point3DRenderer, Point3DSpec
from ..render.mesh3d import SurfaceRenderer, SurfaceSpec
from ..render.view3d import ZOOM_RATE, View3D
from .canvas2d import _LabelOverlay

EDGE_W_PX = 1.3
GRID_W_PX = 1.0
AXIS_W_PX = 1.8
TICK_W_PX = 1.4
CURVE_W_PX = 2.4

INERTIA_MS = 16
INERTIA_DECAY = 0.93
INERTIA_MIN_PX = 3.0  # release faster than this (px per move) to keep spinning

MSAA_SAMPLES = 4  # on-screen sample count; the offscreen PNG renders at 1

_LIGHT = {
    "clear": (0.973, 0.973, 0.98, 1.0),
    "grid": (0.72, 0.72, 0.77, 0.75),
    "edge": (0.35, 0.35, 0.42, 1.0),
    "axis_x": (0.78, 0.24, 0.24, 1.0),
    "axis_y": (0.20, 0.55, 0.28, 1.0),
    "axis_z": (0.22, 0.38, 0.80, 1.0),
    "tick": QtGui.QColor(90, 90, 95),
}
_DARK = {
    "clear": (0.10, 0.10, 0.12, 1.0),
    "grid": (0.32, 0.32, 0.38, 0.8),
    "edge": (0.62, 0.62, 0.70, 1.0),
    "axis_x": (0.95, 0.45, 0.42, 1.0),
    "axis_y": (0.42, 0.80, 0.50, 1.0),
    "axis_z": (0.45, 0.62, 0.98, 1.0),
    "tick": QtGui.QColor(170, 170, 178),
}


class Canvas3D(QRenderWidget):
    """The 3D box: surfaces, curves and points around an orbital camera."""

    #: Box limits changed (pan, zoom, reset): geometry must be resampled.
    view_changed = QtCore.Signal()
    #: A camera interaction started/ended: the controller samples coarse
    #: while dragging and refines after it stops.
    interaction = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent, update_mode="ondemand")
        adapter = get_adapter()
        assert adapter is not None  # checked in __main__ before any window
        self._device = get_device()
        self.ctx = self.get_wgpu_context()
        self._fmt = self.ctx.get_preferred_format(adapter).removesuffix("-srgb")
        self.ctx.configure(device=self._device, format=self._fmt)
        self._surfaces = SurfaceRenderer(self._device, self._fmt)
        self._lines = Line3DRenderer(self._device, self._fmt)
        self._points = Point3DRenderer(self._device, self._fmt)

        width_px, height_px = self.get_physical_size()
        self.view = View3D(width_px, height_px)
        self._overlay = _LabelOverlay(self)

        self._surface_specs: list[SurfaceSpec] = []
        self._curve_specs: list[Line3DSpec] = []
        self._point_specs: list[Point3DSpec] = []
        self._dark = False
        self._text_scale = 1.0
        self._width_scale = 1.0
        self._show_grid = True
        self._show_numbers = True

        self._msaa: wgpu.GPUTexture | None = None
        self._depth: wgpu.GPUTexture | None = None
        self._tex_size: tuple[int, int] = (0, 0)

        self._drag_last: tuple[float, float] | None = None
        self._shift_drag = False
        self._spin = (0.0, 0.0)  # inertia velocity, radians per tick
        self._inertia = True
        self._spin_timer = QtCore.QTimer(self)
        self._spin_timer.setInterval(INERTIA_MS)
        self._spin_timer.timeout.connect(self._spin_tick)

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.add_event_handler(self._on_wheel, "wheel")
        self.add_event_handler(self._on_pointer_down, "pointer_down")
        self.add_event_handler(self._on_pointer_move, "pointer_move")
        self.add_event_handler(self._on_pointer_up, "pointer_up")
        self.add_event_handler(self._on_double_click, "double_click")
        self.add_event_handler(self._on_resize, "resize")
        self.request_draw(self.draw)

    # -- public API ---------------------------------------------------------------

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.request_draw()

    def set_display_options(self, text_scale: float, width_scale: float) -> None:
        self._text_scale = max(0.5, min(text_scale, 2.5))
        self._width_scale = max(0.5, min(width_scale, 3.0))
        self.request_draw()

    def set_grid_visible(self, visible: bool) -> None:
        self._show_grid = visible
        self.request_draw()

    def set_numbers_visible(self, visible: bool) -> None:
        self._show_numbers = visible
        self.request_draw()

    @property
    def text_scale(self) -> float:
        return self._text_scale

    @property
    def width_scale(self) -> float:
        return self._width_scale

    def theme_colors(self) -> dict:
        return _DARK if self._dark else _LIGHT

    def set_inertia(self, enabled: bool) -> None:
        self._inertia = enabled
        if not enabled:
            self._spin_timer.stop()
            self._spin = (0.0, 0.0)

    def set_surfaces(self, specs: list[SurfaceSpec]) -> None:
        self._surface_specs = specs
        self.request_draw()

    def set_curves(self, specs: list[Line3DSpec]) -> None:
        self._curve_specs = specs
        self.request_draw()

    def set_points(self, specs: list[Point3DSpec]) -> None:
        self._point_specs = specs
        self.request_draw()

    def reset_view(self) -> None:
        self.view.reset()
        self._spin = (0.0, 0.0)
        self._spin_timer.stop()
        self.view_changed.emit()
        self.request_draw()

    def apply_view(self, state: dict[str, float]) -> None:
        """Restore camera and box from a saved document."""
        self.view.apply_state(state)
        self.view_changed.emit()
        self.request_draw()

    def set_preset(self, name: str) -> None:
        """Preset camera angles: ``front``, ``side``, ``top``."""
        if name == "front":
            self.view.set_view(-math.pi / 2.0, 0.0)
        elif name == "side":
            self.view.set_view(0.0, 0.0)
        elif name == "top":
            self.view.set_view(self.view.azimuth, 1.5)
        self._spin = (0.0, 0.0)
        self._spin_timer.stop()
        self.request_draw()

    # -- events ---------------------------------------------------------------------

    def _on_resize(self, event: dict) -> None:
        self.request_draw()

    def _on_wheel(self, event: dict) -> None:
        dy = float(event.get("dy", 0.0))
        if dy == 0.0:
            return
        self.view.zoom(math.exp(-dy * ZOOM_RATE))
        # Coarse while the wheel keeps spinning, fine once it rests.
        self.interaction.emit(True)
        self.interaction.emit(False)
        self.view_changed.emit()
        self.request_draw()

    def _on_pointer_down(self, event: dict) -> None:
        self._drag_last = (float(event["x"]), float(event["y"]))
        self._shift_drag = "Shift" in event.get("modifiers", ())
        self._spin = (0.0, 0.0)
        self._spin_timer.stop()
        self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        self.interaction.emit(True)

    def _on_pointer_move(self, event: dict) -> None:
        if self._drag_last is None or 1 not in event.get("buttons", ()):
            return
        x, y = float(event["x"]), float(event["y"])
        ratio = self.get_pixel_ratio()
        dx, dy = (x - self._drag_last[0]) * ratio, (y - self._drag_last[1]) * ratio
        self._drag_last = (x, y)
        shift = "Shift" in event.get("modifiers", ()) or self._shift_drag
        if shift:
            self.view.pan(dx, dy)
            self.view_changed.emit()
        else:
            self.view.orbit(dx, dy)
            self._spin = (dx, dy)  # last move, in physical pixels per event
        self.request_draw()

    def _on_pointer_up(self, event: dict) -> None:
        self._drag_last = None
        self._shift_drag = False
        self.interaction.emit(False)
        if self._inertia and math.hypot(*self._spin) > INERTIA_MIN_PX:
            self._spin_timer.start()

    def _spin_tick(self) -> None:
        vx, vy = self._spin
        self.view.orbit(vx, vy)
        self._spin = (vx * INERTIA_DECAY, vy * INERTIA_DECAY)
        if math.hypot(*self._spin) < 0.3:
            self._spin_timer.stop()
        self.request_draw()

    def _on_double_click(self, event: dict) -> None:
        self.reset_view()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == QtCore.Qt.Key.Key_F:
            self.set_preset("front")
        elif key == QtCore.Qt.Key.Key_L:
            self.set_preset("side")
        elif key == QtCore.Qt.Key.Key_A:
            self.set_preset("top")
        else:
            super().keyPressEvent(event)

    # -- drawing -----------------------------------------------------------------------

    def _colors(self) -> dict:
        return _DARK if self._dark else _LIGHT

    def _sync_size(self) -> float:
        ratio = self.get_pixel_ratio()
        width_px, height_px = self.get_physical_size()
        if (width_px, height_px) != (self.view.width_px, self.view.height_px):
            self.view.resize(width_px, height_px)
            self.view_changed.emit()
        logical_w, logical_h = self.get_logical_size()
        self._overlay.setGeometry(0, 0, int(logical_w), int(logical_h))
        self._overlay.raise_()
        return ratio

    def _set_samples(self, count: int) -> None:
        """Match the pipelines to the sample count of the pass."""
        for renderer in (self._surfaces, self._lines, self._points):
            renderer.set_sample_count(count)

    def _ensure_textures(self, w_px: int, h_px: int) -> None:
        if self._tex_size == (w_px, h_px) and self._msaa is not None:
            return
        self._msaa = self._device.create_texture(
            label="msaa3d",
            size=(w_px, h_px, 1),
            sample_count=MSAA_SAMPLES,
            dimension="2d",
            format=self._fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self._depth = self._device.create_texture(
            label="depth3d",
            size=(w_px, h_px, 1),
            sample_count=MSAA_SAMPLES,
            dimension="2d",
            format=wgpu.TextureFormat.depth32float,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self._tex_size = (w_px, h_px)

    def draw(self) -> None:
        if not self.isVisible():
            return
        ratio = self._sync_size()
        w_px, h_px = int(self.view.width_px), int(self.view.height_px)
        self._ensure_textures(w_px, h_px)
        self._set_samples(MSAA_SAMPLES)
        colors = self._colors()
        scene = build_box3d(self.view, ratio, self._show_grid, self._show_numbers)
        texture = self.ctx.get_current_texture()
        enc = self._device.create_command_encoder()
        assert self._msaa is not None and self._depth is not None
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": self._msaa.create_view(),
                    "resolve_target": texture.create_view(),
                    "load_op": "clear",
                    "store_op": "discard",
                    "clear_value": colors["clear"],
                }
            ],
            depth_stencil_attachment={
                "view": self._depth.create_view(),
                "depth_load_op": "clear",
                "depth_store_op": "discard",
                "depth_clear_value": 1.0,
            },
        )
        self._draw_into(rp, w_px, h_px, ratio, colors, scene)
        rp.end()
        self._device.queue.submit([enc.finish()])
        overlay = [
            (lb.x, lb.y, lb.text, lb.halign, lb.valign, colors["tick"])
            for lb in scene.labels
        ]
        self._overlay.set_labels(overlay, self._text_scale)

    def _draw_into(self, rp, w_px: int, h_px: int, ratio: float, colors: dict,
                   scene) -> None:
        cam = self.view.camera_uniform()
        for renderer in (self._surfaces, self._lines, self._points):
            renderer.begin_frame()
        self._lines.set_size(w_px, h_px)
        self._points.set_size(w_px, h_px)
        self._surfaces.set_camera(cam)
        self._lines.set_camera(cam)
        self._points.set_camera(cam)
        for spec in self._surface_specs:
            self._surfaces.draw(rp, spec)
        ws = self._width_scale * ratio
        self._lines.draw(rp, Line3DSpec(scene.grid, colors["grid"], GRID_W_PX * ws))
        self._lines.draw(rp, Line3DSpec(scene.axes, colors["edge"], AXIS_W_PX * ws))
        self._lines.draw(rp, Line3DSpec(scene.edges, colors["edge"], EDGE_W_PX * ws))
        self._lines.draw(rp, Line3DSpec(scene.ticks, colors["edge"], TICK_W_PX * ws))
        for spec in self._curve_specs:
            self._lines.draw(
                rp,
                Line3DSpec(spec.segs, spec.color, max(spec.width_px, CURVE_W_PX) * ws),
            )
        for spec in self._point_specs:
            self._points.draw(
                rp,
                Point3DSpec(spec.pts, spec.color, max(spec.radius_px, 3.0) * ratio),
            )

    # -- PNG export -----------------------------------------------------------------------

    def render_offscreen(self, width_px: int, height_px: int, ratio: float,
                         transparent: bool) -> QtGui.QImage:
        """Redraw the scene at an arbitrary size into an RGBA ``QImage``."""
        limit = int(self._device.limits.get("max_texture_dimension_2d", 8192))
        width_px = max(16, min(int(width_px), limit))
        height_px = max(16, min(int(height_px), limit))
        view = self.view.clone_size(width_px, height_px)
        saved = self.view
        self.view = view
        try:
            self._set_samples(1)
            colors = self._colors()
            scene = build_box3d(view, ratio, self._show_grid, self._show_numbers)
            texture = self._device.create_texture(
                label="export3d",
                size=(width_px, height_px, 1),
                sample_count=1,
                dimension="2d",
                format="rgba8unorm",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            )
            depth = self._device.create_texture(
                label="export3d_depth",
                size=(width_px, height_px, 1),
                sample_count=1,
                dimension="2d",
                format=wgpu.TextureFormat.depth32float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            enc = self._device.create_command_encoder()
            rp = enc.begin_render_pass(
                color_attachments=[
                    {
                        "view": texture.create_view(),
                        "load_op": "clear",
                        "store_op": "store",
                        "clear_value": (0.0, 0.0, 0.0, 0.0) if transparent
                        else colors["clear"],
                    }
                ],
                depth_stencil_attachment={
                    "view": depth.create_view(),
                    "depth_load_op": "clear",
                    "depth_store_op": "discard",
                    "depth_clear_value": 1.0,
                },
            )
            self._draw_into(rp, width_px, height_px, ratio, colors, scene)
            rp.end()
            bytes_per_row = ((width_px * 4) + 255) // 256 * 256
            buffer = self._device.create_buffer(
                size=bytes_per_row * height_px,
                usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
            )
            enc.copy_texture_to_buffer(
                {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
                {"buffer": buffer, "bytes_per_row": bytes_per_row,
                 "rows_per_image": height_px},
                (width_px, height_px, 1),
            )
            self._device.queue.submit([enc.finish()])
            buffer.map_sync("READ")
            try:
                raw = bytes(buffer.read_mapped())
            finally:
                buffer.unmap()
        finally:
            self.view = saved
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height_px, bytes_per_row)
        pixels = np.ascontiguousarray(
            pixels[:, : width_px * 4].reshape(height_px, width_px, 4)
        )
        image = QtGui.QImage(pixels.tobytes(), width_px, height_px,
                             QtGui.QImage.Format.Format_RGBA8888).copy()
        painter = QtGui.QPainter(image)
        font = painter.font()
        font.setPixelSize(max(6, round(12 * self._text_scale * ratio)))
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        painter.setPen(colors["tick"])
        for label in scene.labels:
            tw = metrics.horizontalAdvance(label.text)
            th = metrics.height()
            left = {0: label.x, 1: label.x - tw / 2.0, 2: label.x - tw}[label.halign]
            top = {0: label.y, 1: label.y - th / 2.0, 2: label.y - th}[label.valign]
            painter.drawText(QtCore.QRectF(left * ratio, top * ratio, tw, th), 0,
                             label.text)
        painter.end()
        return image
