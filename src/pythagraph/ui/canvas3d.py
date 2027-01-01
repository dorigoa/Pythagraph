"""Interactive 3D scene widget: orbital camera, box, surfaces, curves.

Drag rotates the camera, Shift+drag pans the box, the wheel scales the
box about its center, double click resets everything, and the keys
``f``/``l``/``a`` jump to the front, side and top views.  Releasing a
fast rotation leaves a short inertia spin (switchable from the Vista
menu).  Rotation moves only the camera — the geometry stays on the GPU
and the frame is redrawn from the new matrix; panning and zooming
change the box limits and emit ``view_changed`` so the controller
resamples.

The GPU work lives in :mod:`.canvas3d_gpu` (opaque multisample pass,
order-independent transparency, composition); this widget keeps the
camera, the input, the spec lists and the section plane.  With a section
plane active (menu Vista), Ctrl+drag slides it along its normal and the
controller highlights the intersection curves (``section_moved``).
"""

from __future__ import annotations

import math
import traceback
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
from ..render.lines3d import Line3DSpec, Point3DSpec
from ..render.mesh3d import SurfaceSpec
from ..render.view3d import ZOOM_RATE, View3D
from .canvas2d import _LabelOverlay
from .canvas3d_gpu import MSAA_SAMPLES, Frame3D, Scene3DGpu

INERTIA_MS = 16
INERTIA_DECAY = 0.93
INERTIA_MIN_PX = 3.0  # release faster than this (px per move) to keep spinning

PLANE_COLOR = (0.90, 0.55, 0.15)  # section plane tint (phase 11)
PLANE_OPACITY = 0.12
PLANE_WIDTH_PX = 1.6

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
    #: The section plane changed (``axis`` in "none"/"x"/"y"/"z``).
    section_moved = QtCore.Signal(str, float)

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
        self._gpu = Scene3DGpu(self._device, self._fmt)

        width_px, height_px = self.get_physical_size()
        self.view = View3D(width_px, height_px)
        self._overlay = _LabelOverlay(self)

        self._surface_specs: list[SurfaceSpec] = []
        self._transparent_specs: list[SurfaceSpec] = []
        self._curve_specs: list[Line3DSpec] = []
        self._point_specs: list[Point3DSpec] = []
        self._dark = False
        self._text_scale = 1.0
        self._width_scale = 1.0
        self._show_grid = True
        self._show_numbers = True

        self._section_axis = "none"
        self._section_t = 0.5
        self._section_drag = False
        self._oit_ok = True  # flipped off if the OIT pass fails at runtime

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

    def set_transparent(self, specs: list[SurfaceSpec]) -> None:
        self._transparent_specs = specs
        self.request_draw()

    def set_curves(self, specs: list[Line3DSpec]) -> None:
        self._curve_specs = specs
        self.request_draw()

    def set_points(self, specs: list[Point3DSpec]) -> None:
        self._point_specs = specs
        self.request_draw()

    # -- section plane ----------------------------------------------------------------

    @property
    def section_axis(self) -> str:
        return self._section_axis

    @property
    def section_t(self) -> float:
        return self._section_t

    def set_section(self, axis: str, t: float | None = None) -> None:
        """Activate (``x``/``y``/``z``) or deactivate (``none``) the
        section plane; ``t`` in [0, 1] along the axis (kept when None)."""
        self._section_axis = axis if axis in ("x", "y", "z") else "none"
        if t is not None:
            self._section_t = float(min(max(t, 0.0), 1.0))
        self.request_draw()
        self.section_moved.emit(self._section_axis, self._section_t)

    def _plane_specs(self) -> tuple[SurfaceSpec | None, Line3DSpec | None]:
        """The translucent quad and the outline of the section plane, in
        cube coordinates."""
        if self._section_axis == "none":
            return None, None
        k = {"x": 0, "y": 1, "z": 2}[self._section_axis]
        c = 2.0 * self._section_t - 1.0
        free = [i for i in range(3) if i != k]
        corners = np.zeros((4, 3), dtype=np.float32)
        for n, (a, b) in enumerate(((0, 0), (0, 1), (1, 1), (1, 0))):
            corners[n, k] = c
            corners[n, free[0]] = -1.0 + 2.0 * a
            corners[n, free[1]] = -1.0 + 2.0 * b
        nrm = np.zeros((4, 3), dtype=np.float32)
        nrm[:, k] = 1.0
        idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        col = np.tile(np.asarray(PLANE_COLOR, np.float32), (4, 1))
        fill = SurfaceSpec(
            pos=corners, nrm=nrm, col=col, idx=idx, color=PLANE_COLOR,
            opacity=PLANE_OPACITY,
        )
        segs = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
        outline = Line3DSpec(segs, (*PLANE_COLOR, 0.9), PLANE_WIDTH_PX)
        return fill, outline

    def _move_section(self, dx: float, dy: float) -> None:
        """Ctrl+drag: slide the plane along its normal, projected on screen."""
        k = {"x": 0, "y": 1, "z": 2}[self._section_axis]
        axis_vec = np.zeros(3)
        axis_vec[k] = 1.0
        center = self.view.center()
        reach = self.view.half_extents()[k]
        p0 = center - axis_vec * reach
        p1 = center + axis_vec * reach
        px0, _, v0 = self.view.project(p0[None, :])
        px1, _, v1 = self.view.project(p1[None, :])
        if not (bool(v0[0]) and bool(v1[0])):
            return
        d = px1[0] - px0[0]
        den = float(d @ d)
        if den < 1e-9:
            return  # the axis points at the camera: nothing to grab
        self._section_t = float(
            min(max(self._section_t + (dx * d[0] + dy * d[1]) / den, 0.0), 1.0)
        )
        self.request_draw()
        self.section_moved.emit(self._section_axis, self._section_t)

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
        modifiers = event.get("modifiers", ())
        self._shift_drag = "Shift" in modifiers
        self._section_drag = (
            self._section_axis != "none" and "Control" in modifiers
        )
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
        if self._section_drag:
            self._move_section(dx, dy)
            return
        shift = "Shift" in event.get("modifiers", ()) or self._shift_drag
        if shift:
            self.view.pan(dx, dy)
            self.view_changed.emit()
        else:
            self.view.orbit(dx, dy)
            self._spin = (dx, dy)  # last move, in physical pixels per event
        self.request_draw()

    def _on_pointer_up(self, event: dict) -> None:
        was_section_drag = self._section_drag
        self._drag_last = None
        self._shift_drag = False
        self._section_drag = False
        self.interaction.emit(False)
        if not was_section_drag and self._inertia and math.hypot(*self._spin) > INERTIA_MIN_PX:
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

    def _frame(self, scene) -> Frame3D:
        fill, outline = self._plane_specs()
        transparent = ([fill] if fill is not None else []) + self._transparent_specs
        curves = list(self._curve_specs)
        if outline is not None:
            curves.append(outline)
        return Frame3D(
            colors=self._colors(), scene=scene, surfaces=self._surface_specs,
            transparent=transparent, curves=curves, points=self._point_specs,
        )

    def _render_once(self, w_px: int, h_px: int, ratio: float, frame: Frame3D) -> None:
        texture = self.ctx.get_current_texture()
        enc = self._device.create_command_encoder()
        self._gpu.render(enc, texture, w_px, h_px, ratio, self.view, frame)
        self._device.queue.submit([enc.finish()])

    def draw(self) -> None:
        if not self.isVisible():
            return
        ratio = self._sync_size()
        w_px, h_px = int(self.view.width_px), int(self.view.height_px)
        scene = build_box3d(self.view, ratio, self._show_grid, self._show_numbers)
        frame = self._frame(scene)
        self._gpu.set_sample_count(MSAA_SAMPLES)
        try:
            self._render_once(w_px, h_px, ratio, frame)
        except Exception:
            if not self._oit_ok:
                raise
            # The OIT pass failed at run time on this adapter even though
            # the startup probe accepted it (for example an unsupported
            # MSAA resolve of the accumulation textures).  Print the
            # traceback once, degrade to plain alpha blending and redraw.
            self._oit_ok = False
            self._gpu.transparent.supports_msaa = False
            traceback.print_exc()
            self._render_once(w_px, h_px, ratio, frame)
        colors = self._colors()
        overlay = [
            (lb.x, lb.y, lb.text, lb.halign, lb.valign, colors["tick"])
            for lb in scene.labels
        ]
        self._overlay.set_labels(overlay, self._text_scale)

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
            self._gpu.set_sample_count(1)
            scene = build_box3d(view, ratio, self._show_grid, self._show_numbers)
            frame = self._frame(scene)
            pixels = self._gpu.render_texture(
                width_px, height_px, ratio, view, frame, transparent
            )
        finally:
            self.view = saved
            self._gpu.set_sample_count(MSAA_SAMPLES)
        image = QtGui.QImage(pixels.tobytes(), width_px, height_px,
                             QtGui.QImage.Format.Format_RGBA8888).copy()
        painter = QtGui.QPainter(image)
        font = painter.font()
        font.setPixelSize(max(6, round(12 * self._text_scale * ratio)))
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        painter.setPen(self._colors()["tick"])
        for label in scene.labels:
            tw = metrics.horizontalAdvance(label.text)
            th = metrics.height()
            left = {0: label.x, 1: label.x - tw / 2.0, 2: label.x - tw}[label.halign]
            top = {0: label.y, 1: label.y - th / 2.0, 2: label.y - th}[label.valign]
            painter.drawText(QtCore.QRectF(left * ratio, top * ratio, tw, th), 0,
                             label.text)
        painter.end()
        return image