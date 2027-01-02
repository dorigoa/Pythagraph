"""Glues document, workspace, background computation and canvas together.

The panel edits the ``Document``; the document feeds the ``Workspace``;
drawable lines are snapshotted into jobs and computed in a single worker
thread (:mod:`.compute`).  While the worker runs, the canvas keeps drawing
the previous geometry transformed with the new view, so panning and zooming
stay fluid.  Typing refreshes 60 ms after the last key; view changes
resubmit sampling after a short debounce.

The controller also handles the two canvas interactions that need the
math: dragging points whose coordinates are literals or sliders, and the
trace that follows the cursor along a curve, recomputed with the function
at every move.
"""

from __future__ import annotations

import math
import re
import sys
import time
import traceback
from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..codegen.wgsl import (
    CompiledShader,
    Unsupported,
    compile_condition,
    compile_expr,
    uniform_values,
)
from ..core import builtins
from ..core.ast import (
    Binary,
    Equation,
    Name,
    Node,
    Num,
    Point,
    Regression,
    Restrict,
    Unary,
    walk,
)
from ..core.classify import LineKind
from ..core.document import (
    Document,
    GraphSettings,
    ExpressionItem,
    LineStyle,
    SliderSpec,
    TableColumn,
    TableItem,
)
from ..core.errors import MathError
from ..core.latex_in import parse_latex
from ..core.printer import to_text
from ..core.regression import strip_restrictions
from ..core.tables import split_header
from ..core.values import (
    KIND_COLOR,
    KIND_FUNCTION,
    KIND_GEOMETRY,
    KIND_NUMBER,
    KIND_POINT,
    StatPlotSpec,
    Value,
    expect_number,
    expect_statplot,
)
from ..core.workspace import LineInfo, Workspace
from ..render import grid2d
from ..render.fill2d import RegionSpec, region_precision_ok
from ..render.gpu import get_adapter, get_device
from ..render.shader_check import check_shader
from ..render.lines2d import CurveSpec
from ..render.points2d import PointSpec
from ..render.scene2d import SceneOptions
from ..sampling.features import Feature
from ..sampling.geometry import geometry_segments
from ..sampling.implicit3d import COARSE_CELLS
from ..sampling.regions import mask_grid
from ..sampling.triangulate import triangulate_polygon
from . import gpu_bridge, strings, theme
from .canvas2d import Canvas2D, Handle
from .canvas3d import Canvas3D
from .controller3d import DRAWABLE3D, Controller3D
from .compute import (
    FEATURE_ID_BASE,
    ComputeWorker,
    _atomic_comparisons,
    _condition_fn,
    _explicit_form,
    _find_equation,
    _globals_snapshot,
    _inline_variables,
    _var_nodes,
    CurveResult,
    ImplicitResult,
    PointResult,
    RegionResult,
    RegressionResult,
    TraceInfo,
    build_feature_job,
    build_job,
    eval_text,
)
from .compute3d import GRID_FINE, _grid3_fn, _unwrap_plot_node
from .history import History
from .panel_api import PanelApi
from .style_popup import PALETTE, parse_hex

DEBOUNCE_MS = 60
VIEW_DEBOUNCE_MS = 60
FINE_DELAY_MS = 180  # quiet time after a drag before sampling at 1 px
PLAY_INTERVAL_MS = 16
PLAY_RUN_SECONDS = 3.0  # a speed-1 slider takes min -> max in 3 s
MAX_FILLED_POLYGON = 2000
REGION_OPACITY = 0.25  # fill opacity of inequality regions
DEGENERATE_DOT_PX = 2.5  # radius of isolated degenerate solutions

DRAWABLE = {
    LineKind.EXPLICIT_Y,
    LineKind.EXPLICIT_X,
    LineKind.FUNCTION_DEF,
    LineKind.PARAMETRIC,
    LineKind.POLAR,
    LineKind.POINT,
    LineKind.IMPLICIT,
    LineKind.INEQUALITY,
    LineKind.REGRESSION,
    LineKind.DISTRIBUTION,
    LineKind.STAT_PLOT,
    # Phase 14a: geometric objects (also in the plane for the unnamed
    # ``segment``/``vector`` rows, which classify as SEGMENT_3D).
    LineKind.GEOMETRY,
    LineKind.SEGMENT_3D,
}
# Rows computed on the interface thread with ``ws.value``: the geometry
# of an object is cheap and must follow the mouse (phase 14a).
_GEOMETRY_KINDS = {LineKind.GEOMETRY, LineKind.SEGMENT_3D}
MAX_TABLE_HANDLES = 500  # draggable points per plotted table column
# Rows whose sampling grids may run on the GPU (phase 12c): «Calcolo
# della riga…» reports their real state, not just the translation.
_GRID_ROWS = {
    LineKind.SURFACE_Z,
    LineKind.SURFACE_Y,
    LineKind.SURFACE_X,
    LineKind.IMPLICIT,
    LineKind.IMPLICIT_3D,
    LineKind.INEQUALITY_3D,
}
_TRACE_KINDS = {
    LineKind.EXPLICIT_Y,
    LineKind.EXPLICIT_X,
    LineKind.PARAMETRIC,
    LineKind.POLAR,
}
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class Controller(QtCore.QObject):
    """Owns the application state below the window."""

    #: The document changed since the last save (title asterisk, autosave).
    document_modified = QtCore.Signal()

    #: The plane/space mode changed: the window swaps the stacked canvases.
    mode_changed = QtCore.Signal(str)

    def __init__(
        self,
        document: Document,
        workspace: Workspace,
        panel: PanelApi,
        canvas: Canvas2D,
        canvas3d: Canvas3D | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.doc = document
        self.ws = workspace
        self.panel = panel
        self.canvas = canvas
        self.canvas3d = canvas3d
        self.history = History()
        self._restoring = False  # undo/redo: rows update without new steps
        self._dark = False
        self._slider_group: int | None = None  # slider id while dragging

        self._specs: dict[int, list[CurveSpec]] = {}
        self._point_specs: dict[int, PointSpec] = {}
        self._regions: dict[int, RegionSpec] = {}
        self._geoms: dict[int, object] = {}
        self._coarse = False  # dragging: implicit cells of 2 px instead of 1
        # Phase 12b: «Accelerazione del calcolo» (QSettings, not the
        # document): True evaluates general 2D inequalities per pixel.
        self._region_accel_auto = True
        self._traces: dict[int, TraceInfo] = {}
        self._handles: dict[object, Handle] = {}
        self._labels: list[tuple[float, float, str]] = []
        self._seq: dict[int, int] = {}
        self._color_index = 0
        self._play_dirs: dict[int, int] = {}
        self._play_last = 0.0

        self._worker = ComputeWorker(self)
        self._worker.result_ready.connect(self._on_result)
        # Phase 12c: the GPU bridge lives on this thread (the device is
        # used from a single thread); the workers ferry requests to it.
        gpu_bridge.get_bridge(self)
        gpu_bridge.set_grid_accel(self._region_accel_auto)

        # Phase 10: the 3D companion owns the second canvas; both modes
        # share this worker so "newest per line" spans the two views.
        self._c3d: Controller3D | None = None
        if canvas3d is not None:
            self._c3d = Controller3D(self.doc, self.ws, panel, canvas3d,
                                     self._worker, parent=self)
        self._last_mode = self.doc.mode

        self._trace_id: int | None = None
        self._trace_grid_px: np.ndarray | None = None  # cached for nearest-t
        self._trace_t: np.ndarray | None = None

        # Phase 9: notable points, the selected (last traced) curve and the
        # coordinate labels pinned with a click.
        self._features: dict[int, list[Feature]] = {}
        self._feature_seq: dict[int, int] = {}
        self._pins: dict[int, list[tuple[float, float, str]]] = {}
        self._selected_id: int | None = None
        self._drag_modes: tuple[object, object] | None = None
        self._drag_modes_map: dict[int, tuple[object, object]] = {}

        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._sync_workspace)

        self._view_timer = QtCore.QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.timeout.connect(self._resample_all)

        self._fine_timer = QtCore.QTimer(self)
        self._fine_timer.setSingleShot(True)
        self._fine_timer.timeout.connect(self._go_fine)

        self._draw_timer = QtCore.QTimer(self)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.timeout.connect(self._emit)

        self._play_timer = QtCore.QTimer(self)
        self._play_timer.setInterval(PLAY_INTERVAL_MS)
        self._play_timer.timeout.connect(self._play_tick)

        self._wire()

    # -- wiring -----------------------------------------------------------------

    def _wire(self) -> None:
        self._connect_panel(self.panel)
        self.canvas.view_changed.connect(self._on_view_changed)
        self.canvas.handle_grabbed.connect(self._on_handle_grabbed)
        self.canvas.handle_moved.connect(self._on_handle_moved)
        self.canvas.handle_released.connect(self._on_handle_released)
        self.canvas.press_fn = self._on_press
        self.canvas.click_fn = self._on_click
        self.canvas.trace_fn = self._on_trace_move
        self.canvas.trace_end_fn = self._on_trace_end
        # Phase 12b: a refused fill shader means resample, so the CPU
        # mask takes over without waiting for the next edit.
        self.canvas.region_fill_failed = self._on_region_fill_failed
        # The 3D camera, like the 2D view, is not a history step: it is
        # stored with the document when saving or switching mode.

    def _connect_panel(self, p: PanelApi) -> None:
        """Connect every signal of a panel.  The pairs are kept, so that
        switch_panel (phase 13b) can disconnect them again."""
        self._panel_links: list[tuple[object, Callable]] = [
            (p.text_changed, self._on_text),
            (p.line_enter, self._on_enter),
            (p.lines_pasted, self._on_lines_pasted),
            (p.line_backspace_empty, self._on_delete),
            (p.line_delete, self._on_delete),
            (p.visibility_toggled, self._on_visibility),
            (p.style_requested, self._on_style_requested),
            (p.style_applied, self._on_style_applied),
            (p.create_slider, self._on_create_slider),
            (p.order_changed, self._on_order_changed),
            (p.slider_value, self._on_slider_value),
            (p.slider_limits, self._on_slider_limits),
            (p.slider_play, self._on_slider_play),
            (p.slider_mode, self._on_slider_mode),
            (p.slider_speed, self._on_slider_speed),
            (p.t_range_changed, self._on_t_range),
            (p.uv_range_changed, self._on_uv_range),
            (p.surface_options_changed, self._on_surface_options),
            (p.label_changed, self._on_label),
            (p.point_options_changed, self._on_point_options),
            (p.table_changed, self._on_table_changed),
            (p.table_will_change, self._on_table_will_change),
            (p.regression_residuals, self._on_residuals),
            (p.slider_drag, self._on_slider_drag),
            # Phase 13b: only the visual panel emits it, one second after
            # a LaTeX formula stopped parsing.
            (p.latex_invalid, self._on_latex_invalid),
        ]
        for signal, slot in self._panel_links:
            signal.connect(slot)  # type: ignore[union-attr]

    def switch_panel(self, panel: PanelApi) -> None:
        """Impostazioni → «Editor» (phase 13b): replace the panel widget.

        The document and the history are untouched.  The workspace did not
        change, so ``_after_update`` alone would leave the new panel without
        values, errors, sliders and options: every row is pushed again."""
        for signal, slot in self._panel_links:
            try:
                signal.disconnect(slot)  # type: ignore[union-attr]
            except (RuntimeError, TypeError):
                pass  # never connected: nothing to move
        self.panel = panel
        self._connect_panel(panel)
        if self._c3d is not None:
            self._c3d.panel = panel
        panel.sync_rows(self.doc.items)
        self._sync_workspace()
        self._push_rows()
        for item in self.doc.items:
            payload = self._geoms.get(item.id)
            if isinstance(payload, RegressionResult):
                self._apply_regression(item.id, payload)

    def _push_rows(self) -> None:
        """Values, slider and options of every row, changed or not.  After
        an undo or a file the items are new objects: a row whose text is
        the same would keep editing the ``SliderSpec`` of the old one."""
        for item in self.doc.items:
            if not isinstance(item, TableItem):
                self._refresh_row(item.id)
                self._sync_options(item.id)

    def start(self) -> None:
        """Push the initial document into the workspace and draw."""
        self._worker.start()
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown)
        if not self.doc.items:
            self._new_item()
        self.panel.sync_rows(self.doc.items)
        self._sync_workspace()
        self.panel.focus_row(self.doc.items[-1].id)
        self._apply_mode(force=True)

    def _shutdown(self) -> None:
        """Application closing (phase 12c): unblock the GPU bridge first,
        so a worker waiting for an answer wakes up and ``stop`` returns."""
        gpu_bridge.get_bridge().close()
        self._worker.stop()

    # -- history / dirty flag ------------------------------------------------------

    def _before(self, key: object = None) -> None:
        """Record the pre-change snapshot (skipped while restoring undo)."""
        if not self._restoring:
            self.history.before(self.doc, key)

    def _touch(self) -> None:
        self.document_modified.emit()

    @property
    def controller3d(self) -> Controller3D | None:
        """The 3D companion controller, or None when there is no 3D canvas."""
        return self._c3d

    def set_dark(self, dark: bool) -> None:
        """Rebuild curve colors for the new theme (file colors unchanged)."""
        self._dark = dark
        for id in list(self._geoms):
            self._rebuild_drawable(id)
        self._sync_tables()
        self._emit()
        if self._c3d is not None:
            self._c3d.set_dark(dark)

    def _color(self, color: str) -> tuple[float, float, float]:
        """Curve color for display: lightened on a dark background only."""
        return parse_hex(theme.lighten_hex(color) if self._dark else color)

    # -- undo / redo ---------------------------------------------------------------

    def undo(self) -> None:
        snapshot = self.history.undo(self.doc)
        if snapshot is not None:
            self._restore(snapshot)

    def redo(self) -> None:
        snapshot = self.history.redo(self.doc)
        if snapshot is not None:
            self._restore(snapshot)

    def _restore(self, snapshot: Document) -> None:
        self._sync_timer.stop()
        focus_id = self.panel.focused_id()  # keep it if the row survives
        self._hold_3d()
        self._restoring = True
        try:
            self.doc.adopt(snapshot)
            self.panel.sync_rows(self.doc.items)
            self._push_all()
            self._apply_canvas_settings()
            changed = self.ws.update()
            self._after_update(changed)
            self._push_rows()
            self._apply_mode()
            if self.doc.mode != "3d":
                # Style, visibility and intervals are not in the workspace:
                # the rows they changed must be drawn again too.
                for id in list(self._geoms):
                    self._rebuild_drawable(id)
                self._resample_all()
                self._schedule_emit()
        finally:
            self._restoring = False
        if focus_id is not None:
            self.panel.focus_row(focus_id)
        self._touch()

    # -- settings (phase 8) ----------------------------------------------------------

    def apply_settings(self) -> None:
        """Dialog accepted: push settings into canvas and samplers, redraw."""
        scale = builtins.angle_scale()
        self._apply_canvas_settings()
        self._apply_limits()
        if builtins.angle_scale() != scale:
            self.ws.update()  # the table columns too
            self._push_table_errors()
            self._push_rows()
            self._sync_tables()
        self._resample_all()
        self._emit()

    def sync_settings(self) -> None:
        """Push settings without moving the camera (undo, file load)."""
        self._apply_canvas_settings()

    def update_settings(self, settings: GraphSettings) -> None:
        """Graph settings dialog accepted: one history step, then redraw."""
        self._before(("settings",))
        self.doc.settings = settings
        self.apply_settings()
        self._touch()

    def _apply_canvas_settings(self) -> None:
        s = self.doc.settings
        step_x = _positive_value(s.step_x)
        step_y = _positive_value(s.step_y)
        options = SceneOptions(
            show_grid=s.show_grid,
            show_numbers=s.show_numbers,
            show_axes=s.show_axes,
            show_arrows=s.show_arrows,
            polar=s.polar,
            polar_deg=s.polar_deg,
            manual_step_x=step_x,
            manual_step_y=step_y,
            pi_x=step_x is not None and grid2d.pi_fraction(step_x) is not None,
            pi_y=step_y is not None and grid2d.pi_fraction(step_y) is not None,
            x_label=s.x_label,
            y_label=s.y_label,
        )
        self.canvas.view.set_log(s.log_x, s.log_y)
        self.canvas.set_display_options(
            options, s.text_scale, s.width_scale, s.same_scale, s.lock_view
        )
        scale = builtins.angle_scale()
        builtins.set_angle_unit(s.angle_unit)
        if builtins.angle_scale() != scale:
            self.ws.clear_values()  # ``sin(90)``, ``angle(...)``, ``rotate``
        if self.canvas3d is not None:
            self.canvas3d.set_display_options(s.text_scale, s.width_scale)
            self.canvas3d.set_grid_visible(s.show_grid)
            self.canvas3d.set_numbers_visible(s.show_numbers)

    def _apply_limits(self) -> None:
        s = self.doc.settings
        values = [
            eval_text(s.x_min, float("nan")),
            eval_text(s.x_max, float("nan")),
            eval_text(s.y_min, float("nan")),
            eval_text(s.y_max, float("nan")),
        ]
        if all(np.isfinite(values).tolist()):
            self.canvas.view.set_window(values[0], values[1], values[2], values[3])

    # -- GPU fill of 2D inequalities (phase 12b) ----------------------------------

    def set_region_accel(self, auto: bool) -> None:
        """Impostazioni → «Accelerazione del calcolo»: per-pixel fills on
        the GPU (``auto``) or CPU only; phase 12c adds the sampling grids
        of surfaces and implicites.  Immediate effect, no redraw of the
        document: just resampling."""
        gpu_bridge.set_grid_accel(auto)  # phase 12c: grids follow too
        if auto == self._region_accel_auto:
            return
        self._region_accel_auto = auto
        self._resample_all()
        self._schedule_emit()

    def _on_region_fill_failed(self) -> None:
        """The canvas refused a fill shader: resample so the row falls
        back to the CPU mask (phase 12b, silent recovery)."""
        if self.doc.mode != "3d":
            self._resample_all()

    def _region_translation(
        self, info: LineInfo
    ) -> tuple[CompiledShader | None, str | None]:
        """``(shader, reason)``: whether a 2D inequality fill really runs
        on the GPU.  ``reason`` is Italian for «Calcolo della riga…» and
        ``None`` when the answer is yes (phase 12b)."""
        kind = info.result.plot_as or info.kind
        if kind is not LineKind.INEQUALITY:
            return None, strings.SHADER_CPU_ROW
        if not self._region_accel_auto:
            return None, strings.SHADER_REASON_SETTING
        if get_adapter() is None:
            return None, strings.SHADER_REASON_NO_GPU
        view = self.canvas.view
        if view.log_x or view.log_y:
            return None, strings.SHADER_REASON_LOG
        if not region_precision_ok(view.sx, view.sy, view.bounds()):
            return None, strings.SHADER_REASON_ZOOM
        if info.node is None:
            return None, strings.SHADER_CPU_ROW
        try:
            node = _inline_variables(info.node, _var_nodes(self.ws))
        except MathError as error:
            return None, error.message
        # Explicit bands (``y < f(x)`` without restrictions) keep their
        # triangle fill, the same choice ``build_job`` makes; only general
        # conditions go through the shader.
        restricted = any(isinstance(n, Restrict) for n in walk(node))
        if not restricted and _explicit_form(node) is not None:
            return None, strings.SHADER_REASON_EXPLICIT
        # The translator gets the row as written and expands the variables
        # itself: in the inlined copy the sliders are already numbers, and
        # every step of a slider would compile a new shader.
        atomics = _atomic_comparisons([info.node])
        if not atomics:
            return None, strings.SHADER_CPU_ROW
        compiled = compile_condition(atomics, ("x", "y"), self.ws)
        if isinstance(compiled, Unsupported):
            return None, compiled.reason
        if self.canvas.gpu_shader_rejected(compiled.source):
            return None, strings.SHADER_REASON_REJECTED
        return compiled, None

    def _uniform_fn(self, names: tuple[str, ...]) -> Callable[[], list[float]]:
        """Slider values read from the workspace at draw time, in uniform
        order: a moving slider only changes the uniform buffer."""

        def values() -> list[float]:
            out: list[float] = []
            for name in names:
                value = 0.0
                line = self.ws.symbols.get(name)
                if line is not None:
                    try:
                        arr = expect_number(self.ws.value(line)).reshape(-1)
                        value = float(arr[0]) if arr.size else 0.0
                    except (MathError, IndexError, ValueError):
                        value = 0.0
                out.append(value)
            return out

        return values

    # -- document loading -------------------------------------------------------------

    def load_document(self, doc: Document) -> None:
        """Replace the whole document (file opened or recovered)."""
        self._sync_timer.stop()
        self._features.clear()
        self._pins.clear()
        self._selected_id = None
        self._show_features()
        self._hold_3d()
        self._restoring = True
        try:
            self.doc.adopt(doc)
            self.panel.sync_rows(self.doc.items)
            self._push_all()
            self._apply_canvas_settings()
            self.canvas.apply_view(
                self.doc.view2d.cx, self.doc.view2d.cy,
                self.doc.view2d.sx, self.doc.view2d.sy,
            )
            self._apply_limits()
            changed = self.ws.update()
            self._after_update(changed)
            self._push_rows()
            self._apply_mode(force=True)
        finally:
            self._restoring = False
        self.history.clear()

    def new_document(self) -> None:
        """Empty notebook, one blank row."""
        self._sync_timer.stop()
        self.doc.adopt(Document())
        self._features.clear()
        self._pins.clear()
        self._selected_id = None
        self._show_features()
        self._color_index = 0
        self._new_item()
        self._hold_3d()
        self._restoring = True
        try:
            self.panel.sync_rows(self.doc.items)
            self._push_all()
            self._apply_canvas_settings()
            changed = self.ws.update()
            self._after_update(changed)
            self._apply_mode(force=True)
        finally:
            self._restoring = False
        self.history.clear()

    def capture_view(self) -> None:
        """Store the current camera so saving keeps it."""
        view = self.canvas.view
        self.doc.view2d.cx = view.cx
        self.doc.view2d.cy = view.cy
        self.doc.view2d.sx = view.sx
        self.doc.view2d.sy = view.sy
        if self.canvas3d is not None:
            state = self.canvas3d.view.state()
            for name, value in state.items():
                if hasattr(self.doc.view3d, name):
                    setattr(self.doc.view3d, name, value)

    # -- plane / space mode (phase 10) ------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Vista menu: switch between the 2D plane and the 3D space."""
        if mode not in ("2d", "3d") or mode == self.doc.mode:
            return
        self.capture_view()  # keep both cameras as the user left them
        self._before(("mode",))
        self.doc.mode = mode
        self._apply_mode(force=True)
        self._touch()

    def _hold_3d(self) -> None:
        """Stop 3D resampling while a document swap re-feeds the workspace."""
        if self._c3d is not None:
            self._c3d.set_active(False)

    def _apply_mode(self, force: bool = False) -> None:
        """Bring the canvases in line with ``doc.mode`` (menu, load, undo).

        The camera is applied only when the mode actually changes or the
        document was replaced; an undo inside one mode keeps the live
        camera, mirroring the 2D pan/zoom behaviour.
        """
        mode3d = self.doc.mode == "3d"
        crossing = mode3d != (self._last_mode == "3d")
        self.mode_changed.emit(self.doc.mode)
        if mode3d:
            if self.canvas3d is not None and self._c3d is not None:
                if force or crossing:
                    v3 = self.doc.view3d
                    self.canvas3d.apply_view(
                        {"xmin": v3.xmin, "xmax": v3.xmax,
                         "ymin": v3.ymin, "ymax": v3.ymax,
                         "zmin": v3.zmin, "zmax": v3.zmax,
                         "azimuth": v3.azimuth, "elevation": v3.elevation,
                         "distance": v3.distance}
                    )
                    self.canvas3d.request_draw()
                self._c3d.clear_scene()
                self._c3d.set_active(True)  # one full resample, new limits
        else:
            if self._c3d is not None:
                self._c3d.set_active(False)
                self._c3d.clear_scene()
            if crossing:
                self._resample_all()  # rows edited while space was showing
        if crossing:  # «si disegna solo nel piano» comes and goes
            for id in self.ws.order():
                info = self.ws.info(id)
                if info is not None and info.error is None and self._is_geometry(info):
                    self._refresh_row(id)
        self._last_mode = self.doc.mode

    # -- document editing ---------------------------------------------------------

    def _new_item(self, index: int | None = None, text: str = "") -> ExpressionItem:
        item = self.doc.add_expression(index=index, text=text)
        item.style.color = PALETTE[self._color_index % len(PALETTE)]
        self._color_index += 1
        return item

    def _on_text(self, id: int, text: str) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        if item.text == text:
            # The text did not change, but a leftover unfinished LaTeX
            # formula must go (phase 13b): the row is valid again.
            if isinstance(item, ExpressionItem) and item.latex is not None:
                self._before(("text", id))
                item.latex = None
                self._touch()
                self._sync_timer.start(DEBOUNCE_MS)
            return
        self._before(("text", id))
        if isinstance(item, ExpressionItem):
            item.text = text
            item.latex = None  # a valid formula replaces the unfinished one
        self._touch()
        self._sync_timer.start(DEBOUNCE_MS)

    def _on_latex_invalid(self, id: int, latex: str, _message: str) -> None:
        """Phase 13b: the visual editor left an unfinished LaTeX formula.
        ``text`` keeps the last valid formula; the row goes into error one
        second later (the panel delays the signal so the curve stays)."""
        item = self.doc.item(id)
        if item is None or not isinstance(item, ExpressionItem):
            return
        if item.latex == latex:
            return
        self._before(("text", id))
        item.latex = latex
        self._touch()
        self._sync_timer.start(DEBOUNCE_MS)

    def _push_all(self) -> None:
        """Copy every document row (expressions and tables) into the
        workspace, without recomputing.  A row with an unfinished LaTeX
        formula (phase 13b) goes in as a forced error, keeping its last
        valid text; the text panel cannot show it, so there the formula is
        dropped and the last valid text counts."""
        for item in self.doc.items:
            if isinstance(item, TableItem):
                self.ws.set_table(item.id, item)
            else:
                self.ws.set_line(item.id, item.text)
                if item.latex is None:
                    continue
                if self.panel.edits_latex:
                    self.ws.set_line_error(item.id, _latex_error(item.latex))
                else:
                    item.latex = None

    def _on_table_will_change(self, id: int) -> None:
        """Phase 13c: the snapshot goes *before* the edit, so the first
        change of a cell can be undone (``_on_table_changed`` alone fired
        after the document had already changed)."""
        self._before(("table", id))

    def _on_table_changed(self, id: int) -> None:
        # The snapshot is already taken (``_on_table_will_change``).  The
        # group ends here: every cell is one undo step, however fast the
        # user fills the next one.
        self.history.end_group()
        self._touch()
        self._sync_timer.start(DEBOUNCE_MS)

    def _sync_workspace(self) -> None:
        self._sync_timer.stop()
        self._push_all()
        changed = self.ws.update()
        self._after_update(changed)

    def _after_update(self, changed: set[int]) -> None:
        self._ensure_sliders()
        for id in changed:
            self._refresh_row(id)
            self._sync_options(id)
        self._push_table_errors()
        self._resample(changed)
        self._sync_tables()
        self._schedule_emit()

    def _push_table_errors(self) -> None:
        for item in self.doc.items:
            if not isinstance(item, TableItem):
                continue
            header_errors: dict[int, str] = {}
            cell_errors: dict[tuple[int, int], str] = {}
            for column in item.columns:
                result = self.ws.column_result(column.id)
                if result is None:
                    continue
                if result.error is not None:
                    header_errors[column.id] = result.error.message
                for row_index, error in result.cell_errors.items():
                    cell_errors[(column.id, row_index)] = error.message
            self.panel.set_table_errors(item.id, header_errors, cell_errors)

    # -- table plots ------------------------------------------------------------------

    def _column_values(self, column_id: int) -> np.ndarray | None:
        result = self.ws.column_result(column_id)
        if result is None or result.error is not None or result.values is None:
            return None
        return result.values

    def _sync_tables(self) -> None:
        """Rebuild point/line geometry for every plotted table column."""
        for key in [k for k in list(self._specs) + list(self._point_specs)
                    if isinstance(k, int) and (
                        self.doc.column(k) is not None
                        or self.doc.item(k) is None  # a deleted column
                    )]:
            self._specs.pop(key, None)
            self._point_specs.pop(key, None)
        for key in [k for k in list(self._handles) if isinstance(k, tuple)]:
            self._handles.pop(key, None)
        for item in self.doc.items:
            if isinstance(item, TableItem):
                self._sync_table(item)
        self._refresh_labels()

    def _sync_table(self, item: TableItem) -> None:
        if len(item.columns) < 2:
            return
        xs = self._column_values(item.columns[0].id)
        if xs is None:
            return
        for index, column in enumerate(item.columns):
            if index == 0 or column.plot == "none":
                continue
            self._sync_table_column(item, column, xs)

    def _sync_table_column(
        self, item: TableItem, column: TableColumn, xs: np.ndarray
    ) -> None:
        style = column.style
        ys = self._column_values(column.id)
        if ys is None:
            return
        n = min(xs.size, ys.size)
        if n == 0:
            return
        x, y = xs[:n], ys[:n]
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return
        color = self._color(style.color)
        dash_on, dash_off = _dash_params(style)
        segs = np.empty((0, 2, 2), dtype=np.float64)
        groups = np.empty((0,), dtype=np.int32)
        if column.plot in ("lines", "both"):
            idx = np.nonzero(ok[:-1] & ok[1:])[0]
            if idx.size:
                starts = np.stack([x[idx], y[idx]], axis=1)
                ends = np.stack([x[idx + 1], y[idx + 1]], axis=1)
                segs = np.stack([starts, ends], axis=1)
                groups = np.concatenate(
                    [[0], np.cumsum(np.diff(idx) != 1)]
                ).astype(np.int32)
        join = None
        if segs.shape[0]:
            join = CurveSpec(
                segs=segs, groups=groups, color=color,
                width_px=style.width, opacity=style.opacity,
                dash_on=dash_on, dash_off=dash_off,
            )
        if column.plot in ("points", "both"):
            points = np.stack([x[ok], y[ok]], axis=1)
            self._point_specs[column.id] = PointSpec(
                points=points,
                shape=style.point_shape or "circle",
                color=color,
                opacity=style.opacity,
                join=join,
            )
        elif join is not None:
            self._specs[column.id] = [join]
        self._add_table_handles(item, column, x, y, ok)

    def _add_table_handles(
        self,
        item: TableItem,
        column: TableColumn,
        x: np.ndarray,
        y: np.ndarray,
        ok: np.ndarray,
    ) -> None:
        """Numeric rows become draggable points; the lock and read-only
        expression columns decide which coordinate is written back."""
        if _header_is_expression(column.header):
            return  # computed column: cells are not editable
        first_is_expr = _header_is_expression(item.columns[0].header)
        allow_x = column.lock not in ("x", "both") and not first_is_expr
        allow_y = column.lock not in ("y", "both")
        if not allow_x and not allow_y:
            return
        self._drag_modes_map[column.id] = (allow_x, allow_y)
        rows = np.nonzero(ok)[0][:MAX_TABLE_HANDLES]
        for row in rows:
            key = (column.id, int(row))
            self._handles[key] = Handle(key, float(x[row]), float(y[row]))

    def _on_enter(self, id: int) -> None:
        self._before()
        self._insert_rows(id, [""])

    def _on_lines_pasted(self, id: int, lines: list[str]) -> None:
        """Several formulas pasted at once: the panel puts the first one in
        the row ``id``, the others get a row each.  The history key is the
        one of ``_on_text``, so a single undo removes the whole paste."""
        if lines and self.doc.item(id) is not None:
            self._before(("text", id))
            self._insert_rows(id, lines)

    def _insert_rows(self, id: int, texts: list[str]) -> None:
        """Add a row per text below the row ``id`` and focus the last one."""
        self._touch()
        self._sync_workspace()
        index = self.doc.index(id)
        for offset, text in enumerate(texts, start=1):
            item = self._new_item(index=index + offset, text=text)
        self._ensure_trailing_blank()
        self._push_all()
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed)
        self.panel.focus_row(item.id)

    def _on_delete(self, id: int) -> None:
        if len(self.doc.items) <= 1:
            item = self.doc.items[0] if self.doc.items else None
            if isinstance(item, TableItem):
                return
            if item is None or not _is_blank(item):
                self._before()
                self._clear_line(id)
                self._touch()
            return
        self._before()
        self._touch()
        index = self.doc.index(id)
        removed = self.doc.item(id)
        column_ids = (
            tuple(c.id for c in removed.columns)
            if isinstance(removed, TableItem)
            else ()
        )
        self.doc.remove(id)
        self.ws.remove_line(id)
        self._forget(id, column_ids)
        self._ensure_trailing_blank()
        self._push_all()
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed)
        if self.doc.items:
            self.panel.focus_row(self.doc.items[max(index - 1, 0)].id)

    def _clear_line(self, id: int) -> None:
        item = self.doc.item(id)
        if item is not None and not isinstance(item, TableItem) and not _is_blank(item):
            item.text = ""
            item.latex = None
            self._sync_workspace()
            self.panel.set_text(id, "")

    def _ensure_trailing_blank(self) -> None:
        last = self.doc.items[-1] if self.doc.items else None
        blank = isinstance(last, ExpressionItem) and _is_blank(last)
        if not blank:
            self._new_item()

    def _on_order_changed(self, ids: list[int]) -> None:
        self._before()
        self._touch()
        by_id = {item.id: item for item in self.doc.items}
        self.doc.items = [by_id[i] for i in ids if i in by_id]
        self.ws.set_order(
            [i for i in ids if not isinstance(by_id.get(i), TableItem)]
        )
        self._sync_workspace()

    def _forget(self, id: int, column_ids: tuple[int, ...] = ()) -> None:
        ids = [id, *column_ids]
        for store in (self._specs, self._point_specs, self._regions,
                      self._geoms, self._traces, self._seq):
            for one in ids:
                store.pop(one, None)
        for key in [k for k in self._handles
                    if k == id or (isinstance(k, tuple) and k[0] in set(ids))]:
            self._handles.pop(key, None)
        for one in ids:
            self._drag_modes_map.pop(one, None)
        self._worker.forget(id)
        self._worker.forget(FEATURE_ID_BASE + id)
        if self._c3d is not None:
            self._c3d.forget(id)
        if self._selected_id == id:
            self._selected_id = None
        for feature_key in ([id] + list(column_ids)):
            self._features.pop(feature_key, None)
            self._feature_seq.pop(feature_key, None)
            self._pins.pop(feature_key, None)
        self._show_features()

    # -- style / visibility ---------------------------------------------------------

    def _on_visibility(self, id: int) -> None:
        item = self.doc.item(id)
        if item is None or isinstance(item, TableItem):
            return
        self._before()
        self._touch()
        item.style.visible = not item.style.visible
        self.panel.set_style(id, item.style)
        if item.style.visible:
            self._rebuild_drawable(id)  # old geometry, while sampling runs
            self._resample({id})
        else:
            self._specs.pop(id, None)
            self._point_specs.pop(id, None)
            self._regions.pop(id, None)
            self._handles.pop(id, None)
            if self.doc.mode == "3d" and self._c3d is not None:
                self._c3d.forget(id)  # drop it from the 3D scene too
            if self._selected_id == id:
                self._set_selected(None)
            self._refresh_labels()
            self._emit()

    def _on_style_requested(self, id: int) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        self.panel.open_style(id, item.style)

    def _on_style_applied(self, id: int, style) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        self._before()
        self._touch()
        style.visible = item.style.visible
        style.point_shape = item.style.point_shape
        style.point_join = item.style.point_join
        style.point_fill = item.style.point_fill
        style.mesh = item.style.mesh  # 3D-only flags the popup does not edit
        style.colormap = item.style.colormap
        item.style = style
        self.panel.set_style(id, item.style)
        if self.doc.mode == "3d" and self._c3d is not None:
            self._c3d.rebuild(id)
            return
        self._rebuild_drawable(id)
        self._emit()

    # -- create-slider buttons -------------------------------------------------------

    def _on_create_slider(self, id: int, name) -> None:
        info = self.ws.info(id)
        if info is None:
            return
        names = [name] if isinstance(name, str) else list(info.missing)
        self._before()
        self._touch()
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

    def _on_slider_drag(self, id: int, started: bool) -> None:
        """One undo step per drag: snapshot at grab, nothing until release."""
        if started:
            self._slider_group = id
            self._before(("slider", id))
        else:
            self._slider_group = None
            self.history.end_group()

    def _on_slider_value(self, id: int, value: float) -> None:
        item = self.doc.item(id)
        animate = item is not None and item.slider is not None and item.slider.playing
        if not animate and self._slider_group is None:
            self._before(("slider", id))  # typed value in the slider field
        if self._slider_group is not None or animate:
            self._touch()
        self.ws.set_number(id, value)
        name = self._slider_name(id)
        item = self.doc.item(id)
        if name is not None and item is not None:
            formatted = self.panel.format_slider(id, value)
            item.text = f"{name} = {formatted}"
            self.panel.set_text(id, item.text)
        self._expand_limits(id)
        self._refresh_all_infos()
        if self.doc.mode == "3d" and self._c3d is not None:
            self._c3d.mark_coarse()
        else:
            self._mark_coarse()
        self._resample_all()
        self._schedule_emit()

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
            self.panel.set_slider(id, spec, value)

    def _on_slider_limits(self, id: int) -> None:
        """The limits were edited: a value left outside is pulled in."""
        item = self.doc.item(id)
        if item is None or item.slider is None:
            return
        value = self._slider_value(id)
        if value is None:
            return
        spec = item.slider
        if value < spec.min or value > spec.max:
            value = min(max(value, spec.min), spec.max)
            self._on_slider_value(id, value)
        self.panel.set_slider(id, spec, self._slider_value(id))
        self._touch()

    def _on_slider_play(self, id: int, playing: bool) -> None:
        item = self.doc.item(id)
        if item is None or item.slider is None:
            return
        self._before()
        self._touch()
        item.slider.playing = playing
        if playing:
            self._play_dirs[id] = 1
            self._play_last = time.monotonic()
            if not self._play_timer.isActive():
                self._play_timer.start()

    def _on_slider_mode(self, id: int, mode: str) -> None:
        item = self.doc.item(id)
        if item is not None and item.slider is not None:
            self._before()
            item.slider.mode = mode
            self._touch()

    def _on_slider_speed(self, id: int, speed: float) -> None:
        item = self.doc.item(id)
        if item is not None and item.slider is not None:
            self._before()
            item.slider.speed = speed
            self._touch()

    def _play_tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self._play_last, 0.1)
        self._play_last = now
        still_playing = False
        for item in self.doc.items:
            if isinstance(item, TableItem):
                continue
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
                    self.panel.set_slider_playing(item.id, False)
                else:
                    direction = -1
            elif value <= spec.min:
                value = spec.min
                direction = 1
            self._play_dirs[item.id] = direction
            self._on_slider_value(item.id, value)
            self.panel.move_slider(item.id, value)
            still_playing = still_playing or spec.playing
        if not still_playing:
            self._play_timer.stop()

    # -- info labels -------------------------------------------------------------------

    def _refresh_all_infos(self) -> None:
        for item in self.doc.items:
            if isinstance(item, TableItem):
                continue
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
        if (info.result.plot_as or info.kind) is not LineKind.REGRESSION:
            self.panel.set_regression(id, "", False, False)

    def _kind_text(self, id: int, info: LineInfo) -> tuple[str, bool]:
        kind = info.result.plot_as or info.kind
        if self._is_geometry(info):
            return self._geometry_text(id, kind)
        if kind in (LineKind.VALUE, LineKind.VALUE_DEF):
            return self._value_text(id)
        if kind in (LineKind.IMPLICIT, LineKind.INEQUALITY):
            payload = self._geoms.get(id)
            status = getattr(payload, "status", None)
            if status == "identity":
                return strings.ROW_ALWAYS_TRUE, False
            if status == "undefined":
                return strings.ROW_UNDEFINED, False
            return "", False
        if kind in DRAWABLE or kind in DRAWABLE3D or kind is LineKind.EMPTY:
            return "", False
        return strings.ROW_NOT_DRAWN, False

    def _value_text(self, id: int) -> tuple[str, bool]:
        try:
            value = self.ws.value(id)
        except MathError as error:
            return error.message, True
        except Exception:  # a bug of ours: never leave the old message
            traceback.print_exc()
            return strings.ROW_CALC_FAILED, True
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
        return ""  # geometry objects included: no text of their own

    @staticmethod
    def _format_number(v: float) -> str:
        if not np.isfinite(v):
            return "—"
        if abs(v) >= 1e6:
            return f"{v:.6g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")

    # -- geometry from the worker -------------------------------------------------------

    def _is_drawable(self, info: LineInfo | None) -> bool:
        if info is None or info.error is not None:
            return False
        kind = info.result.plot_as or info.kind
        if self.doc.mode == "3d":
            return kind in DRAWABLE3D
        return kind in DRAWABLE or self._is_geometry(info)

    def _is_geometry(self, info: LineInfo) -> bool:
        """Rows handled as geometry (phase 14a): a call to a geometric
        function, or any value that turns out to be an object, like
        ``c = f((1, 2))`` with ``f(P) = circle(P, 1)``."""
        kind = info.result.plot_as or info.kind
        if kind in _GEOMETRY_KINDS:
            return True
        if kind not in (LineKind.VALUE, LineKind.VALUE_DEF):
            return False
        try:
            return self.ws.value(info.id).kind == KIND_GEOMETRY
        except Exception:  # noqa: BLE001 - ``_value_text`` reports it
            return False

    def _view_state(self) -> tuple[float, float, float, float, float, float]:
        view = self.canvas.view
        xmin, ymin, xmax, ymax = view.bounds()
        return (xmin, ymin, xmax, ymax, view.sx, view.sy)

    def _axes(self) -> tuple[bool, bool]:
        view = self.canvas.view
        return (view.log_x, view.log_y)

    def _resample(self, ids: set[int]) -> None:
        if self.doc.mode == "3d" and self._c3d is not None:
            for id in ids:  # the 3D companion owns sampling and specs
                self._c3d.resample_row(id)
            return
        for id in ids:
            info = self.ws.info(id)
            item = self.doc.item(id)
            if not self._is_drawable(info) or item is None or not item.style.visible:
                self._specs.pop(id, None)
                self._point_specs.pop(id, None)
                self._regions.pop(id, None)
                self._handles.pop(id, None)
                self._forget_features(id)
                continue
            kind = info.result.plot_as or info.kind
            if kind not in (LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
                self._forget_features(id)
            if self._is_geometry(info):
                # Phase 14a: cheap geometry, computed here (not in the
                # worker) so the figure follows the mouse; rebuilt on
                # every view change.
                self._seq[id] = self._seq.get(id, 0) + 1  # drop late results
                self._traces.pop(id, None)
                payload = self._geometry_payload(id)
                if payload is None:
                    self._geoms.pop(id, None)
                else:
                    self._geoms[id] = payload
                self._rebuild_drawable(id)
                self._schedule_emit()  # no worker answer will do it
                continue
            if kind is LineKind.STAT_PLOT:
                # Cheap geometry: computed here, not in the worker.
                try:
                    self._geoms[id] = expect_statplot(self.ws.value(id))
                except MathError:
                    self._geoms.pop(id, None)
                self._rebuild_drawable(id)
                continue
            seq = self._seq[id] = self._seq.get(id, 0) + 1
            region_shader: tuple[str, tuple[str, ...]] | None = None
            if kind is LineKind.INEQUALITY:
                compiled, _reason = self._region_translation(info)
                if compiled is not None:
                    region_shader = (compiled.source, compiled.uniforms)
            try:
                built = build_job(
                    self.ws, item, info, seq, self._view_state(), self._coarse,
                    axes=self._axes(), angle_scale=builtins.angle_scale(),
                    region_shader=region_shader,
                )
            except MathError:
                built = None
            if built is None:
                self._specs.pop(id, None)
                self._point_specs.pop(id, None)
                self._regions.pop(id, None)
                self._handles.pop(id, None)
                self._forget_features(id)
                continue
            self._worker.submit(built.job)
            if built.trace is not None:
                self._traces[id] = built.trace

    def _resample_all(self) -> None:
        self._view_timer.stop()
        if self.doc.mode == "3d" and self._c3d is not None:
            self._c3d.resample_all()
            return
        self._resample(set(self.ws.order()))
        if self._selected_id is not None:
            self._request_features(self._selected_id)

    def _on_view_changed(self) -> None:
        if self._trace_id is not None:
            self._on_trace_end()
        self._mark_coarse()
        self._view_timer.start(VIEW_DEBOUNCE_MS)

    def _mark_coarse(self) -> None:
        """While dragging, heavy lines sample at 2 px; after the quiet
        period :meth:`_go_fine` re-samples them at 1 px."""
        self._coarse = True
        self._fine_timer.start(FINE_DELAY_MS)

    def _go_fine(self) -> None:
        if self._coarse:
            self._coarse = False
            self._resample_all()

    def _on_result(self, id: int, seq: int, payload: object) -> None:
        if id >= FEATURE_ID_BASE:
            self._on_feature_result(id - FEATURE_ID_BASE, seq, payload)
            return
        if self.doc.item(id) is None or seq != self._seq.get(id):
            return
        if payload is None:
            self._geoms.pop(id, None)
        elif isinstance(payload, RegressionResult):
            self._geoms[id] = payload
        elif isinstance(payload, (CurveResult, PointResult, ImplicitResult, RegionResult)):
            self._geoms[id] = payload
        else:
            return
        if isinstance(payload, RegressionResult):
            self._apply_regression(id, payload)
            return
        self._rebuild_drawable(id)
        info = self.ws.info(id)
        if info is not None and info.kind in (LineKind.IMPLICIT, LineKind.INEQUALITY):
            self._refresh_row(id)  # status messages like "sempre vera"
        self._emit()

    def _apply_regression(self, id: int, result: RegressionResult) -> None:
        """Show the fitted parameters below the row and expose them as
        variables.  Re-entrant by design: injecting the parameters changes
        the workspace, which refits once more; the second pass injects the
        same values, changes nothing and stops."""
        self._rebuild_drawable(id)
        if result.message is not None:
            self.panel.set_regression(id, result.message, True, False)
            self._emit()
            return
        parts = [
            strings.REG_PARAM_FORMAT.format(
                name=name, value=self._format_number(value)
            )
            for name, value in sorted(result.params.items())
        ]
        if result.r2 is not None:
            parts.append(
                strings.REG_R2_FORMAT.format(value=self._format_number(result.r2))
            )
        elif result.params:
            parts.append(
                strings.REG_RMSE_FORMAT.format(value=self._format_number(result.rmse))
            )
        self.panel.set_regression(
            id, strings.REG_SEP.join(parts), False, bool(result.params)
        )
        changed = False
        for name, value in result.params.items():
            changed = self.ws.set_external(name, value) or changed
        if changed:
            self._after_update(self.ws.update())
        else:
            self._emit()

    # -- geometry objects (phase 14a) ------------------------------------------------

    def _geometry_bounds(self) -> tuple[float, float, float, float]:
        """The view bounds extended by one screen per side: lines and
        rays are cut here, in float64."""
        xmin, ymin, xmax, ymax = self.canvas.view.bounds()
        return (
            xmin - (xmax - xmin),
            ymin - (ymax - ymin),
            xmax + (xmax - xmin),
            ymax + (ymax - ymin),
        )

    def _geometry_payload(self, id: int) -> CurveResult | PointResult | None:
        """The drawable payload of a geometry row: object segments, or a
        computed point (``midpoint``, ``intersection``, ``glider`` ...).
        ``None`` when undefined or not drawable in the plane."""
        try:
            value = self.ws.value(id)
        except MathError:
            return None
        except Exception:  # a bug of ours must not stop the other rows
            traceback.print_exc()
            return None
        if value.kind == KIND_GEOMETRY:
            segs, groups = geometry_segments(value.data, self._geometry_bounds())
            return CurveResult(segs, groups, np.zeros(0, dtype=np.float64))
        if value.kind == KIND_POINT and len(value.data) == 2:
            cols = np.broadcast_arrays(
                *[np.asarray(c, dtype=np.float64).reshape(-1) for c in value.data]
            )
            pts = np.stack(cols, axis=1)
            keep = np.isfinite(pts).all(axis=1)
            return PointResult(pts[keep])
        return None

    def _geometry_text(self, id: int, kind: LineKind) -> tuple[str, bool]:
        """Text under a geometry row: coordinates for points, nothing
        for objects, «non definito» when the solution is missing."""
        try:
            value = self.ws.value(id)
        except MathError as error:
            return error.message, True
        except Exception:  # a bug of ours: never leave the old message
            traceback.print_exc()
            return strings.ROW_CALC_FAILED, True
        if kind is LineKind.SEGMENT_3D and value.kind == KIND_POINT:
            return "", False  # two points in space: drawn by the 3D canvas
        if value.kind in (KIND_GEOMETRY, KIND_POINT):
            data = value.data.coords if value.kind == KIND_GEOMETRY else value.data
            if not value.is_list and not all(np.isfinite(c).all() for c in data):
                return strings.ROW_GEOMETRY_UNDEFINED, False
            plane = value.kind == KIND_GEOMETRY or len(value.data) == 2
            if self.doc.mode == "3d" and plane and kind is not LineKind.SEGMENT_3D:
                return strings.ROW_GEOMETRY_3D, False
        return self._format_value(value), False

    def _rebuild_drawable(self, id: int) -> None:
        item = self.doc.item(id)
        info = self.ws.info(id)
        payload = self._geoms.get(id)
        self._specs.pop(id, None)
        self._point_specs.pop(id, None)
        self._regions.pop(id, None)
        self._handles.pop(id, None)
        if item is None or info is None or payload is None or not item.style.visible:
            return
        kind = info.result.plot_as or info.kind
        if isinstance(payload, StatPlotSpec):
            color = self._color(item.style.color)
            if payload.segs.shape[0]:
                self._specs[id] = [
                    CurveSpec(
                        segs=payload.segs,
                        groups=payload.groups,
                        color=color,
                        width_px=item.style.width,
                        opacity=item.style.opacity,
                    )
                ]
            if payload.points.shape[0]:
                self._point_specs[id] = PointSpec(
                    points=payload.points,
                    shape=item.style.point_shape or "circle",
                    color=color,
                    opacity=item.style.opacity,
                )
        elif isinstance(payload, RegressionResult):
            if payload.curve is not None:
                dash_on, dash_off = _dash_params(item.style)
                self._specs[id] = [
                    CurveSpec(
                        segs=payload.curve.segs,
                        groups=payload.curve.groups,
                        color=self._color(item.style.color),
                        width_px=item.style.width,
                        opacity=item.style.opacity,
                        dash_on=dash_on,
                        dash_off=dash_off,
                    )
                ]
        elif isinstance(payload, CurveResult) and (
            kind in _TRACE_KINDS
            or kind is LineKind.DISTRIBUTION
            or self._is_geometry(info)  # phase 14a: object outlines
        ):
            dash_on, dash_off = _dash_params(item.style)
            self._specs[id] = [
                CurveSpec(
                    segs=payload.segs,
                    groups=payload.groups,
                    color=self._color(item.style.color),
                    width_px=item.style.width,
                    opacity=item.style.opacity,
                    dash_on=dash_on,
                    dash_off=dash_off,
                )
            ]
        elif isinstance(payload, PointResult):
            self._point_specs[id] = self._make_point_spec(item, payload)
            handle = self._make_handle(id, item, info, payload)
            if handle is not None:
                self._handles[id] = handle
        elif isinstance(payload, ImplicitResult):
            self._specs[id] = self._implicit_specs(item, payload)
            if payload.points.shape[0]:
                self._point_specs[id] = PointSpec(
                    points=payload.points,
                    shape="circle",
                    color=self._color(item.style.color),
                    opacity=item.style.opacity,
                    radius_px=DEGENERATE_DOT_PX,
                )
        elif isinstance(payload, RegionResult):
            self._specs[id] = self._border_specs(item, payload)
            color = self._color(item.style.color)
            opacity = REGION_OPACITY * item.style.opacity
            if payload.tri is not None and payload.tri.size:
                self._regions[id] = RegionSpec(
                    tri=payload.tri, color=color, opacity=opacity
                )
            elif payload.mask is not None:
                self._regions[id] = RegionSpec(
                    mask=payload.mask, snap=payload.snap, color=color,
                    opacity=opacity,
                )
            elif payload.shader is not None:
                # Phase 12b: the fill is a full-screen shader draw; the
                # borders above are the only CPU geometry left.
                self._regions[id] = RegionSpec(
                    shader=payload.shader, sliders=payload.sliders,
                    param_fn=self._uniform_fn(payload.sliders),
                    color=color, opacity=opacity,
                )
        self._refresh_labels()

    def _implicit_specs(
        self, item: ExpressionItem, payload: ImplicitResult
    ) -> list[CurveSpec]:
        if payload.status != "ok" or payload.segs.shape[0] == 0:
            return []
        dash_on, dash_off = _dash_params(item.style)
        return [
            CurveSpec(
                segs=payload.segs,
                groups=payload.groups,
                color=self._color(item.style.color),
                width_px=item.style.width,
                opacity=item.style.opacity,
                dash_on=dash_on,
                dash_off=dash_off,
            )
        ]

    def _border_specs(
        self, item: ExpressionItem, payload: RegionResult
    ) -> list[CurveSpec]:
        if payload.status not in ("ok",):
            return []
        specs = []
        for segs, groups, strict in payload.borders:
            if segs.shape[0] == 0:
                continue
            if strict:
                dash_on, dash_off = 9.0, 6.0
            else:
                dash_on, dash_off = _dash_params(item.style)
            specs.append(
                CurveSpec(
                    segs=segs,
                    groups=groups,
                    color=self._color(item.style.color),
                    width_px=item.style.width,
                    opacity=item.style.opacity,
                    dash_on=dash_on,
                    dash_off=dash_off,
                )
            )
        return specs

    def _make_point_spec(self, item: ExpressionItem, result: PointResult) -> PointSpec:
        style = item.style
        pts = result.points
        join = None
        if style.point_join and pts.shape[0] >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            groups = np.zeros(segs.shape[0], np.int32)
            join = CurveSpec(
                segs=segs, groups=groups, color=self._color(style.color),
                width_px=style.width, opacity=style.opacity,
            )
        tri = None
        if style.point_fill and 3 <= pts.shape[0] <= MAX_FILLED_POLYGON:
            tri = triangulate_polygon(pts)
            if tri.size == 0:
                tri = None
        return PointSpec(
            points=pts,
            shape=style.point_shape,
            color=self._color(style.color),
            opacity=style.opacity,
            tri=tri,
            join=join,
        )

    def _draw_order(self) -> list[int]:
        """Every drawable id (lines and table columns) in document order."""
        order: list[int] = []
        for item in self.doc.items:
            if isinstance(item, TableItem):
                order.extend(column.id for column in item.columns)
            else:
                order.append(item.id)
        return order

    def _emit(self) -> None:
        self._draw_timer.stop()
        order = self._draw_order()
        curves: list[CurveSpec] = []
        for i in order:
            curves.extend(self._specs.get(i, ()))
        self.canvas.set_curves(curves)
        self.canvas.set_regions(
            [self._regions[i] for i in order if i in self._regions]
        )
        self.canvas.set_points([self._point_specs[i] for i in order if i in self._point_specs])
        self.canvas.set_handles(list(self._handles.values()))

    def _schedule_emit(self) -> None:
        if not self._draw_timer.isActive():
            self._draw_timer.start()

    # -- labels ---------------------------------------------------------------------

    def _refresh_labels(self) -> None:
        labels: list[tuple[float, float, str]] = []
        for item in self.doc.items:
            if isinstance(item, TableItem):
                continue
            if not item.label or not item.style.visible:
                continue
            result = self._geoms.get(item.id)
            if not isinstance(result, PointResult) or result.points.shape[0] == 0:
                continue
            text = self._expand_label(item.label)
            x, y = result.points[0]
            labels.append((float(x), float(y), text))
        self._labels = labels
        self.canvas.set_point_labels(labels)

    def _expand_label(self, template: str) -> str:
        def value_of(match: re.Match[str]) -> str:
            line = self.ws.symbols.get(match.group(1))
            if line is None:
                return match.group(0)
            try:
                arr = expect_number(self.ws.value(line)).reshape(-1)
            except MathError:
                return match.group(0)
            if arr.size == 0:
                return match.group(0)
            return self._format_number(float(arr[0]))

        return _PLACEHOLDER.sub(value_of, template)

    # -- options bar (t range, label, point options) ------------------------------------

    def _sync_options(self, id: int) -> None:
        item = self.doc.item(id)
        info = self.ws.info(id)
        if item is None or info is None:
            return
        kind = info.result.plot_as or info.kind
        t_range = None
        t_hint = ("0", "1")
        if kind in (LineKind.PARAMETRIC, LineKind.PARAMETRIC_CURVE_3D, LineKind.POLAR):
            default = ("0", "") if kind is LineKind.POLAR else ("0", "1")
            t_hint = ("0", "periodo") if kind is LineKind.POLAR else ("0", "1")
            t_range = (
                item.t_min if item.t_min is not None else default[0],
                item.t_max if item.t_max is not None else default[1],
            )
        label = item.label if kind is LineKind.POINT else None
        point = None
        if kind is LineKind.POINT:
            point = (item.style.point_shape, item.style.point_join, item.style.point_fill)
        self.panel.set_options(id, t_range, label, point, t_hint)
        if self.doc.mode == "3d" and self._c3d is not None:
            if kind is LineKind.PARAMETRIC_SURFACE:
                self._c3d.sync_options(id)  # shows the u/v group and checks

    def _on_t_range(self, id: int, lo: str, hi: str) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        self._before()
        self._touch()
        item.t_min = lo.strip() or None
        item.t_max = hi.strip() or None
        self._resample({id})

    def _on_uv_range(self, id: int, u_min: str, u_max: str, v_min: str,
                     v_max: str) -> None:
        item = self.doc.item(id)
        if item is None or self._c3d is None:
            return
        self._before()
        self._touch()
        self._c3d.set_uv_range(id, u_min, u_max, v_min, v_max)

    def _on_surface_options(self, id: int, mesh: bool, colormap: bool) -> None:
        item = self.doc.item(id)
        if item is None or self._c3d is None:
            return
        self._before()
        self._touch()
        self._c3d.set_surface_options(id, mesh, colormap)

    def _on_label(self, id: int, text: str) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        self._before()
        self._touch()
        item.label = text.strip() or None
        self._refresh_labels()

    def _on_point_options(self, id: int, shape: str, join: bool, fill: bool) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        self._before()
        self._touch()
        item.style.point_shape = shape
        item.style.point_join = join
        item.style.point_fill = fill
        self._rebuild_drawable(id)
        self._emit()

    # -- draggable points ---------------------------------------------------------------

    def _coord_mode(self, node: Node | None) -> tuple[str, int] | None:
        """``("literal", -1)`` or ``("slider", line id)`` for a coordinate."""
        if isinstance(node, Num):
            return ("literal", -1)
        if isinstance(node, Unary) and node.op == "-" and isinstance(node.operand, Num):
            return ("literal", -1)
        if isinstance(node, Name):
            line = self.ws.symbols.get(node.name)
            if line is not None:
                info = self.ws.info(line)
                if info is not None and info.slider:
                    return ("slider", line)
        return None

    def _make_handle(
        self, id: int, item: ExpressionItem, info: LineInfo, result: PointResult
    ) -> Handle | None:
        kind = info.result.plot_as or info.kind
        if kind is LineKind.GEOMETRY:
            return None  # computed points are drawn but not draggable
        node = self.ws.value_node(id)
        if not isinstance(node, Point) or len(node.coords) != 2:
            return None
        if result.points.shape[0] != 1:
            return None
        modes = (self._coord_mode(node.coords[0]), self._coord_mode(node.coords[1]))
        if modes[0] is None and modes[1] is None:
            return None
        self._drag_modes_map[id] = modes
        x, y = result.points[0]
        return Handle(id, float(x), float(y))

    def _on_handle_grabbed(self, key: object) -> None:
        self._before(("point", key))
        if isinstance(key, int):
            self._drag_modes = self._drag_modes_map.get(key)
        elif isinstance(key, tuple):
            self._drag_modes = self._drag_modes_map.get(key[0])

    def _on_handle_moved(self, key: object, wx: float, wy: float) -> None:
        if isinstance(key, tuple):
            self._move_table_point(key, wx, wy)
            return
        if not isinstance(key, int) or self._drag_modes is None:
            return
        item = self.doc.item(key)
        if item is None:
            return
        modes = self._drag_modes
        for index, (value, mode) in enumerate(zip((wx, wy), modes, strict=True)):
            if mode is None:
                continue  # locked coordinate: stays put
            kind, line_id = mode
            if kind == "slider":
                self._on_slider_value(line_id, float(value))
            else:
                self._replace_literal(key, index, float(value))

    def _on_handle_released(self, key: object) -> None:
        self._drag_modes = None
        self.history.end_group()
        self._touch()

    def _move_table_point(self, key: tuple, wx: float, wy: float) -> None:
        """Write a dragged table point back into its cells (respecting the
        column lock), then let the debounce recompute the columns."""
        column_id, row = key
        modes = self._drag_modes_map.get(column_id)
        table = self.doc.table_of_column(column_id)
        if modes is None or table is None:
            return
        allow_x, allow_y = modes
        written: list[int] = []
        if allow_x:
            table.set_cell(row, 0, _number_text(wx))
            written.append(0)
        column_index = next(
            (i for i, c in enumerate(table.columns) if c.id == column_id), None
        )
        if allow_y and column_index is not None:
            table.set_cell(row, column_index, _number_text(wy))
            written.append(column_index)
        if written:
            self.panel.refresh_table(table.id)
        self._sync_timer.start(DEBOUNCE_MS)

    def _replace_literal(self, id: int, index: int, value: float) -> None:
        """Write a dragged coordinate back into the row text."""
        item = self.doc.item(id)
        node = self.ws.value_node(id)
        if item is None or not isinstance(node, Point) or len(node.coords) != 2:
            return
        coords = list(node.coords)
        coords[index] = Num(round(value, 10))
        new_point = Point(tuple(coords), node.start, node.end)
        info = self.ws.info(id)
        original = info.node if info is not None else None
        if isinstance(original, Equation) and isinstance(original.left, Name):
            new_node: Node = Equation(original.left, new_point, original.start, original.end)
        else:
            new_node = new_point
        item.text = to_text(new_node)
        self.panel.set_text(id, item.text)
        self.ws.set_line(id, item.text)
        changed = self.ws.update()
        self._after_update(changed | {id})

    # -- data commands (menus) -------------------------------------------------------

    def new_table(self) -> None:
        """Insert an empty table after the last row."""
        self._before()
        self._touch()
        self._sync_timer.stop()
        item = self.doc.add_table(index=len(self.doc.items), columns=2)
        self.panel.sync_rows(self.doc.items)
        self._push_all()
        changed = self.ws.update()
        self._after_update(changed)
        self.panel.focus_row(item.id)

    def randomize_numbers(self) -> None:
        """The ``random(dist, n)`` command draws again: raise the seed."""
        self._before()
        self._touch()
        self.doc.random_seed += 1
        self.ws.set_seed(self.doc.random_seed)
        changed = self.ws.update()
        self._after_update(changed)

    def import_csv(self, text: str) -> None:
        """Add a table filled from CSV / spreadsheet text."""
        from .table_row import MAX_TABLE_ROWS, split_csv

        self._before()
        self._touch()
        headers, rows = split_csv(text)
        columns = max(len(headers), 2)
        self._sync_timer.stop()
        item = self.doc.add_table(
            index=len(self.doc.items), columns=columns,
            rows=min(len(rows), MAX_TABLE_ROWS),
        )
        for i, header in enumerate(headers):
            item.columns[i].header = header
        for r, row in enumerate(rows[:MAX_TABLE_ROWS]):
            for c, value in enumerate(row[:columns]):
                item.rows[r][c] = value
        self.panel.sync_rows(self.doc.items)
        self._push_all()
        changed = self.ws.update()
        self._after_update(changed)

    def _on_residuals(self, id: int) -> None:
        """Add an ``e_1 = y_1 - (model)`` row under the regression row."""
        item = self.doc.item(id)
        info = self.ws.info(id)
        if item is None or info is None or info.node is None:
            return
        node = info.node
        if not isinstance(node, Regression) or not isinstance(node.left, Name):
            return
        model = strip_restrictions(node.right)
        text = (
            f"{strings.REG_RESIDUALS_NAME} = {node.left.name} - ({to_text(model)})"
        )
        self._before()
        self._touch()
        self._sync_workspace()
        new_item = self._new_item(index=self.doc.index(id) + 1, text=text)
        self.ws.set_line(new_item.id, text)
        changed = self.ws.update()
        self.panel.sync_rows(self.doc.items)
        self._after_update(changed)

    # -- trace ------------------------------------------------------------------------

    def _pick_curve(self, px: float, py: float) -> int | None:
        """Id of the curve closest to a press in physical pixels (within
        10 px), or ``None`` for empty space."""
        view = self.canvas.view
        best_id: int | None = None
        best_d = 10.0 * self.canvas.get_pixel_ratio()
        for id, payload in self._geoms.items():
            if not isinstance(payload, CurveResult) or id not in self._specs:
                continue
            pts = view.world_to_px(payload.segs.reshape(-1, 2))
            d = np.linalg.norm(pts - np.array([px, py]), axis=1)
            m = float(d.min()) if d.size else np.inf
            if m < best_d:
                best_d, best_id = m, id
        return best_id

    def _on_click(self, px: float, py: float) -> bool:
        """Short click: a ring toggles its pinned label; a curve selects
        itself (its notable points appear); empty space clears the choice."""
        if self._selected_id is not None:
            index = self.canvas.feature_at(px, py)
            if index is not None:
                self._toggle_pin(index)
                return True
        best_id = self._pick_curve(px, py)
        self._set_selected(best_id)
        if best_id is not None:
            self._request_features(best_id)
        return best_id is not None

    def _on_press(self, px: float, py: float) -> bool:
        """Still press for ``HOLD_MS``: the trace starts and follows the
        cursor.  A press on a notable point pins or unpins its label."""
        if self._selected_id is not None:
            index = self.canvas.feature_at(px, py)
            if index is not None:
                self._toggle_pin(index)
                return False
        best_id = self._pick_curve(px, py)
        if best_id is None:
            self._set_selected(None)
            return False
        if best_id not in self._traces:
            return False  # an object has no function to follow (phase 14a)
        self._trace_id = best_id
        self._trace_grid_px = None
        self._trace_t = None
        info = self._traces.get(best_id)
        if info is not None and info.kind in (LineKind.PARAMETRIC, LineKind.POLAR):
            payload = self._geoms[best_id]
            assert isinstance(payload, CurveResult)
            self._trace_t = payload.t
            # Cache the curve at the grid points: the nearest one to the
            # cursor picks the parameter, whose value is then recomputed.
            self._trace_grid_px = self.canvas.view.world_to_px(
                info.world(payload.t)[0].T
            )
        self._set_selected(best_id)
        self._request_features(best_id)
        self._on_trace_move(px, py)
        return True

    # -- notable points ---------------------------------------------------------

    def _set_selected(self, id: int | None) -> None:
        self._selected_id = id
        self._show_features()

    def _request_features(self, id: int) -> None:
        """Low-priority job: notable points of the curve in this view."""
        item = self.doc.item(id)
        info = self.ws.info(id)
        if item is None or info is None or not self._is_drawable(info) or id not in self._specs:
            return
        kind = info.result.plot_as or info.kind
        if kind not in (LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
            return
        seq = self._feature_seq[id] = self._feature_seq.get(id, 0) + 1
        partners = [
            trace
            for other, trace in self._traces.items()
            if other != id and other in self._specs and trace.kind is kind
        ]
        try:
            job = build_feature_job(
                self.ws, info, seq, self._view_state(), self._axes(), partners
            )
        except MathError:
            return
        if job is not None:
            self._worker.submit(job, low=True)

    def _on_feature_result(self, id: int, seq: int, payload: object) -> None:
        if seq != self._feature_seq.get(id) or not isinstance(payload, list):
            return
        self._features[id] = payload
        if id == self._selected_id:
            self._show_features()

    def _forget_features(self, id: int) -> None:
        if self._features.pop(id, None) is not None or self._pins.pop(id, None) is not None:
            if self._selected_id == id:
                self._selected_id = None
            self._show_features()

    def _show_features(self) -> None:
        """Rings on the selected curve; pinned labels always visible."""
        points: list[tuple[float, float]] = []
        labels: list[tuple[float, float, str]] = []
        if self._selected_id is not None and self._selected_id in self._specs:
            points.extend(
                (f.x, f.y) for f in self._features.get(self._selected_id, [])
            )
        for curve_id, pins in self._pins.items():
            if curve_id not in self._specs:
                continue  # hidden or stale curve: labels wait with it
            for x, y, text in pins:
                if (x, y) not in points:
                    points.append((x, y))
                labels.append((x, y, text))
        self.canvas.set_features(points)
        self.canvas.set_feature_labels(labels)

    def _toggle_pin(self, index: int) -> None:
        id = self._selected_id
        found = self._features.get(id or -1, [])
        if id is None or index >= len(found):
            return
        feature = found[index]
        pins = self._pins.setdefault(id, [])
        for stored in pins:
            if math.isclose(stored[0], feature.x, rel_tol=1e-9, abs_tol=1e-12) and \
                    math.isclose(stored[1], feature.y, rel_tol=1e-9, abs_tol=1e-12):
                pins.remove(stored)
                break
        else:
            pins.append((feature.x, feature.y, feature.text))
        if not pins:
            self._pins.pop(id, None)
        self._show_features()

    def _on_trace_move(self, px: float, py: float) -> None:
        if self._trace_id is None or self._trace_id not in self._traces:
            return
        info = self._traces[self._trace_id]
        view = self.canvas.view
        wx, wy = view.px_to_world((px, py))
        if info.kind is LineKind.EXPLICIT_Y:
            t = np.array([float(wx)], dtype=np.float64)
        elif info.kind is LineKind.EXPLICIT_X:
            t = np.array([float(wy)], dtype=np.float64)
        else:
            if self._trace_grid_px is None or self._trace_t is None:
                return
            d = np.linalg.norm(self._trace_grid_px - np.array([px, py]), axis=1)
            t = self._trace_t[int(np.argmin(d)) : int(np.argmin(d)) + 1]
        coords = info.world(t)[0, :, 0]  # re-evaluated, never interpolated
        x, y = float(coords[0]), float(coords[1])
        if not np.isfinite([x, y]).all():
            self.canvas.set_trace(None)
            return
        point_px = view.world_to_px(np.array([x, y]))
        text = strings.TRACE_FORMAT.format(
            x=self._format_number(x), y=self._format_number(y)
        )
        self.canvas.set_trace(float(point_px[0]), float(point_px[1]), text)

    def _on_trace_end(self) -> None:
        self._trace_id = None
        self._trace_grid_px = None
        self._trace_t = None
        self.canvas.set_trace(None)

    # -- formula / LaTeX conversion (phase 13a) ---------------------------------

    def focused_row_text(self) -> str:
        """Text of the row that last had focus; "" when there is none.

        Aiuto → «Formula in LaTeX…» opens with this text; the dialog never
        writes back to the document.
        """
        row_id = self.panel.last_focus()
        if row_id is None:
            return ""
        item = self.doc.item(row_id)
        return item.text if isinstance(item, ExpressionItem) else ""

    # -- GPU translation of the focused row (phase 12a) ------------------------

    def check_row_shader(self) -> None:
        """Aiuto → «Calcolo della riga…»: translate the last focused row.

        Shows whether the row is translatable for the GPU (with the WGSL
        text), computed on CPU (with the reason), or refused by the driver.
        For 2D inequalities (phase 12b) it reports where the row is
        **really** computed, with the reason when not on the GPU.  Phase
        12c extends this to surfaces and implicites: for a row whose grid
        runs on the GPU it also shows the maximum GPU/CPU discrepancy on
        10 000 points of the view and how many points are valid on only
        one side.
        """
        parent = self.parent()
        win = parent if isinstance(parent, QtWidgets.QWidget) else None
        row_id = self.panel.last_focus()
        info = self.ws.info(row_id) if row_id is not None else None
        if info is None or info.node is None:
            QtWidgets.QMessageBox.information(win, strings.SHADER_DIALOG_TITLE, strings.SHADER_NO_ROW)
            return
        if info.error is not None:
            QtWidgets.QMessageBox.information(
                win,
                strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + info.error.message,
            )
            return
        kind = info.result.plot_as or info.kind
        if kind is LineKind.INEQUALITY:
            self._check_inequality_shader(win, info)
            return
        if kind in _GRID_ROWS:
            self._check_grid_row(win, info)
            return
        target = self._shader_target(info)
        if target is None:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE, strings.SHADER_CPU_ROW
            )
            return
        node, variables, condition = target
        if condition:
            compiled = compile_condition(_atomic_comparisons([node]), variables, self.ws)
        else:
            compiled = compile_expr(node, variables, self.ws)
        if isinstance(compiled, Unsupported):
            QtWidgets.QMessageBox.information(
                win,
                strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + compiled.reason,
            )
            return
        assert isinstance(compiled, CompiledShader)
        if get_adapter() is None:
            QtWidgets.QMessageBox.warning(
                win, strings.SHADER_DIALOG_TITLE, strings.ERROR_NO_GPU
            )
            return
        error = check_shader(get_device(), compiled.source)
        if error is not None:
            print(compiled.source, file=sys.stderr)
            QtWidgets.QMessageBox.warning(
                win,
                strings.SHADER_DIALOG_TITLE,
                strings.SHADER_REJECTED + "\n\n" + error,
            )
            return
        self._show_shader_text(win, compiled.source)

    def _shader_target(
        self, info: LineInfo
    ) -> tuple[Node, tuple[str, ...], bool] | None:
        """``(node, variables, is_condition)`` of the accepted row kinds.

        Accepted: ``y = f(x)``, ``z = f(x, y)``, implicit 2D and 3D, 2D
        inequalities.  ``None`` means the row always stays on the CPU.
        The node is the one the drawing jobs use: the computed side for the
        explicit rows (``x^2`` and ``f(x) = x^2`` too), the whole relation
        with its restrictions for the others.
        """
        kind = info.result.plot_as or info.kind
        if kind in (LineKind.EXPLICIT_Y, LineKind.SURFACE_Z):
            node = self.ws.value_node(info.id)
            if node is None:
                return None
            node, restrictions = _unwrap_restrict(node)
            if isinstance(node, Equation):
                node = node.right
            variables = ("x",) if kind is LineKind.EXPLICIT_Y else ("x", "y")
            return (_rebuild_restrict(node, restrictions), variables, False)
        if info.node is None:
            return None
        if kind is LineKind.IMPLICIT:
            return (info.node, ("x", "y"), False)
        if kind is LineKind.IMPLICIT_3D:
            return (info.node, ("x", "y", "z"), False)
        if kind is LineKind.INEQUALITY:
            return (info.node, ("x", "y"), True)
        return None

    def _check_inequality_shader(
        self, win: QtWidgets.QWidget | None, info: LineInfo
    ) -> None:
        """«Calcolo della riga…» su una disequazione 2D: the real state.

        GPU fill when every condition of phase 12b holds, otherwise CPU
        with the Italian reason (row kind, log axis, zoom, setting,
        refused shader).
        """
        compiled, reason = self._region_translation(info)
        if reason is not None:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE, strings.SHADER_CPU + reason
            )
            return
        assert compiled is not None
        if get_adapter() is None:
            QtWidgets.QMessageBox.warning(
                win, strings.SHADER_DIALOG_TITLE, strings.ERROR_NO_GPU
            )
            return
        error = check_shader(get_device(), compiled.source)
        if error is not None:
            print(compiled.source, file=sys.stderr)
            QtWidgets.QMessageBox.warning(
                win,
                strings.SHADER_DIALOG_TITLE,
                strings.SHADER_REJECTED + "\n\n" + error,
            )
            return
        self._show_shader_text(win, compiled.source, strings.SHADER_GPU_ROW)

    def _check_grid_row(
        self, win: QtWidgets.QWidget | None, info: LineInfo
    ) -> None:
        """«Calcolo della riga…» su superfici e implicite (phase 12c).

        Reports the real state of the sampling grid; for a row that runs
        on the GPU it also compares about 10 000 points of the view
        between GPU and CPU, to expose translation errors invisible to
        the eye.
        """
        kind = info.result.plot_as or info.kind
        target, problem = self._grid_target(info, kind)
        if problem is not None:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE, strings.SHADER_CPU + problem
            )
            return
        if target is None:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE, strings.SHADER_CPU_ROW
            )
            return
        node, variables, coords, step, limits, n_points = target
        if not gpu_bridge.grid_accel_enabled():
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + strings.SHADER_REASON_SETTING,
            )
            return
        if get_adapter() is None:
            QtWidgets.QMessageBox.warning(
                win, strings.SHADER_DIALOG_TITLE, strings.ERROR_NO_GPU
            )
            return
        compiled = compile_expr(node, variables, self.ws)
        if isinstance(compiled, Unsupported):
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + compiled.reason,
            )
            return
        if n_points < gpu_bridge.MIN_POINTS_GPU:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + strings.SHADER_REASON_FEW_POINTS,
            )
            return
        if limits > 0.0 and step / limits <= gpu_bridge.GRID_PRECISION_LIMIT:
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + strings.SHADER_REASON_ZOOM,
            )
            return
        assert isinstance(compiled, CompiledShader)
        if gpu_bridge.get_bridge().rejected(compiled.source):
            QtWidgets.QMessageBox.information(
                win, strings.SHADER_DIALOG_TITLE,
                strings.SHADER_CPU + strings.SHADER_REASON_REJECTED,
            )
            return
        bridge = gpu_bridge.get_bridge()
        params = tuple(uniform_values(compiled, self.ws))
        gpu_vals = bridge.evaluate_here(compiled.source, params, coords)
        if gpu_vals is None:
            print(compiled.source, file=sys.stderr)
            QtWidgets.QMessageBox.warning(
                win, strings.SHADER_DIALOG_TITLE, strings.SHADER_REJECTED
            )
            return
        gsnap = _globals_snapshot(self.ws)
        cpu_node = _inline_variables(node, _var_nodes(self.ws))
        cpu_vals = np.asarray(
            _grid3_fn(cpu_node, gsnap, ("x", "y", "z"))(
                coords[:, 0], coords[:, 1], coords[:, 2]
            ),
            dtype=np.float64,
        )
        both = np.isfinite(cpu_vals) & np.isfinite(gpu_vals)
        one_side = int(np.count_nonzero(np.isfinite(cpu_vals) != np.isfinite(gpu_vals)))
        scale = float(np.median(np.abs(cpu_vals[both]))) if bool(both.any()) else 0.0
        floor = scale if scale > 0.0 else 1.0
        denom = np.maximum(np.abs(cpu_vals[both]), floor)
        err = (
            float(np.max(np.abs(gpu_vals[both] - cpu_vals[both]) / denom))
            if bool(both.any())
            else 0.0
        )
        extra = strings.SHADER_GPU_DIFF.format(
            err=f"{err:.1e}", one=one_side  # float32: around 1e-7
        )
        self._show_shader_text(win, compiled.source, strings.SHADER_OK, extra)

    def _grid_target(
        self, info: LineInfo, kind: LineKind
    ) -> tuple[tuple | None, str | None]:
        """``(target, reason)`` of the GPU grid check (phase 12c).

        ``target`` is ``(node, variables, coords, step, limits,
        n_points)``: the expression, the shader variables, about 10 000
        sample points of the view ``(n, 3)`` float64, the sampler's grid
        step, the largest absolute coordinate of the view and the size
        of the grid the sampler really builds.  ``reason`` is the
        Italian explanation when the view rules the GPU out (log axis);
        ``(None, None)`` means the row never runs on the GPU.
        """
        if kind is LineKind.IMPLICIT:
            view = self.canvas.view
            if view.log_x or view.log_y:
                return None, strings.SHADER_REASON_LOG
            if info.node is None:
                return None, None
            eq = _find_equation(info.node)
            if eq is None:
                return None, None
            xmin, ymin, xmax, ymax = view.bounds()
            node = Binary("-", eq.left, eq.right, eq.start, eq.end)
            gx, gy = np.meshgrid(
                np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100),
                indexing="ij",
            )
            coords = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
            w_px = max(int(round((xmax - xmin) / view.sx)), 1)
            h_px = max(int(round((ymax - ymin) / view.sy)), 1)
            return (
                (
                    node, ("x", "y"), coords, min(view.sx, view.sy),
                    max(abs(xmin), abs(ymin), abs(xmax), abs(ymax)),
                    w_px * h_px,
                ),
                None,
            )
        if self.canvas3d is None:
            return None, None
        cam = self.canvas3d.view
        if kind in (LineKind.SURFACE_Z, LineKind.SURFACE_Y, LineKind.SURFACE_X):
            raw = _unwrap_plot_node(self.ws.value_node(info.id) or info.node)
            if raw is None:
                return None, None
            if kind is LineKind.SURFACE_Z:
                variables = ("x", "y")
                u_lo, u_hi, v_lo, v_hi = cam.xmin, cam.xmax, cam.ymin, cam.ymax
            elif kind is LineKind.SURFACE_Y:
                variables = ("x", "z")
                u_lo, u_hi, v_lo, v_hi = cam.xmin, cam.xmax, cam.zmin, cam.zmax
            else:
                variables = ("y", "z")
                u_lo, u_hi, v_lo, v_hi = cam.ymin, cam.ymax, cam.zmin, cam.zmax
            gu, gv = np.meshgrid(
                np.linspace(u_lo, u_hi, 100), np.linspace(v_lo, v_hi, 100),
                indexing="ij",
            )
            coords = np.zeros((gu.size, 3))
            coords[:, ("x", "y", "z").index(variables[0])] = gu.ravel()
            coords[:, ("x", "y", "z").index(variables[1])] = gv.ravel()
            step = max((u_hi - u_lo) / GRID_FINE, (v_hi - v_lo) / GRID_FINE)
            limits = max(abs(b) for b in cam.box_limits())
            return (
                (raw, variables, coords, step, limits, GRID_FINE * GRID_FINE),
                None,
            )
        if kind in (LineKind.IMPLICIT_3D, LineKind.INEQUALITY_3D):
            node: Node
            if kind is LineKind.IMPLICIT_3D:
                if info.node is None:
                    return None, None
                eq = _find_equation(info.node)
                if eq is None:
                    return None, None
                node = Binary("-", eq.left, eq.right, eq.start, eq.end)
            else:
                raw = _unwrap_plot_node(self.ws.value_node(info.id) or info.node)
                if raw is None:
                    return None, None
                atomics = _atomic_comparisons([raw])
                if not atomics:
                    return None, None
                left, right, _op = atomics[0]
                node = Binary("-", left, right, left.start, right.end)
            bounds = cam.box_limits()
            axes = [
                np.linspace(bounds[2 * k], bounds[2 * k + 1], 22) for k in range(3)
            ]
            g0, g1, g2 = np.meshgrid(*axes, indexing="ij")
            coords = np.column_stack([g0.ravel(), g1.ravel(), g2.ravel()])
            step = max(
                bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]
            ) / COARSE_CELLS
            limits = max(abs(b) for b in bounds)
            return (
                (node, ("x", "y", "z"), coords, step, limits, (COARSE_CELLS + 1) ** 3),
                None,
            )
        return None, None

    def _show_shader_text(
        self, win: QtWidgets.QWidget | None, source: str,
        title: str = strings.SHADER_OK, extra: str = "",
    ) -> None:
        dialog = QtWidgets.QDialog(win)
        dialog.setWindowTitle(strings.SHADER_DIALOG_TITLE)
        dialog.resize(760, 520)
        layout = QtWidgets.QVBoxLayout(dialog)
        title_label = QtWidgets.QLabel(title)
        font = title_label.font()
        font.setBold(True)
        title_label.setFont(font)
        layout.addWidget(title_label)
        if extra:
            detail = QtWidgets.QLabel(extra)
            detail.setWordWrap(True)
            layout.addWidget(detail)
        text = QtWidgets.QPlainTextEdit(dialog)
        text.setReadOnly(True)
        text.setPlainText(source)
        text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(text, 1)
        button_row = QtWidgets.QHBoxLayout()
        button_row.addStretch(1)
        close = QtWidgets.QPushButton(strings.SHADER_CLOSE)
        close.clicked.connect(dialog.accept)
        button_row.addWidget(close)
        layout.addLayout(button_row)
        dialog.exec()

    def export_data(self) -> dict:
        """Current geometry in draw order, for the SVG writer."""
        order = self._draw_order()
        regions: list[RegionSpec] = []
        for i in order:
            spec = self._regions.get(i)
            if spec is None:
                continue
            if spec.shader is not None and spec.mask is None:
                # SVG has no shaders: the 2-px mask is sampled once,
                # only at export time (phase 12b).
                spec = self._export_region_mask(i, spec)
            regions.append(spec)
        return {
            "curves": [s for i in order for s in self._specs.get(i, ())],
            "regions": regions,
            "points": [self._point_specs[i] for i in order if i in self._point_specs],
        }

    def _export_region_mask(
        self, id: int, spec: RegionSpec
    ) -> RegionSpec:
        """A mask-snapshot ``RegionSpec`` for the SVG writer, or the
        shader spec unchanged when the condition cannot be sampled."""
        info = self.ws.info(id)
        view = self.canvas.view
        if info is None or info.node is None or view.log_x or view.log_y:
            return spec
        try:
            node = _inline_variables(info.node, _var_nodes(self.ws))
        except MathError:
            return spec
        atomics = _atomic_comparisons([node])
        if not atomics:
            return spec
        cond = _condition_fn(atomics, _globals_snapshot(self.ws))
        sx, sy = view.sx, view.sy
        w_px, h_px = int(view.width_px), int(view.height_px)
        mask = mask_grid(cond, view.cx, view.cy, sx, sy, w_px, h_px)
        snap = (
            view.axis_cx(), view.axis_cy(), float(sx), float(sy),
            float(w_px), float(h_px),
        )
        return RegionSpec(
            mask=mask, snap=snap, color=spec.color, opacity=spec.opacity
        )

    def export_targets(self) -> list[tuple[str, object]]:
        """(label, target) choices for the CSV export dialog."""
        targets: list[tuple[str, object]] = []
        for i, item in enumerate(self.doc.items, start=1):
            if isinstance(item, TableItem):
                if item.columns:
                    targets.append(
                        (strings.EXPORT_TARGET_TABLE.format(n=i), item)
                    )
            elif item.text.strip() and self._is_drawable(self.ws.info(item.id)):
                targets.append((strings.EXPORT_TARGET_CURVE.format(
                    n=i, text=item.text.strip()
                ), item.id))
        return targets

    def csv_text(self, target: object) -> str:
        """CSV text for one export target (a table item or a curve id)."""
        if isinstance(target, TableItem):
            return self._table_csv(target)
        return self._curve_csv(int(target))

    @staticmethod
    def _table_csv(item: TableItem) -> str:
        def cell(text: str) -> str:
            text = text.strip()
            if any(ch in text for ch in ',;"\n'):
                return '"' + text.replace('"', '""') + '"'
            return text

        lines = [",".join(cell(c.header) for c in item.columns)]
        for row in item.rows:
            if not any(cell(c) for c in row):
                continue
            lines.append(",".join(cell(c) for c in row))
        return "\n".join(lines) + "\n"

    def _curve_csv(self, id: int) -> str:
        payload = self._geoms.get(id)
        if not isinstance(payload, CurveResult) or payload.segs.shape[0] == 0:
            return ""
        lines: list[str] = []
        segs, groups = payload.segs, payload.groups
        run_break = np.r_[True, groups[1:] != groups[:-1]]
        run_end = np.r_[groups[1:] != groups[:-1], True]
        for i in np.nonzero(run_break)[0]:
            end = int(np.nonzero(run_end[i:])[0][0]) + i
            pts = np.vstack([segs[i : end + 1, 0, :], segs[end, 1]])
            for x, y in pts:
                lines.append(f"{x:.10g},{y:.10g}")
            lines.append("")  # blank line between polylines
        return "\n".join(lines) + "\n"


def _unwrap_restrict(node: Node) -> tuple[Node, list[Node]]:
    """``(inner, conditions)`` stripping the ``{ ... }`` wrappers."""
    conditions: list[Node] = []
    while isinstance(node, Restrict):
        conditions.append(node.condition)
        node = node.expr
    return node, list(reversed(conditions))


def _rebuild_restrict(node: Node, conditions: list[Node]) -> Node:
    """Wrap ``node`` again in its restrictions, innermost first."""
    for condition in conditions:
        node = Restrict(expr=node, condition=condition)
    return node


def _positive_value(text: str) -> float | None:
    """A manual grid step or limit text evaluated; ``None`` if unusable."""
    if not text or not text.strip():
        return None
    value = eval_text(text, float("nan"))
    return value if math.isfinite(value) and value > 0.0 else None


def _header_is_expression(header: str) -> bool:
    """True when a table header defines a computed (read-only) column."""
    kind = split_header(header)[0]
    return kind is not None and kind[0] == "expr"


def _latex_error(latex: str) -> MathError:
    """Why an unfinished LaTeX formula (phase 13b) does not parse."""
    try:
        parse_latex(latex)
    except MathError as error:
        return error
    return MathError(strings.ROW_INCOMPLETE, 0, 0)


def _is_blank(item: object) -> bool:
    """A row is empty when it has neither text nor an unfinished LaTeX
    formula (phase 13b)."""
    if not isinstance(item, ExpressionItem):
        return False
    return item.text == "" and item.latex is None


def _number_text(value: float) -> str:
    """Short plain-decimal text for a cell written back by a drag."""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _dash_params(style: LineStyle) -> tuple[float, float]:
    if style.dash == "dashed":
        return 9.0, 6.0
    if style.dash == "dotted":
        return max(1.2, 0.8 * style.width), max(3.0, 1.5 * style.width)
    return 0.0, 0.0
