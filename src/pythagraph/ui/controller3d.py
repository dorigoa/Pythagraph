"""3D geometry flow: rows -> jobs -> world payloads -> GPU specs.

A companion of :class:`~.controller.Controller` for the 3D canvas: the
2D controller keeps the mode and forwards the rows it classifies as
drawable in 3D.  The worker is the *same* :class:`ComputeWorker` (the
"newest per line id wins" rule then spans both modes); payloads are
distinguished by their type, so each controller simply ignores the
other mode's results.

World ``float64`` geometry coming back from the worker is mapped into
the cube and down to ``float32`` here, right before handing the specs
to the canvas — the only place the precision drop happens (the normals
were already computed in normalized space by the sampler).

When the box changes (wheel, Shift+drag) the stored world geometry is
mapped into the new box at once, so the picture follows the pointer; the
resampling that fills the new limits runs behind it, throttled.
"""

from __future__ import annotations

from dataclasses import replace

from PySide6 import QtCore

import numpy as np

from ..core import builtins
from ..core.classify import LineKind
from ..core.document import Document, ExpressionItem
from ..core.errors import MathError
from ..core.workspace import LineInfo, Workspace
from ..render import grid2d
from ..render.box3d import plane_steps
from ..render.lines3d import Line3DSpec, Point3DSpec
from ..render.mesh3d import SurfaceSpec, colormap_z
from ..render.view3d import View3D
from ..sampling.implicit3d import clip_triangles
from .compute import ComputeWorker
from .compute3d import (
    Curve3DPayload,
    Implicit3DPayload,
    Point3DPayload,
    SurfacePayload,
    build_job3d,
)
from .canvas3d import Canvas3D
from .expression_panel import ExpressionPanel
from .style_popup import parse_hex
from . import theme

# Kinds the 3D canvas draws (explicit rows become cylinders along z).
DRAWABLE3D = {
    LineKind.SURFACE_Z,
    LineKind.SURFACE_Y,
    LineKind.SURFACE_X,
    LineKind.EXPLICIT_Y,
    LineKind.EXPLICIT_X,
    LineKind.PARAMETRIC_SURFACE,
    LineKind.PARAMETRIC_CURVE_3D,
    LineKind.POINT_3D,
    LineKind.POINT,
    LineKind.SEGMENT_3D,
    LineKind.IMPLICIT_3D,
    LineKind.INEQUALITY_3D,
    LineKind.CYL_R,
    LineKind.CYL_Z,
    LineKind.SPH_RHO,
    LineKind.SPHERE_3D,
    LineKind.TRIANGLE_3D,
}
POINT_RADIUS_PX = 5.0
FINE_DELAY_MS = 220  # quiet time after an interaction before the 384 grid
VIEW_RESAMPLE_MS = 40  # at most one coarse resampling per interval
# Boundary surfaces and caps of an inequality: semi-transparent (phase 11).
IMPLIED_OPACITY = 0.55
SECTION_COLOR = (0.95, 0.55, 0.10)
SECTION_WIDTH_PX = 3.0


class Controller3D(QtCore.QObject):
    """Owns the payloads and GPU specs of the 3D scene."""

    def __init__(
        self,
        document: Document,
        workspace: Workspace,
        panel: ExpressionPanel,
        canvas: Canvas3D,
        worker: ComputeWorker,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.doc = document
        self.ws = workspace
        self.panel = panel
        self.canvas = canvas
        self._worker = worker
        self.active = False
        self._dark = False
        self._coarse = False

        self._geoms: dict[int, object] = {}
        self._seq: dict[int, int] = {}
        self._surfaces: dict[int, list[SurfaceSpec]] = {}
        # Center and half extents of the box the surface positions refer to.
        self._spec_box: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._curves: dict[int, Line3DSpec] = {}
        self._points: dict[int, Point3DSpec] = {}
        self._section_curve: Line3DSpec | None = None
        # Rows whose coarse geometry is still being computed.
        self._coarse_pending: set[int] = set()

        self._view_timer = QtCore.QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(VIEW_RESAMPLE_MS)
        self._view_timer.timeout.connect(self._resample_throttled)

        self._fine_timer = QtCore.QTimer(self)
        self._fine_timer.setSingleShot(True)
        self._fine_timer.setInterval(FINE_DELAY_MS)
        self._fine_timer.timeout.connect(self._go_fine)

        canvas.view_changed.connect(self._on_view_changed)
        canvas.interaction.connect(self._on_interaction)
        canvas.section_moved.connect(self._on_section)
        worker.result_ready.connect(self._on_result)

    # -- mode ---------------------------------------------------------------------

    def set_active(self, active: bool) -> None:
        """Activate on mode switch: rebuild everything for the new mode."""
        self.active = active
        if active:
            # The 2D mode numbers its jobs separately: without this, the
            # shared worker would drop the first 3D jobs as outdated.
            for id in self.ws.order():
                self._worker.forget(id)
            self._resample_all()
        else:
            self._fine_timer.stop()
            self._view_timer.stop()

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self._rebuild_all_specs()

    def is_drawable3d(self, info: LineInfo | None) -> bool:
        if info is None or info.error is not None:
            return False
        return (info.result.plot_as or info.kind) in DRAWABLE3D

    # -- sampling ---------------------------------------------------------------

    def resample_row(self, id: int) -> None:
        if self.active:
            self._resample({id})

    def resample_all(self) -> None:
        if not self.active:
            return
        if self._coarse:
            self._request_resample()
        else:
            self._resample_all()

    def mark_coarse(self) -> None:
        """A slider is moving: stay on the coarse grid until it rests."""
        if self.active:
            self._coarse = True
            self._fine_timer.start(FINE_DELAY_MS)

    def rebuild(self, id: int) -> None:
        """Style changed: rebuild the spec from the stored geometry."""
        self._rebuild_spec(id)
        if self.active:
            self._emit()

    def forget(self, id: int) -> None:
        self._worker.forget(id)
        had_geometry = self._geoms.pop(id, None) is not None
        self._seq.pop(id, None)
        self._coarse_pending.discard(id)
        self._surfaces.pop(id, None)
        self._spec_box.pop(id, None)
        self._curves.pop(id, None)
        self._points.pop(id, None)
        if had_geometry:
            self._rebuild_section()
        if self.active:
            self._emit()

    def forget_all(self) -> None:
        ids = set(self._geoms) | set(self._seq)
        self._geoms.clear()
        self._section_curve = None
        for id in ids:
            self.forget(id)

    def _resample(self, ids: set[int]) -> None:
        for id in ids:
            info = self.ws.info(id)
            item = self.doc.item(id)
            if not self.is_drawable3d(info) or item is None or not item.style.visible:
                self.forget(id)
                self._geoms.pop(id, None)
                continue
            seq = self._seq[id] = self._seq.get(id, 0) + 1
            assert info is not None and item is not None
            try:
                job = build_job3d(self.ws, item, info, seq, self.canvas.view,
                                  self._coarse, builtins.angle_scale())
            except MathError:
                job = None
            if job is None:
                self._coarse_pending.discard(id)
                self._geoms.pop(id, None)
                self._surfaces.pop(id, None)
                self._curves.pop(id, None)
                self._points.pop(id, None)
                continue
            if self._coarse:
                self._coarse_pending.add(id)
            else:
                self._coarse_pending.discard(id)
            self._worker.submit(job)

    def _resample_all(self) -> None:
        self._view_timer.stop()
        self._resample(set(self.ws.order()))

    def _on_view_changed(self) -> None:
        """New box: redraw the known geometry in it now, resample later."""
        if not self.active:
            return
        self._remap_specs()
        self._rebuild_section()
        self._emit()
        self._request_resample()

    def _request_resample(self) -> None:
        """Throttle, not debounce: a running timer is left alone, so a
        steady stream of events still produces geometry."""
        if not self._view_timer.isActive():
            self._view_timer.start()

    def _resample_throttled(self) -> None:
        if not self.active:
            return
        if self._coarse and self._coarse_pending:
            # A newer job would cancel the running one before it delivers.
            self._view_timer.start()
            return
        self._resample_all()

    def _on_interaction(self, started: bool) -> None:
        if not self.active:
            return
        if started:
            self._coarse = True
            self._fine_timer.stop()
        else:
            self._fine_timer.start(FINE_DELAY_MS)

    def _go_fine(self) -> None:
        if self._coarse:
            self._coarse = False
            self._resample_all()

    # -- results -----------------------------------------------------------------

    def _on_result(self, id: int, seq: int, payload: object) -> None:
        if self.doc.item(id) is None or seq != self._seq.get(id):
            return
        self._coarse_pending.discard(id)
        if payload is None:
            # A 3D row that failed: drop whatever it drew before.
            if self.is_drawable3d(self.ws.info(id)):
                self.forget(id)
            return
        if not isinstance(payload, (SurfacePayload, Curve3DPayload, Point3DPayload,
                                    Implicit3DPayload)):
            return
        self._geoms[id] = payload
        self._rebuild_spec(id)
        self._rebuild_section()
        if self.active:
            self._emit()

    def _rebuild_all_specs(self) -> None:
        for id in list(self._geoms):
            self._rebuild_spec(id)
        if self.active:
            self._emit()

    def _rebuild_spec(self, id: int) -> None:
        payload = self._geoms.get(id)
        item = self.doc.item(id)
        if payload is None or item is None:
            return
        # An edited row may have changed type (surface -> curve -> point).
        self._surfaces.pop(id, None)
        self._curves.pop(id, None)
        self._points.pop(id, None)
        view = self.canvas.view
        rgb = self._color(item.style.color)
        meshes = _drawn_meshes(payload)
        if meshes:
            opacity = (IMPLIED_OPACITY if isinstance(payload, Implicit3DPayload)
                       else item.style.opacity)
            self._surfaces[id] = [
                self._surface_spec(mesh, item, view, rgb, opacity) for mesh in meshes
            ]
            self._spec_box[id] = (view.center(), view.half_extents())
        elif isinstance(payload, Curve3DPayload):
            if payload.segs.size:
                box = view.world_to_box(payload.segs).astype(np.float32)
                self._curves[id] = Line3DSpec(
                    box, (*rgb, item.style.opacity), item.style.width
                )
        elif isinstance(payload, Point3DPayload):
            if payload.pts.size:
                box = view.world_to_box(payload.pts).astype(np.float32)
                self._points[id] = Point3DSpec(
                    box, (*rgb, item.style.opacity), POINT_RADIUS_PX
                )

    def _remap_specs(self) -> None:
        """Map the known geometry into the current box.  Surfaces only
        get a new offset and scale (computed in float64, applied by the
        GPU): their arrays stay the same, so nothing is uploaded again.
        Normals stay valid because panning and zooming preserve the
        proportions of the box.  Curves and points are small: remapped here."""
        view = self.canvas.view
        step = self._mesh_step(view)
        center, half = view.center(), view.half_extents()
        for id, payload in self._geoms.items():
            if id in self._surfaces:
                center0, half0 = self._spec_box[id]
                offset = tuple(((center0 - center) / half).tolist())
                scale = tuple((half0 / half).tolist())
                self._surfaces[id] = [
                    replace(spec, offset=offset, scale=scale, step=step)
                    for spec in self._surfaces[id]
                ]
            elif id in self._curves and isinstance(payload, Curve3DPayload):
                self._curves[id] = replace(
                    self._curves[id],
                    segs=view.world_to_box(payload.segs).astype(np.float32),
                )
            elif id in self._points and isinstance(payload, Point3DPayload):
                self._points[id] = replace(
                    self._points[id],
                    pts=view.world_to_box(payload.pts).astype(np.float32),
                )

    def _mesh_step(self, view: View3D) -> tuple[float, float, float]:
        """World spacing of the lines drawn on the surfaces."""
        ratio = self.canvas.get_pixel_ratio()
        step_x, step_y = plane_steps(view, ratio)
        upp = view.units_per_px() / max(ratio, 1e-6)
        step_z = grid2d.nice_step(upp * 0.5 * (view.zmax - view.zmin), 70.0)
        return step_x, step_y, step_z

    def _surface_spec(
        self, payload: SurfacePayload, item: ExpressionItem, view: View3D,
        rgb: tuple[float, float, float], opacity: float,
    ) -> SurfaceSpec:
        pos = view.world_to_box(payload.verts).astype(np.float32)
        nrm = np.ascontiguousarray(payload.norms, dtype=np.float32)
        if item.style.colormap:
            z = payload.verts[:, 2]
            finite = z[np.isfinite(z)]
            lo = float(finite.min()) if finite.size else 0.0
            hi = float(finite.max()) if finite.size else 1.0
            col = colormap_z(z, lo, hi)
        else:
            col = np.tile(np.asarray(rgb, np.float32), (pos.shape[0], 1))
        return SurfaceSpec(
            pos=pos, nrm=nrm, col=col, idx=payload.idx, color=rgb,
            opacity=opacity, mesh=item.style.mesh,
            step=self._mesh_step(view),
        )

    def _color(self, color: str) -> tuple[float, float, float]:
        return parse_hex(theme.lighten_hex(color) if self._dark else color)

    # -- row options --------------------------------------------------------------

    def set_uv_range(self, id: int, u_min: str, u_max: str, v_min: str,
                     v_max: str) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        item.t_min = u_min.strip() or None
        item.t_max = u_max.strip() or None
        item.v_min = v_min.strip() or None
        item.v_max = v_max.strip() or None
        self._resample({id})

    def set_surface_options(self, id: int, mesh: bool, colormap: bool) -> None:
        item = self.doc.item(id)
        if item is None:
            return
        item.style.mesh = mesh
        item.style.colormap = colormap
        self._rebuild_spec(id)
        if self.active:
            self._emit()

    def sync_options(self, id: int) -> None:
        """Push u/v texts and checkbox states into the row's option bar."""
        item = self.doc.item(id)
        if item is None:
            return
        self.panel.set_surface_options(
            id,
            item.t_min or "", item.t_max or "", item.v_min or "", item.v_max or "",
            item.style.mesh, item.style.colormap,
        )

    # -- emitting -----------------------------------------------------------------

    def _emit(self) -> None:
        order = [item.id for item in self.doc.items if not _is_table(item)]
        opaque: list[SurfaceSpec] = []
        transparent: list[SurfaceSpec] = []
        for i in order:
            for spec in self._surfaces.get(i, ()):
                if spec.opacity < 1.0:
                    transparent.append(spec)
                else:
                    opaque.append(spec)
        curves = [self._curves[i] for i in order if i in self._curves]
        if self._section_curve is not None:
            curves = [*curves, self._section_curve]
        points = [self._points[i] for i in order if i in self._points]
        self.canvas.set_surfaces(opaque)
        self.canvas.set_transparent(transparent)
        self.canvas.set_curves(curves)
        self.canvas.set_points(points)

    # -- section plane ------------------------------------------------------------------

    def _on_section(self, axis: str, t: float) -> None:
        """The section plane moved: recompute the highlighted curve of
        intersection with every surface mesh (phase 11)."""
        del t
        self._rebuild_section(axis)
        if self.active:
            self._emit()

    def _rebuild_section(self, axis: str | None = None) -> None:
        if axis is None:
            axis = self.canvas.section_axis
        self._section_curve = None
        if axis == "none":
            return
        view = self.canvas.view
        k = {"x": 0, "y": 1, "z": 2}[axis]
        lo = (view.xmin, view.ymin, view.zmin)[k]
        hi = (view.xmax, view.ymax, view.zmax)[k]
        normal = np.zeros(3)
        normal[k] = 1.0
        offset = lo + self.canvas.section_t * (hi - lo)
        parts: list[np.ndarray] = []
        for payload in self._geoms.values():
            meshes: list[tuple[np.ndarray, np.ndarray]] = []
            if isinstance(payload, SurfacePayload):
                meshes = [(payload.verts, payload.idx)]
            elif isinstance(payload, Implicit3DPayload):
                meshes = [(s.verts, s.idx) for s in payload.surfaces]
                if payload.caps is not None:
                    meshes.append((payload.caps.verts, payload.caps.idx))
            for verts, idx in meshes:
                segs = clip_triangles(verts, idx, normal, offset)
                if segs.shape[0]:
                    parts.append(segs)
        if parts:
            segs = np.concatenate(parts)
            box = view.world_to_box(segs).astype(np.float32)
            self._section_curve = Line3DSpec(
                box, (*SECTION_COLOR, 1.0), SECTION_WIDTH_PX
            )

    # -- STL export ---------------------------------------------------------------------

    def stl_meshes(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """World-space meshes (verts, idx) of every surface row, for the
        binary STL export (phase 11)."""
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for payload in self._geoms.values():
            if isinstance(payload, SurfacePayload):
                out.append((payload.verts, payload.idx))
            elif isinstance(payload, Implicit3DPayload):
                out.extend((s.verts, s.idx) for s in payload.surfaces)
                if payload.caps is not None:
                    out.append((payload.caps.verts, payload.caps.idx))
        return out

    def clear_scene(self) -> None:
        self.forget_all()
        self._geoms.clear()
        self._section_curve = None
        self.canvas.set_surfaces([])
        self.canvas.set_transparent([])
        self.canvas.set_curves([])
        self.canvas.set_points([])


def _drawn_meshes(payload: object) -> list[SurfacePayload]:
    """The non-empty meshes of a payload, in the order of its specs."""
    if isinstance(payload, SurfacePayload):
        meshes = [payload]
    elif isinstance(payload, Implicit3DPayload):
        meshes = [*payload.surfaces, *([payload.caps] if payload.caps else [])]
    else:
        return []
    return [m for m in meshes if m.verts.size and m.idx.size]


def _is_table(item: object) -> bool:
    from ..core.document import TableItem

    return isinstance(item, TableItem)
