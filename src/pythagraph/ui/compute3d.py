"""Background geometry for 3D rows (surfaces, space curves, points).

Same snapshot discipline as :mod:`.compute`: the worker only receives
resolved AST nodes and plain callables, never the ``Workspace``.  The
position callbacks evaluate the row in chunks (fresh ``Env`` per chunk)
exactly like the 2D ``_xy_fn``.  Results carry *world* coordinates in
``float64``; the UI thread maps them into the cube and down to
``float32`` right before the GPU upload.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.ast import Node
from ..core.classify import LineKind
from ..core.document import ExpressionItem
from ..core.errors import MathError
from ..core.evaluator import Env, evaluate
from ..core.values import expect_number, expect_point
from ..core.workspace import LineInfo, Workspace
from ..render.view3d import View3D
from ..sampling.surfaces import SurfaceCancelled, sample_curve3d, surface_mesh
from .compute import (
    _EVAL_CHUNK,
    _globals_snapshot,
    _inline_variables,
    _var_nodes,
    Job,
    eval_text,
)

# Grid density for surfaces: coarse while dragging, fine when resting.
GRID_COARSE = 128
GRID_FINE = 384


@dataclass
class SurfacePayload:
    verts: np.ndarray  # (n, 3) world float64
    norms: np.ndarray  # (n, 3)
    idx: np.ndarray  # (m, 3) int32


@dataclass
class Curve3DPayload:
    segs: np.ndarray  # (n, 2, 3) world float64
    groups: np.ndarray  # (n,) int32


@dataclass
class Point3DPayload:
    pts: np.ndarray  # (n, 3) world float64


def _snapshot(ws: Workspace, info: LineInfo) -> tuple[Node, dict]:
    node = ws.value_node(info.id)
    if node is None:
        raise MathError("espressione vuota")
    return _inline_variables(node, _var_nodes(ws)), _globals_snapshot(ws)


def _grid_fn(node: Node, gsnap: dict, names: tuple[str, str]) -> Callable:
    """F(a, b) evaluated on float64 arrays of any shape, in chunks."""

    def f(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        shape = a.shape
        fa, fb = a.reshape(-1), b.reshape(-1)
        out = np.empty(fa.shape, dtype=np.float64)
        for start in range(0, out.size, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, out.size))
            with np.errstate(all="ignore"):
                data = expect_number(
                    evaluate(node, Env({names[0]: fa[sl], names[1]: fb[sl]}, globals=gsnap))
                )
            arr = np.asarray(data, dtype=np.float64)
            out[sl] = np.broadcast_to(arr, fa[sl].shape).reshape(-1)
        return out.reshape(shape)

    return f


def _axis_fn(node: Node, gsnap: dict, name: str) -> Callable:
    """f(single variable) on arrays of any shape, in chunks."""

    def f(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        fa = a.reshape(-1)
        out = np.empty(fa.shape, dtype=np.float64)
        for start in range(0, out.size, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, out.size))
            with np.errstate(all="ignore"):
                data = expect_number(evaluate(node, Env({name: fa[sl]}, globals=gsnap)))
            out[sl] = np.broadcast_to(np.asarray(data, dtype=np.float64),
                                      fa[sl].shape).reshape(-1)
        return out.reshape(a.shape)

    return f


def _surface_position(kind: LineKind, node: Node, gsnap: dict) -> tuple[Callable, tuple[str, str]]:
    """``position(u, v) -> (X, Y, Z)`` and the names of the parameters."""
    if kind is LineKind.SURFACE_Z:
        f = _grid_fn(node, gsnap, ("x", "y"))

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return u, v, f(u, v)

        return pos, ("x", "y")
    if kind is LineKind.SURFACE_Y:  # y = f(x, z), parameters are (x, z)
        f = _grid_fn(node, gsnap, ("x", "z"))

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return u, f(u, v), v

        return pos, ("x", "z")
    if kind is LineKind.SURFACE_X:  # x = f(y, z), parameters are (y, z)
        f = _grid_fn(node, gsnap, ("y", "z"))

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return f(u, v), u, v

        return pos, ("y", "z")
    if kind is LineKind.EXPLICIT_Y:  # cylinder y = f(x) extended along z
        f = _axis_fn(node, gsnap, "x")

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return u, f(u), np.broadcast_to(v, u.shape)

        return pos, ("x", "z")
    # EXPLICIT_X: cylinder x = f(y) extended along z.
    f = _axis_fn(node, gsnap, "y")

    def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return f(u), u, np.broadcast_to(v, u.shape)

    return pos, ("y", "z")


def _column(c: object, n: int) -> np.ndarray:
    """One coordinate array of a point value, forced to length ``n``."""
    arr = np.asarray(c, dtype=np.float64).reshape(-1)
    if arr.size == n:
        return arr
    if arr.size == 1:
        return np.full(n, float(arr[0]) if np.isfinite(arr[0]) else np.nan)
    out = np.full(n, np.nan)
    keep = min(arr.size, n)
    out[:keep] = arr[:keep]
    return out


def _parametric_surface_position(node: Node, gsnap: dict) -> Callable:
    """``position(u, v)`` for ``r(u, v) = (x, y, z)`` rows."""

    def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = u.shape
        fu, fv = u.reshape(-1), v.reshape(-1)
        n = fu.size
        out = np.full((n, 3), np.nan)
        for start in range(0, n, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, n))
            with np.errstate(all="ignore"):
                value = expect_point(evaluate(node, Env({"u": fu[sl], "v": fv[sl]},
                                                        globals=gsnap)))
            for k, c in enumerate(value.data[:3]):
                out[sl, k] = _column(c, fu[sl].size)
        return (out[:, 0].reshape(shape), out[:, 1].reshape(shape),
                out[:, 2].reshape(shape))

    return pos


def _curve_position(node: Node, gsnap: dict) -> Callable:
    """``position(t) -> (3, n)`` for 3D parametric curve rows.

    A coordinate that evaluates to several rows (a vector-valued family)
    contributes its first row only; families of 3D curves are a known
    limitation noted in ``docs/STATE.md``.
    """

    def pos(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        ft = t.reshape(-1)
        out = np.full((ft.size, 3), np.nan)
        for start in range(0, ft.size, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, ft.size))
            with np.errstate(all="ignore"):
                value = expect_point(evaluate(node, Env({"t": ft[sl]}, globals=gsnap)))
            for k, c in enumerate(value.data[:3]):
                arr = np.asarray(c, dtype=np.float64)
                if arr.ndim >= 2:
                    arr = arr.reshape(arr.shape[0], -1)[0]
                out[sl, k] = _column(arr, ft[sl].size)
        return out.T

    return pos


def _t_range(item: ExpressionItem) -> tuple[float, float]:
    lo = eval_text(item.t_min, 0.0)
    hi = eval_text(item.t_max, 1.0)
    if not hi > lo:
        hi = lo + 1.0
    return lo, hi


def build_job3d(
    ws: Workspace,
    item: ExpressionItem,
    info: LineInfo,
    seq: int,
    view: View3D,
    coarse: bool,
) -> Job | None:
    """A job computing the geometry of one drawable 3D row, or ``None``."""
    kind = info.result.plot_as or info.kind
    node, gsnap = _snapshot(ws, info)
    cam = view.clone_size(view.width_px, view.height_px)
    center = cam.center()
    half = cam.half_extents()

    if kind in (LineKind.SURFACE_Z, LineKind.SURFACE_Y, LineKind.SURFACE_X,
                LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
        position, (u_name, _v_name) = _surface_position(kind, node, gsnap)
        if kind in (LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
            u_lo, u_hi = (cam.xmin, cam.xmax) if u_name == "x" else (cam.ymin, cam.ymax)
            v_lo, v_hi = cam.zmin, cam.zmax
        else:
            if u_name == "x":
                u_lo, u_hi = cam.xmin, cam.xmax
            else:
                u_lo, u_hi = cam.ymin, cam.ymax
            v_lo, v_hi = (cam.ymin, cam.ymax) if kind is LineKind.SURFACE_Z else (cam.zmin, cam.zmax)
        n = GRID_COARSE if coarse else GRID_FINE

        def compute_surface(cancel: Callable[[], bool]) -> SurfacePayload:
            verts, norms, _params, idx = surface_mesh(
                position, u_lo, u_hi, v_lo, v_hi, n, n, center, half, cancel
            )
            return SurfacePayload(verts=verts, norms=norms, idx=idx)

        return Job(info.id, seq, compute_surface)

    if kind is LineKind.PARAMETRIC_SURFACE:
        position = _parametric_surface_position(node, gsnap)
        u_lo = eval_text(item.t_min, 0.0)
        u_hi = eval_text(item.t_max, 1.0)
        v_lo = eval_text(item.v_min, 0.0)
        v_hi = eval_text(item.v_max, 1.0)
        if not u_hi > u_lo:
            u_hi = u_lo + 1.0
        if not v_hi > v_lo:
            v_hi = v_lo + 1.0
        nu = GRID_COARSE if coarse else GRID_FINE
        nv = nu

        def compute_psurface(cancel: Callable[[], bool]) -> SurfacePayload:
            verts, norms, _params, idx = surface_mesh(
                position, u_lo, u_hi, v_lo, v_hi, nu, nv, center, half, cancel
            )
            return SurfacePayload(verts=verts, norms=norms, idx=idx)

        return Job(info.id, seq, compute_psurface)

    if kind is LineKind.PARAMETRIC_CURVE_3D:
        position = _curve_position(node, gsnap)
        t_lo, t_hi = _t_range(item)

        def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px, _depth, vis = cam.project(pts)
            return px, vis

        def compute_curve(cancel: Callable[[], bool]) -> Curve3DPayload:
            segs, groups = sample_curve3d(
                position, t_lo, t_hi, project,
                samples=128 if coarse else 512, cancel=cancel,
            )
            return Curve3DPayload(segs=segs, groups=groups)

        return Job(info.id, seq, compute_curve)

    if kind in (LineKind.POINT_3D, LineKind.POINT, LineKind.SEGMENT_3D):
        def compute_points(cancel: Callable[[], bool]) -> Point3DPayload | Curve3DPayload:
            del cancel
            with np.errstate(all="ignore"):
                value = expect_point(evaluate(node, Env(globals=gsnap)))
            coords = [np.asarray(c, dtype=np.float64).reshape(-1) for c in value.data][:3]
            if not coords:
                return Point3DPayload(pts=np.zeros((0, 3), np.float64))
            m = max(c.size for c in coords)
            cols = [_column(c, m) for c in coords]
            if len(cols) == 2:  # a 2D point drawn on the z = 0 plane
                cols.append(np.zeros(m))
            pts = np.stack(cols, axis=1)
            if kind is LineKind.SEGMENT_3D:
                k = pts.shape[0] // 2
                if k == 0:
                    return Curve3DPayload(segs=np.zeros((0, 2, 3)), groups=np.zeros(0, np.int32))
                segs = np.stack([pts[0: 2 * k: 2], pts[1: 2 * k: 2]], axis=1)
                keep = np.isfinite(segs).all(axis=(1, 2))
                groups = np.flatnonzero(keep).astype(np.int32)
                return Curve3DPayload(segs=segs[keep], groups=groups)
            pts = pts[np.isfinite(pts).all(axis=1)]
            return Point3DPayload(pts=pts)

        return Job(info.id, seq, compute_points)

    return None


# ``SurfaceCancelled`` must not escape through the worker as an unknown
# error: the worker treats it like the 2D SamplingCancelled (job dropped).
__all__ = ["Curve3DPayload", "GRID_COARSE", "GRID_FINE", "Point3DPayload",
           "SurfaceCancelled", "SurfacePayload", "build_job3d"]
