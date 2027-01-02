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

import math

from ..core.ast import Binary, Call, CallOrMul, Equation, Node, Restrict
from ..core.classify import LineKind
from ..core.differentiate import differentiate
from ..core.document import ExpressionItem
from ..core.errors import MathError
from ..core.evaluator import Env, evaluate
from ..core.values import (
    KIND_GEOMETRY,
    GeometrySpec,
    expect_number,
    expect_point,
)
from ..core.workspace import LineInfo, Workspace
from ..render.view3d import View3D
from ..sampling.implicit3d import (
    CAP_GRID,
    COARSE_CELLS,
    Implicit3DMesh,
    sample_caps,
    sample_implicit3d,
)
from ..sampling.surfaces import SurfaceCancelled, sample_curve3d, surface_mesh
from .gpu_bridge import MIN_POINTS_GPU, GpuWrap, make_grid_spec
from .compute import (
    _EVAL_CHUNK,
    _CMP,
    _atomic_comparisons,
    _find_equation,
    _globals_snapshot,
    _inline_variables,
    _restriction_comparisons,
    _var_nodes,
    Job,
    eval_text,
)

# Grid density for surfaces: coarse while dragging, fine when resting.
GRID_COARSE = 128
GRID_FINE = 384

# Variables of the explicit surfaces ``z = f(x, y)`` and friends (phase
# 12c): the ones the GPU shader can take (only ``x``, ``y``, ``z``).
_SURFACE_VARS = {
    LineKind.SURFACE_Z: ("x", "y"),
    LineKind.SURFACE_Y: ("x", "z"),
    LineKind.SURFACE_X: ("y", "z"),
}


def _gpu_surface_fn(
    info: LineInfo, ws: Workspace, node: Node, gsnap: dict,
    names: tuple[str, str], cam: View3D, n: int,
) -> Callable | None:
    """GPU-wrapped ``f`` of an explicit surface, ``None`` to keep the CPU.

    The shader is compiled from the row as written (before the variables
    are inlined); precision and point count are gated by :class:`GpuWrap`.
    """
    if n * n < MIN_POINTS_GPU:
        return None  # coarse grid: always on the CPU, nothing to compile
    raw = _unwrap_plot_node(ws.value_node(info.id) or info.node)
    if raw is None:
        return None
    spec = make_grid_spec(raw, names, ws)
    if spec is None:
        return None
    axes = tuple(("x", "y", "z").index(name) for name in names)
    cpu = _grid_fn(node, gsnap, names)
    bounds = cam.box_limits()
    limits = max(abs(b) for b in bounds)
    step = max(
        (bounds[1] - bounds[0]) / n,
        (bounds[3] - bounds[2]) / n,
        (bounds[5] - bounds[4]) / n,
    )
    return GpuWrap(spec, cpu, axes, limits, step, recheck=False)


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


@dataclass
class Implicit3DPayload:
    """Level set(s) of ``F = 0`` plus the caps of an inequality: one
    surface per atomic comparison, filtered by the other conditions;
    ``caps`` covers the box faces where the whole condition holds."""

    surfaces: list[SurfacePayload]
    caps: SurfacePayload | None
    status: str  # "ok" | "empty" | "undefined" | "identity"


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


def _grid3_fn(node: Node, gsnap: dict, names: tuple[str, str, str]) -> Callable:
    """F(a, b, c) evaluated on float64 arrays of any shape, in chunks."""

    def f(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        shape = a.shape
        fa, fb, fc = a.reshape(-1), b.reshape(-1), c.reshape(-1)
        out = np.empty(fa.shape, dtype=np.float64)
        for start in range(0, out.size, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, out.size))
            with np.errstate(all="ignore"):
                data = expect_number(
                    evaluate(
                        node,
                        Env({names[0]: fa[sl], names[1]: fb[sl], names[2]: fc[sl]},
                            globals=gsnap),
                    )
                )
            arr = np.asarray(data, dtype=np.float64)
            out[sl] = np.broadcast_to(arr, fa[sl].shape).reshape(-1)
        return out.reshape(shape)

    return f


def _cond3_fn(
    atomics: list[tuple[Node, Node, str]], gsnap: dict
) -> Callable[[np.ndarray], np.ndarray]:
    """Bool mask of the conjunction of ``atomics`` at world points
    ``(n, 3)``."""

    def cond(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        out = np.ones(pts.shape[0], dtype=bool)
        for start in range(0, pts.shape[0], _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, pts.shape[0]))
            xs, ys, zs = pts[sl, 0], pts[sl, 1], pts[sl, 2]
            acc = np.ones(xs.shape, dtype=bool)
            with np.errstate(all="ignore"):
                for left, right, op in atomics:
                    env = Env({"x": xs, "y": ys, "z": zs}, globals=gsnap)
                    a = np.asarray(expect_number(evaluate(left, env)), dtype=np.float64)
                    b = np.asarray(expect_number(evaluate(right, env)), dtype=np.float64)
                    a, b = np.broadcast_arrays(a, b)
                    acc &= _CMP[op](a, b)
            out[sl] = acc
        return out

    return cond


def _grad_fn(node: Node, gsnap: dict, ws: Workspace | None) -> Callable | None:
    """Symbolic gradient of ``node`` wrt x, y, z; ``None`` when any
    partial derivative cannot be built (the sampler then falls back to
    numeric central differences)."""
    context = ws.function_defs() if ws is not None else None
    parts: list[Node] = []
    for var in ("x", "y", "z"):
        try:
            derived = differentiate(node, var, context)
        except (MathError, RecursionError):
            derived = None
        if derived is None:
            return None
        parts.append(derived)

    def grad(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        out = np.empty((pts.shape[0], 3), dtype=np.float64)
        for start in range(0, pts.shape[0], _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, pts.shape[0]))
            env_base = {"x": pts[sl, 0], "y": pts[sl, 1], "z": pts[sl, 2]}
            with np.errstate(all="ignore"):
                for k, part in enumerate(parts):
                    data = expect_number(evaluate(part, Env(env_base, globals=gsnap)))
                    out[sl, k] = np.broadcast_to(
                        np.asarray(data, dtype=np.float64), pts[sl, 0].shape
                    ).reshape(-1)
        return out

    return grad


def _to_cube_normals(norms_world: np.ndarray, half: np.ndarray) -> np.ndarray:
    """World normals to cube-space normals: the box map scales each axis
    by ``1/half``, so normals scale by ``half`` (then normalize)."""
    n = np.asarray(norms_world, dtype=np.float64) * half[None, :]
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(norm > 1e-300, n / np.where(norm > 1e-300, norm, 1.0), 0.0)


def _mesh_payload(mesh: Implicit3DMesh, half: np.ndarray) -> SurfacePayload:
    return SurfacePayload(
        verts=mesh.verts,
        norms=_to_cube_normals(mesh.norms, half),
        idx=mesh.idx,
    )


def _surface_position(
    kind: LineKind, node: Node, gsnap: dict, f: Callable | None = None
) -> tuple[Callable, tuple[str, str]]:
    """``position(u, v) -> (X, Y, Z)`` and the names of the parameters.

    ``f`` overrides the two-argument function of the explicit surfaces
    (phase 12c: the GPU wrapper is built by the caller)."""
    if kind is LineKind.SURFACE_Z:
        f = f if f is not None else _grid_fn(node, gsnap, ("x", "y"))

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return u, v, f(u, v)

        return pos, ("x", "y")
    if kind is LineKind.SURFACE_Y:  # y = f(x, z), parameters are (x, z)
        f = f if f is not None else _grid_fn(node, gsnap, ("x", "z"))

        def pos(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return u, f(u, v), v

        return pos, ("x", "z")
    if kind is LineKind.SURFACE_X:  # x = f(y, z), parameters are (y, z)
        f = f if f is not None else _grid_fn(node, gsnap, ("y", "z"))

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
            for k, c in enumerate(value[:3]):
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
            for k, c in enumerate(value[:3]):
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


def _unwrap_plot_node(node: Node | None) -> Node | None:
    """The expression a surface row samples: ``{ ... }`` restrictions
    and the ``var =`` head removed (the condition becomes the clip)."""
    for _ in range(4):
        if isinstance(node, Restrict):
            node = node.expr
        elif isinstance(node, Equation):
            node = node.right
        else:
            break
    return node


def _geometry3_payload(spec: GeometrySpec) -> Point3DPayload | Curve3DPayload:
    """A phase-14a geometry object in space: ``segment`` and ``vector``
    draw on the z = 0 plane; anything else draws nothing (the row says
    it is plane-only)."""
    empty_pts = Point3DPayload(pts=np.zeros((0, 3), np.float64))
    empty_segs = Curve3DPayload(
        segs=np.zeros((0, 2, 3)), groups=np.zeros(0, np.int32)
    )
    if spec.shape not in ("segment", "vector") or len(spec.coords) != 4:
        return empty_pts
    vals = [float(np.asarray(c, dtype=np.float64).reshape(-1)[0]) for c in spec.coords]
    if not all(math.isfinite(v) for v in vals):
        return empty_segs
    x1, y1, x2, y2 = vals
    segs = np.array([[[x1, y1, 0.0], [x2, y2, 0.0]]], dtype=np.float64)
    return Curve3DPayload(segs=segs, groups=np.zeros(1, np.int32))


def build_job3d(
    ws: Workspace,
    item: ExpressionItem,
    info: LineInfo,
    seq: int,
    view: View3D,
    coarse: bool,
    angle_scale: float = 1.0,
) -> Job | None:
    """A job computing the geometry of one drawable 3D row, or ``None``.
    ``angle_scale`` is the radians per theta unit of the angle setting
    (cylindrical and spherical coordinates)."""
    kind = info.result.plot_as or info.kind
    cam = view.clone_size(view.width_px, view.height_px)
    center = cam.center()
    half = cam.half_extents()

    if kind is LineKind.IMPLICIT_3D:
        return _job_implicit3d(ws, info, seq, cam, coarse)
    if kind is LineKind.INEQUALITY_3D:
        return _job_inequality3d(ws, info, seq, cam, coarse)
    if kind in (LineKind.SPHERE_3D, LineKind.TRIANGLE_3D):
        return _job_primitive(ws, info, kind, seq, cam, coarse)
    if kind in (LineKind.CYL_R, LineKind.CYL_Z, LineKind.SPH_RHO):
        return _job_polar_surface(ws, info, kind, item, seq, cam, coarse, angle_scale)

    node, gsnap = _snapshot(ws, info)
    node = _unwrap_plot_node(node)
    if node is None:
        return None
    # ``z = f(x, y) {x^2 + y^2 < 4}``: the mesh is cut triangle by
    # triangle with bisections along the edges (phase 11).
    clip = None
    if info.node is not None:
        restr = _restriction_comparisons(info.node)
        if restr:
            clip = _cond3_fn(restr, gsnap)

    if kind in (LineKind.SURFACE_Z, LineKind.SURFACE_Y, LineKind.SURFACE_X,
                LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
        n = GRID_COARSE if coarse else GRID_FINE
        # Phase 12c: the grid of an explicit surface may run on the GPU
        # (the shader is compiled from the row as written, interface
        # thread); bisections and normals stay on the CPU.
        f_gpu: Callable | None = None
        if kind in _SURFACE_VARS:
            f_gpu = _gpu_surface_fn(info, ws, node, gsnap, _SURFACE_VARS[kind], cam, n)
        position, (u_name, _v_name) = _surface_position(kind, node, gsnap, f=f_gpu)
        if kind in (LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
            u_lo, u_hi = (cam.xmin, cam.xmax) if u_name == "x" else (cam.ymin, cam.ymax)
            v_lo, v_hi = cam.zmin, cam.zmax
        else:
            if u_name == "x":
                u_lo, u_hi = cam.xmin, cam.xmax
            else:
                u_lo, u_hi = cam.ymin, cam.ymax
            v_lo, v_hi = (cam.ymin, cam.ymax) if kind is LineKind.SURFACE_Z else (cam.zmin, cam.zmax)

        def compute_surface(cancel: Callable[[], bool]) -> SurfacePayload:
            if isinstance(f_gpu, GpuWrap):
                f_gpu.cancel_fn = cancel
            verts, norms, _params, idx = surface_mesh(
                position, u_lo, u_hi, v_lo, v_hi, n, n, center, half, cancel,
                clip=clip,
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
                position, u_lo, u_hi, v_lo, v_hi, nu, nv, center, half, cancel,
                clip=clip,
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
                value = evaluate(node, Env(globals=gsnap))
            if value.kind == KIND_GEOMETRY:
                # Phase 14a: a 2D segment or vector is an object; in space
                # it keeps drawing on the z = 0 plane.  Every other
                # object is plane-only (the row says so).
                return _geometry3_payload(value.data)
            value = expect_point(value)
            coords = [np.asarray(c, dtype=np.float64).reshape(-1) for c in value][:3]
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


# -- implicit level sets, inequalities, primitives, polar surfaces ----------------


def _job_implicit3d(
    ws: Workspace, info: LineInfo, seq: int, cam: View3D, coarse: bool
) -> Job | None:
    """``F(x, y, z) = 0``: one marching-tetrahedra mesh, normals from
    the symbolic gradient when it exists (numeric fallback inside the
    sampler)."""
    raw = ws.value_node(info.id) or info.node
    if raw is None:
        return None
    node = _inline_variables(raw, _var_nodes(ws))
    gsnap = _globals_snapshot(ws)
    eq = _find_equation(node)
    if eq is None:
        return None
    fnode = Binary("-", eq.left, eq.right, eq.start, eq.end)
    f3: Callable = _grid3_fn(fnode, gsnap, ("x", "y", "z"))
    # Phase 12c: the lattice of F may run on the GPU; the shader comes
    # from the row as written and the near-zero points are rechecked.
    eq0 = _find_equation(raw)
    if eq0 is not None:
        spec = make_grid_spec(
            Binary("-", eq0.left, eq0.right, eq0.start, eq0.end),
            ("x", "y", "z"), ws,
        )
        if spec is not None:
            bounds0 = cam.box_limits()
            f3 = GpuWrap(
                spec, f3, (0, 1, 2),
                max(abs(b) for b in bounds0),
                max(bounds0[1] - bounds0[0], bounds0[3] - bounds0[2],
                    bounds0[5] - bounds0[4]) / COARSE_CELLS,
                recheck=True,
            )
    grad = _grad_fn(fnode, gsnap, ws)
    bounds = cam.box_limits()
    half = cam.half_extents()

    def compute_implicit(cancel: Callable[[], bool]) -> Implicit3DPayload:
        if isinstance(f3, GpuWrap):
            f3.cancel_fn = cancel
        mesh = sample_implicit3d(f3, bounds, coarse=coarse, grad=grad, cancel=cancel)
        if mesh.status != "ok":
            return Implicit3DPayload([], None, mesh.status)
        return Implicit3DPayload([_mesh_payload(mesh, half)], None, mesh.status)

    return Job(info.id, seq, compute_implicit)


def _job_inequality3d(
    ws: Workspace, info: LineInfo, seq: int, cam: View3D, coarse: bool
) -> Job | None:
    """``1 < x^2 + y^2 + z^2 < 4``: one boundary surface per atomic
    comparison, filtered by the other conditions, plus the caps on the
    box faces where the whole condition holds."""
    node = _unwrap_plot_node(ws.value_node(info.id) or info.node)
    if node is None:
        return None
    gsnap = _globals_snapshot(ws)
    atomics = _atomic_comparisons([node])
    if not atomics:
        return None
    conds = [_cond3_fn([a], gsnap) for a in atomics]
    cond_all = _cond3_fn(atomics, gsnap)
    bounds = cam.box_limits()
    half = cam.half_extents()
    # Phase 12c: the lattice of each F may run on the GPU (the shaders
    # are compiled here, on the interface thread); the caps and the
    # condition filters stay on the CPU.
    limits = max(abs(b) for b in bounds)
    step = max(bounds[1] - bounds[0], bounds[3] - bounds[2],
               bounds[5] - bounds[4]) / COARSE_CELLS
    fns: list[tuple[Callable, Callable | None]] = []
    for left, right, _op in atomics:
        fnode = Binary("-", left, right, left.start, right.end)
        f3: Callable = _grid3_fn(fnode, gsnap, ("x", "y", "z"))
        spec = make_grid_spec(fnode, ("x", "y", "z"), ws)
        if spec is not None:
            f3 = GpuWrap(spec, f3, (0, 1, 2), limits, step, recheck=True)
        fns.append((f3, _grad_fn(fnode, gsnap, ws)))

    def compute_inequality(cancel: Callable[[], bool]) -> Implicit3DPayload:
        for f3, _grad in fns:
            if isinstance(f3, GpuWrap):
                f3.cancel_fn = cancel
        surfaces: list[SurfacePayload] = []
        for i, (f3, grad) in enumerate(fns):
            mesh = sample_implicit3d(f3, bounds, coarse=coarse, grad=grad, cancel=cancel)
            if mesh.status != "ok" or mesh.idx.shape[0] == 0:
                continue
            keep = np.ones(mesh.verts.shape[0], dtype=bool)
            for j, cond in enumerate(conds):
                if j != i:
                    keep &= cond(mesh.verts)
            if not keep.any():
                continue
            tri = mesh.idx
            keep_tri = keep[tri].all(axis=1)
            if not keep_tri.any():
                continue
            surfaces.append(
                SurfacePayload(
                    verts=mesh.verts,
                    norms=_to_cube_normals(mesh.norms, half),
                    idx=tri[keep_tri].astype(np.int32),
                )
            )
        caps: SurfacePayload | None = None
        cap_mesh = sample_caps(
            cond_all, bounds, grid=CAP_GRID // 2 if coarse else CAP_GRID, cancel=cancel
        )
        if cap_mesh.status == "ok" and cap_mesh.idx.shape[0]:
            caps = _mesh_payload(cap_mesh, half)
        if not surfaces and caps is None:
            return Implicit3DPayload([], None, "empty")
        return Implicit3DPayload(surfaces, caps, "ok")

    return Job(info.id, seq, compute_inequality)


def _job_primitive(
    ws: Workspace, info: LineInfo, kind: LineKind, seq: int, cam: View3D,
    coarse: bool,
) -> Job | None:
    """``sphere(center, radius)`` (a UV mesh) and ``triangle(p, q, r)``
    (one triangle)."""
    node = info.node
    if node is None:
        return None
    gsnap = _globals_snapshot(ws)
    center = cam.center()
    half = cam.half_extents()
    n = GRID_COARSE if coarse else GRID_FINE

    if kind is LineKind.TRIANGLE_3D:
        def compute_tri(cancel: Callable[[], bool]) -> SurfacePayload:
            del cancel
            with np.errstate(all="ignore"):
                value = expect_point(evaluate(node, Env(globals=gsnap)))
            coords = [np.asarray(c, dtype=np.float64).reshape(-1) for c in value]
            if len(coords) < 3 or min(c.size for c in coords) < 3:
                return SurfacePayload(np.zeros((0, 3)), np.zeros((0, 3)),
                                      np.zeros((0, 3), np.int32))
            verts = np.stack([c[:3] for c in coords], axis=1)  # (3, 3)
            face = np.cross(verts[1] - verts[0], verts[2] - verts[0])
            norm = float(np.linalg.norm(face))
            unit = face / norm if norm > 1e-300 else np.zeros(3)
            norms = _to_cube_normals(np.tile(unit, (3, 1)), half)
            idx = np.array([[0, 1, 2]], dtype=np.int32)
            return SurfacePayload(verts=verts, norms=norms, idx=idx)

        return Job(info.id, seq, compute_tri)

    if not isinstance(node, (Call, CallOrMul)) or len(node.args) < 2:
        return None
    cnode, rnode = node.args[0], node.args[1]

    def compute_sphere(cancel: Callable[[], bool]) -> SurfacePayload:
        with np.errstate(all="ignore"):
            c = expect_point(evaluate(cnode, Env(globals=gsnap)))
            r_arr = expect_number(evaluate(rnode, Env(globals=gsnap))).reshape(-1)
        if r_arr.size == 0 or not np.isfinite(r_arr[0]) or r_arr[0] <= 0.0:
            return SurfacePayload(np.zeros((0, 3)), np.zeros((0, 3)),
                                  np.zeros((0, 3), np.int32))
        r = float(r_arr[0])
        cols = [float(np.asarray(a, dtype=np.float64).reshape(-1)[0]) for a in c[:3]]
        cols += [0.0] * (3 - len(cols))
        cx, cy, cz = cols

        def pos(u: np.ndarray, v: np.ndarray):
            cp, sp = np.cos(v), np.sin(v)
            return (cx + r * cp * np.cos(u), cy + r * cp * np.sin(u), cz + r * sp)

        verts, norms, _params, idx = surface_mesh(
            pos, 0.0, 2.0 * math.pi, -math.pi / 2.0, math.pi / 2.0,
            max(n // 2, 16), max(n // 2, 16), center, half, cancel,
        )
        return SurfacePayload(verts=verts, norms=norms, idx=idx)

    return Job(info.id, seq, compute_sphere)


def _job_polar_surface(
    ws: Workspace, info: LineInfo, kind: LineKind, item: ExpressionItem,
    seq: int, cam: View3D, coarse: bool, angle_scale: float,
) -> Job | None:
    """Cylindrical (``r = f(theta, z)``, ``z = f(r, theta)``) and
    spherical (``rho = f(theta, phi)``) rows: converted to a parametric
    surface here, the sampler never sees the coordinate names."""
    node, gsnap = _snapshot(ws, info)
    node = _unwrap_plot_node(node)
    if node is None:
        return None
    clip = None
    if info.node is not None:
        restr = _restriction_comparisons(info.node)
        if restr:
            clip = _cond3_fn(restr, gsnap)
    s = angle_scale if angle_scale > 0.0 else 1.0  # radians per user unit
    center = cam.center()
    half = cam.half_extents()
    full = 2.0 * math.pi / s
    if kind is LineKind.CYL_R:
        f = _grid_fn(node, gsnap, ("theta", "z"))

        def pos(u: np.ndarray, v: np.ndarray):
            r = f(u, v)
            return r * np.cos(u * s), r * np.sin(u * s), np.broadcast_to(v, u.shape)

        u_lo = eval_text(item.t_min, 0.0)
        u_hi = eval_text(item.t_max, full)
        v_lo, v_hi = cam.zmin, cam.zmax
    elif kind is LineKind.CYL_Z:
        f = _grid_fn(node, gsnap, ("r", "theta"))

        def pos2(u: np.ndarray, v: np.ndarray):
            return u * np.cos(v * s), u * np.sin(v * s), f(u, v)

        u_lo = eval_text(item.t_min, 0.0)
        u_hi = eval_text(item.t_max, math.hypot(*cam.half_extents()[:2]))
        v_lo = eval_text(item.v_min, 0.0)
        v_hi = eval_text(item.v_max, full)
        pos = pos2
    else:  # SPH_RHO: rho = f(theta, phi), phi = polar angle from +z
        f = _grid_fn(node, gsnap, ("theta", "phi"))

        def pos3(u: np.ndarray, v: np.ndarray):
            rho = f(u, v)
            sp, cp = np.sin(v * s), np.cos(v * s)
            return rho * sp * np.cos(u * s), rho * sp * np.sin(u * s), rho * cp

        u_lo = eval_text(item.t_min, 0.0)
        u_hi = eval_text(item.t_max, full)
        v_lo = eval_text(item.v_min, 0.0)
        v_hi = eval_text(item.v_max, math.pi / s)
    if not u_hi > u_lo:
        u_hi = u_lo + 1.0
    if not v_hi > v_lo:
        v_hi = v_lo + 1.0
    n = GRID_COARSE if coarse else GRID_FINE

    def compute_polar(cancel: Callable[[], bool]) -> SurfacePayload:
        verts, norms, _params, idx = surface_mesh(
            pos, u_lo, u_hi, v_lo, v_hi, n, n, center, half, cancel, clip=clip
        )
        return SurfacePayload(verts=verts, norms=norms, idx=idx)

    return Job(info.id, seq, compute_polar)


# ``SurfaceCancelled`` must not escape through the worker as an unknown
# error: the worker treats it like the 2D SamplingCancelled (job dropped).
__all__ = ["Curve3DPayload", "GRID_COARSE", "GRID_FINE", "Implicit3DPayload",
           "Point3DPayload", "SurfaceCancelled", "SurfacePayload", "build_job3d"]
