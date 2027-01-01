"""Snapshotting and background computation of curve geometry.

The UI thread builds an **immutable snapshot** of a line (the resolved AST
with variable definitions inlined, plus the values of user functions) and
hands a :class:`Job` to a single worker thread.  The worker never touches
``Workspace`` nor Qt objects: it just calls the captured callables.  Each
request carries a per-line sequence number; superseded requests are
dropped before being started, and cancellation is checked at every
refinement level, so a pan or a dragged slider does not queue up work.

Results come back through a Qt signal; the receiver drops old numbers.
"""

from __future__ import annotations

import math
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore

from ..core.ast import (
    Binary,
    Compare,
    Equation,
    Name,
    Node,
    Piecewise,
    Point,
    Restrict,
    transform,
    walk,
)
from ..core.classify import LineKind, free_names
from ..core.differentiate import differentiate
from ..core.document import ExpressionItem
from ..core.errors import MathError
from ..core.evaluator import SAMPLED_SET, Env, evaluate
from ..core.parser import parse
from ..core.simplify import simplify
from ..core.values import Value, expect_number, expect_point, number
from ..core.workspace import LineInfo, Workspace
from ..sampling.adaptive import MARGIN_PX, SamplingCancelled
from ..sampling.explicit import sample_explicit_x, sample_explicit_y
from ..sampling.features import (
    YINT,
    Feature,
    find_curve_features,
    find_intersections,
)
from ..sampling.implicit import DRAG_CELL_PX, FINAL_CELL_PX, sample_implicit
from ..sampling.parametric import polar_period, sample_parametric, sample_polar
from ..sampling.chains import split_groups
from ..sampling.regions import bands, border_keep, clip_segments, mask_grid
from .gpu_bridge import GpuSpec, GpuWrap, make_grid_spec

MAX_INLINE_NODES = 30_000
MAX_POINTS = 50_000
# Phase 12b: the "always true / never true" state check samples cells four
# times wider than the 2-px fill mask (8 px), confirmed at 2 px.
STATE_CELL_PX = 8.0
POLAR_DEFAULT_SPAN = 12.0 * math.pi  # radians, converted to the angle unit
# Feature requests share the worker queue with curve jobs under a distinct
# id, so the per-line "newest wins" bookkeeping stays independent.
FEATURE_ID_BASE = 1_000_000_000

# View state the worker needs: world bounds and units per physical pixel.
ViewState = tuple[float, float, float, float, float, float]
# (log_x, log_y): when true the samplers work in log10 space, one step per
# pixel, and convert their results back to world at the end.
Axes = tuple[bool, bool]


def _ax(value: float, log: bool) -> float:
    """World bound to axis bound (log10 of positive, floored)."""
    return math.log10(max(value, 1e-300)) if log else value


def _edges(
    xmin: float, xmax: float, ymin: float, ymax: float,
    sx: float, sy: float, axes: Axes,
) -> tuple[float, float, float, float]:
    """View edges with the sampling margin, in axis units per axis."""
    log_x, log_y = axes
    mx = MARGIN_PX * sx
    my = MARGIN_PX * sy
    return (
        _ax(xmin, log_x) - mx,
        _ax(xmax, log_x) + mx,
        _ax(ymin, log_y) - my,
        _ax(ymax, log_y) + my,
    )


def _anchors_axis(anchors: tuple[float, ...], log: bool) -> tuple[float, ...]:
    if not log:
        return anchors
    return tuple(math.log10(a) for a in anchors if a > 0.0)


def _axis_curve(fn: Callable, axes: Axes) -> Callable:
    """``F(x, y)`` on world points as a function of axis coordinates."""
    log_x, log_y = axes
    if not (log_x or log_y):
        return fn

    def f(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        if log_x:
            xs = np.power(10.0, np.clip(np.asarray(xs, np.float64), -290.0, 290.0))
        if log_y:
            ys = np.power(10.0, np.clip(np.asarray(ys, np.float64), -290.0, 290.0))
        return fn(xs, ys)

    return f


def _to_world_pts(pts: np.ndarray, axes: Axes) -> np.ndarray:
    """Axis-space ``(n, 2)`` or ``(n, 2, 2)`` points back to world."""
    log_x, log_y = axes
    if pts.size == 0 or not (log_x or log_y):
        return pts
    out = pts.copy()
    if log_x:
        out[..., 0] = np.power(10.0, out[..., 0])
    if log_y:
        out[..., 1] = np.power(10.0, out[..., 1])
    return out


@dataclass
class CurveResult:
    segs: np.ndarray  # (n, 2, 2) world float64
    groups: np.ndarray  # (n,) int32
    t: np.ndarray  # final parameter grid (trace support)


@dataclass
class PointResult:
    points: np.ndarray  # (n, 2) world float64, non-finite rows removed


@dataclass
class ImplicitResult:
    """Curve of ``F(x, y) = 0``: segments, isolated degenerate dots, and
    a status (``"ok"``, ``"identity"``, ``"undefined"``)."""

    segs: np.ndarray  # (n, 2, 2) world float64
    groups: np.ndarray  # (n,) int32, contiguous runs
    points: np.ndarray  # (p, 2) world float64
    status: str


@dataclass
class RegressionResult:
    """Outcome of one ``y_1 ~ model`` fit.  ``message`` carries the clear
    Italian text when the fit failed; ``curve`` is the model drawn over
    ``x`` when the data list is ``x_1``."""

    params: dict[str, float]
    r2: float | None
    rmse: float
    linear: bool
    curve: CurveResult | None
    message: str | None


@dataclass
class RegionResult:
    """Filled region of an inequality plus its borders.

    ``tri`` (world float64) fills explicit bands, ``mask`` the general
    condition on 2-px cells, ``shader`` the generated WGSL evaluated per
    pixel on the GPU (phase 12b, with ``sliders`` in uniform order);
    ``snap`` is the view captured with the mask.  Each border is
    ``(segs, groups, strict)`` with strict meaning the dashed kind.
    """

    tri: np.ndarray | None
    mask: np.ndarray | None
    snap: tuple[float, float, float, float, float, float] | None
    borders: list[tuple[np.ndarray, np.ndarray, bool]]
    status: str
    shader: str | None = None
    sliders: tuple[str, ...] = ()


@dataclass
class Job:
    id: int
    seq: int
    compute: Callable[[Callable[[], bool]], object]


@dataclass
class TraceInfo:
    """What the controller needs to recompute a point on a curve."""

    kind: LineKind
    var: str
    world: Callable[[np.ndarray], np.ndarray]  # params -> (k, 2, S)


@dataclass
class Built:
    job: Job
    trace: TraceInfo | None


# -- constant restriction endpoints ---------------------------------------


def constant_bounds(node: Node, var: str) -> tuple[float, ...]:
    """Borders of constant restrictions like ``{x >= 0}`` on ``var``."""
    bounds: list[float] = []
    for n in walk(node):
        if isinstance(n, Restrict):
            conditions = [n.condition]
        elif isinstance(n, Piecewise):
            conditions = [c for c, _ in n.branches if c is not None]
        else:
            continue
        for cond in conditions:
            if not isinstance(cond, Compare):
                continue
            for left, right in zip(cond.operands, cond.operands[1:]):
                for known, other in ((left, right), (right, left)):
                    if isinstance(known, Name) and known.name == var:
                        if free_names(other) & SAMPLED_SET:
                            continue
                        try:
                            value = evaluate(other, Env())
                            bounds.append(float(expect_number(value).reshape(-1)[0]))
                        except (MathError, ValueError, IndexError):
                            pass
    return tuple(bounds)


def eval_text(text: str | None, default: float) -> float:
    """Evaluate a small expression (slider bounds, parameter limits)."""
    if not text or not text.strip():
        return default
    try:
        data = expect_number(evaluate(parse(text), Env()))
        flat = np.asarray(data, dtype=np.float64).reshape(-1)
        value = float(flat[0])
    except (MathError, ValueError, IndexError):
        return default
    return value if math.isfinite(value) else default


# -- snapshot ---------------------------------------------------------------


def _var_nodes(ws: Workspace) -> dict[str, Node]:
    """Right-hand nodes of plain variable definitions, for inlining."""
    nodes: dict[str, Node] = {}
    for line in ws.order():
        info = ws.info(line)
        if info is None or info.error is not None or info.node is None:
            continue
        if info.kind not in (LineKind.NUMBER_DEF, LineKind.VALUE_DEF):
            continue
        if isinstance(info.node, Equation) and isinstance(info.node.left, Name):
            right = ws.value_node(line)
            if right is not None:
                nodes[info.node.left.name] = right
    return nodes


def _inline_variables(node: Node, variables: dict[str, Node]) -> Node:
    """Substitute variable definitions until stable (cycles are excluded
    by the workspace); refuse runaway expansion."""
    result = node
    for _ in range(6):
        replaced = transform(
            result,
            lambda n: variables[n.name] if isinstance(n, Name) and n.name in variables else n,
        )
        if replaced == result:
            break
        result = replaced
    else:
        raise MathError("espressione troppo annidata")
    count = sum(1 for _ in walk(result))
    if count > MAX_INLINE_NODES:
        raise MathError("espressione troppo grande")
    return result


def _globals_snapshot(ws: Workspace) -> dict[str, Value]:
    """Values of user functions (and of variables computable without
    samples, for the bodies of those functions)."""
    out: dict[str, Value] = {}
    for name, line in ws.symbols.items():
        info = ws.info(line)
        if info is None or info.error is not None:
            continue
        try:
            out[name] = ws.value(line)
        except MathError:
            continue  # sampled variable: inlined into the curve node instead
    return out


def _number_fn(node: Node, gsnap: dict[str, Value], var: str) -> Callable:
    def f(t: np.ndarray) -> np.ndarray:
        data = expect_number(evaluate(node, Env({var: t}, globals=gsnap)))
        return data.reshape(1, -1) if data.ndim == 1 else data

    return f


def _world_fn(
    node: Node,
    gsnap: dict[str, Value],
    var: str,
    kind: LineKind,
    angle_scale: float = 1.0,
) -> Callable:
    def world(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            if kind is LineKind.PARAMETRIC:
                coords = expect_point(evaluate(node, Env({var: t}, globals=gsnap)))
                x = np.atleast_2d(coords[0])
                y = np.atleast_2d(coords[1])
            elif kind is LineKind.POLAR:
                r = np.atleast_2d(
                    expect_number(evaluate(node, Env({var: t}, globals=gsnap)))
                )
                x = r * np.cos(t * angle_scale)[None, :]
                y = r * np.sin(t * angle_scale)[None, :]
            elif kind is LineKind.EXPLICIT_X:
                x = np.atleast_2d(
                    expect_number(evaluate(node, Env({var: t}, globals=gsnap)))
                )
                y = np.broadcast_to(np.asarray(t)[None, :], x.shape)
            else:  # EXPLICIT_Y
                y = np.atleast_2d(
                    expect_number(evaluate(node, Env({var: t}, globals=gsnap)))
                )
                x = np.broadcast_to(np.asarray(t)[None, :], y.shape)
            n = max(x.shape[0], y.shape[0])
            x = np.broadcast_to(x, (n, t.shape[0]))
            y = np.broadcast_to(y, (n, t.shape[0]))
            return np.stack([x, y], axis=1)

    return world


# -- regression and distribution curves --------------------------------------


def _to_rows(data: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim >= 2:
        arr = arr[:, 0] if arr.shape[0] == n else arr.reshape(-1)
    arr = arr.reshape(-1)
    if arr.size == n:
        return arr
    if arr.size == 1:
        return np.full(n, float(arr[0])) if np.isfinite(arr[0]) else np.full(n, np.nan)
    out = np.full(n, np.nan)
    keep = min(arr.size, n)
    out[:keep] = arr[:keep]
    return out


def _build_regression(
    ws: Workspace, item: ExpressionItem, info: LineInfo, seq: int, view: ViewState,
    axes: Axes = (False, False),
) -> Built:
    """Snapshot of a ``y_1 ~ m x_1 + b`` line: the worker fits and may draw
    the fitted model as ``y = f(x)`` when the data list is ``x_1``."""
    from ..core import regression as fit_mod
    from ..core.ast import Regression as RegressionNode

    node = info.node
    if not isinstance(node, RegressionNode) or not isinstance(node.left, Name):
        return Built(Job(info.id, seq, lambda cancel: None), None)
    gsnap = _globals_snapshot(ws)
    param_names = tuple(info.regression_params)
    model = fit_mod.strip_restrictions(node.right)

    def value_of(name: str) -> np.ndarray | None:
        value = gsnap.get(name)
        if value is None or value.kind != "number":
            return None
        arr = np.asarray(value.data, dtype=np.float64)
        return arr.reshape(-1) if arr.ndim < 2 or arr.shape[-1] == 1 else None

    y_name = node.left.name
    y_full = value_of(y_name)
    if y_full is None:
        raise MathError(f"«{y_name}» deve essere una lista di numeri")
    n = int(y_full.size)
    data: dict[str, np.ndarray] = {}
    for ref in free_names(model):
        if ref in param_names or ref == y_name or ref not in gsnap:
            continue
        arr = value_of(ref)
        if arr is not None:
            data[ref] = arr

    def const(nd: Node) -> float:
        out = expect_number(evaluate(nd, Env(globals=gsnap)))
        flat = np.asarray(out, dtype=np.float64).reshape(-1)
        return float(flat[0]) if flat.size else float("nan")

    def model_fn(values: dict[str, float]) -> np.ndarray:
        local = {key: number(np.full(1, val)) for key, val in values.items()}
        env = Env(
            samples={name: arr.reshape(-1, 1) for name, arr in data.items()},
            globals=gsnap,
            local=local,
        )
        out = evaluate(model, env)
        return _to_rows(expect_number(out), n)

    bounds = fit_mod.parameter_bounds(node.right, frozenset(param_names), const)

    def compute(cancel: Callable[[], bool]) -> RegressionResult:
        def raise_cancel() -> None:
            if cancel():
                raise SamplingCancelled

        try:
            fit = fit_mod.fit(model, param_names, y_full, model_fn, bounds, raise_cancel)
        except MathError as error:
            return RegressionResult({}, None, 0.0, False, None, error.message)
        curve: CurveResult | None = None
        if "x_1" in data:
            curve = _model_curve(
                transform(
                    model,
                    lambda nd: (
                        Name("x", nd.start, nd.end)
                        if isinstance(nd, Name) and nd.name == "x_1"
                        else nd
                    ),
                ),
                fit.params,
                data,
                gsnap,
                cancel,
                view,
                axes,
            )
        return RegressionResult(fit.params, fit.r2, fit.rmse, fit.linear, curve, None)

    return Built(Job(info.id, seq, compute), None)


def _model_curve(
    model: Node,
    params: dict[str, float],
    data: dict[str, np.ndarray],
    gsnap: dict[str, Value],
    cancel: Callable[[], bool],
    view: ViewState,
    axes: Axes = (False, False),
) -> CurveResult | None:
    xmin, ymin, xmax, ymax, sx, sy = view
    local = {key: number(np.full(1, val)) for key, val in params.items()}
    samples = {name: arr.reshape(-1, 1) for name, arr in data.items() if name != "x_1"}

    def f(t: np.ndarray) -> np.ndarray:
        env = Env(samples=samples, globals=gsnap, local=local)
        env.samples["x"] = t
        out = _to_rows(expect_number(evaluate(model, env)), t.shape[0])
        return out.reshape(1, -1)

    ax_lo, ax_hi, ay_lo, ay_hi = _edges(xmin, xmax, ymin, ymax, sx, sy, axes)
    segs, groups, t = sample_explicit_y(
        f, ax_lo, ax_hi, sx, sy, ay_lo, ay_hi, (), cancel,
        log_x=axes[0], log_y=axes[1],
    )
    return CurveResult(segs, groups, t)


def _build_distribution(
    ws: Workspace, item: ExpressionItem, info: LineInfo, seq: int, view: ViewState,
    axes: Axes = (False, False),
) -> Built:
    """The density curve of ``normal(m, s)`` and friends: ``y = pdf(x)``."""
    from ..core.stats import dist_pdf
    from ..core.values import expect_dist

    spec = expect_dist(ws.value(info.id), "la distribuzione")
    name, params = spec.name, spec.keywords()
    xmin, ymin, xmax, ymax, sx, sy = view

    def f(t: np.ndarray) -> np.ndarray:
        return dist_pdf(name, params, t).reshape(1, -1)

    def compute(cancel: Callable[[], bool]) -> CurveResult:
        ax_lo, ax_hi, ay_lo, ay_hi = _edges(xmin, xmax, ymin, ymax, sx, sy, axes)
        segs, groups, t = sample_explicit_y(
            f, ax_lo, ax_hi, sx, sy, ay_lo, ay_hi, (), cancel,
            log_x=axes[0], log_y=axes[1],
        )
        return CurveResult(segs, groups, t)

    def world(t: np.ndarray) -> np.ndarray:
        x = np.broadcast_to(np.asarray(t)[None, :], (1, t.shape[0]))
        y = dist_pdf(name, params, t).reshape(1, -1)
        return np.stack([x, y], axis=1)

    trace = TraceInfo(LineKind.EXPLICIT_Y, "x", world)
    return Built(Job(info.id, seq, compute), trace)


# -- implicit curves and inequalities ----------------------------------------

_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
_CMP = {"<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal}
# The evaluator counts operations per Env: large grids are evaluated in
# chunks with a fresh Env each, so a big screen never hits MAX_OPS.
_EVAL_CHUNK = 1_000_000


def _xy_fn(node: Node, gsnap: dict[str, Value]) -> Callable:
    """Vectorized ``F(x, y)`` over float64 arrays of any shape."""

    def f(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        shape = xs.shape
        flat_x = xs.reshape(-1)
        flat_y = ys.reshape(-1)
        out = np.empty(flat_x.shape, dtype=np.float64)
        for start in range(0, out.size, _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, out.size))
            with np.errstate(all="ignore"):
                data = expect_number(
                    evaluate(node, Env({"x": flat_x[sl], "y": flat_y[sl]},
                                       globals=gsnap))
                )
            arr = np.asarray(data, dtype=np.float64)
            out[sl] = np.broadcast_to(arr, flat_x[sl].shape).reshape(-1)
        return out.reshape(shape)

    return f


def _atomic_comparisons(nodes: list[Node]) -> list[tuple[Node, Node, str]]:
    """Every adjacent ``left OP right`` pair, deduplicated."""
    seen: list[tuple[Node, Node, str]] = []
    for node in nodes:
        for n in walk(node):
            if not isinstance(n, Compare):
                continue
            for op, left, right in zip(n.ops, n.operands, n.operands[1:]):
                key = (left, right, op)
                if key not in seen:
                    seen.append(key)
    return seen


def _restriction_comparisons(node: Node) -> list[tuple[Node, Node, str]]:
    """Comparisons coming from ``{ ... }`` restrictions only."""
    conditions: list[Node] = []
    for n in walk(node):
        if isinstance(n, Restrict):
            conditions.append(n.condition)
    return _atomic_comparisons(conditions)


def _condition_fn(
    atomics: list[tuple[Node, Node, str]], gsnap: dict[str, Value]
) -> Callable[[np.ndarray], np.ndarray]:
    """Bool mask of the conjunction of ``atomics`` at world points."""

    def cond(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        out = np.ones(pts.shape[0], dtype=bool)
        for start in range(0, pts.shape[0], _EVAL_CHUNK):
            sl = slice(start, min(start + _EVAL_CHUNK, pts.shape[0]))
            xs, ys = pts[sl, 0], pts[sl, 1]
            acc = np.ones(xs.shape, dtype=bool)
            with np.errstate(all="ignore"):
                for left, right, op in atomics:
                    env = Env({"x": xs, "y": ys}, globals=gsnap)
                    a = np.asarray(expect_number(evaluate(left, env)), dtype=np.float64)
                    b = np.asarray(expect_number(evaluate(right, env)), dtype=np.float64)
                    a, b = np.broadcast_arrays(a, b)
                    acc &= _CMP[op](a, b)
            out[sl] = acc
        return out

    return cond


def _find_equation(node: Node) -> Equation | None:
    for n in walk(node):
        if isinstance(n, Equation):
            return n
    return None


def _explicit_form(node: Node) -> tuple[str, str, Node] | None:
    """``("x" | "y", op, g)`` meaning ``var OP g(other)``, else ``None``."""
    if not isinstance(node, Compare) or len(node.ops) != 1:
        return None
    op = node.ops[0]
    left, right = node.operands
    for known, other, flip in ((left, right, op), (right, left, _FLIP[op])):
        if (
            isinstance(known, Name)
            and known.name in ("x", "y")
            and known.name not in free_names(other)
        ):
            return (known.name, flip, other)
    return None


def build_job(
    ws: Workspace,
    item: ExpressionItem,
    info: LineInfo,
    seq: int,
    view: ViewState,
    coarse: bool = False,
    axes: Axes = (False, False),
    angle_scale: float = 1.0,
    region_shader: tuple[str, tuple[str, ...]] | None = None,
) -> Built | None:
    """Prepare a snapshot job for one drawable line; ``None`` when the
    line cannot be turned into geometry.  ``coarse`` samples while the
    slider or the view is being dragged (larger final cells).  ``axes``
    selects the logarithmic axes; ``angle_scale`` is the radians per
    ``theta`` unit of the angle setting.  ``region_shader`` (phase 12b) is
    the ``(source, sliders)`` of a general 2D inequality whose fill runs
    on the GPU: the worker then only checks the state and the borders."""
    kind = info.result.plot_as or info.kind
    if kind is LineKind.REGRESSION:
        return _build_regression(ws, item, info, seq, view, axes)
    if kind is LineKind.DISTRIBUTION:
        return _build_distribution(ws, item, info, seq, view, axes)
    if kind in (LineKind.IMPLICIT, LineKind.INEQUALITY):
        # Plot equations keep their Equation/Compare node: ``value_node``
        # strips the left-hand side of every equation (definition style).
        node = info.node
    else:
        node = ws.value_node(info.id)
    if node is None:
        return None
    xmin, ymin, xmax, ymax, sx, sy = view
    log_x, log_y = axes
    ax_lo, ax_hi, ay_lo, ay_hi = _edges(xmin, xmax, ymin, ymax, sx, sy, axes)
    target_px = DRAG_CELL_PX if coarse else FINAL_CELL_PX
    gsnap = _globals_snapshot(ws)
    node = _inline_variables(node, _var_nodes(ws))

    if kind is LineKind.EXPLICIT_Y:
        var = ws.params(info.id)[0] if ws.params(info.id) else "x"
        dep = _number_fn(node, gsnap, var)
        anchors = constant_bounds(node, var)

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            segs, groups, t = sample_explicit_y(
                dep, ax_lo, ax_hi, sx, sy, ay_lo, ay_hi,
                _anchors_axis(anchors, log_x), cancel, log_x=log_x, log_y=log_y,
            )
            return CurveResult(segs, groups, t)

    elif kind is LineKind.EXPLICIT_X:
        var = ws.params(info.id)[0] if ws.params(info.id) else "y"
        dep = _number_fn(node, gsnap, var)
        anchors = constant_bounds(node, var)

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            segs, groups, t = sample_explicit_x(
                dep, ay_lo, ay_hi, sx, sy, ax_lo, ax_hi,
                _anchors_axis(anchors, log_y), cancel, log_x=log_x, log_y=log_y,
            )
            return CurveResult(segs, groups, t)

    elif kind is LineKind.PARAMETRIC:
        if not isinstance(node, Point) or len(node.coords) != 2:
            return None
        var = "t"

        def range_now() -> tuple[float, float]:
            lo = eval_text(item.t_min, 0.0)
            hi = eval_text(item.t_max, 1.0)
            return (lo, hi) if hi > lo else (0.0, 1.0)

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            lo, hi = range_now()

            def fx(t: np.ndarray) -> np.ndarray:
                return expect_point(evaluate(node, Env({var: t}, globals=gsnap)))[0]

            def gy(t: np.ndarray) -> np.ndarray:
                return expect_point(evaluate(node, Env({var: t}, globals=gsnap)))[1]

            segs, groups, t = sample_parametric(
                fx, gy, lo, hi, sx, sy, cancel, log_x=log_x, log_y=log_y
            )
            return CurveResult(segs, groups, t)

    elif kind is LineKind.POLAR:
        var = "theta"
        span_user = POLAR_DEFAULT_SPAN / angle_scale  # 12 turns, in user unit

        def rf(t: np.ndarray) -> np.ndarray:
            return expect_number(evaluate(node, Env({var: t}, globals=gsnap)))

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            lo = eval_text(item.t_min, 0.0)
            if item.t_max:
                hi = eval_text(item.t_max, lo + span_user)
            else:
                hi = lo + (polar_period(rf, angle_scale=angle_scale) or span_user)
            if hi <= lo:
                hi = lo + span_user
            segs, groups, t = sample_polar(
                rf, lo, hi, sx, sy, cancel, angle_scale, log_x, log_y
            )
            return CurveResult(segs, groups, t)

    elif kind is LineKind.POINT:

        def compute(cancel: Callable[[], bool]) -> PointResult | None:
            value = evaluate(node, Env(globals=gsnap))
            coords = expect_point(value)
            cols = [np.asarray(c, dtype=np.float64).reshape(-1) for c in coords[:2]]
            n = min(len(c) for c in cols)
            if n == 0:
                return None
            pts = np.stack(cols[:2], axis=1)[:MAX_POINTS]
            keep = np.isfinite(pts).all(axis=1)
            return PointResult(pts[keep])

    elif kind is LineKind.IMPLICIT:
        eq = _find_equation(node)
        if eq is None:
            return None
        fcpu = _xy_fn(Binary("-", eq.left, eq.right, eq.start, eq.end), gsnap)
        curve_fn: Callable = fcpu
        if not (log_x or log_y) and info.node is not None:
            # Phase 12c: the grid of F may run on the GPU.  The shader is
            # compiled from the row as written (sliders stay symbols) and
            # the near-zero points are rechecked on the CPU.
            eq0 = _find_equation(info.node)
            if eq0 is not None:
                spec = make_grid_spec(
                    Binary("-", eq0.left, eq0.right, eq0.start, eq0.end),
                    ("x", "y"), ws,
                )
                if spec is not None:
                    curve_fn = GpuWrap(
                        spec, fcpu, (0, 1),
                        max(abs(xmin), abs(ymin), abs(xmax), abs(ymax)),
                        min(sx, sy) * target_px, recheck=True,
                    )
        curve = _axis_curve(curve_fn, axes)
        restr = _restriction_comparisons(node)
        clip = _condition_fn(restr, gsnap) if restr else None

        def compute(cancel: Callable[[], bool]) -> ImplicitResult:
            if isinstance(curve_fn, GpuWrap):
                curve_fn.cancel_fn = cancel
            segs, groups, dots, status = sample_implicit(
                curve, _ax(xmin, log_x), _ax(ymin, log_y),
                _ax(xmax, log_x), _ax(ymax, log_y), sx, sy,
                target_px=target_px, cancel=cancel,
            )
            segs = _to_world_pts(segs, axes)
            dots = _to_world_pts(dots, axes)
            if status == "ok" and clip is not None:
                segs, groups = clip_segments(segs, groups, clip)
                if dots.shape[0]:
                    dots = dots[clip(dots)]
            return ImplicitResult(segs, groups, dots, status)

    elif kind is LineKind.INEQUALITY:
        top = node.expr if isinstance(node, Restrict) else node
        has_restriction = any(isinstance(n, Restrict) for n in walk(node))
        atomics = _atomic_comparisons([node])
        if not atomics:
            return None
        cond = _condition_fn(atomics, gsnap)
        # Phase 12c: the border grids of F may run on the GPU.  The specs
        # are compiled here (interface thread), from the row as written;
        # the state masks stay on the CPU.
        grid_limits = max(abs(xmin), abs(ymin), abs(xmax), abs(ymax))
        grid_step = min(sx, sy) * target_px
        border_specs: list[GpuSpec | None] = []
        # ``atomics`` has the sliders already replaced by numbers: its text
        # would change, and be compiled again, at every slider step.
        written = _atomic_comparisons([info.node]) if info.node is not None else []
        if len(written) != len(atomics):
            written = atomics
        for left, right, _op in written:
            spec = None
            if not (log_x or log_y):
                spec = make_grid_spec(
                    Binary("-", left, right, left.start, right.end), ("x", "y"), ws,
                )
            border_specs.append(spec)

        def compute(cancel: Callable[[], bool]) -> RegionResult:
            explicit = None if has_restriction else _explicit_form(top)
            if explicit is not None:
                var, op, gnode = explicit  # ``var OP g(other)``
                svar = "y" if var == "x" else "x"
                dep = _number_fn(gnode, gsnap, svar)
                anchors = constant_bounds(gnode, svar)
                high = op in (">", ">=")
                if var == "y":
                    csegs, cgroups, _ = sample_explicit_y(
                        dep, ax_lo, ax_hi, sx, sy, ay_lo, ay_hi,
                        _anchors_axis(anchors, log_x), cancel,
                        log_x=log_x, log_y=log_y,
                    )
                    axis, edge = 1, (ymax if high else ymin)
                else:
                    csegs, cgroups, _ = sample_explicit_x(
                        dep, ay_lo, ay_hi, sx, sy, ax_lo, ax_hi,
                        _anchors_axis(anchors, log_y), cancel,
                        log_x=log_x, log_y=log_y,
                    )
                    axis, edge = 0, (xmax if high else xmin)
                tri = bands(csegs, cgroups, axis, edge)
                strict = op in ("<", ">")
                return RegionResult(
                    tri=tri, mask=None, snap=None,
                    borders=[(csegs, cgroups, strict)], status="ok",
                )
            # General condition: the mask cells are 2 px squares, so the
            # grid is uniform in axis space; snap is stored in axis space
            # too and the canvas maps it with the view's axis center.
            ax_lo0, ay_lo0 = _ax(xmin, log_x), _ax(ymin, log_y)
            ax_hi0, ay_hi0 = _ax(xmax, log_x), _ax(ymax, log_y)
            acx, acy = 0.5 * (ax_lo0 + ax_hi0), 0.5 * (ay_lo0 + ay_hi0)
            w_px = max(int(round((ax_hi0 - ax_lo0) / sx)), 1)
            h_px = max(int(round((ay_hi0 - ay_lo0) / sy)), 1)
            cx = math.pow(10.0, acx) if log_x else acx
            cy = math.pow(10.0, acy) if log_y else acy

            def borders_now() -> list[tuple[np.ndarray, np.ndarray, bool]]:
                out: list[tuple[np.ndarray, np.ndarray, bool]] = []
                for i, (left, right, op) in enumerate(atomics):
                    if cancel():
                        raise SamplingCancelled
                    fn: Callable = _xy_fn(
                        Binary("-", left, right, left.start, right.end), gsnap
                    )
                    if border_specs[i] is not None:
                        fn = GpuWrap(
                            border_specs[i], fn, (0, 1),
                            grid_limits, grid_step, recheck=True,
                        )
                        fn.cancel_fn = cancel
                    bs, bg, _dots, status = sample_implicit(
                        _axis_curve(fn, axes), ax_lo0, ay_lo0, ax_hi0, ay_hi0,
                        sx, sy, target_px=target_px, cancel=cancel,
                    )
                    if status != "ok" or bs.shape[0] == 0:
                        continue
                    bs = _to_world_pts(bs, axes)
                    keep = border_keep(bs, cond, fn, sx, sy)
                    out.append((bs[keep], split_groups(bg, keep), op in ("<", ">")))
                return out

            if region_shader is not None:
                # GPU fill (phase 12b): no mask is uploaded, the shader
                # evaluates the condition per pixel.  The worker only
                # decides the state ("sempre vera"/"mai vera") with a
                # coarse mask, confirmed at 2 px before declaring it.
                source, sliders = region_shader
                coarse_mask = mask_grid(
                    cond, cx, cy, sx, sy, w_px, h_px, log_x, log_y,
                    cell_px=STATE_CELL_PX,
                )
                if not coarse_mask.any():
                    fine = mask_grid(cond, cx, cy, sx, sy, w_px, h_px, log_x, log_y)
                    if not fine.any():
                        return RegionResult(None, None, None, [], "empty")
                elif bool(coarse_mask.all()):
                    fine = mask_grid(cond, cx, cy, sx, sy, w_px, h_px, log_x, log_y)
                    if bool(fine.all()):
                        # The whole view is inside the region: filled, no border.
                        return RegionResult(
                            None, None, None, [], "identity",
                            shader=source, sliders=sliders,
                        )
                return RegionResult(
                    None, None, None, borders_now(), "ok",
                    shader=source, sliders=sliders,
                )
            mask = mask_grid(cond, cx, cy, sx, sy, w_px, h_px, log_x, log_y)
            if not mask.any():
                return RegionResult(None, None, None, [], "empty")
            snap = (acx, acy, float(sx), float(sy), float(w_px), float(h_px))
            if bool(mask.all()):
                return RegionResult(None, mask, snap, [], "identity")
            return RegionResult(None, mask, snap, borders_now(), "ok")

    else:
        return None

    trace: TraceInfo | None = None
    if kind in (
        LineKind.EXPLICIT_Y,
        LineKind.EXPLICIT_X,
        LineKind.PARAMETRIC,
        LineKind.POLAR,
    ):
        trace = TraceInfo(kind, var, _world_fn(node, gsnap, var, kind, angle_scale))
    return Built(Job(info.id, seq, compute), trace)


# -- notable points ----------------------------------------------------------


def _row0_fn(node: Node, gsnap: dict[str, Value], var: str) -> Callable:
    """Scalar curve: first output row of the node over ``var`` samples."""

    def f(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            data = expect_number(evaluate(node, Env({var: t}, globals=gsnap)))
        arr = np.asarray(data, dtype=np.float64)
        return arr[0] if arr.ndim == 2 else arr.reshape(-1)

    return f


def _richardson_fn(f: Callable[[np.ndarray], np.ndarray]) -> Callable:
    """Numeric derivative fallback for a 1-D curve in the parameter."""

    def d(ts: np.ndarray) -> np.ndarray:
        ts = np.asarray(ts, dtype=np.float64)
        h = np.finfo(np.float64).eps ** (1.0 / 3.0) * np.maximum(1.0, np.abs(ts))

        def dd(hh: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                return (f(ts + hh) - f(ts - hh)) / (2.0 * hh)

        with np.errstate(all="ignore"):
            return (4.0 * dd(0.5 * h) - dd(h)) / 3.0

    return d


def _axis_log(ts: np.ndarray, log: bool) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float64)
    return np.power(10.0, np.clip(ts, -290.0, 290.0)) if log else ts


def _partner_fn(trace: TraceInfo, axes: Axes) -> Callable:
    """A partner curve as ``param -> first row``, reading axis parameters."""
    log = axes[0] if trace.kind is LineKind.EXPLICIT_Y else axes[1]
    row = 1 if trace.kind is LineKind.EXPLICIT_Y else 0

    def g(ts: np.ndarray) -> np.ndarray:
        pts = trace.world(_axis_log(ts, log))
        return np.asarray(pts, dtype=np.float64)[0, row]

    return g


def build_feature_job(
    ws: Workspace,
    info: LineInfo,
    seq: int,
    view: ViewState,
    axes: Axes = (False, False),
    partners: list[TraceInfo] | None = None,
) -> Job | None:
    """Snapshot job for the notable points of one explicit curve, in the
    current view.  The search runs in axis coordinates (log axes included)
    and results are returned as world-coordinate ``Feature`` objects."""
    kind = info.result.plot_as or info.kind
    if kind not in (LineKind.EXPLICIT_Y, LineKind.EXPLICIT_X):
        return None
    node = ws.value_node(info.id)
    if node is None:
        return None
    params = ws.params(info.id)
    var = params[0] if params else ("x" if kind is LineKind.EXPLICIT_Y else "y")
    gsnap = _globals_snapshot(ws)
    defs = ws.function_defs()
    try:
        node = _inline_variables(node, _var_nodes(ws))
    except MathError:
        return None
    # ``sx``/``sy`` are world units per physical pixel (see render/view2d).
    xmin, ymin, xmax, ymax, sx, sy = view
    log_x, log_y = axes
    if kind is LineKind.EXPLICIT_Y:
        lo, hi, upp, log_p = _ax(xmin, log_x), _ax(xmax, log_x), sx, log_x
    else:
        lo, hi, upp, log_p = _ax(ymin, log_y), _ax(ymax, log_y), sy, log_y

    def to_xy(t: float, h: float) -> tuple[float, float]:
        if kind is LineKind.EXPLICIT_Y:
            return (math.pow(10.0, t) if log_x else t, h)
        return (h, math.pow(10.0, t) if log_y else t)

    def compute(cancel: Callable[[], bool]) -> list[Feature]:
        if cancel():
            raise SamplingCancelled
        f_world = _row0_fn(node, gsnap, var)

        def f_axis(ts: np.ndarray) -> np.ndarray:
            return f_world(_axis_log(ts, log_p))

        sym = simplify(differentiate(node, var, defs))
        if sym is not None:
            d_world = _row0_fn(sym, gsnap, var)

            def df_axis(ts: np.ndarray) -> np.ndarray:
                with np.errstate(all="ignore"):
                    base = d_world(_axis_log(ts, log_p))
                    if log_p:
                        return base * (math.log(10.0) * _axis_log(ts, True))
                    return base

        else:  # recursion, randomness, list functions: numeric derivative
            df_axis = _richardson_fn(f_axis)
        found = find_curve_features(f_axis, df_axis, lo, hi, upp, to_xy)
        if kind is LineKind.EXPLICIT_Y and log_x:
            # Axis 0 is x = 1 on a logarithmic axis: not an axis crossing.
            found = [ft for ft in found if ft.kind != YINT]
        for trace in partners or []:
            if cancel():
                raise SamplingCancelled
            if trace.kind is not kind:
                continue  # intersections need a shared parameter
            found = found + find_intersections(
                f_axis, _partner_fn(trace, axes), lo, hi, upp, to_xy
            )
        return found

    return Job(FEATURE_ID_BASE + info.id, seq, compute)


# -- worker -----------------------------------------------------------------


class ComputeWorker(QtCore.QThread):
    """One worker thread: newest request per line wins.  Feature jobs sit
    in a second queue and only run while the curve queue is empty."""

    result_ready = QtCore.Signal(int, int, object)  # id, seq, payload | None

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue[Job] = queue.Queue()
        self._low: queue.Queue[Job] = queue.Queue()
        self._lock = threading.Lock()
        self._latest: dict[int, int] = {}
        self._stopping = threading.Event()

    def submit(self, job: Job, low: bool = False) -> None:
        with self._lock:
            if job.seq >= self._latest.get(job.id, -1):
                self._latest[job.id] = job.seq
        (self._low if low else self._queue).put(job)

    def forget(self, id: int) -> None:
        with self._lock:
            self._latest.pop(id, None)

    def stop(self) -> None:
        """Ask the loop to exit and wait at most one second."""
        self._stopping.set()
        self.wait(1000)

    def run(self) -> None:  # noqa: N802 - Qt naming
        while not self._stopping.is_set():
            jobs = self._drain(self._queue, block=True)
            if jobs:
                for job in jobs:
                    self._run_job(job)
                continue
            # No curve work: use the idle time for notable points.
            idle = self._drain(self._low, block=True)
            for job in idle:
                if not self._queue.empty():
                    break  # curve work came back: features can wait
                self._run_job(job)

    def _drain(self, q: queue.Queue[Job], block: bool) -> list[Job]:
        """Take everything queued, keeping only the newest job per line."""
        batch: dict[int, Job] = {}
        first: Job | None = None
        try:
            first = q.get(timeout=0.1) if block else q.get_nowait()
        except queue.Empty:
            return []
        pending: list[Job] | None = [first]
        while pending is not None:
            for job in pending:
                batch[job.id] = job
            pending = None
            while True:
                try:
                    job = q.get_nowait()
                except queue.Empty:
                    break
                if pending is None:
                    pending = []
                pending.append(job)
        return [
            job
            for job in batch.values()
            if job.seq >= self._latest.get(job.id, job.seq)
        ]

    def _run_job(self, job: Job) -> None:
        try:
            payload = job.compute(lambda: self._superseded(job))
        except SamplingCancelled:
            return
        except (MathError, ValueError, ZeroDivisionError, OverflowError):
            payload = None
        except Exception:  # a broken row must never kill the worker thread
            import traceback

            traceback.print_exc()
            payload = None
        if self._superseded(job):
            return
        self.result_ready.emit(job.id, job.seq, payload)

    def _superseded(self, job: Job) -> bool:
        with self._lock:
            return self._latest.get(job.id, job.seq) > job.seq
