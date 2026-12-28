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
from ..core.document import ExpressionItem
from ..core.errors import MathError
from ..core.evaluator import SAMPLED_SET, Env, evaluate
from ..core.parser import parse
from ..core.values import Value, expect_number, expect_point
from ..core.workspace import LineInfo, Workspace
from ..sampling.adaptive import MARGIN_PX, SamplingCancelled
from ..sampling.explicit import sample_explicit_x, sample_explicit_y
from ..sampling.parametric import polar_period, sample_parametric, sample_polar

MAX_INLINE_NODES = 30_000
MAX_POINTS = 50_000
POLAR_DEFAULT_SPAN = 12.0 * math.pi

# View state the worker needs: world bounds and units per physical pixel.
ViewState = tuple[float, float, float, float, float, float]


@dataclass
class CurveResult:
    segs: np.ndarray  # (n, 2, 2) world float64
    groups: np.ndarray  # (n,) int32
    t: np.ndarray  # final parameter grid (trace support)


@dataclass
class PointResult:
    points: np.ndarray  # (n, 2) world float64, non-finite rows removed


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
            for left, right in zip(cond.operands, cond.operands[1:], strict=True):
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


def _world_fn(node: Node, gsnap: dict[str, Value], var: str, kind: LineKind) -> Callable:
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
                x = r * np.cos(t)[None, :]
                y = r * np.sin(t)[None, :]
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


def build_job(
    ws: Workspace,
    item: ExpressionItem,
    info: LineInfo,
    seq: int,
    view: ViewState,
) -> Built | None:
    """Prepare a snapshot job for one drawable line; ``None`` when the
    line cannot be turned into geometry."""
    kind = info.result.plot_as or info.kind
    node = ws.value_node(info.id)
    if node is None:
        return None
    xmin, ymin, xmax, ymax, sx, sy = view
    mx = MARGIN_PX * sx
    my = MARGIN_PX * sy
    gsnap = _globals_snapshot(ws)
    node = _inline_variables(node, _var_nodes(ws))

    if kind is LineKind.EXPLICIT_Y:
        var = ws.params(info.id)[0] if ws.params(info.id) else "x"
        dep = _number_fn(node, gsnap, var)
        anchors = constant_bounds(node, var)

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            segs, groups, t = sample_explicit_y(
                dep, xmin - mx, xmax + mx, sx, sy, ymin - my, ymax + my,
                anchors, cancel,
            )
            return CurveResult(segs, groups, t)

    elif kind is LineKind.EXPLICIT_X:
        var = ws.params(info.id)[0] if ws.params(info.id) else "y"
        dep = _number_fn(node, gsnap, var)
        anchors = constant_bounds(node, var)

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            segs, groups, t = sample_explicit_x(
                dep, ymin - my, ymax + my, sx, sy, xmin - mx, xmax + mx,
                anchors, cancel,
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

            segs, groups, t = sample_parametric(fx, gy, lo, hi, sx, sy, cancel)
            return CurveResult(segs, groups, t)

    elif kind is LineKind.POLAR:
        var = "theta"

        def rf(t: np.ndarray) -> np.ndarray:
            return expect_number(evaluate(node, Env({var: t}, globals=gsnap)))

        def compute(cancel: Callable[[], bool]) -> CurveResult:
            lo = eval_text(item.t_min, 0.0)
            if item.t_max:
                hi = eval_text(item.t_max, lo + POLAR_DEFAULT_SPAN)
            else:
                hi = lo + (polar_period(rf) or POLAR_DEFAULT_SPAN)
            if hi <= lo:
                hi = lo + POLAR_DEFAULT_SPAN
            segs, groups, t = sample_polar(rf, lo, hi, sx, sy, cancel)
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

    else:
        return None

    trace: TraceInfo | None = None
    if kind in (
        LineKind.EXPLICIT_Y,
        LineKind.EXPLICIT_X,
        LineKind.PARAMETRIC,
        LineKind.POLAR,
    ):
        trace = TraceInfo(kind, var, _world_fn(node, gsnap, var, kind))
    return Built(Job(info.id, seq, compute), trace)


# -- worker -----------------------------------------------------------------


class ComputeWorker(QtCore.QThread):
    """One worker thread: newest request per line wins."""

    result_ready = QtCore.Signal(int, int, object)  # id, seq, payload | None

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue[Job] = queue.Queue()
        self._lock = threading.Lock()
        self._latest: dict[int, int] = {}
        self._stopping = threading.Event()

    def submit(self, job: Job) -> None:
        with self._lock:
            if job.seq >= self._latest.get(job.id, -1):
                self._latest[job.id] = job.seq
        self._queue.put(job)

    def forget(self, id: int) -> None:
        with self._lock:
            self._latest.pop(id, None)

    def stop(self) -> None:
        """Ask the loop to exit and wait at most one second."""
        self._stopping.set()
        self.wait(1000)

    def run(self) -> None:  # noqa: N802 - Qt naming
        while not self._stopping.is_set():
            for job in self._drain():
                self._run_job(job)

    def _drain(self) -> list[Job]:
        """Take everything queued, keeping only the newest job per line."""
        batch: dict[int, Job] = {}
        try:
            first = self._queue.get(timeout=0.1)
        except queue.Empty:
            return []
        pending: list[Job] | None = [first]
        while pending is not None:
            for job in pending:
                batch[job.id] = job
            pending = None
            while True:
                try:
                    job = self._queue.get_nowait()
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
