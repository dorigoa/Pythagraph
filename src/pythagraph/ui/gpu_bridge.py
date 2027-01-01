"""Worker-thread to interface-thread handoff for GPU evaluation (phase 12c).

wgpu may only be used from a single thread, so the compute worker never
touches the device: it prepares a request, sends it with a queued Qt
signal and waits in 50 ms steps, checking the cancellation of the job,
the closing of the application and a 2-second deadline; beyond it the
request is abandoned and the caller falls back to the CPU.  The
interface thread runs the request and answers; a response arriving
after the abandonment is ignored.  Requests carry at most 250 000
points, so the interface never stalls on one block.

This module also holds the «Accelerazione del calcolo» state and the
:class:`GpuWrap` wrapper: same signature as the CPU grid functions, GPU
only for grids of at least 100 000 points with enough precision, CPU
otherwise (vertices, bisections and refinements stay on the CPU in
``float64`` anyway).
"""

from __future__ import annotations

import math
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PySide6 import QtCore

from ..codegen.wgsl import Unsupported, compile_expr, uniform_values
from ..core.workspace import Workspace
from ..render.compute import GpuCompute
from ..render.gpu import get_adapter, get_device
from ..sampling.adaptive import SamplingCancelled

MIN_POINTS_GPU = 100_000  # below it the transfer costs more than the math
BLOCK_POINTS = 250_000  # max points per request, to keep the UI fluid
WAIT_STEP_S = 0.05  # the wait checks cancellation this often
TIMEOUT_S = 2.0  # beyond it the request is abandoned, CPU takes over
GRID_PRECISION_LIMIT = 1e-5  # grid step / max(|limits|), like the fills
RECHECK_REL = 1e-4  # |F| below this fraction of the median: recheck on CPU

_acc_auto = True  # «Accelerazione del calcolo» (Impostazioni menu)


def set_grid_accel(auto: bool) -> None:
    """Impostazioni → «Accelerazione del calcolo»: grids on the GPU too."""
    global _acc_auto
    _acc_auto = bool(auto)


def grid_accel_enabled() -> bool:
    return _acc_auto


@dataclass(frozen=True)
class GpuSpec:
    """A compiled row ready for the GPU: WGSL text and slider values.

    Built on the interface thread when the job is created (the worker
    never sees the ``Workspace``); ``params`` are frozen with it.
    """

    source: str
    params: tuple[float, ...]


def make_grid_spec(
    node: object, variables: tuple[str, ...], ws: Workspace
) -> GpuSpec | None:
    """Compile ``node`` and read the sliders, on the interface thread.

    ``None`` when the row cannot run on the GPU: setting off, no GPU,
    expression not translatable, or shader already refused by the driver.
    """
    if not grid_accel_enabled() or get_adapter() is None:
        return None
    compiled = compile_expr(node, variables, ws)
    if isinstance(compiled, Unsupported):
        return None
    if get_bridge().rejected(compiled.source):
        return None
    return GpuSpec(compiled.source, tuple(uniform_values(compiled, ws)))


# -- thread handoff ----------------------------------------------------------


@dataclass(eq=False)  # compared by identity: requests live in a set
class _Request:
    source: str
    params: tuple[float, ...]
    coords: np.ndarray
    result: np.ndarray | None = None
    abandoned: bool = False
    done: threading.Event = field(default_factory=threading.Event)


class _Executor(QtCore.QObject):
    """Interface-thread side: owns the device and runs the requests."""

    request = QtCore.Signal(object)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._compute: GpuCompute | None = None
        self._broken = False
        self._pending: set[_Request] = set()
        self._lock = threading.Lock()
        self._closed = False
        # Always queued: the worker emits, the interface thread executes.
        self.request.connect(
            self._run, QtCore.Qt.ConnectionType.QueuedConnection
        )

    def compute(self) -> GpuCompute | None:
        """The device-backed evaluator, created on first use; a failure
        is reported once and never retried."""
        if self._compute is None and not self._broken:
            try:
                self._compute = GpuCompute(get_device())
            except Exception as exc:
                self._broken = True
                print(f"compute: GPU non utilizzabile ({exc})", file=sys.stderr)
        return self._compute

    @property
    def closed(self) -> bool:
        return self._closed

    def rejected(self, source: str) -> bool:
        comp = self.compute()
        return comp is not None and comp.rejected(source)

    def submit(self, req: _Request) -> None:
        """Worker thread: queue one request (queued signal, then wait)."""
        with self._lock:
            if self._closed:
                req.abandoned = True
                return
            self._pending.add(req)
        self.request.emit(req)

    @QtCore.Slot(object)
    def _run(self, req: _Request) -> None:
        """Interface thread: run unless abandoned or closed."""
        with self._lock:
            self._pending.discard(req)
            if self._closed or req.abandoned:
                return
        try:
            comp = self.compute()
            req.result = (
                comp.evaluate(req.source, req.params, req.coords)
                if comp is not None
                else None
            )
        except Exception:  # a broken row must never kill the event loop
            traceback.print_exc()
            req.result = None
        req.done.set()

    def evaluate_here(
        self, source: str, params: Sequence[float], coords: np.ndarray
    ) -> np.ndarray | None:
        """Direct evaluation on the interface thread (Aiuto menu)."""
        comp = self.compute()
        return comp.evaluate(source, params, coords) if comp is not None else None

    def abort(self) -> None:
        """Application closing: wake every waiter, refuse new requests."""
        with self._lock:
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
        for req in pending:
            req.abandoned = True
            req.done.set()


class GpuBridge:
    """Queue between the compute worker and the interface thread."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        self._exec = _Executor(parent)

    @property
    def closed(self) -> bool:
        return self._exec.closed

    def rejected(self, source: str) -> bool:
        return self._exec.rejected(source)

    def evaluate_here(
        self, source: str, params: Sequence[float], coords: np.ndarray
    ) -> np.ndarray | None:
        return self._exec.evaluate_here(source, params, coords)

    def evaluate(
        self,
        source: str,
        params: Sequence[float],
        coords: np.ndarray,
        cancel: Callable[[], bool] | None = None,
    ) -> np.ndarray | None:
        """Worker thread: split into blocks, send each and wait.

        Returns ``None`` when the request failed, was abandoned or timed
        out: the caller falls back to the CPU function.
        """
        coords = np.asarray(coords, dtype=np.float64)
        n = int(coords.shape[0])
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, BLOCK_POINTS):
            stop = min(start + BLOCK_POINTS, n)
            req = _Request(source, tuple(params), coords[start:stop])
            self._exec.submit(req)
            if not self._await(req, cancel):
                return None
            if req.result is None:
                return None
            out[start:stop] = req.result
        return out

    def _await(self, req: _Request, cancel: Callable[[], bool] | None) -> bool:
        """Wait in small steps; ``False`` means give up on this request."""
        deadline = time.monotonic() + TIMEOUT_S
        while not req.done.wait(WAIT_STEP_S):
            if self._exec.closed or req.abandoned:
                return False
            if cancel is not None and cancel():
                req.abandoned = True
                return False
            if time.monotonic() > deadline:
                req.abandoned = True
                return False
        return not req.abandoned and not self._exec.closed

    def close(self) -> None:
        self._exec.abort()


_bridge: GpuBridge | None = None


def get_bridge(parent: QtCore.QObject | None = None) -> GpuBridge:
    """The singleton bridge, created on the interface thread."""
    global _bridge
    if _bridge is None:
        _bridge = GpuBridge(parent)
    return _bridge


# -- the wrapper around the CPU grid functions --------------------------------


class GpuWrap:
    """Same signature as ``_xy_fn`` / ``_grid_fn`` / ``_grid3_fn``.

    Points below :data:`MIN_POINTS_GPU`, low precision views and every
    failure go to the CPU function; the caller does not notice.  With
    ``recheck`` (implicit rows) the points the GPU left invalid or close
    to zero are re-evaluated on the CPU: in ``float32`` the sign of ``F``
    near the surface can be wrong and open holes.  "Close to zero" is
    measured on the first grid of the job: the later calls (refinements,
    crossings) only see points near the surface, and their own median
    would leave nothing to recheck.
    """

    def __init__(
        self,
        spec: GpuSpec,
        cpu_fn: Callable[..., np.ndarray],
        arg_axes: Sequence[int],
        limits: float,
        step: float,
        recheck: bool,
    ) -> None:
        self._spec = spec
        self._cpu = cpu_fn
        self._axes = tuple(arg_axes)
        self._recheck = recheck
        self._scale: float | None = None  # median |F| on the first grid
        #: Set by the job closure so a superseded job stops waiting.
        self.cancel_fn: Callable[[], bool] | None = None
        if limits > 0.0 and not math.isfinite(step):
            self._ok = False
        elif limits > 0.0:
            self._ok = step / limits > GRID_PRECISION_LIMIT
        else:
            self._ok = math.isfinite(step)

    def __call__(self, *args: np.ndarray) -> np.ndarray:
        arrays = [np.asarray(a, dtype=np.float64) for a in args]
        first = arrays[0]
        if not self._ok or first.size < MIN_POINTS_GPU:
            return self._on_cpu(args)
        n = int(first.size)
        coords = np.zeros((n, 3), dtype=np.float64)
        for k, arr in enumerate(arrays):
            coords[:, self._axes[k]] = arr.reshape(-1)
        bridge = get_bridge()
        try:
            out = bridge.evaluate(
                self._spec.source, self._spec.params, coords, self.cancel_fn
            )
        except Exception:  # a broken handoff must not lose the row
            traceback.print_exc()
            out = None
        if out is None:
            # Superseded job or closing application: no CPU work for a
            # result nobody waits for.
            if bridge.closed or (self.cancel_fn is not None and self.cancel_fn()):
                raise SamplingCancelled
            return self._on_cpu(args)
        if self._recheck:
            self._set_scale(out)
            self._recheck_cpu(arrays, out)
        return out.reshape(first.shape)

    def _on_cpu(self, args: tuple[np.ndarray, ...]) -> np.ndarray:
        out = self._cpu(*args)
        if self._recheck:
            self._set_scale(out)
        return out

    def _set_scale(self, values: np.ndarray) -> None:
        """Remember the size of ``F`` over the view, on the first call."""
        if self._scale is None:
            finite = np.abs(values[np.isfinite(values)])
            self._scale = float(np.median(finite)) if finite.size else 0.0

    def _recheck_cpu(self, arrays: list[np.ndarray], out: np.ndarray) -> None:
        """CPU re-evaluation of the invalid and near-zero points."""
        bad = ~np.isfinite(out) | (np.abs(out) < RECHECK_REL * (self._scale or 0.0))
        if not bad.any():
            return
        with np.errstate(all="ignore"):
            sub = self._cpu(*[arr.reshape(-1)[bad] for arr in arrays])
        out[bad] = np.asarray(sub, dtype=np.float64).reshape(-1)