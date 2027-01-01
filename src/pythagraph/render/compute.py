"""Compute shaders that evaluate generated expressions on many points.

Phase 12c: the text from ``codegen/`` (runtime plus ``fn f``) is joined
with a small entry point: a storage buffer of ``vec4f`` points in, one
``f32`` result per point out, workgroups of 64.  The arrays are sized to
the device capacity and a tiny uniform carries the real count, so one
pipeline serves every block size.  "Not valid" becomes the sentinel
``3.0e38``, turned into ``NaN`` on the CPU side (read threshold ``1e38``;
the generated values never pass ``1e30`` anyway).

Evaluation runs on the interface thread only (``ui/gpu_bridge`` ferries
the requests from the worker): wgpu must be used from a single thread.
Pipelines come from the phase 12b cache, keyed by the full text.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np
import wgpu

from .pipeline_cache import PipelineCache

WORKGROUP = 64  # invocations per workgroup, fixed by the entry point
MAX_CAP = 262_144  # points per dispatch, before the device limits
INVALID = 3.0e38  # sentinel written for "not valid"
INVALID_READ = 1e38  # above this the value is the sentinel

# ``@CAP@`` is replaced with the capacity; ``params`` (binding 1) comes
# from the runtime, so the other bindings keep clear of it.  The point
# arrays are sized, not runtime-sized: the entry guards on the count.
_ENTRY = """
struct Count {
    n: u32,
};
@group(0) @binding(0) var<storage, read> pts: array<vec4f, @CAP@>;
@group(0) @binding(2) var<storage, read_write> res: array<f32, @CAP@>;
@group(0) @binding(3) var<uniform> cnt: Count;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= cnt.n) { return; }
    let p = pts[i];
    let r = f(p.x, p.y, p.z);
    // r = (value, validity as 0.0 or 1.0): ``select`` wants a bool.
    res[i] = select(3.0e38f, r.x, r.y > 0.5f);
}
"""


class GpuCompute:
    """Runs a generated ``f`` over blocks of points (interface thread).

    A single layout serves grids and sparse points alike: input storage
    buffer of ``vec4f`` (an ``array<vec3f>`` would still stride by 16
    bytes), output storage buffer of ``f32``, workgroups of 64.  Bindings
    are declared explicitly, like the fills of phase 12b.
    """

    def __init__(self, device: wgpu.GPUDevice) -> None:
        self._device = device
        self._cache = PipelineCache()
        limits = device.limits
        max_wg = int(limits.get("max-compute-workgroups-per-dimension") or MAX_CAP)
        max_bind = int(limits.get("max-storage-buffer-binding-size") or MAX_CAP * 16)
        cap = min(MAX_CAP, max_wg * WORKGROUP, max_bind // 16)
        self._cap = max(WORKGROUP, cap // WORKGROUP * WORKGROUP)
        self._pts = device.create_buffer(
            label="compute-pts",
            size=self._cap * 16,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        self._res = device.create_buffer(
            label="compute-res",
            size=self._cap * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        # MAP_READ only goes together with COPY_DST: a storage buffer
        # cannot be mapped, its content is copied here and read.
        self._read = device.create_buffer(
            label="compute-read",
            size=self._cap * 4,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
        )
        # params: array<vec4f, 16> (codegen/runtime.py), 64 slider floats.
        self._params = device.create_buffer(
            label="compute-params",
            size=256,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self._count = device.create_buffer(
            label="compute-count",
            size=16,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )

    def rejected(self, source: str) -> bool:
        """True when the driver already refused this shader text."""
        return self._cache.rejected(source)

    def evaluate(
        self, source: str, params: Sequence[float], coords: np.ndarray
    ) -> np.ndarray | None:
        """``coords`` ``(n, 3)`` float64 -> ``(n,)`` float64, ``None`` on failure.

        The sentinel becomes ``NaN``.  On failure the text goes to stderr
        and is remembered as refused: the caller falls back to the CPU.
        """
        coords = np.asarray(coords, dtype=np.float64)
        n = int(coords.shape[0])
        out = np.empty(n, dtype=np.float64)
        try:
            for start in range(0, n, self._cap):
                stop = min(start + self._cap, n)
                self._run(source, params, coords[start:stop], out[start:stop])
        except Exception as exc:  # the driver reports WGSL errors this way
            print(f"compute: valutazione rifiutata ({exc})", file=sys.stderr)
            print(source, file=sys.stderr)
            self._cache.reject(source)
            return None
        out[out > INVALID_READ] = np.nan
        return out

    # -- one dispatch ---------------------------------------------------------

    def _run(
        self, source: str, params: Sequence[float], coords: np.ndarray,
        out: np.ndarray,
    ) -> None:
        pipeline, bind_layout = self._bundle(source)
        n = int(coords.shape[0])
        pts = np.zeros((n, 4), dtype=np.float32)
        pts[:, :3] = coords
        self._device.queue.write_buffer(self._pts, 0, pts)
        param_data = np.zeros(64, dtype=np.float32)
        count = min(len(params), 64)
        if count:
            param_data[:count] = np.asarray(params[:count], dtype=np.float32)
        self._device.queue.write_buffer(self._params, 0, param_data)
        self._device.queue.write_buffer(
            self._count, 0, np.array([n], dtype=np.uint32)
        )
        bind_group = self._device.create_bind_group(
            layout=bind_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._pts}},
                {"binding": 1, "resource": {"buffer": self._params}},
                {"binding": 2, "resource": {"buffer": self._res}},
                {"binding": 3, "resource": {"buffer": self._count}},
            ],
        )
        enc = self._device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, bind_group)
        cp.dispatch_workgroups((n + WORKGROUP - 1) // WORKGROUP)
        cp.end()
        enc.copy_buffer_to_buffer(self._res, 0, self._read, 0, n * 4)
        self._device.queue.submit([enc.finish()])
        # Read with MAP_READ, like ``render_texture`` in ui/canvas3d_gpu.
        self._read.map_sync("READ", 0, n * 4)
        try:
            raw = bytes(self._read.read_mapped(0, n * 4))
        finally:
            self._read.unmap()
        out[:] = np.frombuffer(raw, dtype=np.float32)

    def _bundle(self, source: str) -> tuple:
        """``(pipeline, bind group layout)`` for one text."""
        device = self._device
        code = source + _ENTRY.replace("@CAP@", str(self._cap))
        key = (code, "compute")  # pseudo-format: the cache is shared
        bundle = self._cache.get(key)
        if bundle is not None:
            return bundle
        module = device.create_shader_module(label="compute-eval", code=code)
        stage = wgpu.ShaderStage.COMPUTE
        bind_layout = device.create_bind_group_layout(
            label="compute-eval",
            entries=[
                {"binding": 0, "visibility": stage,
                 "buffer": {"type": "read-only-storage"}},
                {"binding": 1, "visibility": stage,
                 "buffer": {"type": "uniform"}},
                {"binding": 2, "visibility": stage,
                 "buffer": {"type": "storage"}},
                {"binding": 3, "visibility": stage,
                 "buffer": {"type": "uniform"}},
            ],
        )
        pipeline_layout = device.create_pipeline_layout(
            label="compute-eval", bind_group_layouts=[bind_layout]
        )
        pipeline = device.create_compute_pipeline(
            label="compute-eval",
            layout=pipeline_layout,
            compute={"module": module, "entry_point": "main"},
        )
        self._cache.put(key, (pipeline, bind_layout))
        return (pipeline, bind_layout)
