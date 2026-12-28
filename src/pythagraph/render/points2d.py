"""Instanced point markers and polygon fills.

Markers are instanced quads: one instance per point, the shape and the
color come from a uniform (one draw call per row), and the fragment shader
computes a signed distance so the edges are antialiased (soft, about one
pixel).  Polygon fills are flat colored triangles, premultiplied like
everything else here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

from .lines2d import CurveSpec

SHAPES = ("circle", "ring", "cross", "square", "diamond")

MARKER_WGSL = """
struct U { size_px: vec2f, radius: f32, shape: u32, color: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> pts: array<vec2f>;

struct VOut { @builtin(position) pos: vec4f, @location(0) p: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let c = pts[ii];
    let half = u.radius + 1.5;
    let ox = select(-half, half, (vi & 1u) == 1u);
    let oy = select(-half, half, (vi & 2u) == 2u);
    let p = c + vec2f(ox, oy);
    var o: VOut;
    o.pos = vec4f(p.x / u.size_px.x * 2.0 - 1.0, 1.0 - p.y / u.size_px.y * 2.0, 0.0, 1.0);
    o.p = p - c;
    return o;
}

fn dist(shape: u32, p: vec2f, r: f32) -> f32 {
    let a = abs(p);
    switch shape {
        case 0u: { return length(p) - r; }              // full circle
        case 1u: { return abs(length(p) - r * 0.85) - 1.0; }  // empty circle
        case 2u: {                                      // cross
            let w = max(r * 0.3, 1.0);
            return min(max(a.x - w, a.y - r), max(a.y - w, a.x - r));
        }
        case 3u: { return max(a.x, a.y) - r * 0.9; }    // square
        default: { return (a.x + a.y) * 0.7071 - r * 0.95; }  // diamond
    }
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let d = dist(u.shape, i.p, u.radius);
    let alpha = u.color.a * clamp(0.5 - d, 0.0, 1.0);
    return vec4f(u.color.rgb * alpha, alpha);
}
"""

FILL_WGSL = """
struct U { size_px: vec2f, pad: vec2f, color: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> pts: array<vec2f>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let p = pts[vi];
    return vec4f(p.x / u.size_px.x * 2.0 - 1.0, 1.0 - p.y / u.size_px.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4f {
    return vec4f(u.color.rgb * u.color.a, u.color.a);
}
"""

# WGSL shape id used for unknown names.
_DEFAULT_SHAPE = 0


def shape_id(name: str) -> int:
    try:
        return SHAPES.index(name)
    except ValueError:
        return _DEFAULT_SHAPE


@dataclass(frozen=True, slots=True)
class PointSpec:
    """One styled point row to draw, in world coordinates.

    ``points`` is ``(n, 2)`` float64; ``tri`` (int32 ``(m, 3)``) fills the
    polygon, ``join`` connects the points with a polyline; both optional.
    """

    points: np.ndarray
    shape: str = "circle"
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity: float = 1.0
    radius_px: float = 4.0
    tri: np.ndarray | None = None
    join: CurveSpec | None = None


class _Uniforms:
    """One buffer (size + style) and one positions buffer, cycled per draw."""

    def __init__(self, device: wgpu.GPUDevice, uniform_size: int, capacity: int) -> None:
        self.device = device
        self.uniform = device.create_buffer(
            size=uniform_size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.capacity = max(capacity, 16)
        self.data_buf = self._make_data()
        self.bind_group: wgpu.GPUBindGroup | None = None

    def _make_data(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.capacity * 8,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )

    def ensure_capacity(self, count: int) -> None:
        if count <= self.capacity:
            return
        while self.capacity < count:
            self.capacity *= 2
        self.data_buf = self._make_data()
        self.bind_group = None


class _SlotPool:
    """Cycling buffer slots: never reused within one render pass."""

    def __init__(self, device: wgpu.GPUDevice, uniform_size: int) -> None:
        self.device = device
        self.uniform_size = uniform_size
        self.slots: list[_Uniforms] = []
        self.index = 0

    def begin_frame(self) -> None:
        self.index = 0

    def next(self, count: int) -> _Uniforms:
        while len(self.slots) <= self.index:
            self.slots.append(_Uniforms(self.device, self.uniform_size, count))
        slot = self.slots[self.index]
        self.index += 1
        slot.ensure_capacity(count)
        return slot


class PointRenderer:
    """Draws batches of markers, one draw call per shape/color."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        shader = device.create_shader_module(label="points2d", code=MARKER_WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipe = device.create_render_pipeline(
            label="points2d",
            layout="auto",
            vertex={"module": shader, "entry_point": "vs", "buffers": []},
            primitive={"topology": "triangle-strip"},
            fragment={
                "module": shader,
                "entry_point": "fs",
                "targets": [{"format": target_format, "blend": {"color": comp, "alpha": comp}}],
            },
        )
        self._layout = self._pipe.get_bind_group_layout(0)
        self._pool = _SlotPool(device, 32)
        self._size_px: tuple[float, float] = (1.0, 1.0)

    def set_size(self, width_px: float, height_px: float) -> None:
        self._size_px = (max(width_px, 1.0), max(height_px, 1.0))

    def begin_frame(self) -> None:
        self._pool.begin_frame()

    def draw(
        self,
        render_pass: GPURenderPassEncoder,
        centers_px: np.ndarray,
        shape: int,
        color: tuple[float, float, float, float],
        radius_px: float,
    ) -> None:
        """Draw ``centers_px`` (n, 2) float32 physical-pixel positions."""
        n = int(centers_px.shape[0]) if centers_px.size else 0
        if n == 0:
            return
        slot = self._pool.next(n)
        uniform = np.zeros(8, np.uint32)
        uniform[0:2] = np.float32([self._size_px[0], self._size_px[1]]).view(np.uint32)
        uniform[2] = np.float32(radius_px).view(np.uint32)
        uniform[3] = shape
        uniform[4:8] = np.float32(list(color)).view(np.uint32)
        self._device.queue.write_buffer(slot.uniform, 0, uniform.tobytes())
        self._device.queue.write_buffer(
            slot.data_buf, 0, np.ascontiguousarray(centers_px, np.float32).reshape(-1)
        )
        if slot.bind_group is None:
            slot.bind_group = self._device.create_bind_group(
                layout=self._layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": slot.uniform}},
                    {"binding": 1, "resource": {"buffer": slot.data_buf}},
                ],
            )
        render_pass.set_pipeline(self._pipe)
        render_pass.set_bind_group(0, slot.bind_group)
        render_pass.draw(4, n)


class FillRenderer:
    """Flat triangles for polygon fills (vertices already expanded)."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        shader = device.create_shader_module(label="fill2d", code=FILL_WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipe = device.create_render_pipeline(
            label="fill2d",
            layout="auto",
            vertex={"module": shader, "entry_point": "vs", "buffers": []},
            primitive={"topology": "triangle-list"},
            fragment={
                "module": shader,
                "entry_point": "fs",
                "targets": [{"format": target_format, "blend": {"color": comp, "alpha": comp}}],
            },
        )
        self._layout = self._pipe.get_bind_group_layout(0)
        self._pool = _SlotPool(device, 32)
        self._size_px: tuple[float, float] = (1.0, 1.0)

    def set_size(self, width_px: float, height_px: float) -> None:
        self._size_px = (max(width_px, 1.0), max(height_px, 1.0))

    def begin_frame(self) -> None:
        self._pool.begin_frame()

    def draw(
        self,
        render_pass: GPURenderPassEncoder,
        tri_px: np.ndarray,
        color: tuple[float, float, float, float],
    ) -> None:
        """``tri_px`` is ``(m * 3, 2)`` float32 physical-pixel vertices."""
        n = int(tri_px.shape[0]) if tri_px.size else 0
        if n == 0:
            return
        slot = self._pool.next(n)
        uniform = np.zeros(8, np.uint32)
        uniform[0:2] = np.float32([self._size_px[0], self._size_px[1]]).view(np.uint32)
        uniform[4:8] = np.float32(list(color)).view(np.uint32)
        self._device.queue.write_buffer(slot.uniform, 0, uniform.tobytes())
        self._device.queue.write_buffer(
            slot.data_buf, 0, np.ascontiguousarray(tri_px, np.float32).reshape(-1)
        )
        if slot.bind_group is None:
            slot.bind_group = self._device.create_bind_group(
                layout=self._layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": slot.uniform}},
                    {"binding": 1, "resource": {"buffer": slot.data_buf}},
                ],
            )
        render_pass.set_pipeline(self._pipe)
        render_pass.set_bind_group(0, slot.bind_group)
        render_pass.draw(n)
