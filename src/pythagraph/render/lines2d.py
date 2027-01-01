"""Thick 2D lines with antialiased edges, drawn as instanced quads.

One pipeline; buffers are reused across frames. Inside a single render pass
every call uses its own set of buffers: writing the same buffer twice before
submit would also change the earlier draw.

Each segment carries its cumulative arc length in pixels (``arc``, reset at
the start of every polyline): the fragment shader uses it to cut dashes.
The arc length is continued past both ends of the segment, so the round
caps that hide the joints never fill the gaps between two dashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

WGSL = """
struct Globals { size_px: vec2f, pad: vec2f };
struct Style { color: vec4f, width_px: f32, dash_on: f32, dash_off: f32, pad: f32 };
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<uniform> style: Style;
@group(0) @binding(2) var<storage, read> pts: array<vec2f>;
@group(0) @binding(3) var<storage, read> arcs: array<vec2f>;

struct VOut { @builtin(position) pos: vec4f, @location(0) p: vec2f,
              @location(1) @interpolate(flat) a: vec2f,
              @location(2) @interpolate(flat) b: vec2f,
              @location(3) s: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let a = pts[2u * ii];
    let b = pts[2u * ii + 1u];
    let r = 0.5 * style.width_px + 1.0;
    let d = b - a;
    let len = max(length(d), 1e-6);
    let t = select(vec2f(1.0, 0.0), d / len, len > 1e-5);
    let n = vec2f(-t.y, t.x);
    let ends = select(a - t * r, b + t * r, (vi & 1u) == 1u);
    let p = ends + n * select(-r, r, (vi & 2u) == 2u);
    var o: VOut;
    o.pos = vec4f(p.x / g.size_px.x * 2.0 - 1.0, 1.0 - p.y / g.size_px.y * 2.0, 0.0, 1.0);
    o.p = p; o.a = a; o.b = b; o.s = arcs[2u * ii];
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let ab = i.b - i.a;
    let along = dot(i.p - i.a, ab) / max(dot(ab, ab), 1e-12);
    let h = clamp(along, 0.0, 1.0);
    let dist = length(i.p - i.a - ab * h);
    var alpha = style.color.a * clamp(0.5 * style.width_px + 0.5 - dist, 0.0, 1.0);
    let period = style.dash_on + style.dash_off;
    if (period > 0.0) {
        let s = i.s.x + dot(i.p - i.a, ab) / max(length(ab), 1e-6);
        let m = s - period * floor(s / period);
        let fw = max(fwidth(s), 0.75);
        alpha *= clamp((min(m, style.dash_on - m) + 0.5 * fw) / fw, 0.0, 1.0);
    }
    return vec4f(style.color.rgb * alpha, alpha);
}
"""


@dataclass(frozen=True, slots=True)
class CurveSpec:
    """One styled polyline batch to draw, in world coordinates.

    ``segs`` is ``(n, 2, 2)`` float64 world points, ``groups`` ``(n,)`` int:
    consecutive segments with the same group form one polyline (arc length
    resets there, so dashes restart on each curve of a family).
    """

    segs: np.ndarray
    groups: np.ndarray
    color: tuple[float, float, float]
    width_px: float = 2.5
    opacity: float = 1.0
    dash_on: float = 0.0
    dash_off: float = 0.0


class _Slot:
    """One set of buffers (globals, style, segments, arcs) reused across frames."""

    def __init__(self, device: wgpu.GPUDevice, seg_capacity: int) -> None:
        self.device = device
        self.globals_buf = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.style_buf = device.create_buffer(
            size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.capacity = max(seg_capacity, 16)
        self.segs_buf = self._make_segs_buf()
        self.arcs_buf = self._make_arcs_buf()
        self.bind_group: wgpu.GPUBindGroup | None = None

    def _make_segs_buf(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.capacity * 16, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        )

    def _make_arcs_buf(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.capacity * 8, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        )

    def ensure_capacity(self, seg_count: int) -> None:
        if seg_count <= self.capacity:
            return
        while self.capacity < seg_count:
            self.capacity *= 2
        self.segs_buf = self._make_segs_buf()
        self.arcs_buf = self._make_arcs_buf()
        self.bind_group = None


class LineRenderer:
    """Draws batches of segments with a color, a pixel width and dashes."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        shader = device.create_shader_module(label="lines2d", code=WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipe = device.create_render_pipeline(
            label="lines2d",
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
        self._slots: list[_Slot] = []
        self._index = 0
        self._size_px: tuple[float, float] = (1.0, 1.0)

    def set_size(self, width_px: float, height_px: float) -> None:
        """Viewport size in physical pixels, used by the vertex shader."""
        self._size_px = (max(width_px, 1.0), max(height_px, 1.0))

    def begin_frame(self) -> None:
        """Start a new render pass: draws take buffer slots from the first.

        Slots are reused across frames, never twice in the same pass, because
        writing a buffer before submit would also change earlier draws.
        """
        self._index = 0

    def draw(
        self,
        render_pass: GPURenderPassEncoder,
        segs: np.ndarray,
        color: tuple[float, float, float, float],
        width_px: float,
        arc: np.ndarray | None = None,
        dash_on: float = 0.0,
        dash_off: float = 0.0,
    ) -> None:
        """Draw ``segs`` (float32, shape (n, 2, 2)) given in physical pixels.

        ``arc`` (float32, (n, 2)) is each segment's start and end cumulative
        arc length in pixels; dashes use it, ``dash_on``/``dash_off`` are the
        lit and gap lengths in pixels (``dash_on <= 0`` means a solid line).
        """
        n = int(segs.shape[0]) if segs.size else 0
        if n == 0:
            return
        slot = self._next_slot(n)
        slot.ensure_capacity(n)

        globals_data = np.array([self._size_px[0], self._size_px[1], 0.0, 0.0], np.float32)
        style_data = np.array(
            [*color, width_px, max(dash_on, 0.0), max(dash_off, 0.0), 0.0], np.float32
        )
        arc_data = (
            np.ascontiguousarray(arc, np.float32).reshape(-1)
            if arc is not None
            else np.zeros(n * 2, np.float32)
        )
        queue = self._device.queue
        queue.write_buffer(slot.globals_buf, 0, globals_data)
        queue.write_buffer(slot.style_buf, 0, style_data)
        queue.write_buffer(slot.segs_buf, 0, segs.reshape(-1))
        queue.write_buffer(slot.arcs_buf, 0, arc_data)

        if slot.bind_group is None:
            slot.bind_group = self._device.create_bind_group(
                layout=self._layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": slot.globals_buf}},
                    {"binding": 1, "resource": {"buffer": slot.style_buf}},
                    {"binding": 2, "resource": {"buffer": slot.segs_buf}},
                    {"binding": 3, "resource": {"buffer": slot.arcs_buf}},
                ],
            )
        render_pass.set_pipeline(self._pipe)
        render_pass.set_bind_group(0, slot.bind_group)
        render_pass.draw(4, n)

    def _next_slot(self, seg_count: int) -> _Slot:
        while len(self._slots) <= self._index:
            self._slots.append(_Slot(self._device, seg_count))
        slot = self._slots[self._index]
        self._index += 1
        return slot
