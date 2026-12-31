"""Constant-pixel-width 3D lines and billboard point sprites (wgpu).

Segments arrive in *cube* coordinates (``[-1, 1]``^3, float32): the
vertex shader projects both endpoints with the camera matrix, offsets
them on screen by half the requested pixel width and reconstructs clip
coordinates from the offset — this is what keeps a line the same
thickness whether it is near or far.  Points are camera-facing quads:
the fragment shader keeps only the disk and the vertex shader nudges
depth forward so the sprite reads as a sphere sitting on its position.

Like the 2D renderers, each slot of buffers is written at most once per
render pass; :meth:`begin_frame` resets the slot rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

DEPTH_FORMAT = wgpu.TextureFormat.depth32float

_COMMON = """
struct Cam {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    nmat: mat3x3<f32>,
    box_min: vec4f,
    box_size: vec4f,
};
struct Size { size_px: vec2f, pad: vec2f };
"""

WGSL_LINES = _COMMON + """
struct Style { color: vec4f, width_px: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<uniform> sz: Size;
@group(0) @binding(2) var<uniform> style: Style;
// vec4 (not vec3): WGSL gives array<vec3f> a 16-byte stride in storage
// buffers, so the CPU packs each endpoint into 16 bytes anyway.
@group(0) @binding(3) var<storage, read> segs: array<vec4f>;

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) p: vec2f,
    @location(1) a: vec2f,
    @location(2) b: vec2f,
};

fn clip_of(p: vec3f) -> vec4f { return cam.proj * (cam.view * vec4f(p, 1.0)); }

// Framebuffer pixels: y measured from the top, like @builtin(position).
// NDC +y is up, hence the minus on the y term; the inverse below flips
// it back exactly once (flipping twice mirrored the whole scene).
fn to_px(c: vec4f) -> vec2f {
    let w = max(c.w, 1e-4);
    return vec2f(c.x / w * 0.5 + 0.5, 0.5 - c.y / w * 0.5) * sz.size_px;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let ca = clip_of(segs[2u * ii].xyz);
    let cb = clip_of(segs[2u * ii + 1u].xyz);
    let wa = max(ca.w, 1e-4);
    let wb = max(cb.w, 1e-4);
    let pa = to_px(ca);
    let pb = to_px(cb);
    let d = pb - pa;
    let len = max(length(d), 1e-5);
    let n = vec2f(-d.y, d.x) / len;
    let r = 0.5 * style.width_px + 1.0;
    let end_px = select(pa, pb, (vi & 1u) == 1u);
    let side = select(-r, r, (vi & 2u) == 2u);
    let p = end_px + n * side;
    let clip = select(ca, cb, (vi & 1u) == 1u);
    let w = select(wa, wb, (vi & 1u) == 1u);
    let z = select(ca.z, cb.z, (vi & 1u) == 1u) / select(wa, wb, (vi & 1u) == 1u);
    // Framebuffer pixel -> NDC: x_ndc = 2 px / W - 1, y_ndc = 1 - 2 py / H.
    let rcp = vec2f(2.0 / sz.size_px.x, -2.0 / sz.size_px.y);
    var o: VOut;
    o.pos = vec4f((p * rcp + vec2f(-1.0, 1.0)) * w, z * w, w);
    o.p = p;
    o.a = pa;
    o.b = pb;
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let ab = i.b - i.a;
    let along = dot(i.p - i.a, ab) / max(dot(ab, ab), 1e-12);
    let h = clamp(along, 0.0, 1.0);
    let dist = length(i.p - i.a - ab * h);
    let half_w = max(0.5 * style.width_px, 0.5);
    let alpha = style.color.a * clamp(half_w + 0.5 - dist, 0.0, 1.0);
    return vec4f(style.color.rgb * alpha, alpha);
}
"""

WGSL_POINTS = _COMMON + """
struct Style { color: vec4f, radius_px: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<uniform> sz: Size;
@group(0) @binding(2) var<uniform> style: Style;
@group(0) @binding(3) var<storage, read> pts: array<vec4f>;

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let c = pts[ii].xyz;
    let clip = cam.proj * (cam.view * vec4f(c, 1.0));
    let r = max(style.radius_px, 0.5);
    var corner = vec2f(-1.0, -1.0);
    if ((vi & 1u) == 1u) { corner.x = 1.0; }
    if ((vi & 2u) == 2u) { corner.y = 1.0; }
    // Depth nudge: the whole disk sits slightly in front of its center so
    // the silhouette looks like a sphere rather than a painted decal.
    let nudge = clip.w * (r / sz.size_px.y);
    var o: VOut;
    o.pos = clip + vec4f(corner.x * r / sz.size_px.x * 2.0 * clip.w,
                         corner.y * r / sz.size_px.y * 2.0 * clip.w,
                         -nudge, 0.0);
    o.uv = corner;
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let d = length(i.uv);
    if (d > 1.0) { discard; }
    let rim = clamp(1.2 - d * 0.5, 0.75, 1.15);
    let alpha = style.color.a * clamp(1.0 - (d - 0.9) * 10.0, 0.0, 1.0);
    let rgb = style.color.rgb * rim;
    return vec4f(rgb * alpha, alpha);
}
"""


@dataclass(frozen=True, slots=True)
class Line3DSpec:
    """Segments in cube coordinates ``(n, 2, 3)`` float32."""

    segs: np.ndarray
    color: tuple[float, float, float, float]
    width_px: float = 2.0


@dataclass(frozen=True, slots=True)
class Point3DSpec:
    """Point centers in cube coordinates ``(n, 3)`` float32."""

    pts: np.ndarray
    color: tuple[float, float, float, float]
    radius_px: float = 5.0


class _Slot:
    def __init__(self, device: wgpu.GPUDevice, capacity: int, vert_bytes: int) -> None:
        self.device = device
        self.size_buf = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.style_buf = device.create_buffer(
            size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.capacity = max(capacity, 16)
        self.vert_bytes = vert_bytes
        self.geo_buf = self._make_geo()
        # One bind group per sample count: an auto layout belongs to
        # the pipeline that created it (see _BaseRenderer._pipeline).
        self.bind_groups: dict[int, wgpu.GPUBindGroup] = {}

    def _make_geo(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.capacity * self.vert_bytes,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )

    def ensure(self, count: int) -> None:
        if count <= self.capacity:
            return
        while self.capacity < count:
            self.capacity *= 2
        self.geo_buf = self._make_geo()
        self.bind_groups.clear()


class _BaseRenderer:
    """Shared camera buffer and slot rotation for the two 3D pipelines.

    One pipeline per sample count is built lazily: the pipeline must
    match the attachments of the pass (MSAA 4 on screen, 1 offscreen),
    see :meth:`set_sample_count`.
    """

    def __init__(
        self, device: wgpu.GPUDevice, label: str, code: str, target_format: str,
        depth_write: bool, vert_bytes: int,
    ) -> None:
        self._device = device
        self._vert_bytes = vert_bytes
        self._label = label
        self._shader = device.create_shader_module(label=label, code=code)
        self._target_format = target_format
        self._depth_write = depth_write
        self._pipes: dict[int, wgpu.GPURenderPipeline] = {}
        self._samples = 1
        self._layouts: dict[int, wgpu.GPUBindGroupLayout] = {}
        self.cam_buf = device.create_buffer(
            size=592, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._slots: list[_Slot] = []
        self._index = 0
        self._size_px: tuple[float, float] = (1.0, 1.0)

    def set_sample_count(self, count: int) -> None:
        self._samples = max(1, int(count))

    def _pipeline(self) -> wgpu.GPURenderPipeline:
        pipe = self._pipes.get(self._samples)
        if pipe is None:
            comp = {
                "src_factor": "one",
                "dst_factor": "one-minus-src-alpha",
                "operation": "add",
            }
            pipe = self._device.create_render_pipeline(
                label=f"{self._label} x{self._samples}",
                layout="auto",
                vertex={"module": self._shader, "entry_point": "vs", "buffers": []},
                primitive={"topology": "triangle-strip"},
                depth_stencil={
                    "format": DEPTH_FORMAT,
                    "depth_write_enabled": self._depth_write,
                    "depth_compare": "less",
                },
                fragment={
                    "module": self._shader,
                    "entry_point": "fs",
                    "targets": [
                        {"format": self._target_format,
                         "blend": {"color": comp, "alpha": comp}}
                    ],
                },
                multisample={"count": self._samples},
            )
            self._layouts[self._samples] = pipe.get_bind_group_layout(0)
            self._pipes[self._samples] = pipe
        return pipe

    def set_size(self, width_px: float, height_px: float) -> None:
        self._size_px = (max(width_px, 1.0), max(height_px, 1.0))

    def set_camera(self, data: np.ndarray) -> None:
        """Upload the 52-float camera block (:meth:`View3D.camera_uniform`)."""
        self._device.queue.write_buffer(self.cam_buf, 0, data)

    def begin_frame(self) -> None:
        self._index = 0

    def _next_slot(self, count: int) -> _Slot:
        while len(self._slots) <= self._index:
            self._slots.append(_Slot(self._device, count, self._vert_bytes))
        slot = self._slots[self._index]
        slot.ensure(count)
        self._index += 1
        return slot

    def _prepare(self, slot: _Slot, geo: np.ndarray, style: np.ndarray) -> None:
        size_data = np.array([self._size_px[0], self._size_px[1], 0.0, 0.0], np.float32)
        queue = self._device.queue
        queue.write_buffer(slot.size_buf, 0, size_data)
        queue.write_buffer(slot.style_buf, 0, style)
        queue.write_buffer(slot.geo_buf, 0, np.ascontiguousarray(geo, np.float32).reshape(-1))
        if self._samples not in slot.bind_groups:
            self._pipeline()  # builds self._layouts[self._samples]
            slot.bind_groups[self._samples] = self._device.create_bind_group(
                layout=self._layouts[self._samples],
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cam_buf}},
                    {"binding": 1, "resource": {"buffer": slot.size_buf}},
                    {"binding": 2, "resource": {"buffer": slot.style_buf}},
                    {"binding": 3, "resource": {"buffer": slot.geo_buf}},
                ],
            )


def _pad_vec4(points: np.ndarray) -> np.ndarray:
    """``(n, 3)`` -> ``(n, 4)`` float32: one vec4 per WGSL storage element."""
    rows = int(points.shape[0])
    out = np.zeros((rows, 4), dtype=np.float32)
    out[:, :3] = np.ascontiguousarray(points, dtype=np.float32).reshape(rows, 3)
    return out


class Line3DRenderer(_BaseRenderer):
    """3D segments with a constant pixel width, no depth writes."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        # Storage holds 2 endpoints of 16 bytes each per segment.
        super().__init__(device, "lines3d", WGSL_LINES, target_format,
                         depth_write=False, vert_bytes=32)

    def draw(self, render_pass: GPURenderPassEncoder, spec: Line3DSpec) -> None:
        n = int(spec.segs.shape[0]) if spec.segs.size else 0
        if n == 0:
            return
        slot = self._next_slot(n)
        style = np.array([*spec.color, spec.width_px, 0.0, 0.0, 0.0], np.float32)
        self._prepare(slot, _pad_vec4(spec.segs.reshape(n * 2, 3)), style)
        render_pass.set_pipeline(self._pipeline())
        render_pass.set_bind_group(0, slot.bind_groups[self._samples])
        # 4 vertices per segment, one instance per segment.
        render_pass.draw(4, n)


class Point3DRenderer(_BaseRenderer):
    """Camera-facing disks with a small depth nudge."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        super().__init__(device, "points3d", WGSL_POINTS, target_format,
                         depth_write=True, vert_bytes=16)

    def draw(self, render_pass: GPURenderPassEncoder, spec: Point3DSpec) -> None:
        n = int(spec.pts.shape[0]) if spec.pts.size else 0
        if n == 0:
            return
        slot = self._next_slot(n)
        style = np.array([*spec.color, spec.radius_px, 0.0, 0.0, 0.0], np.float32)
        self._prepare(slot, _pad_vec4(spec.pts.reshape(n, 3)), style)
        render_pass.set_pipeline(self._pipeline())
        render_pass.set_bind_group(0, slot.bind_groups[self._samples])
        render_pass.draw(4, n)
