"""Order-independent transparency for 3D surfaces (weighted blended).

Transparent surfaces never sort: they are drawn twice into two
multisample targets — an ``rgba16float`` accumulation (premultiplied
color summed, blend ``one/one``) and a transmittance texture
(``r8unorm`` multiplied by ``1 - alpha``, blend ``zero/
one-minus-src-alpha``) — with the depth test on and the depth write
off.  A full-screen pass then composes ``accum + scene * transmittance``
into the canvas texture.  Both OIT targets are resolved from 4 samples
to 1 before the composition; when the adapter cannot render
``rgba16float`` at 4 samples the caller falls back to :meth:`draw_blended`
(ordinary alpha blending in the main pass, no OIT).

The fragment shader mirrors :mod:`.mesh3d` (two camera-fixed lights,
ambient, mesh lines) plus a rim term: the surface is more opaque where
its normal is perpendicular to the view, which reads the shape through
the transparency.  Mesh lines stay slightly more opaque than the sheet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

from .mesh3d import SurfaceSpec, _Slot

ACCUM_FORMAT = wgpu.TextureFormat.rgba16float
# The plan says ``r8unorm`` for the transmittance, but a one-channel
# target cannot carry the alpha the ``one-minus-src-alpha`` blend factor
# reads from the fragment output; ``rgba8unorm`` is used instead (only
# the red channel is written and sampled).
TRANS_FORMAT = wgpu.TextureFormat.rgba8unorm

_WGSL = """
struct Cam {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    nmat: mat3x3<f32>,
    box_min: vec4f,
    box_size: vec4f,
};
struct Mat {
    color: vec4f,
    step: vec3f,
    mesh_on: f32,
    pad: vec3f,
};
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<uniform> mat: Mat;

struct VIn {
    @location(0) pos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) col: vec3f,
};
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) nrm: vec3f,
    @location(1) world: vec3f,
    @location(2) col: vec3f,
    @location(3) boxp: vec3f,
    @location(4) eyev: vec3f,
};

fn line_alpha(coord: vec3f, st: vec3f) -> f32 {
    let q = coord / max(st, vec3f(1e-9));
    let d = abs(fract(q + 0.5) - 0.5);
    let fw = max(fwidth(q), vec3f(1e-6));
    let m = min(min(d.x / fw.x, d.y / fw.y), d.z / fw.z);
    return clamp(1.0 - m, 0.0, 1.0);
}

@vertex
fn vs(i: VIn) -> VOut {
    var o: VOut;
    let clip = cam.proj * (cam.view * vec4f(i.pos, 1.0));
    o.pos = clip;
    let nmat = mat3x3<f32>(cam.nmat[0].xyz, cam.nmat[1].xyz, cam.nmat[2].xyz);
    o.nrm = normalize(nmat * i.nrm);
    o.world = cam.box_min.xyz + i.pos * cam.box_size.xyz;
    o.col = i.col;
    o.boxp = i.pos;
    // Eye direction in view space: the eye sits at the view-space origin.
    o.eyev = normalize(-(cam.view * vec4f(i.pos, 1.0)).xyz);
    return o;
}

fn shade(i: VOut, front: bool) -> vec4f {
    var n = normalize(i.nrm);
    if (!front) { n = -n; }
    let l0 = normalize(vec3f(0.45, 0.6, 0.9));
    let l1 = normalize(vec3f(-0.7, 0.3, 0.2));
    let diff = max(dot(n, l0), 0.0) * 0.75 + max(dot(n, l1), 0.0) * 0.3;
    var rgb = i.col * (0.4 + diff);
    // Rim: more opaque where the normal is perpendicular to the view.
    let rim = 1.0 - abs(dot(n, normalize(i.eyev)));
    var alpha = clamp(mat.color.a * (1.0 + 0.6 * rim), 0.0, 1.0);
    if (mat.mesh_on > 0.5) {
        let a = line_alpha(i.world, mat.step);
        rgb = mix(rgb, mix(rgb, vec3f(1.0), 0.55), a);
        alpha = clamp(alpha * (1.0 + 0.35 * a), 0.0, 1.0);
    }
    return vec4f(rgb, alpha);
}

struct OOut {
    @location(0) accum: vec4f,
    @location(1) trans: vec4f,
};

// Order-independent pass: premultiplied color into the accumulation,
// alpha into the transmittance (its blend multiplies by 1 - alpha).
@fragment
fn fs_oit(i: VOut, @builtin(front_facing) front: bool) -> OOut {
    if (any(abs(i.boxp) > vec3f(1.001))) { discard; }
    let c = shade(i, front);
    var o: OOut;
    o.accum = vec4f(c.rgb * c.a, c.a);
    o.trans = vec4f(0.0, 0.0, 0.0, c.a);
    return o;
}

// Fallback (no MSAA float on the adapter): plain premultiplied blending.
@fragment
fn fs_blend(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (any(abs(i.boxp) > vec3f(1.001))) { discard; }
    let c = shade(i, front);
    return vec4f(c.rgb * c.a, c.a);
}
"""

_COMPOSE_WGSL = """
@group(0) @binding(0) var t_scene: texture_2d<f32>;
@group(0) @binding(1) var t_acc: texture_2d<f32>;
@group(0) @binding(2) var t_trans: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    let x = select(-1.0, 1.0, (vi == 1u) || (vi == 4u) || (vi == 5u));
    let y = select(-1.0, 1.0, (vi == 2u) || (vi == 3u) || (vi == 5u));
    var o: VOut;
    o.pos = vec4f(x, y, 0.0, 1.0);
    o.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let scene = textureSample(t_scene, samp, i.uv);
    let acc = textureSample(t_acc, samp, i.uv);
    let trans = textureSample(t_trans, samp, i.uv).r;
    var rgb = acc.rgb + scene.rgb * trans;
    var alpha = clamp(acc.a + scene.a * trans, 0.0, 1.0);
    if (alpha > 1e-4) { rgb = rgb / alpha; }
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), alpha);
}
"""


class TransparentRenderer:
    """Draws ``SurfaceSpec`` batches through the OIT or blend pipeline.

    One pipeline per sample count; the 4-sample OIT and compose pipelines
    are built (and validated) up front by :meth:`_probe`.
    ``supports_msaa`` tells whether the 4-sample OIT path is usable on
    this adapter; otherwise the caller must draw with :meth:`draw_blended`
    inside the main pass.
    """

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        self._target_format = target_format
        self._shader = device.create_shader_module(label="transparency", code=_WGSL)
        self._compose_shader = device.create_shader_module(
            label="oit_compose", code=_COMPOSE_WGSL
        )
        self.cam_buf = device.create_buffer(
            size=592, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._oit_pipes: dict[int, wgpu.GPURenderPipeline] = {}
        self._blend_pipes: dict[int, wgpu.GPURenderPipeline] = {}
        self._layouts: dict[tuple[str, int], wgpu.GPUBindGroupLayout] = {}
        self._slots: list[_Slot] = []
        self._index = 0
        self._samples = 1
        self._sampler = device.create_sampler(mag_filter="nearest", min_filter="nearest")
        self._compose_pipe: wgpu.GPURenderPipeline | None = None
        self._compose_layout: wgpu.GPUBindGroupLayout | None = None
        # The probe needs the caches above, so it runs last.
        self.supports_msaa = self._probe()

    def _probe(self) -> bool:
        """Validate the whole OIT configuration on this adapter: a
        4-sample ``rgba16float`` texture, the accumulation pipeline and
        the compose pipeline.  Creating the pipelines also checks the
        blend states against the target formats, which a texture probe
        alone cannot.  Any refusal disables OIT — the caller then draws
        with :meth:`draw_blended` — and prints the reason once, so a
        failing adapter is visible in the terminal instead of blanking
        every frame with a repeated exception."""
        try:
            self._device.create_texture(
                label="oit_probe",
                size=(1, 1, 1),
                sample_count=4,
                dimension="2d",
                format=ACCUM_FORMAT,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self._oit_pipeline(4)
            self._compose_pipeline()
        except Exception as exc:
            print(f"oit transparency unavailable on this adapter: {exc!r}")
            return False
        return True

    def set_sample_count(self, count: int) -> None:
        self._samples = max(1, int(count))

    def set_camera(self, data: np.ndarray) -> None:
        self._device.queue.write_buffer(self.cam_buf, 0, data)

    def begin_frame(self) -> None:
        self._index = 0

    # -- surface pipelines ---------------------------------------------------------

    def _oit_pipeline(self, count: int | None = None) -> wgpu.GPURenderPipeline:
        n = self._samples if count is None else max(1, int(count))
        pipe = self._oit_pipes.get(n)
        if pipe is None:
            add = {"src_factor": "one", "dst_factor": "one", "operation": "add"}
            mul = {
                "src_factor": "zero",
                "dst_factor": "one-minus-src-alpha",
                "operation": "add",
            }
            pipe = self._device.create_render_pipeline(
                label=f"oit x{n}",
                layout="auto",
                vertex={
                    "module": self._shader,
                    "entry_point": "vs",
                    "buffers": [{
                        "array_stride": 48,
                        "step": {"mode": "vertex"},
                        "attributes": [
                            {"format": "float32x3", "offset": 0, "shader_location": 0},
                            {"format": "float32x3", "offset": 12, "shader_location": 1},
                            {"format": "float32x3", "offset": 24, "shader_location": 2},
                        ],
                    }],
                },
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                depth_stencil={
                    "format": wgpu.TextureFormat.depth32float,
                    "depth_write_enabled": False,
                    "depth_compare": "less",
                },
                fragment={
                    "module": self._shader,
                    "entry_point": "fs_oit",
                    "targets": [
                        {"format": ACCUM_FORMAT, "blend": {"color": add, "alpha": add}},
                        {"format": TRANS_FORMAT, "blend": {"color": mul, "alpha": mul}},
                    ],
                },
                multisample={"count": n},
            )
            self._layouts[("oit", n)] = pipe.get_bind_group_layout(0)
            self._oit_pipes[n] = pipe
        return pipe

    def _blend_pipeline(self) -> wgpu.GPURenderPipeline:
        pipe = self._blend_pipes.get(self._samples)
        if pipe is None:
            comp = {
                "src_factor": "one",
                "dst_factor": "one-minus-src-alpha",
                "operation": "add",
            }
            pipe = self._device.create_render_pipeline(
                label=f"trans blend x{self._samples}",
                layout="auto",
                vertex={
                    "module": self._shader,
                    "entry_point": "vs",
                    "buffers": [{
                        "array_stride": 48,
                        "step": {"mode": "vertex"},
                        "attributes": [
                            {"format": "float32x3", "offset": 0, "shader_location": 0},
                            {"format": "float32x3", "offset": 12, "shader_location": 1},
                            {"format": "float32x3", "offset": 24, "shader_location": 2},
                        ],
                    }],
                },
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                depth_stencil={
                    "format": wgpu.TextureFormat.depth32float,
                    "depth_write_enabled": False,
                    "depth_compare": "less",
                },
                fragment={
                    "module": self._shader,
                    "entry_point": "fs_blend",
                    "targets": [
                        {"format": self._target_format,
                         "blend": {"color": comp, "alpha": comp}}
                    ],
                },
                multisample={"count": self._samples},
            )
            self._layouts[("blend", self._samples)] = pipe.get_bind_group_layout(0)
            self._blend_pipes[self._samples] = pipe
        return pipe

    def _prepare(self, slot: _Slot, spec: SurfaceSpec, entry: str) -> None:
        verts = spec.packed_vertices().reshape(-1)
        mat = np.zeros(16, np.float32)
        mat[0:3] = spec.color
        mat[3] = spec.opacity
        mat[4:7] = spec.step
        mat[7] = 1.0 if spec.mesh else 0.0
        queue = self._device.queue
        queue.write_buffer(slot.mat_buf, 0, mat)
        queue.write_buffer(slot.vbuf, 0, verts)
        queue.write_buffer(slot.ibuf, 0, spec.idx.astype(np.uint32).reshape(-1))
        key = (entry, self._samples)
        bg = slot.bind_groups.get(key)
        if bg is None:
            layout = self._layouts.get(key)
            if layout is None:
                layout = (
                    self._oit_pipeline() if entry == "fs_oit" else self._blend_pipeline()
                ).get_bind_group_layout(0)
                self._layouts[key] = layout
            bg = self._device.create_bind_group(
                layout=layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cam_buf}},
                    {"binding": 1, "resource": {"buffer": slot.mat_buf}},
                ],
            )
            slot.bind_groups[key] = bg

    def _next_slot(self, spec: SurfaceSpec) -> _Slot:
        n_v = int(spec.pos.shape[0])
        n_i = int(spec.idx.size)
        while len(self._slots) <= self._index:
            self._slots.append(_Slot(self._device, n_v, n_i))
        slot = self._slots[self._index]
        slot.ensure(n_v, n_i)
        self._index += 1
        return slot

    def draw_oit(self, rp: GPURenderPassEncoder, spec: SurfaceSpec) -> None:
        """One batch into the OIT accumulation/transmittance pass."""
        if spec.idx.size == 0:
            return
        slot = self._next_slot(spec)
        self._prepare(slot, spec, "fs_oit")
        pipe = self._oit_pipeline()
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, slot.bind_groups[("fs_oit", self._samples)])
        rp.set_vertex_buffer(0, slot.vbuf)
        rp.set_index_buffer(slot.ibuf, "uint32")
        rp.draw_indexed(int(spec.idx.size))

    def draw_blended(self, rp: GPURenderPassEncoder, spec: SurfaceSpec) -> None:
        """Fallback: one batch with ordinary alpha blending."""
        if spec.idx.size == 0:
            return
        slot = self._next_slot(spec)
        self._prepare(slot, spec, "fs_blend")
        rp.set_pipeline(self._blend_pipeline())
        rp.set_bind_group(0, slot.bind_groups[("fs_blend", self._samples)])
        rp.set_vertex_buffer(0, slot.vbuf)
        rp.set_index_buffer(slot.ibuf, "uint32")
        rp.draw_indexed(int(spec.idx.size))

    # -- composition ---------------------------------------------------------------

    def compose(
        self,
        rp: GPURenderPassEncoder,
        scene_view: wgpu.GPUTextureView,
        accum_view: wgpu.GPUTextureView,
        trans_view: wgpu.GPUTextureView,
    ) -> None:
        """Full-screen ``accum + scene * transmittance`` into the pass."""
        pipe = self._compose_pipeline()
        assert self._compose_layout is not None
        bg = self._device.create_bind_group(
            layout=self._compose_layout,
            entries=[
                {"binding": 0, "resource": scene_view},
                {"binding": 1, "resource": accum_view},
                {"binding": 2, "resource": trans_view},
                {"binding": 3, "resource": self._sampler},
            ],
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bg)
        rp.draw(6)

    def _compose_pipeline(self) -> wgpu.GPURenderPipeline:
        if self._compose_pipe is None:
            self._compose_pipe = self._device.create_render_pipeline(
                label="oit compose",
                layout="auto",
                vertex={
                    "module": self._compose_shader,
                    "entry_point": "vs",
                    "buffers": [],
                },
                primitive={"topology": "triangle-list"},
                fragment={
                    "module": self._compose_shader,
                    "entry_point": "fs",
                    "targets": [{"format": self._target_format}],
                },
            )
            self._compose_layout = self._compose_pipe.get_bind_group_layout(0)
        return self._compose_pipe