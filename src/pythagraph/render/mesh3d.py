"""Lit triangle meshes for 3D surfaces (wgpu) and the z colormap.

Vertices arrive already in *cube* coordinates with normals computed in
the same normalized space (the camera's 3x3 rotation carries both to
view space).  Two fixed lights travel with the camera plus an ambient
term; faces are never culled and the fragment shader flips the normal
on back faces, so the underside of a surface is lit too.

Optional mesh lines follow world-coordinate steps: the fragment
shader rebuilds the world position from the box uniforms and draws a
line wherever ``fract`` of ``world / step`` is close to an integer,
thickened by ``fwidth`` so lines stay one pixel wide at any zoom.
Fragments outside the box are discarded.

The z colormap is computed on the CPU per vertex (OKLab interpolation
between stops defined here — perceptually smooth, no shader branching).

Vertex and index buffers are written only when the arrays of a spec
change.  Panning and zooming the box only change ``offset`` and
``scale``, 32 bytes of the material uniform applied by the vertex
shader, so the rescaling itself runs entirely on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

DEPTH_FORMAT = wgpu.TextureFormat.depth32float

WGSL = """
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
    offset: vec4f,
    scale: vec4f,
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
};

@vertex
fn vs(i: VIn) -> VOut {
    var o: VOut;
    let p = i.pos * mat.scale.xyz + mat.offset.xyz;
    let clip = cam.proj * (cam.view * vec4f(p, 1.0));
    o.pos = clip;
    o.nrm = normalize(cam.nmat * i.nrm);
    o.world = cam.box_min.xyz + (p * 0.5 + 0.5) * cam.box_size.xyz;
    o.col = i.col;
    o.boxp = p;
    return o;
}

fn line_alpha(coord: vec3f, st: vec3f) -> f32 {
    let q = coord / max(st, vec3f(1e-9));
    let d = abs(fract(q + 0.5) - 0.5);
    let fw = max(fwidth(q), vec3f(1e-6));
    let m = min(min(d.x / fw.x, d.y / fw.y), d.z / fw.z);
    return clamp(1.0 - m, 0.0, 1.0);
}

@fragment
fn fs(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (any(abs(i.boxp) > vec3f(1.001))) { discard; }
    var n = normalize(i.nrm);
    if (!front) { n = -n; }
    let l0 = normalize(vec3f(0.45, 0.6, 0.9));   // camera-fixed key light
    let l1 = normalize(vec3f(-0.7, 0.3, 0.2));   // camera-fixed fill light
    let diff = max(dot(n, l0), 0.0) * 0.75 + max(dot(n, l1), 0.0) * 0.3;
    var rgb = i.col * (0.4 + diff);
    if (mat.mesh_on > 0.5) {
        let a = line_alpha(i.world, mat.step);
        rgb = mix(rgb, mix(rgb, vec3f(1.0), 0.55), a);
    }
    let alpha = mat.color.a;
    return vec4f(rgb * alpha, alpha);
}
"""


# -- colormap ---------------------------------------------------------------------

# Stops chosen by eye: dark blue -> teal -> pale yellow, interpolated in
# OKLab so equal steps in z look equally spaced in lightness.
_STOPS = np.array(
    [
        [0.16, 0.20, 0.47],
        [0.15, 0.46, 0.66],
        [0.20, 0.70, 0.62],
        [0.55, 0.83, 0.52],
        [0.94, 0.90, 0.53],
    ],
    dtype=np.float64,
)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.clip(c, 0.0, None), 1.0 / 2.4) - 0.055)


def _linear_to_oklab(c: np.ndarray) -> np.ndarray:
    l_ = np.cbrt(0.4122214708 * c[..., 0] + 0.5363325363 * c[..., 1] + 0.0514459929 * c[..., 2])
    m_ = np.cbrt(0.2119034982 * c[..., 0] + 0.6806995451 * c[..., 1] + 0.1073969566 * c[..., 2])
    s_ = np.cbrt(0.0883024619 * c[..., 0] + 0.2817188376 * c[..., 1] + 0.6299787005 * c[..., 2])
    return np.stack(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ],
        axis=-1,
    )


def _oklab_to_linear(ok: np.ndarray) -> np.ndarray:
    lab, a, b = ok[..., 0], ok[..., 1], ok[..., 2]
    l_ = lab + 0.3963377774 * a + 0.2158037573 * b
    m_ = lab - 0.1055613458 * a - 0.0638541728 * b
    s_ = lab - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    return np.stack(
        [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ],
        axis=-1,
    )


def colormap_z(z: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """RGB float32 ``(n, 3)`` from world ``z`` values (NaN maps to zero)."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    span = max(z_hi - z_lo, 1e-300)
    t = np.clip((z - z_lo) / span, 0.0, 1.0)
    stops = _linear_to_oklab(_srgb_to_linear(_STOPS))  # interpolate in OKLab
    pos = t * (stops.shape[0] - 1)
    k = np.clip(pos.astype(np.int64), 0, stops.shape[0] - 2)
    f = (pos - k)[..., None]
    lab = stops[k] * (1.0 - f) + stops[k + 1] * f
    rgb = _linear_to_srgb(_oklab_to_linear(lab))
    out = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    out[~np.isfinite(z)] = 0.0
    return out


# -- mesh specs ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurfaceSpec:
    """One surface: cube-space geometry and per-vertex colors.

    ``pos`` ``(n,3)``, ``nrm`` ``(n,3)`` (cube-space normals), ``col``
    ``(n,3)``; ``idx`` ``(m,3)`` uint32 triangles; ``step`` the world
    spacing of the mesh lines (used when ``mesh`` is true).
    """

    pos: np.ndarray
    nrm: np.ndarray
    col: np.ndarray
    idx: np.ndarray
    color: tuple[float, float, float]
    opacity: float = 1.0
    mesh: bool = False
    step: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # The shader draws ``pos * scale + offset``: from the box the
    # positions were computed for to the current one.  The arrays must
    # never be modified in place: their identity decides the upload.
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def material(self) -> np.ndarray:
        """The ``Mat`` uniform block: 16 float32."""
        mat = np.zeros(16, np.float32)
        mat[0:3] = self.color
        mat[3] = self.opacity
        mat[4:7] = self.step
        mat[7] = 1.0 if self.mesh else 0.0
        mat[8:11] = self.offset
        mat[12:15] = self.scale
        return mat

    def packed_vertices(self) -> np.ndarray:
        """Interleaved ``(n, 12)`` float32: pos, nrm, col, pad."""
        n = int(self.pos.shape[0])
        out = np.zeros((n, 12), dtype=np.float32)
        out[:, 0:3] = self.pos
        out[:, 3:6] = self.nrm
        out[:, 6:9] = self.col
        out[:, 9] = 1.0
        return out


class _Slot:
    def __init__(self, device: wgpu.GPUDevice, v_cap: int, i_cap: int) -> None:
        self.device = device
        self.mat_buf = device.create_buffer(
            size=64, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.v_cap = max(v_cap, 64)
        self.i_cap = max(i_cap, 192)
        self.vbuf = self._make_v()
        self.ibuf = self._make_i()
        # The arrays now in the buffers, compared by identity.
        self._loaded: tuple[np.ndarray, ...] | None = None
        # One bind group per sample count: an auto layout belongs to the
        # pipeline that created it (MSAA pass and offscreen pass differ).
        self.bind_groups: dict[int, wgpu.GPUBindGroup] = {}

    def _make_v(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.v_cap * 48, usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST
        )

    def _make_i(self) -> wgpu.GPUBuffer:
        return self.device.create_buffer(
            size=self.i_cap * 4, usage=wgpu.BufferUsage.INDEX | wgpu.BufferUsage.COPY_DST
        )

    def ensure(self, n_verts: int, n_idx: int) -> None:
        grew = False
        if n_verts > self.v_cap:
            while self.v_cap < n_verts:
                self.v_cap *= 2
            self.vbuf = self._make_v()
            grew = True
        if n_idx > self.i_cap:
            while self.i_cap < n_idx:
                self.i_cap *= 2
            self.ibuf = self._make_i()
            grew = True
        if grew:
            self.bind_groups.clear()
            self._loaded = None

    def upload(self, spec: SurfaceSpec) -> None:
        """Write the uniform, and the geometry only if it is new."""
        queue = self.device.queue
        queue.write_buffer(self.mat_buf, 0, spec.material())
        arrays = (spec.pos, spec.nrm, spec.col, spec.idx)
        if self._loaded is not None and all(
            a is b for a, b in zip(self._loaded, arrays)
        ):
            return
        self._loaded = None
        queue.write_buffer(self.vbuf, 0, spec.packed_vertices().reshape(-1))
        queue.write_buffer(self.ibuf, 0, spec.idx.astype(np.uint32).reshape(-1))
        self._loaded = arrays


class SurfaceRenderer:
    """Draws ``SurfaceSpec`` batches; buffers rotate through slots.

    The sample count of the render pass (4 on screen with MSAA, 1 for
    the offscreen PNG) is set with :meth:`set_sample_count`; pipelines
    are built lazily, one per count, because a pipeline must match the
    sample count of the attachments it draws into.
    """

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        self._shader = device.create_shader_module(label="mesh3d", code=WGSL)
        self._target_format = target_format
        self._pipes: dict[int, wgpu.GPURenderPipeline] = {}
        self._samples = 1
        self._layouts: dict[int, wgpu.GPUBindGroupLayout] = {}
        self.cam_buf = device.create_buffer(
            size=592, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._slots: list[_Slot] = []
        self._index = 0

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
                label=f"mesh3d x{self._samples}",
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
                    "format": DEPTH_FORMAT,
                    "depth_write_enabled": True,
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

    def set_camera(self, data: np.ndarray) -> None:
        self._device.queue.write_buffer(self.cam_buf, 0, data)

    def begin_frame(self) -> None:
        self._index = 0

    def draw(self, render_pass: GPURenderPassEncoder, spec: SurfaceSpec) -> None:
        n_idx = int(spec.idx.size) if spec.idx.size else 0
        if n_idx == 0:
            return
        slot = self._next_slot(spec)
        slot.upload(spec)
        pipe = self._pipeline()
        bg = slot.bind_groups.get(self._samples)
        if bg is None:
            bg = self._device.create_bind_group(
                layout=self._layouts[self._samples],
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cam_buf}},
                    {"binding": 1, "resource": {"buffer": slot.mat_buf}},
                ],
            )
            slot.bind_groups[self._samples] = bg
        render_pass.set_pipeline(pipe)
        render_pass.set_bind_group(0, bg)
        render_pass.set_vertex_buffer(0, slot.vbuf)
        render_pass.set_index_buffer(slot.ibuf, "uint32")
        # wgpu-py order: index_count, instance_count, first_index, ...
        render_pass.draw_indexed(n_idx)

    def _next_slot(self, spec: SurfaceSpec) -> _Slot:
        n_v = int(spec.pos.shape[0])
        n_i = int(spec.idx.size)
        while len(self._slots) <= self._index:
            self._slots.append(_Slot(self._device, n_v, n_i))
        slot = self._slots[self._index]
        slot.ensure(n_v, n_i)
        self._index += 1
        return slot
