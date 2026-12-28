"""Region fills for inequalities: triangles and full-screen masks.

``RegionSpec`` is the data the controller hands to the canvas.  Explicit
inequalities carry triangles in *world* coordinates (the canvas projects
them every frame, like curves).  General inequalities carry an ``r8unorm``
mask, a snapshot of the condition on 2-physical-pixel cells taken for a
specific view: while the view moves the shader maps screen pixels back
into the snapshot with a per-draw affine transform (``uv = base +
slope * ndc``), so the mask pans and zooms with the geometry until the
worker replaces it.  Linear filtering smooths the 2-pixel cells.

The mask is premultiplied like everything else: ``alpha = mask *
color.a``.  ``queue.write_texture`` is used for the upload: unlike
``copy_buffer_to_texture`` it has no 256-byte row-alignment requirement,
so ``bytes_per_row`` is the real cell count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

WGSL = """
struct U { base: vec2f, slope: vec2f, pad: vec2f, color: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    let x = select(-1.0, 1.0, (vi == 1u) || (vi == 4u) || (vi == 5u));
    let y = select(-1.0, 1.0, (vi == 2u) || (vi == 3u) || (vi == 5u));
    var o: VOut;
    o.pos = vec4f(x, y, 0.0, 1.0);
    o.uv = u.base + u.slope * vec2f(x, y);
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    if (any(i.uv < vec2f(0.0)) || any(i.uv > vec2f(1.0))) {
        return vec4f(0.0);
    }
    let m = textureSample(tex, samp, i.uv).r;
    let alpha = m * u.color.a;
    return vec4f(u.color.rgb * alpha, alpha);
}
"""


@dataclass(frozen=True, slots=True)
class RegionSpec:
    """One styled inequality region.

    Either ``tri`` (``(m, 3, 2)`` world float64, explicit bands) or
    ``mask`` (``(h, w)`` uint8 on 2-px cells, general conditions) is set.
    ``snap`` is ``(cx, cy, sx, sy, width_px, height_px)`` of the view the
    mask was sampled for; ``None`` with triangles.
    """

    tri: np.ndarray | None = None
    mask: np.ndarray | None = None
    snap: tuple[float, float, float, float, float, float] | None = None
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity: float = 0.25


class _MaskUniformSlot:
    """Cycled uniform buffers: never written twice in the same frame."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        self.buffer = device.create_buffer(
            size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )


class RegionRenderer:
    """Draws the mask snapshot as a screen-aligned quad."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        shader = device.create_shader_module(label="fill2d-mask", code=WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipe = device.create_render_pipeline(
            label="fill2d-mask",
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
        self._sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
        self._slots: list[_MaskUniformSlot] = []
        self._index = 0

    def begin_frame(self) -> None:
        """Restart uniform slot cycling for a new frame."""
        self._index = 0

    def create_mask_texture(self, width: int, height: int) -> wgpu.GPUTexture:
        """An ``r8unorm`` texture ready for ``queue.write_texture``."""
        return self._device.create_texture(
            label="fill2d-mask",
            size=(max(int(width), 1), max(int(height), 1), 1),
            sample_count=1,
            dimension="2d",
            format="r8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )

    def draw_mask(
        self,
        render_pass: GPURenderPassEncoder,
        texture: wgpu.GPUTexture,
        base: tuple[float, float],
        slope: tuple[float, float],
        color: tuple[float, float, float, float],
    ) -> None:
        """Full-screen draw of the mask; ``base``/``slope`` map NDC to uv."""
        if len(self._slots) <= self._index:
            self._slots.append(_MaskUniformSlot(self._device))
        slot = self._slots[self._index]
        self._index += 1
        data = np.array(
            [base[0], base[1], slope[0], slope[1], 0.0, 0.0, *color], np.float32
        )
        self._device.queue.write_buffer(slot.buffer, 0, data)
        bind_group = self._device.create_bind_group(
            layout=self._layout,
            entries=[
                {"binding": 0, "resource": {"buffer": slot.buffer}},
                {"binding": 1, "resource": texture.create_view()},
                {"binding": 2, "resource": self._sampler},
            ],
        )
        render_pass.set_pipeline(self._pipe)
        render_pass.set_bind_group(0, bind_group)
        render_pass.draw(6)


def mask_uv_transform(
    snap: tuple[float, float, float, float, float, float],
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    width_px: float,
    height_px: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(base, slope)`` mapping NDC to mask uv during pan/zoom.

    ``snap`` is the view captured with the mask; the other arguments are
    the current view.  Computed in float64, exact at any zoom.
    """
    cx0, cy0, sx0, sy0, w0, h0 = snap
    base_x = 0.5 + (cx - cx0) / (sx0 * w0)
    slope_x = 0.5 * width_px * (sx / sx0) / w0
    base_y = 0.5 + (cy0 - cy) / (sy0 * h0)
    slope_y = -0.5 * height_px * (sy / sy0) / h0
    return (base_x, base_y), (slope_x, slope_y)
