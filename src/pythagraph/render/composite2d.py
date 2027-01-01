"""Offscreen target used to draw semi-transparent curves.

Semi-transparent strokes must not darken where segments overlap at the
joints: a batch is first drawn opaque into a canvas-sized texture, then the
whole texture is composited onto the canvas multiplied by the opacity.

The texture is premultiplied-alpha, like everything LineRenderer draws.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from wgpu.gpu import GPUEncoder, GPURenderPassEncoder

WGSL = """
// Four f32 and not ``vec3f``: its 16-byte alignment would make the struct 32
// bytes long, twice the buffer.
struct Opacity { value: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> o: Opacity;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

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
fn fs(@location(0) uv: vec2f) -> @location(0) vec4f {
    let c = textureSample(tex, samp, uv);
    return vec4f(c.rgb * o.value, c.a * o.value);
}
"""


class _BlitSlot:
    """Uniform + bind group pair so two blits in one frame stay independent."""

    def __init__(self, device: wgpu.GPUDevice, layout: wgpu.GPUBindGroupLayout,
                 view: wgpu.GPUTextureView, sampler: wgpu.GPUSampler) -> None:
        self.uniform = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self.bind_group = device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": view},
                {"binding": 1, "resource": sampler},
                {"binding": 2, "resource": {"buffer": self.uniform}},
            ],
        )


class Composite2D:
    """One offscreen RGBA target at canvas size, plus an opacity blit."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        self._fmt = target_format
        shader = device.create_shader_module(label="composite2d", code=WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self._pipe = device.create_render_pipeline(
            label="composite2d",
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
        self._sampler = device.create_sampler(mag_filter="nearest", min_filter="nearest")
        self._texture: wgpu.GPUTexture | None = None
        self._view: wgpu.GPUTextureView | None = None
        self._size: tuple[int, int] = (0, 0)
        self._slots: list[_BlitSlot] = []
        self._index = 0

    def begin_frame(self) -> None:
        self._index = 0

    def ensure_size(self, width_px: int, height_px: int) -> None:
        """Resize the offscreen texture when the canvas changed."""
        w, h = max(int(width_px), 1), max(int(height_px), 1)
        if self._texture is not None and (w, h) == self._size:
            return
        self._size = (w, h)
        self._texture = self._device.create_texture(
            label="composite2d",
            size=(w, h, 1),
            sample_count=1,
            dimension="2d",
            format=self._fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self._view = self._texture.create_view()
        self._slots = []

    def begin_pass(self, encoder: GPUEncoder) -> GPURenderPassEncoder:
        """Render pass clearing the offscreen texture to transparent."""
        if self._view is None:
            raise RuntimeError("Composite2D.ensure_size not called")
        return encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self._view,
                    "load_op": "clear",
                    "store_op": "store",
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }
            ]
        )

    def blit(self, render_pass: GPURenderPassEncoder, opacity: float) -> None:
        """Composite the offscreen texture onto ``render_pass`` with ``opacity``."""
        if self._texture is None:
            return
        slot = self._next_slot()
        self._device.queue.write_buffer(
            slot.uniform, 0, np.array([opacity, 0.0, 0.0, 0.0], np.float32)
        )
        render_pass.set_pipeline(self._pipe)
        render_pass.set_bind_group(0, slot.bind_group)
        render_pass.draw(6)

    def _next_slot(self) -> _BlitSlot:
        while len(self._slots) <= self._index:
            assert self._view is not None  # ensure_size ran (blit checks too)
            self._slots.append(_BlitSlot(self._device, self._layout, self._view, self._sampler))
        slot = self._slots[self._index]
        self._index += 1
        return slot
