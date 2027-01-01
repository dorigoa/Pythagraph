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

Phase 12b adds :class:`ShaderFillRenderer`: a full-screen quad whose
fragment shader evaluates the generated ``cond(x, y, z)`` (from
``codegen/``) at four fixed sub-pixel positions, so the fill is crisp at
any zoom and pans with uniform updates only.  ``float32`` is acceptable
here under :func:`region_precision_ok`, the per-frame precision gate.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

from .pipeline_cache import PipelineCache

if TYPE_CHECKING:
    from wgpu.gpu import GPURenderPassEncoder

WGSL = """
// ``color`` at byte 32: a vec4f in a uniform buffer needs 16-byte alignment
// (two f32 of padding after the three vec2f), as in the shader fill.
struct U { base: vec2f, slope: vec2f, pad: vec2f, pad2: vec2f, color: vec4f };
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

    Either ``tri`` (``(m, 3, 2)`` world float64, explicit bands), ``mask``
    (``(h, w)`` uint8 on 2-px cells, general conditions) or ``shader`` (the
    generated WGSL, evaluated per pixel) is set.  ``snap`` is
    ``(cx, cy, sx, sy, width_px, height_px)`` of the view the mask was
    sampled for; ``None`` with triangles and with the shader.

    With ``shader``, ``sliders`` names the uniforms in buffer order and
    ``param_fn`` reads their current values from the workspace at draw
    time, so a moving slider needs no resampling.
    """

    tri: np.ndarray | None = None
    mask: np.ndarray | None = None
    snap: tuple[float, float, float, float, float, float] | None = None
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity: float = 0.25
    shader: str | None = None
    sliders: tuple[str, ...] = ()
    param_fn: Callable[[], Sequence[float]] | None = None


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
            [base[0], base[1], slope[0], slope[1], 0.0, 0.0, 0.0, 0.0, *color],
            np.float32,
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


# -- per-pixel condition fill (phase 12b) -------------------------------------

# float32 has about 7 decimal digits: the pixel step must stay above this
# fraction of the view's coordinate scale, or the world position of a pixel
# loses too much precision.  Checked every frame; below it the CPU mask is
# used instead (the only exception to the float64 rule of CLAUDE.md).
PRECISION_LIMIT = 1e-5

# Entry point appended to the generated text (runtime + ``fn cond``).
# ``u`` is the view uniform; ``params`` (binding 1) comes from the runtime.
FILL_WGSL = """
// ``color`` must land at byte 32: a vec4f in a uniform buffer needs 16-byte
// alignment, so the padding is two f32 (8 bytes after the three vec2f).
struct U {
    center: vec2f,
    step: vec2f,
    screen: vec2f,
    _pad: vec2f,
    color: vec4f,
};
@group(0) @binding(0) var<uniform> u: U;

struct VOut { @builtin(position) pos: vec4f, @location(0) px: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    let x = select(-1.0, 1.0, (vi == 1u) || (vi == 4u) || (vi == 5u));
    let y = select(-1.0, 1.0, (vi == 2u) || (vi == 3u) || (vi == 5u));
    var o: VOut;
    o.pos = vec4f(x, y, 0.0, 1.0);
    // Pixel coordinates: row 0 is the top of the screen (NDC y = +1).
    o.px = vec2f((x * 0.5f + 0.5f) * u.screen.x,
                 (0.5f - y * 0.5f) * u.screen.y);
    return o;
}

// Condition at a screen point: y grows downwards on screen, so the world
// y step is subtracted.  ``mono`` is unused (the fill is 2D only).
fn _inside(px: vec2f) -> bool {
    let half = u.screen * 0.5f;
    let wx = u.center.x + (px.x - half.x) * u.step.x;
    let wy = u.center.y + (half.y - px.y) * u.step.y;
    return cond(wx, wy, 0.0f);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    // Four fixed samples per pixel: the opacity is their true fraction.
    // ``i.px`` is interpolated at the pixel center, hence the +-0.25.
    let hits =
          select(0.0f, 1.0f, _inside(i.px + vec2f(-0.25f, -0.25f)))
        + select(0.0f, 1.0f, _inside(i.px + vec2f(0.25f, -0.25f)))
        + select(0.0f, 1.0f, _inside(i.px + vec2f(-0.25f, 0.25f)))
        + select(0.0f, 1.0f, _inside(i.px + vec2f(0.25f, 0.25f)));
    let alpha = hits * 0.25f * u.color.a;
    return vec4f(u.color.rgb * alpha, alpha);
}
"""


def region_precision_ok(
    sx: float, sy: float, bounds: tuple[float, float, float, float]
) -> bool:
    """True while ``float32`` keeps the fill precise enough for this view."""
    xmin, ymin, xmax, ymax = bounds
    limit = max(abs(xmin), abs(ymin), abs(xmax), abs(ymax))
    if not math.isfinite(limit) or limit <= 0.0:
        return True
    return min(sx, sy) / limit > PRECISION_LIMIT


class _FillUniformSlot:
    """Cycled buffer pair: never written twice in the same frame."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        self.view = device.create_buffer(
            size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        # params: array<vec4f, 16> (codegen/runtime.py), 64 slider floats.
        self.params = device.create_buffer(
            size=256, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )


class ShaderFillRenderer:
    """Full-screen draws of a generated ``cond`` (phase 12b).

    The pipeline depends on the shader text and the target format, so it
    comes from a :class:`~.pipeline_cache.PipelineCache`; formats and text
    that failed are remembered and never retried.  Bindings are declared
    explicitly: ``params`` must exist even when the row has no slider.
    """

    def __init__(self, device: wgpu.GPUDevice) -> None:
        self._device = device
        self._cache = PipelineCache()
        self._slots: list[_FillUniformSlot] = []
        self._index = 0

    def begin_frame(self) -> None:
        """Restart uniform slot cycling for a new frame."""
        self._index = 0

    def rejected(self, source: str) -> bool:
        """True when the driver already refused this shader text."""
        return self._cache.rejected(source)

    def draw(
        self,
        render_pass: GPURenderPassEncoder,
        source: str,
        center: tuple[float, float],
        step: tuple[float, float],
        screen: tuple[int, int],
        color: tuple[float, float, float, float],
        params: Sequence[float],
        target_format: str,
    ) -> bool:
        """One full-screen condition draw; ``False`` when it cannot run.

        On failure the text goes to stderr, the source is remembered as
        refused and the caller must fall back to the CPU path.
        """
        key = (source, target_format)
        bundle = self._cache.get(key)
        if bundle is None:
            if self._cache.rejected(source):
                return False
            try:
                bundle = self._build(source, target_format)
            except Exception as exc:  # the driver reports WGSL errors this way
                print(f"fill2d: shader rifiutato ({exc})", file=sys.stderr)
                print(source, file=sys.stderr)
                self._cache.reject(source)
                return False
            self._cache.put(key, bundle)
        pipeline, pipeline_layout = bundle
        try:
            if len(self._slots) <= self._index:
                self._slots.append(_FillUniformSlot(self._device))
            slot = self._slots[self._index]
            self._index += 1
            # struct U layout: center@0, step@8, screen@16, pad@24,
            # color@32 (12 float32, 48 bytes).
            view_data = np.array(
                [
                    center[0], center[1], step[0], step[1],
                    float(screen[0]), float(screen[1]), 0.0, 0.0, *color,
                ],
                np.float32,
            )
            self._device.queue.write_buffer(slot.view, 0, view_data)
            param_data = np.zeros(64, np.float32)
            count = min(len(params), 64)
            if count:
                param_data[:count] = np.asarray(params[:count], np.float32)
            self._device.queue.write_buffer(slot.params, 0, param_data)
            bind_group = self._device.create_bind_group(
                layout=pipeline_layout.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": slot.view}},
                    {"binding": 1, "resource": {"buffer": slot.params}},
                ],
            )
        except Exception as exc:  # bind group validation, lost device
            print(f"fill2d: bind group rifiutato ({exc})", file=sys.stderr)
            print(source, file=sys.stderr)
            self._cache.reject(source)
            return False
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, bind_group)
        render_pass.draw(6)
        return True

    def _build(self, source: str, target_format: str) -> tuple:
        """Shader module, explicit layout and pipeline for one text."""
        device = self._device
        module = device.create_shader_module(
            label="fill2d-cond", code=source + FILL_WGSL
        )
        stage = wgpu.ShaderStage.FRAGMENT | wgpu.ShaderStage.VERTEX
        bind_layout = device.create_bind_group_layout(
            label="fill2d-cond",
            entries=[
                {"binding": 0, "visibility": stage, "buffer": {"type": "uniform"}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": "uniform"}},
            ],
        )
        pipeline_layout = device.create_pipeline_layout(
            label="fill2d-cond", bind_group_layouts=[bind_layout]
        )
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha",
                "operation": "add"}
        pipeline = device.create_render_pipeline(
            label="fill2d-cond",
            layout=pipeline_layout,
            vertex={"module": module, "entry_point": "vs", "buffers": []},
            primitive={"topology": "triangle-list"},
            fragment={
                "module": module,
                "entry_point": "fs",
                "targets": [{"format": target_format,
                             "blend": {"color": comp, "alpha": comp}}],
            },
        )
        return (pipeline, pipeline_layout)
