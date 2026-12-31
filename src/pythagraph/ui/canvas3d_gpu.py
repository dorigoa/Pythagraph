"""GPU frame of the 3D canvas (phase 11 split).

One multisample pass draws the opaque scene (surfaces, grid, axes,
curves, points) into an internal texture; when there are transparent
surfaces and the adapter can render ``rgba16float`` at 4 samples, a
second pass writes the order-independent accumulation/transmittance
textures (depth test on, depth write off) and a full-screen pass
composes everything into the target.  Without MSAA float the fallback
draws the transparent surfaces with ordinary alpha blending inside the
first pass (``render/transparency.py``).

The widget keeps the camera, the input and the specs; this module owns
the textures and the passes, on screen and for the offscreen PNG export
(the pixel readback and the tick labels are recorded here, the
``QImage`` assembly stays in ``canvas3d.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import wgpu

if TYPE_CHECKING:
    from ..render.box3d import Scene3D
    from ..render.view3d import View3D

from ..render.lines3d import Line3DRenderer, Line3DSpec, Point3DRenderer, Point3DSpec
from ..render.mesh3d import SurfaceRenderer, SurfaceSpec
from ..render.transparency import TransparentRenderer

MSAA_SAMPLES = 4  # on-screen sample count; the offscreen PNG renders at 1

GRID_W_PX = 1.0
AXIS_W_PX = 1.8
EDGE_W_PX = 1.3
TICK_W_PX = 1.4
CURVE_W_PX = 2.4


@dataclass(frozen=True, slots=True)
class Frame3D:
    """Everything one frame needs: theme colors, the box scene and the
    spec lists (the plane fill rides inside ``transparent``)."""

    colors: dict
    scene: Scene3D
    surfaces: list[SurfaceSpec]
    transparent: list[SurfaceSpec]
    curves: list[Line3DSpec]
    points: list[Point3DSpec]


class Scene3DGpu:
    """Textures and render passes of the 3D scene."""

    def __init__(self, device: wgpu.GPUDevice, target_format: str) -> None:
        self._device = device
        self._fmt = target_format
        self.surfaces = SurfaceRenderer(device, target_format)
        self.lines = Line3DRenderer(device, target_format)
        self.points = Point3DRenderer(device, target_format)
        self.transparent = TransparentRenderer(device, target_format)
        self._samples = 1
        self._tex_size: tuple[int, int] = (0, 0)
        self._tex_samples = 0
        self._msaa: wgpu.GPUTexture | None = None
        self._scene1: wgpu.GPUTexture | None = None
        self._depth: wgpu.GPUTexture | None = None
        self._acc_msaa: wgpu.GPUTexture | None = None
        self._trans_msaa: wgpu.GPUTexture | None = None
        self._acc1: wgpu.GPUTexture | None = None
        self._trans1: wgpu.GPUTexture | None = None

    def set_sample_count(self, count: int) -> None:
        self._samples = max(1, int(count))

    # -- textures -------------------------------------------------------------------

    def _ensure_textures(self, w_px: int, h_px: int) -> None:
        if (
            self._tex_size == (w_px, h_px)
            and self._tex_samples == self._samples
            and self._msaa is not None
        ):
            return
        self._tex_size = (w_px, h_px)
        self._tex_samples = self._samples
        size = (w_px, h_px, 1)
        self._msaa = self._device.create_texture(
            label="msaa3d", size=size, sample_count=self._samples,
            dimension="2d", format=self._fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self._scene1 = self._device.create_texture(
            label="scene3d", size=size, sample_count=1, dimension="2d",
            format=self._fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self._depth = self._device.create_texture(
            label="depth3d", size=size, sample_count=self._samples,
            dimension="2d", format=wgpu.TextureFormat.depth32float,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        if self._samples > 1:
            self._acc_msaa = self._device.create_texture(
                label="acc_msaa", size=size, sample_count=self._samples,
                dimension="2d", format=wgpu.TextureFormat.rgba16float,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self._trans_msaa = self._device.create_texture(
                label="trans_msaa", size=size, sample_count=self._samples,
                dimension="2d", format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
        else:
            self._acc_msaa = None
            self._trans_msaa = None
        self._acc1 = self._device.create_texture(
            label="acc3d", size=size, sample_count=1, dimension="2d",
            format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        self._trans1 = self._device.create_texture(
            label="trans3d", size=size, sample_count=1, dimension="2d",
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )

    # -- frame ----------------------------------------------------------------------

    def render(
        self, enc: wgpu.GPUCommandEncoder, target: wgpu.GPUTexture,
        w_px: int, h_px: int, ratio: float, view: View3D, frame: Frame3D,
    ) -> None:
        """Draw one frame: opaque pass, optional OIT pass, composition."""
        self._ensure_textures(w_px, h_px)
        cam = view.camera_uniform()
        renderers = (self.surfaces, self.lines, self.points, self.transparent)
        for renderer in renderers:
            renderer.begin_frame()
            renderer.set_sample_count(self._samples)
        self.lines.set_size(w_px, h_px)
        self.points.set_size(w_px, h_px)
        for renderer in renderers:
            renderer.set_camera(cam)
        assert self._msaa is not None and self._depth is not None
        assert self._scene1 is not None
        oit = self.transparent.supports_msaa and bool(frame.transparent)
        ws = ratio  # line widths scale with the pixel ratio
        clear = frame.colors["clear"]
        # At 1 sample there is nothing to resolve: the opaque pass draws
        # straight into its destination, which must then be stored.
        if self._samples > 1:
            color_view: wgpu.GPUTexture = self._msaa
            resolve = self._scene1 if oit else target
        else:
            color_view = self._scene1 if oit else target
            resolve = None
        store = "discard" if self._samples > 1 else "store"
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": color_view.create_view(),
                    "resolve_target": resolve.create_view() if resolve is not None else None,
                    "load_op": "clear",
                    "store_op": store,
                    "clear_value": clear,
                }
            ],
            depth_stencil_attachment={
                "view": self._depth.create_view(),
                "depth_load_op": "clear",
                "depth_store_op": "store" if oit else "discard",
                "depth_clear_value": 1.0,
            },
        )
        self._draw_opaque(rp, frame, ws)
        if not oit:
            for spec in frame.transparent:
                self.transparent.draw_blended(rp, spec)
        rp.end()
        if oit:
            self._draw_oit(enc, frame)
            self._compose(enc, target, frame)

    def _draw_opaque(self, rp, frame: Frame3D, ws: float) -> None:
        scene = frame.scene
        for spec in frame.surfaces:
            self.surfaces.draw(rp, spec)
        self.lines.draw(rp, Line3DSpec(scene.grid, frame.colors["grid"], GRID_W_PX * ws))
        self.lines.draw(rp, Line3DSpec(scene.axes, frame.colors["edge"], AXIS_W_PX * ws))
        self.lines.draw(rp, Line3DSpec(scene.edges, frame.colors["edge"], EDGE_W_PX * ws))
        self.lines.draw(rp, Line3DSpec(scene.ticks, frame.colors["edge"], TICK_W_PX * ws))
        for spec in frame.curves:
            self.lines.draw(
                rp,
                Line3DSpec(spec.segs, spec.color, max(spec.width_px, CURVE_W_PX) * ws),
            )
        for spec in frame.points:
            self.points.draw(
                rp,
                Point3DSpec(spec.pts, spec.color, max(spec.radius_px, 3.0) * ws),
            )

    def _draw_oit(self, enc: wgpu.GPUCommandEncoder, frame: Frame3D) -> None:
        """Second pass: transparent surfaces into the accumulation and
        transmittance textures (resolved to 1 sample when multisampled)."""
        assert self._depth is not None
        assert self._acc1 is not None and self._trans1 is not None
        if self._samples > 1:
            assert self._acc_msaa is not None and self._trans_msaa is not None
            acc_view, acc_resolve = self._acc_msaa, self._acc1
            trans_view, trans_resolve = self._trans_msaa, self._trans1
        else:
            acc_view, acc_resolve = self._acc1, None
            trans_view, trans_resolve = self._trans1, None
        store = "discard" if self._samples > 1 else "store"
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": acc_view.create_view(),
                    "resolve_target": acc_resolve.create_view() if acc_resolve is not None else None,
                    "load_op": "clear",
                    "store_op": store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                },
                {
                    "view": trans_view.create_view(),
                    "resolve_target": trans_resolve.create_view() if trans_resolve is not None else None,
                    "load_op": "clear",
                    "store_op": store,
                    "clear_value": (1.0, 1.0, 1.0, 1.0),
                },
            ],
            depth_stencil_attachment={
                "view": self._depth.create_view(),
                "depth_load_op": "load",
                "depth_store_op": "discard",
            },
        )
        for spec in frame.transparent:
            self.transparent.draw_oit(rp, spec)
        rp.end()

    def _compose(
        self, enc: wgpu.GPUCommandEncoder, target: wgpu.GPUTexture, frame: Frame3D
    ) -> None:
        assert self._scene1 is not None and self._acc1 is not None
        assert self._trans1 is not None
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": target.create_view(),
                    "load_op": "clear",
                    "store_op": "store",
                    "clear_value": frame.colors["clear"],
                }
            ]
        )
        self.transparent.compose(
            rp,
            self._scene1.create_view(),
            self._acc1.create_view(),
            self._trans1.create_view(),
        )
        rp.end()

    # -- offscreen readback -----------------------------------------------------------

    def render_texture(
        self, w_px: int, h_px: int, ratio: float, view: View3D, frame: Frame3D,
        transparent_bg: bool,
    ) -> np.ndarray:
        """Render one frame into a fresh texture (the canvas format, so
        the pipelines match) and read the pixels back as a ``(h, w, 4)``
        uint8 array in RGBA order (PNG export)."""
        colors = frame.colors
        if transparent_bg:
            colors = {**colors, "clear": (0.0, 0.0, 0.0, 0.0)}
            frame = Frame3D(
                colors=colors, scene=frame.scene, surfaces=frame.surfaces,
                transparent=frame.transparent, curves=frame.curves,
                points=frame.points,
            )
        texture = self._device.create_texture(
            label="export3d", size=(w_px, h_px, 1), sample_count=1,
            dimension="2d", format=self._fmt,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        enc = self._device.create_command_encoder()
        self.render(enc, texture, w_px, h_px, ratio, view, frame)
        bytes_per_row = ((w_px * 4) + 255) // 256 * 256
        buffer = self._device.create_buffer(
            size=bytes_per_row * h_px,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
        )
        enc.copy_texture_to_buffer(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buffer, "bytes_per_row": bytes_per_row,
             "rows_per_image": h_px},
            (w_px, h_px, 1),
        )
        self._device.queue.submit([enc.finish()])
        buffer.map_sync("READ")
        try:
            raw = bytes(buffer.read_mapped())
        finally:
            buffer.unmap()
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(h_px, bytes_per_row)
        out = np.ascontiguousarray(pixels[:, : w_px * 4].reshape(h_px, w_px, 4))
        if "bgra" in str(self._fmt):
            out = out[:, :, [2, 1, 0, 3]].copy()
        return out