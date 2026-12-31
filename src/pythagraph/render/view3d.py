"""Orbital camera of the 3D scene, in float64. No GPU here.

The scene is an axis-aligned box of world limits mapped onto the cube
``[-1, 1]``^3: only the normalized coordinates ever reach the GPU (in
``float32``), while every interaction stays in ``float64`` world units.

The camera orbits the box center: ``azimuth`` and ``elevation`` (clamped
to +-89.9 degrees) place the eye at a fixed ``distance`` in normalized
units, ``z`` is up, and the projection is perspective with WebGPU's 0..1
depth range.  Sizes are *physical* pixels: logical coordinates must be
multiplied by the pixel ratio before reaching this class.
"""

from __future__ import annotations

import math

import numpy as np

# Elevation never reaches the poles (the up vector would degenerate).
MAX_ELEVATION = math.radians(89.9)

# Orbit speed in radians per physical pixel of drag.
ORBIT_RATE = 0.006

# Wheel zoom: the box half-extents multiply by exp(-dy * ZOOM_RATE).
ZOOM_RATE = 0.002

_MIN_HALF = 1e-9
_MAX_HALF = 1e12

_UP_WORLD = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class View3D:
    """Camera + box limits of the 3D scene."""

    def __init__(self, width_px: int, height_px: int) -> None:
        self.width_px = max(int(width_px), 1)
        self.height_px = max(int(height_px), 1)
        self.azimuth = -0.9
        self.elevation = 0.35
        self.distance = 4.6
        self.fov = math.radians(50.0)
        # Box limits in world units.
        self.xmin = self.ymin = self.zmin = -5.0
        self.xmax = self.ymax = self.zmax = 5.0

    # -- size and state ---------------------------------------------------------

    def resize(self, width_px: int, height_px: int) -> None:
        self.width_px = max(int(width_px), 1)
        self.height_px = max(int(height_px), 1)

    def clone_size(self, width_px: int, height_px: int) -> View3D:
        other = View3D(width_px, height_px)
        for name in (
            "azimuth", "elevation", "distance", "fov",
            "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
        ):
            setattr(other, name, getattr(self, name))
        return other

    def state(self) -> dict[str, float]:
        """Everything the document stores about this camera."""
        return {
            "xmin": self.xmin, "xmax": self.xmax,
            "ymin": self.ymin, "ymax": self.ymax,
            "zmin": self.zmin, "zmax": self.zmax,
            "azimuth": self.azimuth, "elevation": self.elevation,
            "distance": self.distance,
        }

    def apply_state(self, state: dict[str, float]) -> None:
        for name, value in state.items():
            if hasattr(self, name) and name != "fov":
                setattr(self, name, float(value))
        self.elevation = float(np.clip(self.elevation, -MAX_ELEVATION, MAX_ELEVATION))

    def reset(self) -> None:
        """Default camera and default -5..5 box."""
        self.xmin = self.ymin = self.zmin = -5.0
        self.xmax = self.ymax = self.zmax = 5.0
        self.azimuth = -0.9
        self.elevation = 0.35
        self.distance = 4.6

    # -- box helpers -------------------------------------------------------------

    def center(self) -> np.ndarray:
        return np.array(
            [0.5 * (self.xmin + self.xmax),
             0.5 * (self.ymin + self.ymax),
             0.5 * (self.zmin + self.zmax)],
            dtype=np.float64,
        )

    def half_extents(self) -> np.ndarray:
        return np.array(
            [0.5 * (self.xmax - self.xmin),
             0.5 * (self.ymax - self.ymin),
             0.5 * (self.zmax - self.zmin)],
            dtype=np.float64,
        )

    def box_limits(self) -> tuple[float, float, float, float, float, float]:
        return self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax

    def world_to_box(self, points: np.ndarray) -> np.ndarray:
        """World points ``(n, 3)`` or ``(3,)`` to the cube ``[-1, 1]``^3."""
        arr = np.asarray(points, dtype=np.float64)
        return (arr - self.center()) / self.half_extents()

    def box_to_world(self, points: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`world_to_box`."""
        arr = np.asarray(points, dtype=np.float64)
        return arr * self.half_extents() + self.center()

    # -- camera basis and matrices ----------------------------------------------

    def camera_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit ``right``, ``up`` and ``forward`` (view) vectors.

        Right-handed screen frame: ``right x up`` points back at the eye,
        so ``right = forward x z_up`` and ``up = right x forward`` (the
        other order mirrors the scene left-to-right).
        """
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        direction = np.array(
            [ce * math.cos(self.azimuth), ce * math.sin(self.azimuth), se],
            dtype=np.float64,
        )
        forward = -direction
        right = np.cross(forward, _UP_WORLD)
        right /= max(np.linalg.norm(right), 1e-300)
        up = np.cross(right, forward)
        up /= max(np.linalg.norm(up), 1e-300)
        return right, up, direction  # direction = eye offset / distance

    def _view_project(self) -> tuple[np.ndarray, np.ndarray]:
        """View and projection matrices (row-major; column-vector math)."""
        right, up, direction = self.camera_basis()
        eye = direction * self.distance  # the box center is the cube origin
        view = np.eye(4, dtype=np.float64)
        view[0, :3] = right
        view[1, :3] = up
        view[2, :3] = direction  # the camera looks along -z_view (w > 0)
        view[:3, 3] = -view[:3, :3] @ eye
        f = 1.0 / math.tan(self.fov / 2.0)
        aspect = self.width_px / self.height_px
        near = max(self.distance - 2.0, 0.05)
        far = self.distance + 2.4
        proj = np.zeros((4, 4), dtype=np.float64)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = -(far + near) / (far - near)
        proj[2, 3] = -2.0 * far * near / (far - near)
        proj[3, 2] = -1.0
        # WebGPU depth range 0..1: z' = 0.5 z + 0.5 w.
        proj[2, :] = 0.5 * proj[2, :] + 0.5 * proj[3, :]
        return view, proj

    def mvp(self) -> np.ndarray:
        """The projection @ view matrix (clip = mvp @ [world_box, 1])."""
        view, proj = self._view_project()
        return proj @ view

    def normal_matrix(self) -> np.ndarray:
        """The 3x3 view rotation that carries normals to view space."""
        view, _proj = self._view_project()
        return view[:3, :3]

    def units_per_px(self) -> float:
        """World-normalized units per physical pixel at the center plane."""
        return 2.0 * self.distance * math.tan(self.fov / 2.0) / self.height_px

    # -- projection for labels and picking ---------------------------------------

    def _clip(self, box: np.ndarray) -> np.ndarray:
        """Clip coordinates ``(n, 4)`` of cube points in row-vector form:
        the equivalent of ``mvp @ [x, y, z, 1]`` for many points at once.
        The homogeneous point is spread over the *columns* of ``mvp``, so
        the slices are ``mvp[:, :3]`` and ``mvp[:, 3]`` (not the rows)."""
        m = self.mvp()
        return box @ m[:, :3].T + m[:, 3]

    def project(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World ``(n, 3)`` to ``(px, py)`` physical pixels, depth and ``w > 0``.

        ``px`` is ``(n, 2)`` float64; points behind the camera keep their
        projected position (the caller checks the visibility flag).
        """
        pts = np.atleast_2d(np.asarray(world, dtype=np.float64))
        box = self.world_to_box(pts)
        clip = self._clip(box)
        w = clip[:, 3]
        safe = np.where(np.abs(w) > 1e-12, w, 1e-12)
        ndc = clip[:, :3] / safe[:, None]
        px = np.empty((pts.shape[0], 2), dtype=np.float64)
        px[:, 0] = (ndc[:, 0] * 0.5 + 0.5) * self.width_px
        px[:, 1] = (0.5 - ndc[:, 1] * 0.5) * self.height_px
        return px, ndc[:, 2], w > 1e-9

    def project_box(self, box_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Same as :meth:`project` for points already in cube coordinates."""
        pts = np.atleast_2d(np.asarray(box_points, dtype=np.float64))
        clip = self._clip(pts)
        w = clip[:, 3]
        safe = np.where(np.abs(w) > 1e-12, w, 1e-12)
        ndc = clip[:, :3] / safe[:, None]
        px = np.empty((pts.shape[0], 2), dtype=np.float64)
        px[:, 0] = (ndc[:, 0] * 0.5 + 0.5) * self.width_px
        px[:, 1] = (0.5 - ndc[:, 1] * 0.5) * self.height_px
        return px, w > 1e-9

    # -- interactions -------------------------------------------------------------

    def orbit(self, dx_px: float, dy_px: float) -> None:
        """Drag rotation: grab the box, not the camera.

        At azimuth 0 the eye sits on +x and the screen's right is world
        ``+y``, so dragging right *decreases* the azimuth (the eye
        travels the opposite way around the box, the near face follows
        the pointer).  Dragging down (positive dy) pushes the near face
        down, i.e. the eye rises and one ends up looking more from
        above: the box rotates as if the pointer held its surface.
        """
        self.azimuth = (self.azimuth - dx_px * ORBIT_RATE) % (2.0 * math.pi)
        self.elevation = float(
            np.clip(self.elevation + dy_px * ORBIT_RATE, -MAX_ELEVATION, MAX_ELEVATION)
        )

    def set_view(self, azimuth: float, elevation: float) -> None:
        """One of the preset views (front, side, top)."""
        self.azimuth = azimuth % (2.0 * math.pi)
        self.elevation = float(np.clip(elevation, -MAX_ELEVATION, MAX_ELEVATION))

    def pan(self, dx_px: float, dy_px: float) -> None:
        """Shift+drag: slide the box in the screen plane.

        The limits move by the pointer: a drag right shows what was on the
        left, so the center moves along ``-right`` and ``+up``.
        """
        right, up, _dir = self.camera_basis()
        scale = self.units_per_px()
        disp = (-right * dx_px + up * dy_px) * scale  # normalized units
        center = self.center() + disp * self.half_extents()
        half = self.half_extents()
        self.xmin, self.xmax = center[0] - half[0], center[0] + half[0]
        self.ymin, self.ymax = center[1] - half[1], center[1] + half[1]
        self.zmin, self.zmax = center[2] - half[2], center[2] + half[2]

    def zoom(self, factor: float) -> None:
        """Wheel: scale the box about its center (the camera stays put)."""
        half = self.half_extents() * factor
        half = np.clip(half, _MIN_HALF, _MAX_HALF)
        center = self.center()
        self.xmin, self.xmax = center[0] - half[0], center[0] + half[0]
        self.ymin, self.ymax = center[1] - half[1], center[1] + half[1]
        self.zmin, self.zmax = center[2] - half[2], center[2] + half[2]

    # -- GPU upload helpers ---------------------------------------------------------

    def camera_uniform(self) -> np.ndarray:
        """Camera block for the shaders (52 float32 = 208 bytes; the GPU
        buffers are padded to 592):

        ``view`` mat4x4, ``proj`` mat4x4, ``nmat`` mat3x3 (12 float, columns
        padded), ``box_min`` vec4, ``box_size`` vec4.  Matrices are
        transposed: WGSL uniform arrays are column-major.
        """
        view, proj = self._view_project()
        rot = view[:3, :3]
        half = self.half_extents()
        center = self.center()
        nmat = np.zeros((3, 4), dtype=np.float32)
        nmat[:3, :3] = rot.T.astype(np.float32)  # rows = columns, padded
        tail = np.zeros((2, 4), dtype=np.float32)
        tail[0, :3] = (center - half).astype(np.float32)  # box min
        tail[1, :3] = (2.0 * half).astype(np.float32)  # box size
        parts = [
            np.ascontiguousarray(view.T, dtype=np.float32).reshape(-1),
            np.ascontiguousarray(proj.T, dtype=np.float32).reshape(-1),
            nmat.reshape(-1),
            tail.reshape(-1),
        ]
        return np.concatenate(parts)
