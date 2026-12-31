"""Box, axes, plane grid and tick labels of the 3D scene: plain NumPy.

No Qt and no GPU: :func:`build_box3d` returns segment arrays in cube
coordinates (``[-1, 1]``^3, float32) plus a list of tick labels already
projected to logical pixels, which the canvas paints with its overlay.
Everything is recomputed from the camera each frame: the arrays are small.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import grid2d
from .view3d import View3D

# Alignments, the same codes the label overlay uses.
LEFT, CENTER, RIGHT = 0, 1, 2
TOP, MIDDLE, BOTTOM = 0, 1, 2

# At least this many logical pixels between two box ticks.
_TICK_MIN_PX = 70.0

# Tick length and arrow size, in cube units.
_TICK_LEN = 0.04
_ARROW_BACK = 0.05
_ARROW_SIDE = 0.022

# Axis letters near the positive arrow tips: physical-pixel offset from
# the tip.  X and Y sit further out because the tick numbers of the near
# edges run close to their arrowheads.
_AXIS_TEXT = ("X", "Y", "Z")
_AXIS_LABEL_PX = (24.0, 24.0, 14.0)

_CORNERS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
    dtype=np.float32,
)


@dataclass
class Label:
    x: float  # logical pixels
    y: float
    text: str
    halign: int
    valign: int


@dataclass
class Scene3D:
    edges: np.ndarray  # (n, 2, 3) float32 cube coordinates
    axes: np.ndarray
    grid: np.ndarray
    ticks: np.ndarray
    labels: list[Label] = field(default_factory=list)


def build_box3d(
    view: View3D, ratio: float, show_grid: bool = True, show_numbers: bool = True
) -> Scene3D:
    """Segments and labels for the current camera ``view``."""
    edges = _box_edges()
    axes = _axis_segments(view)
    grid = _plane_grid(view, ratio) if show_grid else np.zeros((0, 2, 3), np.float32)
    ticks, labels = (np.zeros((0, 2, 3), np.float32), [])
    if show_numbers:
        ticks, labels = _front_ticks(view, ratio)
        labels.extend(_axis_labels(view, ratio))
    return Scene3D(edges=edges, axes=axes, grid=grid, ticks=ticks, labels=labels)


def _to_box(view: View3D, point: np.ndarray | list[float]) -> list[float]:
    return [float(v) for v in view.world_to_box(np.asarray(point, dtype=np.float64))]


# -- box and axes ---------------------------------------------------------------


def _box_edges() -> np.ndarray:
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    a = _CORNERS[[p[0] for p in pairs]]
    b = _CORNERS[[p[1] for p in pairs]]
    return np.stack([a, b], axis=1)


def _axis_segments(view: View3D) -> np.ndarray:
    """Axis lines clipped to the box, with an arrow at the positive end.

    An axis is drawn only when it passes through the box.  The arrowhead
    is built from vectors orthogonal to the axis that keep a screen-space
    spread for the current camera, so it never collapses to a point.
    """
    right, up, _dir = view.camera_basis()
    lo = np.array([view.xmin, view.ymin, view.zmin], dtype=np.float64)
    hi = np.array([view.xmax, view.ymax, view.zmax], dtype=np.float64)
    span = float(np.max(hi - lo))
    segs: list[list[list[float]]] = []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        if not (lo[others[0]] <= 0.0 <= hi[others[0]]
                and lo[others[1]] <= 0.0 <= hi[others[1]]):
            continue
        a = np.zeros(3)
        a[axis] = lo[axis]
        b = np.zeros(3)
        b[axis] = hi[axis]
        dirv = np.zeros(3)
        dirv[axis] = 1.0
        segs.append([_to_box(view, a), _to_box(view, b)])
        r, u = _perp_frame(dirv, right, up)
        tip_box = _to_box(view, b)
        for side in (r, -r, u, -u):
            back = b - dirv * (_ARROW_BACK * span) + side * (_ARROW_SIDE * span)
            segs.append([tip_box, _to_box(view, back)])
    if not segs:
        return np.zeros((0, 2, 3), np.float32)
    return np.asarray(segs, dtype=np.float32)


def _perp_frame(
    dirv: np.ndarray, right: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to the axis, spread on the screen."""
    for base in (up, right):
        r = base - dirv * float(np.dot(base, dirv))
        n = float(np.linalg.norm(r))
        if n > 1e-3:
            r = r / n
            u = np.cross(dirv, r)
            return r, u / max(float(np.linalg.norm(u)), 1e-300)
    alt = np.array([1.0, 0.0, 0.0]) if abs(dirv[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    r = np.cross(dirv, alt)
    return r, np.cross(dirv, r)


# -- z = 0 plane grid -------------------------------------------------------------


def _plane_grid(view: View3D, ratio: float) -> np.ndarray:
    """Grid lines on ``z = 0``, at world-step spacing, inside the box."""
    if not (view.zmin <= 0.0 <= view.zmax):
        return np.zeros((0, 2, 3), np.float32)
    step_x, step_y = _plane_steps(view, ratio)
    segs: list[list[list[float]]] = []
    for y in grid2d.tick_values(view.ymin, view.ymax, step_y):
        segs.append([_to_box(view, [view.xmin, y, 0.0]),
                     _to_box(view, [view.xmax, y, 0.0])])
    for x in grid2d.tick_values(view.xmin, view.xmax, step_x):
        segs.append([_to_box(view, [x, view.ymin, 0.0]),
                     _to_box(view, [x, view.ymax, 0.0])])
    if not segs:
        return np.zeros((0, 2, 3), np.float32)
    return np.asarray(segs, dtype=np.float32)


def plane_steps(view: View3D, ratio: float) -> tuple[float, float]:
    """World (x, y) grid spacing: public alias used by the mesh-line step."""
    return _plane_steps(view, ratio)


def _plane_steps(view: View3D, ratio: float) -> tuple[float, float]:
    """World steps whose spacing stays above ``_TICK_MIN_PX`` pixels."""
    upp = view.units_per_px() / max(ratio, 1e-6)  # normalized units per logical px
    step_x = grid2d.nice_step(upp * 0.5 * (view.xmax - view.xmin), _TICK_MIN_PX)
    step_y = grid2d.nice_step(upp * 0.5 * (view.ymax - view.ymin), _TICK_MIN_PX)
    return step_x, step_y


# -- front-edge ticks -------------------------------------------------------------


def _grid_z(center: np.ndarray, half: np.ndarray, view: View3D) -> float:
    """Cube height of the world plane ``z = 0`` (the grid plane), or ``-1``
    when that plane is outside the box."""
    if view.zmin <= 0.0 <= view.zmax:
        return (0.0 - center[2]) / half[2]
    return -1.0


def _front_ticks(view: View3D, ratio: float) -> tuple[np.ndarray, list[Label]]:
    """Ticks and numbers on the two box edges nearest to the camera.

    They sit at the height where the ``z = 0`` grid plane meets those
    edges, so each number lands exactly on its grid line at any camera
    angle (on the bottom edges when the plane is outside the box).  The
    corner closest to the eye joins one edge running along ``x`` (marked
    with ``x`` values) and one running along ``y``.
    """
    cx, cy = _nearest_bottom_corner(view)
    step_x, step_y = _plane_steps(view, ratio)
    center = view.center()
    half = view.half_extents()
    zc = _grid_z(center, half, view)
    segs: list[list[list[float]]] = []
    labels: list[Label] = []
    for value in grid2d.tick_values(view.xmin, view.xmax, step_x):
        t = (value - center[0]) / half[0]
        a = [t, cy, zc]
        segs.append([a, [t, cy, zc - _TICK_LEN]])
        labels.append(_tick_label(view, ratio, a, grid2d.format_number(value, step_x)))
    for value in grid2d.tick_values(view.ymin, view.ymax, step_y):
        t = (value - center[1]) / half[1]
        a = [cx, t, zc]
        segs.append([a, [cx, t, zc - _TICK_LEN]])
        labels.append(_tick_label(view, ratio, a, grid2d.format_number(value, step_y)))
    if not segs:
        return np.zeros((0, 2, 3), np.float32), []
    return np.asarray(segs, dtype=np.float32), labels


def _nearest_bottom_corner(view: View3D) -> tuple[float, float]:
    """Cube corner ``(±1, ±1)`` of the bottom face nearest to the eye."""
    _right, _up, direction = view.camera_basis()
    eye = direction * view.distance
    best, best_d = (1.0, 1.0), math.inf
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            p = np.array([sx, sy, -1.0], dtype=np.float64)
            d = float(np.dot(eye - p, eye - p))
            if d < best_d:
                best, best_d = (sx, sy), d
    return best


def _axis_labels(view: View3D, ratio: float) -> list[Label]:
    """``X``/``Y``/``Z`` letters just outside the positive arrow tips.

    Same deterministic rule as the tick labels: the letter sits a fixed
    physical distance away from the projected box centre, through the
    projected tip, so it stays rigid with the axis while orbiting (an
    axis whose line is not drawn gets no letter)."""
    labels: list[Label] = []
    lo = np.array([view.xmin, view.ymin, view.zmin], dtype=np.float64)
    hi = np.array([view.xmax, view.ymax, view.zmax], dtype=np.float64)
    center_px, _vis = view.project_box(np.zeros((1, 3)))
    for axis, text in enumerate(_AXIS_TEXT):
        others = [k for k in range(3) if k != axis]
        if not (lo[others[0]] <= 0.0 <= hi[others[0]]
                and lo[others[1]] <= 0.0 <= hi[others[1]]):
            continue
        tip = np.zeros(3)
        tip[axis] = hi[axis]
        px, visible = view.project_box(np.asarray([_to_box(view, tip)],
                                                  dtype=np.float64))
        if not visible[0]:
            continue
        d = px[0] - center_px[0]
        norm = float(np.linalg.norm(d))
        off = _AXIS_LABEL_PX[axis]
        n = d / norm * off if norm > 1e-9 else np.array([0.0, -off])
        labels.append(Label(float(px[0, 0] + n[0]) / ratio,
                            float(px[0, 1] + n[1]) / ratio, text, CENTER, MIDDLE))
    return labels


def _tick_label(view: View3D, ratio: float, box_point: list[float], text: str) -> Label:
    """Label beside ``box_point``, pushed 8 physical px away from the
    projection of the box center (outside the box silhouette).

    The direction comes from the box center, not from the edge middle:
    a tick near the middle of its edge makes that reference degenerate,
    and any perpendicular-to-the-edge rule flips sign there (the dot
    product with a perpendicular is zero, so rounding noise decides and
    the numbers jitter while orbiting)."""
    px, visible = view.project_box(np.asarray([box_point], dtype=np.float64))
    center_px, _vis = view.project_box(np.zeros((1, 3)))
    if not visible[0]:
        return Label(-1e6, -1e6, text, CENTER, MIDDLE)
    p = px[0]
    d = p - center_px[0]
    norm = float(np.linalg.norm(d))
    n = d / norm * 8.0 if norm > 1e-9 else np.array([0.0, 8.0])
    return Label(float(p[0] + n[0]) / ratio, float(p[1] + n[1]) / ratio,
                 text, CENTER, MIDDLE)
