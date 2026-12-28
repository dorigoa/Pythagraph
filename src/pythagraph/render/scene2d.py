"""Grid, axes and labels of the 2D plane, as plain NumPy data.

No Qt: the caller turns the returned label list into painted text and the
segment arrays into GPU line batches.  Segments are in *physical* pixels,
labels in *logical* pixels (divide physical by the pixel ratio).

The scene knows the phase-8 display options: hidden layers, manual grid
steps (plain or multiples of pi), logarithmic axes (ticks at powers of
ten), a polar grid, axis arrows and axis labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import grid2d

# Label kinds; the UI maps each to a color.
KIND_TICK = "tick"
KIND_ORIGIN = "origin"
KIND_POINT = "point"
KIND_TRACE = "trace"
KIND_AXIS = "axis"

# Alignments, same codes the label overlay understands.
LEFT, CENTER, RIGHT = 0, 1, 2
TOP, MIDDLE, BOTTOM = 0, 1, 2


@dataclass
class SceneOptions:
    show_grid: bool = True
    show_numbers: bool = True
    show_axes: bool = True
    show_arrows: bool = False
    polar: bool = False
    polar_deg: bool = False
    manual_step_x: float | None = None
    manual_step_y: float | None = None
    pi_x: bool = False
    pi_y: bool = False
    x_label: str = ""
    y_label: str = ""


@dataclass
class Label:
    x: float
    y: float
    text: str
    halign: int
    valign: int
    kind: str = KIND_TICK


@dataclass
class Scene:
    minor: np.ndarray  # (n, 2, 2) float32 physical px
    major: np.ndarray
    axes: np.ndarray
    labels: list[Label] = field(default_factory=list)


_PX_PER_ARROW = 12.0


def build_scene(
    view: object,
    ratio: float,
    opts: SceneOptions,
    extra_labels: list[Label] | None = None,
) -> Scene:
    """Segments and labels for ``view`` at pixel ratio ``ratio``.

    ``extra_labels`` (point labels, trace coordinates) are appended with
    their logical-pixel coordinates already computed by the caller.
    """
    w_px, h_px = int(view.width_px), int(view.height_px)
    w_lw, h_lw = w_px / ratio, h_px / ratio
    xmin, ymin, xmax, ymax = view.bounds()
    major_x = major_y = np.zeros(0, dtype=np.float64)
    step_x = step_y = 1.0

    if opts.polar and not view.log_x and not view.log_y:
        polar = _polar_segments(view, ratio, opts)
        minor = np.zeros((0, 2, 2), dtype=np.float32)
        major = polar
        labels: list[Label] = []
        if opts.show_numbers:
            labels.extend(_polar_labels(view, ratio, opts))
    else:
        step_x = _grid_step(view.sx, ratio, opts.manual_step_x)
        step_y = _grid_step(view.sy, ratio, opts.manual_step_y)
        if view.log_x:
            major_x = grid2d.log_major(max(xmin, 1e-300), max(xmax, 1e-300))
            minor_x = grid2d.log_minor(max(xmin, 1e-300), max(xmax, 1e-300))
        else:
            major_x = grid2d.tick_values(xmin, xmax, step_x)
            minor_x = _minor_ticks(xmin, xmax, step_x, opts.manual_step_x)
        if view.log_y:
            major_y = grid2d.log_major(max(ymin, 1e-300), max(ymax, 1e-300))
            minor_y = grid2d.log_minor(max(ymin, 1e-300), max(ymax, 1e-300))
        else:
            major_y = grid2d.tick_values(ymin, ymax, step_y)
            minor_y = _minor_ticks(ymin, ymax, step_y, opts.manual_step_y)
        if opts.show_grid:
            minor = np.concatenate(
                [_vertical(view, minor_x, h_px), _horizontal(view, minor_y, w_px)],
                axis=0,
            )
            major = np.concatenate(
                [_vertical(view, major_x, h_px), _horizontal(view, major_y, w_px)],
                axis=0,
            )
        else:
            minor = np.zeros((0, 2, 2), dtype=np.float32)
            major = np.zeros((0, 2, 2), dtype=np.float32)
        labels = _tick_labels(view, ratio, opts, major_x, major_y, step_x, step_y) \
            if opts.show_numbers else []

    if opts.show_axes:
        axes = _axis_segments(view, (xmin, xmax, ymin, ymax), w_px, h_px)
        if opts.show_arrows:
            axes = _append_arrows(view, axes, (xmin, xmax, ymin, ymax), w_px, h_px, ratio)
    else:
        axes = np.zeros((0, 2, 2), dtype=np.float32)
        labels = []

    if opts.show_numbers and opts.show_axes:
        labels.extend(_axis_text_labels(view, ratio, opts, w_lw, h_lw))

    labels.extend(extra_labels or [])
    return Scene(minor=minor, major=major, axes=axes, labels=labels)


# -- grid ----------------------------------------------------------------------


def _grid_step(units_per_px: float, ratio: float, manual: float | None) -> float:
    if manual is not None and math.isfinite(manual) and manual > 0.0:
        return float(manual)
    return grid2d.nice_step(units_per_px * ratio)


def _minor_ticks(
    lo: float, hi: float, step: float, manual: float | None
) -> np.ndarray:
    """Subdivision lines that do not coincide with majors; none on manual
    steps that are not 1, 2 or 5 times a power of ten."""
    if manual is not None and grid2d.minor_divisions(step) == 5 and not _is_nice(step):
        return np.zeros(0, dtype=np.float64)
    divisions = grid2d.minor_divisions(step)
    minor_step = step / divisions
    values = grid2d.tick_values(lo, hi, minor_step)
    if values.size:
        k = np.rint(values / minor_step).astype(np.int64)
        values = values[k % divisions != 0]
    return values


def _is_nice(step: float) -> bool:
    mantissa = step / 10.0 ** math.floor(math.log10(step)) if step > 0 else 0.0
    return any(abs(mantissa - m) < 1e-6 for m in (1.0, 2.0, 5.0))


def _vertical(view: object, values: np.ndarray, h_px: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros((0, 2, 2), dtype=np.float32)
    px = view.world_to_px(np.column_stack([values, np.zeros_like(values)]))[:, 0]
    return np.stack(
        [np.column_stack([px, np.zeros_like(px)]),
         np.column_stack([px, np.full_like(px, float(h_px))])],
        axis=1,
    ).astype(np.float32)


def _horizontal(view: object, values: np.ndarray, w_px: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros((0, 2, 2), dtype=np.float32)
    py = view.world_to_px(np.column_stack([np.zeros_like(values), values]))[:, 1]
    return np.stack(
        [np.column_stack([np.zeros_like(py), py]),
         np.column_stack([np.full_like(py, float(w_px)), py])],
        axis=1,
    ).astype(np.float32)


def _axis_segments(
    view: object,
    bounds: tuple[float, float, float, float],
    w_px: int,
    h_px: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    segs: list[list[list[float]]] = []
    if ymin <= 0.0 <= ymax and not view.log_y:
        py = float(view.world_to_px(np.array([0.0, 0.0]))[1])
        segs.append([[0.0, py], [float(w_px), py]])
    if xmin <= 0.0 <= xmax and not view.log_x:
        px = float(view.world_to_px(np.array([0.0, 0.0]))[0])
        segs.append([[px, 0.0], [px, float(h_px)]])
    return np.array(segs, dtype=np.float32).reshape(-1, 2, 2)


def _append_arrows(
    view: object,
    axes: np.ndarray,
    bounds: tuple[float, float, float, float],
    w_px: int,
    h_px: int,
    ratio: float,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    a = _PX_PER_ARROW * ratio
    extra: list[list[list[float]]] = []
    origin_px = view.world_to_px(np.array([0.0, 0.0]))
    if ymin <= 0.0 <= ymax and not view.log_y:
        py = float(origin_px[1])
        extra.append([[float(w_px) - a, py - a / 2.0], [float(w_px), py]])
        extra.append([[float(w_px) - a, py + a / 2.0], [float(w_px), py]])
    if xmin <= 0.0 <= xmax and not view.log_x:
        px = float(origin_px[0])
        extra.append([[px - a / 2.0, a], [px, 0.0]])
        extra.append([[px + a / 2.0, a], [px, 0.0]])
    if not extra:
        return axes
    return np.concatenate([axes, np.array(extra, dtype=np.float32)], axis=0)


# -- labels ---------------------------------------------------------------------


def _tick_label(view: object, value: float, log: bool, pi: bool, step: float) -> str:
    if log:
        return grid2d.log_label(float(value))
    if pi:
        return grid2d.pi_label(float(value))
    return grid2d.format_number(float(value), step)


def _tick_labels(
    view: object,
    ratio: float,
    opts: SceneOptions,
    major_x: np.ndarray,
    major_y: np.ndarray,
    step_x: float,
    step_y: float,
) -> list[Label]:
    labels: list[Label] = []
    w_lw, h_lw = view.width_px / ratio, view.height_px / ratio
    axis = view.world_to_px(np.array([0.0, 0.0]))
    axis_x_lw = float(axis[0]) / ratio  # vertical axis, logical x
    axis_y_lw = float(axis[1]) / ratio  # horizontal axis, logical y
    pad = 12.0 + 3.0

    if axis_y_lw >= h_lw - 2.0:
        line_y, valign = h_lw - 2.0, BOTTOM
    else:
        line_y, valign = max(axis_y_lw, 2.0) + 3.0, TOP
    for value in major_x:
        if value == 0.0:
            continue
        x = float(view.world_to_px(np.array([float(value), 0.0]))[0]) / ratio
        labels.append(
            Label(x, line_y, _tick_label(view, value, view.log_x, opts.pi_x, step_x),
                  CENTER, valign)
        )

    if axis_x_lw <= 2.0:
        line_x, halign = 4.0, LEFT
    elif axis_x_lw >= w_lw - 2.0:
        line_x, halign = w_lw - 4.0, RIGHT
    else:
        line_x, halign = axis_x_lw - 5.0, RIGHT
    for value in major_y:
        if value == 0.0:
            continue
        y = float(view.world_to_px(np.array([0.0, float(value)]))[1]) / ratio
        labels.append(
            Label(line_x, y, _tick_label(view, value, view.log_y, opts.pi_y, step_y),
                  halign, MIDDLE)
        )

    if (
        not view.log_x and not view.log_y
        and 0.0 <= axis_x_lw <= w_lw and 2.0 <= axis_y_lw <= h_lw - 2.0
    ):
        labels.append(
            Label(axis_x_lw - 4.0, min(axis_y_lw + 3.0, h_lw - pad), "0", RIGHT, TOP,
                  KIND_ORIGIN)
        )
    return labels


def _axis_text_labels(
    view: object, ratio: float, opts: SceneOptions, w_lw: float, h_lw: float
) -> list[Label]:
    labels: list[Label] = []
    axis = view.world_to_px(np.array([0.0, 0.0]))
    axis_x_lw, axis_y_lw = float(axis[0]) / ratio, float(axis[1]) / ratio
    if opts.x_label.strip() and 2.0 <= axis_y_lw <= h_lw - 2.0:
        labels.append(Label(w_lw - 6.0, axis_y_lw - 6.0,
                            opts.x_label.strip(), RIGHT, BOTTOM, KIND_AXIS))
    if opts.y_label.strip() and 2.0 <= axis_x_lw <= w_lw - 2.0:
        labels.append(Label(axis_x_lw + 8.0, 6.0, opts.y_label.strip(), LEFT, TOP,
                            KIND_AXIS))
    return labels


# -- polar -----------------------------------------------------------------------

_POLAR_SEGMENTS_PER_CIRCLE = 96
_RAY_STEP_DEG = 30.0


def _polar_segments(view: object, ratio: float, opts: SceneOptions) -> np.ndarray:
    """Circles at the nice-step radii and rays every 15 degrees."""
    xmin, ymin, xmax, ymax = view.bounds()
    reach = math.hypot(max(abs(xmin), abs(xmax)), max(abs(ymin), abs(ymax)))
    r_step = grid2d.nice_step(view.sx * ratio)
    radii = grid2d.tick_values(0.0, reach, r_step)
    parts: list[np.ndarray] = []
    thetas = np.linspace(0.0, 2.0 * math.pi, _POLAR_SEGMENTS_PER_CIRCLE,
                         endpoint=True, dtype=np.float64)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    for radius in radii:
        if radius <= 0.0:
            continue
        pts = np.column_stack([radius * cos_t, radius * sin_t])
        px = view.world_to_px(pts)
        segs = np.stack([px[:-1], px[1:]], axis=1)
        parts.append(segs.astype(np.float32))
    ray_r = reach * 1.5 + 1.0
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        tip = view.world_to_px(np.array([ray_r * math.cos(rad), ray_r * math.sin(rad)]))
        origin = view.world_to_px(np.array([0.0, 0.0]))
        parts.append(np.array([[origin, tip]], dtype=np.float32))
    if not parts:
        return np.zeros((0, 2, 2), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def _polar_labels(view: object, ratio: float, opts: SceneOptions) -> list[Label]:
    labels: list[Label] = []
    center = view.world_to_px(np.array([0.0, 0.0]))
    xmin, ymin, xmax, ymax = view.bounds()
    reach = math.hypot(max(abs(xmin), abs(xmax)), max(abs(ymin), abs(ymax)))
    r_step = grid2d.nice_step(view.sx * ratio)
    for radius in grid2d.tick_values(0.0, reach, r_step):
        if radius <= 0.0:
            continue
        px = view.world_to_px(np.array([radius, 0.0]))
        labels.append(
            Label(float(px[0]) / ratio + 3.0, float(px[1]) / ratio - 3.0,
                  grid2d.format_number(float(radius), r_step), LEFT, BOTTOM)
        )
    label_r = 0.42 * math.hypot(view.width_px, view.height_px) / ratio
    step = _RAY_STEP_DEG
    for deg in range(int(step), 360, int(step)):
        rad = math.radians(deg)
        px = view.world_to_px(np.array([0.0, 0.0]))
        px = np.array(
            [px[0] + label_r * math.cos(rad) * ratio,
             px[1] - label_r * math.sin(rad) * ratio]
        )
        if opts.polar_deg:
            text = f"{deg}°"
        else:
            text = grid2d.pi_label(math.radians(deg))
        labels.append(Label(float(px[0]) / ratio, float(px[1]) / ratio, text,
                            CENTER, MIDDLE))
    return labels
