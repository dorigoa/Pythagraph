"""Camera of the 2D plane: center plus units-per-pixel, in float64.

All sizes are *physical* pixels: logical coordinates must be multiplied by
the pixel ratio before being handed to this class. No GPU here.

A logarithmic axis stores positions in ``log10`` space: ``sx`` then counts
*decades per pixel* and every conversion goes through the axis transform,
so panning, zooming and sampling stay uniform in pixels.
"""

from __future__ import annotations

import numpy as np

# The zoom limits are these multiples of the initial units-per-pixel.
MIN_SCALE_FACTOR = 1e-13
MAX_SCALE_FACTOR = 1e13

# Smallest positive world value on a log axis (keeps log10 finite).
LOG_FLOOR = 1e-280


def to_axis(value: np.ndarray | float, log: bool) -> np.ndarray | float:
    """World to axis coordinate (``log10`` of positive values)."""
    if not log:
        return value
    arr = np.asarray(value, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = np.log10(np.where(arr > 0.0, arr, LOG_FLOOR))
    return np.where(np.isfinite(out), out, np.log10(LOG_FLOOR)) if arr.ndim else float(out)


def from_axis(value: np.ndarray | float, log: bool) -> np.ndarray | float:
    """Axis to world coordinate (inverse of :func:`to_axis`)."""
    if not log:
        return value
    arr = np.asarray(value, dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.power(10.0, arr)


class View2D:
    """Viewport of the cartesian plane.

    ``sx`` and ``sy`` are world units per physical pixel (decades per pixel
    on a log axis); ``cx``, ``cy`` is the world point at the center.
    """

    def __init__(
        self,
        width_px: int,
        height_px: int,
        units_per_px: float = 0.02,
        cx: float = 0.0,
        cy: float = 0.0,
    ) -> None:
        self.width_px = max(int(width_px), 1)
        self.height_px = max(int(height_px), 1)
        self._sx0 = float(units_per_px)
        self._sy0 = float(units_per_px)
        self.sx = float(units_per_px)
        self.sy = float(units_per_px)
        self.cx = float(cx)
        self.cy = float(cy)
        self.log_x = False
        self.log_y = False

    # -- axis helpers ---------------------------------------------------------

    def set_log(self, log_x: bool, log_y: bool) -> None:
        """Switch axes to linear/log; an unusable center becomes 1 (log)."""
        if log_x and self.cx <= 0.0:
            self.cx = 1.0
        if log_y and self.cy <= 0.0:
            self.cy = 1.0
        self.log_x = bool(log_x)
        self.log_y = bool(log_y)

    def axis_cx(self) -> float:
        """Center of the x axis in axis coordinates."""
        return float(to_axis(self.cx, self.log_x))

    def axis_cy(self) -> float:
        """Center of the y axis in axis coordinates."""
        return float(to_axis(self.cy, self.log_y))

    def clone_size(self, width_px: int, height_px: int) -> View2D:
        """A view with the same center/scale/axes but a different size."""
        other = View2D(width_px, height_px)
        other._sx0, other._sy0 = self._sx0, self._sy0
        other.sx, other.sy = self.sx, self.sy
        other.cx, other.cy = self.cx, self.cy
        other.log_x, other.log_y = self.log_x, self.log_y
        return other

    # -- conversions --------------------------------------------------------

    def world_to_px(self, points: np.ndarray) -> np.ndarray:
        """World points (n, 2) or (2,) to physical pixel coordinates."""
        arr = np.asarray(points, dtype=np.float64)
        x = (to_axis(arr[..., 0], self.log_x) - self.axis_cx()) / self.sx \
            + self.width_px / 2.0
        y = (self.axis_cy() - to_axis(arr[..., 1], self.log_y)) / self.sy \
            + self.height_px / 2.0
        return np.stack([x, y], axis=-1)

    def px_to_world(self, points: np.ndarray) -> np.ndarray:
        """Physical pixel coordinates (n, 2) or (2,) to world coordinates."""
        arr = np.asarray(points, dtype=np.float64)
        wx = from_axis(
            (arr[..., 0] - self.width_px / 2.0) * self.sx + self.axis_cx(), self.log_x
        )
        wy = from_axis(
            self.axis_cy() - (arr[..., 1] - self.height_px / 2.0) * self.sy, self.log_y
        )
        return np.stack([wx, wy], axis=-1)

    def bounds(self) -> tuple[float, float, float, float]:
        """Visible world rectangle ``(xmin, ymin, xmax, ymax)``."""
        w, h = self.width_px, self.height_px
        xmin, ymin = self.px_to_world((0.0, float(h)))
        xmax, ymax = self.px_to_world((float(w), 0.0))
        return xmin, ymin, xmax, ymax

    # -- camera moves -------------------------------------------------------

    def pan(self, dx_px: float, dy_px: float) -> None:
        """Move the view by a drag of ``dx_px``, ``dy_px`` physical pixels."""
        ax = self.axis_cx() - dx_px * self.sx
        ay = self.axis_cy() + dy_px * self.sy
        self.cx = float(from_axis(ax, self.log_x))
        self.cy = float(from_axis(ay, self.log_y))

    def zoom_at(self, px: float, py: float, factor: float, axis: str = "both") -> None:
        """Scale by ``factor``, keeping the world point under (px, py) fixed.

        ``axis`` selects the axes affected: ``"both"``, ``"x"`` or ``"y"``.
        """
        if axis not in ("both", "x", "y"):
            raise ValueError(f"bad axis {axis!r}")
        if axis in ("both", "x"):
            ax = self.axis_cx() + (px - self.width_px / 2.0) * self.sx
            self.sx = self._clamp_scale(self.sx * factor, self._sx0)
            self.cx = float(from_axis(ax - (px - self.width_px / 2.0) * self.sx, self.log_x))
        if axis in ("both", "y"):
            ay = self.axis_cy() - (py - self.height_px / 2.0) * self.sy
            self.sy = self._clamp_scale(self.sy * factor, self._sy0)
            self.cy = float(from_axis(ay + (py - self.height_px / 2.0) * self.sy, self.log_y))

    def force_same_scale(self) -> None:
        """Make both axes use ``sx`` (meaningful only for same-type axes)."""
        if self.log_x == self.log_y:
            self.sy = self.sx

    def resize(self, width_px: int, height_px: int) -> None:
        """New canvas size in physical pixels; center and scale are kept."""
        self.width_px = max(int(width_px), 1)
        self.height_px = max(int(height_px), 1)

    def reset(self) -> None:
        """Back to the initial view: origin at the center, initial scale."""
        self.cx = 1.0 if self.log_x else 0.0
        self.cy = 1.0 if self.log_y else 0.0
        self.sx = self._sx0
        self.sy = self._sy0

    def set_window(self, xmin: float, xmax: float, ymin: float, ymax: float) -> None:
        """Center and scale so the given world rectangle fills the canvas."""
        if not (np.isfinite([xmin, xmax, ymin, ymax]).all() and xmax > xmin and ymax > ymin):
            return
        if self.log_x and not (xmin > 0.0 and xmax > 0.0):
            return
        if self.log_y and not (ymin > 0.0 and ymax > 0.0):
            return
        self.cx = 0.5 * (xmin + xmax)
        self.cy = 0.5 * (ymin + ymax)
        if self.log_x:
            self.sx = float(
                (to_axis(xmax, True) - to_axis(xmin, True)) / self.width_px
            )
        else:
            self.sx = (xmax - xmin) / self.width_px
        if self.log_y:
            self.sy = float(
                (to_axis(ymax, True) - to_axis(ymin, True)) / self.height_px
            )
        else:
            self.sy = (ymax - ymin) / self.height_px

    @staticmethod
    def _clamp_scale(scale: float, initial: float) -> float:
        return float(np.clip(scale, initial * MIN_SCALE_FACTOR, initial * MAX_SCALE_FACTOR))
