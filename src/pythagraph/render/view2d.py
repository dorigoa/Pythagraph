"""Camera of the 2D plane: center plus units-per-pixel, in float64.

All sizes are *physical* pixels: logical coordinates must be multiplied by
the pixel ratio before being handed to this class. No GPU here.
"""

from __future__ import annotations

import numpy as np

# The zoom limits are these multiples of the initial units-per-pixel.
MIN_SCALE_FACTOR = 1e-13
MAX_SCALE_FACTOR = 1e13


class View2D:
    """Viewport of the cartesian plane.

    ``sx`` and ``sy`` are world units per physical pixel; ``cx``, ``cy`` is
    the world point at the center of the canvas.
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

    # -- conversions --------------------------------------------------------

    def world_to_px(self, points: np.ndarray) -> np.ndarray:
        """World points (n, 2) or (2,) to physical pixel coordinates."""
        arr = np.asarray(points, dtype=np.float64)
        x = (arr[..., 0] - self.cx) / self.sx + self.width_px / 2.0
        y = (self.cy - arr[..., 1]) / self.sy + self.height_px / 2.0
        return np.stack([x, y], axis=-1)

    def px_to_world(self, points: np.ndarray) -> np.ndarray:
        """Physical pixel coordinates (n, 2) or (2,) to world coordinates."""
        arr = np.asarray(points, dtype=np.float64)
        wx = (arr[..., 0] - self.width_px / 2.0) * self.sx + self.cx
        wy = self.cy - (arr[..., 1] - self.height_px / 2.0) * self.sy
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
        self.cx -= dx_px * self.sx
        self.cy += dy_px * self.sy

    def zoom_at(self, px: float, py: float, factor: float, axis: str = "both") -> None:
        """Scale by ``factor``, keeping the world point under (px, py) fixed.

        ``axis`` selects the axes affected: ``"both"``, ``"x"`` or ``"y"``.
        """
        if axis not in ("both", "x", "y"):
            raise ValueError(f"bad axis {axis!r}")
        if axis in ("both", "x"):
            wx = self.cx + (px - self.width_px / 2.0) * self.sx
            self.sx = self._clamp_scale(self.sx * factor, self._sx0)
            self.cx = wx - (px - self.width_px / 2.0) * self.sx
        if axis in ("both", "y"):
            wy = self.cy - (py - self.height_px / 2.0) * self.sy
            self.sy = self._clamp_scale(self.sy * factor, self._sy0)
            self.cy = wy + (py - self.height_px / 2.0) * self.sy

    def resize(self, width_px: int, height_px: int) -> None:
        """New canvas size in physical pixels; center and scale are kept."""
        self.width_px = max(int(width_px), 1)
        self.height_px = max(int(height_px), 1)

    def reset(self) -> None:
        """Back to the initial view: origin at the center, initial scale."""
        self.cx = 0.0
        self.cy = 0.0
        self.sx = self._sx0
        self.sy = self._sy0

    @staticmethod
    def _clamp_scale(scale: float, initial: float) -> float:
        return float(np.clip(scale, initial * MIN_SCALE_FACTOR, initial * MAX_SCALE_FACTOR))
