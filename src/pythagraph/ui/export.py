"""Export: PNG (offscreen redraw), SVG (from sampled geometry), CSV, clipboard.

PNG redraws the scene into an offscreen texture at the chosen size (the
canvas clamps to the device limit), reads the pixels back and paints the
tick labels with QPainter over them.  SVG writes the curves as ``path``
elements; general filled regions (mask snapshots) are embedded as a PNG
image, polygon fills as paths.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from PySide6 import QtCore, QtGui, QtWidgets

import numpy as np

from ..render import scene2d
from ..render.view2d import from_axis
from . import strings

if TYPE_CHECKING:
    from ..render.fill2d import RegionSpec
    from .canvas2d import Canvas2D
    from .canvas3d import Canvas3D
    from .controller import Controller
    from .controller3d import Controller3D

MULTIPLIERS = (1, 2, 3, 4)


# -- PNG -----------------------------------------------------------------------


def png_options_dialog(parent: QtWidgets.QWidget) -> tuple[int, bool] | None:
    """Ask the export multiplier and background; ``None`` if canceled."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle(strings.EXPORT_PNG_TITLE)
    layout = QtWidgets.QFormLayout(dialog)
    multiplier = QtWidgets.QComboBox()
    for m in MULTIPLIERS:
        multiplier.addItem(strings.EXPORT_SCALE_FORMAT.format(n=m), m)
    multiplier.setCurrentIndex(1)
    transparent = QtWidgets.QCheckBox(strings.EXPORT_TRANSPARENT)
    layout.addRow(strings.EXPORT_SIZE, multiplier)
    layout.addRow("", transparent)
    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
        | QtWidgets.QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)
    if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return int(multiplier.currentData()), transparent.isChecked()


def export_png(canvas: Canvas2D | Canvas3D, parent: QtWidgets.QWidget) -> None:
    options = png_options_dialog(parent)
    if options is None:
        return
    multiplier, transparent = options
    image = render_png(canvas, multiplier, transparent)
    if image.isNull():
        QtWidgets.QMessageBox.warning(parent, strings.EXPORT_FAILED_TITLE,
                                      strings.EXPORT_FAILED)
        return
    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        parent, strings.EXPORT_PNG_TITLE, "pythagraph.png", "PNG (*.png)"
    )
    if path:
        image.save(path, "PNG")


def render_png(canvas: Canvas2D | Canvas3D, multiplier: int,
               transparent: bool) -> QtGui.QImage:
    ratio = canvas.get_pixel_ratio() * multiplier
    width, height = canvas.get_physical_size()
    return canvas.render_offscreen(width * multiplier, height * multiplier,
                                   ratio, transparent)


def copy_image(canvas: Canvas2D | Canvas3D) -> bool:
    """Copy the current picture (current zoom) to the clipboard."""
    image = render_png(canvas, 1, False)
    if image.isNull():
        return False
    QtWidgets.QApplication.clipboard().setImage(image)
    return True


# -- SVG -----------------------------------------------------------------------


def export_svg(canvas: Canvas2D, controller: Controller, parent: QtWidgets.QWidget) -> None:
    svg = build_svg(canvas, controller)
    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        parent, strings.EXPORT_SVG_TITLE, "pythagraph.svg", "SVG (*.svg)"
    )
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(svg)
    except OSError as error:
        QtWidgets.QMessageBox.warning(parent, strings.EXPORT_FAILED_TITLE,
                                      str(error))


def _px(view: object, points: np.ndarray, ratio: float) -> np.ndarray:
    return np.asarray(view.world_to_px(points), dtype=np.float64) / ratio


def _line_paths(segs: np.ndarray, ratio: float) -> str:
    """Segments in physical px to an SVG path body."""
    out = []
    for a, b in segs / ratio:
        if np.isfinite(a).all() and np.isfinite(b).all():
            out.append(f"M{a[0]:.2f},{a[1]:.2f}L{b[0]:.2f},{b[1]:.2f}")
    return "".join(out)


def _polyline_paths(segs: np.ndarray, groups: np.ndarray, view: object,
                    ratio: float) -> str:
    """World segments with contiguous group runs to ``M…L…`` subpaths."""
    if segs.size == 0:
        return ""
    px = _px(view, segs, ratio)
    new_run = np.r_[True, groups[1:] != groups[:-1]]
    parts: list[str] = []
    starts = np.nonzero(new_run)[0]
    for start in starts:
        end = int(np.nonzero(new_run[start + 1:])[0][0]) + start + 1 if (
            np.any(new_run[start + 1:])
        ) else segs.shape[0]
        pts = np.vstack([px[start:end, 0, :], px[end - 1, 1]])
        good = np.isfinite(pts).all(axis=1)
        if not good.any():
            continue
        # Break the run where a point is not finite.
        idx = np.nonzero(good)[0]
        breaks = np.r_[True, np.diff(idx) != 1]
        piece_start = 0
        for k in np.nonzero(breaks)[0]:
            if k > piece_start:
                piece = idx[piece_start:k]
                parts.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in pts[piece]))
            piece_start = k
        piece = idx[piece_start:]
        if piece.size:
            parts.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in pts[piece]))
    return "".join(parts)


def _color_str(rgb: tuple[float, float, float]) -> str:
    return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb)


def _mask_png(mask: np.ndarray, rgb: tuple[float, float, float],
              opacity: float) -> str:
    """Mask (h, w) uint8 0/255 to a base64 PNG with the region color."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = int(rgb[0] * 255)
    rgba[..., 1] = int(rgb[1] * 255)
    rgba[..., 2] = int(rgb[2] * 255)
    rgba[..., 3] = (np.asarray(mask, dtype=np.float64) / 255.0 * opacity * 255).astype(
        np.uint8
    )
    image = QtGui.QImage(rgba.tobytes(), w, h,
                         QtGui.QImage.Format.Format_RGBA8888).copy()
    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.OpenModeFlag.ReadWrite)
    image.save(buffer, "PNG")
    data = bytes(buffer.data())
    buffer.close()
    return base64.b64encode(data).decode("ascii")


def _region_svg_element(spec: RegionSpec, view: object, ratio: float) -> str:
    color = _color_str(spec.color)
    if spec.tri is not None and spec.tri.size:
        px = _px(view, spec.tri.reshape(-1, 2), ratio)
        tris = px.reshape(-1, 3, 2)
        parts = []
        for tri in tris:
            if not np.isfinite(tri).all():
                continue
            parts.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in tri) + "Z")
        if not parts:
            return ""
        return (f'<path d="{"".join(parts)}" fill="{color}" '
                f'fill-opacity="{spec.opacity:.3f}" stroke="none"/>')
    if spec.mask is not None and spec.snap is not None:
        cx, cy, sx, sy, w_px, h_px = spec.snap
        # The snapshot center and steps are in axis space; go back to world.
        xa0, xa1 = cx - w_px * sx / 2.0, cx + w_px * sx / 2.0
        ya0, ya1 = cy - h_px * sy / 2.0, cy + h_px * sy / 2.0
        world = np.array([
            [from_axis(xa1, view.log_x), from_axis(ya1, view.log_y)],  # top-right
            [from_axis(xa0, view.log_x), from_axis(ya0, view.log_y)],  # bottom-left
        ])
        rect = np.asarray(view.world_to_px(world), dtype=np.float64) / ratio
        p0 = rect[0]
        p1 = rect[1]
        data = _mask_png(spec.mask, spec.color, spec.opacity)
        return (
            f'<image href="data:image/png;base64,{data}" '
            f'x="{min(p0[0], p1[0]):.2f}" y="{min(p0[1], p1[1]):.2f}" '
            f'width="{abs(p0[0] - p1[0]):.2f}" '
            f'height="{abs(p0[1] - p1[1]):.2f}"/>'
        )
    return ""


_ALIGN_H = {0: "start", 1: "middle", 2: "end"}
_ALIGN_V = {0: "hanging", 1: "middle", 2: "text-after-edge"}


def build_svg(canvas: Canvas2D, controller: Controller) -> str:
    view = canvas.view
    ratio = canvas.get_pixel_ratio()
    width = view.width_px / ratio
    height = view.height_px / ratio
    scene = scene2d.build_scene(view, ratio, canvas.options, [])
    colors = canvas.theme_colors()
    body: list[str] = []

    def stroke_lines(segs: np.ndarray, color, width_px: float) -> None:
        d = _line_paths(np.asarray(segs, dtype=np.float64), ratio)
        if d:
            rgb = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in color[:3])
            body.append(
                f'<path d="{d}" stroke="{rgb}" stroke-width="{width_px:.2f}" '
                'fill="none"/>'
            )

    stroke_lines(scene.minor, colors["minor"], 1.0)
    stroke_lines(scene.major, colors["major"], 1.2)
    stroke_lines(scene.axes, colors["axis"], 1.8)

    data = controller.export_data()
    for spec in data["regions"]:
        element = _region_svg_element(spec, view, ratio)
        if element:
            body.append(element)
    for spec in data["curves"]:
        d = _polyline_paths(np.asarray(spec.segs, dtype=np.float64),
                            np.asarray(spec.groups), view, ratio)
        if not d:
            continue
        dash = ""
        if spec.dash_on > 0.0:
            dash = f' stroke-dasharray="{spec.dash_on:.1f},{spec.dash_off:.1f}"'
        body.append(
            f'<path d="{d}" stroke="{_color_str(spec.color)}" '
            f'stroke-width="{spec.width_px * canvas.width_scale:.2f}" fill="none" '
            f'stroke-opacity="{spec.opacity:.3f}" stroke-linecap="round"{dash}/>'
        )
    for spec in data["points"]:
        pts = _px(view, np.asarray(spec.points, dtype=np.float64), ratio)
        keep = np.isfinite(pts).all(axis=1)
        rgb = _color_str(spec.color)
        radius = max(spec.radius_px * canvas.width_scale, 1.0)
        for x, y in pts[keep]:
            body.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{rgb}" '
                f'fill-opacity="{spec.opacity:.3f}"/>'
            )
    font_px = 12.0 * canvas.text_scale
    for label in scene.labels:
        anchor = _ALIGN_H[label.halign]
        baseline = _ALIGN_V[label.valign]
        color = "#%02x%02x%02x" % tuple(
            int(c) for c in colors["tick"].getRgb()[:3]
        )
        body.append(
            f'<text x="{label.x:.2f}" y="{label.y:.2f}" font-size="{font_px:.1f}" '
            f'font-family="sans-serif" fill="{color}" text-anchor="{anchor}" '
            f'dominant-baseline="{baseline}">{escape(label.text)}</text>'
        )
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" '
        f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">'
    )
    return header + "".join(body) + "</svg>\n"


# -- CSV -----------------------------------------------------------------------


def export_csv(controller: Controller, parent: QtWidgets.QWidget,
               base_name: str) -> None:
    targets = controller.export_targets()
    if not targets:
        QtWidgets.QMessageBox.information(parent, strings.EXPORT_CSV_TITLE,
                                          strings.EXPORT_CSV_EMPTY)
        return
    labels = [label for label, _ in targets]
    label, ok = QtWidgets.QInputDialog.getItem(
        parent, strings.EXPORT_CSV_TITLE, strings.EXPORT_CSV_PICK, labels, 0, False
    )
    if not ok:
        return
    target = dict(zip(labels, (t for _, t in targets)))[label]
    text = controller.csv_text(target)
    if not text:
        QtWidgets.QMessageBox.information(parent, strings.EXPORT_CSV_TITLE,
                                          strings.EXPORT_CSV_EMPTY)
        return
    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        parent, strings.EXPORT_CSV_TITLE, base_name + ".csv", "CSV (*.csv)"
    )
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except OSError as error:
        QtWidgets.QMessageBox.warning(parent, strings.EXPORT_FAILED_TITLE, str(error))


# -- STL ------------------------------------------------------------------------

_STL_HEADER = b"binary STL written by pythagraph"


def export_stl(c3d: Controller3D, parent: QtWidgets.QWidget) -> None:
    """Write the current 3D scene as a binary STL, in world coordinates."""
    meshes = c3d.stl_meshes()
    corners: list[np.ndarray] = []
    for verts, idx in meshes:
        if len(idx) == 0 or len(verts) < 3:
            continue
        corners.append(np.asarray(verts, dtype=np.float64)[idx])
    if not corners:
        QtWidgets.QMessageBox.information(parent, strings.EXPORT_STL_TITLE,
                                          strings.STL_EMPTY)
        return
    tris = np.concatenate(corners).astype(np.float32).reshape(-1, 3, 3)
    count = tris.shape[0]

    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        parent, strings.EXPORT_STL_TITLE, "pythagraph.stl", strings.STL_FILTER
    )
    if not path:
        return
    if not path.lower().endswith(".stl"):
        path += ".stl"
    try:
        with open(path, "wb") as handle:
            handle.write(_STL_HEADER.ljust(80, b"\0"))
            handle.write(np.uint32(count).tobytes())
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            normals = np.cross(e1, e2)
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.divide(normals, np.where(lengths > 0, lengths, 1.0))
            record = np.zeros(count, dtype=[("normal", "<f4", 3),
                                             ("verts", "<f4", 9),
                                             ("attr", "<u2")])
            record["normal"] = normals.astype(np.float32)
            record["verts"] = tris.reshape(count, 9)
            handle.write(record.tobytes())
    except OSError as error:
        QtWidgets.QMessageBox.warning(parent, strings.EXPORT_FAILED_TITLE, str(error))
