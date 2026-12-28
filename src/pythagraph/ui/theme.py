"""Light / dark / system theme: Qt palette plus curve-color adaptation.

The theme is stored in ``QSettings`` (it belongs to the window, not to the
document).  Curve colors are only *shown* lightened on a dark background:
the document keeps the original hex values.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

LIGHT = "light"
DARK = "dark"
SYSTEM = "system"
MODES = (SYSTEM, LIGHT, DARK)

_DARK_WINDOW = QtGui.QColor(43, 43, 48)
_DARK_BASE = QtGui.QColor(30, 30, 34)
_DARK_TEXT = QtGui.QColor(232, 232, 236)
_DARK_DISABLED = QtGui.QColor(130, 130, 138)
_LIGHT_WINDOW = QtGui.QColor(240, 240, 242)
_LIGHT_BASE = QtCore.Qt.GlobalColor.white
_LIGHT_TEXT = QtCore.Qt.GlobalColor.black

# How much curve colors move toward white when shown on dark.
LIGHTEN = 0.22


def system_is_dark(app: QtWidgets.QApplication) -> bool:
    """Whether the operating system currently asks for a dark theme."""
    hints = app.styleHints()
    scheme_fn = getattr(hints, "colorScheme", None)
    if scheme_fn is not None:
        try:
            return scheme_fn() == QtCore.Qt.ColorScheme.Dark
        except Exception:
            pass
    base = app.palette().color(QtGui.QPalette.ColorRole.Window)
    return base.lightness() < 128


def apply_theme(app: QtWidgets.QApplication, mode: str) -> bool:
    """Apply the palette for ``mode``; returns whether the result is dark."""
    dark = mode == DARK or (mode == SYSTEM and system_is_dark(app))
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    window = _DARK_WINDOW if dark else _LIGHT_WINDOW
    base = _DARK_BASE if dark else _LIGHT_BASE
    text = _DARK_TEXT if dark else _LIGHT_TEXT
    disabled = _DARK_DISABLED if dark else QtGui.QColor(160, 160, 160)
    for role, color in (
        (QtGui.QPalette.ColorRole.Window, window),
        (QtGui.QPalette.ColorRole.WindowText, text),
        (QtGui.QPalette.ColorRole.Base, base),
        (QtGui.QPalette.ColorRole.AlternateBase, window),
        (QtGui.QPalette.ColorRole.Text, text),
        (QtGui.QPalette.ColorRole.Button, window),
        (QtGui.QPalette.ColorRole.ButtonText, text),
        (QtGui.QPalette.ColorRole.ToolTipBase, window),
        (QtGui.QPalette.ColorRole.ToolTipText, text),
        (QtGui.QPalette.ColorRole.PlaceholderText, disabled),
    ):
        palette.setColor(role, color)
    for role in (
        QtGui.QPalette.ColorRole.WindowText,
        QtGui.QPalette.ColorRole.Text,
        QtGui.QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(
            QtGui.QPalette.ColorGroup.Disabled, role, disabled
        )
    accent = QtGui.QColor(80, 140, 220)
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, accent)
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtCore.Qt.GlobalColor.white)
    app.setPalette(palette)
    return dark


def lighten_hex(color: str, amount: float = LIGHTEN) -> str:
    """Mix ``#rrggbb`` toward white by ``amount`` (0..1)."""
    try:
        value = int(color.lstrip("#"), 16)
    except ValueError:
        return color
    r = (value >> 16) & 0xFF
    g = (value >> 8) & 0xFF
    b = value & 0xFF
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return f"#{r:02x}{g:02x}{b:02x}"
