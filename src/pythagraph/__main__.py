"""Application entry point: python -m pythagraph or the pythagraph command."""

from __future__ import annotations

import sys


def _present_method(argv: list[str]) -> str | None:
    """``--present bitmap`` (phase 13b): for the systems where the
    graphics next to Qt WebEngine comes out black or flickers."""
    for i, arg in enumerate(argv):
        if arg == "--present" and i + 1 < len(argv):
            value = argv[i + 1]
            return value if value in ("bitmap", "screen") else None
        if arg.startswith("--present="):
            value = arg.split("=", 1)[1]
            return value if value in ("bitmap", "screen") else None
    return None


def main() -> int:
    # PySide6 must be imported before rendercanvas.qt.
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .render import gpu
    from .ui import strings, web_scheme
    from .ui.main_window import MainWindow

    # Phase 13b: QtWebEngineWidgets must load before the QApplication;
    # the local scheme is registered with it.  Without WebEngine the
    # visual editor stays disabled (web_scheme.webengine_available())
    # and the app starts with the text one.
    try:
        from PySide6 import QtWebEngineWidgets  # noqa: F401

        web_scheme.register_scheme()
    except ImportError:
        pass

    app = QApplication(sys.argv)
    app.setOrganizationName("Pythagraph")
    app.setApplicationName("Pythagraph")

    adapter = gpu.get_adapter()
    if adapter is None:
        QMessageBox.critical(None, strings.APP_TITLE, strings.ERROR_NO_GPU)
        return 1

    window = MainWindow(present_method=_present_method(sys.argv))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())