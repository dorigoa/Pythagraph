"""Application entry point: python -m pythagraph or the pythagraph command."""

from __future__ import annotations

import sys


def main() -> int:
    # PySide6 must be imported before rendercanvas.qt.
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .render import gpu
    from .ui import strings
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setOrganizationName("Pythagraph")
    app.setApplicationName("Pythagraph")

    adapter = gpu.get_adapter()
    if adapter is None:
        QMessageBox.critical(None, strings.APP_TITLE, strings.ERROR_NO_GPU)
        return 1

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
