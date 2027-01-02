"""Main window: menus, documents, autosave, theme, undo, export."""

from __future__ import annotations

import json
import os
import traceback

# PySide6 must be imported before rendercanvas.qt (imported via canvas2d).
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import serialize
from ..core.document import Document
from ..core.workspace import Workspace
from . import export, strings, theme, web_scheme
from .canvas2d import Canvas2D
from .canvas3d import Canvas3D
from .controller import Controller
from .expression_panel import ExpressionPanel
from .latex_dialog import LatexDialog
from .settings_dialog import SettingsDialog

_PANEL_WIDTH = 360
_TOGGLE_WIDTH = 22
_AUTOSAVE_MS = 30_000


class MainWindow(QtWidgets.QMainWindow):
    """Top level window of the application."""

    def __init__(self, present_method: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle(strings.APP_TITLE)
        self.resize(1100, 680)

        self._settings = QtCore.QSettings()
        self._path: str | None = None
        self._dirty = False

        app = QtWidgets.QApplication.instance()
        dark = theme.apply_theme(app, self._theme_mode()) if app else False
        self._dark = dark

        expanding = QtWidgets.QSizePolicy.Policy.Expanding

        # Phase 13b: ``--present bitmap`` for the systems where the
        # picture next to Qt WebEngine comes out black or flickers.
        self.canvas = Canvas2D(self, present_method=present_method)
        self.canvas.setSizePolicy(expanding, expanding)
        self.canvas.set_dark(dark)

        # Phase 10: the second canvas lives in a stack; the hidden one
        # neither computes nor draws (its draw() returns when invisible).
        self.canvas3d = Canvas3D(self, present_method=present_method)
        self.canvas3d.setSizePolicy(expanding, expanding)
        self.canvas3d.set_dark(dark)
        self._stack = QtWidgets.QStackedWidget()
        self._stack.addWidget(self.canvas)
        self._stack.addWidget(self.canvas3d)
        self._stack.setSizePolicy(expanding, expanding)

        self.document = Document()

        # Phase 13b: Impostazioni → «Editor»; phase 13c: the visual panel
        # is the default when Qt WebEngine is available.
        self._editor = self._editor_mode()
        panel = self._make_panel(self._editor)
        if panel is None:  # the saved choice must never stop the start
            self._editor = "text"
            panel = ExpressionPanel(document=self.document)
        self.panel = panel
        self._panels: dict[str, QtWidgets.QWidget] = {self._editor: self.panel}

        self._panel_container = QtWidgets.QWidget()
        self._panel_layout = QtWidgets.QVBoxLayout(self._panel_container)
        self._panel_layout.setContentsMargins(0, 0, 0, 0)
        self._panel_layout.setSpacing(0)
        self._panel_layout.addWidget(self.panel)
        self._panel_container.setMinimumWidth(0)
        self._panel_container.setSizePolicy(expanding, expanding)

        # A plain fixed-width column: the vertical policy must stay Ignored,
        # otherwise this button dictates the height of the whole splitter.
        self._toggle = QtWidgets.QToolButton()
        self._toggle.setFixedWidth(_TOGGLE_WIDTH)
        self._toggle.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Ignored
        )
        self._toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._toggle.setText("❯")
        self._toggle.setToolTip(strings.PANEL_TOGGLE_HIDE)
        self._toggle.clicked.connect(self._toggle_panel)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self._splitter.setSizePolicy(expanding, expanding)
        self._splitter.addWidget(self._panel_container)
        self._splitter.addWidget(self._toggle)
        self._splitter.addWidget(self._stack)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setStretchFactor(2, 1)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._splitter, 1)
        self.setCentralWidget(central)

        self.controller = Controller(
            self.document, Workspace(), self.panel, self.canvas,
            self.canvas3d, self,
        )
        self.controller.set_dark(dark)
        self.controller.document_modified.connect(self._on_modified)
        self.controller.mode_changed.connect(self._on_mode)

        self._sizes_applied = False
        self._make_menus()
        self.controller.set_region_accel(self._region_accel_mode() == "auto")
        self._restore_window()
        self.controller.start()
        self.controller.sync_settings()
        self._update_title()

        self._autosave_timer = QtCore.QTimer(self)
        self._autosave_timer.setInterval(_AUTOSAVE_MS)
        self._autosave_timer.timeout.connect(self._autosave)
        self._autosave_timer.start()
        self._offer_recovery()

    # -- window geometry and theme --------------------------------------------------

    def _theme_mode(self) -> str:
        mode = str(self._settings.value("theme", theme.SYSTEM))
        return mode if mode in (theme.LIGHT, theme.DARK, theme.SYSTEM) else theme.SYSTEM

    def _restore_window(self) -> None:
        raw = str(self._settings.value("window/geometry", ""))
        if raw:
            self.restoreGeometry(QtCore.QByteArray.fromHex(raw.encode("ascii")))
        saved = self._settings.value("window/splitter")
        if isinstance(saved, (list, tuple)) and len(saved) == 3:
            self._saved_sizes = [int(v) for v in saved]
        else:
            self._saved_sizes = None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt method
        super().showEvent(event)
        if not self._sizes_applied:
            self._sizes_applied = True
            # The panel opens at startup, 360 px wide: apply the split once
            # the window has a real size, so Qt does not scale it away.
            if self._saved_sizes is not None:
                self._splitter.setSizes(self._saved_sizes)
            else:
                total = self._splitter.width()
                canvas_width = max(total - _PANEL_WIDTH - _TOGGLE_WIDTH, 200)
                self._splitter.setSizes([_PANEL_WIDTH, _TOGGLE_WIDTH, canvas_width])

    # -- menus ----------------------------------------------------------------------

    def _make_menus(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu(strings.MENU_FILE)
        new_action = file_menu.addAction(strings.FILE_NEW)
        new_action.setShortcut(QtGui.QKeySequence.StandardKey.New)
        new_action.triggered.connect(self._new_document)
        open_action = file_menu.addAction(strings.FILE_OPEN)
        open_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._open_document)
        self._recent_menu = file_menu.addMenu(strings.FILE_RECENT)
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        file_menu.addSeparator()
        save_action = file_menu.addAction(strings.FILE_SAVE)
        save_action.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self._save_document)
        save_as_action = file_menu.addAction(strings.FILE_SAVE_AS)
        save_as_action.setShortcut(QtGui.QKeySequence.StandardKey.SaveAs)
        save_as_action.triggered.connect(self._save_document_as)
        file_menu.addSeparator()
        csv_action = file_menu.addAction(strings.MENU_IMPORT_CSV)
        csv_action.triggered.connect(self._import_csv)
        file_menu.addSeparator()
        exit_action = file_menu.addAction(strings.MENU_EXIT)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)

        edit_menu = menu_bar.addMenu(strings.MENU_EDIT)
        undo_action = edit_menu.addAction(strings.EDIT_UNDO)
        undo_action.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self.controller.undo)
        redo_action = edit_menu.addAction(strings.EDIT_REDO)
        redo_action.setShortcuts(
            [
                QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Redo),
                QtGui.QKeySequence("Ctrl+Shift+Z"),
            ]
        )
        redo_action.triggered.connect(self.controller.redo)

        table_menu = menu_bar.addMenu(strings.MENU_TABLE)
        new_table_action = table_menu.addAction(strings.MENU_NEW_TABLE)
        new_table_action.setShortcut("Ctrl+T")
        new_table_action.triggered.connect(self.controller.new_table)

        data_menu = menu_bar.addMenu(strings.MENU_DATA)
        random_action = data_menu.addAction(strings.MENU_NEW_RANDOM)
        random_action.setShortcut("Ctrl+Shift+R")
        random_action.triggered.connect(self.controller.randomize_numbers)

        view_menu = menu_bar.addMenu(strings.MENU_VIEW)
        mode_group = QtGui.QActionGroup(self)
        self._mode2d_action = mode_group.addAction(strings.MODE_2D)
        self._mode3d_action = mode_group.addAction(strings.MODE_3D)
        for action, mode in ((self._mode2d_action, "2d"),
                             (self._mode3d_action, "3d")):
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked, m=mode: self.controller.set_mode(m)
            )
        self._mode2d_action.setChecked(self.document.mode != "3d")
        self._mode3d_action.setChecked(self.document.mode == "3d")
        view_menu.addActions([self._mode2d_action, self._mode3d_action])
        view_menu.addSeparator()
        reset_action = view_menu.addAction(strings.MENU_RESET_VIEW)
        reset_action.triggered.connect(self._reset_view)
        view_menu.addSeparator()
        for label, preset in (
            (strings.MENU_VIEW_FRONT, "front"),
            (strings.MENU_VIEW_SIDE, "side"),
            (strings.MENU_VIEW_TOP, "top"),
        ):
            action = view_menu.addAction(label)
            action.triggered.connect(
                lambda _checked, n=preset: self.canvas3d.set_preset(n)
            )
        view_menu.addSeparator()
        self._inertia_action = view_menu.addAction(strings.MENU_INERTIA)
        self._inertia_action.setCheckable(True)
        inertia = str(self._settings.value("view3d/inertia", "true"))
        self._inertia_action.setChecked(inertia == "true")
        self._inertia_action.triggered.connect(self._set_inertia)
        self.canvas3d.set_inertia(self._inertia_action.isChecked())
        view_menu.addSeparator()
        section_menu = view_menu.addMenu(strings.MENU_SECTION)
        section_menu.setToolTip(strings.SECTION_HINT)
        self._section_actions: dict[str, QtGui.QAction] = {}
        section_group = QtGui.QActionGroup(self)
        for key, label in (("none", strings.SECTION_NONE),
                           ("x", strings.SECTION_X),
                           ("y", strings.SECTION_Y),
                           ("z", strings.SECTION_Z)):
            action = section_menu.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(lambda _checked, k=key: self._set_section(k))
            section_group.addAction(action)
            self._section_actions[key] = action
        section_saved = str(self._settings.value("view3d/section", "none"))
        if section_saved not in self._section_actions:
            section_saved = "none"
        self._section_actions[section_saved].setChecked(True)
        if section_saved != "none":
            self.canvas3d.set_section(section_saved)

        export_menu = menu_bar.addMenu(strings.MENU_EXPORT)
        png_action = export_menu.addAction(strings.EXPORT_PNG)
        png_action.setShortcut("Ctrl+Shift+P")
        png_action.triggered.connect(self._export_png)
        svg_action = export_menu.addAction(strings.EXPORT_SVG)
        svg_action.triggered.connect(self._export_svg)
        csv_export_action = export_menu.addAction(strings.EXPORT_CSV)
        csv_export_action.triggered.connect(self._export_csv)
        stl_action = export_menu.addAction(strings.EXPORT_STL)
        stl_action.triggered.connect(self._export_stl)
        export_menu.addSeparator()
        clipboard_action = export_menu.addAction(strings.EXPORT_CLIPBOARD)
        clipboard_action.setShortcut("Ctrl+Shift+C")
        clipboard_action.triggered.connect(self._copy_image)

        settings_menu = menu_bar.addMenu(strings.MENU_SETTINGS)
        # Phase 13b: «Editor»: testo o visuale; dalla 13c il visuale è
        # il predefinito quando Qt WebEngine è disponibile.
        editor_menu = settings_menu.addMenu(strings.MENU_EDITOR)
        editor_group = QtGui.QActionGroup(self)
        self._editor_actions: dict[str, QtGui.QAction] = {}
        for mode, label in (
            ("text", strings.EDITOR_TEXT),
            ("visual", strings.EDITOR_VISUAL),
        ):
            action = editor_group.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._editor == mode)
            if mode == "visual" and not web_scheme.webengine_available():
                action.setEnabled(False)
            action.triggered.connect(lambda _checked, m=mode: self._set_editor(m))
            self._editor_actions[mode] = action
        editor_menu.addActions(editor_group.actions())
        settings_menu.addSeparator()
        graph_action = settings_menu.addAction(strings.SETTINGS_GRAPH)
        graph_action.setShortcut("Ctrl+,")
        graph_action.triggered.connect(self._open_settings)
        theme_menu = settings_menu.addMenu(strings.MENU_THEME)
        group = QtGui.QActionGroup(self)
        for mode, label in (
            (theme.SYSTEM, strings.THEME_SYSTEM),
            (theme.LIGHT, strings.THEME_LIGHT),
            (theme.DARK, strings.THEME_DARK),
        ):
            action = group.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._theme_mode() == mode)
            action.triggered.connect(
                lambda _checked, m=mode: self._set_theme_mode(m)
            )
        theme_menu.addActions(group.actions())
        # Phase 12b: «Accelerazione del calcolo», come il tema in
        # QSettings (non nel documento), con effetto immediato.
        accel_menu = settings_menu.addMenu(strings.MENU_ACCEL)
        accel_group = QtGui.QActionGroup(self)
        for mode, label in (
            ("auto", strings.ACCEL_AUTO),
            ("cpu", strings.ACCEL_CPU),
        ):
            action = accel_group.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._region_accel_mode() == mode)
            action.triggered.connect(
                lambda _checked, m=mode: self._set_region_accel(m)
            )
        accel_menu.addActions(accel_group.actions())

        help_menu = menu_bar.addMenu(strings.MENU_HELP)
        shader_action = help_menu.addAction(strings.HELP_ROW_SHADER)
        shader_action.triggered.connect(self.controller.check_row_shader)
        latex_action = help_menu.addAction(strings.HELP_LATEX)
        latex_action.triggered.connect(self._open_latex_dialog)

    # -- expression panel: text / visual (phase 13b) -----------------------------

    def _editor_mode(self) -> str:
        """«Editor» salvata in QSettings.  Dalla 13c il predefinito è
        «visuale» quando Qt WebEngine c'è; chi aveva scelto «Testo» lo
        conserva.  Senza Qt WebEngine (o con un valore sconosciuto) vale
        «testo»."""
        stored = self._settings.value("ui/editor")
        if stored is None:
            mode = "visual" if web_scheme.webengine_available() else "text"
        else:
            mode = str(stored)
        if mode == "visual" and not web_scheme.webengine_available():
            return "text"
        return mode if mode in ("text", "visual") else "text"

    def _make_panel(self, mode: str) -> QtWidgets.QWidget | None:
        """A new panel; ``None`` when the visual one cannot be created (the
        reason goes to the terminal), so the text editor stays usable."""
        if mode == "visual":
            try:
                from .web_panel import WebPanel

                # Phase 13c: the document generates the ids of the new
                # table columns, exactly as the text panel does.
                panel = WebPanel(document=self.document)
            except Exception:  # noqa: BLE001 - optional component
                traceback.print_exc()
                return None
            panel.command.connect(self._on_web_command)
            panel.web_failed.connect(self._on_web_failed)
            panel.theme("dark" if self._dark else "light")
            return panel
        return ExpressionPanel(document=self.document)

    def _set_editor(self, mode: str, persist: bool = True) -> None:
        """Swap the panel widget: document and history are untouched."""
        if mode == self._editor:
            return
        if mode == "visual" and not web_scheme.webengine_available():
            return
        new = self._panels.get(mode) or self._make_panel(mode)
        if new is None:
            for key, action in self._editor_actions.items():
                action.setChecked(key == self._editor)
            QtWidgets.QMessageBox.warning(
                self, strings.WEB_FAILED_TITLE, strings.WEB_CANNOT_START
            )
            return
        self._flush_editor()
        self._panels[mode] = new
        self._editor = mode
        if persist:
            self._settings.setValue("ui/editor", mode)
        for key, action in self._editor_actions.items():
            action.setChecked(key == mode)
        # Going back to the text, the controller drops the unfinished
        # LaTeX formulas: the last valid text shows again.
        old = self.panel
        self.panel = new
        self._panel_layout.replaceWidget(old, new)
        old.hide()
        new.show()
        self.controller.switch_panel(new)

    def _on_web_command(self, name: str) -> None:
        """Undo / redo typed inside a field: the application history."""
        if name == "undo":
            self.controller.undo()
        elif name == "redo":
            self.controller.redo()

    def _on_web_failed(self, text: str) -> None:
        """The page never answered or the web process died: back to the
        text panel, no data lost, the setting stays as it was.  The dead
        panel is thrown away, so choosing «Visuale» again makes a new one."""
        dead = self._panels.get("visual")
        if dead is None:
            return
        in_use = self._editor == "visual"
        if in_use:
            self._set_editor("text", persist=False)
        del self._panels["visual"]
        dead.deleteLater()
        if in_use:
            QtWidgets.QMessageBox.warning(self, strings.WEB_FAILED_TITLE, text)

    def _flush_editor(self) -> None:
        """Let the visual panel hand over formulas typed in the last second."""
        flush = getattr(self.panel, "flush", None)
        if flush is not None:
            flush()

    # -- formula / LaTeX conversion (phase 13a) ---------------------------------

    def _open_latex_dialog(self) -> None:
        """Aiuto → «Formula in LaTeX…»: opens with the last focused row."""
        dialog = LatexDialog(self.controller.focused_row_text(), self)
        dialog.exec()

    # -- plane / space mode ---------------------------------------------------------------

    def _on_mode(self, mode: str) -> None:
        """The controller switched mode: raise the right canvas."""
        self._stack.setCurrentIndex(1 if mode == "3d" else 0)
        self._mode2d_action.setChecked(mode != "3d")
        self._mode3d_action.setChecked(mode == "3d")

    def _active_canvas(self) -> Canvas2D | Canvas3D:
        return self.canvas3d if self.document.mode == "3d" else self.canvas

    def _reset_view(self) -> None:
        self._active_canvas().reset_view()

    def _set_inertia(self, checked: bool) -> None:
        self.canvas3d.set_inertia(checked)
        self._settings.setValue("view3d/inertia", "true" if checked else "false")

    def _set_section(self, axis: str) -> None:
        self.canvas3d.set_section(axis)
        self._settings.setValue("view3d/section", axis)

    # -- title and dirty flag ---------------------------------------------------------

    def _on_modified(self) -> None:
        if not self._dirty:
            self._dirty = True
            self._update_title()

    def _update_title(self) -> None:
        name = (
            os.path.basename(self._path) if self._path else strings.UNTITLED_NAME
        )
        template = (
            strings.TITLE_MODIFIED_FORMAT if self._dirty else strings.TITLE_FORMAT
        )
        self.setWindowTitle(template.format(name=name))

    def _confirm_discard(self) -> bool:
        self._flush_editor()  # a formula typed just now counts too
        if not self._dirty:
            return True
        answer = QtWidgets.QMessageBox.question(
            self,
            strings.CONFIRM_DISCARD_TITLE,
            strings.CONFIRM_DISCARD_TEXT,
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    # -- documents ---------------------------------------------------------------------

    def _new_document(self) -> None:
        if not self._confirm_discard():
            return
        self.controller.new_document()
        self.controller.sync_settings()
        self._path = None
        self._dirty = False
        self._update_title()

    def _open_document(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, strings.FILE_OPEN.replace("&", ""), "", serialize.FILE_FILTER
        )
        if not path:
            return
        self._load_path(path)

    def _load_path(self, path: str) -> None:
        try:
            doc, warning = serialize.load(path)
        except (serialize.SerializeError, OSError) as error:
            QtWidgets.QMessageBox.warning(
                self, strings.CANNOT_OPEN_TITLE, str(error)
            )
            return
        self.controller.load_document(doc)
        self._path = path
        self._dirty = False
        self._add_recent(path)
        self._update_title()
        if warning:
            QtWidgets.QMessageBox.information(self, strings.APP_TITLE, warning)

    def _save_document(self) -> None:
        if self._path is None:
            self._save_document_as()
            return
        self._write_to(self._path)

    def _save_document_as(self) -> None:
        suggested = self._path or ("Senza nome" + serialize.SUFFIX)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, strings.FILE_SAVE_AS.replace("&", ""), suggested,
            serialize.FILE_FILTER,
        )
        if not path:
            return
        if not path.endswith(serialize.SUFFIX):
            path += serialize.SUFFIX
        self._write_to(path)

    def _write_to(self, path: str) -> None:
        self._flush_editor()
        self.controller.capture_view()
        try:
            serialize.save(self.document, path)
        except (serialize.SerializeError, OSError) as error:
            QtWidgets.QMessageBox.warning(
                self, strings.CANNOT_SAVE_TITLE, str(error)
            )
            return
        self._path = path
        self._dirty = False
        self._add_recent(path)
        self._remove_autosave()
        self._update_title()

    # -- recent files --------------------------------------------------------------------

    def _recent_list(self) -> list[str]:
        value = self._settings.value("files/recent")
        if isinstance(value, str):
            return [value] if value else []
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
        return []

    def _add_recent(self, path: str) -> None:
        recent = [path] + [p for p in self._recent_list() if p != path]
        self._settings.setValue(
            "files/recent", recent[: strings.RECENT_MAX]
        )

    def _rebuild_recent_menu(self) -> None:
        self._recent_menu.clear()
        recent = [p for p in self._recent_list() if os.path.exists(p)]
        for path in recent:
            action = self._recent_menu.addAction(os.path.basename(path))
            action.setToolTip(path)
            action.triggered.connect(
                lambda _checked, p=path: self._open_recent(p)
            )
        if recent:
            self._recent_menu.addSeparator()
            clear = self._recent_menu.addAction(strings.FILE_RECENT_CLEAR)
            clear.triggered.connect(
                lambda: self._settings.setValue("files/recent", [])
            )
        else:
            empty = self._recent_menu.addAction("(vuoto)")
            empty.setEnabled(False)

    def _open_recent(self, path: str) -> None:
        if not self._confirm_discard():
            return
        self._load_path(path)

    # -- autosave and recovery -------------------------------------------------------------

    def _autosave_dir(self) -> str:
        folder = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.AppDataLocation
        )
        os.makedirs(folder, exist_ok=True)
        return folder

    def _autosave_path(self) -> str:
        return os.path.join(self._autosave_dir(), strings.AUTOSAVE_NAME)

    def _autosave(self) -> None:
        if not self._dirty:
            return
        self._flush_editor()
        self.controller.capture_view()
        try:
            text = serialize.dump_text(self.document, self._path)
            with open(self._autosave_path(), "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError:
            pass  # an autosave failure must never interrupt the user

    def _remove_autosave(self) -> None:
        try:
            os.remove(self._autosave_path())
        except OSError:
            pass

    def _offer_recovery(self) -> None:
        path = self._autosave_path()
        if not os.path.exists(path):
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            strings.RECOVER_TITLE,
            strings.RECOVER_TEXT,
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            self._remove_autosave()
            return
        try:
            doc, _warning = serialize.load(path)
            with open(path, "r", encoding="utf-8") as handle:
                original = serialize.autosave_of(json.load(handle))
        except (serialize.SerializeError, OSError, json.JSONDecodeError):
            QtWidgets.QMessageBox.warning(
                self, strings.CANNOT_OPEN_TITLE, strings.RECOVER_FAILED
            )
            self._remove_autosave()
            return
        self.controller.load_document(doc)
        self._path = original if original and os.path.exists(original) else None
        self._dirty = True
        self._update_title()

    # -- theme and settings ------------------------------------------------------------------

    def _set_theme_mode(self, mode: str) -> None:
        self._settings.setValue("theme", mode)
        app = QtWidgets.QApplication.instance()
        dark = theme.apply_theme(app, mode) if app is not None else False
        self._dark = dark
        self.canvas.set_dark(dark)
        self.canvas3d.set_dark(dark)
        self.controller.set_dark(dark)
        for panel in self._panels.values():
            set_theme = getattr(panel, "theme", None)
            if set_theme is not None:
                set_theme("dark" if dark else "light")

    def _region_accel_mode(self) -> str:
        """«Accelerazione del calcolo» salvata: ``auto`` o ``cpu``."""
        mode = str(self._settings.value("gpu/region_fill", "auto"))
        return mode if mode in ("auto", "cpu") else "auto"

    def _set_region_accel(self, mode: str) -> None:
        self._settings.setValue("gpu/region_fill", mode)
        self.controller.set_region_accel(mode == "auto")

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.document.settings, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.controller.update_settings(dialog.settings())

    # -- export --------------------------------------------------------------------------------

    def _export_png(self) -> None:
        export.export_png(self._active_canvas(), self)

    def _export_svg(self) -> None:
        if self.document.mode == "3d":
            QtWidgets.QMessageBox.information(
                self, strings.APP_TITLE, strings.EXPORT_SVG_NOT_3D
            )
            return
        export.export_svg(self.canvas, self.controller, self)

    def _export_csv(self) -> None:
        base = (
            os.path.splitext(os.path.basename(self._path))[0]
            if self._path
            else "pythagraph"
        )
        export.export_csv(self.controller, self, base)

    def _export_stl(self) -> None:
        c3d = self.controller.controller3d
        if self.document.mode != "3d" or c3d is None:
            QtWidgets.QMessageBox.information(
                self, strings.APP_TITLE, strings.STL_NOT_3D
            )
            return
        export.export_stl(c3d, self)

    def _copy_image(self) -> None:
        export.copy_image(self._active_canvas())

    # -- misc ----------------------------------------------------------------------------------

    def _import_csv(self) -> None:
        title = strings.MENU_IMPORT_CSV.replace("&", "")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, "", strings.TABLE_IMPORT_FILTER
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
                text = handle.read()
        except OSError:
            return
        self.controller.import_csv(text)

    def _toggle_panel(self) -> None:
        visible = not self._panel_container.isVisible()
        self._panel_container.setVisible(visible)
        self._toggle.setText("❯" if visible else "❮")
        self._toggle.setToolTip(
            strings.PANEL_TOGGLE_HIDE if visible else strings.PANEL_TOGGLE_SHOW
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt method
        if not self._confirm_discard():
            event.ignore()
            return
        self._remove_autosave()
        self._settings.setValue(
            "window/geometry", bytes(self.saveGeometry().toHex()).decode("ascii")
        )
        self._settings.setValue("window/splitter", self._splitter.sizes())
        super().closeEvent(event)
