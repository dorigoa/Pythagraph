"""The visual expression panel (phase 13b): one MathLive page, one bridge.

A drop-in replacement for :class:`~.expression_panel.ExpressionPanel`
(the contract is :class:`~.panel_api.PanelApi`).  A single
``QWebEngineView`` holds every row; Python stays the only owner of the
data.  The page talks to a single ``QWebChannel`` object (``bridge``)
with JSON messages:

JS → Python: ``ready()``, ``changed(id, rev, latex)``,
``changed_text(id, rev, text)``, ``enter(id)``, ``backspace_empty(id)``,
``remove(id)``, ``move(id, dir)``, ``focused(id)``, ``toggle(id)``,
``command(name)``, ``paste(id, text)``.

Python → JS: ``config(obj)``, ``load(items)``, ``patch(id, fields)``,
``insert(index, item)``, ``remove(id)``, ``focus(id)``, ``theme(name)``.

Rules (phase 13b):

- messages that arrive before ``ready()`` are queued and flushed after;
- this panel receives LaTeX, calls ``parse_latex``/``to_text`` and emits
  ``text_changed`` (valid) or ``latex_invalid`` (still unfinished, one
  second later so the previous curve stays); the controller never sees
  LaTeX;
- Python never rewrites the focused field except for undo, redo and
  sliders: every content patch carries a revision, and the page ignores
  the ones older than its last local edit;
- a row whose text is not LaTeX becomes a plain ``<input>`` reporting
  ``changed_text``; when the text parses again and the field loses
  focus, it turns back into a MathLive field.

Tables, sliders, intervals, labels, options, regressions, the style
popup and dragging come with phase 13c: the methods below exist (the
contract requires them) but do nothing for now.
"""

from __future__ import annotations

import json

from PySide6 import QtCore, QtWidgets

from ..core.document import (
    ExpressionItem,
    Item,
    LineStyle,
    SliderSpec,
    TableItem,
)
from ..core.errors import MathError
from ..core.latex_in import parse_latex
from ..core.latex_out import _FUNC_COMMANDS, to_latex  # noqa: PLC2701
from ..core.parser import parse
from ..core.printer import to_text
from . import strings, web_scheme

#: Milliseconds without a ``ready()`` before the window falls back to
#: the text panel (phase 13b).
READY_TIMEOUT_MS = 10_000
#: An unfinished formula keeps the previous curve for one second, then
#: the row goes into error (phase 13b).
INVALID_DELAY_MS = 1000


def inline_shortcuts() -> dict[str, str]:
    """The ``inlineShortcuts`` of every MathLive field, generated from
    :mod:`core.names` so no MathLive shortcut ever clashes with a name
    of the application: functions, constants, Greek letters, ``for``,
    ``with``, plus sqrt, cbrt, sum, prod, int, abs, ``<=``, ``>=``,
    ``->``.  ``\\placeholder{}`` is MathLive's own scaffolding: it never
    leaves the page (the value is read without placeholders)."""
    from ..core import names

    out: dict[str, str] = {}
    for name in sorted(names.FUNCTIONS):
        if name in names.SPECIAL_FORMS or name in names.DIST_MEMBERS:
            continue
        if name == "sqrt":
            out[name] = "\\sqrt{\\placeholder{}}"
        elif name == "cbrt":
            out[name] = "\\sqrt[3]{\\placeholder{}}"
        elif name == "nthroot":
            out[name] = "\\sqrt[\\placeholder{}]{\\placeholder{}}"
        elif name == "abs":
            out[name] = "\\left|\\placeholder{}\\right|"
        elif name in _FUNC_COMMANDS:  # \sin, \ln, \min, ... (latex_out)
            out[name] = "\\" + name + "(\\placeholder{})"
        else:
            out[name] = name + "(\\placeholder{})"
    out["sum"] = "\\sum"
    out["prod"] = "\\prod"
    out["int"] = "\\int"
    # Constants: "e" is skipped, a single letter would fire everywhere.
    out["pi"] = "\\pi"
    out["tau"] = "\\tau"
    out["infinity"] = "\\infty"
    for greek in sorted(set(names.GREEK_LOWER.values())):
        out[greek] = "\\" + greek
    out["for"] = "for"
    out["with"] = "with"
    out["<="] = "\\leq"
    out[">="] = "\\geq"
    out["->"] = "\\to"
    return out


class _Bridge(QtCore.QObject):
    """The single QWebChannel object: every JS message is a slot here."""

    def __init__(self, panel: "WebPanel") -> None:
        super().__init__(panel)
        self._panel = panel

    def ready(self) -> None:
        self._panel._on_page_ready()

    def changed(self, id: int, rev: int, latex: str) -> None:
        self._panel._on_changed(int(id), int(rev), latex)

    def changed_text(self, id: int, rev: int, text: str) -> None:
        self._panel._on_changed_text(int(id), int(rev), text)

    def enter(self, id: int) -> None:
        self._panel._on_enter(int(id))

    def backspace_empty(self, id: int) -> None:
        self._panel._on_backspace_empty(int(id))

    def remove(self, id: int) -> None:
        self._panel._on_remove(int(id))

    def move(self, id: int, direction: str) -> None:
        self._panel._on_move(int(id), str(direction))

    def focused(self, id: int) -> None:
        self._panel._on_focused(int(id))

    def toggle(self, id: int) -> None:
        self._panel._on_toggle(int(id))

    def command(self, name: str) -> None:
        self._panel.command.emit(str(name))

    def paste(self, id: int, text: str) -> None:
        self._panel._on_paste(int(id), str(text))


class WebPanel(QtWidgets.QWidget):
    """The visual panel: signals and methods of :class:`PanelApi`."""

    # -- PanelApi signals ------------------------------------------------------

    text_changed = QtCore.Signal(int, str)
    line_enter = QtCore.Signal(int)
    line_backspace_empty = QtCore.Signal(int)
    line_delete = QtCore.Signal(int)
    visibility_toggled = QtCore.Signal(int)
    style_requested = QtCore.Signal(int)
    style_applied = QtCore.Signal(int, object)  # LineStyle
    create_slider = QtCore.Signal(int, object)
    order_changed = QtCore.Signal(list)
    slider_value = QtCore.Signal(int, float)
    slider_limits = QtCore.Signal(int, float)
    slider_play = QtCore.Signal(int, bool)
    slider_mode = QtCore.Signal(int, str)
    slider_speed = QtCore.Signal(int, float)
    slider_drag = QtCore.Signal(int, bool)
    t_range_changed = QtCore.Signal(int, str, str)
    uv_range_changed = QtCore.Signal(int, str, str, str, str)
    surface_options_changed = QtCore.Signal(int, bool, bool)
    label_changed = QtCore.Signal(int, str)
    point_options_changed = QtCore.Signal(int, str, bool, bool)
    table_changed = QtCore.Signal(int)
    regression_residuals = QtCore.Signal(int)
    latex_invalid = QtCore.Signal(int, str, str)  # (id, latex, message)

    # -- extras used by the main window only ----------------------------------

    #: "undo" / "redo" typed inside a field: the application history.
    command = QtCore.Signal(str)
    #: The page never answered (timeout) or the web process died.
    web_failed = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._ready = False
        self._pending: list[str] = []
        self._items: list[Item] | None = None
        self._order: list[int] = []
        self._rev: dict[int, int] = {}
        self._from_js: dict[int, str] = {}  # last text received per row
        self._plain: dict[int, bool] = {}
        self._info: dict[int, tuple[str, bool]] = {}
        self._invalid: dict[int, tuple[str, str]] = {}
        self._invalid_timers: dict[int, QtCore.QTimer] = {}
        self._last_focus: int | None = None
        self._focused_id: int | None = None
        self._theme = "light"

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # An off-the-record profile: nothing is ever written to disk.
        from PySide6 import QtWebEngineCore, QtWebEngineWidgets

        self._profile = QtWebEngineCore.QWebEngineProfile(self)
        self._profile.setPersistentCookiesPolicy(
            QtWebEngineCore.QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies
        )
        self._profile.setHttpCacheType(
            QtWebEngineCore.QWebEngineProfile.HttpCacheType.MemoryHttpCache
        )
        # Keep the handler and the interceptor alive: the profile does
        # not take ownership of them.
        self._scheme_handler = web_scheme.make_scheme_handler()
        self._network_blocker = web_scheme.make_network_blocker()
        self._profile.setUrlSchemeHandler(self._scheme_handler)
        self._profile.setUrlRequestInterceptor(self._network_blocker)
        self._profile.downloadRequested.connect(lambda _request: None)

        self._page = QtWebEngineCore.QWebEnginePage(self._profile, self)
        self._page.renderProcessTerminated.connect(self._on_process_terminated)
        self._view = QtWebEngineWidgets.QWebEngineView(self)
        self._view.setPage(self._page)
        # No browser context menu, no navigation bar behaviour.
        self._view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.NoContextMenu)
        layout.addWidget(self._view)

        from PySide6 import QtWebChannel

        self._channel = QtWebChannel.QWebChannel(self)
        self._channel.registerObject("bridge", _Bridge(self))
        self._page.setWebChannel(self._channel)

        self._ready_timer = QtCore.QTimer(self)
        self._ready_timer.setSingleShot(True)
        self._ready_timer.setInterval(READY_TIMEOUT_MS)
        self._ready_timer.timeout.connect(
            lambda: self.web_failed.emit(strings.WEB_FAILED_TEXT)
        )
        self._ready_timer.start()
        self._view.load(f"{web_scheme.SCHEME}://app/index.html")

    # -- Python → JS -----------------------------------------------------------

    def _send(self, method: str, *args: object) -> None:
        payload = json.dumps([method, *args], ensure_ascii=False)
        script = "window.pygraphDispatch(" + json.dumps(payload) + ")"
        if self._ready:
            self._page.runJavaScript(script)
        else:
            self._pending.append(script)

    def _on_page_ready(self) -> None:
        if self._ready:
            return
        self._ready = True
        self._ready_timer.stop()
        self._send("config", {"shortcuts": inline_shortcuts(), "theme": self._theme})
        for script in self._pending:
            self._page.runJavaScript(script)
        self._pending.clear()

    def _on_process_terminated(self, status: object, _code: int) -> None:
        if getattr(status, "name", "") == "NormalTerminationStatus":
            return  # the page is being destroyed: not a failure
        self.web_failed.emit(strings.WEB_FAILED_TEXT)

    def theme(self, name: str) -> None:
        """Light / dark theme (from ``ui/theme.py`` colors)."""
        self._theme = name
        if self._ready:
            self._send("theme", name)

    # -- PanelApi: structure -----------------------------------------------------

    def sync_rows(self, items: list[Item]) -> None:
        self._items = list(items)
        self._order = [item.id for item in items]
        alive = set(self._order)
        for gone in [i for i in self._rev if i not in alive]:
            self._rev.pop(gone, None)
            self._from_js.pop(gone, None)
            self._plain.pop(gone, None)
            self._info.pop(gone, None)
            self._invalid.pop(gone, None)
            timer = self._invalid_timers.pop(gone, None)
            if timer is not None:
                timer.stop()
        if self._last_focus not in (None, *self._order):
            self._last_focus = None
            self._focused_id = None
        self._send("load", [self._item_payload(item) for item in items])

    def focus_row(self, id: int) -> None:
        self._send("focus", id)

    def last_focus(self) -> int | None:
        return self._last_focus

    def focused_id(self) -> int | None:
        return self._focused_id

    # -- payload building ----------------------------------------------------------

    def _content_for(self, item: Item) -> tuple[str, bool]:
        """``(content, plain)`` of a row: the LaTeX of the field, or the
        raw text when it is not LaTeX (plain input).

        When the last text received from the field still produces the
        document text, that very text is kept: rewriting the field with
        a normalized LaTeX would move the cursor while typing.
        """
        assert isinstance(item, TableItem) is False
        last = self._from_js.get(item.id)
        if last is not None:
            try:
                if to_text(parse_latex(last)) == item.text:
                    return last, False
            except MathError:
                pass
        if item.latex is not None:
            return item.latex, False
        if item.text == "":
            return "", False
        try:
            node = parse_latex(item.text)
        except MathError:
            return item.text, True
        return to_latex(node), False

    def _item_payload(self, item: Item) -> dict[str, object]:
        if isinstance(item, TableItem):
            return {"id": item.id, "kind": "table", "label": strings.WEB_TABLE_ROW}
        content, plain = self._content_for(item)
        self._plain[item.id] = plain
        if content != self._from_js.get(item.id):
            # The document changed from outside (undo, slider, file):
            # a newer revision makes the page rewrite the field.
            self._rev[item.id] = self._rev.get(item.id, 0) + 1
            self._from_js[item.id] = content
        info, is_error = self._info.get(item.id, ("", False))
        return {
            "id": item.id,
            "kind": "expr",
            "rev": self._rev.get(item.id, 0),
            "content": content,
            "plain": plain,
            "visible": item.style.visible,
            "color": item.style.color,
            "info": info,
            "error": is_error,
        }

    # -- PanelApi: per-row updates ---------------------------------------------------

    def set_text(self, id: int, text: str) -> None:
        """The controller wrote the row from outside (undo, slider,
        clear): re-derive the content and push it."""
        self._from_js.pop(id, None)
        if self._items is not None:
            self._send("load", [self._item_payload(item) for item in self._items])

    def set_info(self, id: int, text: str, is_error: bool,
                 missing: tuple[str, ...]) -> None:
        # The "create slider" buttons of ``missing`` come with 13c.
        del missing
        self._info[id] = (text, is_error)
        self._send("patch", id, {"info": text, "error": is_error})

    def set_style(self, id: int, style: LineStyle) -> None:
        # Only what the phase shows: the show/hide dot and its color.
        self._send("patch", id, {"visible": style.visible, "color": style.color})

    def set_slider(self, id: int, spec: SliderSpec | None,
                   value: float | None = None) -> None:
        pass  # sliders: phase 13c

    def set_options(self, id: int, t_range: tuple[str, str] | None = None,
                    label: str | None = None,
                    point: tuple[str, bool, bool] | None = None,
                    t_hint: tuple[str, str] = ("0", "1"),
                    surface: tuple[str, str, str, str, bool, bool] | None = None) -> None:
        pass  # intervals, labels, point options: phase 13c

    def set_surface_options(self, id: int, u_min: str, u_max: str,
                            v_min: str, v_max: str,
                            mesh: bool, colormap: bool) -> None:
        pass  # phase 13c

    def set_regression(self, id: int, text: str, is_error: bool,
                       show_button: bool) -> None:
        pass  # phase 13c

    def set_table_errors(self, id: int, header_errors: dict[int, str],
                         cell_errors: dict[tuple[int, int], str]) -> None:
        pass  # tables: phase 13c

    def open_style(self, id: int, style: LineStyle) -> None:
        pass  # the style popup: phase 13c

    def format_slider(self, id: int, value: float) -> str:
        return f"{value:g}"

    def set_slider_playing(self, id: int, playing: bool) -> None:
        pass  # phase 13c

    def refresh_table(self, id: int) -> None:
        pass  # tables: phase 13c

    # -- JS → Python ------------------------------------------------------------------

    def _on_changed(self, id: int, rev: int, latex: str) -> None:
        self._rev[id] = max(self._rev.get(id, 0), rev)
        self._from_js[id] = latex
        self._cancel_invalid(id)
        try:
            node = parse_latex(latex)
        except MathError as error:
            # Unfinished formula: the previous curve stays for one second,
            # then the row goes into error (phase 13b).
            self._schedule_invalid(id, latex, error.message)
            return
        self.text_changed.emit(id, to_text(node))

    def _schedule_invalid(self, id: int, latex: str, message: str) -> None:
        self._invalid[id] = (latex, message)
        timer = self._invalid_timers.get(id)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda i=id: self._fire_invalid(i))
            self._invalid_timers[id] = timer
        timer.start(INVALID_DELAY_MS)

    def _fire_invalid(self, id: int) -> None:
        pending = self._invalid.pop(id, None)
        if pending is not None:
            self.latex_invalid.emit(id, pending[0], pending[1])

    def _cancel_invalid(self, id: int) -> None:
        self._invalid.pop(id, None)
        timer = self._invalid_timers.pop(id, None)
        if timer is not None:
            timer.stop()

    def _on_changed_text(self, id: int, rev: int, text: str) -> None:
        """A plain ``<input>`` row (its text is not LaTeX) was typed in."""
        self._rev[id] = max(self._rev.get(id, 0), rev)
        self._from_js[id] = text
        self.text_changed.emit(id, text)
        if not self._plain.get(id):
            return
        try:
            node = parse_latex(text)
        except MathError:
            return  # still not LaTeX: the input stays
        # Valid again: the row turns back into a MathLive field.
        latex = to_latex(node)
        self._plain[id] = False
        self._from_js[id] = latex
        self._rev[id] += 1
        self._send("patch", id, {"kind": "expr", "plain": False,
                                 "content": latex, "rev": self._rev[id]})

    def _on_paste(self, id: int, text: str) -> None:
        """Plain text pasted into a field: the text parser decides.

        When ``parse`` reads it, the field receives the normalized LaTeX
        and the document the canonical text.  When it does not, the text
        is handed back to MathLive, which inserts it as it is."""
        try:
            node = parse(text)
        except MathError:
            self._send("patch", id, {"insert_raw": text})
            return
        canonical = to_text(node)
        latex = to_latex(node)
        self._from_js[id] = latex
        self._rev[id] = self._rev.get(id, 0) + 1
        self._send("patch", id, {"kind": "expr", "plain": False,
                                 "content": latex, "rev": self._rev[id]})
        self.text_changed.emit(id, canonical)

    def _on_enter(self, id: int) -> None:
        self.line_enter.emit(id)

    def _on_backspace_empty(self, id: int) -> None:
        self.line_backspace_empty.emit(id)

    def _on_remove(self, id: int) -> None:
        self._cancel_invalid(id)
        self.line_delete.emit(id)

    def _on_move(self, id: int, direction: str) -> None:
        if id not in self._order:
            return
        delta = -1 if direction == "up" else 1
        index = self._order.index(id) + delta
        if 0 <= index < len(self._order):
            self.focus_row(self._order[index])

    def _on_focused(self, id: int) -> None:
        if id >= 0:
            self._last_focus = id
            self._focused_id = id
        else:
            self._focused_id = None

    def _on_toggle(self, id: int) -> None:
        self.visibility_toggled.emit(id)