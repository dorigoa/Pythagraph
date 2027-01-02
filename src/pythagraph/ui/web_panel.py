"""The visual expression panel (phase 13b): one MathLive page, one bridge.

A drop-in replacement for :class:`~.expression_panel.ExpressionPanel`
(the contract is :class:`~.panel_api.PanelApi`).  A single
``QWebEngineView`` holds every row; Python stays the only owner of the
data.  The page talks to a single ``QWebChannel`` object (``bridge``)
with JSON messages:

JS → Python: ``ready()``, ``changed(id, rev, latex)``,
``changed_text(id, rev, text)``, ``blur_text(id)``, ``enter(id)``,
``backspace_empty(id)``, ``remove(id)``, ``move(id, dir)``,
``focused(id)``, ``toggle(id)``, ``command(name)``, ``paste(id, text)``.

Python → JS: ``config(obj)``, ``load(items)``, ``patch(id, fields)``,
``focus(id)``, ``theme(name)``.  A patch touches only the fields it
carries.

Rules (phase 13b):

- messages that arrive before ``ready()`` are queued and flushed after;
- this panel receives LaTeX, calls ``parse_latex``/``to_text`` and emits
  ``text_changed`` (valid) or ``latex_invalid`` (still unfinished, one
  second later so the previous curve stays); the controller never sees
  valid LaTeX;
- Python rewrites a field only when the document row differs from what
  that field last produced (``_synced``): undo, redo, sliders, files;
- every rewrite raises the row's revision.  The page ignores revisions
  not newer than its last local edit, and Python ignores edits older than
  its last rewrite, so both sides always end up with the same content;
- a row whose text does not parse becomes a plain ``<input>`` reporting
  ``changed_text``; when the text parses again and the field loses focus,
  it turns back into a MathLive field.

Phase 13c completed the panel: sliders, the row options, the style
popup, the drag reorder and the tables.  JS → Python adds:

- sliders: ``slider(id, value, phase)`` (phase ``"inizio"|"mossa"|"fine"``,
  one drag is one undo step through ``slider_drag``, at most one message
  per animation frame), ``slider_limits(id, field, text)``,
  ``slider_play(id, playing)``, ``slider_mode(id, mode)``,
  ``slider_speed(id, speed)``;
- options: ``t_range(id, lo, hi)``, ``uv_range(id, ...)`` ,
  ``surface_options(id, mesh, colormap)``, ``label(id, text)``,
  ``point_options(id, shape, join, fill)``, ``residuals(id)``,
  ``create_slider(id, name)``, ``create_slider_all(id)``;
- style and order: ``style_menu(id, x, y)`` (the Qt ``StylePopup`` opens
  at that position), ``reorder(ids_json)`` (one message per drag);
- tables: ``table_cell(id, row, col, text)``, ``table_paste(id, row, col,
  text)`` (the raw spreadsheet text; ``core.table_ops`` parses it),
  ``table_add_row(id)``, ``table_add_column(id)``,
  ``table_remove_row(id, row)``, ``table_remove_column(id, col)`` (grid
  indexes, -1 is the last one),
  ``table_column_options(id, column_id, plot, lock)``.  Every edit goes
  through ``core.table_ops`` and announces ``table_will_change`` before
  the document changes, so the first edit can be undone.

Python → JS adds, inside a patch: ``slider`` (null hides it),
``options``, ``regression``, ``missing`` (the "create slider" names),
``table`` (the whole table, revision bumped) and ``tableErrors``.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from PySide6 import QtCore, QtWebChannel, QtWebEngineCore, QtWebEngineWidgets, QtWidgets

from ..core import names, slider_math, table_ops
from ..core.document import (
    Document,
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
from .panel_api import pasted_lines
from .style_popup import StylePopup

#: Milliseconds without a ``ready()`` before the window falls back to
#: the text panel (phase 13b).
READY_TIMEOUT_MS = 10_000
#: An unfinished formula keeps the previous curve for one second, then
#: the row goes into error (phase 13b).
INVALID_DELAY_MS = 1000


def inline_shortcuts() -> dict[str, str]:
    """The ``inlineShortcuts`` of every MathLive field, generated from
    :mod:`core.names` so no MathLive shortcut ever clashes with a name of
    the application.  ``#?`` is MathLive's mark for an empty slot.

    Functions are inserted without parentheses: the user types them, and
    ``smartFence`` closes them."""
    out: dict[str, str] = {}
    for name in sorted(names.FUNCTIONS):
        out[name] = _FUNC_COMMANDS.get(name, f"\\operatorname{{{name}}}")
    out["sqrt"] = "\\sqrt{#?}"
    out["cbrt"] = "\\sqrt[3]{#?}"
    out["nthroot"] = "\\sqrt[#?]{#?}"
    out["abs"] = "\\left|#?\\right|"
    # The body has its own slot, and the integral its differential: the
    # user sees what is missing, and the right arrow goes through the slots
    # in order (lower limit, upper limit, body).
    for name in ("sum", "prod"):
        out[name] = f"\\{name}_{{n=#?}}^{{#?}}#?"
    out["int"] = "\\int_{#?}^{#?}#?\\,\\mathrm{d}x"
    # Constants: "e" is skipped, a single letter needs no shortcut.
    out["infinity"] = "\\infty"
    for greek in sorted(names.GREEK_WORDS):  # pi and tau included
        out[greek] = f"\\{greek}"
    for word in sorted(names.CONTROL_WORDS):
        out[word] = f"\\operatorname{{{word}}}"
    out["<="] = "\\le"
    out[">="] = "\\ge"
    out["->"] = "\\to"
    out["*"] = "\\cdot"
    out["~"] = "\\sim"
    return out


def _config_labels() -> dict[str, object]:
    """Every Italian text of the page, sent once at startup (phase 13c):
    the JavaScript never holds a user-visible string of its own."""
    return {
        "show": strings.ROW_PILL_SHOW,
        "hide": strings.ROW_PILL_HIDE,
        "remove": strings.ROW_DELETE,
        "handle": strings.ROW_HANDLE,
        "style": strings.ROW_PILL_STYLE,
        "create_slider": strings.ROW_CREATE_SLIDER,
        "create_slider_all": strings.ROW_CREATE_SLIDER_ALL,
        # sliders
        "slider_min": strings.SLIDER_MIN,
        "slider_max": strings.SLIDER_MAX,
        "slider_step": strings.SLIDER_STEP,
        "slider_play": strings.SLIDER_PLAY,
        "slider_pause": strings.SLIDER_PAUSE,
        "slider_speed": strings.SLIDER_SPEED,
        "modes": {
            "bounce": strings.MODE_BOUNCE,
            "loop": strings.MODE_LOOP,
            "once": strings.MODE_ONCE,
        },
        # row options and regression
        "t_range": strings.ROW_T_RANGE,
        "u_range": strings.ROW_U_RANGE,
        "v_range": strings.ROW_V_RANGE,
        "mesh": strings.SURFACE_MESH,
        "colormap": strings.SURFACE_COLORMAP,
        "label": strings.ROW_LABEL,
        "point_join": strings.POINT_JOIN,
        "point_fill": strings.POINT_FILL,
        "shapes": [list(pair) for pair in strings.POINT_SHAPES],
        "residuals": strings.REG_RESIDUALS_BUTTON,
        # tables
        "table_delete": strings.TABLE_DELETE,
        "table_add_row": strings.TABLE_ROW_ADD,
        "table_add_column": strings.TABLE_COLUMN_ADD,
        "table_remove_row": strings.TABLE_ROW_REMOVE,
        "table_remove_column": strings.TABLE_COLUMN_REMOVE,
        "table_remove_row_tip": strings.TABLE_ROW_REMOVE_TIP,
        "table_remove_column_tip": strings.TABLE_COLUMN_REMOVE_TIP,
        "table_no_column": strings.TABLE_NO_COLUMN,
        "table_column": strings.TABLE_COLUMN_CAPTION,
        "plot_modes": [list(pair) for pair in strings.TABLE_PLOT_MODES],
        "locks": [list(pair) for pair in strings.TABLE_LOCKS],
        "cells_error": strings.TABLE_ERRORS_COUNT,
        # on-screen keyboard
        "keypad": strings.KEYPAD_TOGGLE,
        "keypad_close": strings.KEYPAD_CLOSE,
        "keypad_page2": strings.KEYPAD_PAGE2,
        "keypad_page1": strings.KEYPAD_PAGE1,
        "keypad_piecewise": strings.KEYPAD_PIECEWISE,
    }


class _Page(QtWebEngineCore.QWebEnginePage):
    """A page that never leaves the local scheme."""

    def acceptNavigationRequest(  # noqa: N802 - Qt method
        self, url: QtCore.QUrl, _type: object, _is_main_frame: bool
    ) -> bool:
        return url.scheme() == web_scheme.SCHEME


class _Bridge(QtCore.QObject):
    """The single QWebChannel object: every JS message is a slot here.

    ``@Slot`` is required: QWebChannel shows the page only the methods
    registered with Qt, a plain Python method would not exist in JS."""

    def __init__(self, panel: "WebPanel") -> None:
        super().__init__(panel)
        self._panel = panel

    @QtCore.Slot()
    def ready(self) -> None:
        self._panel._on_page_ready()

    @QtCore.Slot(int, int, str)
    def changed(self, id: int, rev: int, latex: str) -> None:
        self._panel._on_changed(int(id), int(rev), latex)

    @QtCore.Slot(int, int, str)
    def changed_text(self, id: int, rev: int, text: str) -> None:
        self._panel._on_changed_text(int(id), int(rev), text)

    @QtCore.Slot(int)
    def enter(self, id: int) -> None:
        self._panel._on_enter(int(id))

    @QtCore.Slot(int)
    def backspace_empty(self, id: int) -> None:
        self._panel._on_backspace_empty(int(id))

    @QtCore.Slot(int)
    def remove(self, id: int) -> None:
        self._panel._on_remove(int(id))

    @QtCore.Slot(int, str)
    def move(self, id: int, direction: str) -> None:
        self._panel._on_move(int(id), str(direction))

    @QtCore.Slot(int)
    def focused(self, id: int) -> None:
        self._panel._on_focused(int(id))

    @QtCore.Slot(int)
    def toggle(self, id: int) -> None:
        self._panel._on_toggle(int(id))

    @QtCore.Slot(int)
    def blur_text(self, id: int) -> None:
        self._panel._on_blur_text(int(id))

    @QtCore.Slot(str)
    def command(self, name: str) -> None:
        self._panel._on_command(str(name))

    @QtCore.Slot(int, str)
    def paste(self, id: int, text: str) -> None:
        self._panel._on_paste(int(id), str(text))

    # -- phase 13c: sliders -----------------------------------------------------

    @QtCore.Slot(int, float, str)
    def slider(self, id: int, value: float, phase: str) -> None:
        self._panel._on_slider(int(id), float(value), str(phase))

    @QtCore.Slot(int, str, str)
    def slider_limits(self, id: int, field: str, text: str) -> None:
        self._panel._on_slider_limits(int(id), str(field), str(text))

    @QtCore.Slot(int, bool)
    def slider_play(self, id: int, playing: bool) -> None:
        self._panel._on_slider_play(int(id), bool(playing))

    @QtCore.Slot(int, str)
    def slider_mode(self, id: int, mode: str) -> None:
        self._panel._on_slider_mode(int(id), str(mode))

    @QtCore.Slot(int, float)
    def slider_speed(self, id: int, speed: float) -> None:
        self._panel._on_slider_speed(int(id), float(speed))

    @QtCore.Slot(str)
    def reorder(self, ids: str) -> None:
        self._panel._on_reorder(str(ids))

    # -- phase 13c: row options, residuals, create-slider ---------------------

    @QtCore.Slot(int, str, str)
    def t_range(self, id: int, lo: str, hi: str) -> None:
        self._panel._on_t_range(int(id), str(lo), str(hi))

    @QtCore.Slot(int, str, str, str, str)
    def uv_range(self, id: int, u_min: str, u_max: str,
                 v_min: str, v_max: str) -> None:
        self._panel._on_uv_range(int(id), str(u_min), str(u_max),
                                 str(v_min), str(v_max))

    @QtCore.Slot(int, bool, bool)
    def surface_options(self, id: int, mesh: bool, colormap: bool) -> None:
        self._panel._on_surface_options(int(id), bool(mesh), bool(colormap))

    @QtCore.Slot(int, str)
    def label(self, id: int, text: str) -> None:
        self._panel._on_label(int(id), str(text))

    @QtCore.Slot(int, str, bool, bool)
    def point_options(self, id: int, shape: str, join: bool, fill: bool) -> None:
        self._panel._on_point_options(int(id), str(shape), bool(join), bool(fill))

    @QtCore.Slot(int)
    def residuals(self, id: int) -> None:
        self._panel._on_residuals(int(id))

    @QtCore.Slot(int, str)
    def create_slider(self, id: int, name: str) -> None:
        self._panel.create_slider.emit(int(id), str(name))

    @QtCore.Slot(int)
    def create_slider_all(self, id: int) -> None:
        self._panel.create_slider.emit(int(id), None)

    @QtCore.Slot(int, int, int)
    def style_menu(self, id: int, x: int, y: int) -> None:
        self._panel._on_style_menu(int(id), int(x), int(y))

    # -- phase 13c: tables ------------------------------------------------------

    @QtCore.Slot(int, int, int, str)
    def table_cell(self, id: int, row: int, col: int, text: str) -> None:
        self._panel._on_table_cell(int(id), int(row), int(col), str(text))

    @QtCore.Slot(int, int, int, str)
    def table_paste(self, id: int, row: int, col: int, text: str) -> None:
        self._panel._on_table_paste(int(id), int(row), int(col), str(text))

    @QtCore.Slot(int)
    def table_add_row(self, id: int) -> None:
        self._panel._on_table_add_row(int(id))

    @QtCore.Slot(int)
    def table_add_column(self, id: int) -> None:
        self._panel._on_table_add_column(int(id))

    @QtCore.Slot(int, int)
    def table_remove_row(self, id: int, row: int) -> None:
        self._panel._on_table_remove_row(int(id), int(row))

    @QtCore.Slot(int, int)
    def table_remove_column(self, id: int, col: int) -> None:
        self._panel._on_table_remove_column(int(id), int(col))

    @QtCore.Slot(int, int, str, str)
    def table_column_options(self, id: int, column_id: int,
                             plot: str, lock: str) -> None:
        self._panel._on_table_column_options(
            int(id), int(column_id), str(plot), str(lock)
        )


class WebPanel(QtWidgets.QWidget):
    """The visual panel: signals and methods of :class:`PanelApi`."""

    # -- PanelApi signals ------------------------------------------------------

    text_changed = QtCore.Signal(int, str)
    line_enter = QtCore.Signal(int)
    lines_pasted = QtCore.Signal(int, list)  # id, list[str]
    line_backspace_empty = QtCore.Signal(int)
    line_delete = QtCore.Signal(int)
    visibility_toggled = QtCore.Signal(int)
    style_requested = QtCore.Signal(int)
    style_applied = QtCore.Signal(int, object)  # LineStyle
    create_slider = QtCore.Signal(int, object)
    order_changed = QtCore.Signal(list)
    slider_value = QtCore.Signal(int, float)
    slider_limits = QtCore.Signal(int)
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
    #: Emitted *before* a table cell changes (phase 13c): the controller
    #: snapshots the document here, so the first edit can be undone.
    table_will_change = QtCore.Signal(int)
    regression_residuals = QtCore.Signal(int)
    latex_invalid = QtCore.Signal(int, str, str)  # (id, latex, message)

    edits_latex = True  # unfinished formulas stay in the field

    # -- extras used by the main window only ----------------------------------

    #: "undo" / "redo" typed inside a field: the application history.
    command = QtCore.Signal(str)
    #: The page never answered (timeout) or the web process died.
    web_failed = QtCore.Signal(str)

    def __init__(
        self,
        document: Document | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._ready = False
        self._pending: list[str] = []
        self._order: list[int] = []
        self._rev: dict[int, int] = {}
        #: Per row, the document state ``(text, latex)`` its field shows.
        self._synced: dict[int, tuple[str, str | None]] = {}
        #: Per row, the content of the field and whether it is plain text.
        self._content: dict[int, str] = {}
        self._plain: dict[int, bool] = {}
        self._info: dict[int, tuple[str, bool]] = {}
        self._invalid: dict[int, tuple[str, str]] = {}
        self._invalid_timers: dict[int, QtCore.QTimer] = {}
        self._last_focus: int | None = None
        self._focused_id: int | None = None
        self._theme = "light"
        # -- phase 13c ---------------------------------------------------------
        #: Per row, the document ``SliderSpec`` (the object itself: the
        #: limits edited on the page are written into it, like the text panel).
        self._specs: dict[int, SliderSpec] = {}
        self._decimals: dict[int, int] = {}
        self._slider_values: dict[int, float | None] = {}
        #: Cached row state, so ``sync_rows`` can push everything back.
        self._options_state: dict[int, dict[str, object]] = {}
        self._reg_state: dict[int, dict[str, object] | None] = {}
        self._missing: dict[int, tuple[str, ...]] = {}
        #: Position (page pixels) the page asked for the style popup.
        self._style_pos: dict[int, tuple[int, int]] = {}
        self._popups: dict[int, StylePopup] = {}
        #: Tables: the document items (edited through ``core.table_ops``),
        #: the last errors and a revision bumped at every push.
        self._document = document
        self._table_items: dict[int, TableItem] = {}
        self._table_errors: dict[
            int, tuple[dict[int, str], dict[tuple[int, int], str]]
        ] = {}
        self._table_rev: dict[int, int] = {}
        self._fallback_column_id = 1_000_000_000

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Children are deleted in creation order and the page belongs to
        # the view: this way it goes before its profile, as Qt requires.
        self._view = QtWebEngineWidgets.QWebEngineView(self)
        # An off-the-record profile: nothing is ever written to disk.
        profile_type = QtWebEngineCore.QWebEngineProfile
        self._profile = profile_type(self)
        self._profile.setPersistentCookiesPolicy(
            profile_type.PersistentCookiesPolicy.NoPersistentCookies
        )
        self._profile.setHttpCacheType(profile_type.HttpCacheType.MemoryHttpCache)
        # Keep the handler and the interceptor alive: the profile does
        # not take ownership of them.  Downloads need nothing: Qt cancels
        # the ones nobody accepts.
        self._scheme_handler = web_scheme.make_scheme_handler()
        self._network_blocker = web_scheme.make_network_blocker()
        self._profile.installUrlSchemeHandler(
            web_scheme.SCHEME.encode("ascii"), self._scheme_handler
        )
        self._profile.setUrlRequestInterceptor(self._network_blocker)

        self._page = _Page(self._profile, self._view)
        self._page.renderProcessTerminated.connect(self._on_process_terminated)
        self._page.loadFinished.connect(self._on_load_finished)
        self._view.setPage(self._page)
        # No browser context menu.
        self._view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.NoContextMenu)
        layout.addWidget(self._view)

        self._bridge = _Bridge(self)
        self._channel = QtWebChannel.QWebChannel(self)
        self._channel.registerObject("bridge", self._bridge)
        self._page.setWebChannel(self._channel)

        self._ready_timer = QtCore.QTimer(self)
        self._ready_timer.setSingleShot(True)
        self._ready_timer.setInterval(READY_TIMEOUT_MS)
        self._ready_timer.timeout.connect(self._fail)
        self._ready_timer.start()
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._dispose)
        self._page.load(
            QtCore.QUrl(f"{web_scheme.SCHEME}://{web_scheme.HOST}/index.html")
        )

    def _fail(self) -> None:
        self._ready_timer.stop()
        self.web_failed.emit(strings.WEB_FAILED_TEXT)

    def _dispose(self) -> None:
        """Application closing: the page must go before its profile."""
        self._ready = False
        self._page.deleteLater()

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
        self._send("config", {
            "shortcuts": inline_shortcuts(),
            "theme": self._theme,
            "labels": _config_labels(),
        })
        for script in self._pending:
            self._page.runJavaScript(script)
        self._pending.clear()

    def _on_process_terminated(self, status: object, _code: int) -> None:
        if getattr(status, "name", "") == "NormalTerminationStatus":
            return  # the page is being destroyed: not a failure
        self._fail()

    def _on_load_finished(self, ok: bool) -> None:
        if not ok and not self._ready:
            self._fail()

    def theme(self, name: str) -> None:
        """Light / dark theme (from ``ui/theme.py`` colors)."""
        self._theme = name
        if self._ready:
            self._send("theme", name)

    # -- PanelApi: structure -----------------------------------------------------

    def sync_rows(self, items: list[Item]) -> None:
        self._order = [item.id for item in items]
        alive = set(self._order)
        # Tables never touch ``_rev``: the cleanup walks every store.
        known = set(self._rev) | set(self._table_items) | set(self._specs)
        for gone in [i for i in known if i not in alive]:
            self._cancel_invalid(gone)
            for store in (self._rev, self._synced, self._content,
                          self._plain, self._info, self._specs,
                          self._decimals, self._slider_values,
                          self._options_state, self._reg_state,
                          self._missing, self._style_pos):
                store.pop(gone, None)
            popup = self._popups.pop(gone, None)
            if popup is not None:
                popup.deleteLater()
            for store in (self._table_items, self._table_errors, self._table_rev):
                store.pop(gone, None)
        if self._last_focus not in alive:
            self._last_focus = None
        if self._focused_id not in alive:
            self._focused_id = None
        self._send("load", [self._item_payload(item) for item in items])

    def focus_row(self, id: int) -> None:
        self._view.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self._send("focus", id)

    def last_focus(self) -> int | None:
        return self._last_focus

    def focused_id(self) -> int | None:
        return self._focused_id

    # -- payload building ----------------------------------------------------------

    @staticmethod
    def _content_for(text: str, latex: str | None) -> tuple[str, bool]:
        """``(content, plain)`` of a document row: LaTeX for the MathLive
        field, or the raw text when it does not parse (plain input)."""
        if latex is not None:
            return latex, False
        try:
            return to_latex(parse(text)), False
        except MathError:
            return text, True

    def _rewrite(self, id: int, text: str, latex: str | None) -> None:
        """The document row changed from outside the field: new content
        and a newer revision, so the page accepts it."""
        self._cancel_invalid(id)
        self._synced[id] = (text, latex)
        self._set_content(id, *self._content_for(text, latex))

    def _set_content(self, id: int, content: str, plain: bool) -> None:
        self._content[id] = content
        self._plain[id] = plain
        self._rev[id] = self._rev.get(id, 0) + 1

    def _content_fields(self, id: int) -> dict[str, object]:
        return {
            "rev": self._rev[id],
            "content": self._content[id],
            "plain": self._plain[id],
        }

    def _item_payload(self, item: Item) -> dict[str, object]:
        if isinstance(item, TableItem):
            self._table_items[item.id] = item
            return {
                "id": item.id,
                "kind": "table",
                "table": self._table_payload(item.id),
            }
        assert isinstance(item, ExpressionItem)
        if item.id in self._specs and item.slider is not None:
            self._specs[item.id] = item.slider  # a new object after an undo
        if self._synced.get(item.id) != (item.text, item.latex):
            self._rewrite(item.id, item.text, item.latex)
        info, is_error = self._info.get(item.id, ("", False))
        payload: dict[str, object] = {
            "id": item.id,
            "kind": "expr",
            **self._content_fields(item.id),
            "visible": item.style.visible,
            "color": item.style.color,
            "info": info,
            "error": is_error,
        }
        # Everything the controller pushes row by row is cached, so a
        # full sync (undo, file, switching panels) carries it all back.
        # The empty ones travel too, or the page would keep the old block.
        payload["slider"] = self._slider_payload(item.id)
        payload["regression"] = self._reg_state.get(item.id)
        payload["missing"] = list(self._missing.get(item.id, ()))
        if item.id in self._options_state:
            payload["options"] = self._options_state[item.id]
        return payload

    # -- PanelApi: per-row updates ---------------------------------------------------

    def set_text(self, id: int, text: str) -> None:
        """The controller wrote the row from outside (slider, dragged
        point, cleared row): push the new content."""
        self._rewrite(id, text, None)
        self._send("patch", id, self._content_fields(id))

    def set_info(self, id: int, text: str, is_error: bool,
                 missing: tuple[str, ...]) -> None:
        if (self._info.get(id) == (text, is_error)
                and self._missing.get(id, ()) == tuple(missing)):
            return  # a dragged slider refreshes every row: send the changes
        self._info[id] = (text, is_error)
        if missing:
            self._missing[id] = missing
        else:
            self._missing.pop(id, None)
        self._send("patch", id, {
            "info": text,
            "error": is_error,
            "missing": list(missing),
        })

    def set_style(self, id: int, style: LineStyle) -> None:
        # Only what the phase shows: the show/hide dot and its color.
        self._send("patch", id, {"visible": style.visible, "color": style.color})

    def set_slider(self, id: int, spec: SliderSpec | None,
                   value: float | None = None) -> None:
        if spec is None:
            self._specs.pop(id, None)
            self._decimals.pop(id, None)
            self._slider_values.pop(id, None)
            self._send("patch", id, {"slider": None})
            return
        self._specs[id] = spec
        self._decimals[id] = slider_math.suggest_decimals(
            slider_math.travel(spec), spec.step
        )
        if value is not None:
            self._slider_values[id] = value
        self._send("patch", id, {"slider": self._slider_payload(id)})

    def _slider_payload(self, id: int) -> dict[str, object] | None:
        """The slider block of a row: the page draws the track from these
        numbers with the same functions the text panel uses."""
        spec = self._specs.get(id)
        if spec is None:
            return None
        decimals = self._decimals.get(id, 3)
        payload: dict[str, object] = {
            "min": spec.min,
            "max": spec.max,
            "step": spec.step,
            "mode": spec.mode,
            "speed": spec.speed,
            "playing": spec.playing,
            "decimals": decimals,
            "divisions": slider_math.divisions(spec),
        }
        value = self._slider_values.get(id)
        if value is not None:
            payload["value"] = value
        return payload

    def set_options(self, id: int, t_range: tuple[str, str] | None = None,
                    label: str | None = None,
                    point: tuple[str, bool, bool] | None = None,
                    t_hint: tuple[str, str] = ("0", "1"),
                    surface: tuple[str, str, str, str, bool, bool] | None = None) -> None:
        """Same groups and conditions as ``ExpressionRow.set_options``: a
        group arrives as ``None`` when it must hide (phase 13c)."""
        state: dict[str, object] = {
            "t": list(t_range) if t_range is not None else None,
            "t_hint": list(t_hint),
            "label": label,
            "point": (
                {"shape": point[0], "join": point[1], "fill": point[2]}
                if point is not None else None
            ),
            "surface": None,
        }
        self._options_state[id] = state
        self._send("patch", id, {"options": state})

    def set_surface_options(self, id: int, u_min: str, u_max: str,
                            v_min: str, v_max: str,
                            mesh: bool, colormap: bool) -> None:
        state = self._options_state.setdefault(id, {})
        surface = {
            "umin": u_min, "umax": u_max, "vmin": v_min, "vmax": v_max,
            "mesh": mesh, "colormap": colormap,
        }
        state["surface"] = surface
        self._send("patch", id, {"options": {"surface": surface}})

    def set_regression(self, id: int, text: str, is_error: bool,
                       show_button: bool) -> None:
        state = (
            None if not text else
            {"text": text, "error": is_error, "button": show_button}
        )
        if self._reg_state.get(id) == state:
            return
        self._reg_state[id] = state
        self._send("patch", id, {"regression": state})

    def set_table_errors(self, id: int, header_errors: dict[int, str],
                         cell_errors: dict[tuple[int, int], str]) -> None:
        self._table_errors[id] = (dict(header_errors), dict(cell_errors))
        self._send("patch", id, {"tableErrors": {
            "header": {str(key): value for key, value in header_errors.items()},
            "cells": {
                f"{col}:{row}": value
                for (col, row), value in cell_errors.items()
            },
        }})

    def _table_payload(self, id: int) -> dict[str, object]:
        """The whole table, revision bumped: the page replaces its copy."""
        item = self._table_items[id]
        self._table_rev[id] = self._table_rev.get(id, 0) + 1
        header_errors, cell_errors = self._table_errors.get(id, ({}, {}))
        return table_ops.table_payload(item, header_errors, cell_errors,
                                       self._table_rev[id])

    def _column_id(self) -> int:
        """Ids of the new columns: the document generates them, so they
        never clash with the ones it will hand out later."""
        if self._document is not None:
            return self._document.new_column_id()
        self._fallback_column_id += 1
        return self._fallback_column_id

    def open_style(self, id: int, style: LineStyle) -> None:
        """The existing Qt ``StylePopup`` (phase 13c), at the position the
        page reported with ``style_menu``; never rewritten in HTML."""
        old = self._popups.pop(id, None)
        if old is not None:
            old.deleteLater()
        popup = StylePopup(self, style)
        popup.applied.connect(lambda s, i=id: self.style_applied.emit(i, s))
        self._popups[id] = popup
        x, y = self._style_pos.pop(id, (40, 40))
        point = self._view.mapToGlobal(QtCore.QPoint(x, y))
        popup.show_at(point)

    def format_slider(self, id: int, value: float) -> str:
        return slider_math.fmt(value, self._decimals.get(id, 3))

    def set_slider_playing(self, id: int, playing: bool) -> None:
        spec = self._specs.get(id)
        if spec is None:
            return
        spec.playing = playing
        self._send("patch", id, {"slider": {"playing": playing}})

    def move_slider(self, id: int, value: float) -> None:
        """Playback: the page ignores it while the user holds the handle."""
        if id not in self._specs:
            return
        self._slider_values[id] = value
        self._send("patch", id, {"slider": {"value": value}})

    def refresh_table(self, id: int) -> None:
        """Repaint a table row after cells were written from the outside
        (a point dragged on the canvas lands in the cells)."""
        if id in self._table_items:
            self._send("patch", id, {"table": self._table_payload(id)})

    # -- JS → Python ------------------------------------------------------------------

    def _on_changed(self, id: int, rev: int, latex: str) -> None:
        if rev < self._rev.get(id, 0):
            return  # typed before a rewrite that the page is about to show
        self._rev[id] = rev
        self._content[id] = latex
        self._cancel_invalid(id)
        try:
            text = to_text(parse_latex(latex))
        except MathError as error:
            # Unfinished formula: the previous curve stays for one second,
            # then the row goes into error (phase 13b).
            self._schedule_invalid(id, latex, error.message)
            return
        self._synced[id] = (text, None)
        self.text_changed.emit(id, text)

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
        pending = self._invalid.get(id)
        self._cancel_invalid(id)
        if pending is not None:
            latex, message = pending
            self._synced[id] = (self._synced.get(id, ("", None))[0], latex)
            self.latex_invalid.emit(id, latex, message)

    def flush(self) -> None:
        """Hand over the unfinished formulas now, without the one-second
        wait: before saving, undoing or leaving the row."""
        for id in list(self._invalid):
            self._fire_invalid(id)

    def _cancel_invalid(self, id: int) -> None:
        self._invalid.pop(id, None)
        timer = self._invalid_timers.pop(id, None)
        if timer is not None:
            timer.stop()

    def _on_changed_text(self, id: int, rev: int, text: str) -> None:
        """A plain ``<input>`` row (its text does not parse) was typed in."""
        if rev < self._rev.get(id, 0):
            return
        self._rev[id] = rev
        self._content[id] = text
        self._synced[id] = (text, None)
        self.text_changed.emit(id, text)

    def _on_blur_text(self, id: int) -> None:
        """A plain ``<input>`` lost the focus: if its text parses now, the
        row turns back into a MathLive field."""
        if not self._plain.get(id):
            return
        content, plain = self._content_for(self._content.get(id, ""), None)
        if plain:
            return
        self._set_content(id, content, False)
        self._send("patch", id, self._content_fields(id))

    def _on_paste(self, id: int, text: str) -> None:
        """Plain text pasted into a field: when the text parser reads it,
        the page inserts its LaTeX at the cursor; when it does not, MathLive
        inserts the text as it is.  The field then reports the change.
        Of several lines only the first one goes into the field: the
        controller makes a new row for each of the others."""
        lines = pasted_lines(text)
        if not lines:
            return
        first = lines[0]
        if self._plain.get(id):
            fields = {"insert": first}
        else:
            try:
                fields = {"insert": to_latex(parse(first)), "format": "latex"}
            except MathError:
                fields = {"insert": first, "format": "auto"}
        self._send("patch", id, fields)
        if len(lines) > 1:
            self.flush()
            self.lines_pasted.emit(id, lines[1:])

    def _on_enter(self, id: int) -> None:
        self.flush()
        self.line_enter.emit(id)

    def _on_backspace_empty(self, id: int) -> None:
        self.line_backspace_empty.emit(id)

    def _on_remove(self, id: int) -> None:
        self.flush()
        self.line_delete.emit(id)

    def _on_command(self, name: str) -> None:
        self.flush()
        self.command.emit(name)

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
            self.flush()

    def _on_toggle(self, id: int) -> None:
        self.visibility_toggled.emit(id)

    # -- phase 13c: slider messages -------------------------------------------

    def _on_slider(self, id: int, value: float, phase: str) -> None:
        """One drag is one undo step: ``inizio`` opens it (the controller
        snapshots), ``mossa`` carries a value, ``fine`` closes it.  The
        page sends ``inizio`` at the first movement, not at the click."""
        if phase == "inizio":
            self.slider_drag.emit(id, True)
        elif phase == "mossa":
            self._slider_values[id] = value
            self.slider_value.emit(id, value)
        elif phase == "fine":
            self.slider_drag.emit(id, False)

    def _on_slider_limits(self, id: int, field: str, text: str) -> None:
        spec = self._specs.get(id)
        if spec is None:
            return
        decimals = self._decimals.get(id, 3)
        accepted, _echo = slider_math.edit_limits(spec, field, text, decimals)
        self._decimals[id] = slider_math.suggest_decimals(
            slider_math.travel(spec), spec.step
        )
        # The canonical payload carries the echoed text and the new
        # decimals back to the page.
        self._send("patch", id, {"slider": self._slider_payload(id)})
        if field == "step" and not accepted:
            return
        self.slider_limits.emit(id)

    def _on_slider_play(self, id: int, playing: bool) -> None:
        self.slider_play.emit(id, playing)

    def _on_slider_mode(self, id: int, mode: str) -> None:
        self.slider_mode.emit(id, mode)

    def _on_slider_speed(self, id: int, speed: float) -> None:
        self.slider_speed.emit(id, min(max(speed, 0.1), 20.0))

    def _on_t_range(self, id: int, lo: str, hi: str) -> None:
        self.t_range_changed.emit(id, lo, hi)

    def _on_uv_range(self, id: int, u_min: str, u_max: str,
                     v_min: str, v_max: str) -> None:
        self.uv_range_changed.emit(id, u_min, u_max, v_min, v_max)

    def _on_surface_options(self, id: int, mesh: bool, colormap: bool) -> None:
        self.surface_options_changed.emit(id, mesh, colormap)

    def _on_label(self, id: int, text: str) -> None:
        self.label_changed.emit(id, text)

    def _on_point_options(self, id: int, shape: str,
                          join: bool, fill: bool) -> None:
        self.point_options_changed.emit(id, shape, join, fill)

    def _on_residuals(self, id: int) -> None:
        self.regression_residuals.emit(id)

    def _on_style_menu(self, id: int, x: int, y: int) -> None:
        """Right click or long press on the dot: remember where the page
        is, then ask the controller (it answers with ``open_style``)."""
        self._style_pos[id] = (x, y)
        self.style_requested.emit(id)

    # -- phase 13c: table messages ---------------------------------------------
    # Every edit goes through ``core.table_ops`` (the same functions the
    # text panel uses) and announces itself with ``table_will_change``
    # *before* the document changes, so the undo snapshot is the old one.

    def _table_mutate(self, id: int, mutate: Callable[[], None]) -> None:
        item = self._table_items.get(id)
        if item is None:
            return
        self.table_will_change.emit(id)
        mutate()
        self.table_changed.emit(id)

    def _on_table_cell(self, id: int, row: int, col: int, text: str) -> None:
        item = self._table_items.get(id)
        if item is None or text == table_ops.cell_text(item, row, col):
            return  # nothing changes: no undo step

        def mutate() -> None:
            accepted, structure = table_ops.edit_cell(
                item, row, col, text, self._column_id
            )
            if not accepted or structure:
                # the page already shows what it sent, unless the edit
                # was refused or a spare row/column became real
                self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_paste(self, id: int, row: int, col: int, text: str) -> None:
        grid = table_ops.parse_paste(text)
        item = self._table_items.get(id)
        if not grid or item is None:
            return

        def mutate() -> None:
            table_ops.paste_grid(item, grid, row, col, self._column_id)
            self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_add_row(self, id: int) -> None:
        item = self._table_items.get(id)
        if item is None or len(item.rows) >= table_ops.MAX_TABLE_ROWS:
            return  # the limit: no snapshot for a change that cannot happen

        def mutate() -> None:
            if table_ops.add_row(item):
                self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_add_column(self, id: int) -> None:
        item = self._table_items.get(id)
        if item is None:
            return

        def mutate() -> None:
            table_ops.add_column(item, self._column_id)
            self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_remove_row(self, id: int, row: int) -> None:
        item = self._table_items.get(id)
        if item is None or not item.rows:
            return  # nothing to delete: no undo step

        def mutate() -> None:
            table_ops.remove_row(item, row)
            self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_remove_column(self, id: int, col: int) -> None:
        item = self._table_items.get(id)
        if item is None or len(item.columns) <= 1:
            return  # a table keeps at least one column

        def mutate() -> None:
            table_ops.remove_column(item, col)
            self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_table_column_options(self, id: int, column_id: int,
                                 plot: str, lock: str) -> None:
        item = self._table_items.get(id)
        if item is None:
            return
        column = next((c for c in item.columns if c.id == column_id), None)
        if column is None or (column.plot == plot and column.lock == lock):
            return  # nothing changes: no undo step

        def mutate() -> None:
            if table_ops.set_column_options(item, column_id, plot, lock):
                self._send("patch", id, {"table": self._table_payload(id)})

        self._table_mutate(id, mutate)

    def _on_reorder(self, ids_json: str) -> None:
        """The page finished a drag: one message with the whole new order."""
        try:
            ids = [int(one) for one in json.loads(ids_json)]
        except (ValueError, TypeError):
            return
        if not ids or sorted(ids) != sorted(self._order):
            return  # not the rows of this document: ignore
        if ids == self._order:
            return  # dropped where it was: no undo step
        self._order = ids
        self.order_changed.emit(ids)
