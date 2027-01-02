"""The contract between the controllers and the expression panel (phase 13b).

``Controller`` and ``Controller3D`` only ever talk to the panel through
this interface, so the text panel (:class:`~.expression_panel.ExpressionPanel`)
and the visual web panel (:class:`~.web_panel.WebPanel`) are interchangeable.
The controllers never touch a row widget: everything they need is a method
or a signal below.

Signal signatures (arguments after the row id) match the ones the
controllers connect in ``Controller._wire``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PySide6 import QtCore

from ..core.document import Item, LineStyle, SliderSpec


def pasted_lines(text: str) -> list[str]:
    """The lines of a pasted text, without the blank ones."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@runtime_checkable
class PanelApi(Protocol):
    """Everything the controllers use from an expression panel."""

    # -- signals emitted towards the controller -----------------------------

    text_changed: QtCore.SignalInstance  # (id, text)
    line_enter: QtCore.SignalInstance  # (id)
    #: Several lines were pasted into a row: the panel inserts the first
    #: one, the others become new rows below it.
    lines_pasted: QtCore.SignalInstance  # (id, list[str])
    line_backspace_empty: QtCore.SignalInstance  # (id)
    line_delete: QtCore.SignalInstance  # (id)
    visibility_toggled: QtCore.SignalInstance  # (id)
    style_requested: QtCore.SignalInstance  # (id)
    style_applied: QtCore.SignalInstance  # (id, LineStyle)
    create_slider: QtCore.SignalInstance  # (id, name or None)
    order_changed: QtCore.SignalInstance  # (list[int])
    slider_value: QtCore.SignalInstance  # (id, float)
    #: The slider limits were edited; they are already in the row's
    #: ``SliderSpec``, so the controller never reads the widget.
    slider_limits: QtCore.SignalInstance  # (id)
    slider_play: QtCore.SignalInstance  # (id, bool)
    slider_mode: QtCore.SignalInstance  # (id, str)
    slider_speed: QtCore.SignalInstance  # (id, float)
    slider_drag: QtCore.SignalInstance  # (id, bool)
    t_range_changed: QtCore.SignalInstance  # (id, str, str)
    uv_range_changed: QtCore.SignalInstance  # (id, str, str, str, str)
    surface_options_changed: QtCore.SignalInstance  # (id, bool, bool)
    label_changed: QtCore.SignalInstance  # (id, str)
    point_options_changed: QtCore.SignalInstance  # (id, str, bool, bool)
    table_changed: QtCore.SignalInstance  # (id)
    #: Emitted *before* the table changes (phase 13c): the controller
    #: records the undo snapshot here, not after the edit.
    table_will_change: QtCore.SignalInstance  # (id)
    regression_residuals: QtCore.SignalInstance  # (id)
    #: An unfinished LaTeX formula (phase 13b): emitted only by the web
    #: panel, one second after the formula stopped parsing.
    latex_invalid: QtCore.SignalInstance  # (id, latex, message)

    #: True when the panel can show ``ExpressionItem.latex``; with False
    #: the controller drops unfinished formulas and keeps the valid text.
    edits_latex: bool

    # -- structure -------------------------------------------------------------

    def sync_rows(self, items: list[Item]) -> None: ...
    def focus_row(self, id: int) -> None: ...

    # -- focus tracking ----------------------------------------------------------

    def last_focus(self) -> int | None:
        """Id of the row whose editor had focus most recently."""
        ...

    def focused_id(self) -> int | None:
        """Id of the row that has focus right now, ``None`` when no row does."""
        ...

    # -- per-row updates ------------------------------------------------------------

    def set_text(self, id: int, text: str) -> None: ...
    def set_info(self, id: int, text: str, is_error: bool,
                 missing: tuple[str, ...]) -> None: ...
    def set_style(self, id: int, style: LineStyle) -> None: ...
    def set_slider(self, id: int, spec: SliderSpec | None,
                   value: float | None = None) -> None: ...
    def set_options(self, id: int, t_range: tuple[str, str] | None = None,
                    label: str | None = None,
                    point: tuple[str, bool, bool] | None = None,
                    t_hint: tuple[str, str] = ("0", "1"),
                    surface: tuple[str, str, str, str, bool, bool] | None = None) -> None: ...
    def set_surface_options(self, id: int, u_min: str, u_max: str,
                            v_min: str, v_max: str,
                            mesh: bool, colormap: bool) -> None: ...
    def set_regression(self, id: int, text: str, is_error: bool,
                       show_button: bool) -> None: ...
    def set_table_errors(self, id: int, header_errors: dict[int, str],
                         cell_errors: dict[tuple[int, int], str]) -> None: ...

    # -- widgets the controller must not reach into ----------------------------------

    def open_style(self, id: int, style: LineStyle) -> None:
        """Open the style popup of a row (the visual panel opens the Qt
        ``StylePopup`` at the position the page reported)."""
        ...

    def format_slider(self, id: int, value: float) -> str:
        """Text of a slider value with the row's own precision."""
        ...

    def set_slider_playing(self, id: int, playing: bool) -> None: ...

    def move_slider(self, id: int, value: float) -> None:
        """Playback: move the handle, unless the user is holding it."""
        ...

    def refresh_table(self, id: int) -> None:
        """Repaint a table row after cells were written from the outside."""
        ...