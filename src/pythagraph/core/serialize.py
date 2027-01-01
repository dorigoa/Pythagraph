"""The ``.pygraph`` file format: readable JSON, written atomically.

Layout::

    {"format": "pythagraph", "version": 1, "items": [...],
     "view2d": {...}, "settings": {...}, "next_id": 7, "random_seed": 1}

Numbers are written with Python ``repr`` (JSON's own float format), so no
precision is lost.  ``NaN`` and the infinities are not valid JSON: they
become ``null``.  Items and fields this version does not know are kept in
the document (``reserved``, ``item_extras``, ``foreign_items``) and written
back unchanged, so a file saved by a newer version survives a round trip.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from typing import Any

from .document import (
    Document,
    ExpressionItem,
    GraphSettings,
    LineStyle,
    SliderSpec,
    TableColumn,
    TableItem,
    View2DState,
    View3DState,
)

FORMAT = "pythagraph"
VERSION = 1
SUFFIX = ".pygraph"
FILE_FILTER = "Pythagraph (*.pygraph)"


class SerializeError(Exception):
    """A file the application cannot read; ``message`` is shown to the user."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


_STYLE_KEYS = frozenset(f.name for f in dataclasses.fields(LineStyle))
_SLIDER_KEYS = frozenset(f.name for f in dataclasses.fields(SliderSpec))
_SETTINGS_KEYS = frozenset(f.name for f in dataclasses.fields(GraphSettings))
_VIEW_KEYS = frozenset(f.name for f in dataclasses.fields(View2DState))
_VIEW3D_KEYS = frozenset(f.name for f in dataclasses.fields(View3DState))
_EXPRESSION_KEYS = frozenset(
    {"type", "id", "text", "style", "slider", "t_min", "t_max", "v_min", "v_max",
     "label", "latex"}
)
_TABLE_KEYS = frozenset({"type", "id", "columns", "rows"})


# -- numeric helpers ---------------------------------------------------------


def _number(value: Any, default: float) -> float:
    """JSON value to float: ``null`` (NaN/inf on disk) becomes ``default``."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _text(value: Any, default: str = "") -> str:
    return default if value is None else str(value)


def _clean(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` (JSON ``null``)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


# -- writing ------------------------------------------------------------------


def _style_to_dict(style: LineStyle) -> dict[str, Any]:
    return dataclasses.asdict(style)


def _expression_to_dict(item: ExpressionItem, extras: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "expression",
        "id": int(item.id),
        "text": item.text,
        "style": _style_to_dict(item.style),
        "slider": dataclasses.asdict(item.slider) if item.slider else None,
        "t_min": item.t_min,
        "t_max": item.t_max,
        "v_min": item.v_min,
        "v_max": item.v_max,
        "label": item.label,
    }
    if item.latex is not None:  # phase 13b: unfinished formula, written
        data["latex"] = item.latex  # only when it exists
    data.update(extras)
    return data


def _table_to_dict(item: TableItem, extras: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "table",
        "id": int(item.id),
        "columns": [
            {
                "id": int(col.id),
                "header": col.header,
                "plot": col.plot,
                "lock": col.lock,
                "style": _style_to_dict(col.style),
            }
            for col in item.columns
        ],
        "rows": [list(row) for row in item.rows],
    }
    data.update(extras)
    return data


def dump_payload(doc: Document) -> dict[str, Any]:
    """The JSON-ready dict for ``doc``, unknown parts merged back."""
    items: list[dict[str, Any]] = []
    for item in doc.items:
        extras = doc.item_extras.get(int(item.id), {})
        if isinstance(item, TableItem):
            items.append(_table_to_dict(item, extras))
        else:
            items.append(_expression_to_dict(item, extras))
    items.extend(doc.foreign_items)
    payload: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "items": items,
        "view2d": dataclasses.asdict(doc.view2d),
        "view3d": dataclasses.asdict(doc.view3d),
        "mode": doc.mode,
        "settings": dataclasses.asdict(doc.settings),
        "next_id": int(doc.next_id),
        "random_seed": int(doc.random_seed),
    }
    payload.update(doc.reserved)
    return _clean(payload)


def dump_text(doc: Document, autosave_of: str | None = None) -> str:
    """The whole file as indented JSON; ``autosave_of`` marks backups."""
    payload = dump_payload(doc)
    if autosave_of is not None:
        payload["autosave"] = {"path": autosave_of}
    return json.dumps(payload, ensure_ascii=False, indent=1) + "\n"


def save(doc: Document, path: str, autosave_of: str | None = None) -> None:
    """Write atomically: a temp file in the same folder, then ``os.replace``."""
    text = dump_text(doc, autosave_of)
    folder = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(
        prefix=".pygraph-", suffix=".tmp", dir=folder
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# -- reading ------------------------------------------------------------------


def _style_from_dict(data: Any) -> LineStyle:
    if not isinstance(data, dict):
        return LineStyle()
    known = {k: v for k, v in data.items() if k in _STYLE_KEYS}
    return LineStyle(**known)


def _expression_from_dict(
    data: dict[str, Any], extras_out: dict[int, dict[str, Any]]
) -> ExpressionItem:
    item_id = int(data["id"])
    slider = data.get("slider")
    extras = {k: v for k, v in data.items() if k not in _EXPRESSION_KEYS}
    if extras:
        extras_out[item_id] = extras
    return ExpressionItem(
        id=item_id,
        text=_text(data.get("text", "")),
        style=_style_from_dict(data.get("style")),
        slider=SliderSpec(
            **{k: v for k, v in slider.items() if k in _SLIDER_KEYS}
        )
        if isinstance(slider, dict)
        else None,
        t_min=_num_or_none_text(data.get("t_min")),
        t_max=_num_or_none_text(data.get("t_max")),
        v_min=_num_or_none_text(data.get("v_min")),
        v_max=_num_or_none_text(data.get("v_max")),
        label=_num_or_none_text(data.get("label")),
        latex=_num_or_none_text(data.get("latex")),
    )


def _num_or_none_text(value: Any) -> str | None:
    return None if value is None else str(value)


def _table_from_dict(
    data: dict[str, Any], extras_out: dict[int, dict[str, Any]]
) -> TableItem:
    item_id = int(data["id"])
    extras = {k: v for k, v in data.items() if k not in _TABLE_KEYS}
    if extras:
        extras_out[item_id] = extras
    columns = data.get("columns", [])
    if not isinstance(columns, list):
        raise SerializeError("la tabella ha colonne non valide")
    return TableItem(
        id=item_id,
        columns=[
            TableColumn(
                id=int(col["id"]),
                header=_text(col.get("header", "")),
                plot=_text(col.get("plot", "points"), "points"),
                lock=_text(col.get("lock", "none"), "none"),
                style=_style_from_dict(col.get("style")),
            )
            for col in columns
            if isinstance(col, dict) and "id" in col
        ],
        rows=[
            [str(cell) for cell in row]
            for row in data.get("rows", [])
            if isinstance(row, list)
        ],
    )


def apply_payload(payload: Any, doc: Document) -> str | None:
    """Fill ``doc`` from a parsed file; returns a warning or ``None``.

    Raises :class:`SerializeError` when the file is not a document this
    application can read.  A newer version opens anyway, with a warning.
    """
    if not isinstance(payload, dict):
        raise SerializeError("il file non contiene un documento valido")
    if payload.get("format") != FORMAT:
        raise SerializeError("il file non è un documento Pythagraph")
    warning = None
    version = payload.get("version", 1)
    try:
        version = int(version)
    except (TypeError, ValueError):
        raise SerializeError("numero di versione non valido") from None
    if version > VERSION:
        warning = (
            "Il file è stato salvato da una versione più recente: alcune "
            "funzioni potrebbero non essere visibili."
        )
    raw_items = payload.get("items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        raise SerializeError("l'elenco degli elementi non è valido")

    items: list[ExpressionItem | TableItem] = []
    extras: dict[int, dict[str, Any]] = {}
    foreign: list[dict[str, Any]] = []
    for index, data in enumerate(raw_items):
        if not isinstance(data, dict):
            raise SerializeError(f"elemento numero {index + 1} non valido")
        kind = data.get("type")
        is_table = kind == "table" or (kind is None and "columns" in data)
        if kind not in (None, "expression", "table"):
            foreign.append(data)  # unknown item: kept for the next save
            continue
        if "id" not in data:
            raise SerializeError(f"elemento numero {index + 1} senza identificatore")
        try:
            items.append(
                _table_from_dict(data, extras) if is_table
                else _expression_from_dict(data, extras)
            )
        except (TypeError, ValueError) as error:
            raise SerializeError(
                f"elemento numero {index + 1} non valido ({error})"
            ) from None

    view_data = payload.get("view2d") or {}
    if not isinstance(view_data, dict):
        view_data = {}
    view = View2DState(
        cx=_number(view_data.get("cx"), 0.0),
        cy=_number(view_data.get("cy"), 0.0),
        sx=_number(view_data.get("sx"), 0.02),
        sy=_number(view_data.get("sy"), 0.02),
    )
    if not (math.isfinite(view.sx) and view.sx > 0.0):
        view.sx = 0.02
    if not (math.isfinite(view.sy) and view.sy > 0.0):
        view.sy = 0.02

    view3d = _read_view3d(payload.get("view3d"))
    mode = payload.get("mode") if payload.get("mode") in ("2d", "3d") else "2d"

    settings_data = payload.get("settings") or {}
    if not isinstance(settings_data, dict):
        settings_data = {}
    defaults = dataclasses.asdict(GraphSettings())
    settings_values: dict[str, Any] = {}
    for name, default in defaults.items():
        if name not in _SETTINGS_KEYS or name not in settings_data:
            continue
        value = settings_data[name]
        if isinstance(default, bool) and isinstance(value, bool):
            settings_values[name] = value
        elif isinstance(default, float) and isinstance(value, (int, float)):
            if math.isfinite(float(value)) and float(value) > 0.0:
                settings_values[name] = float(value)
        elif isinstance(default, str) and isinstance(value, str):
            settings_values[name] = value
    if settings_values.get("angle_unit") not in (None, "rad", "deg"):
        settings_values.pop("angle_unit")
    settings = GraphSettings(**settings_values)

    reserved = {
        k: v
        for k, v in payload.items()
        if k not in {"format", "version", "items", "view2d", "view3d", "mode",
                     "settings", "next_id", "random_seed", "autosave"}
    }
    try:
        next_id = int(payload.get("next_id", 1))
        random_seed = int(payload.get("random_seed", 1))
    except (TypeError, ValueError):
        raise SerializeError("contatori del documento non validi") from None
    if items:
        next_id = max(next_id, max(_max_id(item) for item in items) + 1)

    fresh = Document(
        items=items,  # type: ignore[arg-type]
        view2d=view,
        view3d=view3d,
        mode=mode,
        next_id=next_id,
        random_seed=random_seed,
        settings=settings,
        reserved=reserved,
        item_extras=extras,
        foreign_items=foreign,
    )
    doc.adopt(fresh)
    return warning


def _read_view3d(view_data: Any) -> View3DState:
    """Camera and box limits from a file; bad numbers fall back to defaults."""
    base = View3DState()
    if not isinstance(view_data, dict):
        return base
    view = View3DState(
        xmin=_number(view_data.get("xmin"), base.xmin),
        xmax=_number(view_data.get("xmax"), base.xmax),
        ymin=_number(view_data.get("ymin"), base.ymin),
        ymax=_number(view_data.get("ymax"), base.ymax),
        zmin=_number(view_data.get("zmin"), base.zmin),
        zmax=_number(view_data.get("zmax"), base.zmax),
        azimuth=_number(view_data.get("azimuth"), base.azimuth),
        elevation=_number(view_data.get("elevation"), base.elevation),
        distance=_number(view_data.get("distance"), base.distance),
    )
    for lo, hi in ((view.xmin, view.xmax), (view.ymin, view.ymax),
                   (view.zmin, view.zmax)):
        if not hi > lo:  # a collapsed axis: whole camera back to defaults
            return base
    if not 0.05 < view.distance < 100.0:
        view.distance = base.distance
    return view


def _max_id(item: Any) -> int:
    if isinstance(item, TableItem):
        return max([item.id] + [col.id for col in item.columns])
    return int(item.id)


def autosave_of(payload: Any) -> str | None:
    """The document path an autosave file was written for, or ``None``."""
    if isinstance(payload, dict):
        info = payload.get("autosave")
        if isinstance(info, dict) and isinstance(info.get("path"), str):
            return info["path"]
    return None


def load(path: str) -> tuple[Document, str | None]:
    """Read a ``.pygraph`` file; returns the document and a warning text."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        raise SerializeError("il file non esiste più") from None
    except json.JSONDecodeError as error:
        raise SerializeError(f"file JSON non valido: {error.msg}") from None
    except OSError as error:
        raise SerializeError(f"impossibile leggere il file: {error.strerror}") from None
    doc = Document()
    warning = apply_payload(payload, doc)
    return doc, warning
