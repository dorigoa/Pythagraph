"""Everything that changes a ``TableItem`` (phase 13c): no widget, no Qt.

Both panels go through these functions, so the spare row and column, the
``MAX_TABLE_ROWS`` limit and the spreadsheet paste behave the same in the
text and in the visual panel.  Row and column indexes here are the ones
of the grids the panels draw: row 0 is the header, a data row ``r`` is
``item.rows[r - 1]``, and one extra empty row and column exist at the
edges for writing new cells.

The column ids of brand-new columns come from a factory (the document
generates them), never from this module.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

from .document import TableItem, TableColumn
from .tables import split_header

#: The grid never grows beyond this many data rows.
MAX_TABLE_ROWS = 10_000

ColumnIDFactory = Callable[[], int]

_DECIMAL_COMMA = re.compile(r"^\s*[+-]?\d+([.,]\d+)?([eE][+-]?\d+)?\s*$")


def parse_paste(text: str) -> list[list[str]]:
    """Spreadsheet clipboard text to a grid of cell strings.

    Separator: tab, else semicolon, else comma.  When the separator is
    not a comma, a decimal comma inside a cell becomes a dot.
    """
    lines = [line for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []
    first = lines[0]
    if "\t" in first:
        sep = "\t"
    elif ";" in first:
        sep = ";"
    elif "," in first:
        sep = ","
    else:
        sep = "\t"
    grid: list[list[str]] = []
    for line in lines:
        if not line.strip():
            grid.append([])
            continue
        parts = line.split(sep)
        if sep != ",":
            parts = [
                part.replace(",", ".") if _DECIMAL_COMMA.match(part) else part
                for part in parts
            ]
        grid.append([part.strip() for part in parts])
    return grid


def looks_numeric(text: str) -> bool:
    try:
        float(text.replace(",", "."))
    except ValueError:
        return False
    return True


def split_csv(text: str) -> tuple[list[str], list[list[str]]]:
    """CSV text to (headers, rows); the first line is a header unless all
    its fields are numbers."""
    grid = parse_paste(text)
    if not grid:
        return [], []
    first = grid[0]
    if first and all(field.strip() and looks_numeric(field) for field in first):
        return [], grid
    return first, grid[1:]


def is_expression_header(text: str) -> bool:
    """True when a header computes the column (a read-only cell)."""
    if not text.strip():
        return False
    kind, _error = split_header(text)
    return kind is not None and kind[0] == "expr"


def add_column(item: TableItem, factory: ColumnIDFactory) -> bool:
    item.add_column(TableColumn(id=factory()))
    return True


def add_row(item: TableItem) -> bool:
    if len(item.rows) >= MAX_TABLE_ROWS:
        return False
    item.rows.append([""] * len(item.columns))
    return True


def remove_row(item: TableItem, row: int) -> bool:
    """Delete the data row at grid row ``row``; the header, the spare row
    or no cell at all (-1) mean the last one.  True when it changed."""
    if not item.rows:
        return False
    del item.rows[row - 1 if 1 <= row <= len(item.rows) else -1]
    return True


def remove_column(item: TableItem, col: int) -> bool:
    """Delete column ``col``; the spare column or no cell at all (-1) mean
    the last one.  A table keeps at least one column."""
    if len(item.columns) <= 1:
        return False
    index = col if 0 <= col < len(item.columns) else len(item.columns) - 1
    del item.columns[index]
    for cells in item.rows:
        del cells[index:index + 1]  # short rows simply miss the cell
    return True


def cell_text(item: TableItem, row: int, col: int) -> str:
    """Text of one grid cell (row 0 is the header); the spare row and
    column are empty."""
    if row < 0 or not 0 <= col < len(item.columns):
        return ""
    if row == 0:
        return item.columns[col].header
    return item.cell(row - 1, col) if row - 1 < len(item.rows) else ""


def edit_cell(
    item: TableItem, row: int, col: int, text: str,
    factory: ColumnIDFactory,
) -> tuple[bool, bool]:
    """Write one grid cell.  Returns ``(accepted, structure_changed)``:
    the spare row or column may have just become real, and then the view
    must rebuild itself.  Row 0 is the header."""
    if row < 0 or col < 0:
        return False, False
    if row == 0:
        if col >= len(item.columns):
            add_column(item, factory)
            item.columns[-1].header = text
            return True, True
        item.columns[col].header = text
        # The name also shows in the column list, and an expression makes
        # the whole column read-only: the view rebuilds itself.
        return True, True
    data_row = row - 1
    structure = False
    if col >= len(item.columns):
        add_column(item, factory)
        structure = True
    if data_row > len(item.rows):
        return False, structure
    if data_row == len(item.rows):
        if not add_row(item):
            return False, structure
        structure = True
    item.set_cell(data_row, col, text)
    return True, structure


def paste_grid(
    item: TableItem, grid: list[list[str]], row0: int, col0: int,
    factory: ColumnIDFactory,
) -> None:
    """Paste a parsed grid at ``(row0, col0)``: onto the header row it
    fills headers first, then data.  Mirrors the old ``TableRow``."""
    if row0 == 0 and grid:  # pasting onto the header row
        for offset, text in enumerate(grid[0]):
            col = col0 + offset
            while col >= len(item.columns):
                add_column(item, factory)
            item.columns[col].header = text
        grid = grid[1:]
        row0 = 1
    for row_offset, parts in enumerate(grid):
        row = row0 - 1 + row_offset  # grid row -> stored row
        if row >= MAX_TABLE_ROWS:
            break
        if row < 0:
            continue
        while len(item.rows) <= row:
            add_row(item)
        for col_offset, text in enumerate(parts):
            col = col0 + col_offset
            while col >= len(item.columns):
                add_column(item, factory)
            item.set_cell(row, col, text)


def set_column_options(item: TableItem, column_id: int,
                       plot: str, lock: str) -> bool:
    """Change the plot mode and the lock of one column; True when the
    document changed."""
    column = next((c for c in item.columns if c.id == column_id), None)
    if column is None or (column.plot == plot and column.lock == lock):
        return False
    column.plot = plot
    column.lock = lock
    return True


def table_payload(
    item: TableItem,
    header_errors: Mapping[int, str],
    cell_errors: Mapping[tuple[int, int], str],
    rev: int,
) -> dict[str, object]:
    """The whole table as JSON for the page: headers (with the read-only
    flag of the computed columns), cells, errors and the row limit.  The
    error keys are strings, because JSON object keys always are."""
    return {
        "rev": rev,
        "columns": [
            {
                "id": column.id,
                "header": column.header,
                "plot": column.plot,
                "lock": column.lock,
                "computed": is_expression_header(column.header),
            }
            for column in item.columns
        ],
        "rows": [list(row) for row in item.rows],
        "errors": {
            "header": {str(key): value for key, value in header_errors.items()},
            "cells": {
                f"{col}:{row}": value
                for (col, row), value in cell_errors.items()
            },
        },
        "max_rows": MAX_TABLE_ROWS,
    }