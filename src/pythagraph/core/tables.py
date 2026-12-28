"""Column values of table items (phase 7).

A column header is either a plain name (``x_1``: the column *is* a list)
or an expression (``x_1^2``: the column is computed and read-only).  Cell
text is an expression too; an empty cell is ``NaN``.  Columns from every
table see each other's names and all workspace symbols, so mutual
references are possible: ``TableEngine`` resolves them lazily and reports
circular dependencies as ``MathError``.

The engine never imports Qt; the workspace feeds it a ``resolve``
provider for names that are not columns.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .ast import Name as NameNode
from .document import TableItem
from .errors import MathError
from .evaluator import Env, evaluate
from .parser import parse
from .values import Value, expect_number, numeric

Provider = Callable[[str], "Value | None"]


@dataclass
class ColumnResult:
    """Outcome of one column for the current document."""

    id: int
    values: np.ndarray | None = None  # (k,) float64, NaN = empty/invalid
    error: MathError | None = None  # header-level failure: column unusable
    cell_errors: dict[int, MathError] = field(default_factory=dict)
    is_expression: bool = False
    name: str | None = None

    def fingerprint(self) -> tuple:
        return (
            None if self.error is None else self.error.message,
            None if self.values is None else self.values.tobytes(),
            tuple(sorted((row, err.message) for row, err in self.cell_errors.items())),
            self.name,
            self.is_expression,
        )


def split_header(text: str) -> tuple[tuple[str, str] | None, MathError | None]:
    """``("name", n)`` for a list column, ``("expr", text)`` for a computed
    one, ``(None, None)`` when empty, or ``(None, error)``."""
    if not text.strip():
        return None, None
    node, error = _parse_cached(text)
    if error is not None:
        return None, error
    if isinstance(node, NameNode):
        return ("name", node.name), None
    return ("expr", text), None


_parse_cache: dict[str, tuple] = {}


def _parse_cached(text: str) -> tuple:
    if text not in _parse_cache:
        try:
            _parse_cache[text] = (parse(text), None)
        except MathError as error:
            _parse_cache[text] = (None, error)
    return _parse_cache[text]


class _ColumnGlobals:
    """Name lookup for cells: table columns first, provider second."""

    def __init__(self, engine: "TableEngine", provider: Provider) -> None:
        self._engine = engine
        self._provider = provider

    def __getitem__(self, name: str) -> Value:
        value = self.get(name)
        if value is None:
            raise KeyError(name)
        return value

    def get(self, name: str, default: object = None) -> Value | None:
        col_id = self._engine.column_ids.get(name)
        if col_id is not None:
            return self._engine.column_value(col_id)
        return self._provider(name)


class TableEngine:
    """Computes every column of every table, resolving column references."""

    def __init__(self) -> None:
        self.tables: Mapping[int, TableItem] = {}
        self.column_ids: dict[str, int] = {}  # header name -> column id
        self.results: dict[int, ColumnResult] = {}
        self._visiting: set[int] = set()
        self._provider: Provider = lambda _name: None
        self._rng: np.random.Generator = np.random.default_rng()

    # -- main entry point ----------------------------------------------------

    def compute(
        self,
        tables: Mapping[int, TableItem],
        provider: Provider,
        rng: np.random.Generator,
    ) -> dict[int, ColumnResult]:
        self.tables = tables
        self._provider = provider
        self._rng = rng
        self.results = {}
        self.column_ids = {}
        self._visiting = set()
        headers: dict[int, tuple] = {}
        for table in tables.values():
            for column in table.columns:
                header, error = self._header(column.header)
                headers[column.id] = (header, error)
                if error is None:
                    self.results[column.id] = ColumnResult(
                        id=column.id, name=header[1] if header[0] == "name" else None,
                        is_expression=header[0] == "expr",
                    )
                    if header[0] == "name":
                        self.column_ids.setdefault(header[1], column.id)
                else:
                    self.results[column.id] = ColumnResult(
                        id=column.id, error=error, name=header[1] if header[0] == "name" else None
                    )
        for table in tables.values():
            for column in table.columns:
                result = self.results.get(column.id)
                if result is None or result.error is not None or result.values is not None:
                    continue
                self._compute_column(table, column, headers[column.id])
        return self.results

    @staticmethod
    def _header(text: str) -> tuple[tuple[str, str] | None, MathError | None]:
        return split_header(text)

    # -- column values ---------------------------------------------------------

    def column_value(self, col_id: int) -> Value:
        result = self._ensure(col_id)
        if result.error is not None:
            raise result.error
        if result.values is None:
            raise MathError("colonna vuota")
        return numeric(result.values.reshape(-1, 1))

    def _ensure(self, col_id: int) -> ColumnResult:
        result = self.results.get(col_id)
        if result is None:
            raise MathError("colonna non esistente")
        if result.values is None and result.error is None:
            table, column = self._locate(col_id)
            if table is None or column is None:
                raise MathError("colonna non esistente")
            header = self._header(column.header)
            self._compute_column(table, column, header)
            result = self.results[col_id]
            if result.error is not None:
                raise result.error
            if result.values is None:
                raise MathError("colonna vuota")
        return result

    def _locate(self, col_id: int) -> tuple[TableItem | None, object]:
        for table in self.tables.values():
            for column in table.columns:
                if column.id == col_id:
                    return table, column
        return None, None

    def _compute_column(
        self, table: TableItem, column: object, header: tuple
    ) -> None:
        result = self.results[column.id]  # type: ignore[attr-defined]
        if column.id in self._visiting:  # type: ignore[attr-defined]
            result.error = MathError("dipendenza circolare tra colonne")
            return
        self._visiting.add(column.id)  # type: ignore[attr-defined]
        try:
            kind = header[0]
            if kind is None:
                result.error = MathError(
                    "l'intestazione deve essere un nome o un'espressione"
                )
            elif kind == "expr":
                self._compute_expression(result, str(header[1]))
            else:
                self._compute_cells(table, result)
        except MathError as error:
            result.error = error
            result.values = None
        finally:
            self._visiting.discard(column.id)  # type: ignore[attr-defined]

    def _compute_cells(self, table: TableItem, result: ColumnResult) -> None:
        index = next(
            (i for i, col in enumerate(table.columns) if col.id == result.id), -1
        )
        rows = table.rows
        values = np.full(max(len(rows), 0), np.nan)
        for row_no, row in enumerate(rows):
            text = row[index] if 0 <= index < len(row) else ""
            if not text.strip():
                continue
            try:
                values[row_no] = self._scalar(text)
            except MathError as error:
                result.cell_errors[row_no] = error
        result.values = values

    def _compute_expression(self, result: ColumnResult, text: str) -> None:
        node, error = _parse_cached(text)
        if error is not None or node is None:
            result.error = error or MathError("intestazione non valida")
            return
        value = expect_number(
            evaluate(node, self._new_env()), "l'intestazione"
        )
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim >= 2:
            values = arr[:, 0]
        else:
            values = arr.reshape(-1)
        if values.size != 1:
            values = _fit_length(values, self._row_count())
        else:
            values = np.full(self._row_count(), float(values[0]))
        result.values = values

    def _row_count(self) -> int:
        return max((len(table.rows) for table in self.tables.values()), default=0)

    def _new_env(self) -> Env:
        # A fresh Env per cell: the operation budget counts per environment.
        return Env(globals=_ColumnGlobals(self, self._provider), rng=self._rng)

    def _scalar(self, text: str) -> float:
        node, error = _parse_cached(text)
        if error is not None or node is None:
            raise error or MathError("espressione non valida")
        value = expect_number(evaluate(node, self._new_env()), "una cella")
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        finite = flat[np.isfinite(flat)]
        if finite.size == 0:
            return float("nan")
        return float(finite[0])


def _fit_length(values: np.ndarray, length: int) -> np.ndarray:
    if values.size == length:
        return values
    out = np.full(length, np.nan)
    n = min(values.size, length)
    out[:n] = values[:n]
    return out
