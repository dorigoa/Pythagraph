"""The set of lines the user types: symbols, dependencies, values.

Every line has a stable integer id.  ``update()`` re-parses the changed
lines, rebuilds the symbol table, resolves ``CallOrMul`` (now the symbols
are known), detects duplicate definitions, circular variable dependencies
and missing names, classifies each line and returns the ids whose
information changed (dependents included).

Values of lines that do not depend on sampled variables are cached; the
cache is invalidated only for the line and its transitive dependents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .ast import (
    Action,
    ActionList,
    Binary,
    Call,
    CallOrMul,
    Empty,
    Equation,
    Integral,
    ListComp,
    Name,
    Node,
    Num,
    Reduce,
    Regression,
    With,
    transform,
)
from .classify import ClassResult, LineKind, classify, free_names
from .differentiate import differentiate
from .document import TableItem
from .errors import MathError
from .evaluator import SAMPLED_SET, Env, evaluate
from .names import CONSTANTS, CONTROL_WORDS, FUNCTIONS, is_function_name
from .parser import parse
from .simplify import simplify
from .tables import ColumnResult, TableEngine, split_header
from .values import (
    KIND_GEOMETRY,
    Value,
    expect_point,
    function as function_value,
    number as number_value,
    point as point_value,
)

RESERVED_FOR_DEFINITION = SAMPLED_SET | CONSTANTS | CONTROL_WORDS
# These on the left of "=" are curve axes, never symbol definitions.
CURVE_HEAD_NAMES = frozenset({"x", "y", "z", "r"})


@dataclass(slots=True)
class LineInfo:
    id: int
    text: str
    kind: LineKind
    node: Node | None
    error: MathError | None
    missing: tuple[str, ...]
    depends_on: frozenset[int]
    result: ClassResult
    slider: bool
    # Undefined names on a ``y_1 ~ m x_1 + b`` line: the parameters.
    regression_params: tuple[str, ...] = ()


class _Globals(dict):  # type: ignore[type-arg]
    """Lazy mapping name -> Value backed by the workspace."""

    def __init__(self, workspace: "Workspace", samples: Mapping[str, np.ndarray]) -> None:
        super().__init__()
        self._ws = workspace
        self._samples = samples

    def __missing__(self, name: str) -> Value:
        line = self._ws.symbols.get(name)
        if line is None:
            external = self._ws.external_values.get(name)
            if external is None:
                raise KeyError(name)
            return external
        v = self._ws.value(line, self._samples)
        self[name] = v
        return v

    def get(self, name: str, default: object = None) -> object:
        try:
            return self[name]
        except (KeyError, MathError):
            return default  # type: ignore[return-value]


class Workspace:
    """All lines, their symbols, dependencies and computed values."""

    def __init__(self) -> None:
        self._texts: dict[int, str] = {}
        self._overrides: dict[int, Node] = {}
        # Phase 13b: lines forced into error without parsing (an unfinished
        # LaTeX formula in the visual editor); set_line clears them.
        self._forced_errors: dict[int, MathError] = {}
        self._order: list[int] = []
        self._info: dict[int, LineInfo] = {}
        self._fingerprint: dict[int, tuple] = {}
        self._value_node: dict[int, Node] = {}
        self._params: dict[int, tuple[str, ...]] = {}
        self._static: dict[int, Value] = {}
        self._parents: dict[int, set[int]] = {}
        self._parse_cache: dict[str, tuple[Node | None, MathError | None]] = {}
        self.symbols: dict[str, int] = {}
        # Phase 7: tables, fitted-regression parameters, random seed.
        self._tables: dict[int, TableItem] = {}
        self._engine = TableEngine()
        self._col_fingerprints: dict[int, tuple] = {}
        self.external_values: dict[str, Value] = {}
        self._seed = 1

    # -- editing -----------------------------------------------------------

    def set_table(self, id: int, item: TableItem) -> None:
        self._tables[id] = item

    def remove_table(self, id: int) -> None:
        self._tables.pop(id, None)

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)

    def seed(self) -> int:
        return self._seed

    def set_external(self, name: str, value: float) -> bool:
        """Inject a fitted regression parameter as a variable; ``False``
        when the value was already there unchanged (no re-update needed)."""
        old = self.external_values.get(name)
        if old is not None and np.array_equal(np.asarray(old.data), np.float64(value)):
            return False
        self.external_values[name] = number_value(np.full(1, float(value)))
        return True

    def column_result(self, id: int) -> ColumnResult | None:
        return self._engine.results.get(id)

    def set_line(self, id: int, text: str) -> None:
        if id not in self._texts:
            self._order.append(id)
        self._texts[id] = text
        self._overrides.pop(id, None)
        self._forced_errors.pop(id, None)

    def set_line_error(self, id: int, error: MathError) -> None:
        """Force a line into error without parsing it (phase 13b): the
        text stays as it is, but ``update`` reports ``error`` for the line.
        :meth:`set_line` clears the forced error."""
        if id not in self._texts:
            self._order.append(id)
            self._texts[id] = ""
        self._forced_errors[id] = error

    def remove_line(self, id: int) -> None:
        self._texts.pop(id, None)
        self._overrides.pop(id, None)
        self._forced_errors.pop(id, None)
        self._tables.pop(id, None)
        if id in self._order:
            self._order.remove(id)

    def set_order(self, ids: list[int]) -> None:
        known = set(self._texts)
        for id in ids:
            if id not in known:
                raise ValueError(f"riga sconosciuta: {id}")
        rest = [i for i in self._order if i not in ids]
        self._order = [i for i in ids if i in known] + rest

    def set_number(self, id: int, value: float) -> None:
        """Update a slider line without parsing (right side becomes Num)."""
        self._overrides[id] = Num(float(value))
        self.update()

    def order(self) -> list[int]:
        return list(self._order)

    # -- updating ----------------------------------------------------------

    def update(self) -> set[int]:
        info_new: dict[int, LineInfo] = {}
        deps: dict[int, set[int]] = {}
        self.symbols = {}
        kinds: dict[str, str] = {}
        definitions: dict[int, tuple[str | None, tuple[str, ...] | None, MathError | None]] = {}
        errors: dict[int, MathError | None] = {}
        nodes: dict[int, Node | None] = {}
        duplicate_columns: dict[int, MathError] = {}
        reg_params: dict[int, tuple[str, ...]] = {}

        # Column headers first: a named column is a definition, and a line
        # redefining it is the duplicate (columns win, like earlier lines).
        for table in self._tables.values():
            for column in table.columns:
                header, header_error = split_header(column.header)
                if header_error is not None or header is None:
                    continue
                kind, name = header
                if kind != "name" or name in RESERVED_FOR_DEFINITION:
                    continue
                if name in kinds:
                    duplicate_columns[column.id] = MathError(
                        f"«{name}» è definito due volte"
                    )
                else:
                    kinds[name] = "variable"
                    self.symbols[name] = column.id

        for id in self._order:
            forced = self._forced_errors.get(id)
            if forced is not None:  # phase 13b: unfinished formula
                nodes[id], errors[id] = None, forced
                continue
            node, error = self._parse(id)
            nodes[id], errors[id] = node, error
            if error is None:
                definitions[id] = self._definition(node, errors[id])
                name, params, def_error = definitions[id]
                if def_error is not None:
                    errors[id] = def_error
                elif name is not None:
                    if name in kinds:
                        other = self.symbols[name]
                        dup = MathError(f"«{name}» è definito due volte")
                        errors[id] = dup
                        if other in nodes and errors.get(other) is None:
                            errors[other] = dup
                    else:
                        kinds[name] = "function" if params else "variable"
                        self.symbols[name] = id

        # Regression parameters from earlier fits: variables for this pass,
        # unless the user defined the same name (the line above won).
        for name in self.external_values:
            kinds.setdefault(name, "variable")

        hard: dict[int, set[int]] = {}
        for id in self._order:
            if errors[id] is not None:
                continue
            node, params = nodes[id], definitions[id][1]
            refs, calls = self._references(node, params)
            unknown = sorted(
                n
                for n in refs
                if n not in RESERVED_FOR_DEFINITION
                and n not in FUNCTIONS
                and not is_function_name(n)
                and n not in kinds
            )
            if isinstance(node, Regression):
                # Undefined names of the model are the parameters to fit.
                model_names = free_names(node.right)
                params_now = tuple(sorted(n for n in unknown if n in model_names))
                unknown = [n for n in unknown if n not in params_now]
                reg_params[id] = params_now
            if unknown:
                err = MathError("nome sconosciuto: " + ", ".join(unknown))
                err.missing = unknown  # type: ignore[attr-defined]
                errors[id] = err
                continue
            resolved = self._resolve(node, params, kinds)
            nodes[id] = resolved
            line_deps = {self.symbols[n] for n in refs if n in kinds}
            deps[id] = line_deps
            hard[id] = {self.symbols[n] for n in refs if n in kinds and n not in calls}

        for cycle in self._cycles(hard):
            for id in cycle:
                if errors[id] is None:
                    listing = ", ".join(str(i) for i in sorted(cycle))
                    errors[id] = MathError(
                        f"dipendenza circolare tra le righe {listing}"
                    )

        self._parents = {id: set() for id in self._order}
        for id, line_deps in deps.items():
            for d in line_deps:
                self._parents.setdefault(d, set()).add(id)

        for id in self._order:
            node = nodes[id]
            result = (
                classify(node, kinds)
                if node is not None and errors[id] is None
                else ClassResult(LineKind.ERROR)
            )
            error = errors[id]
            info_new[id] = LineInfo(
                id=id,
                text=self._texts[id],
                kind=result.kind if error is None else LineKind.ERROR,
                node=node,
                error=error,
                missing=tuple(getattr(error, "missing", ()))  # type: ignore[arg-type]
                if error is not None
                else (),
                depends_on=frozenset(deps.get(id, set())),
                result=result,
                slider=result.slider,
                regression_params=reg_params.get(id, ()),
            )
            self._value_node[id] = self._value_node_for(node, id)
            self._params[id] = definitions.get(id, (None, None, None))[1] or ()

        changed = {
            id
            for id in self._order
            if self._fingerprint.get(id) != self._fingerprint_of(info_new[id])
        }
        for gone in set(self._info) - set(self._order):
            changed.add(gone)
            self._info.pop(gone, None)
            self._fingerprint.pop(gone, None)
            self._static.pop(gone, None)
            self._value_node.pop(gone, None)
            self._params.pop(gone, None)

        self._info = info_new
        self._fingerprint = {id: self._fingerprint_of(i) for id, i in info_new.items()}

        changed |= self._update_tables(duplicate_columns)

        dirty = set(changed)
        pending = list(changed)
        while pending:
            for d in self._parents.get(pending.pop(), ()):
                if d not in dirty:
                    dirty.add(d)
                    pending.append(d)
        for id in dirty:
            self._static.pop(id, None)
        return changed | dirty

    def _update_tables(
        self, duplicate_columns: dict[int, MathError]
    ) -> set[int]:
        """Recompute every column; return the ids whose result changed."""
        rng = np.random.default_rng(self._seed)
        results = self._engine.compute(self._tables, self._resolve_name, rng)
        for col_id, error in duplicate_columns.items():
            result = results.get(col_id)
            if result is not None:
                result.error = error
                result.values = None
        changed: set[int] = set()
        for col_id, result in results.items():
            fingerprint = result.fingerprint()
            if self._col_fingerprints.get(col_id) != fingerprint:
                changed.add(col_id)
            self._col_fingerprints[col_id] = fingerprint
        for gone in set(self._col_fingerprints) - set(results):
            self._col_fingerprints.pop(gone)
            self._static.pop(gone, None)
            changed.add(gone)
        return changed

    def _resolve_name(self, name: str) -> Value | None:
        """Provider for table cells: workspace symbols (never columns, the
        engine resolves those before calling)."""
        line = self.symbols.get(name)
        if line is None:
            external = self.external_values.get(name)
            return external
        return self.value(line)

    def clear_values(self) -> None:
        """Forget every computed value: a setting they depend on changed
        (the angle unit), not their texts."""
        self._static.clear()

    # -- reading -----------------------------------------------------------

    def info(self, id: int) -> LineInfo | None:
        return self._info.get(id)

    def value_node(self, id: int) -> Node | None:
        """Right-hand node actually computed for the line (slider overrides
        already applied), for snapshotting outside the UI-thread loop."""
        return self._value_node.get(id)

    def params(self, id: int) -> tuple[str, ...]:
        """Parameter names when the line defines a function."""
        return self._params.get(id, ())

    def function_defs(self) -> dict[str, tuple[tuple[str, ...], Node]]:
        """Definitions ``name -> (params, body)`` for symbolic derivation;
        variables appear with an empty parameter list."""
        defs: dict[str, tuple[tuple[str, ...], Node]] = {}
        for name, id in self.symbols.items():
            node = self._value_node.get(id)
            if node is None or isinstance(node, Empty):
                continue
            defs[name] = (self._params.get(id, ()), node)
        return defs

    def deriver(self) -> Callable[[Node, str, int], Node | None]:
        """Hook for the evaluator: symbolic derivative, then ``None`` for
        the numeric fallback."""
        defs = self.function_defs()

        def derive(expr: Node, var: str, order: int) -> Node | None:
            sym = differentiate(expr, var, defs, order=order)
            return None if sym is None else simplify(sym)

        return derive

    def value(self, id: int, samples: Mapping[str, np.ndarray] | None = None) -> Value:
        """Compute the value of a line or table column (``MathError`` if
        invalid)."""
        if id in self._engine.results:
            return self._engine.column_value(id)
        info = self._info.get(id)
        if info is None:
            raise MathError(f"riga inesistente: {id}")
        if info.error is not None:
            raise info.error
        node = self._value_node.get(id)
        if node is None or isinstance(node, Empty):
            raise MathError("questa riga non ha un valore da calcolare")
        params = self._params.get(id, ())
        if params:
            return function_value(params, node)
        static = not (free_names(node) & SAMPLED_SET)
        if static and id in self._static:
            return self._static[id]
        env = Env(samples or {}, globals=self._globals(samples or {}), deriver=self.deriver())
        out = evaluate(node, env)
        if static:
            self._static[id] = out
        return out

    def geometry(self, id: int) -> Value:
        """The geometric value of a line (phase 14a).

        A row whose value is an object returns it.  ``angle(P, V, Q)``
        returns its three points stacked as a list of points, because the
        number alone cannot be drawn (drawing the angles arrives later).
        ``MathError`` for every other line."""
        info = self._info.get(id)
        if info is None:
            raise MathError(f"riga inesistente: {id}")
        if info.error is not None:
            raise info.error
        value = self.value(id)
        if value.kind == KIND_GEOMETRY:
            return value
        node = self._value_node.get(id)
        if (
            isinstance(node, Call)
            and isinstance(node.func, Name)
            and node.func.name == "angle"
            and len(node.args) == 3
        ):
            env = Env(globals=self._globals({}))
            coords = [expect_point(evaluate(a, env)) for a in node.args]
            stacked = tuple(
                np.stack(
                    [np.asarray(c, dtype=np.float64).reshape(-1) for c in axis]
                )
                for axis in zip(*coords)
            )
            return point_value(stacked, True)
        raise MathError("questa riga non è un oggetto geometrico")

    def plot_value(self, id: int, samples: Mapping[str, np.ndarray]) -> Value:
        """Sampled value for plotting; a function definition evaluates its body."""
        info = self._info.get(id)
        if info is None:
            raise MathError(f"riga inesistente: {id}")
        if info.error is not None:
            raise info.error
        params = self._params.get(id, ())
        if not params:
            return self.value(id, samples)
        if len(params) != 1 or params[0] not in samples:
            raise MathError("parametro della curva mancante")
        node = self._value_node.get(id)
        if node is None or isinstance(node, Empty):
            raise MathError("questa riga non ha un valore da calcolare")
        env = Env(samples, globals=self._globals(samples), deriver=self.deriver())
        return evaluate(node, env)

    def _globals(self, samples: Mapping[str, np.ndarray]) -> Mapping[str, Value]:
        return _Globals(self, samples)

    # -- internals ----------------------------------------------------------

    def _parse(self, id: int) -> tuple[Node | None, MathError | None]:
        text = self._texts[id]
        if text not in self._parse_cache:
            try:
                self._parse_cache[text] = (parse(text), None)
            except MathError as err:
                self._parse_cache[text] = (None, err)
        node, error = self._parse_cache[text]
        override = self._overrides.get(id)
        if override is not None and error is None:
            # Slider: keep the definition head, swap the right side.
            if isinstance(node, Equation):
                return Equation(node.left, override, node.start, override.end), None
            return override, None
        return node, error

    def _definition(self, node: Node, _prev: MathError | None) -> tuple[str | None, tuple[str, ...] | None, MathError | None]:
        if not isinstance(node, Equation):
            return None, None, None
        params: tuple[str, ...] = ()
        if isinstance(node.left, Name):
            if node.left.name in CURVE_HEAD_NAMES:
                return None, None, None  # "y = ..." is a curve, not a symbol
            name = node.left.name
        elif isinstance(node.left, (CallOrMul, Call)) and isinstance(node.left.func, Name):
            name = node.left.func.name
            if name in FUNCTIONS or is_function_name(name):
                # ``sin(x y) = cos(x)``: a relation over x and y, not a
                # function definition head.
                return None, None, None
            args = node.left.args
            if not args or not all(isinstance(a, Name) for a in args):
                return name, None, MathError("i parametri di una funzione devono essere nomi")
            params = tuple(a.name for a in args if isinstance(a, Name))
            if len(set(params)) != len(params):
                return name, None, MathError("parametri duplicati nella funzione")
        else:
            return None, None, None
        if name in RESERVED_FOR_DEFINITION:
            return name, None, MathError(f"«{name}» non può essere definito: è riservato")
        if name in FUNCTIONS or is_function_name(name):
            return name, None, MathError(f"«{name}» è una funzione riservata")
        return name, params or None, None

    def _references(self, node: Node, params: tuple[str, ...] | None) -> tuple[set[str], set[str]]:
        """(all referenced names, names only ever used as a called function)."""
        refs: set[str] = set()
        as_call: set[str] = set()
        bound = frozenset(params or ())
        self._collect(node, bound, refs, as_call)
        for part in self._def_left(node):
            self._collect(part, bound, refs, as_call)
        return refs, as_call

    def _def_left(self, node: Node) -> list[Node]:
        """Parts of a definition head to scan (the value nodes only)."""
        if isinstance(node, Equation):
            if isinstance(node.left, (CallOrMul, Call)):
                return [a for a in node.left.args if isinstance(a, Node)]
            return []
        return []

    def _collect(self, value: object, bound: frozenset[str], refs: set[str], as_call: set[str]) -> None:
        if isinstance(value, Name):
            if value.name not in bound:
                refs.add(value.name)
                as_call.discard(value.name)
            return
        if isinstance(value, (Call, CallOrMul)):
            func = value.func
            if isinstance(func, Name):
                refs.add(func.name)
                as_call.add(func.name)
            else:
                self._collect(func, bound, refs, as_call)
            for arg in value.args:
                self._collect(arg, bound, refs, as_call)
            return
        if isinstance(value, With):
            for var, val in value.bindings:
                self._collect(val, bound, refs, as_call)
            inner = bound | {v.name for v, _ in value.bindings}
            self._collect(value.expr, inner, refs, as_call)
            return
        if isinstance(value, (Reduce, Integral)):
            self._collect(value.low, bound, refs, as_call)
            self._collect(value.high, bound, refs, as_call)
            self._collect(value.body, bound | {value.variable.name}, refs, as_call)
            return
        if isinstance(value, ListComp):
            for var, val in value.bindings:
                self._collect(val, bound, refs, as_call)
            inner = bound | {v.name for v, _ in value.bindings}
            self._collect(value.expr, inner, refs, as_call)
            return
        if isinstance(value, Equation):
            if isinstance(value.left, (CallOrMul, Call)):
                for arg in value.left.args:
                    self._collect(arg, bound, refs, as_call)
                inner = bound | {a.name for a in value.left.args if isinstance(a, Name)}
                self._collect(value.right, inner, refs, as_call)
            else:
                # The left Name of a variable definition is the definition,
                # not a use: a use of the same name on the right is a cycle.
                if not isinstance(value.left, Name):
                    self._collect(value.left, bound, refs, as_call)
                self._collect(value.right, bound, refs, as_call)
            return
        if isinstance(value, Node) or hasattr(value, "__dataclass_fields__"):
            for f in value.__dataclass_fields__.values():  # type: ignore[union-attr]
                if not f.compare:
                    continue
                child = getattr(value, f.name)
                if isinstance(child, tuple):
                    for item in child:
                        self._collect(item, bound, refs, as_call)
                else:
                    self._collect(child, bound, refs, as_call)

    def _resolve(self, node: Node, params: tuple[str, ...] | None, kinds: Mapping[str, str]) -> Node:
        """Turn ``CallOrMul`` into ``Call`` or an explicit product."""
        local = frozenset(params or ())

        def fix(nd: Node) -> Node:
            if not isinstance(nd, CallOrMul) or not nd.args:
                return nd
            name = nd.func.name if isinstance(nd.func, Name) else None
            if name is None:
                return nd
            if name in FUNCTIONS or is_function_name(name) or kinds.get(name) == "function":
                return Call(nd.func, nd.args, nd.start, nd.end)
            if (
                name in SAMPLED_SET
                or name in kinds
                or name in CONSTANTS
                or name in local
            ):
                product: Node = nd.func
                for arg in nd.args:
                    product = Binary("*", product, arg, nd.start, nd.end)
                return product
            return nd

        if isinstance(node, Equation):
            head = isinstance(node.left, (CallOrMul, Call))
            if head and isinstance(node.left.func, Name):
                fname = node.left.func.name
                if fname in FUNCTIONS or is_function_name(fname):
                    head = False  # ``sin(x y) = cos(x)``: resolve both sides
            if head:
                return Equation(node.left, transform(node.right, fix), node.start, node.end)
            return Equation(transform(node.left, fix), transform(node.right, fix), node.start, node.end)
        if isinstance(node, Action):
            return Action(node.target, transform(node.value, fix), node.start, node.end)
        if isinstance(node, ActionList):
            return ActionList(
                tuple(
                    Action(a.target, transform(a.value, fix), a.start, a.end)
                    for a in node.actions
                ),
                node.start,
                node.end,
            )
        return transform(node, fix)

    @staticmethod
    def _cycles(hard: Mapping[int, set[int]]) -> list[set[int]]:
        """Iterative Tarjan: variable dependency cycles."""
        index: dict[int, int] = {}
        low: dict[int, int] = {}
        on_stack: set[int] = set()
        stack: list[int] = []
        counter = [0]
        cycles: list[set[int]] = []

        def strong(start: int) -> None:
            work: list[tuple[int, object]] = [(start, iter(hard.get(start, ())))]
            index[start] = low[start] = counter[0]
            counter[0] += 1
            stack.append(start)
            on_stack.add(start)
            while work:
                node, it = work[-1]
                advanced = False
                for nxt in it:  # type: ignore[union-attr]
                    if nxt not in index:
                        index[nxt] = low[nxt] = counter[0]
                        counter[0] += 1
                        stack.append(nxt)
                        on_stack.add(nxt)
                        work.append((nxt, iter(hard.get(nxt, ()))))
                        advanced = True
                        break
                    elif nxt in on_stack:
                        low[node] = min(low[node], index[nxt])
                if advanced:
                    continue
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    comp: set[int] = set()
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        comp.add(w)
                        if w == node:
                            break
                    if len(comp) > 1 or node in hard.get(node, set()):
                        cycles.append(comp)

        for start in hard:
            if start not in index:
                strong(start)
        return cycles

    def _value_node_for(self, node: Node | None, id: int) -> Node | None:
        if isinstance(node, Equation):
            if isinstance(node.left, (CallOrMul, Call)) or isinstance(node.left, Name):
                return node.right
            return None
        if isinstance(node, (Action, ActionList)):
            return None
        return node

    def _fingerprint_of(self, info: LineInfo) -> tuple:
        return (
            info.kind,
            info.result.plot_as,
            info.result.inequality,
            info.slider,
            None if info.error is None else info.error.message,
            None if info.error is None else info.error.start,
            None if info.error is None else info.error.end,
            info.node,
            info.depends_on,
        )
