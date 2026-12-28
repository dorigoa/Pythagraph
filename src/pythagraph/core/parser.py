"""Hand-written recursive-descent parser for the math language.

Precedence, lowest first: line (actions / ``~`` / ``=``), comparison chains,
``+ -``, ``* /`` and implicit products, unary sign, ``^`` (right
associative), postfixes (``!``, ``[...]``, ``.x``, ``{...}``, calls),
primaries.

All user-facing mistakes raise ``MathError`` with an Italian message and the
position in the text.
"""

from __future__ import annotations

import sys

from .ast import (
    Action,
    ActionList,
    Binary,
    Call,
    CallOrMul,
    Compare,
    Derivative,
    Empty,
    Equation,
    Factorial,
    Index,
    Integral,
    ListComp,
    ListLit,
    ListRange,
    Member,
    Name,
    Node,
    Num,
    Piecewise,
    Point,
    Prime,
    Reduce,
    Regression,
    Restrict,
    Unary,
    With,
)
from .errors import MathError
from .lexer import DERIV, NAME, NUM, OP, Token, tokenize
from .names import DIST_MEMBERS, SPECIAL_FORMS, is_function_name

MAX_DEPTH = 200

# "sin^-1(x)" and friends mean the arc function, not the reciprocal power.
_ARC_BASE = {
    "sin": "asin",
    "cos": "acos",
    "tan": "atan",
    "sec": "asec",
    "csc": "acsc",
    "cot": "acot",
}


def _is_minus_one(node: Node) -> bool:
    if isinstance(node, Num):
        return node.value == -1.0
    return (
        isinstance(node, Unary)
        and node.op == "-"
        and isinstance(node.operand, Num)
        and node.operand.value == 1.0
    )

_COMPARE_OPS = ("<", ">", "<=", ">=")
_END_CHARS = frozenset({")", "]", "}", ",", ":", "...", "->", "=", "~"})


class _Parser:
    def __init__(self, tokens: list[Token], text: str) -> None:
        self.tokens = tokens
        self.text = text
        self.pos = 0
        self.depth = 0
        # Open "|" of absolute values currently being parsed: a pipe is an
        # opener when no factor is pending, a closer otherwise.
        self.pipes = 0

    # -- token helpers -------------------------------------------------

    def cur(self) -> Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def eat(self) -> Token:
        tok = self.cur()
        if tok is None:
            raise self._error_at_end("la formula finisce troppo presto")
        self.pos += 1
        return tok

    def at_op(self, *values: str) -> bool:
        tok = self.cur()
        return tok is not None and tok.kind == OP and tok.value in values

    def at_name(self, *values: str) -> bool:
        tok = self.cur()
        return tok is not None and tok.kind == NAME and tok.value in values

    def _error(self, message: str, tok: Token | None = None) -> MathError:
        if tok is not None:
            return MathError(message, tok.start, tok.end)
        return self._error_at_end(message)

    def _error_at_end(self, message: str) -> MathError:
        pos = self.tokens[-1].end if self.tokens else len(self.text)
        return MathError(message, pos, pos)

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            tok = self.cur()
            raise self._error("espressione troppo annidata", tok)

    def _leave(self) -> None:
        self.depth -= 1

    def _expect_name(self) -> Name:
        tok = self.cur()
        if tok is None or tok.kind != NAME:
            raise self._error("atteso un nome", tok)
        self.pos += 1
        return Name(tok.value, tok.start, tok.end)

    # -- line ----------------------------------------------------------

    def parse_line(self) -> Node:
        if not self.tokens:
            return Empty()
        first = self.line_item()
        if self.cur() is None:
            return first
        if self.at_op(","):
            items = [first]
            while self.at_op(","):
                self.eat()
                items.append(self.line_item())
            if all(isinstance(item, Action) for item in items):
                actions = tuple(item for item in items if isinstance(item, Action))
                return ActionList(actions, first.start, actions[-1].end)
            raise self._error("la virgola serve solo tra azioni come a->a+1")
        tok = self.cur()
        assert tok is not None
        raise self._error(f"non capisco cosa segue «{tok.value}»", tok)

    def line_item(self) -> Node:
        left = self.comparison()
        if self.at_op("="):
            self.eat()
            right = self.comparison()
            node: Node = Equation(left, right, left.start, right.end)
        elif self.at_op("~"):
            self.eat()
            right = self.comparison()
            node = Regression(left, right, left.start, right.end)
        elif self.at_op("->"):
            self.eat()
            right = self.comparison()
            node = Action(left, right, left.start, right.end)
        else:
            node = left
        while self.at_name("with"):
            node = self.with_bindings(node)
        return node

    def with_bindings(self, expr: Node) -> With:
        bindings: list[tuple[Name, Node]] = []
        end = expr.end
        while self.at_name("with"):
            self.eat()
            while True:
                var = self._expect_name()
                if not self.at_op("="):
                    raise self._error(f"atteso = dopo {var.name}", self.cur())
                self.eat()
                value = self.comparison()
                bindings.append((var, value))
                end = value.end
                if self.at_op(","):
                    self.eat()
                    continue
                break
        return With(expr, tuple(bindings), expr.start, end)

    # -- operators -----------------------------------------------------

    def comparison(self) -> Node:
        self._enter()
        try:
            left = self.additive()
            if not self.at_op(*_COMPARE_OPS):
                return left
            operands = [left]
            ops: list[str] = []
            while self.at_op(*_COMPARE_OPS):
                op_tok = self.eat()
                self._expect_operand(op_tok)
                right = self.additive()
                ops.append(op_tok.value)
                operands.append(right)
            return Compare(tuple(operands), tuple(ops), left.start, right.end)
        finally:
            self._leave()

    def additive(self) -> Node:
        left = self.multiplicative()
        while self.at_op("+", "-"):
            op_tok = self.eat()
            self._expect_operand(op_tok)
            right = self.multiplicative()
            left = Binary(op_tok.value, left, right, left.start, right.end)
        return left

    def multiplicative(self) -> Node:
        left = self.unary_term()
        while True:
            if self.at_op("*", "/"):
                op_tok = self.eat()
                self._expect_operand(op_tok)
                right = self.unary_term()
                left = Binary(op_tok.value, left, right, left.start, right.end)
            elif self._starts_factor():
                right = self.unary_term()
                left = Binary("*", left, right, left.start, right.end)
            else:
                return left

    def _starts_factor(self) -> bool:
        tok = self.cur()
        if tok is None:
            return False
        if tok.kind in (NUM, DERIV):
            return True
        if tok.kind == NAME:
            return tok.value not in ("for", "with")
        if tok.kind == OP and tok.value == "|":
            # While an abs is open, the next "|" closes it, never opens.
            return self.pipes == 0
        return tok.kind == OP and tok.value == "("

    def _expect_operand(self, op_tok: Token) -> None:
        tok = self.cur()
        if tok is None:
            raise self._error(f"atteso un valore dopo {op_tok.value}", op_tok)
        bad = tok.kind == OP and tok.value in _END_CHARS
        if bad:
            raise self._error(f"atteso un valore dopo {op_tok.value}", op_tok)

    def unary_term(self) -> Node:
        self._enter()
        try:
            return self._unary_chain()
        finally:
            self._leave()

    def _unary_chain(self) -> Node:
        tok = self.cur()
        if tok is not None and tok.kind == OP:
            if tok.value == "-":
                self.eat()
                operand = self._unary_chain()
                return Unary("-", operand, tok.start, operand.end)
            if tok.value == "√":
                self.eat()
                operand = self._unary_chain()
                return Unary("√", operand, tok.start, operand.end)
            if tok.value == "+":
                self.eat()
                return self._unary_chain()
        return self.power()

    def power(self, allow_call: bool = True) -> Node:
        self._enter()
        try:
            base = self.postfix(allow_call)
            if not self.at_op("^"):
                return base
            op_tok = self.eat()
            negated = False
            if self.at_op("-"):
                self.eat()
                negated = True
            elif self.at_op("+"):
                self.eat()
            exponent = self.power()
            if negated:
                exponent = Unary("-", exponent, op_tok.start, exponent.end)
            return Binary("^", base, exponent, base.start, exponent.end)
        finally:
            self._leave()

    # -- postfix -------------------------------------------------------

    def postfix(self, allow_call: bool = True) -> Node:
        self._enter()
        try:
            node = self.primary()
            while True:
                if self.at_op("!"):
                    tok = self.eat()
                    node = Factorial(node, node.start, tok.end)
                elif self.at_op("'"):
                    order = 0
                    start = node.start
                    while self.at_op("'"):
                        tok = self.eat()
                        order += 1
                    node = Prime(node, order, start, tok.end)
                elif self.at_op("["):
                    open_tok = self.eat()
                    index = self.index_content()
                    close = self._expect_close(
                        open_tok, "]", "manca una parentesi quadra chiusa"
                    )
                    node = Index(node, index, node.start, close.end)
                elif self.at_op("."):
                    self.eat()
                    tok = self.cur()
                    allowed = ("x", "y", "z") + tuple(sorted(DIST_MEMBERS))
                    if tok is None or tok.kind != NAME or tok.value not in allowed:
                        raise self._error(
                            "dopo il punto: x, y, z, pdf o cdf", tok
                        )
                    self.pos += 1
                    node = Member(node, tok.value, node.start, tok.end)
                elif self.at_op("{"):
                    if self._brace_has_colon():
                        piece = self.piecewise()
                        node = Binary("*", node, piece, node.start, piece.end)
                    else:
                        open_tok = self.eat()
                        condition = self.comparison()
                        close = self._expect_close(
                            open_tok, "}", "manca una graffa di chiusura"
                        )
                        node = Restrict(node, condition, node.start, close.end)
                elif (
                    self.at_op("(")
                    and allow_call
                    # Only call-shaped bases swallow the parenthesis; a bare
                    # number or list next to "(" is an implicit product.
                    and isinstance(
                        node, (Name, Prime, Index, Member, Call, CallOrMul)
                    )
                ):
                    node = self.call_args(node)
                else:
                    return node
        finally:
            self._leave()

    def call_args(self, func: Node) -> CallOrMul:
        open_tok = self.eat()  # "("
        args: list[Node] = []
        end = open_tok.end
        if not self.at_op(")"):
            while True:
                args.append(self.comparison())
                end = args[-1].end
                if self.at_op(","):
                    self.eat()
                    continue
                break
        close = self._expect_close(open_tok, ")", "manca una parentesi chiusa")
        end = close.end
        return CallOrMul(func, tuple(args), func.start, end)

    def index_content(self) -> Node:
        """Inside ``[...]`` of an index: value, range or filter (no ``]``)."""
        first = self.comparison()
        if self.at_op("..."):
            self.eat()
            end_node = self.comparison()
            return ListRange(first, end_node, None, first.start, end_node.end)
        if self.at_op(","):
            self.eat()
            second = self.comparison()
            if not self.at_op("..."):
                raise self._error("atteso ... dopo il passo della sottolista", self.cur())
            self.eat()
            end_node = self.comparison()
            return ListRange(first, end_node, second, first.start, end_node.end)
        return first

    def _brace_has_colon(self) -> bool:
        """True when the ``{`` at the cursor contains a ``:`` at depth 1."""
        depth = 0
        for tok in self.tokens[self.pos :]:
            if tok.kind != OP:
                continue
            if tok.value in "([{":
                depth += 1
            elif tok.value in ")]}":
                depth -= 1
                if depth == 0:
                    return False
            elif tok.value == ":" and depth == 1:
                return True
        return False

    # -- primaries -----------------------------------------------------

    def primary(self) -> Node:
        self._enter()
        try:
            return self._primary_body()
        finally:
            self._leave()

    def _primary_body(self) -> Node:
        tok = self.cur()
        if tok is None:
            raise self._error("atteso un valore")
        if tok.kind == NUM:
            self.pos += 1
            return Num(float(tok.value), tok.start, tok.end)
        if tok.kind == DERIV:
            self.pos += 1
            variable = Name(tok.value, tok.start, tok.end)
            body = self.multiplicative()
            return Derivative(variable, body, tok.start, body.end)
        if tok.kind == NAME:
            return self._name_primary(tok)
        if tok.kind == OP:
            if tok.value == "(":
                return self._paren_primary(tok)
            if tok.value == "[":
                self.eat()
                return self.list_bracket(tok)
            if tok.value == "|":
                self.eat()
                self.pipes += 1
                inner = self.comparison()
                self.pipes -= 1
                self._expect_close(tok, "|", "manca una | di chiusura")
                return Call(Name("abs", tok.start, tok.end), (inner,), tok.start, inner.end)
            if tok.value == "{":
                return self.piecewise()
            if tok.value == "√":
                raise self._error("atteso un valore dopo √", tok)
            if tok.value == "-":
                raise self._error("atteso un valore dopo -", tok)
            raise self._error(f"atteso un valore, trovato «{tok.value}»", tok)
        raise self._error(f"atteso un valore, trovato «{tok.value}»", tok)

    def _name_primary(self, tok: Token) -> Node:
        self.pos += 1
        name = Name(tok.value, tok.start, tok.end)
        if tok.value in SPECIAL_FORMS and self.at_op("("):
            return self.special_form(tok)
        if is_function_name(tok.value):
            exponent: Node | None = None
            if self.at_op("^"):
                op_tok = self.eat()
                negated = False
                if self.at_op("-"):
                    self.eat()
                    negated = True
                elif self.at_op("+"):
                    self.eat()
                # In "sin^n(x)" the parenthesis after the exponent belongs to
                # the function, so the exponent base must not call it.
                exponent = self.power(allow_call=False)
                if negated:
                    exponent = Unary("-", exponent, op_tok.start, exponent.end)
            return self._function_call(tok, name, exponent)
        return name

    def _function_call(self, tok: Token, name: Name, exponent: Node | None) -> Call:
        if not self.at_op("("):
            raise self._error(f"manca una parentesi dopo {tok.value}", tok)
        args, end = self._argument_list(self.eat())
        if exponent is not None and tok.value in _ARC_BASE and _is_minus_one(exponent):
            arc = Name(_ARC_BASE[tok.value], tok.start, tok.end)
            return Call(arc, args, tok.start, end)
        node = Call(name, args, tok.start, end)
        if exponent is not None:
            node = Binary("^", node, exponent, tok.start, end)
        return node

    def _argument_list(self, open_tok: Token) -> tuple[tuple[Node, ...], int]:
        args: list[Node] = []
        if not self.at_op(")"):
            while True:
                args.append(self.comparison())
                if self.at_op(","):
                    self.eat()
                    continue
                break
        close = self._expect_close(open_tok, ")", "manca una parentesi chiusa")
        return tuple(args), close.end

    def special_form(self, tok: Token) -> Node:
        open_tok = self.eat()  # "("
        variable = self._expect_name()
        if not self.at_op("="):
            raise self._error(f"atteso = dopo {variable.name}", self.cur())
        self.eat()
        low = self.comparison()
        self._expect_close(None, ",", "atteso una virgola dopo l'estremo basso", None)
        high = self.comparison()
        self._expect_close(None, ",", "atteso una virgola dopo l'estremo alto", None)
        body = self.comparison()
        close = self._expect_close(open_tok, ")", "manca una parentesi chiusa")
        if tok.value == "int":
            return Integral(variable, low, high, body, tok.start, close.end)
        return Reduce(tok.value, variable, low, high, body, tok.start, close.end)

    def _paren_primary(self, tok: Token) -> Node:
        open_tok = self.eat()
        first = self.comparison()
        if self.at_op(","):
            coords = [first]
            while self.at_op(","):
                self.eat()
                coords.append(self.comparison())
            close = self._expect_close(open_tok, ")", "manca una parentesi chiusa")
            return Point(tuple(coords), tok.start, close.end)
        close = self._expect_close(open_tok, ")", "manca una parentesi chiusa")
        return first

    def list_bracket(self, open_tok: Token) -> Node:
        first = self.comparison()
        if self.at_name("for"):
            self.eat()
            bindings: list[tuple[Name, Node]] = []
            while True:
                var = self._expect_name()
                if not self.at_op("="):
                    raise self._error(f"atteso = dopo {var.name}", self.cur())
                self.eat()
                value = self.comparison()
                bindings.append((var, value))
                if self.at_op(","):
                    self.eat()
                    continue
                break
            close = self._expect_close(open_tok, "]", "manca una parentesi quadra chiusa")
            return ListComp(first, tuple(bindings), open_tok.start, close.end)
        if self.at_op("]"):
            close = self.eat()
            return ListLit((first,), open_tok.start, close.end)
        if self.at_op("..."):
            self.eat()
            end_node = self.comparison()
            close = self._expect_close(open_tok, "]", "manca una parentesi quadra chiusa")
            return ListRange(first, end_node, None, open_tok.start, close.end)
        if self.at_op(","):
            self.eat()
            second = self.comparison()
            if self.at_op("..."):
                self.eat()
                end_node = self.comparison()
                close = self._expect_close(
                    open_tok, "]", "manca una parentesi quadra chiusa"
                )
                return ListRange(
                    first, end_node, second, open_tok.start, close.end
                )
            items = [first, second]
            while self.at_op(","):
                self.eat()
                items.append(self.comparison())
            close = self._expect_close(open_tok, "]", "manca una parentesi quadra chiusa")
            return ListLit(tuple(items), open_tok.start, close.end)
        raise self._error("manca una parentesi quadra chiusa", self.cur())

    def piecewise(self) -> Node:
        open_tok = self.eat()  # "{"
        branches: list[tuple[Node | None, Node | None]] = []
        while True:
            expr = self.comparison()
            if self.at_op(":"):
                self.eat()
                value = self.comparison()
                branches.append((expr, value))
                last_is_final = False
            else:
                # No ":" means this is the last branch: a comparison is a
                # condition with no value ("{x>0}" = 1 if true, else NaN);
                # anything else is the unconditional "otherwise" value.
                if isinstance(expr, Compare):
                    branches.append((expr, None))
                else:
                    branches.append((None, expr))
                last_is_final = True
            if self.at_op(","):
                if last_is_final:
                    raise self._error(
                        "dopo l'ultimo ramo non c'è null'altro", self.cur()
                    )
                self.eat()
                continue
            close = self._expect_close(open_tok, "}", "manca una graffa di chiusura")
            return Piecewise(tuple(branches), open_tok.start, close.end)

    # -- closing tokens --------------------------------------------------

    def _expect_close(
        self, open_tok: Token | None, value: str, message: str, tok: Token | None = None
    ) -> Token:
        if self.at_op(value):
            return self.eat()
        raise self._error(message, tok or self.cur())


_FRAMES_PER_LEVEL = 12


def parse(text: str) -> Node:
    """Parse one line of math text into an AST (raises ``MathError``)."""
    tokens = tokenize(text)
    # The depth guard raises MathError at MAX_DEPTH nesting levels, so the
    # interpreter stack must have room for that many levels; otherwise a
    # deeply nested formula would still end in RecursionError.
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(limit + MAX_DEPTH * _FRAMES_PER_LEVEL)
    try:
        return _Parser(tokens, text).parse_line()
    finally:
        sys.setrecursionlimit(limit)
