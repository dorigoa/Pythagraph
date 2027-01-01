"""LaTeX back to the AST, the inverse of ``core.latex_out``.

A dedicated tokenizer (``core.latex_lexer``) and a recursive-descent parser;
no regex substitutions and no conversion through text.  The node building
rules are the ones of ``core/parser.py``: ``CallOrMul`` versus ``Call``,
``Restrict`` versus ``Piecewise``, ``sin^{-1}(x)`` meaning ``asin(x)``, the
nesting limit.

Guarantee: for every node ``n`` produced by ``parse(text)``,
``parse_latex(to_latex(n)) == n`` (except ``√x``, which becomes ``sqrt(x)``).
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
from .latex_lexer import (
    BEGIN,
    CMD,
    DIFF,
    END,
    NAME,
    NUM,
    OP,
    ROW,
    Token,
    tokenize,
)
from .names import DIST_MEMBERS, SPECIAL_FORMS, is_function_name
from .parser import MAX_DEPTH, _ARC_BASE, _is_minus_one

_FRAMES_PER_LEVEL = 12

_COMPARE_OPS = ("<", ">", "<=", ">=")
_END_CHARS = frozenset({")", "]", "}", ",", ":", "...", "->", "=", "~"})


class _LatexParser:
    def __init__(self, tokens: list[Token], text: str) -> None:
        self.tokens = tokens
        self.text = text
        self.pos = 0
        self.depth = 0
        self.pipes = 0
        # Inside an integral body, a "d" followed by a name is the
        # differential, not a factor: the first such "d" closes the body.
        self.integrand = 0

    # -- token helpers -------------------------------------------------

    def cur(self) -> Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _tok_at(self, index: int) -> Token | None:
        return self.tokens[index] if index < len(self.tokens) else None

    def eat(self) -> Token:
        tok = self.cur()
        if tok is None:
            raise self._error("la formula finisce troppo presto")
        self.pos += 1
        return tok

    def at_op(self, *values: str) -> bool:
        tok = self.cur()
        return tok is not None and tok.kind == OP and tok.value in values

    def at_name(self, *values: str) -> bool:
        tok = self.cur()
        return tok is not None and tok.kind == NAME and tok.value in values

    def _is_op_at(self, index: int, value: str) -> bool:
        tok = self._tok_at(index)
        return tok is not None and tok.kind == OP and tok.value == value

    def _error(self, message: str, tok: Token | None = None) -> MathError:
        if tok is not None:
            return MathError(message, tok.start, tok.end)
        return self._error_at_end(message)

    def _error_at_end(self, message: str) -> MathError:
        pos = self.tokens[-1].end if self.tokens else len(self.text)
        return MathError(message, pos, pos)

    def _display(self, tok: Token) -> str:
        """How a token is shown inside an error message."""
        if tok.kind == BEGIN:
            return "\\begin{cases}"
        if tok.kind == END:
            return "\\end{cases}"
        if tok.kind == ROW:
            return "\\\\"
        if tok.kind == DIFF:
            return "\\mathrm{d}"
        return tok.value

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise self._error("espressione troppo annidata", self.cur())

    def _leave(self) -> None:
        self.depth -= 1

    def _expect_name(self) -> Name:
        tok = self.cur()
        if tok is None or tok.kind != NAME:
            raise self._error("atteso un nome", tok)
        self.pos += 1
        return Name(tok.value, tok.start, tok.end)

    def _split_number(self) -> None:
        """A bare argument takes one digit: "12" becomes "1" and "2".

        ``x^23`` is ``x^2 \\cdot 3`` and ``\frac12`` is one half.
        """
        tok = self.cur()
        if tok is None or tok.kind != NUM or len(tok.value) <= 1:
            return
        head, tail = tok.value[0], tok.value[1:]
        self.tokens.insert(self.pos + 1, Token(NUM, tail, tok.start + 1, tok.end))
        self.tokens[self.pos] = Token(NUM, head, tok.start, tok.start + 1)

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
        raise self._error(f"non capisco cosa segue «{self._display(tok)}»", tok)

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
        if tok.kind in (NUM, CMD):
            return True
        if tok.kind == NAME:
            if tok.value in ("for", "with"):
                return False
            if self.integrand and tok.value == "d":
                nxt = self._tok_at(self.pos + 1)
                if nxt is not None and nxt.kind == NAME:
                    return False  # the differential "dx" closes the body
            return True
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
            if tok.value == "+":
                self.eat()
                return self._unary_chain()
        return self.power()

    def power(self, allow_call: bool = True) -> Node:
        self._enter()
        try:
            base = self.postfix(allow_call)
            # f^{\prime} and f^{\prime\prime} are primes, not powers.
            primes = self._prime_group()
            if primes:
                node: Node = Prime(base, primes, base.start, base.end)
                self._eat_prime_group()
                while (
                    allow_call
                    and self.at_op("(")
                    and isinstance(node, (Name, Prime, Index, Member, Call, CallOrMul))
                ):
                    node = self.call_args(node)
                return node
            if not self.at_op("^"):
                return base
            op_tok = self.eat()
            negated = False
            if self.at_op("-"):
                self.eat()
                negated = True
            elif self.at_op("+"):
                self.eat()
            self._split_number()
            exponent = self.power()
            if negated:
                exponent = Unary("-", exponent, op_tok.start, exponent.end)
            return Binary("^", base, exponent, base.start, exponent.end)
        finally:
            self._leave()

    def _prime_group(self) -> int:
        """Primes written as ``^'`` or ``^{\\prime…}``: their count, else 0."""
        if not self.at_op("^"):
            return 0
        index = self.pos + 1
        if self._is_op_at(index, "'"):
            count = 0
            while self._is_op_at(index, "'"):
                count += 1
                index += 1
            return count
        if self._is_op_at(index, "{"):
            count = 0
            index += 1
            while self._is_op_at(index, "'"):
                count += 1
                index += 1
            if count and self._is_op_at(index, "}"):
                return count
        return 0

    def _eat_prime_group(self) -> None:
        self.eat()  # "^"
        if self.at_op("{"):
            self.eat()
            while self.at_op("'"):
                self.eat()
            self._expect_close(None, "}", "manca una graffa di chiusura")
            return
        while self.at_op("'"):
            self.eat()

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
                        raise self._error("dopo il punto: x, y, z, pdf o cdf", tok)
                    self.pos += 1
                    node = Member(node, tok.value, node.start, tok.end)
                elif self.at_op("{"):
                    # In LaTeX a piecewise is "\begin{cases}": a brace after
                    # an expression is always a restriction.
                    open_tok = self.eat()
                    if self.at_op("}"):
                        raise self._error("completa la formula", self.cur())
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
        if tok.kind == NAME:
            return self._name_primary(tok)
        if tok.kind == CMD:
            return self._cmd_primary(tok)
        if tok.kind == BEGIN:
            return self.cases()
        if tok.kind == DIFF:
            raise self._error("\\mathrm{d} compare fuori da un integrale", tok)
        if tok.kind == ROW:
            raise self._error("\\\\ vale solo dentro \\begin{cases}", tok)
        if tok.kind == END:
            raise self._error("\\end{cases} senza \\begin{cases}", tok)
        if tok.kind == OP:
            if tok.value == "(":
                return self._paren_primary(tok)
            if tok.value == "[":
                self.eat()
                return self.list_bracket(tok)
            if tok.value == "{":
                return self._group()
            if tok.value == "|":
                self.eat()
                self.pipes += 1
                inner = self.comparison()
                self.pipes -= 1
                self._expect_close(tok, "|", "manca una | di chiusura")
                return Call(
                    Name("abs", tok.start, tok.end), (inner,), tok.start, inner.end
                )
            raise self._error(f"atteso un valore, trovato «{self._display(tok)}»", tok)
        raise self._error(f"atteso un valore, trovato «{self._display(tok)}»", tok)

    def _group(self) -> Node:
        """``{…}``: a group; an empty one asks to complete the formula."""
        open_tok = self.eat()  # "{"
        if self.cur() is None or self.at_op("}"):
            raise self._error("completa la formula", self.cur())
        inner = self.comparison()
        self._expect_close(open_tok, "}", "manca una graffa di chiusura")
        return inner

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
                self._split_number()
                # In "sin^-1(x)" the parenthesis after the exponent belongs
                # to the function, so the exponent base must not call it.
                exponent = self.power(allow_call=False)
                if negated:
                    exponent = Unary("-", exponent, op_tok.start, exponent.end)
            return self._function_call(tok, name, exponent)
        return name

    def _function_call(self, tok: Token, name: Name, exponent: Node | None) -> Node:
        if not self.at_op("("):
            raise self._error(f"manca una parentesi dopo {tok.value}", tok)
        args, end = self._argument_list(self.eat())
        if exponent is not None and tok.value in _ARC_BASE and _is_minus_one(exponent):
            arc = Name(_ARC_BASE[tok.value], tok.start, tok.end)
            return Call(arc, args, tok.start, end)
        node: Node = Call(name, args, tok.start, end)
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

    def _cmd_primary(self, tok: Token) -> Node:
        if tok.value == "placeholder":
            raise self._error("completa la formula", tok)
        if tok.value == "frac":
            return self.frac()
        if tok.value == "sqrt":
            return self.sqrt_call()
        if tok.value in ("sum", "prod"):
            return self.reduce_call(tok)
        if tok.value == "int":
            return self.integral_call(tok)
        raise self._error(f"comando sconosciuto: \\{tok.value}", tok)

    def frac(self) -> Node:
        found = self._derivative_ahead()
        if found is not None:
            # "\frac{d}{dx}" is a derivative: the body follows, read at the
            # product level like the "d/dx" of the text language.
            var_name, end, var_tok = found
            start_tok = self.tokens[self.pos]
            self.pos = end
            variable = Name(var_name, var_tok.start, var_tok.end)
            body = self.multiplicative()
            return Derivative(variable, body, start_tok.start, body.end)
        start_tok = self.eat()  # "\frac"
        left = self._frac_argument()
        right = self._frac_argument()
        return Binary("/", left, right, start_tok.start, right.end)

    def _derivative_ahead(self) -> tuple[str, int, Token] | None:
        r"""``\frac{d}{dx}`` ahead of the cursor: variable, end, token."""
        index = self.pos
        tok = self._tok_at(index)
        if tok is None or tok.kind != CMD or tok.value != "frac":
            return None
        index += 1
        for part in (0, 1):
            if self._is_op_at(index, "{"):
                index += 1
            token = self._tok_at(index)
            if token is None:
                return None
            d_like = token.kind == DIFF or (token.kind == NAME and token.value == "d")
            if not d_like:
                return None
            index += 1
            if part == 1:
                var = self._tok_at(index)
                if var is None or var.kind != NAME:
                    return None
                index += 1
                if self._is_op_at(index, "}"):
                    index += 1
                return var.value, index, var
            if self._is_op_at(index, "}"):
                index += 1
        return None

    def _frac_argument(self) -> Node:
        self._split_number()  # "\frac12": one digit per argument
        return self.primary()

    def sqrt_call(self) -> Node:
        tok = self.eat()  # "\sqrt"
        if self.at_op("["):
            open_tok = self.eat()
            if self.at_op("]"):
                raise self._error("completa la formula", self.cur())
            index = self.comparison()
            self._expect_close(open_tok, "]", "manca una parentesi quadra chiusa")
            value = self._sqrt_argument()
            return Call(
                Name("nthroot", tok.start, tok.end),
                (index, value),
                tok.start,
                value.end,
            )
        value = self._sqrt_argument()
        return Call(Name("sqrt", tok.start, tok.end), (value,), tok.start, value.end)

    def _sqrt_argument(self) -> Node:
        tok = self.cur()
        if tok is not None and tok.kind == OP and tok.value == "{":
            self.eat()
            if self.at_op("}"):
                raise self._error("completa la formula", self.cur())
            inner = self.comparison()
            self._expect_close(tok, "}", "manca una graffa di chiusura")
            return inner
        self._split_number()  # "\sqrt2": one digit
        return self.primary()

    def reduce_call(self, tok: Token) -> Node:
        r"""``\sum_{n=1}^{10} corpo``: the limits in any order."""
        self.eat()  # the "\sum" / "\prod" command itself
        variable: Name | None = None
        low: Node | None = None
        high: Node | None = None
        for _ in range(2):
            if self.at_op("_"):
                self.eat()
                if variable is not None:
                    raise self._error("estremo inferiore doppio", self.cur())
                variable, low = self._reduce_lower()
            elif self.at_op("^"):
                self.eat()
                if high is not None:
                    raise self._error("estremo superiore doppio", self.cur())
                high = self._limit_value()
            else:
                break
        if variable is None or low is None or high is None:
            raise self._error("completa la formula", tok)
        # The body is read greedily up to the product; a weaker body comes
        # from to_latex wrapped in parentheses.
        body = self.multiplicative()
        return Reduce(tok.value, variable, low, high, body, tok.start, body.end)

    def _reduce_lower(self) -> tuple[Name, Node]:
        tok = self.cur()
        if tok is not None and tok.kind == OP and tok.value == "{":
            self.eat()
            name = self._expect_name()
            if not self.at_op("="):
                raise self._error(f"atteso = dopo {name.name}", self.cur())
            self.eat()
            value = self.comparison()
            self._expect_close(tok, "}", "manca una graffa di chiusura")
            return name, value
        name = self._expect_name()
        if not self.at_op("="):
            raise self._error(f"atteso = dopo {name.name}", self.cur())
        self.eat()
        return name, self.primary()

    def integral_call(self, tok: Token) -> Node:
        r"""``\int_{a}^{b} corpo\,\mathrm{d}t``: the differential closes it."""
        self.eat()  # the "\int" command itself
        low: Node | None = None
        high: Node | None = None
        while self.at_op("_") or self.at_op("^"):
            if self.at_op("_"):
                self.eat()
                if low is not None:
                    raise self._error("estremo inferiore doppio", self.cur())
                low = self._limit_value()
            else:
                self.eat()
                if high is not None:
                    raise self._error("estremo superiore doppio", self.cur())
                high = self._limit_value()
        if low is None or high is None:
            raise self._error("completa la formula", tok)
        self.integrand += 1
        try:
            body = self.comparison()
        finally:
            self.integrand -= 1
        var = self._eat_differential()
        return Integral(
            Name(var.value, var.start, var.end), low, high, body, tok.start, var.end
        )

    def _limit_value(self) -> Node:
        """One braced group (a full expression) or a single bare token."""
        tok = self.cur()
        if tok is not None and tok.kind == OP and tok.value == "{":
            self.eat()
            if self.at_op("}"):
                raise self._error("completa la formula", self.cur())
            inner = self.comparison()
            self._expect_close(tok, "}", "manca una graffa di chiusura")
            return inner
        if tok is None:
            raise self._error("atteso un estremo", tok)
        return self.primary()

    def _eat_differential(self) -> Token:
        cur = self.cur()
        if cur is not None and cur.kind == DIFF:
            self.eat()
        elif self.at_name("d"):
            self.eat()
        else:
            raise self._error("atteso \\mathrm{d} dopo il corpo dell'integrale", cur)
        var = self.cur()
        if var is None or var.kind != NAME:
            raise self._error("atteso la variabile dopo \\mathrm{d}", var)
        self.eat()
        return var

    def special_form(self, tok: Token) -> Node:
        """``sum(n=1, 10, corpo)`` written with parentheses, as in text."""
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
            close = self._expect_close(
                open_tok, "]", "manca una parentesi quadra chiusa"
            )
            return ListComp(first, tuple(bindings), open_tok.start, close.end)
        if self.at_op("]"):
            close = self.eat()
            return ListLit((first,), open_tok.start, close.end)
        if self.at_op("..."):
            self.eat()
            end_node = self.comparison()
            close = self._expect_close(
                open_tok, "]", "manca una parentesi quadra chiusa"
            )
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
            close = self._expect_close(
                open_tok, "]", "manca una parentesi quadra chiusa"
            )
            return ListLit(tuple(items), open_tok.start, close.end)
        raise self._error("manca una parentesi quadra chiusa", self.cur())

    def cases(self) -> Node:
        r"""``\begin{cases} valore & condizione \\ … \end{cases}``."""
        open_tok = self.eat()  # "\begin{cases}"
        branches: list[tuple[Node | None, Node | None]] = []
        while True:
            first = self._cases_cell()
            has_amp = self.at_op("&")
            second: Node | None = None
            if has_amp:
                self.eat()
                second = self._cases_cell()
            if first is None and second is None:
                raise self._error("completa la formula", self.cur())
            if not has_amp:
                # A lone cell: a comparison is a condition with no value,
                # anything else is the unconditional "otherwise" value.
                assert first is not None
                if isinstance(first, Compare):
                    branches.append((first, None))
                else:
                    branches.append((None, first))
            elif second is None:
                branches.append((None, first))  # value, no condition
            elif first is None:
                assert second is not None
                branches.append((second, None))  # condition, no value
            else:
                branches.append((second, first))
            last_is_final = (not has_amp) or first is None or second is None
            tok = self.cur()
            if tok is not None and tok.kind == ROW:
                if last_is_final:
                    raise self._error(
                        "dopo l'ultimo ramo non c'è null'altro", tok
                    )
                self.eat()
                continue
            if tok is not None and tok.kind == END:
                self.eat()
                return Piecewise(tuple(branches), open_tok.start, tok.end)
            raise self._error(
                "atteso \\\\ o \\end{cases} dentro \\begin{cases}", tok
            )

    def _cases_cell(self) -> Node | None:
        """One cell of a ``cases`` row: empty when the delimiter follows."""
        tok = self.cur()
        if tok is None or tok.kind in (ROW, END):
            return None
        if tok.kind == OP and tok.value == "&":
            return None
        return self.comparison()

    # -- closing tokens --------------------------------------------------

    def _expect_close(
        self,
        open_tok: Token | None,
        value: str,
        message: str,
        tok: Token | None = None,
    ) -> Token:
        if self.at_op(value):
            return self.eat()
        raise self._error(message, tok or self.cur())


def parse_latex(text: str) -> Node:
    """Parse LaTeX into the AST of ``core.parser`` (raises ``MathError``)."""
    tokens = tokenize(text)
    # The depth guard raises MathError at MAX_DEPTH nesting levels, so the
    # interpreter stack must have room for that many levels; otherwise a
    # deeply nested formula would still end in RecursionError.
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(limit + MAX_DEPTH * _FRAMES_PER_LEVEL)
    try:
        return _LatexParser(tokens, text).parse_line()
    finally:
        sys.setrecursionlimit(limit)
