"""Tokenizer for the LaTeX subset accepted by ``core.latex_in``.

The tokens carry the same ``start`` / ``end`` offsets as the text lexer, so
``MathError`` can point at the right place in the LaTeX source.  Commands
become ``NAME`` tokens when they stand for a name (``\\sin``, ``\\theta``,
``\\log``), ``CMD`` tokens when they are structural (``\\frac``, ``\\sqrt``,
``\\sum``), and a few special kinds for the differential ``\\mathrm{d}``,
the rows of ``cases`` and the braced names of ``\\mathrm{...}``.

Subscripts written after a name (``a_{12}``, ``x_1``, ``\\log_{2}``) are
merged into a single ``NAME`` token, exactly like the text lexer does with
``a_12``.
"""

from __future__ import annotations

import re

from .errors import MathError
from .lexer import NAME, NUM, OP, Token, longest_name
from .names import GREEK_LOWER

CMD = "cmd"
DIFF = "diff"
ROW = "row"

# Operators that plain text writes with one sign but LaTeX tells apart:
# "\{" is a brace the user sees, "{" only groups; "\left|" always opens an
# absolute value and "\right|" always closes it, a bare "|" can do both.
LBRACE = "\\{"
RBRACE = "\\}"
ABS_OPEN = "\\lvert"
ABS_CLOSE = "\\rvert"
BEGIN = "begin"
END = "end"

# Commands that stand for a plain name: functions, constants, Greek letters.
# ``\Gamma`` reads as "gamma": upper and lower case are the same name.
_NAME_COMMANDS: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sec": "sec",
    "csc": "csc",
    "cot": "cot",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "coth": "coth",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "ln": "ln",
    "log": "log",
    "exp": "exp",
    "min": "min",
    "max": "max",
    "pi": "pi",
    "tau": "tau",
    "infty": "infinity",
    "exponentialE": "e",
    "varepsilon": "epsilon",
    "vartheta": "theta",
    "varphi": "phi",
}
for _word in sorted(set(GREEK_LOWER.values())):
    _NAME_COMMANDS[_word] = _word
    _NAME_COMMANDS[_word.capitalize()] = _word  # \Gamma, \Theta, ...

# Commands that are binary operators or delimiters.
_OP_COMMANDS: dict[str, str] = {
    "cdot": "*",
    "times": "*",
    "ast": "*",
    "div": "/",
    "le": "<=",
    "leq": "<=",
    "lt": "<",
    "ge": ">=",
    "geq": ">=",
    "gt": ">",
    "to": "->",
    "rightarrow": "->",
    "longrightarrow": "->",
    "sim": "~",
    "colon": ":",
    "ldots": "...",
    "dots": "...",
    "cdots": "...",
    "lbrace": LBRACE,
    "rbrace": RBRACE,
    "lbrack": "[",
    "rbrack": "]",
    "lvert": ABS_OPEN,
    "rvert": ABS_CLOSE,
    "vert": "|",
}

# Commands that only space the output: skipped by the lexer.
_SPACE_COMMANDS = frozenset({",", ":", ";", "!", " ", "quad", "qquad"})

# Sizing delimiters: the delimiter that follows is what counts.
_FLEX_COMMANDS = frozenset(
    {
        "left",
        "right",
        "mleft",
        "mright",
        "big",
        "bigl",
        "bigr",
        "Big",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "Biggl",
        "Biggr",
    }
)

_FLEX_OPENING = frozenset({"left", "mleft", "bigl", "Bigl", "biggl", "Biggl"})
_FLEX_CLOSING = frozenset({"right", "mright", "bigr", "Bigr", "biggr", "Biggr"})
_PIPE_RE = re.compile(r"\||\\(?:lvert|rvert|vert)(?![A-Za-z])")

# Structural commands, handed to the parser as-is.
_STRUCTURAL = frozenset(
    {"frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "placeholder"}
)

# Braced commands whose content must be a single name.
_BRACED_NAME_COMMANDS = frozenset({"mathrm", "mathit", "text", "operatorname"})

_ONE_CHAR_OPS = set("+-*/^()[]{},:.'!|{}<=>;&")

_DIGITS = set("0123456789")


def tokenize(text: str) -> list[Token]:
    """Turn LaTeX source into tokens; raises ``MathError`` on bad input."""
    tokens: list[Token] = []
    pos = 0
    size = len(text)
    while pos < size:
        ch = text[pos]
        if ch.isspace() or ch == "~":
            pos += 1
            continue
        if ch in _DIGITS or (
            ch == "." and pos + 1 < size and text[pos + 1] in _DIGITS
        ):
            pos = _lex_number(text, pos, tokens)
            continue
        if ch.isascii() and ch.isalpha():
            pos = _lex_letters(text, pos, tokens)
            continue
        if ch == "\\":
            pos = _lex_command(text, pos, tokens)
            continue
        if text[pos : pos + 3] == "...":
            tokens.append(Token(OP, "...", pos, pos + 3))
            pos += 3
            continue
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token(OP, ch, pos, pos + 1))
            pos += 1
            continue
        if ch == "_":
            # After a name it was absorbed above; here it is the limit of a
            # command ("\int_{0}^{1}"), an OP the parser reads as a limit.
            tokens.append(Token(OP, "_", pos, pos + 1))
            pos += 1
            continue
        raise MathError(f"carattere non riconosciuto: {ch}", pos, pos + 1)
    return tokens


def _lex_number(text: str, pos: int, tokens: list[Token]) -> int:
    start = pos
    size = len(text)
    while pos < size and text[pos] in _DIGITS:
        pos += 1
    if pos < size and text[pos] == ".":
        if pos + 1 < size and text[pos + 1] in _DIGITS:
            pos += 1
            while pos < size and text[pos] in _DIGITS:
                pos += 1
        elif pos + 1 < size and text[pos + 1] == ".":
            pass  # "1...5" is a range: keep "1" alone
        else:
            pos += 1  # "3." is a number
    tokens.append(Token(NUM, text[start:pos], start, pos))
    return pos


def _lex_letters(text: str, pos: int, tokens: list[Token]) -> int:
    """Split a run of letters with the reserved names, as the text lexer."""
    size = len(text)
    while pos < size and text[pos].isascii() and text[pos].isalpha():
        start = pos
        head = longest_name(text, pos)
        pos += len(head)
        tokens.append(Token(NAME, head, start, pos))
        pos = _absorb_subscript(text, pos, tokens)
    return pos


def _lex_command(text: str, pos: int, tokens: list[Token]) -> int:
    start = pos
    size = len(text)
    pos += 1  # the backslash
    if pos >= size:
        raise MathError("comando non completo: \\", start, pos)
    ch = text[pos]
    if not (ch.isascii() and ch.isalpha()):
        if ch in ",:;! ":
            return pos + 1  # a skipped space
        if ch in "{}":
            tokens.append(Token(OP, LBRACE if ch == "{" else RBRACE, start, pos + 1))
            return pos + 1
        if ch == "\\":
            tokens.append(Token(ROW, "\\\\", start, pos + 1))
            return pos + 1
        raise MathError(f"comando sconosciuto: \\{ch}", start, pos + 1)
    match = re.match(r"[A-Za-z]+", text[pos:])
    assert match is not None
    name = match.group(0)
    pos += len(name)
    if name in _FLEX_COMMANDS:
        # The delimiter that follows is what counts; "\left." is invisible.
        probe = pos
        while probe < size and text[probe].isspace():
            probe += 1
        if probe < size and text[probe] == ".":
            return probe + 1
        pipe = _PIPE_RE.match(text, probe)
        if pipe and (name in _FLEX_OPENING or name in _FLEX_CLOSING):
            side = ABS_OPEN if name in _FLEX_OPENING else ABS_CLOSE
            tokens.append(Token(OP, side, start, pipe.end()))
            return pipe.end()
        return pos
    if name in _SPACE_COMMANDS:
        return pos
    if name in _OP_COMMANDS:
        tokens.append(Token(OP, _OP_COMMANDS[name], start, pos))
    elif name in _NAME_COMMANDS:
        tokens.append(Token(NAME, _NAME_COMMANDS[name], start, pos))
        return _absorb_subscript(text, pos, tokens)
    elif name == "differentialD":
        tokens.append(Token(DIFF, "d", start, pos))
    elif name == "prime":
        tokens.append(Token(OP, "'", start, pos))
    elif name == "doubleprime":
        tokens.append(Token(OP, "'", start, pos))
        tokens.append(Token(OP, "'", start, pos))
    elif name in _BRACED_NAME_COMMANDS:
        pos = _lex_braced_name(text, pos, tokens, name, start)
    elif name in _STRUCTURAL:
        value = "frac" if name in ("dfrac", "tfrac") else name
        tokens.append(Token(CMD, value, start, pos))
    elif name == "begin":
        pos = _lex_environment(text, pos, tokens, BEGIN, start)
    elif name == "end":
        pos = _lex_environment(text, pos, tokens, END, start)
    else:
        raise MathError(f"comando sconosciuto: \\{name}", start, pos)
    return pos


def _lex_braced_name(text: str, pos: int, tokens: list[Token], cmd: str, start: int) -> int:
    r"""``\mathrm{d}``, ``\operatorname{asin}``, ``\text{for}``: one NAME."""
    size = len(text)
    probe = pos
    while probe < size and text[probe].isspace():
        probe += 1
    if probe >= size or text[probe] != "{":
        raise MathError(f"atteso {{...}} dopo \\{cmd}", start, pos)
    close = text.find("}", probe)
    if close < 0:
        raise MathError(f"manca la graffa di chiusura di \\{cmd}", start, size)
    content = text[probe + 1 : close].strip()  # "\text{ for }"
    if cmd == "mathrm" and content == "d":
        tokens.append(Token(DIFF, "d", start, close + 1))
        return close + 1
    pieces: list[str] = []
    index = 0
    while index < len(content):
        ch = content[index]
        if not (ch.isascii() and ch.isalpha()):
            raise MathError(f"atteso un nome dentro \\{cmd}", start, close + 1)
        head = longest_name(content, index)
        pieces.append(head)
        index += len(head)
    if len(pieces) != 1:
        raise MathError(f"atteso un solo nome dentro \\{cmd}", start, pos)
    tokens.append(Token(NAME, pieces[0], start, close + 1))
    return _absorb_subscript(text, close + 1, tokens)


def _lex_environment(text: str, pos: int, tokens: list[Token], kind: str, start: int) -> int:
    r"""``\begin{cases}`` and ``\end{cases}`` are a single token each."""
    size = len(text)
    probe = pos
    while probe < size and text[probe].isspace():
        probe += 1
    if probe >= size or text[probe] != "{":
        raise MathError(f"atteso {{nome}} dopo \\{kind_name(kind)}", start, pos)
    close = text.find("}", probe)
    if close < 0:
        raise MathError(f"manca la graffa di chiusura di \\{kind_name(kind)}", start, size)
    name = text[probe + 1 : close]
    if name != "cases":
        raise MathError(f"ambiente non supportato: {name}", start, close + 1)
    tokens.append(Token(kind, name, start, close + 1))
    return close + 1


def kind_name(kind: str) -> str:
    return "begin" if kind == BEGIN else "end"


def _absorb_subscript(text: str, pos: int, tokens: list[Token]) -> int:
    """Merge a ``_{...}`` (or ``_c``) after a NAME into the name itself."""
    size = len(text)
    if pos >= size or text[pos] != "_":
        return pos
    if not tokens or tokens[-1].kind != NAME:
        return pos
    start = pos
    pos += 1
    if pos < size and text[pos] == "{":
        close = text.find("}", pos)
        if close < 0:
            raise MathError("manca la graffa di chiusura del pedice", start, size)
        content = text[pos + 1 : close]
        # "a_1_2" is a single name: inner underscores are part of it.
        if not all(part.isalnum() for part in content.split("_")):
            raise MathError("pedice non valido", start, close + 1)
        tokens[-1] = Token(NAME, tokens[-1].value + "_" + content, tokens[-1].start, close + 1)
        return close + 1
    if pos < size and text[pos].isalnum():
        head = tokens[-1]
        tokens[-1] = Token(NAME, head.value + "_" + text[pos], head.start, pos + 1)
        return pos + 1
    raise MathError("atteso un pedice dopo _", start, pos + 1)