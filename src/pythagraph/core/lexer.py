"""Tokenizer for the math language.

Every token carries ``start`` and ``end`` offsets (``end`` excluded) into the
original text. Unicode aliases (``×``, ``≤``, ``→`` ...) collapse to the
ASCII operator they stand for; Greek letters become their full ASCII name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import MathError
from .names import (
    GREEK_LOWER,
    GREEK_UPPER,
    RESERVED_NAMES,
    ascii_letters,
)

# Token kinds.
NUM = "num"
NAME = "name"
OP = "op"
DERIV = "deriv"  # "d/dx": value is the variable name


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: str
    start: int
    end: int


_TWO_CHAR_OPS = {"<=": "<=", ">=": ">=", "->": "->"}

_ONE_CHAR_OPS = set("+-*/^=<>,:;.'|()[]{}~!")

_UNICODE_OPS = {
    "·": "*",
    "×": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
    "≤": "<=",
    "≥": ">=",
    "→": "->",
    "√": "√",
}

_SUPERSCRIPTS = {"²": "2", "³": "3"}

_DIGITS = set("0123456789")

# "d" "/" "d" <variable>: a derivative operator.
_DERIV_RE = re.compile(
    r"d/d([A-Za-zΑ-Ωα-ω](?:_[A-Za-z0-9]+)?)(?![A-Za-z0-9])"
)

_MAX_NAME_LEN = max(len(name) for name in RESERVED_NAMES)


def _is_letter(ch: str) -> bool:
    return ch.isalpha() or ch in GREEK_LOWER or ch in GREEK_UPPER


def tokenize(text: str) -> list[Token]:
    """Turn source text into tokens; raises ``MathError`` on bad characters."""
    tokens: list[Token] = []
    pos = 0
    size = len(text)
    while pos < size:
        ch = text[pos]
        if ch.isspace():
            pos += 1
            continue
        if ch in _DIGITS or (ch == "." and pos + 1 < size and text[pos + 1] in _DIGITS):
            pos = _lex_number(text, pos, tokens)
            continue
        if _is_letter(ch):
            pos = _lex_names(text, pos, tokens)
            continue
        if ch == "∞":
            tokens.append(Token(NAME, "infinity", pos, pos + 1))
            pos += 1
            continue
        if ch == "…":
            tokens.append(Token(OP, "...", pos, pos + 1))
            pos += 1
            continue
        if ch in _SUPERSCRIPTS:
            tokens.append(Token(OP, "^", pos, pos + 1))
            tokens.append(Token(NUM, _SUPERSCRIPTS[ch], pos, pos + 1))
            pos += 1
            continue
        if pos + 1 < size and text[pos : pos + 2] in _TWO_CHAR_OPS:
            tokens.append(Token(OP, _TWO_CHAR_OPS[text[pos : pos + 2]], pos, pos + 2))
            pos += 2
            continue
        if ch in _UNICODE_OPS:
            tokens.append(Token(OP, _UNICODE_OPS[ch], pos, pos + 1))
            pos += 1
            continue
        if ch == "." and pos + 2 < size and text[pos + 1] == "." and text[pos + 2] == ".":
            tokens.append(Token(OP, "...", pos, pos + 3))
            pos += 3
            continue
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token(OP, ch, pos, pos + 1))
            pos += 1
            continue
        if ch == "_":
            raise MathError("il trattino basso serve solo nei pedici", pos, pos + 1)
        raise MathError(f"carattere non riconosciuto: {ch}", pos, pos + 1)
    return tokens


def _lex_number(text: str, pos: int, tokens: list[Token]) -> int:
    start = pos
    size = len(text)
    while pos < size and text[pos] in _DIGITS:
        pos += 1
    if pos < size and text[pos] == ".":
        if pos + 1 < size and text[pos + 1] == ".":
            pass  # "1...5" is a range: keep "1" alone
        elif pos + 1 < size and text[pos + 1] in _DIGITS:
            pos += 1
            while pos < size and text[pos] in _DIGITS:
                pos += 1
        elif start == pos:
            # ".5": handled by the caller, unreachable here
            raise MathError("punto decimale senza cifre", pos, pos + 1)
        else:
            pos += 1  # "3." is a number
    if pos < size and text[pos] in "eE":
        match = re.match(r"[eE][+-]?[0-9]+", text[pos:])
        if match:
            pos += match.end()
    tokens.append(Token(NUM, text[start:pos], start, pos))
    return pos


def _lex_names(text: str, pos: int, tokens: list[Token]) -> int:
    size = len(text)
    match = _DERIV_RE.match(text, pos)
    if match and not (pos > 0 and (_is_letter(text[pos - 1]) or text[pos - 1] in _DIGITS)):
        variable = ascii_letters(match.group(1))
        tokens.append(Token(DERIV, variable, pos, match.end()))
        return match.end()
    while pos < size and _is_letter(text[pos]):
        start = pos
        ch = text[pos]
        if ch in GREEK_LOWER:
            head = GREEK_LOWER[ch]
            pos += 1
        elif ch in GREEK_UPPER:
            head = GREEK_UPPER[ch]
            pos += 1
        else:
            head = _longest_name(text, pos)
            pos += len(head)
        pos = _consume_subscript(text, pos, head, tokens, start)
    return pos


def _longest_name(text: str, pos: int) -> str:
    """Longest reserved name at ``pos``, else a single letter."""
    for length in range(_MAX_NAME_LEN, 0, -1):
        piece = text[pos : pos + length]
        if len(piece) < length:
            continue
        if piece in RESERVED_NAMES:
            return piece
    return text[pos]


def _consume_subscript(
    text: str, pos: int, head: str, tokens: list[Token], start: int
) -> int:
    """Append ``_pedice`` (letters and digits) to ``head`` and emit the name."""
    size = len(text)
    end = pos
    while end < size and text[end] == "_":
        nxt = end + 1
        if nxt >= size or not (
            text[nxt].isascii() and text[nxt].isalnum()
            or not text[nxt].isascii()
            and text[nxt].isalpha()
        ):
            break
        end = nxt
        while end < size and (
            text[end].isascii() and text[end].isalnum()
            or not text[end].isascii()
            and text[end].isalpha()
        ):
            end += 1
    if end == pos:
        tokens.append(Token(NAME, ascii_letters(head), start, pos))
        return pos
    tokens.append(Token(NAME, head + ascii_letters(text[pos:end]), start, end))
    return end
