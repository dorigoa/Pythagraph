"""Reserved function names, constants and Greek-letter spellings.

Used by the lexer (to split runs of letters) and by the parser (to tell
function calls apart from products).
"""

from __future__ import annotations

import re

_TRIG_BASES = ("sin", "cos", "tan", "sec", "csc", "cot")


def _trig_names() -> tuple[str, ...]:
    names: list[str] = []
    for base in _TRIG_BASES:
        for prefix in ("", "a", "arc"):
            for suffix in ("", "h"):
                names.append(prefix + base + suffix)
    return tuple(names)


_TRIG = _trig_names()

_OTHER_FUNCTIONS = tuple(
    (
        "exp ln log sqrt cbrt nthroot abs sign floor ceil round mod gcd lcm "
        "min max nCr nPr"
    ).split()
)

_LIST_FUNCTIONS = tuple(
    (
        "mean median total length stdev stdevp var quantile sort unique join "
        "shuffle random count corr"
    ).split()
)

# Phase 7: statistical plots and probability distributions.  All names have
# more than one letter, so splitting a run of letters never changes the
# meaning of an existing single-letter variable.
_STAT_FUNCTIONS = tuple("histogram dotplot boxplot".split())

_DISTRIBUTIONS = tuple("normal uniform binomial poisson tdist".split())

# Method names allowed after a dot (``normal(0, 1).pdf(x)``).
DIST_MEMBERS = frozenset({"pdf", "cdf"})

DIST_NAMES: frozenset[str] = frozenset(_DISTRIBUTIONS)
STAT_PLOT_NAMES: frozenset[str] = frozenset(_STAT_FUNCTIONS)

_POINT_FUNCTIONS = tuple("distance midpoint segment vector rgb hsv".split())

# Phase 14a: geometric objects (implemented in ``core/geometry.py``).
# ``GEOMETRY_NAMES`` are the constructors, constructions and
# transformations, whose result is a point or an object: a row built with
# one of them classifies as ``LineKind.GEOMETRY``.  The measures return
# plain numbers and stay values.
_GEOMETRY_FUNCTIONS = tuple(
    (
        "line ray circle arc polygon angle parallel perpendicular bisector "
        "intersection glider perimeter area radius slope translate rotate "
        "reflect dilate"
    ).split()
)

GEOMETRY_NAMES: frozenset[str] = frozenset(
    {
        # objects
        "segment", "vector", "line", "ray", "circle", "arc", "polygon",
        # constructions (a point or an object comes out)
        "midpoint", "parallel", "perpendicular", "bisector",
        "intersection", "glider",
        # transformations (same shape as the argument)
        "translate", "rotate", "reflect", "dilate",
    }
)

# Phase 11: solid primitives (3D only).
_SOLID_NAMES = tuple("sphere triangle".split())

SPECIAL_FORMS: frozenset[str] = frozenset({"sum", "prod", "int"})

FUNCTIONS: frozenset[str] = (
    frozenset(
        _TRIG
        + _OTHER_FUNCTIONS
        + _LIST_FUNCTIONS
        + _POINT_FUNCTIONS
        + _GEOMETRY_FUNCTIONS
        + _SOLID_NAMES
        + _STAT_FUNCTIONS
        + _DISTRIBUTIONS
    )
    | SPECIAL_FORMS
    | DIST_MEMBERS
)

CONSTANTS: frozenset[str] = frozenset({"pi", "e", "tau", "infinity"})

# Words the parser uses as syntax ("for" in list comprehensions, "with" for
# local substitution); they cannot be plain variable names.
CONTROL_WORDS: frozenset[str] = frozenset({"for", "with"})

# Greek letters, as single characters: they act as one letter each and their
# canonical name is the full spelling.
GREEK_LOWER: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "ο": "omicron",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "ϑ": "theta",
    "ϕ": "phi",
}

GREEK_UPPER: dict[str, str] = {
    chr(ord(lo) - 32): name for lo, name in list(GREEK_LOWER.items())[:24]
}

# Full spellings of Greek letters count as reserved words when the lexer
# splits a run of letters ("theta" is one name, not t-h-e-t-a).
GREEK_WORDS: frozenset[str] = frozenset(GREEK_LOWER.values())

RESERVED_NAMES: frozenset[str] = (
    FUNCTIONS | CONSTANTS | CONTROL_WORDS | GREEK_WORDS | {"infinity"}
)

# "log" with a subscript (log_2, log_x) and "ln" are calls too.
_LOG_NAME_RE = re.compile(r"^(?:ln|log)_[A-Za-z0-9]+$")


def is_function_name(name: str) -> bool:
    """True when ``name`` is a reserved function: ``(args)`` becomes a Call."""
    if name in FUNCTIONS:
        return True
    return bool(_LOG_NAME_RE.match(name))


def is_greek_letter(ch: str) -> bool:
    return ch in GREEK_LOWER or ch in GREEK_UPPER


def greek_name(ch: str) -> str:
    if ch in GREEK_LOWER:
        return GREEK_LOWER[ch]
    return GREEK_UPPER[ch]


def ascii_letters(text: str) -> str:
    """Replace every Greek letter in ``text`` with its ASCII name."""
    out: list[str] = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
        elif ch in GREEK_LOWER:
            out.append(GREEK_LOWER[ch])
        elif ch in GREEK_UPPER:
            out.append(GREEK_UPPER[ch])
        else:
            out.append(ch)
    return "".join(out)


def canonical_name(raw: str) -> str:
    """ASCII name for a lexed token: Greek letters replaced (head and
    subscript), everything else kept."""
    return ascii_letters(raw)
