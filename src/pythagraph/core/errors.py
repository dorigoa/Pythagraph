"""User-facing math errors: Italian message plus position in the source text."""

from __future__ import annotations


class MathError(Exception):
    """Error caused by user input.

    ``start`` and ``end`` are character offsets in the input text and may be
    ``None`` when the error has no position.
    """

    def __init__(self, message: str, start: int | None = None, end: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.start = start
        self.end = end
