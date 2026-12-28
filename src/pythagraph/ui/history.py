"""Undo / redo as document snapshots (no inverse commands).

Every recorded step stores a deep copy of the whole ``Document``: simple,
robust, and the view (camera) is trivially excluded because the controller
never moves the camera through the document.  Consecutive edits of one
operation are *grouped* into a single step: typing in the same row within a
short time window, or one slider/point drag (recorded at grab, the moves
and the release add nothing).  ``Ctrl+Z`` itself is wired at window level
so it works even while a text editor has the focus.
"""

from __future__ import annotations

import copy
import time
from typing import Any

MAX_STEPS = 200
GROUP_SECONDS = 1.0


class History:
    """Two snapshot stacks with time-grouping of equal keys."""

    def __init__(self) -> None:
        self._undo: list[Any] = []
        self._redo: list[Any] = []
        self._group: object = None
        self._last = 0.0

    def clear(self) -> None:
        """Forget everything (new document, file opened)."""
        self._undo.clear()
        self._redo.clear()
        self._group = None

    def before(self, doc: Any, key: object = None) -> None:
        """Call *before* a document change; ``doc`` is what gets stored.

        ``key`` identifies the operation to group (``("text", 3)``,
        ``("slider", 7)``...); ``None`` never groups.
        """
        now = time.monotonic()
        if (
            key is not None
            and self._group == key
            and now - self._last < GROUP_SECONDS
        ):
            self._last = now
            return
        self._undo.append(copy.deepcopy(doc))
        if len(self._undo) > MAX_STEPS:
            self._undo.pop(0)
        self._redo.clear()
        self._group = key
        self._last = now

    def end_group(self) -> None:
        """Close the current operation (slider released, drag ended)."""
        self._group = None

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self, doc: Any) -> Any:
        """Return the previous snapshot, or ``None`` when history is empty."""
        if not self._undo:
            return None
        self._redo.append(copy.deepcopy(doc))
        self.end_group()
        return self._undo.pop()

    def redo(self, doc: Any) -> Any:
        """Return the next snapshot, or ``None`` when nothing was undone."""
        if not self._redo:
            return None
        self._undo.append(copy.deepcopy(doc))
        self.end_group()
        return self._redo.pop()
