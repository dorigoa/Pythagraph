"""Path order for segments that come out of a cell-by-cell extraction.

Marching squares emits segments in grid order: neighbours in the array are
not neighbours on the curve.  Dashes (arc length accumulated along the
array) and the SVG paths need the real order, rebuilt here from the
integer identity of the lattice edge each segment end lies on.
"""

from __future__ import annotations

import numpy as np


def chain_segments(ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order segments along their paths.

    ``ends`` is ``(n, 2)`` int64: the lattice edge key of both ends of each
    segment.  A lattice edge belongs to two cells, so a key appears at most
    twice and every connected piece is a simple path or a closed loop.

    Returns ``(order, flip, groups)``: the segment indices in path order,
    whether each one has to be reversed, and one int32 id per path
    (contiguous runs).  The walk is a plain loop over the segments of the
    curve, far fewer than the cells, with constant work for each.
    """
    n = int(ends.shape[0])
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, dtype=bool), np.zeros(0, np.int32)
    # Segment ``s`` has the two half-ends ``2 s`` and ``2 s + 1``; ``mate``
    # is the half-end of the next segment sharing the same key, or -1.
    flat = ends.reshape(-1)
    by_key = np.argsort(flat, kind="stable")
    same = np.flatnonzero(flat[by_key][1:] == flat[by_key][:-1])
    first, second = by_key[same], by_key[same + 1]
    mates = np.full(2 * n, -1, dtype=np.int64)
    mates[first] = second
    mates[second] = first

    # Open paths start from a free end; what is left are closed loops.
    starts = np.r_[np.flatnonzero(mates < 0), np.arange(0, 2 * n, 2)].tolist()
    mate = mates.tolist()
    seen = bytearray(n)
    walk: list[int] = []
    path: list[int] = []
    current = 0
    for start in starts:
        if seen[start >> 1]:
            continue
        end = start
        while end >= 0 and not seen[end >> 1]:
            seen[end >> 1] = 1
            walk.append(end)
            path.append(current)
            end = mate[end ^ 1]  # leave from the other end of the segment
        current += 1
    entry = np.array(walk, dtype=np.int64)
    return entry >> 1, (entry & 1).astype(bool), np.array(path, dtype=np.int32)


def split_groups(groups: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Group ids of the kept segments, with a new group after every hole.

    Without the split a path that loses its middle would be joined by a
    straight line in the SVG export.
    """
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return np.zeros(0, np.int32)
    kept = groups[idx]
    new_run = np.r_[True, (np.diff(idx) != 1) | (kept[1:] != kept[:-1])]
    return (np.cumsum(new_run) - 1).astype(np.int32)
