"""Candidate-search helpers shared by the marker decoders (marker periods 1 and 2, DNA and binary)."""
import numpy as np


def order_near(patterns, reference):
    """Candidates closest to the trellis estimate first (distance, then blocks touched, then size)."""
    if patterns.size == 0:
        return patterns
    distance = np.sum(np.abs(patterns - reference), axis=1)
    support = np.count_nonzero(patterns, axis=1)
    magnitude = np.sum(np.abs(patterns), axis=1)
    return patterns[np.lexsort((np.arange(len(patterns)), magnitude, support, distance))]


def combine_patterns(all_sets, b, limit=None):
    """All sums of one pattern per set (depth-first, in set order) whose entries stay <= b, up to limit."""
    out = []
    if not all_sets:
        return out

    def rec(current, i):
        if limit is not None and len(out) >= limit:
            return
        if i == len(all_sets):
            if np.all(current <= b):
                out.append(current.copy())
            return
        for pattern in all_sets[i]:
            if limit is not None and len(out) >= limit:
                break
            rec(pattern.copy() if current is None else current + pattern, i + 1)

    rec(None, 0)
    return out
