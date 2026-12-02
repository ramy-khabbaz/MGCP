"""Fast check-parity tail decoding (same results as the original row-by-row scan).

The decoders read the check-parity tail by scanning the codebook in order and returning the
first codeword within distance (d_min - 1) // 2 of the received tail, or else the first codeword
at minimum distance. This module computes the distances to all codewords at once with NumPy
(one dynamic-programming table per codeword, filled column by column for all codewords
together) and applies exactly that selection rule.

Two distances are supported, matching the decoders:
  * suffix=True:  suffix sequence-Levenshtein distance (period-0 decoders), i.e. on the reversed
    sequences, min over D[i][n] (i >= 1) and D[m][j] (j >= 1);
  * suffix=False: plain Levenshtein distance (marker decoders, periods 1 and 2).
"""
import numpy as np

_CODEBOOK_CACHE = {}


def _symbol(x):
    return int(x) if isinstance(x, (int, np.integer)) else ord(x)


def _codebook_array(codebook, suffix):
    key = (suffix, tuple(r if isinstance(r, str) else tuple(r) for r in codebook))
    arr = _CODEBOOK_CACHE.get(key)
    if arr is None:
        arr = np.array([[_symbol(x) for x in row] for row in codebook], dtype=np.int64)
        if suffix:
            arr = arr[:, ::-1].copy()
        if len(_CODEBOOK_CACHE) > 16:
            _CODEBOOK_CACHE.clear()
        _CODEBOOK_CACHE[key] = arr
    return arr


def codebook_distances(codebook, v, suffix):
    """Distances from the received tail v to every codeword (int64 array)."""
    C = _codebook_array(codebook, suffix)
    B = np.array([_symbol(x) for x in v], dtype=np.int64)
    if suffix:
        B = B[::-1]
    rows, m = C.shape
    n = B.size
    prev = np.tile(np.arange(n + 1, dtype=np.int64), (rows, 1))     # D[0][j] = j
    best_last_col = np.full(rows, np.iinfo(np.int64).max, dtype=np.int64)
    for i in range(1, m + 1):
        cost = (C[:, i - 1][:, None] != B[None, :]).astype(np.int64)
        start = np.minimum(prev[:, :-1] + cost, prev[:, 1:] + 1)     # substitution / deletion
        curr = np.empty_like(prev)
        curr[:, 0] = i
        for j in range(1, n + 1):                                    # insertion (left neighbour)
            curr[:, j] = np.minimum(start[:, j - 1], curr[:, j - 1] + 1)
        best_last_col = np.minimum(best_last_col, curr[:, n])
        prev = curr
    if not suffix:
        return prev[:, n]
    return np.minimum(best_last_col, prev[:, 1:].min(axis=1))


def find_min_distance_row(codebook, v, d_min, suffix):
    """(index, distance) of the decoded codeword: the first codeword within (d_min - 1) // 2, or
    else the first codeword at minimum distance (the result of scanning the rows in order)."""
    d = codebook_distances(codebook, v, suffix)
    hits = np.flatnonzero(d <= (d_min - 1) // 2)
    i = int(hits[0]) if hits.size else int(np.argmin(d))
    return i, int(d[i])
