"""Soft decoding of MGC+ sequences (marker periods 1 and 2; l = 8, binary also l = 7) from one or several reads.

Used for multi-read decoding of DNA sequences, and as the soft fallback of the single-read decoders
(DNA and binary) when the hard marker decoder fails.

1. A BCJR pass over the drift trellis of each read (marker symbols fixed, other symbols free) gives
   per-symbol probabilities. The reads' probabilities are multiplied, and a second BCJR pass uses the
   product as prior. The second pass also gives each read's drift at the end of every marked group,
   which cuts the read into one segment per group.
2. Block maximum likelihood: for every group (its blocks and their marker, or the unmarked final block or
   group of blocks) the most probable candidates are scored against all reads' segments, giving a
   probability distribution for each Reed-Solomon symbol. In protected mode the check-parity codeword at
   the end of the sequence is scored against the whole check-parity codebook.
3. Chase decoding of the Reed-Solomon code (mgcp.utils.chase): the e least reliable symbols are erased and
   test vectors are tried in order of probability; the first one decoding to a word with
   erasures + 2 * errors <= c1 is accepted (the c2 check parities are kept for detection).

DNA (alphabet A, C, G, T; 4-nt blocks; marker AC) and binary (l-bit blocks; marker 001) share the same
code: the channel model is the i.i.d. insertion/deletion/substitution channel over an alphabet of size 4 or 2
(an insertion is a random symbol followed by the transmitted one; a substitution is another symbol, chosen
uniformly).

Products over reads are rescaled at every step, so they do not underflow with many reads.

Within one sequence, the BCJR of each read (both passes) and the block maximum likelihood of each group can run
in parallel worker processes (`processes` > 1). The results are identical to the sequential decoder. The pool
is created on first use, reused by later calls in the same process, rebuilt when the requested size changes and
shut down when the process exits.
"""
import atexit
import heapq
import math
import multiprocessing.util
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit
from reedsolo import RSCodec

from mgcp.utils import chase as _chase_module

SUPPORTED_L = 8                # DNA
SUPPORTED_L_BINARY = (7, 8)    # binary
MARKER_PERIODS = (1, 2)
MARKER_PERIOD = 2              # default marker period
MAX_READS = 50                 # reads used per sequence; more are subsampled at random
MAX_TEST_VECTORS = 5000        # Chase test vectors per sequence
CANDIDATES_PER_BLOCK = 512     # candidates scored per group in the block maximum-likelihood step
DNA_TO_QUAT = {"A": 0, "T": 1, "C": 2, "G": 3}
_MARKER = np.array([0, 2], dtype=np.int64)       # 'A', 'C'
_BLOCK_NT = SUPPORTED_L // 2                      # 4 nt per RS symbol
_GROUP_NT = 2 * _BLOCK_NT + 2                     # two blocks + marker (DNA, marker period 2)

# alphabet size, channel symbols per bit of an RS symbol, supported l, marker, length of the protected-mode
# check-parity codeword
_KINDS = {
    "dna": {"A": 4, "bits_per_symbol": 2, "l": (SUPPORTED_L,), "marker": _MARKER, "tail": 12},
    "binary": {"A": 2, "bits_per_symbol": 1, "l": SUPPORTED_L_BINARY, "marker": np.array([0, 0, 1], dtype=np.int64),
               "tail": 22},
}


def erasure_count(c1):
    """Number of least reliable symbols the Chase decoder erases.

    The largest e with e = c1 - 2t (so e has the parity of c1) and t = min(ceil((c1 + 6) / 4), floor(c1 / 2)):
    c1 = 6 -> 0, 9 -> 1, 10 -> 2, 14 -> 4, 16 -> 4.
    """
    c1 = int(c1)
    return max(c1 % 2, c1 - 2 * math.ceil((c1 + 6) / 4))


def _spec(kind):
    try:
        return _KINDS[kind]
    except KeyError:
        raise ValueError(f"kind must be 'dna' or 'binary', got {kind!r}.") from None


def supports_l(l, kind="dna"):
    """True if the soft decoder supports symbol size l for this kind."""
    return int(l) in _spec(kind)["l"]


def _block_len(l, kind):
    """Channel symbols per l-bit RS symbol (4 nt for DNA, l bits for binary)."""
    spec = _spec(kind)
    if not supports_l(l, kind):
        allowed = " or ".join(str(x) for x in spec["l"])
        raise ValueError(f"Soft decoding of {kind} sequences supports l = {allowed} (got {l}).")
    return int(l) // spec["bits_per_symbol"]


# ============================================================
#                  Channel model and BCJR
# ============================================================

@njit(cache=True)
def _likelihood(read, codeword, pd, ps, pi, A):
    """P(read | codeword) for the i.i.d. insertion/deletion/substitution channel over A symbols
    (an insertion is a random symbol followed by the transmitted symbol)."""
    n = codeword.shape[0]
    m = read.shape[0]
    dp = np.zeros((n + 1, m + 1))
    dp[0, 0] = 1.0
    for i in range(n):
        x = codeword[i]
        for j in range(m + 1):
            base = dp[i, j]
            if base == 0.0:
                continue
            dp[i + 1, j] += base * pd
            if j + 1 <= m:
                if read[j] == x:
                    dp[i + 1, j + 1] += base * (1 - pd - ps - pi)
                else:
                    dp[i + 1, j + 1] += base * ps / (A - 1)
            if j + 2 <= m:
                if x == read[j + 1]:
                    dp[i + 1, j + 2] += base * pi / A
    return dp[n, m]


@njit(cache=True)
def _branch(read, i, df, db, x, ps, pd, pi, doff, A):
    """Branch metric of codeword position i (1-based) from drift db to df for symbol x."""
    m = read.shape[0]
    if df == db + 1:                                  # insertion before x
        j = i + db - doff
        if 0 <= j < m and read[j] == x:
            return pi / A
        return 0.0
    if df == db:                                      # x received (correct or substituted)
        j = i - 1 + db - doff
        if 0 <= j < m:
            if read[j] == x:
                return 1 - ps - pd - pi
            return ps / (A - 1)
        return 0.0
    if df == db - 1:                                  # deletion
        return pd
    return 0.0


@njit(cache=True)
def _bcjr(read, n_cw, pxi, fixed, pd, ps, pi, bounds, A):
    """Forward-backward over the drift trellis of one read.

    pxi: (n_cw, A) prior per codeword symbol; fixed[i] >= 0 marks a known (marker) symbol.
    Returns the per-symbol probabilities (without the symbol's own prior) and the most likely drift at each
    codeword boundary in `bounds`.
    """
    dff = read.shape[0] - n_cw
    doff = int(5 * math.sqrt(n_cw * pd / (1 - pd)))
    doff = doff if doff > abs(dff) else 2 * doff
    doff = abs(dff) + 10 if doff < abs(dff) else doff
    doff = 30 if doff < 30 else doff
    nd = 2 * doff + 1

    alpha = np.zeros((n_cw + 1, nd))
    beta = np.zeros((n_cw + 1, nd))
    gamma = np.zeros((n_cw + 1, nd, 3, A))           # gamma[i, db, df - db + 1, x]
    alpha[0, doff] = 1.0
    beta[n_cw, dff + doff] = 1.0
    app = np.zeros((n_cw, A))

    for i in range(1, n_cw + 1):
        f = fixed[i - 1]
        for db in range(nd):
            a = alpha[i - 1, db]
            if a == 0.0:
                continue
            for t in range(3):
                df = db + t - 1
                if df < 0 or df >= nd:
                    continue
                if f < 0:
                    for x in range(A):
                        kv = _branch(read, i, df, db, x, ps, pd, pi, doff, A)
                        gamma[i, db, t, x] = kv
                        alpha[i, df] += kv * a * pxi[i - 1, x]
                else:
                    kv = _branch(read, i, df, db, f, ps, pd, pi, doff, A)
                    gamma[i, db, t, f] = kv
                    alpha[i, df] += kv * a
        s = alpha[i].sum()
        if s > 0:
            alpha[i] /= s

    for i in range(n_cw, 0, -1):
        f = fixed[i - 1]
        for df in range(nd):
            b = beta[i, df]
            if b == 0.0:
                continue
            for t in range(3):
                db = df - t + 1
                if db < 0 or db >= nd:
                    continue
                if f < 0:
                    for x in range(A):
                        g = gamma[i, db, t, x]
                        beta[i - 1, db] += g * b * pxi[i - 1, x]
                        app[i - 1, x] += alpha[i - 1, db] * g * b
                else:
                    g = gamma[i, db, t, f]
                    beta[i - 1, db] += g * b
                    app[i - 1, f] += alpha[i - 1, db] * g * b
        s = beta[i - 1].sum()
        if s > 0:
            beta[i - 1] /= s

    offsets = np.zeros(bounds.shape[0], dtype=np.int64)
    for j in range(bounds.shape[0]):
        b = bounds[j]
        offsets[j] = np.argmax(alpha[b] * beta[b]) - doff
    return app, offsets


def _product_over_reads(apps):
    """Normalized per-symbol product of the reads' probabilities, rescaled after every read."""
    uniform = 1.0 / apps[0].shape[1]
    out = np.ones_like(apps[0])
    for a in apps:
        s = a.sum(axis=1, keepdims=True)
        a = np.where(s > 0, a / np.where(s > 0, s, 1.0), uniform)    # a row without information: uniform
        out = out * a
        t = out.sum(axis=1, keepdims=True)
        out = np.where(t > 0, out / np.where(t > 0, t, 1.0), uniform)
    return out


# ============================================================
#               Block maximum likelihood
# ============================================================

@njit(cache=True)
def _to_digits(num, n, A):
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        out[i] = num % A
        num //= A
    return out


@njit(cache=True)
def _from_digits(d, A):
    v = 0
    p = 1
    for i in range(d.shape[0]):
        v += d[i] * p
        p *= A
    return v


@njit(cache=True)
def _symbol(d, start, nb, A):
    """RS symbol value of the nb symbols d[start:start + nb] (first one most significant)."""
    v = 0
    for i in range(nb):
        v = v * A + d[start + i]
    return v


@njit(cache=True)
def _top_k(apps, L, A):
    """The L most probable combinations of len(apps) independent symbols (heap search).
    Returns their probabilities and indices (symbol i is base-A digit i, least significant first)."""
    n = apps.shape[0]
    order = np.empty((n, A), dtype=np.int64)
    vals = np.empty((n, A))
    for i in range(n):
        o = np.argsort(apps[i])[::-1]
        for r in range(A):
            order[i, r] = o[r]
            vals[i, r] = apps[i, o[r]]
    total = A ** n
    if L > total:
        L = total
    top_values = np.empty(L)
    top_indices = np.empty(L, dtype=np.int64)
    start = 1.0
    for i in range(n):
        start *= vals[i, 0]
    heap = [(-start, 0)]
    visited = {0}
    count = 0
    while count < L and len(heap) > 0:
        neg, code = heapq.heappop(heap)
        idx = _to_digits(code, n, A)
        value = -neg
        top_values[count] = value
        orig = np.empty(n, dtype=np.int64)
        for d in range(n):
            orig[d] = order[d, idx[d]]
        top_indices[count] = _from_digits(orig, A)
        count += 1
        for d in range(n):
            if idx[d] < A - 1:
                new = idx.copy()
                new[d] += 1
                c = _from_digits(new, A)
                if c not in visited:
                    visited.add(c)
                    if vals[d, idx[d]] > 0:
                        nv = value / vals[d, idx[d]] * vals[d, new[d]]
                    else:
                        nv = 1.0
                        for e in range(n):
                            nv *= vals[e, new[e]]
                    heapq.heappush(heap, (-nv, c))
    return top_values[:count], top_indices[:count]


@njit(cache=True)
def _rescaled_product(lk):
    """Normalized product over rows (reads) of lk (reads x candidates), rescaled after every read."""
    C = lk.shape[1]
    out = np.ones(C)
    for t in range(lk.shape[0]):
        m = lk[t].max()
        if m <= 0:
            continue                                   # this read gives no information
        for c in range(C):
            out[c] *= lk[t, c] / m
        s = out.sum()
        if s > 0:
            out /= s
    s = out.sum()
    if s > 0:
        return out / s
    return np.full(C, 1.0 / C)


@njit(cache=True)
def _block_ml(seg_data, seg_start, apps, suffix, pd, ps, pi, L, A):
    """Probabilities of the L most probable candidates for a group of len(apps) symbols followed by the
    known symbols `suffix`, given every read's segment (seg_data[seg_start[t]:seg_start[t + 1]])."""
    n = apps.shape[0]
    R = seg_start.shape[0] - 1
    values, indexes = _top_k(apps, L, A)
    C = values.shape[0]
    lk = np.zeros((R, C))
    cw = np.empty(n + suffix.shape[0], dtype=np.int64)
    for c in range(C):
        d = _to_digits(indexes[c], n, A)
        for i in range(n):
            cw[i] = d[i]
        for i in range(suffix.shape[0]):
            cw[n + i] = suffix[i]
        pr = values[c] ** (1.0 / R)
        for t in range(R):
            lk[t, c] = _likelihood(seg_data[seg_start[t]:seg_start[t + 1]], cw, pd, ps, pi, A) * pr
    return indexes, _rescaled_product(lk)


@njit(cache=True)
def _group_symbols(indexes, probs, n_blocks, nb, A):
    """Distribution of each of the group's RS symbols (n_blocks x A^nb) from its candidates."""
    out = np.zeros((n_blocks, A ** nb))
    for c in range(indexes.shape[0]):
        d = _to_digits(indexes[c], n_blocks * nb, A)
        for b in range(n_blocks):
            out[b, _symbol(d, b * nb, nb, A)] += probs[c]
    for b in range(n_blocks):
        out[b] /= out[b].sum()
    return out


@njit(cache=True)
def _codebook_ml(seg_data, seg_start, apps, codebook, pd, ps, pi, A):
    """Probability of each check-parity codebook word (index = check-parity value) given the reads'
    tail segments, with the symbol probabilities `apps` of the tail as prior."""
    R = seg_start.shape[0] - 1
    C = codebook.shape[0]
    lk = np.zeros((R, C))
    for c in range(C):
        prior = 1.0
        for j in range(codebook.shape[1]):
            prior *= apps[j, codebook[c, j]]
        pr = prior ** (1.0 / R)
        for t in range(R):
            lk[t, c] = _likelihood(seg_data[seg_start[t]:seg_start[t + 1]], codebook[c], pd, ps, pi, A) * pr
    return _rescaled_product(lk)


# ============================================================
#                        Chase decoding
# ============================================================

def _chase(prs, n_erasures, c1, rscode, max_test_vectors=MAX_TEST_VECTORS):
    """Erase the n_erasures highest-entropy symbols, try test vectors in order of probability and accept
    the first one decoding to a word with erasures + 2 * errors <= c1.
    Returns (codeword or None, test vectors tried)."""
    return _chase_module.chase(prs, n_erasures, c1, rscode, max_test_vectors)


# ============================================================
#                          Front end
# ============================================================

def _layout(K, c1, c2, check_parity_mode, marker_period=MARKER_PERIOD, kind="dna", l=SUPPORTED_L):
    """Codeword layout: fixed symbols (-1 = free), group boundaries, number of marked groups and the
    length of the unmarked tail (symbols). A group is marker_period blocks followed by a marker."""
    spec = _spec(kind)
    if marker_period not in MARKER_PERIODS:
        raise ValueError(f"Soft decoding supports marker periods 1 and 2 (got {marker_period}).")
    p, blk, marker = marker_period, _block_len(l, kind), spec["marker"].tolist()
    if p == 2 and (K + c1) % 2:
        raise ValueError(f"Marker period 2 needs an even number of data blocks + guess parities (got {K + c1}).")
    if check_parity_mode == "protected":
        groups = (K + c1) // p                        # every group marked, then the check-parity codeword
        tail = spec["tail"]
    else:
        N = K + c1 + c2
        final = p if N % p == 0 else N % p            # final unmarked block or group of blocks
        groups = (N - final) // p
        tail = blk * final
    group_len = p * blk + len(marker)
    fixed = ([-1] * (p * blk) + marker) * groups + [-1] * tail
    bounds = np.array([group_len * (j + 1) for j in range(groups)], dtype=np.int64)
    return np.array(fixed, dtype=np.int64), bounds, groups, tail


def _segments(read, bounds, offsets):
    """Cut a read at the estimated group boundaries (one segment per group, plus the tail)."""
    m = len(read)
    cuts = [min(max(int(b + o), 0), m) for b, o in zip(bounds, offsets)]
    segs, start = [], 0
    for c in cuts:
        segs.append(read[start:max(c, start)])
        start = max(c, start)
    segs.append(read[start:])
    return segs


def _csr(segs):
    starts = np.zeros(len(segs) + 1, dtype=np.int64)
    for i, s in enumerate(segs):
        starts[i + 1] = starts[i] + len(s)
    data = np.concatenate(segs).astype(np.int64) if starts[-1] > 0 else np.zeros(0, dtype=np.int64)
    return data, starts


def _to_quat_read(read):
    try:
        return np.array([DNA_TO_QUAT[b] for b in str(read).strip().upper()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Reads must contain only A, C, G and T (found {exc.args[0]!r}).") from None


def _to_bit_read(read):
    bits = [int(b) for b in (read.strip() if isinstance(read, str) else read)]
    if any(b not in (0, 1) for b in bits):
        raise ValueError("Binary reads must contain only 0 and 1.")
    return np.array(bits, dtype=np.int64)


def _codebook_array(codebook, kind, l=SUPPORTED_L):
    """The first 2^l check-parity codewords (one per value of the check parity)."""
    if kind == "dna":
        if codebook is None:
            from mgcp.utils.loader import load_codebook_dna
            codebook = load_codebook_dna()
        return np.array([[DNA_TO_QUAT[b] for b in w] for w in codebook[:2 ** l]], dtype=np.int64)
    if codebook is None:
        from mgcp.utils.loader import load_codebook_binary
        codebook = load_codebook_binary()
    return np.array([[int(b) for b in w] for w in codebook[:2 ** l]], dtype=np.int64)


def _bcjr_task(args):
    read, n_cw, pxi, fixed, pd, ps, pi, bounds, A = args
    return _bcjr(read, n_cw, pxi, fixed, pd, ps, pi, bounds, A)


def _group_task(args):
    """Block maximum likelihood of one group: the distribution of each of its RS symbols."""
    data, starts, apps, pd, ps, pi, codebook, suffix, n_blocks, nb, A = args
    if codebook is not None:
        return (_codebook_ml(data, starts, apps, codebook, pd, ps, pi, A),)
    idx, probs = _block_ml(data, starts, apps, suffix, pd, ps, pi, CANDIDATES_PER_BLOCK, A)
    return tuple(_group_symbols(idx, probs, n_blocks, nb, A))


# ------------------------------------------------------------------ worker pool (within one sequence)

_POOL = None
_POOL_SIZE = 0
_POOL_PID = None


def shutdown_pool():
    """Shut down this process's within-sequence worker pool (it is recreated on the next parallel decode)."""
    global _POOL, _POOL_SIZE, _POOL_PID
    if _POOL is not None and _POOL_PID == os.getpid():
        _POOL.shutdown(wait=True, cancel_futures=True)
    _POOL, _POOL_SIZE, _POOL_PID = None, 0, None


def _get_pool(processes):
    """This process's pool of `processes` workers: reused while the size is the same, rebuilt otherwise.
    A pool inherited from a parent process (fork) is never used: each process creates its own."""
    global _POOL, _POOL_SIZE, _POOL_PID
    if _POOL is not None and _POOL_PID == os.getpid() and _POOL_SIZE == processes:
        return _POOL
    shutdown_pool()
    warm_up()                                      # compiled before the workers start, so they inherit it
    _POOL = ProcessPoolExecutor(max_workers=processes)
    _POOL_SIZE, _POOL_PID = processes, os.getpid()
    if multiprocessing.current_process().name != "MainProcess":
        # worker processes exit without running atexit handlers, but they do run multiprocessing finalizers
        multiprocessing.util.Finalize(None, shutdown_pool, exitpriority=100)
    return _POOL


atexit.register(shutdown_pool)


def _run(func, tasks, pool):
    return list(pool.map(func, tasks)) if pool is not None else [func(t) for t in tasks]


def symbol_probabilities(reads, K, c1, c2, check_parity_mode, Pd, Pi, Ps, codebook=None, n=None, processes=1,
                         marker_period=MARKER_PERIOD, kind="dna", l=SUPPORTED_L):
    """Soft front end: (K + c1 + c2) x 2^l probabilities of the RS symbols given the reads.

    kind: "dna" (reads are A/C/G/T strings; l = 8) or "binary" (reads are sequences of 0/1; l = 7 or 8).
    processes > 1 runs the BCJR of each read and the block maximum likelihood of each group in a pool of that
    many worker processes (identical results)."""
    spec = _spec(kind)
    A, blk, p = spec["A"], _block_len(l, kind), marker_period
    fixed, bounds, groups, tail_len = _layout(K, c1, c2, check_parity_mode, marker_period, kind, l)
    n_cw = len(fixed)
    if n is not None and int(n) != n_cw:
        raise ValueError(f"Metadata length n={n} does not match the marker-period-{p} layout ({n_cw} symbols).")
    N = K + c1 + c2
    group_len = p * blk + len(spec["marker"])
    pd, pi, ps = float(Pd), float(Pi), float(Ps)
    reads = [_to_quat_read(r) if kind == "dna" else _to_bit_read(r) for r in reads]
    pool = _get_pool(int(processes)) if int(processes) > 1 else None

    priors = np.full((n_cw, A), 1.0 / A)
    for i, f in enumerate(fixed):
        if f >= 0:
            priors[i] = 0.0
            priors[i, f] = 1.0
    first = _run(_bcjr_task, [(r, n_cw, priors, fixed, pd, ps, pi, bounds, A) for r in reads], pool)
    ss = _product_over_reads([a for a, _ in first])
    second = _run(_bcjr_task, [(r, n_cw, ss, fixed, pd, ps, pi, bounds, A) for r in reads], pool)
    ss2 = _product_over_reads([a for a, _ in second])
    segs = [_segments(r, bounds, offs) for r, (_, offs) in zip(reads, second)]

    tasks = []
    for j in range(groups):
        data, starts = _csr([s[j] for s in segs])
        tasks.append((data, starts, ss2[j * group_len:j * group_len + p * blk], pd, ps, pi, None,
                      spec["marker"], p, blk, A))
    data, starts = _csr([s[groups] for s in segs])
    tail_apps = ss2[n_cw - tail_len:]
    if check_parity_mode == "protected":
        tasks.append((data, starts, tail_apps, pd, ps, pi, _codebook_array(codebook, kind, l), None, 1, blk, A))
    else:
        tasks.append((data, starts, tail_apps, pd, ps, pi, None, np.zeros(0, dtype=np.int64),
                      tail_len // blk, blk, A))
    results = _run(_group_task, tasks, pool)

    prs = np.zeros((N, 2 ** int(l)))
    for j in range(groups):
        for b in range(p):
            prs[p * j + b] = results[j][b]
    tail = results[groups]
    if check_parity_mode == "protected":
        prs[N - 1] = tail[0]
    else:
        for i, row in enumerate(tail):
            prs[p * groups + i] = row
    return prs


def warm_up():
    """Compile (or load from cache) the numba kernels, e.g. before forking worker processes."""
    symbol_probabilities(["TTTAGGTCACAGCCTTGAACGTTACTAAACATCACAAGACATCG"] * 2, 4, 4, 1, "unprotected",
                         0.01, 0.01, 0.01)
    symbol_probabilities(["A" * 30] * 2, 2, 0, 1, "protected", 0.01, 0.01, 0.01)
    symbol_probabilities([[0, 1, 1] * 20] * 2, 2, 2, 1, "unprotected", 0.01, 0.01, 0.01, marker_period=1,
                         kind="binary")
    symbol_probabilities([[0, 1, 1] * 20] * 2, 2, 2, 1, "unprotected", 0.01, 0.01, 0.01, marker_period=1,
                         kind="binary", l=7)
    _chase_module.warm_up()


def select_reads(reads, seed=0, max_reads=MAX_READS):
    """At most max_reads reads, chosen at random with a fixed seed (order kept)."""
    reads = list(reads)
    if len(reads) <= max_reads:
        return reads
    keep = np.sort(np.random.default_rng(seed).choice(len(reads), size=max_reads, replace=False))
    return [reads[i] for i in keep]


def decode_reads(reads, K, c1, c2, check_parity_mode, Pd, Pi, Ps, codebook=None, n=None, processes=1,
                 marker_period=MARKER_PERIOD, kind="dna", max_test_vectors=MAX_TEST_VECTORS, l=SUPPORTED_L):
    """Soft decoding of one or several reads of one MGC+ sequence (marker period 1 or 2; l = 8, binary
    also l = 7).
    processes > 1 parallelizes the front end within the sequence (identical results).
    Returns (decoded bits or None, diagnostics)."""
    prs = symbol_probabilities(reads, K, c1, c2, check_parity_mode, Pd, Pi, Ps, codebook=codebook, n=n,
                               processes=processes, marker_period=marker_period, kind=kind, l=l)
    e = erasure_count(c1)
    l = int(l)
    rscode = RSCodec(c1 + c2, c_exp=l)
    codeword, tried = _chase(prs, e, c1, rscode, max_test_vectors)
    info = {"erasures": e, "test_vectors": tried}
    if codeword is None:
        return None, info
    bits = [(int(s) >> (l - 1 - b)) & 1 for s in codeword[:K] for b in range(l)]
    return bits, info
