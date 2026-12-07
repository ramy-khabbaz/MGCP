"""Soft decoding of MGC+ sequences (marker periods 1 and 2; l = 8, binary also l = 7) from one or several reads.

Used for multi-read decoding of DNA sequences, and as the soft fallback of the single-read decoders
(DNA and binary) when the hard marker decoder fails.

1. Block detector: one BCJR pass over the drift trellis of each read (marker symbols fixed, other symbols
   uniform) gives the joint likelihood of every value of every Reed-Solomon symbol: the symbol's channel
   symbols are run through the trellis fixed to that value, between the forward and backward probabilities at
   the symbol's boundaries (summed over the drifts there). With several reads, the pass is repeated once per
   read with a prior from the other reads (exchange): the product of their symbol likelihoods, marginalized to
   each channel symbol. A read's likelihood of a symbol leaves out that symbol's own prior, so no read's
   evidence enters its own score. The reads' likelihoods (of the exchange pass) are multiplied. In
   protected mode the check-parity codeword at the end of the sequence is scored against the whole
   check-parity codebook, on each read's tail segment (cut at the drift the pass estimates at the last
   marker).
2. Chase decoding of the Reed-Solomon code (mgcp.utils.chase): the e least reliable symbols are erased and
   test vectors are tried in order of probability; the first one decoding to a word with
   erasures + 2 * errors <= c1 is accepted (the c2 check parities are kept for detection).

DNA (alphabet A, C, G, T; 4-nt blocks; marker AC) and binary (l-bit blocks; marker 001) share the same
code: the channel model is the i.i.d. insertion/deletion/substitution channel over an alphabet of size 4 or 2
(an insertion is a random symbol followed by the transmitted one; a substitution is another symbol, chosen
uniformly).

Products over reads are rescaled at every step, so they do not underflow with many reads.

Within one sequence, the BCJR of each read can run in parallel worker processes (`processes` > 1). The results
are identical to the sequential decoder. The pool is created on first use, reused by later calls in the same
process, rebuilt when the requested size changes and shut down when the process exits.
"""
import atexit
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
def _block_bcjr(read, n_cw, pxi, fixed, pd, ps, pi, bounds, A, starts, digits):
    """Forward-backward over the drift trellis of one read, returning the joint likelihood of every value of every
    RS symbol (rows normalized) and the most likely drift at each codeword boundary in `bounds`.

    pxi: (n_cw, A) prior per codeword symbol; fixed[i] >= 0 marks a known (marker) symbol.

    starts: position of the first channel symbol of each RS symbol; digits: (2^l, symbol length) channel
    symbols of each RS symbol value. The likelihood of value s of the RS symbol starting at position a is
    sum over drifts d, d' of alpha_a(d) * T(d, d'; s) * beta_{a+B}(d'), where T runs the symbol's channel
    symbols fixed to the digits of s through the trellis. It excludes the symbol's own prior and sums over the
    alignments at both symbol boundaries."""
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
                        beta[i - 1, db] += gamma[i, db, t, x] * b * pxi[i - 1, x]
                else:
                    beta[i - 1, db] += gamma[i, db, t, f] * b
        s = beta[i - 1].sum()
        if s > 0:
            beta[i - 1] /= s
    offsets = np.zeros(bounds.shape[0], dtype=np.int64)
    for j in range(bounds.shape[0]):
        offsets[j] = np.argmax(alpha[bounds[j]] * beta[bounds[j]]) - doff
    nb = starts.shape[0]
    Q, blk = digits.shape
    out = np.zeros((nb, Q))
    # Values are taken in the order of `digits` (most significant channel symbol first), so consecutive values
    # share a prefix: buf[k] holds alpha pushed through the first k channel symbols of the current value, and
    # only the steps after the first changed symbol are recomputed (sum over k of A^k steps per RS symbol
    # instead of B * 2^l; the same arithmetic as a full recomputation).
    buf = np.empty((blk + 1, nd))
    for j in range(nb):
        start = starts[j]
        buf[0, :] = alpha[start]
        for v in range(Q):
            k0 = 0
            if v > 0:
                while k0 < blk and digits[v, k0] == digits[v - 1, k0]:
                    k0 += 1
            for k in range(k0, blk):
                nxt = buf[k + 1]
                nxt[:] = 0.0
                i = start + k + 1
                x = digits[v, k]
                for db in range(nd):
                    c = buf[k, db]
                    if c == 0.0:
                        continue
                    for t in range(3):
                        df = db + t - 1
                        if 0 <= df < nd:
                            nxt[df] += c * gamma[i, db, t, x]
            out[j, v] = np.dot(buf[blk], beta[start + blk])
        z = out[j].sum()
        if z > 0:
            out[j] /= z
        else:
            out[j, :] = 1.0 / Q
    return out, offsets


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
#               Check-parity codeword (protected mode)
# ============================================================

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


def _block_task(args):
    return _block_bcjr(*args)


def _exchange_priors(results, base, starts, digits):
    """Multi-read exchange: one channel-symbol prior per read, from the other reads. For read r, the product of
    the other reads' symbol likelihoods (results: per read, (likelihoods, offsets) of _block_bcjr) is
    marginalized to each channel symbol of the RS symbol and multiplied into `base`, the prior all reads
    started from (renormalized); positions outside the RS symbols keep `base`."""
    A, blk = base.shape[1], digits.shape[1]
    onehot = (digits[:, :, None] == np.arange(A)[None, None, :]).astype(float)        # (2^l, blk, A)
    logm = [np.log(m + 1e-300) for m, _ in results]
    total = np.sum(logm, axis=0)
    rows = (starts[:, None] + np.arange(blk)[None, :]).ravel()
    out = []
    for lm in logm:
        x = total - lm
        w = np.exp(x - x.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        prior = base.copy()
        prior[rows] = base[rows] * np.einsum('jq,qka->jka', w, onehot).reshape(-1, A)
        prior[rows] /= prior[rows].sum(axis=1, keepdims=True)
        out.append(prior)
    return out


def symbol_digits(l, kind="dna"):
    """(2^l, symbol length) channel symbols of every RS symbol value, most significant first."""
    spec = _spec(kind)
    A, blk = spec["A"], _block_len(l, kind)
    return np.array([[(v // A ** (blk - 1 - j)) % A for j in range(blk)] for v in range(2 ** int(l))],
                    dtype=np.int64)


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
    """Soft front end (block detector): (K + c1 + c2) x 2^l probabilities of the RS symbols given the reads.

    kind: "dna" (reads are A/C/G/T strings; l = 8) or "binary" (reads are sequences of 0/1; l = 7 or 8).
    processes > 1 runs the BCJR of each read in a pool of that many worker processes (identical results)."""
    spec = _spec(kind)
    A, blk, p = spec["A"], _block_len(l, kind), marker_period
    fixed, bounds, _, tail_len = _layout(K, c1, c2, check_parity_mode, marker_period, kind, l)
    n_cw = len(fixed)
    if n is not None and int(n) != n_cw:
        raise ValueError(f"Metadata length n={n} does not match the marker-period-{p} layout ({n_cw} symbols).")
    N = K + c1 + c2
    pd, pi, ps = float(Pd), float(Pi), float(Ps)
    reads = [_to_quat_read(r) if kind == "dna" else _to_bit_read(r) for r in reads]
    pool = _get_pool(int(processes)) if int(processes) > 1 else None

    priors = np.full((n_cw, A), 1.0 / A)
    for i, f in enumerate(fixed):
        if f >= 0:
            priors[i] = 0.0
            priors[i, f] = 1.0
    protected = check_parity_mode == "protected"
    n_rs = N - 1 if protected else N                      # RS symbols carried in the stream
    starts = np.ascontiguousarray(np.flatnonzero(fixed < 0)[:n_rs * blk:blk])
    digits = symbol_digits(l, kind)
    res = _run(_block_task, [(r, n_cw, priors, fixed, pd, ps, pi, bounds, A, starts, digits) for r in reads], pool)
    if len(reads) > 1:                                    # exchange between reads (module docstring)
        res = _run(_block_task, [(r, n_cw, pr, fixed, pd, ps, pi, bounds, A, starts, digits)
                                 for r, pr in zip(reads, _exchange_priors(res, priors, starts, digits))], pool)
    prs = _product_over_reads([m for m, _ in res])
    if protected:
        segs = [_segments(r, bounds, offs)[-1] for r, (_, offs) in zip(reads, res)]
        data, seg_starts = _csr(segs)
        check = _codebook_ml(data, seg_starts, np.full((tail_len, A), 1.0 / A),
                             _codebook_array(codebook, kind, l), pd, ps, pi, A)
        prs = np.vstack([prs, check[None, :] / check.sum()])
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
