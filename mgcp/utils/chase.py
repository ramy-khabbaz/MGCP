"""Chase decoding of the inner Reed-Solomon code from symbol probabilities (numba).

Test vectors start from the most probable symbol of every non-erased position; alternatives are tried in
order of probability (best first). The first test vector that decodes with erasures + 2 * errors <= c1 is
accepted, so the c2 check parities are kept for detection.

The search is the one of the original Chase decoder (same test vectors, same order, same accepted word); this
module only makes it fast:
- the decodability test works on syndromes that are updated incrementally (a test vector differs from the hard
  decision in a few symbols), followed by Berlekamp-Massey with erasures and a Chien search; reedsolo is
  called once, to produce the accepted codeword;
- the best-first enumeration runs in numba; every test vector has exactly one parent and at most 3 children,
  so the search needs no visited set and little memory.

The field is the one of the RSCodec passed in (GF(2^l) with reedsolo's primitive polynomial, generator 2,
fcr 0; for example 0x11d for l=8 and 0x83 for l=7). The decodability test matches reedsolo within the decoding
bound 2 * errors + erasures <= nsym, which is all the acceptance rule needs.
"""
import numpy as np
from numba import njit
from reedsolo import ReedSolomonError

_TABLES = {}


def gf_tables(c_exp=8, prim=0x11D, generator=2):
    """(EXP, LOG, field order - 1) of GF(2^c_exp) as int64 arrays; EXP has length 2 * (2^c_exp - 1)."""
    key = (int(c_exp), int(prim), int(generator))
    if key not in _TABLES:
        size = 1 << int(c_exp)
        nm = size - 1
        exp = np.zeros(2 * nm, dtype=np.int64)
        log = np.zeros(size, dtype=np.int64)
        x = 1
        for i in range(nm):
            exp[i] = x
            log[x] = i
            y, g, r = 0, int(generator), x          # x * generator in GF(2^c_exp)
            while g:
                if g & 1:
                    y ^= r
                g >>= 1
                r <<= 1
                if r & size:
                    r ^= int(prim)
            x = y
        exp[nm:] = exp[:nm]
        _TABLES[key] = (exp, log, nm)
    return _TABLES[key]


GF_EXP, GF_LOG, _ = gf_tables(8, 0x11D)


@njit(cache=True)
def _mul(a, b, EXP, LOG):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


@njit(cache=True)
def syndromes(cw, nsym, EXP, LOG, nm=255):
    """S_j = c(alpha^j), j = 0..nsym-1, with cw[0] the highest-degree coefficient (reedsolo order)."""
    n = cw.shape[0]
    S = np.zeros(nsym, dtype=np.int64)
    for j in range(nsym):
        acc = 0
        for i in range(n):
            if cw[i] != 0:
                acc ^= EXP[(LOG[cw[i]] + j * (n - 1 - i)) % nm]
        S[j] = acc
    return S


@njit(cache=True)
def errors_beyond_erasures(S, n, nsym, era_pos, n_era, EXP, LOG, nm=255):
    """Number of errors outside the erasures if the word decodes within 2 * errors + erasures <= nsym
    (error locator with as many roots inside the codeword as its degree), else -1."""
    nonzero = False
    for j in range(nsym):
        if S[j] != 0:
            nonzero = True
            break
    if not nonzero:
        return 0
    if n_era > nsym:
        return -1
    gam = np.zeros(nsym + 1, dtype=np.int64)           # erasure locator, lowest degree first
    gam[0] = 1
    for k in range(n_era):
        X = EXP[(n - 1 - era_pos[k]) % nm]
        for d in range(k + 1, 0, -1):
            gam[d] ^= _mul(gam[d - 1], X, EXP, LOG)
    T = np.zeros(nsym, dtype=np.int64)                 # Forney syndromes S(x) * Gamma(x) mod x^nsym
    for i in range(nsym):
        acc = 0
        for d in range(0, i + 1):
            if d <= n_era:
                acc ^= _mul(gam[d], S[i - d], EXP, LOG)
        T[i] = acc
    L = 0                                              # Berlekamp-Massey on T[n_era:]
    C = np.zeros(nsym + 1, dtype=np.int64)
    B = np.zeros(nsym + 1, dtype=np.int64)
    C[0] = 1
    B[0] = 1
    m = 1
    b = 1
    for r in range(n_era, nsym):
        d = T[r]
        for i in range(1, L + 1):
            d ^= _mul(C[i], T[r - i], EXP, LOG)
        if d == 0:
            m += 1
        elif 2 * L <= r - n_era:
            Tmp = C.copy()
            coef = _mul(d, EXP[nm - LOG[b]], EXP, LOG)
            for i in range(0, nsym + 1 - m):
                C[i + m] ^= _mul(coef, B[i], EXP, LOG)
            L = r - n_era + 1 - L
            B = Tmp
            b = d
            m = 1
        else:
            coef = _mul(d, EXP[nm - LOG[b]], EXP, LOG)
            for i in range(0, nsym + 1 - m):
                C[i + m] ^= _mul(coef, B[i], EXP, LOG)
            m += 1
    if 2 * L + n_era > nsym:
        return -1
    deg = L + n_era                                    # combined locator C * Gamma; count its roots
    lam = np.zeros(deg + 1, dtype=np.int64)
    for i in range(L + 1):
        if C[i] == 0:
            continue
        for k in range(n_era + 1):
            lam[i + k] ^= _mul(C[i], gam[k], EXP, LOG)
    roots = 0
    for pos in range(n):
        xinv_log = (nm - (n - 1 - pos) % nm) % nm
        acc = 0
        for i in range(deg + 1):
            if lam[i] != 0:
                acc ^= EXP[(LOG[lam[i]] + i * xinv_log) % nm]
        if acc == 0:
            roots += 1
    if roots != deg:
        return -1
    return L


@njit(cache=True)
def _heap_push(hk, hv, size, key, val):
    i = size
    hk[i] = key
    hv[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] > hk[i] or (hk[p] == hk[i] and hv[p] > hv[i]):
            hk[p], hk[i] = hk[i], hk[p]
            hv[p], hv[i] = hv[i], hv[p]
            i = p
        else:
            break
    return size + 1


@njit(cache=True)
def _heap_pop(hk, hv, size):
    key = hk[0]
    val = hv[0]
    size -= 1
    hk[0] = hk[size]
    hv[0] = hv[size]
    i = 0
    while True:
        lft = 2 * i + 1
        rgt = lft + 1
        s = i
        if lft < size and (hk[lft] < hk[s] or (hk[lft] == hk[s] and hv[lft] < hv[s])):
            s = lft
        if rgt < size and (hk[rgt] < hk[s] or (hk[rgt] == hk[s] and hv[rgt] < hv[s])):
            s = rgt
        if s == i:
            break
        hk[s], hk[i] = hk[i], hk[s]
        hv[s], hv[i] = hv[i], hv[s]
        i = s
    return key, val, size


@njit(cache=True)
def _search(S0, hard, retry, ranked, logp, era_arr, n_era, c1, nsym, max_tv, skip, EXP, LOG, nm):
    """Best-first enumeration; returns (node of the accepted test vector or -1, tried, parents, rows, ranks).

    Rows are sorted by the cost of their first alternative. A node changes one row; children: raise the
    rank of the node's row, shift a rank-1 change to the next row, or add the next row."""
    N = hard.shape[0]
    M = retry.shape[0]
    Q = ranked.shape[1]
    cap = 3 * max_tv + 4
    par = np.empty(cap, dtype=np.int64)
    nrow = np.empty(cap, dtype=np.int64)
    nrank = np.empty(cap, dtype=np.int64)
    nscore = np.empty(cap, dtype=np.float64)
    hk = np.empty(cap, dtype=np.float64)
    hv = np.empty(cap, dtype=np.int64)
    base = 0.0
    for r in range(M):
        base += logp[r, 0]
    par[0] = -1
    nrow[0] = -1
    nrank[0] = 0
    nscore[0] = base
    n_nodes = 1
    size = _heap_push(hk, hv, 0, -base, 0)
    tried = 0
    accepted = 0
    rank_of = np.zeros(M, dtype=np.int64)
    S = np.empty(nsym, dtype=np.int64)
    while size > 0 and tried < max_tv:
        key, node, size = _heap_pop(hk, hv, size)
        tried += 1
        for j in range(nsym):
            S[j] = S0[j]
        last = nrow[node]
        x = node
        while x > 0:
            r = nrow[x]
            if rank_of[r] == 0:
                rank_of[r] = nrank[x]
            x = par[x]
        x = node
        while x > 0:
            r = nrow[x]
            if rank_of[r] != 0:
                pos = retry[r]
                delta = hard[pos] ^ ranked[r, rank_of[r]]
                if delta != 0:
                    ld = LOG[delta]
                    p = N - 1 - pos
                    for j in range(nsym):
                        S[j] ^= EXP[(ld + j * p) % nm]
                rank_of[r] = 0
            x = par[x]
        n_err = errors_beyond_erasures(S, N, nsym, era_arr, n_era, EXP, LOG, nm)
        if n_err >= 0 and n_era + 2 * n_err <= c1:
            if accepted == skip:
                return node, tried, par, nrow, nrank
            accepted += 1
        score = nscore[node]
        if last >= 0:
            rk = nrank[node]
            if rk + 1 < Q:
                par[n_nodes] = par[node]
                nrow[n_nodes] = last
                nrank[n_nodes] = rk + 1
                nscore[n_nodes] = score - logp[last, rk] + logp[last, rk + 1]
                size = _heap_push(hk, hv, size, -nscore[n_nodes], n_nodes)
                n_nodes += 1
            if rk == 1 and last + 1 < M:
                par[n_nodes] = par[node]
                nrow[n_nodes] = last + 1
                nrank[n_nodes] = 1
                nscore[n_nodes] = score - logp[last, 1] + logp[last, 0] - logp[last + 1, 0] + logp[last + 1, 1]
                size = _heap_push(hk, hv, size, -nscore[n_nodes], n_nodes)
                n_nodes += 1
        if last + 1 < M:
            par[n_nodes] = node
            nrow[n_nodes] = last + 1
            nrank[n_nodes] = 1
            nscore[n_nodes] = score - logp[last + 1, 0] + logp[last + 1, 1]
            size = _heap_push(hk, hv, size, -nscore[n_nodes], n_nodes)
            n_nodes += 1
    return -1, tried, par, nrow, nrank


def chase(prs, n_erasures, c1, rscode, max_test_vectors):
    """Chase decoding of prs (N x 2^l symbol probabilities) with the RS code `rscode` (reedsolo RSCodec over
    GF(2^l)). The n_erasures highest-entropy symbols are erased. Returns (codeword or None, test vectors tried)."""
    nsym = int(rscode.nsym)
    EXP, LOG, nm = gf_tables(rscode.c_exp, rscode.prim, rscode.generator)
    if prs.shape[1] != nm + 1:
        raise ValueError(f"prs has {prs.shape[1]} columns, expected {nm + 1} for GF(2^{rscode.c_exp}).")
    hard = prs.argmax(axis=1).astype(np.int64)
    p = prs + 1e-30
    order = np.argsort((-p * np.log2(p)).sum(axis=1))[::-1]
    erased = sorted(order[:n_erasures].tolist())
    era_arr = np.array(erased + [0], dtype=np.int64)
    retry = order[n_erasures:]
    probs = prs[retry]
    ranked = np.argsort(probs, axis=1)[:, ::-1]
    sorted_p = np.take_along_axis(probs, ranked, axis=1)
    logp = np.log(sorted_p + 1e-300)
    row_order = np.argsort(logp[:, 0] - logp[:, 1], kind="stable")
    retry = np.ascontiguousarray(retry[row_order]).astype(np.int64)
    ranked = np.ascontiguousarray(ranked[row_order]).astype(np.int64)
    logp = np.ascontiguousarray(logp[row_order])
    S0 = syndromes(hard, nsym, EXP, LOG, nm)
    skip = 0
    while True:
        node, tried, par, nrow, nrank = _search(S0, hard, retry, ranked, logp, era_arr, len(erased), c1, nsym,
                                                int(max_test_vectors), skip, EXP, LOG, nm)
        if node < 0:
            return None, int(tried)
        test = hard.copy()
        seen = set()
        x = int(node)
        while x > 0:
            r = int(nrow[x])
            if r not in seen:
                seen.add(r)
                test[retry[r]] = ranked[r, nrank[x]]
            x = int(par[x])
        try:
            dec = rscode.decode(test.tolist(), erase_pos=erased if erased else None)
            return list(dec[1]), int(tried)
        except ReedSolomonError:        # not expected within the bound; continue with the next accepted vector
            skip += 1


def warm_up():
    """Compile (or load from cache) the kernels."""
    from reedsolo import RSCodec
    chase(np.full((10, 256), 1 / 256), 0, 2, RSCodec(3, c_exp=8), 2)
    chase(np.full((10, 128), 1 / 128), 0, 2, RSCodec(3, c_exp=7), 2)
