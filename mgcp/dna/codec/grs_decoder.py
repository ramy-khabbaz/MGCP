"""Batched syndrome decoder for the punctured GRS outer code (filtered mode).

Decodes the same code as ``grs_encode_subset`` / ``welch_decode_subset``:
codeword symbol y_i = f(a_i) with deg f < k, a_i = alpha^idx for strand ID
idx < 2^l - 1 and a_i = 0 for idx = 2^l - 1, column multipliers v = 1.

Only the received strands are passed in (symbols + strand IDs); the decoder never
works at the mother-code length. All codewords of a packet share the same
evaluation points, so everything that depends only on the points is computed
once and reused for every codeword.

Pipeline: syndromes for all codewords (one matrix product) -> codewords with zero
syndromes skip correction -> errors-and-erasures Berlekamp-Massey -> root search
-> Forney -> interpolation of the message coefficients (one matrix product).
Corrects any pattern with 2*errors + erasures <= n - k and raises
``GRSDecodingError`` (never returns a wrong message silently) when the locator is
inconsistent with that bound.
"""
import os
from mgcp.utils.parallel import available_cpu_count
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import galois
from tqdm import tqdm


def _horner(poly, x):
    """Evaluate a galois.Poly at the points x with vectorised Horner steps.

    Used instead of poly(x): galois evaluates polynomials at arrays with a numba
    parallel (OpenMP) kernel; see _matmul for why those must be avoided."""
    GF = type(poly.coeffs)
    y = GF.Zeros(x.shape)
    for c in poly.coeffs:          # descending order
        y = y * x + c
    return y


def _matmul(A, B, block_elems=1 << 22):
    """A @ B over GF(2^m) without galois' matmul.

    galois compiles its matmul (like its polynomial evaluation) as a numba *parallel*
    kernel. A process that has started numba's OpenMP pool cannot run such kernels in
    forked children (numba terminates the child), which broke the multi-packet worker
    pool. This uses only element-wise field multiplication and XOR (addition in
    characteristic 2), processed in row blocks to bound memory."""
    GF = type(A)
    assert GF.characteristic == 2
    m, K = A.shape
    N = B.shape[1]
    out = np.zeros((m, N), dtype=np.int64)
    rows = max(1, block_elems // max(K, 1))
    for j in range(N):
        bj = B[:, j][None, :]
        for s in range(0, m, rows):
            prod = (A[s:s + rows] * bj).view(np.ndarray)
            out[s:s + rows, j] = np.bitwise_xor.reduce(prod, axis=1)
    return GF(out)


def _poly_from_roots(GF, roots):
    """Coefficients (ascending) of prod (x - r)."""
    c = GF([1])
    for r in roots:
        nc = GF.Zeros(c.size + 1)
        nc[1:] += c
        nc[:-1] -= r * c
        c = nc
    return c


class GRSDecodingError(ValueError):
    """Raised when a codeword cannot be decoded within the code's correction radius."""


class BatchGRSDecoder:
    def __init__(self, subset_idx, k, c_exp=16, fcr=0, shift=True, prim=None, v=None):
        """subset_idx: strand IDs (evaluation-point indices) of the received symbols.
        k: message length. c_exp: field GF(2^c_exp). fcr: first consecutive root offset
        of the locators. prim: irreducible polynomial (default: galois' default for
        GF(2^c_exp), as used by the encoder). v: optional column multipliers, one per
        received symbol (codeword y_i = v_i * f(a_i))."""
        GF = galois.GF(2 ** c_exp) if prim is None else galois.GF(2 ** c_exp, irreducible_poly=prim)
        self.GF = GF
        n_parent = 2 ** c_exp
        subset_idx = np.asarray(subset_idx, dtype=np.int64)
        if np.any((subset_idx < 0) | (subset_idx >= 2 ** c_exp)):
            raise ValueError("subset_idx out of range")
        if np.unique(subset_idx).size != subset_idx.size:
            raise ValueError("duplicate strand IDs (evaluation points must be distinct)")
        alpha = GF.primitive_element
        A = alpha ** ((fcr + subset_idx) % (n_parent - 1))
        A[subset_idx == n_parent - 1] = 0
        self.A_orig = A
        n = A.size
        self.n, self.k, self.r = n, k, n - k
        if n < k:
            raise ValueError("Too many erasures. Need at least k remaining points.")
        self.v = None
        if v is not None:
            v = GF(np.asarray(v, dtype=np.int64))
            if v.size != n:
                raise ValueError("len(v) must equal len(subset_idx)")
            if np.any(v == 0):
                raise ValueError("column multipliers must be nonzero")
            self.v = v

        # If point 0 is present and some field element is unused, shift x -> x + beta
        # so no point is 0 (f(x) = g(x + beta) has the same degree). Otherwise (e.g. all
        # 2^l points received) keep the point at 0 and handle it explicitly in decode():
        # an error at 0 only affects S_0 and shows up as deg(Lambda) < L.
        present = np.zeros(n_parent, dtype=bool)
        present[np.asarray(A, dtype=np.int64)] = True
        missing = np.flatnonzero(~present)
        has_zero = bool(np.any(np.asarray(A) == 0))
        if has_zero and shift and missing.size:
            self.beta = GF(int(missing[0]))
        else:
            self.beta = GF(0)
        B = A + self.beta
        self.B = B
        zi = np.flatnonzero(np.asarray(B) == 0)
        self.z = int(zi[0]) if zi.size else None
        self.Binv = GF.Ones(n)
        nz = np.asarray(B) != 0
        self.Binv[nz] = GF.Ones(int(nz.sum())) / B[nz]

        # Dual multipliers u_i = 1 / prod_{j != i} (b_i - b_j), computed in chunks.
        u = GF.Ones(n)
        for s in range(0, n, 512):
            d = B[s:s + 512, None] - B[None, :]
            d[np.arange(d.shape[0]), np.arange(s, s + d.shape[0])] = 1
            u[s:s + 512] = np.prod(d, axis=1)
        self.u = GF.Ones(n) / u

        # Syndrome matrix H[j, i] = u_i * b_i^j, j = 0..r-1
        if self.r > 0:
            H = GF.Zeros((self.r, n))
            H[0] = self.u
            for j in range(1, self.r):
                H[j] = H[j - 1] * B
            self.H = H

        # Interpolation from the first k points: Lagrange coefficient matrix L (k x k),
        # f_coeffs = L @ y[:k]. Built in O(k^2) with synthetic division.
        self._interp_pts = None

    def _interp_matrix(self, idx):
        GF = self.GF
        pts = self.A_orig[idx]
        k = pts.size
        P = _poly_from_roots(GF, pts)  # degree k
        # q_i = P / (x - p_i) for all i at once (synthetic division, vectorised over i)
        L = GF.Zeros((k, k))
        acc = GF.Zeros(k)
        for d in range(k, 0, -1):
            acc = acc * pts + P[d]
            L[d - 1] = acc
        dP = galois.Poly(P[::-1]).derivative()
        L *= (GF.Ones(k) / _horner(dP, pts))[None, :]
        return L

    def _state(self):
        """Per-point data a worker needs to correct codewords (plain ints, picklable)."""
        return (int(np.log2(self.GF.order)), int(self.GF.irreducible_poly), np.asarray(self.B, dtype=np.int64),
                np.asarray(self.Binv, dtype=np.int64), np.asarray(self.u, dtype=np.int64),
                self.r, self.z)

    def decode(self, Y, erasures=None, n_workers=None, show_progress=False):
        """Decode all codewords of a packet.

        Y: (n, ncols) symbols, one column per codeword, rows in the order of subset_idx.
        erasures: optional {col: [row positions]} of per-codeword erasures.
        n_workers: processes used for the per-codeword correction step (default: all available
            CPU cores; the setup, syndromes and interpolation are shared matrix products done once here).
        show_progress: show a tqdm bar over the codewords being corrected.
        Returns the (k, ncols) message coefficients; raises GRSDecodingError on failure.
        """
        GF = self.GF
        erasures = erasures or {}
        Yc = GF(np.asarray(Y, dtype=np.int64))
        if self.v is not None:
            Yc = Yc / self.v[:, None]          # back to plain RS: y_i / v_i = f(a_i)
        for c, pos in erasures.items():
            Yc[np.asarray(pos, dtype=int), c] = 0
        if self.r > 0:
            S = _matmul(self.H, Yc)  # (r, ncols): syndromes of every codeword at once
            bad = sorted(set(np.flatnonzero(np.any(S != 0, axis=0)).tolist())
                         | {c for c, p in erasures.items() if len(p)})
            S_int = np.asarray(S, dtype=np.int64)
            tasks = [(c, S_int[:, c], list(erasures.get(c, []))) for c in bad]
            for c, pos, ev in _run_corrections(self._state(), tasks, n_workers, show_progress):
                Yc[pos, c] -= GF(ev)
            if bad:
                if np.any(_matmul(self.H, Yc[:, bad]) != 0):
                    raise GRSDecodingError("corrected word is not a codeword")
        if self._interp_pts is None:
            self._interp_pts = np.arange(self.k)
            self._L = self._interp_matrix(self._interp_pts)
        return _matmul(self._L, Yc[self._interp_pts])


# ---------------------------------------------------------------------------
# Per-codeword correction (module level so it can run in worker processes)
# ---------------------------------------------------------------------------

_WORKER = None


def _load_state(state):
    c_exp, irr, B, Binv, u, r, z = state
    GF = galois.GF(2 ** c_exp, irreducible_poly=irr)
    return dict(GF=GF, B=GF(B), Binv=GF(Binv), u=GF(u), r=r, z=z)


def _init_worker(state):
    global _WORKER
    _WORKER = _load_state(state)


def _bm(GF, S):
    """Berlekamp-Massey: shortest LFSR (connection polynomial, ascending) for S."""
    C = GF.Zeros(S.size + 1); C[0] = 1
    Bp = C.copy(); L = 0; m = 1; b = GF(1)
    for i in range(S.size):
        d = S[i] + np.sum(C[1:L + 1] * S[i - L:i][::-1]) if L else S[i]
        if d == 0:
            m += 1
        elif 2 * L <= i:
            T = C.copy()
            C[m:] -= (d / b) * Bp[:C.size - m]
            L = i + 1 - L; Bp = T; b = d; m = 1
        else:
            C[m:] -= (d / b) * Bp[:C.size - m]
            m += 1
    return C[:L + 1], L


def _correct_column(st, c, S_col, er):
    """Errors-and-erasures decoding of one codeword from its syndromes.

    Returns (c, positions, error values as ints). Raises GRSDecodingError."""
    GF, B, Binv, u, r, z = st["GF"], st["B"], st["Binv"], st["u"], st["r"], st["z"]
    n = B.size
    S_col = GF(S_col)
    er = np.asarray(er, dtype=int)
    rho = er.size
    if rho > r:
        raise GRSDecodingError(f"col {c}: too many erasures")
    xr = galois.Poly.Degrees([r], field=GF)
    # erasure locator Gamma(x) = prod (1 - b x)  (descending coeffs for galois.Poly)
    Gam = galois.Poly([1], field=GF)
    for b in B[er]:
        Gam = Gam * galois.Poly([-b, 1], field=GF)
    Sx = galois.Poly(S_col[::-1])
    Xi = (Sx * Gam) % xr                       # modified (Forney) syndromes
    xi = Xi.coeffs[::-1]
    xi = np.concatenate([xi, GF.Zeros(r - xi.size)])
    lam, L = _bm(GF, xi[rho:r])                # error locator from the shifted sequence
    if 2 * L + rho > r:
        raise GRSDecodingError(f"col {c}: uncorrectable (2L+rho={2*L+rho} > r={r})")
    lam_poly = galois.Poly(lam[::-1])
    er_set = set(er.tolist())
    # error at the point 0 (not erased): Lambda has degree L-1 instead of L
    zero_err = z is not None and z not in er_set and L > 0 and lam[L] == 0
    vals = _horner(lam_poly, Binv)
    if z is not None:
        vals[z] = 1  # point 0 is never a root of the reversed locator
    epos = np.flatnonzero(vals == 0)
    if epos.size != L - int(zero_err):
        raise GRSDecodingError(f"col {c}: locator has {epos.size} roots, deg {L}")
    pos = np.union1d(epos, [p for p in er_set if p != z]).astype(int)
    Psi = lam_poly * Gam                        # errata locator
    Om = (Sx * Psi) % xr
    xinv = Binv[pos]
    ev = -B[pos] * _horner(Om, xinv) / (u[pos] * _horner(Psi.derivative(), xinv))
    if zero_err or (z is not None and z in er_set):
        # S_0 = sum_i u_i e_i over all errata; the point-0 term is what is left
        c0 = S_col[0] - np.sum(u[pos] * ev)
        pos = np.append(pos, z)
        ev = np.concatenate([ev, GF([c0 / u[z]])])
    return c, pos, np.asarray(ev, dtype=np.int64)


def _correct_task(task):
    """Worker entry point: decoding failures are returned, not raised, so they can be
    told apart from process-pool problems."""
    c, S_col, er = task
    try:
        return _correct_column(_WORKER, c, S_col, er)
    except GRSDecodingError as e:
        return GRSDecodingError(str(e))


def _run_corrections(state, tasks, n_workers, show_progress=False):
    if not tasks:
        return []
    bar = dict(total=len(tasks), desc="Decoding", disable=not show_progress)
    available = available_cpu_count()
    n_workers = max(1, min(int(available if n_workers is None else n_workers), len(tasks), available))
    if n_workers > 1:
        try:
            chunk = max(1, len(tasks) // (n_workers * 4))
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                                     initargs=(state,)) as ex:
                results = list(tqdm(ex.map(_correct_task, tasks, chunksize=chunk), **bar))
        except Exception:
            results = None          # pool unavailable or crashed: fall back to serial
        if results is not None:
            for res in results:
                if isinstance(res, GRSDecodingError):
                    raise res
            return results
    st = _load_state(state)
    return [_correct_column(st, *t) for t in tqdm(tasks, **bar)]


def grs_decode_subset(y, k, c_exp, subset_idx=None, fcr=0, v=None, prim=None,
                      erasures_idx=None, t_hint=None):
    """Decode a single punctured GRS codeword (same interface as the former
    Berlekamp-Welch ``welch_decode_subset``).

    y: received symbols; subset_idx: their evaluation-point indices (default 0..len-1);
    v: column multipliers; prim: irreducible polynomial; erasures_idx: positions in y to
    treat as erased; t_hint: correct at most this many errors.
    Returns (message coefficients (k,), corrected codeword y_hat, positions where
    y_hat != y). Raises GRSDecodingError (a ValueError) if decoding fails.
    """
    y = np.asarray(y, dtype=np.int64).ravel()
    m = y.size
    if subset_idx is None:
        subset_idx = np.arange(m, dtype=np.int64)
    subset_idx = np.asarray(subset_idx, dtype=np.int64)
    if subset_idx.size != m:
        raise ValueError("len(subset_idx) must equal len(y)")
    er = [] if erasures_idx is None else [int(e) for e in np.asarray(erasures_idx).ravel()]
    if any(e < 0 or e >= m for e in er):
        raise ValueError("erasures_idx out of range")
    er = sorted(set(er))
    if m - len(er) < k:
        raise ValueError("Too many erasures. Need at least k remaining points.")
    dec = BatchGRSDecoder(subset_idx, k, c_exp=c_exp, fcr=fcr, prim=prim, v=v)
    GF = dec.GF
    msg = dec.decode(y[:, None], erasures={0: er} if er else None)[:, 0]
    y_hat = _horner(galois.Poly(msg[::-1]), dec.A_orig)
    if dec.v is not None:
        y_hat = y_hat * dec.v
    err_pos = np.flatnonzero(y_hat != GF(y)).tolist()
    if t_hint is not None:
        n_err = len(set(err_pos) - set(er))
        if n_err > min(int(t_hint), max(0, (m - len(er) - k) // 2)):
            raise GRSDecodingError(f"{n_err} errors exceed t_hint={t_hint}")
    return msg, y_hat, err_pos
