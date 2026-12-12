import numpy as np
import time
from typing import Tuple, List, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import os
import math
from pathlib import Path
from reedsolo import RSCodec, find_prime_polys
import galois
import json
import pickle
import hashlib
import functools
from mgcp.utils.loader import load_codebook_dna
from mgcp.dna.preCompute_Patterns import preCompute_Patterns
from mgcp.dna.GCP_Decode_DNA import GCP_Decode_DNA_brute
import warnings
from mgcp.dna.decode import (decode as decode_dna, decode_multi_read, _resolve_explicit_decoder_error_rates,
                             _check_multi_read_processes)
from mgcp.utils import clustering
from mgcp.utils.parallel import available_cpu_count
from mgcp.utils.compat import metadata_value
from mgcp.utils.decoding_depths import DEFAULT_DECODING_DEPTHS, check_decoding_depths
from mgcp.dna.codec.grs_decoder import BatchGRSDecoder, GRSDecodingError, grs_decode_subset
from mgcp.dna.codec.multipacket_utils import (
    FILTERED_CANDIDATE_POOL_SIZE,
    MAX_SEQS_PER_PACKET,
    maximize_outer_redundancy_for_filtered_packets,
    plan_packetization_by_rate,
    rate_to_redundancy,
)

# -----------------------------
# Inner decoding
# -----------------------------

_global_params = {}

def init_worker(params):
    global _global_params
    _global_params = params

def decode_task_GCP(args):
    idx, consensus_seq = args
    p = _global_params
    uhat, _ = GCP_Decode_DNA_brute(
        consensus_seq, p["n"], p["k"], p["l_in"], p["N"], p["K"],
        p["c1"], p["q"], p["len_last"], p["lim"], p["P2"], p["codebook"], p["dmin"], p["opt"],
        check_parity_mode=p.get("check_parity_mode", "protected"), c2=p.get("c2", 1),
    )
    return idx, "OK", uhat


def _decode_realtime_task(args):
    idx, consensus_seq, metadata, rates, soft_fallback = args
    try:
        Pd, Pi, Ps = rates if rates is not None else (None, None, None)
        uhat, diagnostics = decode_dna(
            consensus_seq,
            metadata=metadata,
            Pd=Pd,
            Pi=Pi,
            Ps=Ps,
            return_diagnostics=True,
            soft_fallback=soft_fallback,
        )
    except Exception as exc:
        return idx, None, {
            "error": f"{type(exc).__name__}: {exc}",
            "selected_profile": None,
            "estimated_Pe": None,
        }
    return idx, uhat, diagnostics


def _summarize_realtime_diagnostics(diagnostics):
    summary = {
        "attempted": len(diagnostics),
        "decoded": 0,
        "failed": 0,
        "avg_Pd": None,
        "avg_Pi": None,
        "avg_Ps": None,
        "avg_Pe": None,
        "avg_drift_rate": None,
    }
    if not diagnostics:
        return summary

    profiles = []
    pe_values = []
    drift_rates = []
    for item in diagnostics:
        profile = item.get("selected_profile")
        if profile is None:
            summary["failed"] += 1
            continue
        summary["decoded"] += 1
        profiles.append((profile["Pd"], profile["Pi"], profile["Ps"]))
        pe_values.append(item.get("estimated_Pe"))
        if item.get("drift_rate") is not None:
            drift_rates.append(item["drift_rate"])

    if profiles:
        summary["avg_Pd"] = sum(profile[0] for profile in profiles) / len(profiles)
        summary["avg_Pi"] = sum(profile[1] for profile in profiles) / len(profiles)
        summary["avg_Ps"] = sum(profile[2] for profile in profiles) / len(profiles)
    clean_pe_values = [value for value in pe_values if value is not None]
    if clean_pe_values:
        summary["avg_Pe"] = sum(clean_pe_values) / len(clean_pe_values)
    if drift_rates:
        summary["avg_drift_rate"] = sum(drift_rates) / len(drift_rates)
    return summary


def _normalize_worker_count(requested=None):
    """Return a positive worker count capped by the available CPUs (default: all available CPU cores)."""
    available = available_cpu_count()
    if requested is None:
        requested = available
    try:
        requested = int(requested)
    except (TypeError, ValueError):
        requested = available
    return max(1, min(requested, available))


def _cap_workers_for_tasks(n_workers, task_count):
    if task_count <= 0:
        return 1
    return max(1, min(_normalize_worker_count(n_workers), task_count))


def _plan_multipacket_workers(total_workers, num_packets):
    """
    Split a machine-wide worker budget between packet-level and per-packet work.
    Whole-packet parallelism is preferred; spare budget goes to inner/outer decode.
    """
    total_workers = _normalize_worker_count(total_workers)
    num_packets = max(1, int(num_packets or 1))
    packet_workers = min(total_workers, num_packets)
    per_packet_workers = max(1, total_workers // packet_workers)
    return packet_workers, per_packet_workers


def parallel_decode_GCP(consensuses, n, k, l_in, N, K, c1, q, len_last, lim,
                        Patterns, codebook, dmin, opt, n_workers=None, show_progress=True,
                        check_parity_mode="protected", c2=1):
    params = {
        "n": n, "k": k, "l_in": l_in, "N": N, "K": K,
        "c1": c1, "q": q, "len_last": len_last, "lim": lim,
        "P2": Patterns, "codebook": codebook, "dmin": dmin, "opt": opt,
        "check_parity_mode": check_parity_mode, "c2": c2,
    }
    tasks = [(idx, seq) for idx, seq in enumerate(consensuses)]
    uhats = [None] * len(tasks)
    n_workers = _cap_workers_for_tasks(n_workers, len(tasks))

    start_time = time.perf_counter()
    if n_workers == 1:
        for idx, consensus_seq in tqdm(tasks, total=len(tasks), desc="Decoding", disable=not show_progress):
            uhat, _ = GCP_Decode_DNA_brute(
                consensus_seq, n, k, l_in, N, K,
                c1, q, len_last, lim, Patterns, codebook, dmin, opt,
                check_parity_mode=check_parity_mode, c2=c2,
            )
            uhats[idx] = uhat
    else:
        chunksize = max(1, len(tasks) // (n_workers * 8))
        with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker, initargs=(params,)) as executor:
            for idx, status, uhat in tqdm(
                executor.map(decode_task_GCP, tasks, chunksize=chunksize),
                total=len(tasks), desc="Decoding", disable=not show_progress):
                uhats[idx] = uhat

    decoding_time = time.perf_counter() - start_time
    return decoding_time, uhats

def _realtime_metadata(n, l_in, N, K, c1, marker_period, q, check_parity_mode, c2):
    return {
        "l": l_in,
        "guess_parities_count": c1,
        "marker_period": marker_period,
        "k": K * l_in,
        "K": K,
        "n": n,
        "N": N,
        "q": q,
        "check_parity_mode": check_parity_mode,
        "check_parities_count": c2,
    }


def _decode_cluster_task(args):
    idx, reads, metadata, rates, seed, multi_read_processes, soft_fallback = args
    try:
        uhat, diagnostics = decode_multi_read(reads, metadata, *rates, return_diagnostics=True, seed=seed,
                                              multi_read_processes=multi_read_processes,
                                              soft_fallback=soft_fallback)
    except Exception as exc:
        return idx, None, {
            "error": f"{type(exc).__name__}: {exc}",
            "selected_profile": None,
            "estimated_Pe": None,
            "decoder": None,
        }
    return idx, uhat, diagnostics


def _cluster_workers(processes, multi_read_processes):
    """Clusters decoded at the same time: the total budget `processes` divided by the processes used within
    each cluster's decoding (at least 1)."""
    processes = _normalize_worker_count(processes)
    if multi_read_processes > processes:
        warnings.warn(
            f"multi_read_processes={multi_read_processes} exceeds the total process budget ({processes}); "
            f"decoding one cluster at a time with {multi_read_processes} processes.", UserWarning, stacklevel=3)
    return max(1, processes // multi_read_processes)


def parallel_decode_multiread(clusters,
                              n, l_in, N, K, c1, marker_period, q, rates, seed,
                              n_workers=None, show_progress=True,
                              check_parity_mode="protected", c2=1, multi_read_processes=1, soft_fallback=True):
    """Decode each cluster of reads: one read with the single-read decoder, several jointly with the
    multi-read decoder (at most multiread.MAX_READS reads, chosen at random with seed + cluster index).

    n_workers is the total process budget: n_workers // multi_read_processes clusters are decoded at the same
    time, each with multi_read_processes processes."""
    from mgcp.dna import multiread   # loaded only when multi-read decoding is used
    metadata = _realtime_metadata(n, l_in, N, K, c1, marker_period, q, check_parity_mode, c2)
    tasks = [(idx, reads, metadata, rates, seed + idx, multi_read_processes, soft_fallback)
             for idx, reads in enumerate(clusters)]
    uhats = [None] * len(tasks)
    diagnostics = [None] * len(tasks)
    parallel_clusters = _cluster_workers(n_workers, multi_read_processes)
    n_workers = _cap_workers_for_tasks(parallel_clusters, len(tasks))
    if any(len(reads) > 1 for reads in clusters):
        multiread.warm_up()          # compile once here, so forked workers do not each compile
    if n_workers != 1:
        multiread.shutdown_pool()    # no live pool (and its threads) in this process when the workers fork

    start_time = time.perf_counter()
    if n_workers == 1:
        results = map(_decode_cluster_task, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=n_workers)
        chunksize = max(1, len(tasks) // (n_workers * 8))
        results = executor.map(_decode_cluster_task, tasks, chunksize=chunksize)

    try:
        for idx, uhat, item_diagnostics in tqdm(results, total=len(tasks), desc="Decoding clusters",
                                                disable=not show_progress):
            uhats[idx] = uhat
            diagnostics[idx] = item_diagnostics
    finally:
        if n_workers != 1:
            executor.shutdown()

    decoding_time = time.perf_counter() - start_time
    sizes = [len(reads) for reads in clusters]
    cluster_summary = {
        "clusters": len(clusters),
        "single_read_clusters": sum(1 for size in sizes if size == 1),
        "multi_read_clusters": sum(1 for size in sizes if size > 1),
        "min_cluster_size": min(sizes) if sizes else 0,
        "max_cluster_size": max(sizes) if sizes else 0,
        "mean_cluster_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
        "clusters_subsampled": sum(1 for size in sizes if size > multiread.MAX_READS),
        "decoded_clusters": sum(1 for uhat in uhats if uhat is not None),
        "failed_clusters": sum(1 for uhat in uhats if uhat is None),
        "parallel_clusters": n_workers,
        "multi_read_processes": multi_read_processes,
    }
    return decoding_time, uhats, _summarize_realtime_diagnostics(diagnostics), cluster_summary


def parallel_decode_realtime(consensuses,
                             n, l_in, N, K, c1, marker_period, q,
                             n_workers=None, show_progress=True,
                             check_parity_mode="protected", c2=1, rates=None, soft_fallback=True):
    metadata = {
        "l": l_in,
        "guess_parities_count": c1,
        "marker_period": marker_period,
        "k": K * l_in,
        "K": K,
        "n": n,
        "N": N,
        "q": q,
        "check_parity_mode": check_parity_mode,
        "check_parities_count": c2,
    }
    tasks = [
        (idx, seq, metadata, rates, soft_fallback)
        for idx, seq in enumerate(consensuses)
    ]
    uhats = [None] * len(tasks)
    diagnostics = [None] * len(tasks)
    n_workers = _cap_workers_for_tasks(n_workers, len(tasks))

    start_time = time.perf_counter()
    if n_workers == 1:
        results = map(_decode_realtime_task, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=n_workers)
        chunksize = max(1, len(tasks) // (n_workers * 8))
        results = executor.map(_decode_realtime_task, tasks, chunksize=chunksize)

    try:
        for idx, uhat, item_diagnostics in tqdm(
            results,
            total=len(tasks),
            desc="Decoding",
            disable=not show_progress,
        ):
            uhats[idx] = uhat
            diagnostics[idx] = item_diagnostics
    finally:
        if n_workers != 1:
            executor.shutdown()

    decoding_time = time.perf_counter() - start_time
    return decoding_time, uhats, _summarize_realtime_diagnostics(diagnostics)

# -----------------------------
# Outer decoding
# -----------------------------

def consensus_by_strand_id(
    uhat_list: List[np.ndarray],
    l_out: int,
    N_strands: int,
    seed: int
) -> List[Tuple[int, np.ndarray]]:
    if l_out < 2:
        raise ValueError("m must be at least 2 to extract sequence ID from first m-2 bits")

    rng = np.random.default_rng(seed)
    idx_map = rng.permutation(2**l_out)[:N_strands]
    fwd_map = {i: idx_map[i] for i in range(N_strands)}
    inv_map = {v: i for i, v in fwd_map.items()}

    groups = {}

    for arr in uhat_list:
        a = np.asarray(arr, dtype=np.uint8)
        if a.ndim != 1:
            raise ValueError("All inputs must be 1-D arrays.")
        if l_out > a.size:
            raise ValueError("m cannot exceed array length.")
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("Arrays must be binary (0/1).")

        id_bits = a[:l_out].tolist()
        strand_id = 0
        if id_bits:
            weights = (1 << np.arange(len(id_bits) - 1, -1, -1, dtype=np.uint64))
            strand_id = inv_map.get(int(np.array(id_bits).dot(weights)), -1)

        if strand_id == -1:
            continue

        groups.setdefault(strand_id, []).append(a)

    consensus_map = {}
    for sid, arrs in groups.items():
        lengths = {arr.size for arr in arrs}
        if len(lengths) != 1:
            raise ValueError(f"All arrays for sequence ID {sid} must have the same length.")
        stack = np.vstack(arrs)
        n = stack.shape[0]
        sums = stack.sum(axis=0)
        cons = (sums * 2 >= n).astype(np.uint8)
        consensus_map[sid] = cons

    out: List[Tuple[int, np.ndarray]] = []
    for sid, cons in consensus_map.items():
        payload = cons[l_out:].copy()
        out.append((sid, payload))

    return out

def consensus_by_strand_id_grs(
    uhat_list: List[np.ndarray],
    l_out: int
) -> Tuple[List[Tuple[int, np.ndarray]], dict]:
    groups = {}
    first_seen = {}
    strand_to_positions = {}

    for pos, arr in enumerate(uhat_list):
        a = np.asarray(arr, dtype=np.uint8)
        if a.ndim != 1:
            raise ValueError("All inputs must be 1-D arrays.")
        if l_out > a.size:
            raise ValueError("l_out cannot exceed array length.")
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("Arrays must be binary (0/1).")

        id_bits = a[:l_out].tolist()
        strand_id = 0
        if id_bits:
            weights = (1 << np.arange(len(id_bits) - 1, -1, -1, dtype=np.uint64))
            strand_id = int(np.array(id_bits).dot(weights))

        if strand_id not in first_seen:
            first_seen[strand_id] = pos
            strand_to_positions[strand_id] = []

        strand_to_positions[strand_id].append(pos)
        groups.setdefault(strand_id, []).append(a)

    consensus_map = {}
    for sid, arrs in groups.items():
        lengths = {arr.size for arr in arrs}
        if len(lengths) != 1:
            raise ValueError(f"All arrays for sequence ID {sid} must have the same length.")
        stack = np.vstack(arrs)
        n = stack.shape[0]
        sums = stack.sum(axis=0)
        cons = (sums * 2 >= n).astype(np.uint8)
        consensus_map[sid] = cons

    out: List[Tuple[int, np.ndarray]] = []
    for sid, cons in consensus_map.items():
        payload = cons[l_out:].copy()
        out.append((sid, payload))

    out.sort(key=lambda x: first_seen[x[0]])
    return out, strand_to_positions

@functools.lru_cache(maxsize=None)
def _rs_prim(c_exp):
    """Primitive polynomial that RSCodec(nsym, c_exp=c_exp) chooses for c_exp != 8.
    Finding it is the slow part of constructing an RSCodec over GF(2^16) (~0.15 s), so it is
    done once per process."""
    return find_prime_polys(generator=2, c_exp=c_exp, fast_primes=True, single=True)

def _rs_codec(nsym, c_exp):
    """Same codec as RSCodec(nsym, c_exp=c_exp), without repeating the primitive-polynomial search.

    Built fresh on every call on purpose: constructing an RSCodec also resets reedsolo's
    module-level state (e.g. its internal buffer type), which RSCodec.decode() does not
    restore. A cached GF(2^16) codec fails after any GF(2^8) codec (such as the inner
    decoder's) has been constructed in the same process."""
    if c_exp == 8:
        return RSCodec(nsym, c_exp=8)
    return RSCodec(nsym, nsize=2 ** c_exp - 1, prim=_rs_prim(c_exp), c_exp=c_exp)

def _decode_row(args):
    row_idx, row, C, l = args
    rsDecoder = _rs_codec(C, l)
    symbols, erasures = [], []
    for idx, symbol in enumerate(row):
        if symbol == -1:
            symbols.append(0)
            erasures.append(idx)
        else:
            symbols.append(symbol)
    try:
        message = rsDecoder.decode(symbols, erase_pos=erasures)[0]
    except Exception as e:
        raise RuntimeError(f"row {row_idx}: {e}")
    return row_idx, message

def Outer_Decode(decoded_binary_matrix, l, C, n_workers=None, show_progress=True):
    if C == 0:
      if np.any(decoded_binary_matrix == -1):
          return None
      return decoded_binary_matrix.astype(np.uint8, copy=True)
  
    M, k_total = decoded_binary_matrix.shape
    num_blocks = k_total // l

    decimal_matrix = []
    for row in decoded_binary_matrix:
        if np.all(row == -1):
            decimal_matrix.append([-1] * num_blocks)
        else:
            blocks = binary_to_decimal_blocks(row.tolist(), l)
            decimal_matrix.append(blocks)

    D = np.array(decimal_matrix)
    D_T = D.T

    tasks = [(i, D_T[i], C, l) for i in range(D_T.shape[0])]
    decoded_rows = [None] * len(tasks)
    n_workers = _cap_workers_for_tasks(n_workers, len(tasks))

    try:
        if n_workers == 1:
            for task in tqdm(tasks, total=len(tasks), desc="Decoding", disable=not show_progress):
                row_idx, message = _decode_row(task)
                decoded_rows[row_idx] = message
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                for row_idx, message in tqdm(
                    executor.map(_decode_row, tasks, chunksize=max(1, len(tasks) // (n_workers * 4))),
                    total=len(tasks), desc="Decoding", disable=not show_progress
                ):
                    decoded_rows[row_idx] = message
    except Exception:
        try:
            for task in tqdm(tasks, total=len(tasks), desc="Decoding", disable=not show_progress):
                row_idx, message = _decode_row(task)
                decoded_rows[row_idx] = message
        except Exception:
            return None

    decoded_matrix = np.array(decoded_rows).T

    final_binary_matrix = []
    for row in decoded_matrix:
        binary_blocks = decimal_to_binary_blocks(row.tolist(), l)
        binary_row = [int(bit) for bin_str in binary_blocks for bit in bin_str]
        final_binary_matrix.append(binary_row)

    return np.array(final_binary_matrix)

def build_outer_decoder_input(consensus_output: List[Tuple[int, np.ndarray]], N_strands: int) -> np.ndarray:
    if not consensus_output:
        raise ValueError("Consensus output is empty")

    payload_len = len(consensus_output[0][1])
    result = np.full((N_strands, payload_len), -1, dtype=int)

    for strand_id, payload in consensus_output:
        if len(payload) != payload_len:
            raise ValueError("All payloads must have the same length")
        result[strand_id] = payload

    return result

def verify_reconstruction(original_bytes: bytes, decoded_matrix: np.ndarray) -> None:
    decoded_bits = decoded_matrix.flatten()
    orig_bits = np.unpackbits(np.frombuffer(original_bytes, dtype=np.uint8))
    decoded_bits = decoded_bits[:orig_bits.size]

    if np.array_equal(orig_bits, decoded_bits):
        print("✅ Perfect match! Original file recovered exactly.")
    else:
        num_errors = np.sum(orig_bits != decoded_bits)
        print(f"❌ Mismatch: {num_errors} bit errors out of {orig_bits.size}")
        return False

    decoded_bytes = np.packbits(decoded_bits)
    if decoded_bytes.tobytes() == original_bytes:
        print("✅ Byte-for-byte identical to original.")
        return True
    else:
        print("❌ Byte mismatch (files differ).")

def gf_scalar_one(GF):
    return GF.One() if hasattr(GF, "One") else GF(1)

def gf_scalar_zero(GF):
    return GF.Zero() if hasattr(GF, "Zero") else GF(0)

def gf_zeros(GF, n):
    return GF.Zeros(n) if hasattr(GF, "Zeros") else GF(np.zeros(n, dtype=int))

def gf_ones(GF, n):
    return GF.Ones(n) if hasattr(GF, "Ones") else GF(np.ones(n, dtype=int))

def welch_decode_subset(y, k, c_exp, subset_idx=None, fcr=0, v=None, prim=None,
                        erasures_idx=None, t_hint=None):
    """Decode one punctured GRS codeword. Kept for backward compatibility: same
    arguments and return value (message coefficients, corrected codeword, error
    positions) as before, now computed with the syndrome decoder in grs_decoder.py.
    Raises ValueError (GRSDecodingError) when the word cannot be decoded."""
    return grs_decode_subset(y, k, c_exp, subset_idx=subset_idx, fcr=fcr, v=v, prim=prim,
                             erasures_idx=erasures_idx, t_hint=t_hint)

def Outer_Decode_grs(consensus_output: List[Tuple[int, np.ndarray]], l_out, M, n_workers=None, show_progress=True):
    """Decode one packet of the punctured GRS outer code (filtered mode).

    consensus_output: list of (strand_id, payload_bits) for the received strands.
    Returns the (M, payload_len) binary message matrix, or None if decoding fails.
    Uses the batched syndrome decoder (grs_decoder.py); n_workers processes share the
    per-codeword correction step.
    """
    if not consensus_output:
        return np.empty((0,), dtype=int), np.empty((0, 0), dtype=int)

    ids, payloads = zip(*consensus_output)
    subset_idx = np.fromiter(ids, dtype=np.int64)
    first_len = len(payloads[0])
    if any(len(p) != first_len for p in payloads):
        raise ValueError("All payload vectors must have the same length")
    if first_len % l_out != 0:
        raise ValueError("The length of the binary message must be divisible by the block length.")
    num_symbols = first_len // l_out

    bits = np.vstack(payloads).astype(np.int64, copy=False)
    weights = 1 << np.arange(l_out - 1, -1, -1, dtype=np.int64)
    Y = bits.reshape(len(subset_idx), num_symbols, l_out) @ weights   # (n, num_symbols)

    try:
        decoder = BatchGRSDecoder(subset_idx, M, c_exp=l_out)
        msg = decoder.decode(Y, n_workers=_normalize_worker_count(n_workers), show_progress=show_progress)
    except (GRSDecodingError, ValueError, NotImplementedError):
        return None

    msg = np.asarray(msg, dtype=np.int64)
    out = (msg[:, :, None] >> np.arange(l_out - 1, -1, -1, dtype=np.int64)) & 1
    return out.reshape(M, num_symbols * l_out).astype(int)

# -----------------------------
# Helpers
# -----------------------------

def dna_to_binary(dna_seq):
    binary_seq = []
    for base in dna_seq:
        if base == 'A':
            binary_seq.extend([0, 0])
        elif base == 'T':
            binary_seq.extend([0, 1])
        elif base == 'C':
            binary_seq.extend([1, 0])
        elif base == 'G':
            binary_seq.extend([1, 1])
        else:
            raise ValueError(f"Invalid DNA character: {base}")
    return binary_seq

def binary_to_decimal_blocks(binary_message, block_length):
    if len(binary_message) % block_length != 0:
        raise ValueError("The length of the binary message must be divisible by the block length.")
    blocks = [binary_message[i:i + block_length] for i in range(0, len(binary_message), block_length)]
    decimal_blocks = [int("".join(map(str, block)), 2) for block in blocks]
    return decimal_blocks

def decimal_to_binary_blocks(decimal_list, block_length):
    return [f"{x:0{block_length}b}" for x in decimal_list]

def _get_cache_key(**kwargs):
    key_json = json.dumps(kwargs, sort_keys=True)
    return hashlib.sha256(key_json.encode("utf-8")).hexdigest()[:16]


def _derive_packet_metadata(params, existing_packet_metadata, outer_rate, k):
    """Return per-packet decode metadata, deriving it for compact JSON files."""
    if existing_packet_metadata:
        return existing_packet_metadata

    original_size_bytes = params.get("original_size_bytes")
    if original_size_bytes is None:
        raise ValueError("No packet metadata found and original_size_bytes is missing")

    total_bits = int(original_size_bytes) * 8
    total_info_strands = math.ceil(total_bits / k) if total_bits else 0
    if total_info_strands <= 0:
        raise ValueError("Cannot decode an empty file with compact packet metadata")

    max_seqs_per_packet = params.get("max_seqs_per_packet", MAX_SEQS_PER_PACKET)
    packet_plan, _ = plan_packetization_by_rate(
        total_info_strands,
        outer_rate,
        max_seqs_per_packet,
    )
    if params.get("filtered"):
        candidate_pool_size = params.get("filtered_candidate_pool_size") or FILTERED_CANDIDATE_POOL_SIZE
        packet_plan, _ = maximize_outer_redundancy_for_filtered_packets(
            packet_plan,
            candidate_pool_size,
        )

    expected_num_packets = params.get("num_packets")
    if expected_num_packets is not None and len(packet_plan) != expected_num_packets:
        raise ValueError(
            "Compact metadata packet plan mismatch: "
            f"derived {len(packet_plan)} packet(s), expected {expected_num_packets}."
        )

    total_pad_size = total_info_strands * k - total_bits
    return [
        {
            "packet_id": packet["packet_id"],
            "M": packet["M"],
            "N_strands": packet["N_strands"],
            "outer_redundancy": packet["outer_redundancy"],
            "pad_size": total_pad_size if idx == len(packet_plan) - 1 else 0,
            **(
                {"selection_required": packet["selection_required"]}
                if "selection_required" in packet else {}
            ),
        }
        for idx, packet in enumerate(packet_plan)
    ]


def _build_packet_id_inverse_map(params, num_packets, seed):
    """Return encoded packet-id -> logical packet-id mapping."""
    packet_id_inverse_map = params.get("packet_id_inverse_map")
    if packet_id_inverse_map is not None:
        return {int(k): v for k, v in packet_id_inverse_map.items()}

    packet_id_map = params.get("packet_id_map")
    if packet_id_map is not None:
        return {v: i for i, v in enumerate(packet_id_map)}

    packet_id_bits = params.get("packet_id_bits", 16)
    rng = np.random.default_rng(seed)
    packet_id_map = rng.permutation(1 << packet_id_bits)[:num_packets]
    return {int(encoded_id): logical_id for logical_id, encoded_id in enumerate(packet_id_map)}


def _decode_single_packet_task(args):
    """Decode one packet end to end from pre-decoded uhats."""
    (
        packet_id,
        packet_uhats,
        metadata,
        l_out,
        filtered,
        seed,
        per_packet_workers,
        outer_rate,
    ) = args

    M = metadata["M"]
    C = rate_to_redundancy(outer_rate, M)
    N_strands = M + C

    if not packet_uhats:
        return packet_id, None, "No DNA sequences found"

    uhat_list = packet_uhats

    if filtered:
        indexed_uhat, _ = consensus_by_strand_id_grs(uhat_list, l_out)
        decoded_packet = Outer_Decode_grs(indexed_uhat, l_out, M, n_workers=per_packet_workers, show_progress=False)
    else:
        if C == 0:
            indexed_uhat = consensus_by_strand_id(uhat_list, l_out, N_strands, seed + packet_id)
            if not indexed_uhat:
                decoded_packet = None
            else:
                sorted_payloads = [payload for idx, payload in sorted(indexed_uhat, key=lambda x: x[0])]
                decoded_packet = np.array(sorted_payloads)
        else:
            indexed_uhat = consensus_by_strand_id(uhat_list, l_out, N_strands, seed + packet_id)
            decoded_binary_matrix = build_outer_decoder_input(indexed_uhat, N_strands)
            decoded_packet = Outer_Decode(decoded_binary_matrix, l_out, C, per_packet_workers, show_progress=False)

    if decoded_packet is None or (hasattr(decoded_packet, 'size') and decoded_packet.size == 0):
        return packet_id, None, "Outer decode failed"

    return packet_id, decoded_packet, None


def process_multipacket_decoding(
    packet_uhat_sequences: Dict[int, List[np.ndarray]],
    packet_metadata: List[dict],
    l_out: int,
    filtered: bool,
    seed: int,
    processes: int,
    *,
    outer_rate: float,
) -> Tuple[List[np.ndarray], List[int]]:
    print(f"\n=== MULTI-PACKET DECODING ===")

    num_packets = len(packet_metadata)
    all_decoded_packets = [None] * num_packets

    packet_workers, per_packet_workers = _plan_multipacket_workers(processes, num_packets)
    print(
        f"Worker plan: {packet_workers} packet worker(s), "
        f"{per_packet_workers} inner/outer worker(s) per packet"
    )

    metadata_by_id = {m["packet_id"]: m for m in packet_metadata}

    tasks = [
        (
            packet_id,
            packet_uhat_sequences.get(packet_id, []),
            metadata_by_id[packet_id],
            l_out,
            filtered,
            seed,
            per_packet_workers,
            outer_rate,
        )
        for packet_id in range(num_packets)
    ]

    def _run_sequential():
        for task in tqdm(tasks, total=len(tasks), desc="Outer decoding"):
            packet_id, decoded_packet, error = _decode_single_packet_task(task)
            if error is not None:
                raise RuntimeError(f"Packet {packet_id} failed: {error}")
            all_decoded_packets[packet_id] = decoded_packet

    def _run_parallel():
        with ProcessPoolExecutor(max_workers=packet_workers) as executor:
            futures = {executor.submit(_decode_single_packet_task, task): task[0] for task in tasks}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Outer decoding"):
                packet_id, decoded_packet, error = future.result()
                if error is not None:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError(f"Packet {packet_id} failed: {error}")
                all_decoded_packets[packet_id] = decoded_packet

    try:
        if packet_workers <= 1:
            _run_sequential()
        else:
            try:
                _run_parallel()
            except RuntimeError:
                raise
            except Exception:
                _run_sequential()
    except RuntimeError as e:
        print(f"\n❌ Decoding terminated: {e}")
        return all_decoded_packets, []

    return all_decoded_packets, []


def decode(
    file_name,
    input_path=None,
    processes=None,
    return_details=False,
    decoding_mode="single-read",
    Pd=None,
    Pi=None,
    Ps=None,
    multi_read_processes=1,
    decoding_depths=None,
    soft_fallback=True,
):
    """
    Decode DNA file from a TXT file with multi-packet support.

    For multi-packet files:
    - DNA sequences are grouped by packet ID (extracted from barcode)
    - Each packet is decoded independently
    - Decoded data is concatenated in packet order

    For single-packet files, behavior is identical to the original.

    Args:
        file_name (str): Name of the text file to decode (e.g., "encoded_file.txt").
        input_path (str or Path, optional): Folder where the file is located.
                                            Defaults to current working directory.
        processes (int, optional): Total process budget for parallel decoding
                                   (default: all available CPU cores). In "multi-read" mode,
                                   processes // multi_read_processes clusters are decoded at the same time.
        return_details (bool): Return a diagnostics dictionary instead of only success.
        decoding_mode (str): "single-read" (default) decodes every read independently; "multi-read" decodes
                             clusters of reads of the same sequence jointly. The input is used as clusters
                             when it starts with a ">cluster_" header line, otherwise the reads are clustered
                             with CD-HIT (cd-hit-est must be on PATH). Requires a file encoded with markers
                             and an inner code, and Pd, Pi and Ps.
        Pd, Pi, Ps (float, optional): Channel deletion, insertion and substitution probabilities for the inner
                             decoder; required in "multi-read" mode, optional in "single-read" mode
                             (estimated from each read when not given).
        multi_read_processes (int): (default 1) Processes used within the multi-read decoding of one cluster
                             (BCJR of each read, block maximum likelihood of each group); only used in
                             "multi-read" mode.
        decoding_depths (list of int, optional): Search depths of the offset-pattern inner decoder
                             (default [1, 1, 0, 0, 0]); only for files encoded without markers and with an
                             inner code (the inner code then uses marker period 0).
        soft_fallback (bool): Files encoded with markers: when the inner marker decoder fails on a read,
                             decode it again with the soft decoder (BCJR + Chase). Default True.
    
    Note:
        The random seed is automatically read from encoding_params.json.
        No manual seed input is required.
    """
    if decoding_mode not in ("single-read", "multi-read"):
        raise ValueError(f"decoding_mode must be 'single-read' or 'multi-read', got {decoding_mode!r}.")
    rates = _resolve_explicit_decoder_error_rates(Pd=Pd, Pi=Pi, Ps=Ps)
    if decoding_mode == "multi-read" and rates is None:
        raise ValueError("Multi-read decoding requires Pd, Pi, and Ps.")
    multi_read = decoding_mode == "multi-read"
    if multi_read:
        multi_read_processes = _check_multi_read_processes(multi_read_processes)
    elif multi_read_processes != 1:
        warnings.warn(f"multi_read_processes={multi_read_processes} has no effect in single-read mode; it only "
                      "applies to multi-read decoding.", UserWarning, stacklevel=2)

    inner_decoding_time = 0.0
    total_decoding_time = 0.0
    dmin = 5
    marker_period = 2
    l_in = 8
    l_out = 16
    codebook = load_codebook_dna()

    encoded_json_filename = "encoding_params.json"
    meta_path = os.path.join(os.getcwd(), encoded_json_filename)

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    params = metadata["params"]
    k = params["k"]
    n = params["n"]
    N = params["N"]
    K = params["K"]
    q = params["q"]
    l_out = params["l_out"]
    l_in = params["l_in"]
    c1 = metadata_value(params, "inner_guess_parities", "inner_redundancy")
    outer_rate = params.get("outer_rate")
    filtered = params["filtered"]
    useMarker = params["useMarker"]
    original_extension = params["original_extension"]
    seed = params.get("seed")
    # inner-code check-parity layout; files without the key were encoded in protected mode
    check_parity_mode = params.get("check_parity_mode", "protected")
    if check_parity_mode not in ("protected", "unprotected"):
        raise ValueError(f"Unsupported check_parity_mode in encoding_params.json: {check_parity_mode!r}")
    c2 = int(params.get("inner_check_parities", 1))
    if c2 < 1 or (check_parity_mode == "protected" and c2 != 1):
        raise ValueError(f"Unsupported inner_check_parities={c2} for check_parity_mode={check_parity_mode!r}")
    
    if multi_read and (not useMarker or c1 == 0):
        raise ValueError(
            "Multi-read decoding needs a file encoded with markers (useMarker=True) and an inner code "
            "(inner_guess_parities > 0)."
        )

    # Offset-pattern search depths: only the inner decoder without markers (marker period 0) uses them
    inner_depths = DEFAULT_DECODING_DEPTHS
    if decoding_depths is not None:
        if useMarker:
            raise ValueError("decoding_depths can only be set when marker_period=0: this file was encoded with "
                             "markers (inner marker period 2).")
        if c1 == 0:
            raise ValueError("decoding_depths has no effect: this file was encoded without an inner code "
                             "(inner_guess_parities=0).")
        inner_depths = check_decoding_depths(decoding_depths)

    if seed is None:
        raise ValueError(
            "Random seed not found in encoding parameters. "
            "Please ensure you're using a valid encoding_params.json file from the new codec version."
        )

    if outer_rate is None:
        if "outer_redundancy" in params:
            raise ValueError(
                "Old encoding format detected (uses outer_redundancy instead of outer_rate). "
                "Please re-encode your file with the new codec version."
            )
        raise ValueError("outer_rate not found in encoding parameters")

    is_multipacket = params.get("is_multipacket", False)
    num_packets = params.get("num_packets", 1)
    packet_id_bits = params.get("packet_id_bits", 16 if is_multipacket else 0)
    packet_metadata = _derive_packet_metadata(
        params,
        metadata.get("packets", []),
        outer_rate,
        k,
    )

    if not is_multipacket:
        if packet_metadata:
            M_single = packet_metadata[0]["M"]
            C_single = rate_to_redundancy(outer_rate, M_single)
            N_strands = M_single + C_single
            pad_size = packet_metadata[0].get("pad_size", 0)
            C = C_single
        else:
            raise ValueError("No packet metadata found for single-packet decoding")

    processes = _normalize_worker_count(processes)
    print(f"Using process budget: {processes}")

    if input_path is None:
        input_path = Path.cwd()
    else:
        input_path = Path(input_path)

    file_path = input_path / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"File to decode not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        raw_lines = f.read().splitlines()

    clusters = None
    cluster_source = None
    clusters_path = None
    if clustering.is_clustered(raw_lines):
        clusters = clustering.parse_clusters(raw_lines)
        cluster_source = "input"
        consensuses = [read for reads in clusters for read in reads]
        if not multi_read:
            clusters = None          # single-read: the cluster headers are ignored
    else:
        consensuses = [
            line.strip()
            for line in raw_lines
            if line.strip() and not line.lstrip().startswith("#")
        ]

    print(f"Loaded {len(consensuses)} sequences from {file_path}")

    start_time = time.perf_counter()
    if multi_read and clusters is None:
        print("Clustering reads with CD-HIT...")
        clusters = clustering.cluster_with_cdhit(consensuses, processes=processes)
        cluster_source = "cd-hit"
        clusters_path = os.path.join(os.getcwd(), "clusters_cdhit.txt")
        clustering.write_clusters(clusters, clusters_path)
        print(f"  {len(clusters)} clusters saved to {clusters_path}")
    elif multi_read:
        print(f"Using the {len(clusters)} clusters given in the input file")

    per_strand_profile_summary = None
    cluster_summary = None
    if c1 != 0 and useMarker:
        profile_mode = "explicit" if rates is not None else "estimated"
    else:
        profile_mode = "not_applicable"

    if is_multipacket:
        print("Inner decoding all DNA sequences...")
        if multi_read:
            inner_decoding_time, uhats, per_strand_profile_summary, cluster_summary = parallel_decode_multiread(
                clusters,
                n, l_in, N, K, c1, marker_period, q, rates, seed,
                n_workers=processes,
                check_parity_mode=check_parity_mode, c2=c2,
                multi_read_processes=multi_read_processes, soft_fallback=bool(soft_fallback),
            )
        elif c1 != 0:
            if useMarker:
                inner_decoding_time, uhats, per_strand_profile_summary = parallel_decode_realtime(
                    consensuses,
                    n, l_in, N, K, c1, marker_period, q,
                    n_workers=processes,
                    check_parity_mode=check_parity_mode, c2=c2, rates=rates,
                    soft_fallback=bool(soft_fallback),
                )
            else:
                len_last = (k - 1) % l_in + 1
                lambda_depths = list(inner_depths)   # search limit = number of depths
                lim = len(lambda_depths)

                cache_dir = os.path.join(os.path.expanduser("~"), ".mgcp_cache")
                os.makedirs(cache_dir, exist_ok=True)
                # unprotected: patterns also cover the in-stream check block (extra=1);
                # the protected cache key is unchanged, so existing cache files stay valid
                extra = c2 if check_parity_mode == "unprotected" else 0
                cache_key = _get_cache_key(
                    lambda_depths=lambda_depths, K=K, len_last=len_last, lim=lim, c1=c1,
                    pattern_order="gcplus",
                    **({"extra": extra} if extra else {}),
                )
                cache_file = os.path.join(cache_dir, f"patterns_{cache_key}.pkl")
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        Patterns = pickle.load(f)
                    print(f"[cache] Loaded precomputed patterns from {cache_file}")
                else:
                    Patterns = preCompute_Patterns(lambda_depths, K, len_last, lim, c1, extra)
                    with open(cache_file, "wb") as f:
                        pickle.dump(Patterns, f)
                    print(f"[cache] Saved new precomputed patterns to {cache_file}")

                inner_decoding_time, uhats = parallel_decode_GCP(
                    consensuses, n, k, l_in, N, K, c1, q, len_last, lim,
                    Patterns, codebook, dmin, opt=False, n_workers=processes,
                    check_parity_mode=check_parity_mode, c2=c2,
                )
        else:
            inner_start_time = time.perf_counter()
            uhats = []
            for consensus_seq in tqdm(consensuses, total=len(consensuses), desc="Decoding"):
                if len(consensus_seq) == n:
                    uhat = dna_to_binary(consensus_seq)
                else:
                    uhat = None
                uhats.append(uhat)
            inner_decoding_time = time.perf_counter() - inner_start_time

        print("Grouping DNA sequences by packet ID...")
        packet_sequences = {}
        inv_map = _build_packet_id_inverse_map(params, num_packets, seed)

        for uhat in uhats:
            if uhat is None or len(uhat) < packet_id_bits + l_out:
                continue
            packet_id_bits_extracted = uhat[:packet_id_bits]
            packet_id_decimal = 0
            for bit in packet_id_bits_extracted:
                packet_id_decimal = (packet_id_decimal << 1) | int(bit)

            packet_id = inv_map.get(packet_id_decimal, -1)
            if packet_id == -1:
                continue

            payload_with_strand_id = uhat[packet_id_bits:]
            packet_sequences.setdefault(packet_id, []).append(payload_with_strand_id)

        total_grouped = sum(len(v) for v in packet_sequences.values())
        print(f"  Grouped {total_grouped} DNA sequences into {len(packet_sequences)} packet buckets")

        print("Outer decoding...")

        all_decoded_packets, failed_packets = process_multipacket_decoding(
            packet_sequences,
            packet_metadata,
            l_out,
            filtered,
            seed,
            processes,
            outer_rate=outer_rate,
        )

        if failed_packets:
            print(f"\nWARNING: Failed to decode packets: {failed_packets}")

        successful_packets = [p for p in all_decoded_packets if p is not None and p.size > 0]
        if len(successful_packets) == len(packet_metadata):
            decoded_file = np.vstack(successful_packets)
            success = True
            total_pad_size = sum(packet["pad_size"] for packet in packet_metadata)
        else:
            success = False
            decoded_file = None

    else:
        print("Inner decoding...")
        if multi_read:
            inner_decoding_time, uhats, per_strand_profile_summary, cluster_summary = parallel_decode_multiread(
                clusters,
                n, l_in, N, K, c1, marker_period, q, rates, seed,
                n_workers=processes,
                check_parity_mode=check_parity_mode, c2=c2,
                multi_read_processes=multi_read_processes, soft_fallback=bool(soft_fallback),
            )
        elif c1 != 0:
            if useMarker:
                inner_decoding_time, uhats, per_strand_profile_summary = parallel_decode_realtime(
                    consensuses,
                    n, l_in, N, K, c1, marker_period, q,
                    n_workers=processes,
                    check_parity_mode=check_parity_mode, c2=c2, rates=rates,
                    soft_fallback=bool(soft_fallback),
                )
            else:
                len_last = (k - 1) % l_in + 1
                lambda_depths = list(inner_depths)   # search limit = number of depths
                lim = len(lambda_depths)

                cache_dir = os.path.join(os.path.expanduser("~"), ".mgcp_cache")
                os.makedirs(cache_dir, exist_ok=True)
                # unprotected: patterns also cover the in-stream check block (extra=1);
                # the protected cache key is unchanged, so existing cache files stay valid
                extra = c2 if check_parity_mode == "unprotected" else 0
                cache_key = _get_cache_key(
                    lambda_depths=lambda_depths, K=K, len_last=len_last, lim=lim, c1=c1,
                    pattern_order="gcplus",
                    **({"extra": extra} if extra else {}),
                )
                cache_file = os.path.join(cache_dir, f"patterns_{cache_key}.pkl")
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        Patterns = pickle.load(f)
                    print(f"[cache] Loaded precomputed patterns from {cache_file}")
                else:
                    Patterns = preCompute_Patterns(lambda_depths, K, len_last, lim, c1, extra)
                    with open(cache_file, "wb") as f:
                        pickle.dump(Patterns, f)
                    print(f"[cache] Saved new precomputed patterns to {cache_file}")

                inner_decoding_time, uhats = parallel_decode_GCP(
                    consensuses, n, k, l_in, N, K, c1, q, len_last, lim,
                    Patterns, codebook, dmin, opt=False, n_workers=processes,
                    check_parity_mode=check_parity_mode, c2=c2,
                )
        else:
            inner_start_time = time.perf_counter()
            uhats = []
            for consensus_seq in consensuses:
                if len(consensus_seq) == n:
                    uhat = dna_to_binary(consensus_seq)
                else:
                    uhat = None
                uhats.append(uhat)
            inner_decoding_time = time.perf_counter() - inner_start_time

        uhat_list = [uhat for uhat in uhats if uhat is not None]

        print("Outer decoding...")

        if filtered:
            indexed_uhat, strand_to_positions = consensus_by_strand_id_grs(uhat_list, l_out)
            filter_file_path = "filter_indices.txt"
            if os.path.exists(filter_file_path):
                with open(filter_file_path, 'r') as f:
                    valid_indices = set(int(line.strip()) for line in f if line.strip())
                indexed_uhat_filtered = [(idx, payload) for idx, payload in indexed_uhat if idx in valid_indices]
            else:
                indexed_uhat_filtered = indexed_uhat
            decoded_file = Outer_Decode_grs(indexed_uhat_filtered, l_out, N_strands - C, n_workers=processes)
        else:
            indexed_uhat = consensus_by_strand_id(uhat_list, l_out, N_strands, seed)
            decoded_binary_matrix = build_outer_decoder_input(indexed_uhat, N_strands)
            decoded_file = Outer_Decode(decoded_binary_matrix, l_out, C, processes)

        success = decoded_file is not None
        total_pad_size = pad_size

    total_decoding_time = time.perf_counter() - start_time

    if success and decoded_file is not None:
        flat_bits = np.concatenate(decoded_file).astype(np.uint8)
        if total_pad_size > 0:
            flat_bits = flat_bits[:-total_pad_size]
        decoded_bytes = np.packbits(flat_bits)

        decoded_filename = f"decoded_output{original_extension}"
        decoded_path = os.path.join(os.getcwd(), decoded_filename)
        with open(decoded_path, "wb") as f:
            f.write(decoded_bytes.tobytes())

        print(f"\n✅ Decoded file saved to {decoded_path}")
        print(f"Total decoding time: {total_decoding_time:.2f} s")
    else:
        decoded_path = None
        print("\n❌ Decoding failed — No file saved")

    if return_details:
        return {
            "success": bool(success),
            "decoding_mode": decoding_mode,
            "profile_mode": profile_mode,
            "Pd": rates[0] if rates is not None else None,
            "Pi": rates[1] if rates is not None else None,
            "Ps": rates[2] if rates is not None else None,
            "Pe": sum(rates) if rates is not None else None,
            "calibration": None,
            "calibration_time_sec": 0.0,
            "per_strand_profile_summary": per_strand_profile_summary,
            "inner_decoding_time_sec": inner_decoding_time,
            "total_decoding_time_sec": total_decoding_time,
            "decoded_path": decoded_path,
            "sequence_count": len(consensuses),
            "cluster_source": cluster_source if multi_read else None,
            "clusters_path": clusters_path,
            "cluster_summary": cluster_summary,
            **({"decoding_depths": list(inner_depths)} if c1 != 0 and not useMarker else {}),
            **({"soft_fallback": bool(soft_fallback)} if c1 != 0 and useMarker else {}),
        }
    return success
