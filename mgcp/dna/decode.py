from .GCP_Decode_DNA import GCP_Decode_DNA_brute
from mgcp.utils.compat import metadata_value
from mgcp.utils.decoding_depths import DEFAULT_DECODING_DEPTHS, resolve_decoding_depths
from .MGCP_Decode_DNA_p1 import MGCP_Decode_DNA_p1
from .MGCP_Decode_DNA_p2 import MGCP_Decode_DNA_p2
from .preCompute_Patterns import preCompute_Patterns
from mgcp.utils.loader import load_codebook_dna

import os
import pickle
import hashlib
from functools import lru_cache
import json
import warnings

# ============================================================
#               PATTERN CACHE SYSTEM
# ============================================================

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".mgcp_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)


def _patterns_cache_key(l, K, len_last, lim, guess_parities_count, lambda_depths, extra=0):
    # "gcplus-order": patterns are sorted in the GC+ order (cache files from the old order are not reused)
    params = (l, K, len_last, lim, guess_parities_count, lambda_depths, "gcplus-order")
    if extra:
        params = params + (extra,)
    key = pickle.dumps(params)
    return hashlib.sha256(key).hexdigest()[:16]


@lru_cache(maxsize=16)
def _get_patterns_cached(l, K, len_last, lim, guess_parities_count, lambda_depths_tuple, extra=0):
    """Memory + disk cached Patterns loader."""
    lambda_depths = list(lambda_depths_tuple)
    key = _patterns_cache_key(l, K, len_last, lim, guess_parities_count, lambda_depths, extra)
    cache_file = os.path.join(_CACHE_DIR, f"patterns_{key}.pkl")

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    Patterns = preCompute_Patterns(lambda_depths, K, len_last, lim, guess_parities_count, extra)

    with open(cache_file, "wb") as f:
        pickle.dump(Patterns, f)

    return Patterns


# ============================================================
#                       DECODER
# ============================================================

REALTIME_DRIFT_FLOOR = 0.01
DECODING_MODES = ("single-read", "multi-read")


def _resolve_explicit_decoder_error_rates(Pd=None, Pi=None, Ps=None):
    provided = [rate is not None for rate in (Pd, Pi, Ps)]
    if not any(provided):
        return None
    if not all(provided):
        raise ValueError("Provide Pd, Pi, and Ps together, or leave all three unset.")

    Pd, Pi, Ps = float(Pd), float(Pi), float(Ps)
    rates = {"Pd": Pd, "Pi": Pi, "Ps": Ps}
    for name, rate in rates.items():
        if rate < 0 or rate >= 1:
            raise ValueError(f"{name} must be in [0, 1), got {rate}.")

    if Pd + Pi + Ps >= 1:
        raise ValueError(f"Pd + Pi + Ps must be less than 1, got {Pd + Pi + Ps}.")

    return Pd, Pi, Ps


def _check_parity_settings(metadata):
    # Metadata without the key (older files, codec-built metadata) = original protected mode
    check_parity_mode = metadata.get("check_parity_mode", "protected")
    if check_parity_mode not in ("protected", "unprotected"):
        raise ValueError(f"Unsupported check_parity_mode: {check_parity_mode!r}")
    # Number of check parities (c2); metadata without the key = 1
    c2 = int(metadata.get("check_parities_count", 1))
    if c2 < 1 or (check_parity_mode == "protected" and c2 != 1):
        raise ValueError(f"Unsupported check_parities_count={c2} for check_parity_mode={check_parity_mode!r}")
    return check_parity_mode, c2


def _decode_once(corrupted_sequence, metadata, profile, decoding_depths=DEFAULT_DECODING_DEPTHS):
    l = metadata["l"]
    guess_parities_count = metadata_value(metadata, "guess_parities_count", "parities_count")
    marker_period = metadata["marker_period"]
    n = metadata["n"]
    k = metadata["k"]
    N = metadata["N"]
    K = metadata["K"]
    q = metadata["q"]
    check_parity_mode, c2 = _check_parity_settings(metadata)

    codebook = load_codebook_dna()
    dmin = 5
    maxSize = 1000
    Pd, Pi, Ps = profile
    P0 = 0.25

    match marker_period:
        case 0:
            len_last = (k - 1) % l + 1
            # Offset-pattern search: depth per net length difference; the search limit is the list length
            lambda_depths = tuple(decoding_depths)
            lim = len(lambda_depths)

            extra = c2 if check_parity_mode == "unprotected" else 0
            Patterns = _get_patterns_cached(l, K, len_last, lim, guess_parities_count, lambda_depths, extra)

            decoded_message, _ = GCP_Decode_DNA_brute(
                corrupted_sequence, n, k, l, N, K, guess_parities_count,
                q, len_last, lim, Patterns, codebook, dmin, opt=False,
                check_parity_mode=check_parity_mode, c2=c2
            )

        case 1:
            decoded_message, _, _, _ = MGCP_Decode_DNA_p1(
                corrupted_sequence, n, l, N, K, guess_parities_count, c2, q, maxSize,
                P0, Pd, Pi, Ps, codebook, dmin,
                check_parity_mode=check_parity_mode
            )

        case 2:
            decoded_message, _, _, _, _ = MGCP_Decode_DNA_p2(
                corrupted_sequence, n, l, N, K, guess_parities_count, c2, q, maxSize,
                2, P0, Pd, Pi, Ps, codebook, dmin,
                check_parity_mode=check_parity_mode
            )

        case _:
            raise ValueError(f"Unsupported marker_period: {marker_period}")

    return decoded_message


def _profile_from_length_drift_floor(received_length, expected_length):
    """Estimate one drift-only profile with a fixed 1% nonzero floor."""
    expected_length = max(int(expected_length), 1)
    net_drift = int(received_length) - expected_length
    drift_rate = abs(net_drift) / expected_length
    floor = REALTIME_DRIFT_FLOOR

    if net_drift > 0:
        deletion_rate = floor
        insertion_rate = floor + drift_rate
        substitution_rate = insertion_rate
    elif net_drift < 0:
        insertion_rate = floor
        deletion_rate = floor + drift_rate
        substitution_rate = deletion_rate
    else:
        deletion_rate = insertion_rate = substitution_rate = floor

    profile = (deletion_rate, insertion_rate, substitution_rate)
    total = sum(profile)
    if total >= 0.95:
        profile = tuple(rate * 0.95 / total for rate in profile)

    return profile, {
        "expected_length": expected_length,
        "received_length": int(received_length),
        "net_drift": net_drift,
        "drift_rate": drift_rate,
        "floor": floor,
        "target_Pe": sum(profile),
    }


def _as_read(read):
    return read if isinstance(read, str) else "".join(read)


def _several_reads(corrupted_sequence):
    """True when a list/tuple of several reads (strings longer than one base) was given."""
    if isinstance(corrupted_sequence, str) or not isinstance(corrupted_sequence, (list, tuple)):
        return False
    return sum(1 for r in corrupted_sequence if not isinstance(r, str) or len(r) > 1) > 1


def _check_multi_read_processes(multi_read_processes):
    try:
        value = int(multi_read_processes)
    except (TypeError, ValueError):
        raise ValueError(f"multi_read_processes must be a positive integer, got {multi_read_processes!r}.") from None
    if value < 1 or value != multi_read_processes:
        raise ValueError(f"multi_read_processes must be a positive integer, got {multi_read_processes!r}.")
    return value


def warn_multi_read_processes_unused(multi_read_processes, where="single-read mode"):
    if multi_read_processes is not None and multi_read_processes != 1:
        warnings.warn(f"multi_read_processes={multi_read_processes} has no effect in {where}; it only applies to "
                      "multi-read decoding.", UserWarning, stacklevel=3)


def _soft_fallback_applies(metadata):
    """The soft decoder covers marker periods 1 and 2 with l = 8."""
    return metadata["marker_period"] in (1, 2) and int(metadata["l"]) == 8


def _soft_decode(read, metadata, profile):
    """Soft decoding of one read (BCJR + Chase, mgcp.dna.multiread); None if it fails."""
    from . import multiread          # loaded only when the soft decoder is used
    check_parity_mode, c2 = _check_parity_settings(metadata)
    bits, _ = multiread.decode_reads(
        ["".join(read)], metadata["K"], metadata_value(metadata, "guess_parities_count", "parities_count"), c2,
        check_parity_mode, *profile, codebook=load_codebook_dna(), n=metadata["n"],
        marker_period=metadata["marker_period"], kind="dna")
    return bits


def decode_multi_read(reads, metadata, Pd, Pi, Ps, return_diagnostics=False, seed=0, multi_read_processes=1,
                      soft_fallback=True):
    """Multi-read decoding of several reads of one sequence (marker period 1 or 2, l = 8, known Pd/Pi/Ps).

    One read is decoded with the single-read decoder (then, if it fails and soft_fallback is True, with the
    soft decoder). More than multiread.MAX_READS reads are subsampled at random with the given seed.
    multi_read_processes > 1 runs the BCJR of each read and the block maximum likelihood of each group in that
    many worker processes (identical results).
    """
    multi_read_processes = _check_multi_read_processes(multi_read_processes)
    from . import multiread          # loaded only when multi-read decoding is used
    if isinstance(reads, str):
        reads = [reads]
    reads = [_as_read(r) for r in reads]
    if not reads:
        raise ValueError("Multi-read decoding needs at least one read.")
    marker_period = metadata["marker_period"]
    if marker_period not in multiread.MARKER_PERIODS:
        raise ValueError(f"Multi-read decoding supports marker periods 1 and 2 (got {marker_period}).")
    if metadata["l"] != multiread.SUPPORTED_L:
        raise ValueError(f"Multi-read decoding supports l=8 only (got l={metadata['l']}).")
    profile = _resolve_explicit_decoder_error_rates(Pd=Pd, Pi=Pi, Ps=Ps)
    if profile is None:
        raise ValueError("Multi-read decoding requires Pd, Pi, and Ps.")
    check_parity_mode, c2 = _check_parity_settings(metadata)

    if len(reads) == 1:
        decoded_message = _decode_once(reads[0], metadata, profile)
        info = {"decoder": "single-read", "reads_given": 1, "reads_used": 1}
        if not decoded_message and soft_fallback:
            decoded_message = _soft_decode(reads[0], metadata, profile)
            info["decoder"] = "single-read, soft fallback"
    else:
        used = multiread.select_reads(reads, seed=seed)
        decoded_message, chase_info = multiread.decode_reads(
            used, metadata["K"], metadata_value(metadata, "guess_parities_count", "parities_count"), c2,
            check_parity_mode, *profile, codebook=load_codebook_dna(), n=metadata["n"],
            processes=multi_read_processes, marker_period=marker_period,
        )
        info = {"decoder": "multi-read", "reads_given": len(reads), "reads_used": len(used),
                "multi_read_processes": multi_read_processes, **chase_info}

    if not return_diagnostics:
        return decoded_message
    return decoded_message, {
        "mode": "explicit",
        "decoding_mode": "multi-read",
        "selected_profile": {"Pd": profile[0], "Pi": profile[1], "Ps": profile[2]},
        "estimated_Pe": sum(profile),
        "check_parity_mode": check_parity_mode,
        "check_parities_count": c2,
        **info,
    }


def decode(
    corrupted_sequence,
    metadata=None,
    meta_path=None,
    Pd=None,
    Pi=None,
    Ps=None,
    return_diagnostics=False,
    decoding_mode="single-read",
    multi_read_processes=1,
    decoding_depths=None,
    soft_fallback=True,
):
    """Decode an MGC+ DNA sequence.

    decoding_mode: "single-read" (default) decodes one read; "multi-read" decodes a list of reads of the
    same sequence jointly (marker period 1 or 2 and l = 8 only; Pd, Pi and Ps are required).
    multi_read_processes: (default 1) worker processes used within the multi-read decoding of the sequence
    (BCJR of each read, block maximum likelihood of each group); only used in "multi-read" mode.
    decoding_depths: (optional, marker period 0 only) search depths of the offset-pattern decoder,
    default [1, 1, 0, 0, 0]; entry d is used when the received sequence is d bases longer or shorter
    than expected, and the list length is the largest such difference searched.
    soft_fallback: (default True; marker periods 1 and 2 with l = 8 only) when the marker decoder fails, decode
    the read again with the soft decoder (BCJR + Chase decoding of the Reed-Solomon code).
    """
    if decoding_mode not in DECODING_MODES:
        raise ValueError(f"decoding_mode must be 'single-read' or 'multi-read', got {decoding_mode!r}.")
    if metadata is None:
        meta_path = meta_path or os.path.join(os.getcwd(), "mgcp_encode_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("Metadata not found.")
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    depths = resolve_decoding_depths(decoding_depths, metadata["marker_period"])

    if decoding_mode == "multi-read":
        return decode_multi_read(corrupted_sequence, metadata, Pd, Pi, Ps, return_diagnostics=return_diagnostics,
                                 multi_read_processes=multi_read_processes, soft_fallback=soft_fallback)
    warn_multi_read_processes_unused(multi_read_processes)

    if _several_reads(corrupted_sequence):
        raise ValueError("Several reads were given; use decoding_mode='multi-read' to decode them jointly.")
    if isinstance(corrupted_sequence, (list, tuple)) and len(corrupted_sequence) == 1 \
            and isinstance(corrupted_sequence[0], str):
        corrupted_sequence = corrupted_sequence[0]

    explicit_profile = _resolve_explicit_decoder_error_rates(Pd=Pd, Pi=Pi, Ps=Ps)
    if explicit_profile is None:
        received = "".join(corrupted_sequence)
        profile, drift_diagnostics = _profile_from_length_drift_floor(
            len(received), metadata["n"]
        )
        mode = "estimated"
    else:
        profile = explicit_profile
        drift_diagnostics = {}
        mode = "explicit"

    decoded_message = _decode_once(corrupted_sequence, metadata, profile, depths)
    soft_used = False
    if not decoded_message and soft_fallback and _soft_fallback_applies(metadata):
        decoded_message = _soft_decode(corrupted_sequence, metadata, profile)
        soft_used = True
    diagnostics = {
        "mode": mode,
        "decoding_mode": "single-read",
        "selected_profile": {
            "Pd": profile[0],
            "Pi": profile[1],
            "Ps": profile[2],
        },
        "estimated_Pe": sum(profile),
        "check_parity_mode": metadata.get("check_parity_mode", "protected"),
        "check_parities_count": int(metadata.get("check_parities_count", 1)),
        **({"decoding_depths": list(depths)} if metadata["marker_period"] == 0 else {}),
        "soft_fallback": bool(soft_fallback) and _soft_fallback_applies(metadata),
        "decoder": "soft" if soft_used else "marker",
        **drift_diagnostics,
    }

    if return_diagnostics:
        return decoded_message, diagnostics
    return decoded_message
