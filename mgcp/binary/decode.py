from .GCP_Decode_binary import GCP_Decode_binary_brute
from mgcp.utils.compat import metadata_value
from mgcp.utils.decoding_depths import DEFAULT_DECODING_DEPTHS, resolve_decoding_depths
from .MGCP_Decode_Binary_p1 import MGCP_Decode_Binary_p1
from .MGCP_Decode_Binary_p2 import MGCP_Decode_Binary_p2
from .preCompute_Patterns import preCompute_Patterns
from mgcp.utils.loader import load_codebook_binary

import os
import pickle
import hashlib
from functools import lru_cache
import json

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


def _binary_string(sequence):
    return "".join(str(int(bit)) for bit in sequence)


def _binary_list(sequence):
    if isinstance(sequence, str):
        values = [int(bit) for bit in sequence.strip()]
    else:
        values = [int(bit) for bit in sequence]
    if any(bit not in (0, 1) for bit in values):
        raise ValueError("Encoded binary message must contain only 0 and 1.")
    return values


def _decode_once(corrupted_sequence, metadata, profile, decoding_depths=DEFAULT_DECODING_DEPTHS):
    corrupted_sequence = _binary_list(corrupted_sequence)
    l = metadata["l"]
    guess_parities_count = metadata_value(metadata, "guess_parities_count", "parities_count")
    marker_period = metadata["marker_period"]
    n = metadata["n"]
    k = metadata["k"]
    N = metadata["N"]
    K = metadata["K"]
    q = metadata["q"]
    # Metadata without the key (older files, codec-built metadata) = original protected mode
    check_parity_mode = metadata.get("check_parity_mode", "protected")
    if check_parity_mode not in ("protected", "unprotected"):
        raise ValueError(f"Unsupported check_parity_mode: {check_parity_mode!r}")
    # Number of check parities (c2); metadata without the key = 1
    c2 = int(metadata.get("check_parities_count", 1))
    if c2 < 1 or (check_parity_mode == "protected" and c2 != 1):
        raise ValueError(f"Unsupported check_parities_count={c2} for check_parity_mode={check_parity_mode!r}")

    codebook = load_codebook_binary()
    dmin = 5
    maxSize = 1000
    Pd, Pi, Ps = profile
    P0 = 0.5

    match marker_period:
        case 0:
            len_last = (k - 1) % l + 1
            # Offset-pattern search: depth per net length difference; the search limit is the list length
            lambda_depths = tuple(decoding_depths)
            lim = len(lambda_depths)

            extra = c2 if check_parity_mode == "unprotected" else 0
            Patterns = _get_patterns_cached(l, K, len_last, lim, guess_parities_count, lambda_depths, extra)

            decoded_message, _ = GCP_Decode_binary_brute(
                corrupted_sequence, n, k, l, N, K, guess_parities_count,
                q, len_last, lim, Patterns, codebook, dmin, opt=False,
                check_parity_mode=check_parity_mode, c2=c2
            )

        case 1:
            decoded_message = MGCP_Decode_Binary_p1(
                corrupted_sequence, n, l, N, K, guess_parities_count, c2, q, maxSize,
                P0, Pd, Pi, Ps, codebook, dmin,
                check_parity_mode=check_parity_mode
            )

        case 2:
            decoded_message = MGCP_Decode_Binary_p2(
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


def _soft_decode(sequence, metadata, profile):
    """Soft decoding of one binary sequence (BCJR + Chase, shared with mgcp.dna.multiread); None if it fails."""
    from mgcp.dna import multiread          # loaded only when the soft decoder is used
    check_parity_mode = metadata.get("check_parity_mode", "protected")
    c2 = int(metadata.get("check_parities_count", 1))
    bits, _ = multiread.decode_reads(
        [sequence], metadata["K"], metadata_value(metadata, "guess_parities_count", "parities_count"), c2,
        check_parity_mode, *profile, codebook=load_codebook_binary(), n=metadata["n"],
        marker_period=metadata["marker_period"], kind="binary", l=int(metadata["l"]))
    return bits


def decode(
    corrupted_sequence,
    metadata=None,
    meta_path=None,
    Pd=None,
    Pi=None,
    Ps=None,
    return_diagnostics=False,
    decoding_depths=None,
    soft_fallback=True,
):
    """Decode an MGC+ binary sequence.

    decoding_depths: (optional, marker period 0 only) search depths of the offset-pattern decoder,
    default [1, 1, 0, 0, 0]; entry d is used when the received sequence is d bits longer or shorter
    than expected, and the list length is the largest such difference searched.
    soft_fallback: (default True; marker periods 1 and 2 with l = 7 or 8 only) when the marker decoder fails, decode
    the sequence again with the soft decoder (BCJR + Chase decoding of the Reed-Solomon code).
    """
    if metadata is None:
        meta_path = meta_path or os.path.join(os.getcwd(), "mgcp_encode_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("Metadata not found.")
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    depths = resolve_decoding_depths(decoding_depths, metadata["marker_period"])

    normalized = _binary_string(_binary_list(corrupted_sequence))
    explicit_profile = _resolve_explicit_decoder_error_rates(Pd=Pd, Pi=Pi, Ps=Ps)
    if explicit_profile is None:
        profile, drift_diagnostics = _profile_from_length_drift_floor(
            len(normalized), metadata["n"]
        )
        mode = "estimated"
    else:
        profile = explicit_profile
        drift_diagnostics = {}
        mode = "explicit"

    decoded_message = _decode_once(normalized, metadata, profile, depths)
    soft_applies = metadata["marker_period"] in (1, 2) and int(metadata["l"]) in (7, 8)
    soft_used = False
    if not decoded_message and soft_fallback and soft_applies:
        soft_used = True
        soft_message = _soft_decode(normalized, metadata, profile)
        if soft_message is not None:
            decoded_message = soft_message
    diagnostics = {
        "mode": mode,
        "selected_profile": {
            "Pd": profile[0],
            "Pi": profile[1],
            "Ps": profile[2],
        },
        "estimated_Pe": sum(profile),
        "check_parity_mode": metadata.get("check_parity_mode", "protected"),
        "check_parities_count": int(metadata.get("check_parities_count", 1)),
        **({"decoding_depths": list(depths)} if metadata["marker_period"] == 0 else {}),
        "soft_fallback": bool(soft_fallback) and soft_applies,
        "decoder": "soft" if soft_used else "marker",
        **drift_diagnostics,
    }

    if return_diagnostics:
        return decoded_message, diagnostics
    return decoded_message
