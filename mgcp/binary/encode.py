from .GCP_Encode_binary import GCP_Encode_binary_brute
from .MGCP_Encode_Binary_p1 import MGCP_Encode_Binary_p1
from .MGCP_Encode_Binary_p2 import MGCP_Encode_Binary_p2
from mgcp.utils.loader import load_codebook_binary
import json
from mgcp.utils.compat import resolve_renamed
import os

CHECK_PARITY_MODES = ("protected", "unprotected")
DEFAULT_CHECK_PARITY_MODE = "unprotected"

def encode(binary_message, l, guess_parities_count=None, marker_period=None, export_json=False, export_path=None,
           check_parity_mode=DEFAULT_CHECK_PARITY_MODE, check_parities_count=1, *, parities_count=None):
    """
    Encode a binary message using MGC+ encoding.
    
    Args:
        binary_message (list[int]): Binary input message.
        l (int): Block size.
        guess_parities_count (int): Number of guess parities (c1). Each adds one l-bit block.
        marker_period (int): Marker period (0, 1, or 2).
        export_json (bool, optional): If True, saves metadata to a JSON file.
        export_path (str, optional): Path for exporting metadata JSON (default: current directory).
        check_parity_mode (str, optional): "unprotected" (default) sends the check parities as ordinary
            final blocks; "protected" sends the check parity as a check-parity codebook word appended
            at the end.
        check_parities_count (int, optional): Number of check parities (c2, default 1). Values other
            than 1 are only allowed in "unprotected" mode.
        parities_count (int, optional): Deprecated alias of guess_parities_count.
    
    Returns:
        tuple: (codeword, metadata)
    """


    guess_parities_count = resolve_renamed(guess_parities_count, parities_count,
                                           "guess_parities_count", "parities_count", "encode")
    if marker_period is None:
        raise TypeError("encode() missing required argument: 'marker_period'")
    k = len(binary_message)
    codebook = load_codebook_binary()

    # l must be even and must not exceed 8
    if l > 8:
        raise ValueError(f"Invalid block size l={l}. It must not exceed 8.")

    if check_parity_mode not in CHECK_PARITY_MODES:
        raise ValueError(f"Invalid check_parity_mode={check_parity_mode!r}. Must be one of {CHECK_PARITY_MODES}.")

    # check_parities_count (c2): configurable only in unprotected mode
    if isinstance(check_parities_count, bool) or not isinstance(check_parities_count, int) or check_parities_count < 1:
        raise ValueError(f"Invalid check_parities_count={check_parities_count!r}. It must be an integer >= 1.")
    if check_parity_mode == "protected" and check_parities_count != 1:
        raise ValueError(
            "check_parities_count can only be changed in check_parity_mode='unprotected'; "
            "protected mode always uses 1 check parity."
        )

    # marker_period must be 0, 1, or 2
    if marker_period not in (0, 1, 2):
        raise ValueError(f"Invalid marker_period={marker_period}. Must be 0, 1, or 2.")

    # k must be divisible by l
    if k % l != 0:
        raise ValueError(f"Length of binary message ({k}) must be divisible by l ({l}).")

    num_blocks = k // l

    # The Reed-Solomon codeword (data + guess + check parities) must fit in GF(2^l)
    rs_length = num_blocks + guess_parities_count + check_parities_count
    if rs_length > 2**l - 1:
        raise ValueError(
            f"Message too long for l={l}: {num_blocks} data blocks + {guess_parities_count} guess parities + "
            f"{check_parities_count} check parities = {rs_length} symbols, but the Reed-Solomon code over "
            f"GF(2^{l}) allows at most {2**l - 1}."
        )

    # --- Special condition for marker_period = 2 ---
    if marker_period == 2:
        total = num_blocks + guess_parities_count
        if total % 2 != 0:
            raise ValueError(
                f"For marker_period=2, total number of l-blocks ({num_blocks}) + "
                f"guess_parities_count ({guess_parities_count}) must be even (got {total})."
            )

    # --- Switch-case behavior depending on marker_period ---
    match marker_period:
        case 0:
            codeword, n, N, K, q, U, X = GCP_Encode_binary_brute(binary_message, l, guess_parities_count, codebook,
                                                             check_parity_mode=check_parity_mode,
                                                             c2=check_parities_count)

        case 1:
            codeword, n, N, K, q, U, X = MGCP_Encode_Binary_p1(binary_message, l, guess_parities_count, codebook,
                                                             check_parity_mode=check_parity_mode,
                                                             c2=check_parities_count)

        case 2:
            codeword, n, N, K, q, U, X = MGCP_Encode_Binary_p2(binary_message, l, guess_parities_count, codebook,
                                                             check_parity_mode=check_parity_mode,
                                                             c2=check_parities_count)

    # --- After encoding ---
    metadata = {
        "l": l,
        "guess_parities_count": guess_parities_count,
        "parities_count": guess_parities_count,  # old key, kept so older versions can read the metadata
        "marker_period": marker_period,
        "k": k,
        "K": K,
        "n": n,
        "N": N,
        "q": q,
        "check_parity_mode": check_parity_mode,
        "check_parities_count": check_parities_count,
    }

    # --- Optional JSON export ---
    if export_json:
        meta_path = export_path or os.path.join(os.getcwd(), "mgcp_encode_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    # Return both encoded message and metadata in memory
    return codeword, metadata
