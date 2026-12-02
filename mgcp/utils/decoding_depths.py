"""Search depths of the GC+ offset-pattern decoder (marker period 0)."""
import numbers

# Entry d is the depth used when the received sequence is d symbols longer or shorter than expected;
# the list length is the largest such difference that is searched.
DEFAULT_DECODING_DEPTHS = (1, 1, 0, 0, 0)


def resolve_decoding_depths(decoding_depths, marker_period, where="marker_period"):
    """Validate decoding_depths and return them as a tuple (the default when None).

    Only marker period 0 uses the offset-pattern search, so setting the depths with another
    marker period raises ValueError. ``where`` names the setting in that error message.
    """
    if decoding_depths is None:
        return DEFAULT_DECODING_DEPTHS
    if marker_period != 0:
        raise ValueError(f"decoding_depths can only be set when marker_period=0 (got {where}={marker_period}).")
    if isinstance(decoding_depths, (str, bytes)) or not hasattr(decoding_depths, "__iter__"):
        raise ValueError(f"decoding_depths must be a list of non-negative integers, got {decoding_depths!r}.")
    depths = list(decoding_depths)
    if not depths:
        raise ValueError("decoding_depths must contain at least one value.")
    out = []
    for d in depths:
        if isinstance(d, bool) or not isinstance(d, numbers.Integral) or d < 0:
            raise ValueError(f"decoding_depths must be a list of non-negative integers, got {decoding_depths!r}.")
        out.append(int(d))
    return tuple(out)


def check_decoding_depths(decoding_depths):
    """Validate the values only (for callers that check the marker period separately)."""
    if decoding_depths is None:
        return None
    return resolve_decoding_depths(decoding_depths, 0)


def parse_decoding_depths(text):
    """Parse a comma-separated CLI value such as '1,1,0,0,0' (None stays None)."""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",")]
    if not parts or any(p == "" for p in parts):
        raise ValueError(f"decoding depths must be comma-separated non-negative integers, got {text!r}.")
    try:
        values = [int(p) for p in parts]
    except ValueError:
        raise ValueError(f"decoding depths must be comma-separated non-negative integers, got {text!r}.") from None
    if any(v < 0 for v in values):
        raise ValueError(f"decoding depths must be comma-separated non-negative integers, got {text!r}.")
    return values


DECODING_DEPTHS_HELP = ("Marker period 0 only: comma-separated search depths of the offset-pattern decoder "
                        "(default 1,1,0,0,0). Entry d applies when the sequence is d symbols longer or shorter "
                        "than expected and is the number of extra insertion/deletion pairs considered; the number "
                        "of entries is the largest such difference searched.")
