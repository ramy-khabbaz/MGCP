"""Helpers for renamed parameters and metadata keys (backward compatibility)."""
import warnings


def resolve_renamed(new_value, old_value, new_name, old_name, func_name, required=True):
    """Return the value of a renamed argument, accepting its old name as a deprecated alias.

    Raises TypeError if both names are given, or if neither is given and the argument is required.
    """
    if old_value is not None:
        if new_value is not None:
            raise TypeError(f"{func_name}() got both '{new_name}' and its deprecated alias '{old_name}'.")
        warnings.warn(f"{func_name}(): '{old_name}' is deprecated; use '{new_name}' instead.",
                      DeprecationWarning, stacklevel=3)
        return old_value
    if new_value is None and required:
        raise TypeError(f"{func_name}() missing required argument: '{new_name}'")
    return new_value


def metadata_value(metadata, new_key, old_key, default=None):
    """Read a metadata value stored under its new key, falling back to the old key."""
    if new_key in metadata:
        return metadata[new_key]
    if old_key in metadata:
        return metadata[old_key]
    if default is not None:
        return default
    raise KeyError(f"metadata has neither '{new_key}' nor '{old_key}'")
