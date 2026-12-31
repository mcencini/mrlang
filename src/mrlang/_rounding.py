"""Opt-in for the legacy, empirical half-storage optimizations."""

import os


def halves() -> bool:
    """Only an explicit 1 allows automatic rounding. Set before building plans."""
    return os.environ.get("MRLANG_HALVES") == "1"
