"""Whether mrlang may keep in half precision what it is not told to keep in full."""

import os


def halves() -> bool:
    """``MRLANG_HALVES=0`` turns it off everywhere.  Set before plans are made."""
    return os.environ.get("MRLANG_HALVES", "") != "0"
