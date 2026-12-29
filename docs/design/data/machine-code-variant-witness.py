"""Synthetic S3 witness. No GPU, PTX compiler or real library is involved.

From the repository root:
    python docs/design/data/machine-code-variant-witness.py tools/machine_code.py

This exercises the actual library comparison with only extraction/translation
stubbed. It documents the current defect, not the desired regression result.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("machine_code", sys.argv[1])
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)

    def unit(name, registers):
        path = root / name
        path.write_text(f".entry K // registers={registers}\n")
        return path

    unchanged = unit("unchanged", 128)
    old = unit("old", 32)
    new = unit("new", 64)
    current = {"same-content": unchanged, "new-content": new}
    previous = {"same-content": unchanged, "old-content": old}

    def translated(path):
        return {"K": {"registers": int(path.read_text().split("registers=")[1])}}

    def compare(prior):
        with (
            patch.object(mc, "texts", side_effect=[current, prior], create=True),
            patch.object(mc, "translated", side_effect=translated, create=True),
            patch.object(mc, "readable", side_effect=str, create=True),
        ):
            return mc.libraries(root / "new.so", root / "old.so", 1, root)

    # Same logical old library, different enumeration order. The changed
    # variant grows from 32 to 64 registers. The unchanged variant uses 128.
    a = compare(previous)
    b = compare(dict(reversed(list(previous.items()))))
    print(f"fault counts with identical variants in different orders: {a}, {b}")
    assert (a, b) == (0, 1), (a, b)
