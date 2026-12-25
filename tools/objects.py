"""Compiled units kept from one build to the next, in the folder MRLANG_OBJECTS.

The line kernels are some 700 units, a quarter of an hour on four cores, of which
a change often leaves all but a few as they were.  Without the variable every unit
is compiled.  Nothing here is ever deleted: the folder is the caller's.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess


def compiled(run: list[str], unit: pathlib.Path, obj: pathlib.Path, given=None) -> None:
    """``run -c unit -o obj``, or a copy of what that gave before.

    What a unit is made of is what the preprocessor makes of it.  nvcc
    preprocesses once for the host and once for every card: there it is the
    unit and all of the headers ``given``."""
    folder = os.environ.get("MRLANG_OBJECTS")
    kept = None
    if folder:
        key = hashlib.sha256("\0".join(run).encode())
        version = subprocess.run([run[0], "--version"], check=True, capture_output=True)
        key.update(version.stdout)
        if given is None:
            text = [*run, "-E", "-P", str(unit)]
            key.update(subprocess.run(text, check=True, capture_output=True).stdout)
        else:
            for file in (unit, *sorted(given)):
                key.update(file.read_bytes())
        kept = pathlib.Path(folder) / f"{key.hexdigest()}.o"
        if kept.is_file():
            shutil.copy(kept, obj)
            return
    subprocess.run([*run, "-c", str(unit), "-o", str(obj)], check=True)
    if kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(f".{os.getpid()}.{obj.stem}")
        shutil.copy(obj, part)
        os.replace(part, kept)
