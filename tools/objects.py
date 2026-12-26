"""Compiled units kept from one build to the next, in the folder MRLANG_OBJECTS.

The line kernels are some 700 units, a quarter of an hour on four cores, of which
a change often leaves all but a few as they were.  Without the variable every unit
is compiled.  Nothing here is ever deleted: the folder is the caller's.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess

ROOT = str(pathlib.Path(__file__).resolve().parent.parent)


def read_by(unit: pathlib.Path, folder: pathlib.Path) -> list[pathlib.Path]:
    """``unit`` and every file of ours that it includes, in turn, whatever the
    conditions around an ``#include`` say.  ``folder``: where they lie beside the
    folder of who includes them."""
    found, left = [], [unit]
    while left:
        file = left.pop()
        found.append(file)
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', file.read_text(), re.M):
            for place in (file.parent, folder):
                there = (place / name).resolve()
                if there.is_file() and there not in found and there not in left:
                    left.append(there)
                    break
    return [unit, *sorted(found[1:])]


def compiled(run: list[str], unit: pathlib.Path, obj: pathlib.Path, given=None) -> None:
    """``run -c unit -o obj``, or a copy of what that gave before.

    What a unit is made of is what the preprocessor makes of it.  nvcc
    preprocesses once for the host and once for every card: there it is the
    unit and the headers it reads, from the folder ``given`` on."""
    folder = os.environ.get("MRLANG_OBJECTS")
    kept = None
    if folder:
        key = hashlib.sha256("\0".join(run).replace(ROOT, "").encode())
        version = subprocess.run([run[0], "--version"], check=True, capture_output=True)
        key.update(version.stdout)
        if given is None:
            text = [*run, "-E", "-P", str(unit)]
            key.update(subprocess.run(text, check=True, capture_output=True).stdout)
        else:
            for file in read_by(unit, given):
                key.update(file.read_bytes())
        kept = pathlib.Path(folder) / f"{key.hexdigest()}.o"
        if kept.is_file():
            os.utime(kept)  # so that who clears the folder sees what is in use
            shutil.copy(kept, obj)
            return
    subprocess.run([*run, "-c", str(unit), "-o", str(obj)], check=True)
    if kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(f".{os.getpid()}.{obj.stem}")
        shutil.copy(obj, part)
        os.replace(part, kept)
