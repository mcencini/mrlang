"""Libraries that the repository and the wheels keep packed, as ``<library>.xz``: over
the 100 MB a file of GitHub and PyPI (tools/pack_library.py).

Which packed file a library belongs to is written beside it, in ``<library>.from``:
times say nothing, as a copied folder gives an old library a new one.  Without
PyTorch, for the tools too.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import lzma
import os
import pathlib
import shutil
import warnings

_CHUNK = 1 << 20
_FOUND: dict[tuple, pathlib.Path] = {}


def _hash(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(_CHUNK):
            h.update(block)
    return h.hexdigest()


def _beside(path: pathlib.Path, end: str) -> pathlib.Path:
    return path.with_name(path.name + end)


def _replaced(path: pathlib.Path, write) -> None:
    """``path`` written whole or not at all: other processes may read or have loaded
    what is there."""
    part = _beside(path, f".{os.getpid()}.tmp")
    try:
        write(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def belongs(library: pathlib.Path) -> None:
    """Write that ``library`` goes with the packed file beside it now: after building
    or packing it.  It is then used until another packed file comes."""
    packed = _beside(library, ".xz")
    if packed.is_file():
        _note(library, _hash(packed), _hash(library))


def _note(library: pathlib.Path, packed: str, own: str) -> None:
    now = library.stat()
    said = {
        "packed": packed,
        "library": own,
        "size": now.st_size,
        "time": now.st_mtime_ns,
    }
    text = json.dumps(said)
    _replaced(_beside(library, ".from"), lambda part: part.write_text(text))


def content(library: pathlib.Path) -> str:
    """The hash of a library's bytes; the largest are unpacked, and theirs is written
    down beside them."""
    try:
        said, now = json.loads(_beside(library, ".from").read_text()), library.stat()
        if (now.st_size, now.st_mtime_ns) == (said["size"], said["time"]):
            return said["library"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return _hash(library)


def _state(library: pathlib.Path, packed: str) -> str:
    """Either "fits"; or "old", it came with another packed file; or "unknown", nobody
    wrote where it is from, or it was changed since."""
    try:
        said = json.loads(_beside(library, ".from").read_text())
        now = library.stat()
        if (now.st_size, now.st_mtime_ns) != (said["size"], said["time"]):
            if now.st_size != said["size"] or _hash(library) != said["library"]:
                return "unknown"
            with contextlib.suppress(OSError):  # a copy: not hashed the next time
                _note(library, said["packed"], said["library"])
        return "fits" if said["packed"] == packed else "old"
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"


def _unpack(packed: pathlib.Path, library: pathlib.Path, of: str) -> None:
    state = _state(library, of) if library.is_file() else "old"

    def write(part):
        with lzma.open(packed) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target, _CHUNK)
        if state == "unknown" and _hash(part) != _hash(library):
            aside = _beside(library, ".unknown")
            os.replace(library, aside)
            warnings.warn(
                f"{library} was not made from {packed.name} beside it and is not used: "
                f"it is now {aside.name}. For a library of your own, put it back "
                "and run tools/pack_library.py on it, or name its folder in "
                "MRLANG_KERNELS.",
                RuntimeWarning,
                stacklevel=2,
            )

    _replaced(library, write)
    _note(library, of, _hash(library))


def unpacked(library: pathlib.Path) -> pathlib.Path:
    """``library``, made from the packed file beside it unless it was already.  Where
    the folder cannot be written, a copy in the user's cache folder.  Where neither
    can, a path that is no file, and a warning: never a library of another version."""
    packed = _beside(library, ".xz")
    try:
        at = packed.stat()
    except OSError:
        return library
    key = library, at.st_mtime_ns, at.st_size, _time(library)
    if key in _FOUND and _FOUND[key].is_file():
        return _FOUND[key]
    of = _hash(packed)
    root = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    failed = []
    for place in (library, root / "mrlang" / of[:16] / library.name):
        if not (place.is_file() and _state(place, of) == "fits"):
            try:
                place.parent.mkdir(parents=True, exist_ok=True)
                _unpack(packed, place, of)
            except (OSError, lzma.LZMAError, EOFError) as error:
                failed.append(f"{place.parent}: {error}")
                continue
        _FOUND[library, at.st_mtime_ns, at.st_size, _time(library)] = place
        return place
    warnings.warn(
        f"{packed} could not be unpacked, so its kernels are not used and slower ones "
        f"take their place ({'; '.join(failed)})",
        RuntimeWarning,
        stacklevel=2,
    )
    return place


def _time(path: pathlib.Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None
