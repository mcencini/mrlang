"""What was measured on this machine, kept for the next run.

The idea and the word are FFTW's (``kernel/planner.c``, ``api/import-wisdom-*``):
the planner stores which of its solvers won for a problem, under a hash of the
problem, and a program can write that to a file and read it back.  Three things
differ here:

- it is automatic: read at the first choice, and written to the user's cache
  folder when something new was measured.  FFTW leaves both to the program,
  and most programs do neither;
- an entry says what it is worth and where it holds: the times, the memory, the
  card and its driver, the version of the kernels.  An entry of another
  machine or version is never found, as these are part of its key;
- several processes write one file (``mr.distribute``): each adds what it has
  to what the file has by then, under a lock, and swaps the file in one step,
  so that a reader sees the old one or the new one and never half of one.

``MRLANG_WISDOM=0`` turns measuring, reading and writing off (the formula of
``_choices.py`` decides alone); any other value is the path of the file.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import threading
import time

FORMAT = 1
_SHIPPED = pathlib.Path(__file__).with_name("wisdom.json")
_LOCK = threading.RLock()
#: ``{"machines": {name: numbers}, "winners": {key: entry}}``; None: not read.
_KNOWN: dict | None = None
_ON: bool | None = None
#: What each file still lacks (``_settle``).
_OWED: dict[pathlib.Path, dict] = {}


def _empty() -> dict:
    return {"format": FORMAT, "machines": {}, "winners": {}}


def on() -> bool:
    if _ON is not None:
        return _ON
    return os.environ.get("MRLANG_WISDOM", "").lower() not in ("0", "off", "no")


def use(on: bool | None) -> None:
    """Turn wisdom on or off for this process; None: as the environment says."""
    global _ON
    _ON = on


def path() -> pathlib.Path:
    """The file wisdom is kept in: the user's own cache folder."""
    given = os.environ.get("MRLANG_WISDOM", "")
    if given and given.lower() not in ("0", "off", "no", "1", "on", "yes"):
        return pathlib.Path(given).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or "~/AppData/Local"
    elif sys.platform == "darwin":
        base = "~/Library/Caches"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return pathlib.Path(base).expanduser() / "mrlang" / "wisdom.json"


def _read(file: pathlib.Path) -> dict:
    """What a file holds; nothing where it is missing, damaged or of another
    format: wisdom is never worth an error."""
    try:
        found = json.loads(file.read_text(encoding="utf-8"))
        if found.get("format") != FORMAT:
            return _empty()
        kept = _empty()
        for part in ("machines", "winners"):
            kept[part] = {
                k: v for k, v in found.get(part, {}).items() if isinstance(v, dict)
            }
        return kept
    except (OSError, ValueError, AttributeError):
        return _empty()


def _merged(into: dict, more: dict) -> dict:
    """The newer of two entries for the same thing stays."""
    for part in ("machines", "winners"):
        for key, entry in more[part].items():
            old = into[part].get(key)
            if old is None or entry.get("when", 0) >= old.get("when", 0):
                into[part][key] = entry
    return into


def _known() -> dict:
    global _KNOWN
    with _LOCK:
        if _KNOWN is None:
            _KNOWN = _merged(_read(_SHIPPED), _read(path()))
        return _KNOWN


@contextlib.contextmanager
def _alone(file: pathlib.Path, patience: float = 2.0):
    """The only writer of ``file``, in any process.  A lock left behind by one
    that died is taken over after ten seconds.  Yields whether it was got."""
    lock = file.with_name(file.name + ".lock")
    until, got = time.monotonic() + patience, False
    while not got:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            got = True
        except (FileExistsError, PermissionError):
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > 10:
                    lock.unlink()
                    continue
            if time.monotonic() > until:
                break
            time.sleep(0.01)
    try:
        yield got
    finally:
        if got:
            with contextlib.suppress(OSError):
                lock.unlink()


def _write(file: pathlib.Path, more: dict) -> bool:
    """Add ``more`` to ``file``."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with _alone(file) as got:
        if not got:
            return False
        whole = json.dumps(_merged(_read(file), more), indent=1, sort_keys=True)
        fd, name = tempfile.mkstemp(dir=file.parent, prefix=file.name, suffix=".new")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(whole)
            os.replace(name, file)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(name)
            raise
    return True


def key(*parts) -> str:
    """The name of a case: a hash of everything it depends on (FFTW: ``md5hash``
    of the problem and the planner's flags)."""
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:24]


def get(part: str, name: str) -> dict | None:
    return _known()[part].get(name) if on() else None


def put(part: str, name: str, entry: dict) -> None:
    """Remember an entry, and write it down.  A folder that cannot be written
    to costs nothing but the measurement next time."""
    if not on():
        return
    entry = {**entry, "when": int(time.time())}
    with _LOCK:
        _known()[part][name] = entry
        _OWED.setdefault(path(), _empty())[part][name] = entry
        _settle()


def _settle() -> None:
    """Writes down what is not in its file yet.  Where other processes hold a file for
    too long, that waits for the next entry or the end of this process."""
    with _LOCK:
        for file, more in list(_OWED.items()):
            with contextlib.suppress(OSError):
                if not _write(file, more):
                    continue
            del _OWED[file]


atexit.register(_settle)


# --- by hand ----------------------------------------------------------------


def save(file: str | os.PathLike) -> pathlib.Path:
    """Write all that is known here to ``file``, to be loaded on another
    machine with the same card, or kept with a project."""
    file = pathlib.Path(file).expanduser()
    if not _write(file, _known()):
        raise TimeoutError(f"another process holds {file}")
    return file


def load(file: str | os.PathLike, keep: bool = True) -> int:
    """Read wisdom from ``file`` and return the number of new entries.
    ``keep``: also add it to the user's own file."""
    file = pathlib.Path(file).expanduser()
    if not file.is_file():
        raise FileNotFoundError(file)
    more = _read(file)
    with _LOCK:
        known = _known()
        new = sum(k not in known[p] for p in ("machines", "winners") for k in more[p])
        _merged(known, more)
        if keep and on():
            with contextlib.suppress(OSError):
                _write(path(), more)
    return new


def forget() -> None:
    """Drop what was measured on this machine, the file included.  What came
    with mrlang stays."""
    global _KNOWN
    with _LOCK:
        with contextlib.suppress(OSError):
            path().unlink()
        _OWED.pop(path(), None)
        _KNOWN = None


def table() -> str:
    """The winners, one a line."""
    rows = []
    for entry in _known()["winners"].values():
        times = ", ".join(f"{n} {ms:.2f} ms" for n, ms in entry.get("ms", {}).items())
        rows.append(f"{entry.get('what', '?')}: {entry.get('pick')}  ({times})")
    return "\n".join(rows) or "nothing measured yet"
