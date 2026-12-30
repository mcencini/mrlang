"""Which library files the processes of a campaign ran with: that both processes of each
row had mapped the files whose SHA-256 the run took before its first row and behind its
last.  Whatever is missing, doubled or does not agree is a fault, never passed over.

    python provenance.py RAW.jsonl[.xz] ...     exit 1 where there is a fault
    python provenance.py --self-test RAW.jsonl  the same rows, then spoilt on purpose

It reads the runner's records only.  That a build is what its commit makes, and that its
folder was not written to in between, is for the freeze record to say."""

import copy
import json
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from table import read  # noqa: E402

OFF_GRID = range(50, 56)  # the core's cases that need gridding
NUFFT = "nufft_cuda.so"
PLACE = {"device": str, "inode": int, "bytes": int, "mtime_ns": int}


def sidecar(raw: str) -> dict | None:
    f = Path(raw.removesuffix(".xz") + ".run.json")
    return json.loads(f.read_text()) if f.exists() else None


def is_place(v) -> bool:
    return isinstance(v, dict) and all(type(v.get(k)) is t and v[k] for k, t in PLACE.items())


def of_run(told) -> list[str]:
    """The faults of what the run says of its files."""
    if not isinstance(told, dict) or not told:
        return ["no record of the run"]
    names = "sha256", "sha256_after", "stamp", "place"
    sets = {n: told.get(f"libraries_{n}") for n in names}
    out = [f"libraries_{n} is missing or empty" for n, v in sets.items() if not v]
    if out or not all(isinstance(v, dict) for v in sets.values()):
        return out or ["the lists of libraries are no lists by name"]
    first, after, stamps, places = sets.values()
    if not first.keys() == after.keys() == stamps.keys() == places.keys():
        return ["the lists of libraries name different files"]
    for n in first:
        if not all(re.fullmatch("[0-9a-f]{64}", str(v[n])) for v in (first, after)):
            out.append(f"{n}: no SHA-256")
        elif first[n] != after[n]:
            out.append(f"{n}: another file behind the run")
        if not is_place(places[n]):
            out.append(f"{n}: its place is not whole")
        elif stamps[n] != [places[n]["bytes"], places[n]["mtime_ns"]]:
            out.append(f"{n}: stamp and place differ")
    if len({(p.get("device"), p.get("inode")) for p in places.values()}) != len(places):
        out.append("two names of one file")
    return out


def of_process(r, places: dict, needed: tuple) -> list[str]:
    """The faults of what one process says that it had mapped."""
    loaded, mapped = (r.get(f"libraries_{n}") for n in ("loaded", "mapped"))
    if not isinstance(loaded, dict) or not isinstance(mapped, dict) or not loaded or not mapped:
        return ["nothing recorded"]
    out = []
    if loaded.keys() != mapped.keys():
        out.append("loaded and mapped name different files")
    out += [f"{n} not {w}" for n in needed for w, v in
            (("loaded", loaded), ("mapped", mapped)) if n not in v]  # fmt: skip
    for n, at in mapped.items():
        if n not in places:
            out.append(f"{n} is none of the files that were hashed")
        elif not is_place(at) or {k: at[k] for k in PLACE} != places[n]:
            out.append(f"{n} is not the file that was hashed")
        elif at.get("is_the_file") is not True or "also" in at:
            out.append(f"{n} was exchanged, or mapped from two files")
        elif loaded.get(n) != [at["bytes"], at["mtime_ns"]]:
            out.append(f"{n}: loaded and mapped differ")
    return out


def faults(told, rows) -> list[str]:
    out = [f"run: {v}" for v in of_run(told)]
    places = (told or {}).get("libraries_place") or {}
    seen = 0
    for row in rows:
        seen += 1
        name = f"{row.get('block')} {row.get('id')}"
        off = row.get("suite") == "core" and int(row["id"][-2:]) in OFF_GRID
        needed = (NUFFT,) if off and row.get("device") != "cpu" else ()
        for which, r in (("first", row), ("watched", row.get("watched") or {})):
            out += [f"{name}, {which} process: {v}" for v in of_process(r, places, needed)]
    return out if seen else [*out, "no rows"]


def self_test(told: dict, rows: list[dict]) -> bool:
    """Each way of spoiling a clean record has to be noticed."""
    off = next(r for r in rows if NUFFT in r["libraries_mapped"])
    some = next(iter(off["watched"]["libraries_mapped"]))

    def spoilt(change) -> list[str]:
        t, r = copy.deepcopy(told), copy.deepcopy(off)
        got = change(t, r)
        return faults(t if got is None else got[0], [r])

    def exchanged(t, r):
        t["libraries_sha256_after"][some] = "0" * 64

    def emptied(t, r):
        t["libraries_sha256"], t["libraries_sha256_after"] = {}, {}

    cases = {
        "no record of the run": lambda t, r: (None,),
        "no stamps": lambda t, r: t.pop("libraries_stamp") and None,
        "no places, no map of the replay": lambda t, r: (
            t.pop("libraries_place") and r["watched"].pop("libraries_mapped") and None
        ),
        "gridding loaded, not mapped": lambda t, r: (
            r["watched"]["libraries_mapped"].pop(NUFFT) and None
        ),
        "gridding in neither": lambda t, r: (
            r["libraries_mapped"].pop(NUFFT) and r["libraries_loaded"].pop(NUFFT) and None
        ),
        "no hashes at all": emptied,
        "another file behind the run": exchanged,
        "one name less behind the run": lambda t, r: (
            t["libraries_sha256_after"].pop(some) and None
        ),
        "another inode": lambda t, r: r["libraries_mapped"][some].update(inode=1),
        "exchanged while mapped": lambda t, r: (
            r["libraries_mapped"][some].update(is_the_file=False)
        ),
        "mapped from two files": lambda t, r: r["libraries_mapped"][some].update(also={}),
        "no replay": lambda t, r: r.pop("watched") and None,
    }
    good = not faults(told, rows)
    print(f"{good}  the rows as they are: no fault")
    for name, change in cases.items():
        found = spoilt(change)
        good &= bool(found)
        print(f"{bool(found)}  {name}: {found[0] if found else 'NOT NOTICED'}")
    return good


def main() -> None:
    names = [a for a in sys.argv[1:] if a != "--self-test"]
    if not names:
        sys.exit("no rows given")
    if len(names) < len(sys.argv) - 1:
        sys.exit(not self_test(sidecar(names[0]), list(read(names[:1]))))
    found = [f"{Path(n).name}: {v}" for n in names for v in faults(sidecar(n), read([n]))]
    print("\n".join(found) or "every row ran with the files that were hashed")
    sys.exit(bool(found))


if __name__ == "__main__":
    main()
