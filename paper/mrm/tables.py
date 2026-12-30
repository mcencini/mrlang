"""Tables S1, S2 and S4 as CSV, from the records of the runs and the design notes.

    python paper/mrm/tables.py RESULTS OUT

``RESULTS`` holds a folder for each producer.  S3 (the APULEIO protocol) needs that
scan's own metadata and is not made here.  S4's rules and theorems are read from
``docs/design/formal-verification.md``; every theorem named there must exist in
``verification/``, or nothing is written.
"""

import argparse
import csv
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
NOTE = ROOT / "docs/design/formal-verification.md"


def read(path) -> dict:
    return json.loads(path.read_text())


def theorems() -> set[str]:
    found = set()
    for path in (ROOT / "verification/MriVerification").glob("*.lean"):
        text = path.read_text()
        found |= set(re.findall(r"^\s*(?:theorem|lemma)\s+([\w.']+)", text, re.M))
    return found


def verification() -> list[list[str]]:
    """The rows of every table of the note that has a column of theorems."""
    known, rows, head, part = theorems(), [], None, ""
    for line in NOTE.read_text().splitlines():
        if line.startswith("#"):
            part = line.lstrip("# ").strip()
        if not line.startswith("|"):
            head = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if head is None:
            head = cells
            continue
        if "Theorem" not in head or set(line) <= set("|- "):
            continue
        row = dict(zip(head, cells, strict=False))
        names = re.findall(r"`([a-z][\w']*)`", row["Theorem"])
        if missing := [n for n in names if n not in known]:
            raise ValueError(f"{cells[0]}: not in verification/: {missing}")
        plain = {k: v.replace("`", "") for k, v in row.items()}
        proved = "proved" if names else "by definition"
        tested = plain.get("Random products", "see the note")
        needs = plain.get("Needs", "")
        rows.append([part, plain[head[0]], plain["Theorem"], proved, needs, tested])
    return rows


def datasets(results) -> list[list[str]]:
    deli = read(results / "delics/manifest.json")
    case = read(results / "classical/classical.json")["case"]
    n, spokes = case["n"], case["spokes"] * case["frames"]
    simulated = "simulated; known object"
    return [
        [
            "Deli-CS case000 (Zenodo 7734431, 7703200)",
            "development",
            "3-D spiral-projection MRF, 500 frames, 2 and 6 min",
            "256^3, 1 mm",
            "whitened, 10 virtual coils after ROVir",
            f"6-min scan by the same method; mask: {deli['mask']['made by']}",
            "6C, S8",
        ],
        [
            "Radial subspace",
            "development",
            f"3-D radial, {spokes} spokes over {case['frames']} frames",
            f"{n}^3",
            f"{case['coils']} coils",
            simulated + "; exact iterate in double precision",
            "3A, 3B, 3D",
        ],
        [
            "Ellipse, multi-echo",
            "development",
            "2-D Cartesian, white noise",
            "128^2",
            "8 coils",
            simulated + "; 1,000 repeated reconstructions",
            "7A to 7C, S10",
        ],
        [
            "Five encodings",
            "development",
            "Cartesian and radial, subspace, off-resonance",
            "see ablation.py",
            "8 coils",
            "operator in double precision",
            "2B, 2D, S5",
        ],
        [
            "Five linear problems",
            "development",
            "Cartesian and radial, regularized",
            "256^2",
            "see solvers.py",
            "normal residual",
            "4B, 4C, S6",
        ],
    ]


def conditions(results) -> list[list[str]]:
    said = read(results / "classical/classical.json")
    case, rows = said["case"], []
    versions = {"BART": said["bart"], "mrlang": said["revision"][:8]}
    problem = f"radial subspace, {case['n']}^3, l2 penalty, {case['iters']} CG steps"
    for name, r in said["rows"].items():
        tool = name.split(",")[0]
        measured = [f"{r[k]:.3g}" for k in ("set-up s", "total s")]
        measured += [f"{r['peak MiB']:.0f}", f"{r['to the exact iterate']:.1e}"]
        how = f"best of {len(r['full'])} processes, {case['threads']} threads"
        rows.append([problem, name, versions.get(tool, "0.0.63"), how, *measured])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "S1": (
            "dataset,assignment,acquisition,matrix,coils,reference,panels",
            datasets(args.results),
        ),
        "S2": (
            "problem,program,version,timing,setup_s,total_s,peak_mib,relative_l2",
            conditions(args.results),
        ),
        "S4": (
            "part,rule_or_statement,theorem,status,needs,random_products",
            verification(),
        ),
    }
    for name, (head, rows) in tables.items():
        with open(args.out / f"table{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows([head.split(","), *rows])
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
