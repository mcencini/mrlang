"""BART's nonlinear fits as the renderer's panel 3B, from what ``card.sh moba`` wrote.

    python paper/mrm/moba.py RESULTS/moba --revision SHA --machine "NVIDIA A40"

Times are those of a fit as each program states them, of two processes each, for
mrlang the first fit of a process.  Starting Python and reading files are not in them;
the table has the repeated fit too, and the whole card's peak."""

import argparse
import json
import pathlib
import re
import statistics

FITS = {
    "t1": "T1, brain",
    "echoes": "R2*, fat",
    "flash": "T1, Bloch",
    "inversion_echoes": "T1, R2*, fat",
}


def read(path) -> dict:
    text, out = path.read_text(), {}
    for who in ("BART", "mrlang"):
        rows = [r for r in text.splitlines() if re.match(rf"{who}, .*cuda.*card's", r)]
        found = [(r, float(re.search(r"cuda[^:]*: ([\d.]+) s", r)[1])) for r in rows]
        again = [s for r, s in found if "second run" in r]
        out[who] = {
            "fit": [s for r, s in found if "second run" not in r],
            "repeated": again,
            "card MiB": max(int(re.search(r"card's peak (\d+)", r)[1]) for r in rows),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir", type=pathlib.Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--machine", default="card")
    args = parser.parse_args()
    bars = []
    print("| Fit | BART | MRLang | repeated | BART, card | MRLang, card |")
    print("|---" * 6 + "|")
    for name, title in FITS.items():
        said = read(args.dir / f"{name}.txt")
        for who, shown in (("BART", "BART"), ("mrlang", "MRLang")):
            s = said[who]["fit"]
            bar = {"label": f"{title}, {shown}", "status": "ok"}
            bar["family"] = "MRLang" if who == "mrlang" else "reference"
            bars.append(bar | {"value": statistics.mean(s), "lo": min(s), "hi": max(s)})
        both = [" and ".join(f"{s:.1f}" for s in v["fit"]) for v in said.values()]
        again = " and ".join(f"{s:.1f}" for s in said["mrlang"]["repeated"]) or "-"
        most = [f"{v['card MiB']} MiB" for v in said.values()]
        print("|", " | ".join([title, *both, again, *most]), "|")
    panel = {
        "kind": "bars",
        "provenance": {
            "dataset": "Fits of BART (moba), 1 of 4 measured",
            "revision": args.revision,
            "configuration": f"{args.machine}; one slice each; BART 1.0.00",
            "source": "paper/mrm/moba.py on card.sh moba",
            "scope": "development",
        },
        "metrics": [{"label": "One fit (two runs)", "unit": "s", "values": bars}],
    }
    text = json.dumps({"schemaVersion": 1, "panels": {"3B": panel}}, indent=1)
    (args.dir / "moba-panels.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
