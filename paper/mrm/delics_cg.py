"""Panel 3D, one CG solve of the Deli-CS scan in four programs, from the file that
``delics_against.py`` wrote.

    python paper/mrm/delics_cg.py cuda-cg.json OUT.json --revision SHA --size 128"""

import argparse
import json
import pathlib

SHOWN = {
    "MRLang": "MRLang",
    "MRLang, kernels": "MRLang, coil kernels",
    "bartorch": "bartorch",
    "BART, -U": "BART, low memory (-U)",
    "BART": "BART",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--machine", default="NVIDIA A40")
    args = parser.parse_args()
    rows = json.loads(args.source.read_text())["rows"]

    for name in rows:
        r = rows[name]
        print(
            f"{name}: {r['total s']:.1f} s, set-up {r['set-up s']:.1f} s, a step "
            f"{r['iteration s']:.3f} s, card {r['card MiB']:.0f} MiB, "
            f"host {r['peak MiB']:.0f} MiB"
        )
    panel = {
        "kind": "xy",
        "provenance": {
            "dataset": f"Deli-CS case000, {args.size}³, CG, 30 steps",
            "revision": args.revision,
            "configuration": f"{args.machine}; best of three processes",
            "source": "paper/mrm/delics_cg.py on delics_against.py",
            "scope": "development",
        },
        "xLabel": "Set-up and 30 steps (s)",
        "yLabel": "Peak of the card (GiB)",
        "yScale": "log",
        "connect": False,
        "series": [
            {
                "label": label,
                "points": [
                    {
                        "x": rows[name]["total s"],
                        "y": rows[name]["card MiB"] / 1024,
                        "status": "ok",
                    }
                ],
            }
            for name, label in SHOWN.items()
        ],
    }
    text = json.dumps({"schemaVersion": 1, "panels": {"3D": panel}}, indent=1)
    args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
