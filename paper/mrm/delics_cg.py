"""Panels 3A and 3D, one CG solve of the Deli-CS scan in several programs, from the
files that ``delics_against.py`` wrote.

    python paper/mrm/delics_cg.py cuda-cg.json OUT.json --revision SHA --size 128 \
        [--slices cuda-cg.slices.npz]

The slices are one coronal cut of the second coefficient, and what differs in it from
MRLang's at a fiftieth of the scale."""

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


def tiles(file, folder) -> list[dict]:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    given = np.load(file)
    cut = {k: np.rot90(given[f"{k} 1"][1]) for k in ("MRLang", "BART", "bartorch")}
    first, out = cut["MRLang"], []
    top = float(f"{np.percentile(abs(first), 99.8):.2g}")
    pictures = [(k, abs(cut[k]), 1) for k in ("MRLang", "BART")]
    pictures += [
        (f"{k}, difference", abs(cut[k] - first), 50) for k in ("BART", "bartorch")
    ]
    for i, (label, v, less) in enumerate(pictures):
        name = f"cg_{i}.png"
        fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
        seen = ax.imshow(v, cmap="gray", vmin=0, vmax=top / less)
        ax.set_axis_off()
        fig.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label="a.u.")
        fig.savefig(folder / name, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        tile = {"path": name, "label": label, "group": str(less), "unit": "a.u."}
        tile |= {"vmin": 0, "vmax": top / less, "cmap": "gray", "status": "ok"}
        out.append(tile)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--machine", default="NVIDIA A40")
    parser.add_argument("--slices", type=pathlib.Path)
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
    panels = {"3D": panel}
    if args.slices:
        images = {"kind": "images", "provenance": panel["provenance"]}
        panels["3A"] = images | {"tiles": tiles(args.slices, args.out.parent)}
    text = json.dumps({"schemaVersion": 1, "panels": panels}, indent=1)
    args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
