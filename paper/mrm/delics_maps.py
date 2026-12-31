"""T1 and T2 of a public Deli-CS case, matched by ``mr.Dictionary`` in every voxel.

    python paper/mrm/delics_maps.py CASE SHARED OUT --brain OUT/brain.npz \
        --upstream SHA --revision SHA \
        [--recon "MRLang, 2 min=WORK/recon.npy"] \
        [--matched "MRLang, 2 min=WORK/recon.maps.npz=WORK/recon.json"]

``CASE`` is ``data/testing/case000`` of Zenodo 7734431, ``SHARED`` its ``data/shared``.
Matched are the published reconstructions of 6 and of 2 minutes and those given with
``--recon`` (five coefficients in the first axis, on the same grid).
``--matched`` takes maps that ``delics_recon.py`` matched itself, with the file that
tells what the matching took.

Two things are checked before anything is drawn, and written into the manifest: the maps
of the published volumes against the T1 and T2 that the authors published beside them,
and all volumes against the 6 minutes within the whole brain and three classes of
tissue.  The brain is ``--brain`` (``delics_brain.py``): the authors' own mask leaves
out much of the cortex, and their classes with it.  The classes are ranges of T1 of the
6 minutes, whose two limits separate the authors' classes best.  The 6 minutes are a
longer scan by the same method, not truth."""

import argparse
import csv
import hashlib
import json
import pathlib

import numpy as np

T1_MS, T2_MS = (0, 3000), (0, 200)  # shown, fixed before the maps were looked at
AXIS, SLICE = 2, 150  # axial, through the ventricles
RANK = 5
LEAST_T1 = 400  # ms


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def matched(x: np.ndarray, atoms, values) -> np.ndarray:
    """``(2, x, y, z)`` in ms from ``(x, y, z, coefficients)``."""
    import torch

    import mrlang as mr

    D = mr.Dictionary(torch.from_numpy(atoms), torch.from_numpy(values))
    return D.match(torch.from_numpy(x), axis=-1).values.numpy()


def tissues(case, brain) -> tuple[np.ndarray, dict, list]:
    """Classes by T1 in the whole brain, with the limits of the authors' own classes."""
    import nibabel as nib

    theirs = np.asarray(nib.load(case / "T1_ref_6min_msk_seg.nii.gz").dataobj)
    t1 = np.load(case / "T1_ref_6min.npy")
    order = sorted((1, 2, 3), key=lambda k: np.median(t1[theirs == k]))
    limits = [LEAST_T1]
    for low, high in zip(order, order[1:], strict=False):
        v, w = np.sort(t1[theirs == low]), np.sort(t1[theirs == high])
        at = np.arange(600, 2400, 10)
        wrong = len(v) - np.searchsorted(v, at) + np.searchsorted(w, at)
        limits.append(int(at[np.argmin(wrong)]))
    # 0: outside, or shorter than any tissue of the brain.
    seg = np.digitize(t1, limits) * brain
    return seg, {"White matter": 1, "Gray matter": 2, "CSF": 3}, limits


def shown(v: np.ndarray) -> np.ndarray:
    """The axial slice with the eyes up."""
    return np.rot90(np.take(v, SLICE, AXIS), 1)


def short(label) -> str:
    return label.replace("Deli-CS reference", "Deli-CS")


def around(brain) -> tuple[slice, slice]:
    at = [np.where(shown(brain).any(1 - a))[0][[0, -1]] for a in (0, 1)]
    return tuple(slice(max(lo - 12, 0), hi + 13) for lo, hi in at)


def main() -> None:
    from delics_preview import coefficient_transform, dictionary
    from delics_recon import Steps

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case", type=pathlib.Path)
    ap.add_argument("shared", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--upstream", required=True, help="commit of SetsompopLab/deli-cs")
    ap.add_argument("--revision", required=True, help="commit of mrlang")
    ap.add_argument("--brain", type=pathlib.Path, required=True)
    ap.add_argument("--recon", action="append", default=[], metavar="LABEL=FILE")
    ap.add_argument("--matched", action="append", default=[], metavar="LABEL=NPZ=JSON")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    phi, table = args.shared / "phi.mat", args.shared / "dictionary.mat"
    atoms, t1, t2 = dictionary(phi, table, RANK)
    atoms, values = atoms.T.copy(), np.stack([t1, t2], 1).astype(np.float32)
    given = np.load(args.brain)
    brain, mask = given["brain"], json.loads(str(given["said"]))
    seg, classes, limits = tissues(args.case, brain)

    volumes = {
        "Deli-CS reference, 6 min": args.case / "ref_6min.npy",
        "Deli-CS reference, 2 min": args.case / "ref_2min.npy",
    }
    volumes |= {k: pathlib.Path(v) for k, v in (r.split("=", 1) for r in args.recon)}
    maps, manifest, steps = {}, {"volumes": {}}, Steps()
    for label, path in volumes.items():
        x = np.load(path)
        published = label.startswith("Deli-CS")
        if not published:
            # To the coefficients the published volumes hold: T^H over them.
            x = np.moveaxis(x, 0, -1) @ coefficient_transform(RANK).conj()
            x = x.astype(np.complex64)
        if x.shape != (*seg.shape, RANK):
            raise ValueError(f"{path}: {x.shape} is not on the published grid")
        with steps(label):
            maps[label] = matched(x, atoms, values)
        said = {"file": path.name, "sha256": sha256(path), "matching": steps[label]}
        if published:
            for name, got in zip(("T1", "T2"), maps[label], strict=True):
                want = np.load(args.case / f"{name}_{path.stem}.npy")
                same = float((got[brain] == want[brain]).mean())
                far = np.linalg.norm((got - want)[brain]) / np.linalg.norm(want[brain])
                said[f"{name}_equal_to_published"] = same
                said[f"{name}_relative_l2_to_published"] = float(far)
                if far > 0.01:
                    raise ValueError(f"{label}: {name} is not the published map")
        manifest["volumes"][label] = said
        print(label, said, flush=True)
    for label, file, told in (m.split("=") for m in args.matched):
        maps[label] = np.load(file)["maps"].astype(np.float32)
        if maps[label].shape != (2, *seg.shape):
            raise ValueError(
                f"{file}: {maps[label].shape} is not on the published grid"
            )
        took = json.loads(pathlib.Path(told).read_text())["steps"]["matching"]
        said = {"file": pathlib.Path(file).name, "sha256": sha256(file)}
        manifest["volumes"][label] = said | {"matching": took}

    first = next(iter(maps))
    rows = []
    for label, got in maps.items():
        for i, name in enumerate(("T1", "T2")):
            for tissue, k in classes.items():
                v, w = got[i][seg == k], maps[first][i][seg == k]
                low, mid, high = np.percentile(v, [25, 50, 75])
                off = 100 * np.median((v - w) / w)
                size = 100 * np.median(
                    np.abs(v - w) / w
                )  # a few voxels of flow rule a norm
                row = [label, name, tissue, len(v), mid, low, high, off, size]
                rows.append([round(c, 3) if isinstance(c, float) else c for c in row])
    head = ["volume", "map", "tissue", "voxels", "median_ms", "q25_ms", "q75_ms"]
    head += ["median_difference_percent", "median_absolute_difference_percent"]
    with open(args.out / "tissues.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    np.savez_compressed(
        args.out / "slices.npz",
        brain=shown(brain),
        **{
            f"{n}|{k}": shown(v[i])
            for k, v in maps.items()
            for i, n in enumerate(("T1", "T2"))
        },
    )

    provenance = {
        "dataset": "Deli-CS case000, not APULEIO",
        "revision": args.revision,
        "configuration": f"axis {AXIS}, slice {SLICE}; rank {RANK}; mask: bart bet",
        "source": "Zenodo 7734431 case000 and shared; Deli-CS " + args.upstream[:12],
        "scope": "public-reference",
        "stand_in": True,
    }
    tiles = tile_files(maps, brain, args.out)
    images = {"kind": "images", "provenance": provenance, "tiles": tiles}
    count, last = len(maps), len(maps) - 1  # figure 6 has room for two volumes
    two = [t for i, t in enumerate(tiles) if i % count in (0, last)]
    panels = {
        "6C": images | {"tiles": two},
        "S8A": images,
        "S8B": agreement(maps, seg, classes, provenance),
    }
    text = json.dumps({"schemaVersion": 1, "panels": panels}, indent=1, allow_nan=False)
    (args.out / "panels.json").write_text(text + "\n")
    manifest |= {"provenance": provenance, "tissue_classes": classes}
    manifest |= {"mask": mask, "T1 limits of the classes (ms)": limits}
    manifest["inputs"] = {p.name: sha256(p) for p in (phi, table)}
    manifest["note"] = (
        "The 6 minutes are the authors' longer scan, not a quantitative truth. "
        "Not APULEIO data. mrlang reconstructed only the volumes given with "
        "--recon or --matched; the others were matched by it."
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    figure(maps, brain, args.out / "maps")


def agreement(maps, seg, classes, provenance) -> dict:
    """Medians over blocks of 8^3 of one tissue, 6 minutes against the others."""
    first, *others = maps
    side = 8
    series = []
    for label in others[:3]:
        points = []
        for k in (classes["White matter"], classes["Gray matter"]):
            cut = [s // side for s in seg.shape]
            blocks = (seg == k).reshape(cut[0], side, cut[1], side, cut[2], side)
            full = np.argwhere(blocks.sum((1, 3, 5)) > side**3 // 2)
            some = np.random.default_rng(0).permutation(len(full))[:120]
            for at in full[some]:
                box = tuple(slice(side * a, side * a + side) for a in at)
                inside = seg[box] == k
                x = float(np.median(maps[first][0][box][inside]))
                y = float(np.median(maps[label][0][box][inside]))
                points.append({"x": x, "y": y, "status": "ok"})
        series.append({"label": short(label), "points": points})
    return {
        "kind": "xy",
        "provenance": provenance,
        "xLabel": "T1, 6-min reference (ms)",
        "yLabel": "T1 (ms)",
        "connect": False,
        "series": series,
    }


def tile_files(maps, brain, out) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiles, box = [], around(brain)
    for i, (name, limits, cmap) in enumerate(
        (("T1", T1_MS, "viridis"), ("T2", T2_MS, "magma"))
    ):
        for n, (label, got) in enumerate(maps.items()):
            file = f"{name}_{n}.png"
            v = np.where(shown(brain), shown(got[i]), 0)[box]
            fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
            seen = ax.imshow(v, cmap=cmap, vmin=limits[0], vmax=limits[1])
            ax.set_axis_off()
            fig.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label="ms")
            fig.savefig(
                out / file, facecolor="white", bbox_inches="tight", pad_inches=0.03
            )
            plt.close(fig)
            tile = dict(path=file, label=f"{name}, {short(label)}")
            tile |= dict(group=name, unit="ms", vmin=limits[0], vmax=limits[1])
            tiles.append(tile | dict(cmap=cmap, status="ok"))
    return tiles


def figure(maps, brain, to) -> None:
    """Maps on top of each other, and what differs from the 6 minutes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    keep, box = shown(brain), around(brain)
    first, *others = maps
    columns = [(k, None) for k in maps] + [(k, first) for k in others]
    tall = (box[0].stop - box[0].start) / (box[1].stop - box[1].start)
    wide = 7.1 / (len(columns) + 0.45)
    fig, axes = plt.subplots(
        2, len(columns), figsize=(7.1, 2 * wide * tall + 0.45), layout="constrained"
    )
    grey = plt.get_cmap("RdBu_r").copy()
    for i, (name, limits, cmap) in enumerate(
        (("T1", T1_MS, "viridis"), ("T2", T2_MS, "magma"))
    ):
        for ax, (label, less) in zip(axes[i], columns, strict=True):
            v = shown(maps[label][i]).astype(float)
            if less is None:
                v = np.where(keep, v, 0)[box]
                seen = ax.imshow(v, cmap=cmap, vmin=limits[0], vmax=limits[1])
                main = seen
            else:
                w = shown(maps[less][i])
                v = np.where(keep, 100 * (v - w) / np.maximum(w, 1), 0)[box]
                seen = ax.imshow(v, cmap=grey, vmin=-30, vmax=30)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                title = (
                    label.replace(", ", "\n")
                    if less is None
                    else f"{label}\nminus 6 min"
                )
                ax.set_title(title.replace("Deli-CS reference", "Deli-CS"), fontsize=7)
        axes[i][0].set_ylabel(name, fontsize=8, weight="bold")
        fig.colorbar(
            main, ax=axes[i][len(maps) - 1], fraction=0.05, pad=0.02, label="ms"
        )
        fig.colorbar(seen, ax=axes[i][-1], fraction=0.05, pad=0.02, label="%")
    for end in ("pdf", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
