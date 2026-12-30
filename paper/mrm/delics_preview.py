"""Create a Deli-CS public-reference MRF stand-in from preprocessed volumes.

No downloads and no MRLang performance claims: use locally authorized Deli-CS
coefficients (e.g. ref_6min.npy and ref_2min.npy), shared phi.mat and dictionary.mat.
Slice-only dictionary matching follows the upstream 05_quantification.py
conventions and is explicitly provisional until independently compared with that
pipeline. Never call these maps APULEIO or ground truth.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def coefficient_transform(rank):
    """The centred, orthonormal transform T over coefficients of the public basis.

    Published volumes hold the coefficients of ``phi @ T``; those of a reconstruction
    with ``phi`` itself become them by ``T^H``.
    """
    eye = np.eye(rank)
    return np.fft.fftshift(
        np.fft.fft(np.fft.ifftshift(eye, axes=0), axis=0, norm="ortho"),
        axes=0,
    )


def dictionary(phi_file, dictionary_file, rank):
    """Return normalized atoms in the Deli-CS coefficient representation.

    The upstream script uses the first 5 columns of phi and applies a centred,
    orthonormal transform to the coefficient basis. It flattens T1/T2 in
    meshgrid order. Explicit shape checks prevent guessing a different layout.
    """
    phi = np.asarray(loadmat(phi_file)["phi"])[:, :rank]
    if phi.shape[1] != rank or rank != 5:
        raise ValueError(
            "this adapter is for the verified five-coefficient convention only"
        )
    phi = phi @ coefficient_transform(rank)
    mat = loadmat(dictionary_file)
    t1 = np.asarray(mat["T1"]).ravel()
    t2 = np.asarray(mat["T2"]).ravel()
    signals = np.asarray(mat["I_b"])
    if (
        signals.shape[-1] != phi.shape[0]
        or signals.size != t1.size * t2.size * phi.shape[0]
    ):
        raise ValueError("unexpected dictionary/temporal basis dimensions")
    # The public file has a B1 axis of one value: (T1, T2, B1, time).
    if signals.shape not in (
        (t1.size, t2.size, phi.shape[0]),
        (t1.size, t2.size, 1, phi.shape[0]),
    ):
        raise ValueError("cannot establish T1/T2 atom ordering; inspect upstream data")
    atoms = (phi.conj().T @ signals.reshape(-1, signals.shape[-1]).T).astype(
        np.complex64
    )
    norms = np.linalg.norm(atoms, axis=0)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("zero/nonfinite dictionary atom")
    return atoms / norms, np.repeat(t1, t2.size), np.tile(t2, t1.size)


def selected_slice(path, axis, index, rank):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim != 4 or data.shape[-1] != rank or not np.iscomplexobj(data):
        raise ValueError(
            f"{path}: expected complex spatial-volume × {rank} coefficients"
        )
    if not 0 <= index < data.shape[axis]:
        raise ValueError("slice index outside volume")
    key = [slice(None)] * 4
    key[axis] = index
    return np.asarray(data[tuple(key)], dtype=np.complex64), tuple(data.shape)


def match_slice(coeffs, atoms, t1, t2, valid, voxel_chunk=128, atom_chunk=4096):
    """Exhaustive max-absolute complex inner product, chunked in two axes."""
    data = coeffs.reshape(-1, coeffs.shape[-1])
    ids = np.flatnonzero(valid.ravel())
    maps = np.full((2, data.shape[0]), np.nan, dtype=np.float64)
    for v0 in range(0, len(ids), voxel_chunk):
        voxels = ids[v0 : v0 + voxel_chunk]
        x = data[voxels].T
        scores = np.full(len(voxels), -np.inf)
        best = np.zeros(len(voxels), dtype=np.int64)
        for a0 in range(0, atoms.shape[1], atom_chunk):
            scores_chunk = np.abs(atoms[:, a0 : a0 + atom_chunk].conj().T @ x)
            j = scores_chunk.argmax(axis=0)
            current = scores_chunk[j, np.arange(len(voxels))]
            update = current > scores  # strict, matches first-index ties
            scores[update] = current[update]
            best[update] = j[update] + a0
        maps[0, voxels] = t1[best]
        maps[1, voxels] = t2[best]
    return maps.reshape((2, *coeffs.shape[:2]))


def save_tile(path, values, limits, cmap, unit):
    from matplotlib import use

    use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=220)
    m = ax.imshow(
        values, cmap=cmap, vmin=limits[0], vmax=limits[1], interpolation="nearest"
    )
    ax.set_axis_off()
    cb = fig.colorbar(m, ax=ax, fraction=0.055, pad=0.025)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label(unit, fontsize=8)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--reference", type=Path, required=True, help="e.g. public ref_6min.npy"
    )
    ap.add_argument(
        "--accelerated", type=Path, required=True, help="e.g. public ref_2min.npy"
    )
    ap.add_argument("--phi", type=Path, required=True)
    ap.add_argument("--dictionary", type=Path, required=True)
    ap.add_argument(
        "--dataset-label",
        required=True,
        help="short public case label, e.g. Deli-CS case000",
    )
    ap.add_argument("--upstream-revision", required=True)
    ap.add_argument("--axis", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument("--slice", type=int, required=True)
    ap.add_argument(
        "--min-reference-l2",
        type=float,
        required=True,
        help="predeclared foreground threshold in coefficient units",
    )
    ap.add_argument(
        "--dictionary-to-ms",
        type=float,
        required=True,
        help="conversion after inspecting dictionary units, e.g. 1 or 1000",
    )
    ap.add_argument("--t1-limits-ms", nargs=2, type=float, required=True)
    ap.add_argument("--t2-limits-ms", nargs=2, type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (
        args.dictionary_to_ms <= 0
        or args.min_reference_l2 < 0
        or not args.dataset_label.lower().startswith("deli-cs")
        or any(
            not np.isfinite(x)
            for x in [
                args.dictionary_to_ms,
                args.min_reference_l2,
                *args.t1_limits_ms,
                *args.t2_limits_ms,
            ]
        )
        or args.t1_limits_ms[0] >= args.t1_limits_ms[1]
        or args.t2_limits_ms[0] >= args.t2_limits_ms[1]
    ):
        ap.error("invalid label, threshold, map range or unit conversion")
    if args.reference.name != "ref_6min.npy" or args.accelerated.name != "ref_2min.npy":
        ap.error("provide the actual upstream 6-min and 2-min reference volumes")
    rank = 5
    args.out.mkdir(parents=True, exist_ok=True)
    coeff_ref, shape_ref = selected_slice(args.reference, args.axis, args.slice, rank)
    coeff_acc, shape_acc = selected_slice(args.accelerated, args.axis, args.slice, rank)
    if shape_ref != shape_acc:
        raise ValueError(
            "reference and accelerated volumes must be co-registered on the same grid"
        )
    valid = np.isfinite(coeff_ref).all(-1) & np.isfinite(coeff_acc).all(-1)
    valid &= np.linalg.norm(coeff_ref, axis=-1) > args.min_reference_l2
    if not np.any(valid):
        raise ValueError("empty common mask")
    atoms, t1, t2 = dictionary(args.phi, args.dictionary, rank)
    params = [
        match_slice(coeff_ref, atoms, t1, t2, valid) * args.dictionary_to_ms,
        match_slice(coeff_acc, atoms, t1, t2, valid) * args.dictionary_to_ms,
    ]
    tiles = []
    for i, method in enumerate(["6-min reference", "2-min reference"]):
        for j, (name, limits, cmap) in enumerate(
            [
                ("T1", args.t1_limits_ms, "viridis"),
                ("T2", args.t2_limits_ms, "magma"),
            ]
        ):
            filename = f"deli_{i}_{name}.png"
            save_tile(args.out / filename, params[i][j], limits, cmap, "ms")
            tiles.append(
                dict(
                    path=filename,
                    label=f"{method} {name}",
                    group=name,
                    unit="ms",
                    vmin=limits[0],
                    vmax=limits[1],
                    cmap=cmap,
                    status="ok",
                )
            )
    np.savez_compressed(
        args.out / "deli_slice_maps.npz",
        reference_ms=params[0],
        accelerated_ms=params[1],
        common_mask=valid,
    )
    rel = []
    for j in range(2):
        denom = np.linalg.norm(params[0][j][valid])
        if not np.isfinite(denom) or denom <= 0:
            raise ValueError("invalid denominator in relative map difference")
        rel.append(float(np.linalg.norm((params[1][j] - params[0][j])[valid]) / denom))
    provenance = {
        "dataset": args.dataset_label,
        "revision": args.upstream_revision,
        "configuration": f"axis={args.axis}; index={args.slice}; rank=5; common mask",
        "source": "Deli-CS, Zenodo 7734431 and shared data of 7703200",
        "scope": "public-reference",
        "stand_in": True,
    }
    image = {"kind": "images", "provenance": provenance, "tiles": tiles}
    out = {
        "schemaVersion": 1,
        "panels": {
            "6C": image,
            "S8A": image,
            "6D": {
                "kind": "xy",
                "provenance": provenance,
                "xLabel": "Acquisition duration (min)",
                "yLabel": "Relative L2 difference (%)",
                "connect": False,
                "series": [
                    {
                        "label": name,
                        "points": [
                            {"x": 6, "y": 0, "status": "ok"},
                            {"x": 2, "y": 100 * rel[j], "status": "ok"},
                        ],
                    }
                    for j, name in enumerate(["T1", "T2"])
                ],
            },
        },
    }
    (args.out / "panels.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    manifest = dict(
        provenance=provenance,
        spatial_shape=shape_ref,
        mask_count=int(np.sum(valid)),
        reference_l2_threshold=args.min_reference_l2,
        dictionary_to_ms=args.dictionary_to_ms,
        inputs={
            p.name: sha256(p)
            for p in (args.reference, args.accelerated, args.phi, args.dictionary)
        },
        note="Not an MRLang reconstruction, not APULEIO, not quantitative truth. "
        "delics_maps.py compares all voxels with the published maps.",
    )
    (args.out / "deli_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
