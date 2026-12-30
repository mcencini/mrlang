"""A mask of the whole brain for a public Deli-CS case, by the ``bet`` of BART.

    BART=/path/to/bart python paper/mrm/delics_brain.py CASE OUT/brain.npz

The authors' own mask (``T1_ref_6min_msk_mask``, FSL BET 6.0.4 on the T1 map) lies on
the right voxels but leaves out much of the frontal and occipital cortex and of the
cerebellum, so it is not used.  Here the brain is found in a magnitude image: the first
coefficient of the 6-minute volume in the public basis ``phi``.  Look at the outline
before using the mask of another case.
"""

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile

import numpy as np
from delics_preview import coefficient_transform


def write_cfl(name: pathlib.Path, a: np.ndarray) -> None:
    size = " ".join(map(str, a.shape)) + " 1" * (16 - a.ndim)
    name.with_suffix(".hdr").write_text(f"# Dimensions\n{size}\n")
    a.astype(np.complex64).ravel("F").tofile(name.with_suffix(".cfl"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--threshold", type=float, default=0.5, help="of bet; its default")
    args = ap.parse_args()
    bart, x = os.environ["BART"], np.load(args.case / "ref_6min.npy", mmap_mode="r")
    # The published coefficients belong to phi T: those of phi are T times them.
    first = np.abs(x @ coefficient_transform(x.shape[-1])[0].astype(np.complex64))
    with tempfile.TemporaryDirectory() as at:
        image, mask = pathlib.Path(at) / "image", pathlib.Path(at) / "mask"
        write_cfl(image, first)
        how = [bart, "bet", "-b", str(args.threshold), str(image), str(mask)]
        subprocess.run(how, check=True)
        brain = np.fromfile(mask.with_suffix(".cfl"), np.complex64).real > 0.5
    brain = brain.reshape(first.shape, order="F")
    version = subprocess.run([bart, "version"], capture_output=True, text=True)
    said = {
        "made by": f"bart {version.stdout.strip()} bet -b {args.threshold}",
        "image": "first coefficient in phi of ref_6min.npy, magnitude",
        "voxels": int(brain.sum()),
        "sha256": hashlib.sha256(np.packbits(brain).tobytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, brain=brain, said=json.dumps(said))
    print(said)


if __name__ == "__main__":
    main()
