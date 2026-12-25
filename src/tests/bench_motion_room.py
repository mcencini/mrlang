"""How much room a card's encoding and adjoint of posed shots want (``_ShotLines._room``).

    python src/tests/bench_motion_room.py --coils 32 --kernels 24 [--random]

bench_motion.py's case.  A line has the volumes of room and, for the encoding and the
adjoint, the time and the memory added at the peak.  With little room the kernels go
over the coils and partitions in many small pieces.
"""

import argparse
import json
import math

import mrlang as mr
import torch
from bench_motion import SHAPE, VOXEL, measured, poses, scene, shots
from mrlang import _rigid
from mrlang._coils import coil_kernels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--kernels", type=int, default=0)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    maps, image = scene(SHAPE, args.coils)
    maps, image, more = maps.to(args.device), image.to(args.device), {}
    if args.kernels:
        maps = torch.cat([coil_kernels(m[None], args.kernels) for m in maps])
        more = {"kernels": True, "image_shape": SHAPE}
    masks = shots()
    if args.random:
        g = torch.Generator().manual_seed(3)
        owner = torch.randint(0, 5, SHAPE[:2], generator=g)
        masks = torch.stack([owner == s for s in range(3)])
    A = mr.ShotSense(maps, masks, VOXEL, **more).posed(*poses())
    y = A(image)
    least = _rigid._ShotLines._least
    for volumes in (0.5, 1, 1.5, 2, 3, 4):

        def room(self, t, way, volumes=volumes):
            return max(least(self, t, way), int(volumes * math.prod(self.grid)))

        _rigid._ShotLines._room = room
        if args.device == "cuda":
            torch.cuda.empty_cache()
        out = {"coils": args.coils, "kernels": args.kernels, "random": args.random}
        out |= {"volumes": volumes}
        out["forward"] = measured(lambda: A(image), args.device, args.repeats)
        out["adjoint"] = measured(lambda: A.H(y), args.device, args.repeats)
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
