"""A whole GRAPPA reconstruction on a card, step by step: calibration, the kernels
taken into the coil maps, and a series of frames from host memory to images there.

    python bench/grappa_whole.py --case col32 [--lines] [--frames 12]

GRAPPA for volumes, slice GRAPPA and GRAPPA in plane for ``mb1mm`` and ``hcp``
(``bench/series.py``).  ``--lines``: a frame is the acquired lines alone.
"""

import argparse
import ctypes
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/tests"), str(ROOT / "bench")]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, MULTIBAND, timed  # noqa: E402
from mrlang import _files, _grappa, _runtime  # noqa: E402
from series import lines_alone, made  # noqa: E402

STEPS = "_blocks_of", "_energy", "_solved", "combined"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="col32")
    parser.add_argument("--lines", action="store_true")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--beside", help="a library asked before the installed ones")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--groups",
        help="MiB of frames that go to the card together, such as 0,2,8: in turns",
    )
    a = parser.parse_args()
    device = torch.device(a.device)
    card = device.type == "cuda"
    if a.beside:
        _runtime._libraries("cuda", False).insert(0, ctypes.CDLL(a.beside))
    # The encoding is made where its tensors are: the scene is brought to the card.
    way = "slice" if a.case in MULTIBAND else "grappa"
    with device:
        calibrated, y, image = made(a.case, way)
        if a.lines:
            calibrated, y = lines_alone(calibrated, y)
    spent = dict.fromkeys(STEPS, 0.0)

    def wait():
        if card:
            torch.cuda.synchronize()
        return time.perf_counter()

    for name in STEPS:
        step = getattr(_grappa, name, None)
        if step is None:  # older code
            continue

        def watched(*given, step=step, name=name):
            start = wait()
            got = step(*given)
            spent[name] += 1e3 * (wait() - start)
            return got

        setattr(_grappa, name, watched)
    row = {"case": a.case, "way": way, "lines_alone": a.lines}
    for turn in ("first", "again"):
        spent.update(dict.fromkeys(STEPS, 0.0))
        if card:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        start = wait()
        A = calibrated()
        A(y)
        row[f"calibration_ms_{turn}"] = {
            "all": round(1e3 * (wait() - start), 1),
            **{k.strip("_"): round(v, 1) for k, v in spent.items()},
        }
        if card:
            more = torch.cuda.max_memory_allocated() - before
            row["calibration_added_MiB"] = round(more / 2**20)
    row["error"] = round(float((A(y) - image).norm() / image.norm()), 4)
    row["one_frame"] = timed(lambda: A(y), device, 20)
    host = y.cpu()
    row["frame_MiB"] = round(host.numel() * 8 / 2**20, 1)
    row["plan"] = str(A.plan(device.type))[:300]
    row["bringing_ms"] = timed(lambda: host.to(device), device, 10)["ms"]
    series = host[None].expand(a.frames, *host.shape).contiguous()
    y = None
    out = torch.empty((a.frames, *image.shape), dtype=torch.complex64)
    mr.series(A, series[:2], out[:2], device=device)

    def whole_series():
        if card:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        start = wait()
        mr.series(A, series, out, device=device)
        row = {"ms_a_frame": round(1e3 * (wait() - start) / a.frames, 3)}
        if card:
            more = torch.cuda.max_memory_allocated() - before
            row["added_MiB"] = round(more / 2**20)
        return row

    for name, value in whole_series().items():
        row[f"series_{name}"] = value
    if card:
        free, whole = torch.cuda.mem_get_info()
        row["card_MiB"] = round((whole - free) / 2**20)
    if a.groups:
        row["groups"] = {size: [] for size in a.groups.split(",")}
        for _ in range(5):
            for size, runs in row["groups"].items():
                _files._GROUP = int(size) << 20
                runs.append(list(whole_series().values()))
    row["series_error"] = float((out[-1] - out[0]).norm() / out[0].norm())
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
