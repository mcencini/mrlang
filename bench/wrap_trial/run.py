"""Trial, to be deleted: the libraries here beside the shipped ones, for the
schedules lines/z4, lines/z8 and lines/2 on the A40 before a release has them.

    python bench/wrap_trial/run.py normals [n=256] [coils=8]  # time and memory
    python bench/wrap_trial/run.py whole ARGUMENTS OF bench_whole.py

z_own: the seven forms with `mri.pad {corner, wrap}`, our transform, PTX; z_dx and
l2_dx: lines/z4 (96, 128 by 384, 512) and lines/2 with cuFFTDx, for sm_86.
"""

import ctypes
import lzma
import pathlib
import runpy
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
SRC = pathlib.Path(sys.argv[0]).resolve().parents[2] / "src"
sys.path[:0] = [str(SRC), str(SRC / "tests")]

import torch  # noqa: E402
from mrlang import _nufft, _runtime, _schedules  # noqa: E402

room = pathlib.Path(tempfile.mkdtemp())
extra = {}
for file in sorted(HERE.glob("*.so.xz")):
    path = room / file.stem
    path.write_bytes(lzma.decompress(file.read_bytes()))
    extra[path.stem] = _runtime._lines_entries(ctypes.CDLL(str(path)))
    path.unlink()
room.rmdir()

shipped = _runtime._passes_libraries
_runtime._passes_libraries = lambda: [
    extra["z_dx"],
    extra["l2_dx"],
    *shipped(),
    extra["z_own"],
]
was = _nufft._shipped


def _shipped(kind, splits, parts):
    if parts or splits == 1:
        return True, parts != 8
    return was(kind, splits, parts)


_nufft._shipped = _shipped


def normals(n: int = 256, coils: int = 8) -> None:
    import mrlang as mr

    g = torch.Generator().manual_seed(0)
    way = torch.randn(48, 200, 1, 3, generator=g)
    way = way / way.norm(dim=-1, keepdim=True)
    traj = (torch.linspace(-0.5, 0.5, n)[None, None, :, None] * way).reshape(48, -1, 3)
    traj = (traj * n).cuda()
    t = torch.arange(48) / 32
    decays = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
    basis = torch.linalg.svd(decays, full_matrices=False)[2][:4].contiguous().cuda()
    maps = torch.randn(coils, 24, 24, 24, dtype=torch.complex64, generator=g).cuda()
    x = torch.randn(4, n, n, n, dtype=torch.complex64, generator=g).cuda()
    best, want = _schedules.best, None
    labels = ["pairs, one slot", "pairs", "lines/2, one slot", "lines/2"]
    labels += ["lines/z4, one slot", "lines/z4", "lines/z8, one slot", "lines/z8"]
    for label in ["lines", *labels]:

        def asked(found, budget, label=label):
            return next(s for s in found if s.label == label)

        _schedules.best = asked
        try:
            how = {"kernels": True, "image_shape": (4, n, n, n)}
            N = mr.Sense(maps, traj=traj, basis=basis, **how).N
            y = N(x)
            took = []
            torch.cuda.synchronize()
            held = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            free = torch.cuda.mem_get_info()[0]
            for _ in range(5):
                start = time.perf_counter()
                del y
                y = N(x)
                torch.cuda.synchronize()
                took.append(1e3 * (time.perf_counter() - start))
        except (StopIteration, RuntimeError) as e:
            print(f"{label:<20} {type(e).__name__}: {str(e)[:90]}")
            continue
        y = y.cpu()
        want = y if want is None else want
        off = float((y - want).norm() / want.norm())
        print(
            f"{label:<20} {min(took):7.1f} ms  held {held / 2**20:6.0f} MiB, peak "
            f"{torch.cuda.max_memory_allocated() / 2**20:6.0f}, free on the card "
            f"{free / 2**20:6.0f}  against lines {off:.1e}  {_runtime.LINE_CALLS}"
        )
        del N, y
        _runtime.release_scratch()
        torch.cuda.empty_cache()
    _schedules.best = best


if __name__ == "__main__":
    if sys.argv[1] == "normals":
        given = dict(a.split("=") for a in sys.argv[2:])
        normals(**{k: int(v) for k, v in given.items()})
    else:
        script = SRC / "tests" / "bench_whole.py"
        sys.argv = [str(script), "cuda", *sys.argv[2:]]
        runpy.run_path(str(script), run_name="__main__")
