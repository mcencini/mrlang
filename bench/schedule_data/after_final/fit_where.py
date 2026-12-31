"""Where the time of a whole T1 fit goes beside its products (issue 412, after the
final test): 226 products of 0.68 ms are half of the 301 ms that a fit takes on an A40.

    PYTHONPATH=src:paper/mrm python fit_where.py recovery|echoes [cpu|cuda] [small]

``paper/mrm/whole.py`` is that of claude/project-thread-432p2e at 531abb87.  Prints the
solve by ``mr.irgnm`` and that of separate kernels, once they are warm: the time, how
long Python was busy, what it called most, and on a card the kernels by their time."""

import cProfile
import io
import pstats
import statistics
import sys
import time

import torch
import whole

name = sys.argv[1]
device = "cuda" if "cuda" in sys.argv else "cpu"


def wait():
    if device == "cuda":
        torch.cuda.synchronize()


def main():
    p = whole.inputs(name, device, small="small" in sys.argv)
    for stage in ("whole", "kernels"):
        solve, took, handed = whole.solver(name, stage, p), [], []
        for _ in range(7):
            wait()
            start = time.perf_counter()
            with torch.no_grad():
                solve()
            handed.append(1e3 * (time.perf_counter() - start))
            wait()
            took.append(1e3 * (time.perf_counter() - start))
        print(
            f"{name} {stage}: first {took[0]:.0f} ms, then "
            f"{statistics.median(took[2:]):.1f} ms, back in Python after "
            f"{statistics.median(handed[2:]):.1f}",
            flush=True,
        )
        profile = cProfile.Profile()
        with torch.no_grad():
            profile.runcall(solve)
        wait()
        said = io.StringIO()
        pstats.Stats(profile, stream=said).sort_stats("tottime").print_stats(25)
        print(said.getvalue(), flush=True)
        if device == "cuda":
            kinds = torch.profiler.ProfilerActivity
            with torch.profiler.profile(activities=[kinds.CUDA]) as seen:
                with torch.no_grad():
                    solve()
                wait()
            table = seen.key_averages().table(sort_by="cuda_time_total", row_limit=25)
            print(table, flush=True)


main()
