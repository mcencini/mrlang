import collections, gc, json, sys, time
import torch
sys.path[:0] = [sys.argv[1] + "/bench", sys.argv[1] + "/src/tests"]
import cases
import mrlang as mr
from dataclasses import replace
from torch.profiler import ProfilerActivity as P, profile

name, iters = sys.argv[2], (5, 15)
sync = torch.cuda.synchronize
base = cases.CASES[name]
scene, made = cases.KINDS[base.kind]
given = scene(base, torch.device("cuda"))


def wall(f, n=4):
    f(); best = 1e9
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync()
        best = min(best, time.perf_counter() - t)
    return 1e3 * best


runs = {k: made(replace(base, iters=k), *given) for k in iters}
run = {k: r.apply for k, r in runs.items()}
with torch.no_grad():
    ms = {k: wall(run[k]) for k in iters}
    print(name, "whole ms", {k: round(v, 1) for k, v in ms.items()},
          "an iteration", round((ms[15] - ms[5]) / 10, 2))
    gc.collect(); torch.cuda.empty_cache()
    held = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    run[5]()
    print("peak MiB beside data", (torch.cuda.max_memory_allocated() - held) / 2**20,
          "held", held / 2**20)
    found = {}
    for k in iters:
        with profile(activities=[P.CPU, P.CUDA]) as p:
            run[k](); sync()
        t = collections.defaultdict(lambda: [0, 0.0]); span = []
        for e in p.profiler.kineto_results.events():
            if "cuda" in str(e.device_type()).lower() and e.duration_ns() > 0:
                n = e.name()
                if n.startswith("Context Sync") or "wait" in n.lower():
                    continue
                t[n][0] += 1; t[n][1] += e.duration_ns() / 1e6
                span.append((e.start_ns(), e.start_ns() + e.duration_ns()))
        found[k] = t, (max(b for _, b in span) - min(a for a, _ in span)) / 1e6
a, b = found[5][0], found[15][0]
rows = [(n, (b[n][0] - a[n][0]) / 10, (b[n][1] - a[n][1]) / 10) for n in b]
rows.sort(key=lambda r: -r[2])
print("card busy ms an iteration", round(sum(r[2] for r in rows), 2),
      "span", round((found[15][1] - found[5][1]) / 10, 2))
for n, c, m in rows:
    if m > 0.02:
        print(f"{m:8.3f} ms {c:7.1f} x  {n[:260]}")
