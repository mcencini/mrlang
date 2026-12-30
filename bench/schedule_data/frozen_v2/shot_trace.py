"""Everything a card did in a whole ShotSense call, kernels, memsets and copies with the pauses
between them, with every shot by the kernels and by the way a trial takes; and the first shot
alone, in a queue of four:   shot_trace.py IDS --manifest dev.json"""
import json, sys, tempfile
from pathlib import Path
import torch
import runner

manifest = json.loads(Path(sys.argv[3]).read_text())
torch.set_num_threads(1)
for rid in sys.argv[1].split(","):
    made = runner.Row(dict(about={}), "cuda")
    case = runner.as_shots_are(runner.cases_module().make(manifest, rid, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    shots = runner.Shots.of(op); op(x); told = shots.told(); ways = shots.ways()
    one, trial = shots.asked[0], told["trial_ms"]
    v = torch.randn(one.ishape, dtype=torch.complex64, device="cuda")
    best = min((n for n in trial if n != "kernels"), key=trial.get)
    for n in ("kernels", best):
        name = n.removeprefix("given: ")
        shots.go(shots.hand if n == "kernels" else ways.made[name].each)
        alone = made._forced(one, "K" if n == "kernels" else f"given / {name}")
        for what, run in (("whole call", lambda: op(x)), ("shot alone x 4", lambda: [alone(v) for _ in range(4)] and None)):
            run(); run(); torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as seen:
                run(); torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as d:
                seen.export_chrome_trace(f"{d}/t.json"); ev = json.loads(Path(f"{d}/t.json").read_text())["traceEvents"]
            did = sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")), key=lambda e: e["ts"])
            end = did[0]["ts"]; out = []; paused = 0.0
            for e in did:
                gap = e["ts"] - end; paused += max(gap, 0); end = max(end, e["ts"] + e["dur"])
                kind = "" if e["cat"] == "kernel" else e["cat"][4:] + " %.0f MiB " % (e["args"].get("bytes", 0) / 2**20)
                out.append((f"[pause {gap:.0f}] " if gap > 5 else "") + kind + f"{e['dur']:.0f}")
            of = lambda c: sum(e["dur"] for e in did if e["cat"] == c) / 1e3
            print(f"{rid} {n}, {what}: {(end - did[0]['ts']) / 1e3:.3f} ms; kernels {of('kernel'):.3f}, memsets {of('gpu_memset'):.3f}, copies {of('gpu_memcpy'):.3f}, pauses {paused / 1e3:.3f}\n   ", " ".join(out))
    runner.Shots.asked.clear()
