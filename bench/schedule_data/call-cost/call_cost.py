"""Where the time of an ordinary call goes, beside its kernel (one minute).
python call_cost.py [cpu]"""
import cProfile, io, pstats, statistics as st, sys, time
import torch
import mrlang as mr
from mrlang import _apply, _composed, _lattice

dev = torch.device("cpu" if "cpu" in sys.argv else "cuda:0")
card = dev.type == "cuda"
wait = torch.cuda.synchronize if card else lambda: None
g = torch.Generator().manual_seed(1)
c = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g).to(dev)


def med(run, x, rounds=300, idle=True):
    """Microseconds until the call is back, and until the card is done."""
    back, done = [], []
    for _ in range(rounds):
        if idle:
            wait()
        a = time.perf_counter()
        y = run(x)
        b = time.perf_counter()
        wait()
        back.append(1e6 * (b - a))
        done.append(1e6 * (time.perf_counter() - a))
        del y
    return "%6.1f back %7.1f done" % (st.median(back), st.median(done))


for n in (128, 192):
    S = mr.Sense(c(8, n, n), mask=(torch.rand(n, 1, generator=g) < 0.4).float().to(dev))
    for name, op in (("N", S.N), ("A", S), ("AH", S.H)):
        x = c(*op.ishape)
        for _ in range(6):
            op(x)
        wait()
        ran = _lattice.stand_in(op, dev)
        way = ran._kept.get(("composed", dev))
        short = _apply._attempt(op, x) is not None
        print(f"{name} {n} way={(_composed.told(op, dev) or {}).get('selected')} "
              f"ready={'ready' in op._kept} short path taken={short}")
        ready = op._kept.get("ready")
        if ready and len(ready) > 2 and ready[2]:
            print("   written since:", [k._version != v for k, v in ready[2]])
        runs = {"public": op, "_attempt": lambda x: _apply._attempt(op, x)}
        if ready:
            runs["launch.attempt"] = ready[0].attempt
        if way is not None:
            runs["_apply_native"] = way._apply_native
        for _ in range(2):
            for k, run in runs.items():
                print("   %-15s %s" % (k, med(run, x)))
        t = time.perf_counter()
        for _ in range(300):
            op(x)
        print("   public, queued: %.1f us back" % ((time.perf_counter() - t) / 300 * 1e6))
        wait()
        p = cProfile.Profile()
        for _ in range(300):
            p.enable(); op(x); p.disable(); wait()
        out = io.StringIO()
        pstats.Stats(p, stream=out).sort_stats("tottime").print_stats(9)
        print("\n".join("   " + l[:120] for l in out.getvalue().splitlines()[6:] if l.strip()))
