"""Optional CPU diagnostic. Run only on an idle host with matching native build.

export PYTHONPATH="$target/src:$target/src/tests" OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.schedule_fold_trace plane256
For the split normal use 3x2-control --pattern shifted or explicit.
Repeat in separate processes for plane512 and 4 workers. Keep OMP/MKL in sync.
card_on_host uses diagnostic -O2 flags, not release -O3 -march. Never merge
these timings into production route samples. Native worker intervals can
overlap. fold_union_ns counts overlapped time only once and can include waits.
"""

import argparse
import ctypes
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench import schedule_cpu_routes as r

# One slot per call, never one per point. After the native return all workers
# are joined and Python can inspect records without holding up their hot path.
PREAMBLE = r"""
#include <atomic>
#include <chrono>
#include <cstdint>
namespace fold_probe {
static std::atomic<int> used{0};
static int64_t data[4096][9];
static int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Scope {
    int index;
    int64_t *at;
    Scope(int way, int64_t row, int64_t count, int64_t most, int64_t items,
          int64_t each):
          index(used.fetch_add(1)), at(index < 4096 ? data[index] : nullptr) {
        if (!at) return;
        at[0]=way; at[1]=row; at[2]=count; at[3]=most; at[4]=items; at[5]=each;
        at[8]=0;
        at[6]=now();
    }
    ~Scope() { if (at) at[7]=now(); }
    template<class Fn> bool wait(Fn fn) {
        auto begin=now();
        bool ok=fn();
        if (at) at[8]+=now()-begin;
        return ok;
    }
};
}
extern "C" void fold_trace_clear() { fold_probe::used.store(0); }
extern "C" int fold_trace_count() { return fold_probe::used.load(); }
extern "C" const int64_t *fold_trace_entry(int i) {
    return (i >= 0 && i < 4096) ? fold_probe::data[i] : nullptr;
}
"""
INSERT = """
    fold_probe::Scope trace_scope(
        f.way == FALL ? 0 : f.way == RISE ? 1 : 2,
        row, count, most, f.items, f.each.n);
"""


STAGE = """
    fold_probe::Scope trace_stage(
        p.kind == compose::Pass::LINE ? 3 :
        p.kind == compose::Pass::ROUND ? 4 : 5,
        p.axis, p.length, which, group.items, group.first);
"""


def instrument(tmp, stages=False):
    import card_on_host
    from mrlang import _composed

    code = (card_on_host.RUNTIME / "cuda/lines/any.cu").read_text()
    anchor = "const bool front = rows > f.rest.n1.n;"
    wait = "if (!my_turn.wait())"
    if code.count(anchor) != 1 or code.count(wait) > 1:
        raise RuntimeError("Review updated fold implementation")
    code = code.replace(anchor, INSERT + anchor)
    if wait in code:
        code = code.replace(
            wait, "if (!trace_scope.wait([&]() { return my_turn.wait(); }))"
        )
    if stages:
        # Past the early return for a fold, before the LINE and ROUND dispatch.
        start = "const cplx scale = { p.scale[0], p.scale[1] };"
        if code.count(start) != 1:
            raise RuntimeError("Review updated pass dispatch")
        code = code.replace(start, STAGE + start)
    (tmp / "observed.cu").write_text(PREAMBLE + code)
    lib = card_on_host.for_processor(tmp, str(tmp / "observed"))
    lib.fold_trace_clear.restype = None
    lib.fold_trace_count.restype = ctypes.c_int
    lib.fold_trace_entry.argtypes = [ctypes.c_int]
    lib.fold_trace_entry.restype = ctypes.POINTER(ctypes.c_int64)
    return _composed._entries(lib)


def read(lib):
    n = lib.fold_trace_count()
    if not 0 < n <= 4096:
        raise RuntimeError(f"No fold or buffer overflow ({n})")
    fields = "direction row count most items each start_ns end_ns wait_ns".split()
    entries, stages = [], []
    for i in range(n):
        info = dict(zip(fields, lib.fold_trace_entry(i)[:9], strict=True))
        if info["direction"] >= 3:
            stages.append(
                dict(
                    kind=("line", "round", "other")[info["direction"] - 3],
                    axis=info["row"],
                    length=info["count"],
                    index=info["most"],
                    items=info["items"],
                    first=info["each"],
                    start_ns=info["start_ns"],
                    end_ns=info["end_ns"],
                )
            )
            continue
        info["direction"] = ("fall", "rise", "both")[info["direction"]]
        info["scalar"] = info["row"] < 8
        entries.append(info)
    if not entries:
        raise RuntimeError("No fold")
    return dict(
        fold_union_ns=union_ns(entries),
        calls=entries,
        other_passes=stages,
        other_pass_union_ns=union_ns(stages),
    )


def union_ns(entries):
    union = finish = 0
    for info in sorted(entries, key=lambda x: x["start_ns"]):
        start, end = info["start_ns"], info["end_ns"]
        union += max(0, end - max(start, finish))
        finish = max(finish, end)
    return union


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["plane256", "plane512", "3x2-control"])
    parser.add_argument("--threads", type=int, choices=[1, 4], default=1)
    parser.add_argument(
        "--pattern", choices=["explicit", "shifted"], default="explicit"
    )
    ns = parser.parse_args()
    args = SimpleNamespace(
        case=ns.case,
        threads=ns.threads,
        operator="normal" if ns.case == "3x2-control" else "adjoint",
        pattern=ns.pattern,
        repeat=3,
        effective=False,
        route="passes",
    )
    os.environ.update(r._environment("passes", args.threads))
    from mrlang import _composed, _packed, _runtime

    with tempfile.TemporaryDirectory() as tmp:
        lib = instrument(Path(tmp), stages=ns.case == "3x2-control")
        runs = []
        check = r._check_calls

        def observe(*a, **k):
            check(*a, **k)
            runs.append(read(lib))
            lib.fold_trace_clear()

        record = dict(
            vars(args),
            shape=r.CASES[args.case][0],
            runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
            probe=_packed.content(Path(lib._name)),
        )
        lib.fold_trace_clear()
        with (
            patch.object(_composed, "_library", return_value=lib),
            patch.object(r, "_check_calls", side_effect=observe),
        ):
            r._worker(args, record)
        if record["status"] != "verified" or len(runs) != args.repeat + 1:
            raise RuntimeError("Incomplete diagnostic")
        record["diagnostic_only"] = True
        record["warmup_trace"] = runs[0]
        record["traces"] = runs[1:]
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
