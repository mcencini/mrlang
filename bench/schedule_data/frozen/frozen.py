"""The frozen run of issue 412, once: a plain call, by hand and every way of every row.

    frozen.py OUT.jsonl --size 192 [--coils 8] [--rows KEYS.json]   to try it
    frozen.py OUT.jsonl --frozen RUN.json --pair 0                  the kept-back cases

RUN.json names the one commit ({"commit": ...} beside what schedule_holdout.manifest asks
for); without it, or on another commit, the kept-back sizes are refused.  The first line of
OUT is about the run, each other one about a row.  A row that takes more than COUNTS seconds
is missed; one that does not end within LIMIT ends the process, which, started again, goes on
behind that row and says so.  All 56 directions a size run (protocol v1), also those outside
the subset of 45.  frozen_judge.py counts."""
import argparse, dataclasses, faulthandler, gc, hashlib, json, os, re, statistics, subprocess, sys, threading, time
from pathlib import Path
import torch
from mrlang import _apply, _choices, _composed, _lattice, _runtime, _wisdom
from bench import groups, schedule_holdout, schedule_times as st
from bench.schedule_experiment import measure as timing

LIMIT, COUNTS = 300, 180
#: The directions outside the subset of the development tables, fixed by name before the run.
OUTSIDE = {("made", 0, "N"), ("made", 0, "A"), ("made", 0, "AH"), ("made", 1, "N"), ("made", 2, "N"), ("grid", 0, "A"), ("grid", 0, "AH"),
    ("grid", 1, "A"), ("grid", 1, "AH"), ("grid", 1, "N"), ("real", 0, "A")}
p = argparse.ArgumentParser(); p.add_argument("out", type=Path); p.add_argument("--size", type=int); p.add_argument("--coils", type=int, default=8)
p.add_argument("--rows"); p.add_argument("--frozen", type=Path); p.add_argument("--pair", type=int); args = p.parse_args()
top = Path.cwd(); commit = re.findall(r"\b[0-9a-f]{8,40}\b", (top / "COMMIT").read_text())[-1]
kept = {a for a, _ in schedule_holdout.PAIRS}
if args.frozen:
    run = json.loads(args.frozen.read_text())
    if len(commit) < 8 or not run["commit"].startswith(commit) and not commit.startswith(run["commit"]): sys.exit("not the frozen commit")
    size, coils = schedule_holdout.PAIRS[args.pair]; module, seed = st._held_out(args.pair), schedule_holdout.seed(args.pair)
else:
    run, module, seed, size, coils = {}, groups, "as written", args.size, args.coils
    if size in kept or size not in (64, 128, 192, 256): sys.exit("a size that is kept back")
dev = torch.device("cuda", 0); sync = torch.cuda.synchronize; to = lambda t: t.to(dev)
clean = lambda text: re.sub(r"(/[\w.+@~-]+){2,}", "<path>", str(text))[:300]
SHOT = "same product from ordinary factors"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
K = lambda r: (r["group"], r["ordinal"], r["way"])
def finite(v):  # JSON has no other numbers
    return {k: finite(w) for k, w in v.items()} if isinstance(v, dict) else [finite(w) for w in v] if isinstance(v, (list, tuple)) else None if isinstance(v, float) and not abs(v) < float("inf") else v
def write(row):
    with args.out.open("a") as f: f.write(json.dumps(finite(row), allow_nan=False) + "\n")
wisdom, begun = _wisdom.path(), Path(f"{args.out}.begun")
if not _wisdom.on(): sys.exit("wisdom is off")
if not args.out.exists():
    if wisdom.exists(): sys.exit("the wisdom file is not new")
    raw = _choices.raw(dev); shipped = _choices._known()["MACHINES"].get(torch.cuda.get_device_name())
    used = {"card": _runtime.card_libraries(), "lines": [_composed._library(dev)._name], "processor lines": [_composed._library(torch.device("cpu"))._name]}
    write(dict(about="run", commit=commit, frozen=bool(args.frozen), size=size, coils=coils, seed=seed, groups_sha256=sha(groups.__file__), script_sha256=sha(__file__),
        command=" ".join([f"MRLANG_WISDOM={wisdom.name} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} python -u frozen.py", *(Path(a).name for a in sys.argv[1:])]),
        torch=torch.__version__, cuda=torch.version.cuda, driver=subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0],
        driver_cuda=_choices._driver(), card=torch.cuda.get_device_name(), card_bytes=torch.cuda.get_device_properties(0).total_memory, threads=torch.get_num_threads(), python=sys.version.split()[0],
        wisdom_was_empty=True, emptied_before_each_row="wisdom (its file and what the process read of it), the scratch of the libraries, PyTorch's pool",
        not_emptied="what the process keeps besides: loaded libraries and compiled code, the calibration, and what the encoding of a case keeps for its other directions, of which only the plain call was run on it; forced ways and by hand run on a second encoding made alike",
        tolerance=st.CLOSE, tolerance_is="relative distance in the 2-norm from the image by hand, as in bench/schedule_times.py; where the plain call is further than this from by hand on the second encoding, by hand on its own encoding decides (off_same_encoding): off the grid two encodings made alike add their samples in another order", aggregation="time: median of 9 rounds after 2 that are not kept; peak: middle of 3",
        unstable_if="the three peaks of a way differ, or the rules' way by itself and by name, the same launches, are more than 5 % apart",
        memory_is="PyTorch's peak and what the libraries hold beside it after the run, in bytes, above what was held before",
        shots=SHOT + ": the plain call of a shot is that of the product by_passes of bench/groups.py; ShotSense does not make this call: for A and AH, and for N of lines with a matrix, it takes the kernel by hand (_rigid._written) and asks for passes only where there is none, never timing one against the other; for N of lines of a volume it makes the plain call of another product, the encoding with the pattern of the lines (_rigid._by_compiler)",
        cases=[dict(group=g, ordinal=j, way=w, subset=(g, j, w) not in OUTSIDE) for g, e in schedule_holdout.GROUPS.items() for j, d in enumerate(e) for w in d.split()],
        calibration=dict(source="shipped" if raw == shipped else "timed at the start", raw=dataclasses.asdict(raw), reached=dataclasses.asdict(_choices.machine(dev)), machines_h_sha256=sha(top / "runtime/common/machines.h")),
        libraries_sha256={str(f.relative_to(top / "src")): sha(f) for f in sorted((top / "src").rglob("*.so"))}, libraries_used={k: sorted(Path(f).name for f in v) for k, v in used.items()}, identity=_runtime.identity("cuda"),
        order="the first plain call, before anything else of the row; the plain call's peak; by hand and every way by name, each for its image and peak; a peak is the middle of three, and those that differ are in peaks_apart; then the plain call, by hand, the kernels of the parts where the call can take them, and every way by name in turns, 9 shuffled rounds in one process, whose order is in the row; 2 warm-up rounds are not kept; the launches of each way by a profiler last",
        limit_s=COUNTS, watchdog_s=LIMIT, patience_s=_choices.PATIENCE, trials=_choices.TRIALS))
rows = [json.loads(l) for l in args.out.open()]; done = {K(r) for r in rows if "group" in r}
if begun.exists() and K(r := json.loads(begun.read_text())) not in done:
    done.add(K(r)); write(r | {"stopped": f"not ended within {LIMIT} s, or the process died", "time_limit": True, "unresolved": True})
if len(rows) > 1 or begun.exists(): write(dict(about="started again", wisdom_was_empty=False))
order, extra, saved, CALL = [], {}, {}, "plain call"
def measure(runs, **how):
    runs = {n: r for n, r in runs.items() if n != st.CALLED} | extra  # that one would repeat by hand
    names = sorted(runs); at = {n: i for i, n in enumerate(names)}; seen = []
    def noted(n, run): return lambda: (seen.append(at[n]), run())[1]
    ms = timing({n: noted(n, r) for n, r in runs.items()}, **how); k = len(names)
    order.append(dict(names=names, rounds=[seen[i : i + k] for i in range(0, len(seen), k)][-how["repeats"]:])); saved.update({n: ms.pop(n) for n in extra}); saved[st.HAND] = ms.get(st.HAND); return ms
st.measure = measure
once, peaks = st._peak, []
def peak(run, x, card):
    """The middle of three: what the libraries take is told by the driver, now and then wrongly."""
    seen = []
    for _ in range(3): y = None; y, most = once(run, x, card); seen.append(most)
    peaks.append(seen); return y, sorted(seen)[1]
st._peak = peak

def first(run, x):
    """One call that nothing went before: output, ms, bytes at the highest as the driver tells
    them (sampled each ms) and as PyTorch does, and what stays after all is given back."""
    gc.collect(); sync(); _runtime._give_back()
    free, before, held = torch.cuda.mem_get_info()[0], torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats(); most, beside, end = [0], [0], threading.Event()
    def look():
        while not end.is_set():
            used = free - torch.cuda.mem_get_info(0)[0]
            most[0] = max(most[0], used); beside[0] = max(beside[0], used - (torch.cuda.memory_reserved() - held)); time.sleep(1e-3)
    t = threading.Thread(target=look); t.start()
    try:
        a = time.perf_counter(); y = run(x); sync(); ms = 1e3 * (time.perf_counter() - a)
    finally: end.set(); t.join()
    peak = torch.cuda.max_memory_allocated() - before; _runtime._give_back()
    stays = free - torch.cuda.mem_get_info()[0] - (torch.cuda.memory_reserved() - held)
    return y, dict(ms=ms, torch_peak_bytes=peak, beside_torch_bytes=beside[0], driver_peak_bytes=most[0], stays_bytes=stays)

only = {tuple(k) for k in json.load(open(args.rows))} if args.rows else None
clock, start = groups._Clock(True, 9), time.perf_counter()
cases = {K(c): c for c in st.cases_of(groups, {"commit": commit}, size, coils, seed, list(groups.GROUPS))}
for g in groups.GROUPS:
    # Two of each: an operator keeps its last launch, and would take it again by hand.
    pairs = zip(module.GROUPS[g](size, coils, to), module.GROUPS[g](size, coils, to))
    for j, ((name, A, ways), (_, B, _)) in enumerate(pairs):
        for way in ways:
            key = g, j, way
            if key in done or (only is not None and key not in only): continue
            row = dict(cases[key], name=name, subset=key not in OUTSIDE, unresolved=False); row |= {"what_is_called": SHOT} if g == "lines" and j >= 4 else {}; begun.write_text(json.dumps(row)); order.clear(); extra.clear(); saved.clear(); peaks.clear()
            _wisdom.forget(); _runtime._give_back(); torch.cuda.empty_cache(); began = time.perf_counter()
            row["wisdom_before"] = dict(file=wisdom.exists(), winners=len(_wisdom._known()["winners"]))
            faulthandler.dump_traceback_later(LIMIT, exit=True); step = "made"
            of = lambda M: M.N if way == "N" else M.H if way == "AH" else M
            try:
                op, by = of(A), of(B); short = _lattice.stand_in(by, dev); forms = {"given": by} if short is by else {"short": short}; forms.setdefault("given", by)
                if hasattr(A, "by_passes"): op, by.by_hand, forms = A.by_passes[way], groups._shot_by_hand(by), {"given": B.by_passes[way]}
                hand = groups._by_hand(getattr(by, "by_hand", by)); x = module._cplx(*op.ishape, seed=3).to(dev); want = None
                step = "first call"; early, row["first"] = first(op, x)
                asked = _lattice.stand_in(op, dev)._kept.get(("choice", dev)); row["chosen_by_call"] = asked is not None
                step = "warm call"; got, row["peak_bytes"] = st._peak(op, x, True)
                step = "by hand"
                try:
                    want, row["by_hand_peak_bytes"] = st._peak(hand, x, True)
                    row["by_hand_twice_off"] = max(st._off(hand(x), want) for _ in range(3))  # sums in no fixed order
                    row["off"], row["first"]["off"] = st._off(got, want), st._off(early, want)
                except Exception as e: row["unresolved"] = True; row["no_by_hand"] = clean(f"{type(e).__name__}: {e}")
                if want is not None and not row["off"] < st.CLOSE and not hasattr(by, "by_hand"):
                    left = dict(op._kept); op._kept.clear()  # else it would take the plain call's launch again
                    row["off_same_encoding"] = st._off(got, groups._by_hand(op)(x)); op._kept.clear(); op._kept.update(left)
                del got, early, want
                step = "told"; t = time.perf_counter(); row["told"] = _composed.told(op, dev); row["told_s"] = time.perf_counter() - t
                row |= {k: row["told"][k] for k in ("selected", "decision", "trial_ms")}
                picked = row["selected"]; form, _, bare = (picked or "").partition(": "); shot = hasattr(A, "by_passes"); apart = hasattr(by, "by_hand")  # a kernel that no plain call takes
                row["shortlist"] = list(_lattice.stand_in(op, dev)._kept.get(("choice", dev), {}).get("candidates", {})); row["used_wisdom"] = row["decision"] == "wisdom"
                row["kernels_are_a_choice"] = any(c["name"] == _composed.PARTS and c["state"] == "eligible" for c in row["told"]["candidates"])
                # By which name the way taken is timed below.  The call's "kernels" are those of the parts, which need not be what runs by hand.
                chosen = None if picked is None else picked if picked == _composed.PARTS else f"{form} / {bare}" if form in ("short", "given") else f"given / {picked}"
                row["chosen_name"] = chosen or (None if apart else st.HAND)  # no choice was made: no passes, so the kernels
                step = "every way"; extra[CALL] = lambda: op(x)
                row["by_hand_is_the_kernels"] = False
                if row["kernels_are_a_choice"]:
                    parts = _composed._apart_from(_lattice.stand_in(B.by_passes[way] if shot else by, dev), dev)[0]; run = lambda v: _apply._run(parts, v)
                    want = hand(x); y, most = st._peak(run, x, True); row["kernels"] = dict(peak_bytes=most, off=st._off(y, want)); y = want = None
                    if row["kernels"]["off"] < st.CLOSE: extra[_composed.PARTS] = lambda: run(x)
                    ran = [[(e["kernel"], e["blocks"]) for e in st._ran(f, x)] for f in (hand, run)]; row["by_hand_is_the_kernels"] = not apart and ran[0] == ran[1]
                    row["kernels"] |= dict(launches=[k[:90] for k, _ in ran[1]], launches_by_hand=[k[:90] for k, _ in ran[0]])
                if chosen is None and not apart and row["by_hand_is_the_kernels"]: row["chosen_name"] = _composed.PARTS
                every = st.timed(by, x, forms, cases[key], dev, clock, 9)
                every["wrong_results"] = {k: clean(v) for k, v in every["wrong_results"].items()}
                for c in every["candidates"]: c.pop("counts", None)
                row["every_way"] = every; row["rules_way"] = every["selected"]; row["no_ways"] = every["skip_reason"] if not every["candidates"] else None; row["rules_peak_bytes"] = (every.get("reference") or {}).get("picked_peak_bytes")
                row["timing_order"] = order[-1]; row["peaks_apart"] = [q for q in peaks if len(set(q)) > 1]; row["rounds_ms"] = {k: v for k, v in saved.items() if v}; row["ms"] = {k: statistics.median(v) for k, v in row["rounds_ms"].items()}
                bad = [k for k, v in (("first", row["first"].get("off", 0)), ("warm", row.get("off", 0))) if not v < st.CLOSE and not row.get("off_same_encoding", 1) < st.CLOSE] + ([_composed.PARTS] if not row.get("kernels", {}).get("off", 0) < st.CLOSE else []) + list(every["wrong_results"])
                row["ms"] |= every["median_ms"]; same = (every["controls"].get(st.UNFORCED) or {}).get("ms"), row["ms"].get(row["rules_way"])
                same = [statistics.median(same[0]), same[1]] if same[0] and same[1] else None
                row["same_way_twice_ms"] = same; row["unstable"] = [w for w, on in (("a peak", row["peaks_apart"]), ("a time", same and max(same) > 1.05 * min(same))) if on]
                row["wrong_images"] = bad; f = row["first"]
                print(f"{size} {g} {name} {way}: hand {row['ms'].get(st.HAND, 0):.2f} call {row['ms'][CALL]:.2f} ({row['peak_bytes']}) first {f['ms']:.0f} ms {row['decision']} {row['selected']}; {len(every['median_ms'])} ways, best {min(every['median_ms'].values(), default=0):.2f}{'  WRONG IMAGE ' + str(bad) if bad else ''}", flush=True)
            except Exception as e:
                row["stopped"] = clean(f"{type(e).__name__}: {e}"); row["stopped_at"] = step; row["unresolved"] |= "by_hand_peak_bytes" not in row; print(size, g, name, way, "STOPPED at", step, row["stopped"], flush=True)
            row["elapsed_s"] = time.perf_counter() - began; row["over_limit"] = row["elapsed_s"] > COUNTS
            write(row); op = by = hand = x = forms = short = parts = run = None; extra.clear(); begun.unlink()
        A = B = None; gc.collect(); torch.cuda.empty_cache()
faulthandler.cancel_dump_traceback_later()
found = {K(r) for r in map(json.loads, args.out.open()) if "group" in r}; missing = [" ".join(map(str, k)) for k in cases if k not in found and (only is None or k in only)]
print(f"rows {len(found)} of {len(cases)}, missing: {missing or 'none'}", flush=True)
write(dict(about="end", rows=len(found), missing=missing, seconds=time.perf_counter() - start, wisdom_sha256=sha(wisdom) if wisdom.exists() else None, machines_in_wisdom=len(json.loads(wisdom.read_text()).get("machines", {})) if wisdom.exists() else 0))
Path(f"{args.out}.end").touch()
