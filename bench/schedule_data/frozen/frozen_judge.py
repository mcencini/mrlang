"""The criterion of issue 412 on files of frozen.py, one a size:  frozen_judge.py FILE...

A row is a hit if the plain call takes at most 1.05 times the fastest of all ways whose peak
is within the limit, the larger of by hand's and the rules' way's; if its own warm peak is
within it too; if its image is right, the row took no more than 180 s and has a reference.
Beside the counts of protocol v1 the same without the filter of a real volume and the shots,
whose kernel by hand is no choice of the call."""
import json, statistics, sys
M, HAND, CALL, MARK, WORSE = 2**20, "by hand", "plain call", 1.05, 1.2
FLAGS = ("no generated way is as fast", "by hand was eligible and not tried", "by hand is no choice of this call", "a generated way was eligible and not tried",
    "tried and chosen wrongly", "the same way, slower as a plain call", "over the memory limit", "wrong image of the plain call", "refused or crashed", "over 180 s", "unresolved")

def timed_name(n):
    f, _, bare = n.partition(": "); return n if n == "kernels" else f"{f} / {bare}" if f in ("short", "given") else f"given / {n}"

def judged(r, spare=1.0):
    out = dict(name=r["name"], way=r["way"], id=(r["group"], r["ordinal"], r["way"]), subset=r["subset"], flags=[], ok=False, worse=False, numbers={})
    flag = lambda i, on: on and out["flags"].append(FLAGS[i])
    if r.get("over_limit") or r.get("time_limit"): flag(9, True)
    if r["unresolved"]: flag(10, True)
    if r.get("stopped"): flag(8, not r.get("time_limit")); return out
    ms, e = r["ms"], r["every_way"]; call = ms[CALL]; peaks = {c["name"]: c.get("peak_bytes") for c in e["candidates"]}
    if r["unresolved"] or ms.get(HAND) is None: return out
    cap = max(r["by_hand_peak_bytes"], r["rules_peak_bytes"] or 0); out["cap"] = cap
    made = {n: t for n, t in e["median_ms"].items() if peaks.get(n) is not None and peaks[n] <= cap * spare}  # wrong images have no time
    by_name = made | ({HAND: ms[HAND]} if r["by_hand_peak_bytes"] <= cap * spare else {})
    k = r.get("kernels"); by_name |= {"kernels": ms["kernels"]} if k and "kernels" in ms and k["peak_bytes"] <= cap * spare else {}
    best, gen = min(by_name, key=by_name.get), min(made, key=made.get, default=None); mine = r["chosen_name"]; named = ms.get(mine)
    out.update(best=best, best_generated=gen, named=named, numbers={"chosen / best of all": call / by_name[best], "chosen / best generated": gen and call / made[gen],
        "best generated / by hand": gen and made[gen] / ms[HAND], "chosen by name / best by name": named and named / by_name[best]})
    tried = {timed_name(n) for n in r["trial_ms"]}
    flag(0, gen is None or made[gen] > MARK * ms[HAND])
    beaten = ms[HAND] * MARK < call; own = r["by_hand_is_the_kernels"]
    flag(1, beaten and own and "kernels" not in tried); flag(2, beaten and not own)
    flag(3, gen is not None and made[gen] * MARK < call and gen not in tried)
    flag(4, named is not None and any(by_name[n] * MARK < named for n in tried if n in by_name and n != mine))
    flag(5, named is not None and call > MARK * named)
    over = r["peak_bytes"] > cap * spare; flag(6, over); wrong = any(w in ("first", "warm") for w in r["wrong_images"]); flag(7, wrong)
    slow = call > MARK * by_name[best]; out["slow"] = slow; out["ok"] = not (slow or over or wrong or r.get("over_limit")); out["worse"] = call > WORSE * by_name[best]
    return out

def no_choice(g):
    return g["id"][0] == "real" or (g["id"][0] == "lines" and g["id"][1] >= 4)

total = {1.0: 0, 1.01: 0}; rest = {1.0: [0, 0, 0, 0, 0], 1.01: [0, 0, 0, 0, 0]}; seen = 0; passed = {1.0: True, 1.01: True}
for file in sys.argv[1:]:
    lines = [json.loads(l) for l in open(file)]; head = lines[0]; rows = [r for r in lines if "group" in r]
    want = {(c["group"], c["ordinal"], c["way"]) for c in head["cases"]}; have = [(r["group"], r["ordinal"], r["way"]) for r in rows]
    print(f"== {head['commit']} frozen {head['frozen']}, {head['size']} with {head['coils']} coils; starts {1 + sum(r.get('about') == 'started again' for r in lines)}; rows {len(rows)}, missing {sorted(want - set(have))}, twice {len(have) - len(set(have))}")
    for spare in (1.0, 1.01):
        got = [judged(r, spare) for r in rows]; sub = [g for g in got if g["subset"]]; n, m = sum(g["ok"] for g in got), sum(g["ok"] for g in sub); worse = [g for g in got if g["worse"]]
        total[spare] += n; ok = n >= 54 and m >= 43 and not worse; passed[spare] &= ok
        print(f"  {'strict' if spare == 1 else '1 % more memory'}: {n} of 56 (mark 54), subset {m} of 45 (mark 43), over 20 % slower {len(worse)}: {'holds' if ok else 'does not hold'}")
        few = [g for g in got if not no_choice(g)]; part = [g for g in few if g["subset"]]
        at = [sum(g["ok"] for g in few), len(few), sum(g["ok"] for g in part), len(part), sum(g["worse"] for g in few)]; rest[spare] = [a + b for a, b in zip(rest[spare], at)]
        print("    without the real filter and the shots: {} of {}, subset {} of {}, over 20 % slower {}".format(*at))
        count = {f: sum(f in g["flags"] for g in got if not g["ok"]) for f in FLAGS}; print("   labels of the misses, several can hold:", {f: c for f, c in count.items() if c})
        if spare == 1:
            for r, g in zip(rows, got):
                num = " ".join(f"{'-' if v is None else format(v, '.2f')}" for v in g["numbers"].values()); ms = r.get("ms", {}); f = r.get("first", {})
                print(f"   {'ok  ' if g['ok'] else 'MISS'}{'*' if g['worse'] else ' '} {'' if g['subset'] else '(outside 45) '}{r['name']} {r['way']}: call {ms.get(CALL, 0):.3g} hand {ms.get(HAND, 0):.3g} | {num} | MiB call {r.get('peak_bytes', 0)/M:.2f} hand {(r.get('by_hand_peak_bytes') or 0)/M:.2f} rules {(r.get('rules_peak_bytes') or 0)/M:.2f} | first {f.get('ms', 0):.0f} ms {(f.get('torch_peak_bytes', 0) + f.get('beside_torch_bytes', 0))/M:.0f} | {r.get('decision')} {r.get('chosen_name')} | best {g.get('best')} | {r.get('elapsed_s', 0):.0f} s{' | unstable: ' + ', '.join(r['unstable']) if r.get('unstable') else ''}{' | ' + '; '.join(g['flags']) if not g['ok'] else ''}{' | ' + r['stopped'] if r.get('stopped') else ''}")
                forced = {k: v for k, v in r.get("every_way", {}).get("wrong_results", {}).items()}
                if (t := r.get("by_hand_twice_off") or 0) >= head["tolerance"]: print(f"        BY HAND IS {t:.1e} FROM ITSELF, further than the tolerance {head['tolerance']:.0e}")
                if r.get("wrong_images") or forced: print("        WRONG OR FAILED:", r.get("wrong_images"), forced)
    seen += len(rows)
print("numbers of a row: chosen / best of all, chosen / best generated, best generated / by hand, chosen by name / best by name")
if len(sys.argv) == 4: print({("strict" if s == 1 else "1 % more memory"): f"{t} of 168 (mark 160): {'PASS' if passed[s] and t >= 160 else 'NO PASS'}" for s, t in total.items()}, "rows", seen, "; without the real filter and the shots:", {("strict" if s == 1 else "1 % more memory"): "{} of {}, subset {} of {}, over 20 % slower {}".format(*v) for s, v in rest.items()})
