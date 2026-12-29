"""Reconstruct the +240 MiB development pairs. Default to CPU audit."""

import argparse
import gzip
import json
import os

from bench.schedule_peak_pairs import compare, plans, predecessor, replay
from bench.schedule_peak_report import report
from bench.schedule_process_meter import process_meter


def event_from(first, second):
    events = compare(plans(first, "#440 256"), plans(second, "#448 256 part"))["events"]
    matches = [
        e for e in events if e["second"]["peak"] - e["first"]["peak"] == 240 << 20
    ]
    if len(matches) != 1:
        raise ValueError("expected one matched +240 MiB event")
    return matches[0]


def slices_from(first, second):
    """Find the unmatched images plan and a same-work peer in #448 alone."""
    old = plans(first, "#440 256")
    new = plans(second, "#448 256 part")
    matches = []
    for (identity, name, work), target in new.items():
        case, run, label = json.loads(identity)
        if (
            label != "slices, basis of 4"
            or case["way"] != "N"
            or (identity, name, work) in old
        ):
            continue
        peers = [
            (r["peak"], n)
            for (key, n, w), r in new.items()
            if key == identity
            and work == w
            and name != n
            and n.rsplit(" / ", 1)[0] == name.rsplit(" / ", 1)[0]
        ]
        if peers:
            peak, peer = min(peers)
            if target["peak"] - peak == 240 << 20:
                matches.append(
                    dict(
                        case=case,
                        run=run,
                        label=label,
                        name=name,
                        work=work,
                        peer=dict(name=peer, peak=peak, build=target["build"]),
                        second=target,
                    )
                )
    if len(matches) != 1:
        raise ValueError("expected one unmatched slices event")
    return matches[0]


def prepare(event, groups, device, lattice, ways):
    case = event["case"]
    group = "fourier" if "peer" in event else "alike"
    if (case["group"], case["size"], case["coils"], case["way"]) != (
        group,
        256,
        8,
        "N",
    ):
        raise ValueError("expected the 256 development normal")
    for j, entry in enumerate(getattr(groups, group)(256, 8, lambda t: t.to(device))):
        if j == case["ordinal"]:
            label, encoding, directions = entry
            break
    else:
        raise ValueError("missing development case")
    if label != event["label"] or "N" not in directions:
        raise ValueError("development case changed")
    op = encoding.N
    short = lattice.stand_in(op, device)
    forms = {"given": op} if short is op else {"short": short, "given": op}
    made = ways(forms, device).made
    target = event["name"]
    previous = predecessor(event)
    if not {target, previous} <= made.keys():
        raise ValueError("missing matched plans")
    if 8 * made[target].work != event["work"]:
        raise ValueError("target workspace changed")
    x = groups._cplx(*op.ishape, seed=3).to(device)
    return made, x, groups._by_hand(op)(x)


def measure(event):
    os.environ["MRLANG_WISDOM"] = "off"
    import torch
    from mrlang import _lattice

    from bench import groups
    from bench.schedule_times import Ways, _machine

    device = torch.device("cuda")
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != event["run"]["device"]
    ):
        raise ValueError("need one visible A40")
    machine = _machine(device)
    if not machine["build"]:
        raise ValueError("missing native build identifier")
    with torch.no_grad(), process_meter() as meter:
        made, x, reference = prepare(event, groups, device, _lattice, Ways)
        runs = {k: v._apply_native for k, v in made.items()}
        rows = replay(event, runs, x, reference, meter=meter)
    return dict(machine=machine, rows=rows, summary=report(event, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument(
        "--measure", action="store_true", help="run on an isolated development A40"
    )
    parser.add_argument(
        "--slices", action="store_true", help="unmatched slices event within #448"
    )
    args = parser.parse_args()
    with gzip.open(args.first) as f, gzip.open(args.second) as g:
        event = (slices_from if args.slices else event_from)(f.read(), g.read())
    result = measure(event) if args.measure else {}
    print(json.dumps(dict(event=event, **result), allow_nan=False))


if __name__ == "__main__":
    main()
