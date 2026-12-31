"""Generate native card predictions on the host for development products only."""

import argparse
import ctypes
import json
from pathlib import Path

Int64 = ctypes.c_int64
Double = ctypes.c_double
Emit = ctypes.CFUNCTYPE(
    None, ctypes.c_char_p, ctypes.c_int, Int64, Int64, Int64, Int64, Double, Double
)


def predict(lib, op, cpu_passes=False):
    import torch
    from mrlang import _composed

    held, words, plans = [], [], []
    for factor in reversed(op._factors()):
        records = _composed._records(factor, torch.device("cpu"), held)
        if records is None:
            return []
        for record in records:
            words.extend(record)

    @Emit
    def emit(name, chosen, parts, passes, launches, moved, cost, plane):
        plans.append(
            dict(
                name=name.decode(),
                chosen=bool(chosen),
                parts=parts,
                passes=passes,
                launches=launches,
                moved_bytes=moved,
                predicted_s=cost,
                planes_s=plane or None,
            )
        )

    lib.scores(
        (Int64 * len(words))(*words), len(words) // _composed.WORDS, cpu_passes, emit
    )
    return plans


def cards(lib, size, group):
    import torch
    from mrlang import _lattice

    from bench import groups

    cases = groups.GROUPS[group](size, 8, lambda x: x)
    if group == "grid":
        # Only the plane normal has recorded passes in the development tables.
        name, a, _ = next(cases)
        cases = [(name, a, ("N",))]
    for name, a, directions in cases:
        for way in directions:
            op = a.N if way == "N" else a.H if way == "AH" else a
            if hasattr(a, "by_passes"):
                forms = {"given": a.by_passes[way]}
            else:
                short = _lattice.stand_in(op, torch.device("cpu"))
                forms = {"given": op}
                if short is not op:
                    forms["short"] = short
            yield dict(
                case=name,
                way=way,
                size=size,
                generated_s=lib.generated_seconds(),
                forms={k: predict(lib, v) for k, v in forms.items()},
            )


def library(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.scores.argtypes = [ctypes.POINTER(Int64), Int64, ctypes.c_int, Emit]
    lib.scores.restype = None
    lib.generated_seconds.restype = Double
    lib.card_name.restype = ctypes.c_char_p
    if lib.card_name() != b"NVIDIA A40":
        raise ValueError("the archived A40 profile moved")
    return lib


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("size", type=int, nargs="?", choices=(192, 256))
    parser.add_argument(
        "group", nargs="?", choices=("fourier", "lines", "folds", "alike", "grid")
    )
    args = parser.parse_args()
    lib = library(args.library)
    if args.size is None:
        from bench.schedule_forced import product, ref

        result = {}
        for seed in range(43200, 43328):
            op = ref._Compose(product(seed)[::-1], simple=True)
            result[seed] = predict(lib, op, cpu_passes=True)
        print(json.dumps(result, allow_nan=False))
    elif not args.group:
        parser.error("supply a group for the A40 replay")
    else:
        for row in cards(lib, args.size, args.group):
            print(json.dumps(row, allow_nan=False), flush=True)
