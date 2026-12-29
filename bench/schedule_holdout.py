"""Frozen #412 validation manifest. Never constructs or times a workload.

python -m bench.schedule_holdout frozen-run.json > manifest.json
python -m bench.schedule_evaluation manifest.json < decisions.jsonl

Bind one target and one frozen configuration per file. Use the same case
objects on the evaluation rows. See docs/design/schedule-validation.md.
"""

import argparse
import hashlib
import json
from pathlib import Path

from bench.schedule_resources import integer

REVISION = "3dddc787d80a2c304b5f0e80ff77a1f80bfc6ed4"
DIGEST = "ed9e70fcb183e4de85c56e3371fbb2d86d8bef8b971fc0bb45a220e4a06fb805"
PAIRS = ((120, 7), (168, 5), (216, 6))
# Ordered yields and directions of the frozen bench/groups.py, including shots.
GROUPS = {
    "fourier": ("N A AH", "N A AH", "N", "N"),
    "folds": ("N A AH",) * 4,
    "alike": ("N",) * 4,
    "lines": ("A AH",) * 4 + ("A AH N",) * 4,
    "made": ("N A AH", "N", "N"),
    "grid": ("A AH N",) * 2,
    "real": ("A",),
}


def seed(index):
    if not integer(index) or not 0 <= index < len(PAIRS):
        raise ValueError("unknown pair")
    return 4127301 + 100 * index


def seeded_source(source, index):
    """Prepare a separate source string for the evaluator. Never execute it."""
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError(f"need exact bench/groups.py from {REVISION}")
    base = seed(index)
    return (
        source.decode()
        .replace("manual_seed(seed)", f"manual_seed({base} + seed)")
        .replace("manual_seed(2)", f"manual_seed({base + 2})")
        .replace(
            "generator=torch.Generator())",
            f"generator=torch.Generator().manual_seed({base+4}))",
        )
    )


def manifest(run):
    for key in (
        "target",
        "device",
        "build",
        "score",
        "calibration",
        "policy",
        "precision",
    ):
        if not isinstance(run.get(key), str) or not run[key].strip():
            raise ValueError(f"missing frozen {key}")
    cap = run.get("workspace_bytes")
    if not integer(cap) or cap < 0 or run.get("precision") != "complex64":
        raise ValueError("need a fixed workspace and single precision")
    cases = [
        dict(
            run=run,
            generator=REVISION,
            size=size,
            coils=coils,
            seed=seed(i),
            group=group,
            ordinal=j,
            way=way,
        )
        for i, (size, coils) in enumerate(PAIRS)
        for group, encodings in GROUPS.items()
        for j, directions in enumerate(encodings)
        for way in directions.split()
    ]
    return dict(cases=cases, handwritten=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(manifest(json.loads(args.run.read_text())), allow_nan=False))
