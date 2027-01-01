"""Replay the fixed public operator checks on a physical card.

    PYTHONPATH=$PWD:$PWD/src python -m bench.check_operator_device --device cuda

Use --device cpu for an offline check of transfers and comparisons. This
runner directly instantiates each named schedule. No trials or fallback.
"""

import argparse
import io

import torch
from mrlang import _composed

from bench.check_schedule_operators import cases, compare


def transfer(op, steps, device):
    """Move backing storages together and keep the independent references on CPU.

    Moving each tensor separately loses offsets, gaps and shared planes.
    Serialize only our freshly constructed fixtures, never external inputs.
    The meta placeholders must remain unbound until each call to given().
    """
    with io.BytesIO() as data:
        torch.save((op, [weights for _, _, weights in steps]), data)
        data.seek(0)
        moved, bindings = torch.load(data, map_location=device, weights_only=False)
    return moved, [
        (stage, want, weights)
        for (stage, want, _), weights in zip(steps, bindings, strict=True)
    ]


class DeviceWay:
    """Let the original comparator inspect both buffers after each launch."""

    def __init__(self, made, device):
        self.made, self.device = made, device
        self.ishape, self.oshape = made.ishape, made.oshape

    def given(self, numbers, weights):
        self.made.given(numbers, weights)

    def _apply_native(self, arg, out, add):
        x = arg.to(self.device, copy=True)
        y = out.to(self.device, copy=True)
        self.made._apply_native(x, y, add=add)
        # Blocking copies also expose asynchronous failures. Copying back
        # only the result would hide input corruption from compare().
        out.copy_(y)
        arg.copy_(x)


def check(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA replay requires a physical CUDA device")
    if _composed._library(device) is None:
        raise RuntimeError(f"missing library of passes for {device}")

    tested = failed = 0
    for label, op, x, steps in cases():
        op, steps = transfer(op, steps, device)
        ways = _composed.ways(op, device, lacking=False)
        if not ways:
            print(
                f"FAIL {label} no runnable schedules ({_composed.composed(op, device)})"
            )
            failed += 1
            continue
        start = tested
        joined = paired = False
        for name in ways:
            made = _composed.composed(op, device, name)
            if isinstance(made, str):
                print(f"FAIL {label} {name} unavailable by name ({made})")
                failed += 1
                continue
            joined |= made.parts == 4 and made.launches == 1
            paired |= name.endswith(" / images 2")
            title = f"{label} {name}"
            try:
                calls, errors = compare(DeviceWay(made, device), title, x, steps)
            except Exception as error:
                raise RuntimeError(f"failed executing {title}") from error
            tested += calls
            failed += errors
        print(f"{label} calls={tested - start} {joined=} {paired=}", flush=True)
        if device.type == "cuda":
            if label == "regular" and not joined:
                print("FAIL no positive control with four parts in one launch")
                failed += 1
            if label in ("part-uniform", "across-uniform") and not paired:
                print(f"FAIL {label} did not exercise images 2")
                failed += 1
    print(f"device={device} calls={tested} failures={failed}")
    return int(bool(failed) or not tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    return check(torch.device(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
