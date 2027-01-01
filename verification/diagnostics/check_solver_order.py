"""Fault-inject both generated launch bridges. Add --lean to check observed traces."""

import argparse
import contextlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from mrlang import _call

HERE = Path(__file__).resolve().parent


def check(ok, *details):
    if not ok:
        raise AssertionError(details)


def native(work):
    (work / "cuda_runtime.h").touch()
    binary = work / "trace"
    subprocess.run(
        [
            shutil.which("c++") or "g++",
            "-std=c++17",
            f"-I{work}",
            HERE / "check_solver_order.cpp",
            "-o",
            binary,
        ],
        check=True,
    )
    lines = subprocess.check_output([binary], text=True).splitlines()
    check(len(lines) == 768, len(lines))
    for line in lines:
        how, bits, result, trace = line.split()
        mode, mask = int(how), int(bits)
        denied = {c for index, c in enumerate("CPWDFSGX") if mask & (1 << index)}
        if "C" in denied:
            check(trace == "c" and result == "-2", line)
            yield trace, "skipped"
            continue
        check(trace[-1] == ("x" if "X" in denied else "X"), line)
        check(trace.upper().count("X") == 1, line)
        sent = not (denied & set("PW"))
        check(("K" in trace) == sent, line)
        drain = sent and bool(denied & set("DF"))
        check(("S" in trace.upper()) == drain, line)
        check(("G" in trace.upper()) == (drain and "S" in denied), line)
        code = (
            2
            if mode == 2 and sent
            else -2 if not sent or drain or "X" in denied else mode
        )
        check(int(result) == code, line)
        if "X" in denied or drain and {"S", "G"} <= denied:
            yield trace, "unproved"
        elif not sent:
            yield trace, "skipped"
        else:
            yield trace, "drained" if drain else "queued"


def direct_case(denied):
    trace = []

    def action(c):
        trace.append(c.lower() if c in denied else c)
        if c in denied:
            raise RuntimeError(c)

    @contextlib.contextmanager
    def entered(stream):
        check(stream is driver)
        try:
            yield
        finally:
            action("X")

    def record(stream):
        check(stream is driver)
        action("R")

    def run(*args):
        trace.append("K")
        if "K" in denied:
            raise RuntimeError("partial submission")

    def wait(actual, want, c):
        check(actual is want)
        action(c)

    driver = SimpleNamespace(
        cuda_stream=0,
        wait_stream=lambda s: wait(s, caller, "W"),
        synchronize=lambda: action("S"),
    )
    caller = SimpleNamespace(cuda_stream=7, wait_stream=lambda s: wait(s, driver, "F"))
    x = Mock(spec=torch.Tensor, is_cuda=True, record_stream=record)
    device = torch.device("cuda:1")
    launch = _call.Launch(
        [],
        torch.complex64,
        device,
        lambda x, out: _call._borrow(device, (), True, x, out),
    )
    launch._submit = run
    with (
        patch.object(_call, "current_card", return_value=1),
        patch.multiple(
            torch.cuda,
            stream=entered,
            current_stream=lambda d: caller,
            default_stream=lambda d: driver,
            is_current_stream_capturing=lambda: False,
            synchronize=lambda d: action("G"),
        ),
    ):
        try:
            launch.run(x, None)
        except RuntimeError as err:
            check(denied & set("WRKF"), denied, trace)
            if trace[:3] == ["W", "R", "K"] and "K" in denied:
                check(str(err) == "partial submission", err, trace)
        else:
            check(not (denied & set("WRKF")), denied, trace)
    return "".join(trace)


def direct():
    for mask in range(64):
        denied = {c for index, c in enumerate("WRKFSG") if mask & (1 << index)}
        trace = direct_case(denied)
        if "W" in denied or "R" in denied:
            check(trace == ("w" if "W" in denied else "WrX"), trace, denied)
            yield trace, "skipped"
        elif "F" not in denied:
            check(trace == "WRKFX", trace, denied)
            yield trace, "queued"
        else:
            drain = "S" if "S" not in denied else "sg" if "G" in denied else "sG"
            check(trace == "WRKf" + drain + "X", trace, denied)
            yield trace, "unproved" if drain == "sg" else "drained"


def verify(work, cases):
    env = dict(os.environ, LEAN_PATH=str(work))
    (work / "MriVerification").mkdir()
    for module in ("PlanOwnership", "StreamLifetime", "SolverOrder"):
        name = f"MriVerification/{module}"
        subprocess.run(
            ["lean", "-o", work / (name + ".olean"), name + ".lean"],
            env=env,
            cwd=HERE.parent,
            check=True,
        )
    source = ["import MriVerification.SolverOrder", "open MriVerification.SolverOrder"]
    for api, trace, outcome in sorted(set(cases)):
        source.append(f'#guard {api} "{trace}" = .{outcome}')
    subprocess.run(
        ["lean", "--stdin"],
        input="\n".join(source),
        env=env,
        cwd=HERE.parent,
        text=True,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cases = [("native", *row) for row in native(work)]
        cases.extend(("direct", *row) for row in direct())
        if args.lean:
            verify(work, cases)
    print(f"{len(cases)} cases, {len(set(cases))} distinct traces, Lean={args.lean}")


if __name__ == "__main__":
    main()
