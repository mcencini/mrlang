"""Where the time of a piece of work goes: by the kernels and copies of a card, with the
time in which the card waits for the host, or by PyTorch's operators on a processor.

    with Where() as where:
        step()
    print(where)
"""

import collections
import json
import os
import re
import tempfile
import time

import torch

CONVOLUTIONS = re.compile(r"conv|mkldnn|xmma|fprop|bprop|bpropi|wgrad|dgrad", re.I)
NORMS = re.compile(r"norm|pull_groups|moments", re.I)
OURS = re.compile(r"_[A-Z]|mrlang")  # autograd functions of ours, around our kernels
OPERATORS = 14  # as many lines as are worth reading
SHORT = 20  # microseconds between two kernels that say nothing


def kind(name: str, op: str) -> str:
    """Of a kernel ``name`` that PyTorch's operator ``op`` started, or none."""
    if CONVOLUTIONS.search(op) or CONVOLUTIONS.search(name):
        return "convolutions"
    if NORMS.search(op) or NORMS.search(name):
        return "norms"
    if not op or OURS.match(op):
        return "encodings, solves and patches"
    return "rest of the network"


class Where:
    """Synchronizes the card at both ends.  A trace is large: take one step of it.

    ``shapes``: that many lines, each for one operator and one size of its arrays."""

    def __init__(self, shapes: int = 0) -> None:
        self.shapes = shapes
        self.card = torch.cuda.is_available() and torch.cuda.is_initialized()

    def __enter__(self):
        kinds = torch.profiler.ProfilerActivity
        which = [kinds.CPU, kinds.CUDA] if self.card else [kinds.CPU]
        self.record = torch.profiler.profile(activities=which, record_shapes=self.shapes > 0)  # fmt: skip # noqa: E501
        if self.card:
            torch.cuda.synchronize()
        self.record.__enter__()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *raised) -> None:
        if self.card:
            torch.cuda.synchronize()
        self.took = time.perf_counter() - self.start
        self.record.__exit__(*raised)
        (self._of_card if self.card else self._of_processor)()
        del self.record

    def _of_processor(self) -> None:
        self.kinds, self.names = collections.Counter(), collections.Counter()
        self.calls = collections.Counter()
        for e in self.record.key_averages(group_by_input_shape=self.shapes > 0):
            s = e.self_cpu_time_total / 1e6
            self.kinds[kind("", e.key)] += s
            name = e.key + (f" {sizes(e.input_shapes)}" if self.shapes else "")
            self.names[name] += s
            self.calls[name] += e.count
        self.kinds["outside of any operator"] = self.took - self.kinds.total()

    def _of_card(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "trace.json")
            self.record.export_chrome_trace(path)
            with open(path) as f:
                events = json.load(f)["traceEvents"]
        self.read(events)

    def read(self, events: list[dict]) -> None:
        """Sums over the events of a trace of PyTorch's profiler (times in us)."""
        ops, spans, given, starts = {}, [], {}, []
        self.kinds, self.names = collections.Counter(), collections.Counter()
        self.calls = collections.Counter()
        for e in events:
            if e.get("cat") == "cpu_op":
                ops[e["args"].get("External id")] = e["name"]
                given[e["args"].get("External id")] = e["args"].get("Input Dims")
        for e in events:
            what = e.get("cat")
            if what not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            s, name = e["dur"] / 1e6, e["name"]
            op = ops.get(e["args"].get("External id"), "")
            spans.append((e["ts"], e["ts"] + e["dur"], what == "kernel"))
            name = re.sub(r"\(.*|<.*", "", name.replace("(anonymous namespace)::", ""))
            self.kinds[kind(name, op) if what == "kernel" else "copies"] += s
            line = f"{op or 'mrlang'}: {name}"
            if self.shapes:
                line = f"{line[:70]} {sizes(given.get(e['args'].get('External id')))}"
            self.names[line] += s
            self.calls[line] += 1
            starts.append((e["ts"], e["ts"] + e["dur"], line))
        end = None  # what the card had to wait for, longest in sum first
        self.waits, self.often = collections.Counter(), collections.Counter()
        for a, b, line in sorted(starts):
            if end is not None and a - end > SHORT:
                self.waits[line] += (a - end) / 1e6
                self.often[line] += 1
            end = b if end is None else max(end, b)
        # Copies run beside kernels, and kernels of two streams side by side.
        busy = covered((a, b) for a, b, runs in spans if runs) / 1e6
        either = covered((a, b) for a, b, _ in spans) / 1e6
        self.kinds["copies that nothing runs beside"] = either - busy
        self.kinds["card idle"] = self.took - either

    def __str__(self) -> str:
        lines = [f"{self.took:.2f} s in all", "| what | s | share |", "|---|---|---|"]
        for name, s in self.kinds.most_common():
            lines.append(f"| {name} | {s:.2f} | {100 * s / self.took:.0f} % |")
        lines += ["| the longest | times | s |", "|---|---|---|"]
        for name, s in self.names.most_common(self.shapes or OPERATORS):
            lines.append(f"| {name[:150]} | {self.calls[name]} | {s:.2f} |")
        waits = getattr(self, "waits", None)
        if waits:
            lines += [f"| idle for more than {SHORT} us before | times | s |", "|---|---|---|"]  # fmt: skip # noqa: E501
            for name, s in waits.most_common(self.shapes // 2 or OPERATORS):
                lines.append(f"| {name[:150]} | {self.often[name]} | {s:.3f} |")
        return "\n".join(lines)


def sizes(shapes) -> str:
    """The arrays among an operator's arguments, as 16x32x8x8x8."""
    return ", ".join(
        "x".join(map(str, s)) for s in shapes or () if s and not isinstance(s[0], list)
    )


def covered(spans) -> float:
    """The length of the union of intervals."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total
