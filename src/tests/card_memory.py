"""Peak memory of a call, of a card and of the host, for the benchmarks."""

import ctypes
import pathlib
import threading

import torch
from mrlang import _runtime


class Taken:
    """Memory of the card that is somebody else's, as on a smaller card, until this
    object goes.  Not PyTorch's: that would be the program's own, of which a share is
    left free too (``_stream._allowed``)."""

    def __init__(self, size: int) -> None:
        self.size, self.at = max(int(size), 0), None
        if not self.size:
            return
        torch.zeros(1, device="cuda")  # so that there is a context, and current
        at, self.driver = ctypes.c_uint64(), ctypes.CDLL("libcuda.so.1")
        failed = self.driver.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(self.size))
        if failed:
            raise MemoryError(f"{self.size} bytes of the card: driver's error {failed}")
        self.at = at

    def __del__(self) -> None:
        if self.at is not None:
            self.driver.cuMemFree_v2(self.at)


def peak(f) -> tuple[float, float]:
    """MiB that ``f()`` adds at its highest: what PyTorch counts, and what is
    gone from the card, which takes in what PyTorch does not count (FFT plans,
    kernels and their temporaries, NUFFT handles).  The second is read from
    the driver over and over in a thread while ``f`` runs, so a very short
    peak can be missed, and it holds for a card nobody else uses."""
    torch.cuda.synchronize()
    _runtime.release_scratch("cuda")  # kept between calls, but taken by this one
    torch.cuda.empty_cache()
    start = torch.cuda.memory_allocated()
    free = torch.cuda.mem_get_info()[0]
    torch.cuda.reset_peak_memory_stats()
    lowest, done = [free], threading.Event()

    def watch():
        while not done.is_set():
            lowest[0] = min(lowest[0], torch.cuda.mem_get_info()[0])
            done.wait(1e-4)

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        f()
        torch.cuda.synchronize()
    finally:
        done.set()
        thread.join()
    lowest[0] = min(lowest[0], torch.cuda.mem_get_info()[0])
    counted = torch.cuda.max_memory_allocated() - start
    return counted / 2**20, (free - lowest[0]) / 2**20


def peaks(f, device: str) -> str:
    """The same as text for a line of a table; nothing on the CPU."""
    if device != "cuda":
        return ""
    f()  # kernels are loaded once, for the life of the process
    counted, taken = peak(f)
    return f"  peak {counted:.1f} MiB (card {taken:.1f})"


def host_peak(f) -> float:
    """MiB of host memory that ``f()`` adds at its highest (Linux only)."""

    def now(field):
        lines = pathlib.Path("/proc/self/status").read_text().splitlines()
        return next(int(x.split()[1]) for x in lines if x.startswith(field)) / 1024

    before = now("VmRSS")
    pathlib.Path("/proc/self/clear_refs").write_text("5")  # forget the high mark
    f()
    return now("VmHWM") - before


class Held:
    """What fills a card at its peak: PyTorch's arrays, by the lines that made them.

        with Held() as held:
            step()
        print(held)

    Where the card was too small, what it held when the last request failed."""

    def __enter__(self):
        self.before = torch.cuda.memory_allocated() / 2**20
        torch.cuda.memory._record_memory_history(max_entries=2**20, stacks="python")
        return self

    def __exit__(self, *_) -> None:
        events = torch.cuda.memory._snapshot()["device_traces"]
        torch.cuda.memory._record_memory_history(None)
        self.arrays = fullest(events[torch.cuda.current_device()])

    def __str__(self) -> str:
        lines = [f"held at the peak, MiB; {self.before:.0f} from before"]
        for (where, size), count in self.arrays[:24]:
            lines.append(f"{count} x {size / 2**20:.1f}  {where}")
        return "\n".join(lines)


def fullest(events) -> list:
    """``((where, bytes), count)`` of the arrays at the highest point of the allocator's
    ``events``, or at the last request that failed, the largest first."""
    live, now, highest, best = {}, 0, 0, {}
    failed = max(
        (i for i, e in enumerate(events) if e["action"] == "oom"), default=None
    )
    for i, event in enumerate(events):
        action, size = event["action"], event["size"]
        if action == "alloc":
            live[event["addr"]] = event
            now += size
        elif action == "free_completed" and live.pop(event["addr"], None):
            now -= size
        if i == failed or (failed is None and now > highest):
            highest, best = now, dict(live)
    counts: dict = {}
    for event in best.values():
        key = _line(event.get("frames", ())), event["size"]
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: -item[0][1] * item[1])


def _line(frames) -> str:
    """The innermost lines of mrlang, three of them, or whatever line there is."""
    ours = [f for f in frames if "mrlang/" in f["filename"]] or list(frames)
    names = (
        f"{pathlib.Path(f['filename']).name}:{f['line']} {f['name']}" for f in ours
    )
    return " < ".join(list(names)[:3]) or "?"
