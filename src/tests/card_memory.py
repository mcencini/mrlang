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
