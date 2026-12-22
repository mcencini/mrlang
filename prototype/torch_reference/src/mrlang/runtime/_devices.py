"""Device discovery and capability probing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

__all__ = ["DeviceInfo", "devices", "default_device", "probe"]


@dataclass(frozen=True)
class DeviceInfo:
    """What one PyTorch device can do, as measured by :func:`probe`.

    Attributes
    ----------
    name : str
        PyTorch device string, e.g. ``"cuda:0"`` or ``"mps"``.
    kind : str
        ``"cpu"``, ``"cuda"``, ``"mps"`` or ``"xpu"``.
    vendor : str
        ``"cpu"``, ``"nvidia"``, ``"amd"``, ``"apple"`` or ``"intel"``.
    description : str
        Hardware name when PyTorch reports one.
    complex64, float64, fft, scatter : bool
        Whether single precision complex arithmetic, double precision,
        complex FFT and ``index_add`` ran correctly on a tiny tensor.
    errors : dict
        Probe name to the error message, for the probes that failed.
    """

    name: str
    kind: str
    vendor: str
    description: str = ""
    complex64: bool = False
    float64: bool = False
    fft: bool = False
    scatter: bool = False
    errors: dict = field(default_factory=dict, compare=False)

    @property
    def usable(self) -> bool:
        """Enough for every mrlang operator: complex64, FFT and scatter."""
        return self.complex64 and self.fft and self.scatter

    def to_dict(self) -> dict:
        out = asdict(self)
        out["usable"] = self.usable
        return out


def _probe_complex(device):
    a = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex64, device=device)
    got = (a * a.conj()).real.sum().item()
    assert abs(got - 15.0) < 1e-4


def _probe_float64(device):
    a = torch.tensor([1.0, 1e-12], dtype=torch.float64, device=device)
    assert a.sum().item() != 1.0


def _probe_fft(device):
    a = torch.zeros(8, dtype=torch.complex64, device=device)
    a[1] = 1.0
    f = torch.fft.fftn(a, dim=(-1,))
    back = torch.fft.ifftn(f, dim=(-1,))
    assert abs(f.abs().sum().item() - 8.0) < 1e-3
    assert (back - a).abs().max().item() < 1e-5


def _probe_scatter(device):
    out = torch.zeros(4, 2, dtype=torch.float32, device=device)
    idx = torch.tensor([0, 0, 3], device=device)
    val = torch.ones(3, 2, dtype=torch.float32, device=device)
    out = out.index_add(0, idx, val)
    assert abs(out.sum().item() - 6.0) < 1e-5
    assert abs(out[0, 0].item() - 2.0) < 1e-5


_PROBES = {
    "complex64": _probe_complex,
    "float64": _probe_float64,
    "fft": _probe_fft,
    "scatter": _probe_scatter,
}


def probe(device) -> DeviceInfo:
    """Run the capability probes on ``device`` and report the outcome."""
    device = torch.device(device)
    kind = device.type
    vendor, description = "cpu", ""
    if kind == "cuda":
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        try:
            description = torch.cuda.get_device_name(device)
        except Exception:  # pragma: no cover - depends on the driver
            description = ""
    elif kind == "mps":
        vendor = "apple"
    elif kind == "xpu":
        vendor = "intel"
        try:
            description = torch.xpu.get_device_name(device)
        except Exception:  # pragma: no cover - depends on the driver
            description = ""
    results, errors = {}, {}
    for name, fn in _PROBES.items():
        try:
            fn(device)
            results[name] = True
        except Exception as exc:  # a failed probe is an answer, not an error
            results[name] = False
            errors[name] = f"{type(exc).__name__}: {exc}".splitlines()[0][:200]
    return DeviceInfo(
        name=str(device),
        kind=kind,
        vendor=vendor,
        description=description,
        errors=errors,
        **results,
    )


def _candidates() -> list[str]:
    names = ["cpu"]
    if torch.cuda.is_available():
        names += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        names.append("mps")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        names += [f"xpu:{i}" for i in range(xpu.device_count())]
    return names


_CACHE: dict[str, DeviceInfo] = {}


def devices(refresh: bool = False) -> list[DeviceInfo]:
    """Probe every device PyTorch reports as available.

    Results are cached for the life of the process; pass ``refresh=True``
    to probe again.
    """
    out = []
    for name in _candidates():
        if refresh or name not in _CACHE:
            _CACHE[name] = probe(name)
        out.append(_CACHE[name])
    return out


def default_device() -> torch.device:
    """The first usable accelerator, or the CPU when there is none."""
    infos = devices()
    for info in infos:
        if info.kind != "cpu" and info.usable:
            return torch.device(info.name)
    return torch.device("cpu")
