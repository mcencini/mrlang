"""Devices and kernel selection.

mrlang computes with PyTorch tensors, so it runs wherever PyTorch has a
device: CPU, NVIDIA (``cuda``), AMD (``cuda`` in a ROCm build of PyTorch),
Apple Metal (``mps``) and Intel GPUs (``xpu``).  Devices differ in what they
implement (float64, complex numbers, FFT), so :func:`devices` *probes* each
one instead of assuming.

Operators with a device-specific fast implementation look it up in the
kernel registry (:func:`register_kernel`); the portable PyTorch kernel is the
fallback everywhere.
"""

from ._devices import DeviceInfo, default_device, devices, probe
from ._registry import kernels, register_kernel, select_kernel

__all__ = [
    "DeviceInfo",
    "devices",
    "default_device",
    "probe",
    "register_kernel",
    "select_kernel",
    "kernels",
]
