"""CUDA deployment facts for planning and diagnostics, queried once per device."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import os
import uuid
from pathlib import Path

import torch

from . import _packed, _runtime

# Stable CUdevice_attribute numbers in NVIDIA's cuda.h. A newer property
# may be unavailable to an older driver. Never convert that to a zero limit.
_ATTRIBUTES = {
    "threads_per_block": 1,
    "block_x": 2,
    "block_y": 3,
    "block_z": 4,
    "grid_x": 5,
    "grid_y": 6,
    "grid_z": 7,
    "shared_per_block": 8,
    "warp": 10,
    "registers_per_block": 12,
    "processors": 16,
    "l2_bytes": 38,
    "threads_per_sm": 39,
    "async_engines": 40,
    "shared_per_sm": 81,
    "registers_per_sm": 82,
    "shared_optin": 97,
    "blocks_per_sm": 106,
    "reserved_per_block": 111,
}
_PROPERTIES = {
    "processors": "multi_processor_count",
    "l2_bytes": "L2_cache_size",
    "threads_per_sm": "max_threads_per_multi_processor",
    "threads_per_block": "max_threads_per_block",
    "shared_per_block": "shared_memory_per_block",
    "shared_per_sm": "shared_memory_per_multiprocessor",
    "registers_per_sm": "regs_per_multiprocessor",
    "warp": "warp_size",
}


def _driver(index):
    versions = {"driver_api": None, "driver_release": None}
    try:
        # The API level can stay the same over multiple driver updates.
        versions["driver_release"] = (
            Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
        )
    except (OSError, UnicodeError, IndexError):
        pass
    values = {}
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        value, device = ctypes.c_int(), ctypes.c_int()
        if not driver.cuDriverGetVersion(ctypes.byref(value)):
            versions["driver_api"] = value.value
        # PyTorch has initialized the driver, honor its visible ordinal.
        if not driver.cuDeviceGet(ctypes.byref(device), index):
            # v2 distinguishes MIG instances. Older driver UUIDs may
            # identify the parent GPU only.
            query = getattr(driver, "cuDeviceGetUuid_v2", None)
            if query is not None:
                raw = (ctypes.c_ubyte * 16)()
                if not query(ctypes.byref(raw), device) and any(raw):
                    versions["driver_uuid"] = str(uuid.UUID(bytes=bytes(raw)))
            for name, attribute in _ATTRIBUTES.items():
                if not driver.cuDeviceGetAttribute(
                    ctypes.byref(value), attribute, device
                ):
                    values[name] = value.value
    except (OSError, AttributeError):
        pass
    return versions, values


def _loaded_versions():
    """Version queries on already loaded shared objects only (Linux PyTorch).
    Static cudart is accounted for in the build note of each line library.
    """
    versions = {"cudart": None, "cufft": None}
    if not hasattr(os, "RTLD_NOLOAD"):
        return versions
    try:
        mappings = Path("/proc/self/maps").read_text().splitlines()
    except (OSError, UnicodeError):
        return versions
    for name in versions:
        paths = {
            line.split(None, 5)[-1] for line in mappings if f"/lib{name}.so" in line
        }
        if len(paths) != 1:
            continue
        try:
            lib = ctypes.CDLL(paths.pop(), mode=os.RTLD_NOLOAD)
            get = lib.cufftGetVersion if name == "cufft" else lib.cudaRuntimeGetVersion
            value = ctypes.c_int()
            if not get(ctypes.byref(value)):
                versions[name] = value.value
        except (OSError, AttributeError):
            pass
    return versions


def _digest(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:24]


@functools.cache
def facts(index: int) -> dict:
    props = torch.cuda.get_device_properties(index)
    versions, limits = _driver(index)
    sources = {}
    for key in _ATTRIBUTES:
        if key in limits:
            sources[key] = "cuDeviceGetAttribute"
        else:
            field = _PROPERTIES.get(key)
            limits[key] = getattr(props, field, None) if field else None
            if limits[key] is not None:
                sources[key] = "torch." + field
    uid = versions.get("driver_uuid") or getattr(props, "uuid", None)
    planner = _runtime._file("call", "cpu")
    return dict(
        name=props.name,
        planner_sha256=_packed.content(planner) if planner.is_file() else None,
        architecture=f"sm_{props.major}{props.minor}",
        uuid=str(uid) if uid is not None else None,
        total_bytes=props.total_memory,
        limits=limits,
        sources=sources,
        **versions,
        torch_version=str(torch.__version__),
        torch_build=_digest(torch.__config__.show()),
        loaded=_loaded_versions(),
        torch_cuda=torch.version.cuda,
        torch_hip=torch.version.hip,
    )


def index(device):
    return torch.cuda.current_device() if device.index is None else device.index


@functools.cache
def _local(index, pid):
    """No cross-process or cross-ordinal reuse for unidentifiable devices."""
    return uuid.uuid4().hex


def arithmetic():
    """Math policy belongs to the trial, not to the underlying bandwidth."""
    matmul = torch.backends.cuda.matmul
    precision = getattr(matmul, "fp32_precision", None)
    flags = (
        "allow_fp16_accumulation",
        "allow_fp16_reduced_precision_reduction",
        "allow_fp16_reduced_precision_reduction_split_k",
        "allow_bf16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction_split_k",
    )
    return dict(
        fp32_precision=(
            precision if precision is not None else torch.get_float32_matmul_precision()
        ),
        **{key: getattr(matmul, key, None) for key in flags},
        deterministic=torch.are_deterministic_algorithms_enabled(),
        autocast_dtype=(
            str(torch.get_autocast_dtype("cuda"))
            if torch.is_autocast_enabled("cuda")
            else None
        ),
        workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"),
        torch_tf32_override=os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
    )


def identity(index):
    # Drivers and AOT builds are stable within this process. Settings that
    # affect the chosen implementation can change before a new plan.
    deployment = facts(index)
    settings = {
        key: os.getenv(key)
        for key in (
            "CUDA_FORCE_PTX_JIT",
            "CUDA_DISABLE_PTX_JIT",
            "CUDA_MODULE_LOADING",
            "CUDA_LAUNCH_BLOCKING",
            "CUDA_DEVICE_MAX_CONNECTIONS",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "MRLANG_BLOCK",
            "MRLANG_PLANES",
            "MRLANG_PLANES_HELD",
            "MRLANG_PLANES_KEPT",
            "MRLANG_STEP_INSIDE",
            "MRLANG_STRIPS",
            "MRLANG_LINES",
            "MRLANG_ANY_MOVES",
            "MRLANG_JIT",
            "MRLANG_CORE_CACHE",
            "MRLANG_LINES_FAST",
            "MRLANG_HALVES",
            "MRLANG_COMPOSED",
            "MRLANG_FIND_BLOCKS",
        )
    }
    if not deployment["uuid"]:
        settings["process_local"] = _local(index, os.getpid())
    return _digest(("cuda-target-2", deployment, _runtime.identity("cuda"), settings))


def calibration(known):
    """Exclude the timestamp. A new measurement with identical rates is reusable."""
    if not isinstance(known, dict):
        return None
    return _digest({k: v for k, v in known.items() if k != "when"})
