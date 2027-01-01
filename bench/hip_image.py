"""Cross-compile the common MRI outline and optionally replay on ROCm (#590)."""

import argparse
import ctypes as ct
import hashlib
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

from mrlang import _compile

from bench.portable_image import opt, outline
from bench.schedule_resources import Fact, check_limits


def tool(name):
    return _compile.tool(
        name.upper().replace("-", "_").replace(".", "_"), name + "-18", name
    )


def metadata(text):
    """AMDHSA v1 metadata from LLVM. Absent register diagnostics stay unknown."""
    if text.count(".name:") != 1 or not re.search(r"\.name:\s+point_kernel\s", text):
        raise ValueError("expected one point_kernel in AMDHSA metadata")

    def get(field):
        matches = re.findall(r"^\s*\." + field + r":\s*(\d+)\s*$", text, re.M)
        if len(matches) > 1:
            raise ValueError(f"ambiguous {field}")
        return int(matches[0]) if matches else None

    return {
        k: get(k)
        for k in (
            "sgpr_count",
            "vgpr_count",
            "sgpr_spill_count",
            "vgpr_spill_count",
            "wavefront_size",
            "group_segment_fixed_size",
            "private_segment_fixed_size",
            "kernarg_segment_size",
            "max_flat_workgroup_size",
        )
    }


def build(dest, chip, n, threads):
    if not re.fullmatch("gfx[0-9][0-9a-f]{2,3}", chip):
        raise ValueError("expected one LLVM AMDGPU chip")
    llc, linker, read = map(tool, ("llc", "ld.lld", "llvm-readobj"))
    versions = [
        subprocess.check_output([p, "--version"], text=True).splitlines()[0]
        for p in (llc, linker, read)
    ]
    cpus = subprocess.check_output(
        [llc, "-mtriple=amdgcn-amd-amdhsa", "-mcpu=help"],
        stderr=subprocess.STDOUT,
        text=True,
    )
    if not re.search(r"^\s*" + chip + r"\s+-", cpus, re.M):
        raise ValueError("chip absent from this LLVM build")
    src = outline(n, threads)
    passes = [
        "--convert-complex-to-llvm",
        "--expand-strided-metadata",
        "--lower-affine",
        "--convert-scf-to-cf",
        f"--convert-gpu-to-rocdl=chipset={chip} runtime=HIP",
        "--convert-math-to-llvm",
        "--finalize-memref-to-llvm",
        "--convert-arith-to-llvm",
        "--convert-index-to-llvm",
        "--convert-cf-to-llvm",
    ]
    result = opt(src, *passes)
    # The outer module describes the host launch. Translate only the
    # outlined ROCDL module. No CUDA runtime or host code enters the image.
    body = re.fullmatch(
        r".*?\n  gpu.module @point_kernel \{\n(.*)\n  \}\n\}\s*", result, re.S
    )
    if body is None or result.count("gpu.module @") != 1:
        raise ValueError("unexpected outline")
    device = opt(body[1], "--canonicalize", "--reconcile-unrealized-casts")
    ir = subprocess.check_output(
        [tool("mlir-translate"), "--mlir-to-llvmir"], input=device, text=True
    )
    signature = re.search(r"define amdgpu_kernel void @point_kernel\(([^)]*)\)", ir)
    if (
        not signature
        or [a.split()[0] for a in signature[1].split(",")]
        != ["ptr", "ptr", "i64", "i64", "i64"] * 3
    ):
        raise ValueError("unexpected device memref ABI")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "outline.mlir").write_text(src)
    (dest / "point.ll").write_text(ir)
    image = dest / "point.hsaco"
    flags = ["-mtriple=amdgcn-amd-amdhsa", f"-mcpu={chip}", "-filetype=obj", "-O3"]
    subprocess.run([llc, *flags, "point.ll", "-o", "point.o"], cwd=dest, check=True)
    subprocess.run(
        [linker, "-shared", "--no-undefined", "point.o", "-o", image.name],
        cwd=dest,
        check=True,
    )
    notes = subprocess.check_output([read, "--notes", image], text=True)
    (dest / "notes.txt").write_text(notes)
    info = metadata(notes)
    if (
        info["kernarg_segment_size"] != 120
        or info["max_flat_workgroup_size"] != threads
    ):
        raise ValueError("unexpected kernel arguments or group size")
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    return dict(
        chip=chip,
        n=n,
        threads=threads,
        sha256=digest,
        outline_sha256=hashlib.sha256(src.encode()).hexdigest(),
        llvm_sha256=hashlib.sha256(ir.encode()).hexdigest(),
        bytes=image.stat().st_size,
        tools=versions,
        passes=passes,
        flags=flags,
        metadata=info,
    )


def limits(row):
    info, device = row["metadata"], row.get("device", {})
    facts = {
        k: Fact(v, row["sha256"], "compiled")
        for k, v in (
            ("threads", row["threads"]),
            ("group_memory", info["group_segment_fixed_size"]),
            ("sgpr", info["sgpr_count"]),
            ("vgpr", info["vgpr_count"]),
        )
    }
    for key in ("subgroup", "max_threads", "max_group_memory"):
        facts[key] = Fact(device.get(key), "ROCm device properties", "queried")
    return check_limits("hip", facts)


def run(image, row):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("live replay requires a ROCm PyTorch build and device")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.gcnArchName.split(":")[0] != row["chip"]:
        raise ValueError("wrong image for this device")
    lib = ct.CDLL("libamdhip64.so")
    ptr = ct.c_void_p

    def call(name, *args):
        rc = getattr(lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned HIP error {rc}")

    def version(name):
        number = ct.c_int()
        call(name, ct.byref(number))
        return number.value

    n, threads = row["n"], row["threads"]
    props = dict(
        name=gpu.name,
        architecture=gpu.gcnArchName,
        subgroup=gpu.warp_size,
        max_threads=getattr(gpu, "max_threads_per_block", None),
        max_group_memory=getattr(gpu, "shared_memory_per_block", None),
        driver=version("hipDriverGetVersion"),
        runtime=version("hipRuntimeGetVersion"),
    )
    row["device"] = props
    if (
        limits(row)["exceeded"]
        or props["subgroup"] != row["metadata"]["wavefront_size"]
    ):
        raise ValueError("incompatible group or wavefront")
    module, fn = ptr(), ptr()
    torch.cuda.set_device(0)
    gen = torch.Generator().manual_seed(151)
    x, w = torch.randn(2, n, dtype=torch.complex64, generator=gen)
    ref = x.cdouble() * w.cdouble()
    a, b = x.cuda(), w.cuda()
    out = torch.full((n + 2,), complex(7, -3), device="cuda", dtype=a.dtype)
    values = []
    for tensor in (a, b, out[1:-1]):
        values.extend(
            [
                ptr(tensor.data_ptr()),
                ptr(tensor.data_ptr()),
                ct.c_int64(0),
                ct.c_int64(n),
                ct.c_int64(1),
            ]
        )
    args = (ptr * len(values))(*(ct.addressof(v) for v in values))
    call("hipModuleLoad", ct.byref(module), str(image).encode())
    try:
        call("hipModuleGetFunction", ct.byref(fn), module, b"point_kernel")
        if hasattr(lib, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"):
            count = ct.c_int()
            call(
                "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
                ct.byref(count),
                fn,
                threads,
                ct.c_size_t(0),
            )
            if count.value <= 0:
                raise RuntimeError("no resident group")
            props["resident_groups"] = count.value
        stream = ptr(torch.cuda.current_stream().cuda_stream)
        times = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        for _ in range(10):
            start = time.perf_counter_ns()
            call(
                "hipModuleLaunchKernel",
                fn,
                (n + threads - 1) // threads,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                args,
                None,
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter_ns() - start)
        row.update(
            allocated_peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        )
        got = out.cpu()
        if (
            not (got[[0, -1]] == complex(7, -3)).all()
            or not torch.equal(a.cpu(), x)
            or not torch.equal(b.cpu(), w)
        ):
            raise RuntimeError("modified guard or input")
        err = float((got[1:-1].cdouble() - ref).norm() / ref.norm())
        if not err < 2e-6:
            raise RuntimeError(f"relative error {err}")
        row.update(
            relative_l2=err,
            cold_ns=times[0],
            median_ns=statistics.median(times[1:]),
            warm_ns=times[1:],
        )
    finally:
        call("hipModuleUnload", module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--chip", required=True)
    parser.add_argument("--n", type=int, default=527)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    row = build(args.dest, args.chip, args.n, args.threads)
    if args.device:
        run(args.dest / "point.hsaco", row)
    row["limits"] = limits(row)
    text = json.dumps(row, indent=2, allow_nan=False)
    (args.dest / "evidence.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
