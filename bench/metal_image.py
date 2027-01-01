"""Generated complex MRI diagonal through SPIR-V and Metal (#590).

On a compiler host with LLVM 18, mrlang-opt, spirv-val and spirv-cross:

    export PYTHONPATH=$PWD/src
    python -m bench.metal_image build /tmp/diagonal --n 527 --threads 128

Copy the directory (point.metal and image.json suffice) to the same checkout
on a Mac with Metal 2.1, numpy and pyobjc-framework-Metal. No compiler from
the checkout is needed there. Run on a quiet machine:

    python -m bench.metal_image run /tmp/diagonal --repeat 31 > metal-report.json

Repeat with --normal for the composed adjoint check,
then for --n 1048589 and different --threads values in separate directories.
Require a completed command, unchanged inputs, intact tail and relative L2 <= 2e-6 vs
complex128. Compare warmed medians and ranges on the same Mac. GPU times
are whole command buffers. Effective payload rate is not memory bandwidth.
Neither a unified address space nor a recommended working set is a hard
workspace bound. This measures a generated operation, not a Metal runtime
for general MRI programs. An offline build is not hardware evidence.
"""

import argparse
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from bench.schedule_resources import Fact, check_limits, evidence_key

SCHEMA = "metal-diagonal-v1"
FLAGS = ["--msl", "--msl-version", "20100", "--msl-decoration-binding"]


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _module(text, kind):
    start = f"  {kind}.module "
    if text.count(start) != 1:
        raise ValueError(f"expected a single {kind} module")
    first = text.index(start)
    return text[first : text.index("\n  }", first) + 4]


def build(folder, n, threads, *, normal=False):
    from mrlang import _compile

    from bench.portable_image import opt, outline

    gpu = opt(
        outline(n, threads, normal=normal),
        "--lower-affine",
        "--canonicalize",
        "--convert-complex-to-spirv",
    )
    body = _module(gpu, "gpu")
    size = f"{threads}, 1, 1"
    if (
        f"gpu.known_block_size = array<i32: {size}>" not in body
        or body.count("gpu.func ") != 1
    ):
        raise ValueError("unexpected launch dimensions or entry count")
    # LLVM 18 lowers complex arithmetic to pairs. Carry this same type
    # through the three storage buffers and fold the resulting identity casts.
    body = body.replace("complex<f32>", "vector<2xf32>").replace(
        "kernel attributes {",
        "kernel attributes {spirv.entry_point_abi = "
        f"#spirv.entry_point_abi<workgroup_size = [{size}]>, ",
        1,
    )
    target = (
        "#spirv.target_env<#spirv.vce<v1.0, [Shader], "
        "[SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>"
    )
    result = opt(
        "module attributes {gpu.container_module, spirv.target_env = "
        + target
        + "} {\n"
        + body
        + "\n}",
        "--canonicalize",
        "--convert-gpu-to-spirv",
        "--spirv-lower-abi-attrs",
        "--spirv-update-vce",
    )
    folder.mkdir(parents=True, exist_ok=True)
    spv = folder / "point.spv"
    translate = _compile.tool("MLIR_TRANSLATE", "mlir-translate-18", "mlir-translate")
    subprocess.run(
        [translate, "--no-implicit-module", "--serialize-spirv", "-o", spv],
        input=_module(result, "spirv"),
        text=True,
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.0", spv], check=True)
    shader = subprocess.check_output(["spirv-cross", spv, *FLAGS])
    if b"kernel void point_kernel(" not in shader or any(
        shader.count(f"[[buffer({i})]]".encode()) != 1 for i in range(3)
    ):
        raise ValueError("unexpected Metal binding layout")
    (folder / "point.metal").write_bytes(shader)
    tools = [
        _compile.tool("MRLANG_OPT", "build/compiler/mrlang-opt", "mrlang-opt"),
        translate,
        "spirv-cross",
        "spirv-val",
    ]
    hashes = {}
    for tool in tools:
        with open(shutil.which(tool), "rb") as f:
            identity = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                identity.update(chunk)
            hashes[Path(tool).name] = identity.hexdigest()
    image = dict(
        schema=SCHEMA,
        n=n,
        threads=threads,
        flags=FLAGS,
        tools=hashes,
        outline=_digest(gpu.encode()),
        spirv=_digest(spv.read_bytes()),
        msl=_digest(shader),
    )
    if normal:
        image["normal"] = True
    image["id"] = _digest(json.dumps(image, sort_keys=True).encode())
    (folder / "image.json").write_text(json.dumps(image, indent=2))
    return image


def load(folder):
    image = json.loads((folder / "image.json").read_text())
    shader = (folder / "point.metal").read_bytes()
    identity = image.pop("id")
    if _digest(json.dumps(image, sort_keys=True).encode()) != identity:
        raise ValueError("launch metadata changed")
    image["id"] = identity
    if (
        image["schema"] != SCHEMA
        or not isinstance(image.get("normal", False), bool)
        or image["msl"] != _digest(shader)
        or image["flags"] != FLAGS
    ):
        raise ValueError("not a matching Metal image")
    if any(
        not isinstance(image[k], int)
        or isinstance(image[k], bool)
        or not 0 < image[k] <= cap
        for k, cap in (("n", 2**30), ("threads", 1024))
    ):
        raise ValueError("invalid shape or thread count")
    return image, shader.decode()


def _query(obj, name):
    method = getattr(obj, name, None)
    return method() if method is not None else None


def resources(device, pipeline, threads):
    width = device.maxThreadsPerThreadgroup().width
    maximum = min(width, pipeline.maxTotalThreadsPerThreadgroup())
    shared = _query(pipeline, "staticThreadgroupMemoryLength")
    facts = dict(
        threads=Fact(threads, "outlined block width", "declared"),
        subgroup=Fact(
            pipeline.threadExecutionWidth(), "threadExecutionWidth", "queried"
        ),
        max_threads=Fact(
            maximum,
            "device width and pipeline maxTotalThreadsPerThreadgroup",
            "queried",
        ),
        max_group_memory=Fact(
            device.maxThreadgroupMemoryLength(), "maxThreadgroupMemoryLength", "queried"
        ),
        group_memory=Fact(
            shared, "staticThreadgroupMemoryLength, no dynamic allocations", "queried"
        ),
    )
    return dict(
        name=device.name(),
        registry_id=_query(device, "registryID"),
        unified=_query(device, "hasUnifiedMemory"),
        recommended_working_set=_query(device, "recommendedMaxWorkingSetSize"),
        max_buffer=_query(device, "maxBufferLength"),
        facts={k: asdict(v) for k, v in facts.items()},
        limits=check_limits("metal", facts),
    )


def _built(report, stage, result):
    obj, error = result
    feedback = dict(stage=stage, success=obj is not None)
    if error is not None:
        feedback.update(
            domain=error.domain(),
            code=error.code(),
            message=error.localizedDescription(),
        )
    report["feedback"].append(feedback)
    if obj is None:
        raise RuntimeError(f"Metal {stage} failed")
    return obj


def _measurements(values):
    return dict(
        median=statistics.median(values), minimum=min(values), maximum=max(values)
    )


def run(folder, repeat, report):
    import Metal
    import numpy as np
    import objc

    image, shader = load(folder)
    n, threads = image["n"], image["threads"]
    if repeat < 1:
        raise ValueError("expected at least one measured call")
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        raise RuntimeError("no Metal device")
    os_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    report.update(image=image, macos=os_build, device=device.name(), feedback=[])
    options = Metal.MTLCompileOptions.alloc().init()
    options.setLanguageVersion_(Metal.MTLLanguageVersion2_1)
    options.setFastMathEnabled_(False)
    start = time.perf_counter_ns()
    lib = _built(
        report,
        "source",
        device.newLibraryWithSource_options_error_(shader, options, None),
    )
    function = lib.newFunctionWithName_("point_kernel")
    if function is None:
        raise RuntimeError("missing entry point")
    pipeline = _built(
        report,
        "pipeline",
        device.newComputePipelineStateWithFunction_error_(function, None),
    )
    info = resources(device, pipeline, threads)
    report.update(build_ns=time.perf_counter_ns() - start, resources=info)
    if info["limits"]["exceeded"]:
        raise RuntimeError("launch exceeds a queried limit")
    groups = math.ceil(n / threads)
    count = max(n + 1, groups * threads)  # retain a guard for exact tiles too
    size = count * 8
    if info["max_buffer"] is not None and size > info["max_buffer"]:
        raise MemoryError("exceeds maxBufferLength")
    queue = device.newCommandQueue()
    buffers = [
        device.newBufferWithLength_options_(size, Metal.MTLResourceStorageModeShared)
        for _ in range(3)
    ]
    if queue is None or any(b is None for b in buffers):
        raise MemoryError("queue or buffer unavailable")
    x, w, out = (
        np.frombuffer(b.contents().as_buffer(size), dtype=np.complex64) for b in buffers
    )
    rng = np.random.default_rng(590)
    x[:] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    w[:] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    out[:] = complex(19, 31)
    weight = w[:n].astype(np.complex128)
    if image.get("normal"):
        weight = np.abs(weight) ** 2
    expected = x[:n].astype(np.complex128) * weight
    del weight
    inputs = _digest(x), _digest(w)
    elapsed, gpu = [], []
    for i in range(repeat + 1):
        with objc.autorelease_pool():
            start = time.perf_counter_ns()
            command = queue.commandBuffer()
            encoder = command.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline)
            for index, buf in enumerate(buffers):
                encoder.setBuffer_offset_atIndex_(buf, 0, index)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                (groups, 1, 1), (threads, 1, 1)
            )
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            wall = time.perf_counter_ns() - start
            if command.status() != Metal.MTLCommandBufferStatusCompleted:
                raise RuntimeError(str(command.error()))
            if i:
                elapsed.append(wall)
                a, b = _query(command, "GPUStartTime"), _query(command, "GPUEndTime")
                if a is not None and b is not None and b > a:
                    gpu.append(round((b - a) * 1e9))
            else:
                report["cold_ns"] = wall
    if inputs != (_digest(x), _digest(w)):
        raise RuntimeError("modified Metal input")
    error = float(np.linalg.norm(out[:n] - expected) / np.linalg.norm(expected))
    if not error <= 2e-6 or not np.all(out[n:] == complex(19, 31)):
        raise RuntimeError(f"wrong value or tail, relative L2 {error}")
    report.update(
        relative_l2=error,
        buffer_bytes=size * 3,
        wall_ns=_measurements(elapsed),
        warm_ns=elapsed,
        warm_gpu_ns=gpu,
        command_gpu_ns=_measurements(gpu) if len(gpu) == repeat else None,
        payload_bytes_per_wall_second=round(24 * n * 1e9 / statistics.median(elapsed)),
        repeat=repeat,
        groups=groups,
    )
    if info["registry_id"] is not None:
        report["key"] = evidence_key(
            backend="metal",
            architecture=info["name"],
            device=str(info["registry_id"]),
            compiler="Metal runtime " + os_build,
            driver=os_build,
            runtime=platform.version() + " / objc " + str(objc.__version__),
            flags=[*FLAGS, "fast-math=off"],
            variant=image["id"],
            calibration=_digest(json.dumps([elapsed, gpu]).encode()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    create = commands.add_parser("build")
    create.add_argument("folder", type=Path)
    create.add_argument("--n", type=int, default=527)
    create.add_argument("--threads", type=int, default=128)
    create.add_argument("--normal", action="store_true")
    actual = commands.add_parser("run")
    actual.add_argument("folder", type=Path)
    actual.add_argument("--repeat", type=int, default=31)
    args = p.parse_args()
    if args.action == "build":
        print(
            json.dumps(
                build(args.folder, args.n, args.threads, normal=args.normal), indent=2
            )
        )
    else:
        report = {"schema": SCHEMA}
        try:
            run(args.folder, args.repeat, report)
        except Exception as exc:
            print(json.dumps(dict(report, error=str(exc)), indent=2))
            raise
        print(json.dumps(report, indent=2, allow_nan=False))
