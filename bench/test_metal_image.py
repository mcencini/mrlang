"""Offline and synthetic tests. No Mac or Apple device is queried here."""

import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from bench import metal_image as metal


def test_pipeline_facts_are_separate_from_advisory_working_set():
    device = SimpleNamespace(
        maxThreadsPerThreadgroup=lambda: SimpleNamespace(width=512),
        maxThreadgroupMemoryLength=lambda: 32768,
        recommendedMaxWorkingSetSize=lambda: 2**33,
        hasUnifiedMemory=lambda: True,
        name=lambda: "fixture",
    )
    pso = SimpleNamespace(
        threadExecutionWidth=lambda: 16, maxTotalThreadsPerThreadgroup=lambda: 256
    )
    result = metal.resources(device, pso, 320)
    assert result["unified"] is True
    assert result["facts"]["subgroup"]["value"] == 16
    assert result["limits"]["unknown"] == ["workspace", "group_memory"]
    assert result["limits"]["exceeded"] == ["threads"]
    pso.staticThreadgroupMemoryLength = lambda: 32784
    result = metal.resources(device, pso, 128)
    assert result["limits"]["exceeded"] == ["group_memory"]


def test_versioned_metal_feedback_keeps_warnings_and_failures():
    report = dict(schema=metal.SCHEMA, feedback=[])
    issue = SimpleNamespace(
        domain=lambda: "MTLLibraryErrorDomain",
        code=lambda: 3,
        localizedDescription=lambda: "synthetic diagnostic",
    )
    lib = object()
    assert metal._built(report, "source", (lib, issue)) is lib
    with pytest.raises(RuntimeError, match="pipeline"):
        metal._built(report, "pipeline", (None, issue))
    assert json.loads(json.dumps(report)) == dict(
        schema="metal-diagonal-v1",
        feedback=[
            dict(
                stage=stage,
                success=success,
                domain="MTLLibraryErrorDomain",
                code=3,
                message="synthetic diagnostic",
            )
            for stage, success in [("source", True), ("pipeline", False)]
        ],
    )


@pytest.mark.parametrize(
    ("n", "threads", "normal"), [(527, 128, False), (1049, 64, False), (527, 128, True)]
)
def test_generated_metal_on_host(tmp_path, n, threads, normal):
    tools = [
        os.getenv("MRLANG_OPT", "build/compiler/mrlang-opt"),
        os.getenv(
            "MLIR_TRANSLATE", shutil.which("mlir-translate-18") or "mlir-translate"
        ),
        "spirv-cross",
        "spirv-val",
        "c++",
    ]
    if any(not shutil.which(tool) for tool in tools):
        pytest.skip("needs mrlang-opt, LLVM 18, SPIRV-Tools, SPIRV-Cross and C++20")
    image = metal.build(tmp_path, n, threads, normal=normal)
    assert metal.load(tmp_path)[0] == image
    # Compile the actual emitted pointwise expression as host C++ with
    # Metal's two aggregate types and explicit synthetic grid coordinates.
    # This cannot validate the Apple compiler, API, ABI or scheduling.
    (tmp_path / "metal_stdlib").write_text(
        """
#define kernel
#define device
namespace metal {
using uint=unsigned;
struct float2 { float x,y; };
struct uint3 { uint x,y,z; };
}
"""
    )
    (tmp_path / "simd").mkdir()
    (tmp_path / "simd" / "simd.h").write_text("")
    (tmp_path / "main.cpp").write_text(
        """
#include <complex>
#include "point.metal"
template<class B> int exercise(void (*run)(B&, B&, B&, uint3, uint3)) {
  static_assert(sizeof(B)==8*N);
  B a{}, b{}, c{};
  for (int i=0;i<N;i++) {
    a._m0[i]={float(i-19)/37, float(3-i)/31};
    b._m0[i]={float(7-i)/23, float(2*i+1)/83};
  }
  for(unsigned i=0;i<(N+T-1)/T*T;i++)
    run(a,b,c,{i%T,0,0},{i/T,0,0});
  auto z=[](float2 t){return std::complex<double>(t.x,t.y);};
  double diff=0,base=0;
  for(int i=0;i<N;i++) {
    auto want=z(a._m0[i])*z(b._m0[i]);
    if (NORMAL) want=z(a._m0[i])*std::norm(z(b._m0[i]));
    diff+=std::norm(want-z(c._m0[i]));
    base+=std::norm(want);
  }
  return !(diff<=4e-12*base);
}
int main() {return exercise(point_kernel);}
"""
    )
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-Wno-attributes",
            "-I.",
            f"-DN={n}",
            f"-DT={threads}",
            f"-DNORMAL={int(normal)}",
            "main.cpp",
            "-o",
            "check",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([tmp_path / "check"], check=True)
    manifest = tmp_path / "image.json"
    manifest.write_text(json.dumps(dict(image, n=n - 1)))
    with pytest.raises(ValueError, match="metadata"):
        metal.load(tmp_path)
    manifest.write_text(json.dumps(image))
    with (tmp_path / "point.metal").open("a") as out:
        out.write("// another variant")
    with pytest.raises(ValueError, match="matching"):
        metal.load(tmp_path)


@pytest.mark.parametrize("n", [19, 24])
def test_host_dispatch_and_calibration_record(tmp_path, monkeypatch, n):
    """Synchronous stand-ins for the PyObjC selectors used at submission."""
    import contextlib
    import sys

    import numpy as np

    threads = 8
    image = dict(n=n, threads=threads, normal=n == 24, id="fixture")
    monkeypatch.setattr(metal, "load", lambda _: (image, "generated"))
    monkeypatch.setattr(metal.subprocess, "check_output", lambda *a, **kw: "fixture OS")
    monkeypatch.setattr(metal.platform, "version", lambda: "fixture runtime")
    bound = {}

    corrupt = False

    def submit(groups, local):
        assert groups == (3, 1, 1) and local == (threads, 1, 1)
        x, w, y = (np.frombuffer(bound[i].data, np.complex64) for i in range(3))
        y[:n] = x[:n] * w[:n]
        if image["normal"]:
            y[:n] *= w[:n].conj()
        if corrupt:
            x[-1] = 0

    def buffer(size, mode):
        data = bytearray(size)
        return SimpleNamespace(
            data=data,
            contents=lambda: SimpleNamespace(as_buffer=lambda n: memoryview(data)[:n]),
        )

    def nothing(*args):
        pass

    encoder = SimpleNamespace(
        setComputePipelineState_=nothing,
        endEncoding=nothing,
        setBuffer_offset_atIndex_=lambda b, off, i: bound.update({i: b}),
        dispatchThreadgroups_threadsPerThreadgroup_=submit,
    )
    command = SimpleNamespace(
        computeCommandEncoder=lambda: encoder,
        commit=nothing,
        waitUntilCompleted=nothing,
        status=lambda: 4,
        GPUStartTime=lambda: 0.001,
        GPUEndTime=lambda: 0.001002,
    )
    lib = SimpleNamespace(newFunctionWithName_=lambda _: object())
    pipeline = SimpleNamespace(
        threadExecutionWidth=lambda: 4, maxTotalThreadsPerThreadgroup=lambda: 16
    )
    device = SimpleNamespace(
        name=lambda: "fixture",
        registryID=lambda: 77,
        newLibraryWithSource_options_error_=lambda *a: (lib, None),
        newComputePipelineStateWithFunction_error_=lambda *a: (pipeline, None),
        maxThreadsPerThreadgroup=lambda: SimpleNamespace(width=32),
        maxThreadgroupMemoryLength=lambda: 8192,
        newCommandQueue=lambda: SimpleNamespace(commandBuffer=lambda: command),
        newBufferWithLength_options_=buffer,
    )
    options = SimpleNamespace(setLanguageVersion_=nothing, setFastMathEnabled_=nothing)
    bridge = SimpleNamespace(
        MTLCreateSystemDefaultDevice=lambda: device,
        MTLCompileOptions=SimpleNamespace(
            alloc=lambda: SimpleNamespace(init=lambda: options)
        ),
        MTLResourceStorageModeShared=0,
        MTLLanguageVersion2_1=513,
        MTLCommandBufferStatusCompleted=4,
    )
    monkeypatch.setitem(sys.modules, "Metal", bridge)
    monkeypatch.setitem(
        sys.modules,
        "objc",
        SimpleNamespace(autorelease_pool=contextlib.nullcontext, __version__="fixture"),
    )
    report = {}
    metal.run(tmp_path, 3, report)
    assert report["command_gpu_ns"]["median"] == 2000
    assert report["relative_l2"] < 2e-6
    assert report["buffer_bytes"] == max(n + 1, 24) * 24
    assert report["key"][1] == "metal"
    assert report["resources"]["unified"] is None

    assert report["warm_gpu_ns"] == [2000] * 3
    assert len(report["warm_ns"]) == 3
    corrupt = True
    with pytest.raises(RuntimeError, match="modified Metal input"):
        metal.run(tmp_path, 3, {})
