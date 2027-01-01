"""One complex diagonal through the common GPU outline (#590)."""

import subprocess

from mrlang import _compile


def opt(text, *passes):
    executable = _compile.tool("MRLANG_OPT", "build/compiler/mrlang-opt", "mrlang-opt")
    return subprocess.check_output([executable, *passes], input=text, text=True)


def outline(n=527, threads=256, *, normal=False):
    """Fixed extents allow the device image to stand alone without a host ABI."""
    if not all(
        isinstance(v, int) and not isinstance(v, bool) for v in (n, threads)
    ) or not (0 < n <= 2**30 and 0 < threads <= 1024):
        raise ValueError("invalid static extent or tile")
    elem = "complex<f32>"
    t = f"tensor<{n}x{elem}>"
    m = t.replace("tensor", "memref")
    op = f"!mri.linop<{t} -> {t}>"
    # The forward product is commutative. Its normal also checks which
    # input is the operator, and exercises fusion through an adjoint.
    apply = f"%y = mri.apply %a, %x : {op}, {t}"
    if normal:
        apply = f"""%h = mri.adjoint %a : {op}
  %u = mri.apply %a, %x : {op}, {t}
  %y = mri.apply %h, %u : {op}, {t}"""
    text = f"""func.func @point(%xi: {m}, %wi: {m}, %yi: {m}) {{
  %x = bufferization.to_tensor %xi restrict : {m}
  %w = bufferization.to_tensor %wi restrict : {m}
  %a = mri.multiply %w : {t} as {op}
  {apply}
  bufferization.materialize_in_destination %y in restrict writable %yi
    : ({t}, {m}) -> ()
  return
}}
"""
    # End before the CUDA-specific launch descriptor. Sink launch
    # constants so that only the three buffers are kernel arguments.
    shared = []
    for p in _compile._CUDA[0]:
        if p == "--gpu-kernel-outlining":
            break
        if p.startswith("--scf-parallel-loop-tiling="):
            p = (
                f"--scf-parallel-loop-tiling=parallel-loop-tile-sizes={threads} "
                "no-min-max-bounds=true"
            )
        if not p.startswith("--mri-lower-to-runtime"):
            shared.append(p)
    return opt(
        text,
        "--canonicalize",
        "--mri-lower-to-linalg",
        "--mri-share-places",
        *_compile._FRONT,
        *shared,
        "--canonicalize",
        "--gpu-launch-sink-index-computations",
        "--gpu-kernel-outlining",
    )
