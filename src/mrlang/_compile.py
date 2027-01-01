"""Compiling operator forms to kernels.

This runs when the kernel libraries are built (``tools/build_kernels.py``,
at wheel-build time), not on the user's machine: a normal installation loads
finished libraries and contains no compiler.  The one exception is the
opt-in ``MRLANG_JIT=1``, which compiles a form the shipped catalog lacks.

The compiler is the ``mrlang-opt`` driver with ``mlir-translate`` and
``clang`` from LLVM 18 behind it.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import os
import pathlib
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
#: Bump when the pipelines below or the compiler change what they produce.
PIPELINE_VERSION = "13"


class CompileError(RuntimeError):
    """An operator form could not be compiled, or the compiler is not installed."""


class NotOneKernel(CompileError):
    """A form that the compiler has no kernel for: it takes several steps."""


def symbol(text: str, even: bool) -> str:
    """The name of the kernel for a form.  ``even``: compiled on the promise
    that centered FFTs only see even sizes (centering folded into passes)."""
    even = even and "centered" in text  # the promise only matters to centered FFTs
    key = f"{PIPELINE_VERSION}\0{int(even)}\0{text}".encode()
    return "mrlang_k_" + hashlib.sha256(key).hexdigest()[:20]


def tool(env: str, *candidates: str) -> str:
    names = [os.environ[env]] if env in os.environ else list(candidates)
    for name in names:
        found = shutil.which(name) or (name if pathlib.Path(name).is_file() else None)
        if found:
            return found
    raise CompileError(
        f"compiler tool {candidates[-1]!r} not found; set {env} or install LLVM 18"
    )


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # What LowerToLinalg.cpp says of a form with a part that it does not know.
        unknown = "not built from mri ops this pass" in result.stderr
        raise (NotOneKernel if unknown else CompileError)(
            f"{pathlib.Path(cmd[0]).name} failed:\n{result.stderr.strip()}"
        )


_FRONT = [
    "--linalg-fuse-elementwise-ops",
    "--mri-reuse-buffers",
    "--eliminate-empty-tensors",
    "--one-shot-bufferize",
    "--cse",
    "--canonicalize",
    "--buffer-deallocation-pipeline",
]
# Each pass over the data is split over threads along its outermost
# dimension; the inner dimensions stay plain loops for the vectorizer.
_CPU = [
    "--mri-lower-to-runtime=backend=cpu",
    "--mri-copies-to-linalg",
    "--mri-lower-matrix",
    "--mri-lower-trains",
    "--convert-linalg-to-parallel-loops",
    "--mri-parallelize-outer-loops",
    "--convert-scf-to-openmp",
    "--canonicalize",
    "--lower-affine",
    "--convert-complex-to-llvm",
    "--convert-scf-to-cf",
    "--convert-vector-to-llvm",
    "--convert-math-to-llvm",
    "--expand-strided-metadata",
    "--lower-affine",
    "--finalize-memref-to-llvm",
    "--convert-arith-to-llvm",
    "--convert-openmp-to-llvm",
    "--convert-func-to-llvm",
    "--convert-cf-to-llvm",
    "--reconcile-unrealized-casts",
]
_CUDA = [
    [
        "--mri-copies-to-linalg",
        "--mri-lower-matrix=card=true",
        "--mri-lower-echoes",
        "--mri-reductions-innermost",
        "--mri-share-reads",
        "--convert-linalg-to-parallel-loops",
        "--mri-transformed-axis-first",
        "--mri-collapse-parallel-loops",
        "--mri-alloc-on-device",
        "--mri-lower-to-runtime=backend=cuda",
        "--scf-parallel-loop-tiling=parallel-loop-tile-sizes=256 no-min-max-bounds=true",  # noqa: E501
        "--gpu-map-parallel-loops",
        "--convert-parallel-loops-to-gpu",
        "--mri-sums-in-registers",
        "--gpu-kernel-outlining",
        # 256 is where the runtime starts from: it chooses a block's threads.
        "--mri-blocks-at-launch",
        "--mri-narrow-index-divisions",
    ],
    [
        "--nvvm-attach-target=chip=sm_60 O=3",
        "--convert-complex-to-llvm",
        "--expand-strided-metadata",
        "--lower-affine",
        "--mri-card-functions",
        "--convert-scf-to-cf",
        "--convert-gpu-to-nvvm",
        "--convert-math-to-llvm",
        "--finalize-memref-to-llvm",
        "--convert-arith-to-llvm",
        "--convert-index-to-llvm",
        "--convert-func-to-llvm",
        "--convert-cf-to-llvm",
        "--gpu-to-llvm",
        "--reconcile-unrealized-casts",
        # A complex number is one access to the card's memory, not two.
        "--mri-paired-accesses",
        "--gpu-module-to-binary=format=assembly",
        # A product and the sum it goes into are one instruction, as nvcc
        # writes them.  The back end's own default marks each as rounded by
        # itself, which the driver's compiler has to respect.
        "--nvptx-fma-level=1",
    ],
]


def _insert(passes: list[str], after: str, *new: str) -> list[str]:
    i = passes.index(after) + 1
    return passes[:i] + list(new) + passes[i:]


# Signal models are loops from the start.  On a CPU they compute on a register of
# voxels (``_LANES``); on a card their constants must
# reach the kernel as constants, or its stack buffers never become registers.
_EPG_CPU = [
    "--mri-lower-epg",
    *_CPU,
]
# Wavelet steps are loops over registers of their own, in place.
_DWT_CPU = _insert(_CPU, "--mri-parallelize-outer-loops", "--mri-lower-wavelet")
#: What the lines of ``runtime/cpu/wavelet.cpp`` are built from, as if it were a
#: form: there is no operator in it, the pass writes the functions.
WAVELET_LINES = "module {}\n"
#: Their names: splitting lines into two bands and joining them, for a register of
#: neighbours, for part of one, and along the last axis.
WAVELET_NAMES = tuple(
    f"mrlang_wavelet_{what}_{lie}"
    for what in ("split", "join")
    for lie in ("across", "partly", "along")
)
_EPG_CUDA = [
    [
        "--mri-lower-epg=lanes=1 unroll-orders=true",
        "--cse",
        *_insert(
            _insert(
                # The models keep MLIR's own index arithmetic.
                # Blocks start from 128 threads: a voxel's states take most of
                # a card's registers.
                [
                    p.replace("tile-sizes=256", "tile-sizes=128")
                    for p in _CUDA[0]
                    if p != "--mri-narrow-index-divisions"
                ],
                "--convert-parallel-loops-to-gpu",
                "--gpu-launch-sink-index-computations",
            ),
            "--gpu-kernel-outlining",
            "--mri-hoist-allocas",
        ),
    ],
    # The models say themselves where a product joins its sum (LowerEPG.cpp).
    [p for p in _CUDA[1] if not p.startswith("--nvptx-fma-level")],
]


@dataclasses.dataclass(frozen=True)
class Target:
    """A platform libraries are built for.  CPU kernels and runtimes can be
    built for any of these from x86-64 Linux: LLVM emits the objects, and
    zig, which carries each platform's C library stubs, links them."""

    name: str
    triple: str  # clang --target
    zig: str  # zig -target
    suffix: str
    # Instruction levels CPU code is built for; the newest one the processor
    # runs is chosen when the libraries are loaded (see _runtime.cpu_level).
    levels: tuple[str, ...]


_X86_LEVELS = ("x86-64", "x86-64-v3", "x86-64-v4")

TARGETS = {
    t.name: t
    for t in (
        Target(
            "linux-x86_64",
            "x86_64-linux-gnu",
            "x86_64-linux-gnu.2.17",
            ".so",
            _X86_LEVELS,
        ),
        Target(
            "linux-aarch64",
            "aarch64-linux-gnu",
            "aarch64-linux-gnu.2.17",
            ".so",
            ("armv8-a",),
        ),
        Target(
            "macos-arm64",
            "arm64-apple-macos11",
            "aarch64-macos.11.0",
            ".dylib",
            ("apple-m1",),
        ),
        Target(
            "windows-x86_64",
            "x86_64-w64-windows-gnu",
            "x86_64-windows-gnu",
            ".dll",
            _X86_LEVELS,
        ),
    )
}


def host_target() -> Target:
    """The platform this process runs on."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    if sys.platform == "win32" and not arm:
        return TARGETS["windows-x86_64"]
    if sys.platform == "darwin" and arm:
        return TARGETS["macos-arm64"]
    if sys.platform.startswith("linux"):
        return TARGETS["linux-aarch64" if arm else "linux-x86_64"]
    raise CompileError(f"mrlang is not built for {sys.platform}/{platform.machine()}")


#: The instruction levels of the platform this process runs on.
CPU_LEVELS = host_target().levels


def _level_flags(level: str, zig: bool = False) -> list[str]:
    if level.startswith("apple"):
        return ["-mcpu=" + (level.replace("-", "_") if zig else level)]
    if zig and level == "armv8-a":
        return []  # zig's baseline for the target
    flags = ["-march=" + (level.replace("-", "_") if zig else level)]
    # GCC moves numbers through MMX registers where it has no better way, as 13 does for
    # plain x86-64, and never leaves that mode: from then on every `long double` of the
    # process is NaN, those that the tables of the transforms are made of too.
    if level.startswith("x86-64") and not zig:
        flags.append("-mno-mmx")
    return flags


def _zig(tool_name: str, target: Target) -> list[str]:
    return [sys.executable, "-m", "ziglang", tool_name, "-target", target.zig]


_SHARED = re.compile(r"define linkonce_odr ([^@\n]+ @(\w+)\([^{]*\)(?: noinline)?) \{")


def _once(code: str, target: Target) -> str:
    """Functions that many kernels have (LowerWavelet.cpp) marked so that a library
    keeps one of each, and does not show it."""
    if target.suffix == ".dylib":  # the linker does so by itself
        # Taken off first: a form's code comes here twice (`_parts_once`).
        code = code.replace("define linkonce_odr hidden ", "define linkonce_odr ")
        return _SHARED.sub(r"define linkonce_odr hidden \1 {", code)
    seen = "" if target.suffix == ".dll" else "hidden "
    names = "".join(f"${m[2]} = comdat any\n" for m in _SHARED.finditer(code))
    # A file's head comes first; between functions such a name may stand anywhere.
    return _SHARED.sub(rf"define linkonce_odr {seen}\1 comdat {{", code) + names


def _ir(
    text: str,
    even: bool,
    kind: str,
    work: pathlib.Path,
    target: Target | None = None,
    level: str | None = None,
) -> pathlib.Path:
    """Lower one form to LLVM IR (its function carries its symbol name).
    ``target`` is asked for on a processor alone, and ``level`` for a form whose loops
    are written for one (``_per_level``)."""
    opt = tool(
        "MRLANG_OPT", str(_ROOT / "build" / "compiler" / "mrlang-opt"), "mrlang-opt"
    )
    translate = tool("MLIR_TRANSLATE", "mlir-translate-18", "mlir-translate")
    name = symbol(text, even)
    files = f"{name}.for.{level}" if level else name
    src = work / f"{files}.mlir"
    src.write_text(text.replace("@mrlang_kernel(", f"@{name}(", 1))
    model = "mri.epg" in text
    cpu, cuda = (_EPG_CPU, _EPG_CUDA) if model else (_CPU, _CUDA)
    how = ["assume-even-fft-sizes"] if even else []
    if kind == "cuda" and "mri.stencil" in text:
        how.append("split-sums")
    if kind == "cpu" and "mri.dwt" in text:
        cpu = _DWT_CPU
        how.append("wavelets-in-place")
    if level:
        wide = "--mri-lower-matrix", "--mri-lower-trains", "--mri-lower-epg"
        cpu = [f"{p}=lanes={_LANES[level]}" if p in wide else p for p in cpu]
    lower = "--mri-lower-to-linalg" + ("=" + " ".join(how) if how else "")
    places = "--mri-share-places" + (f"=lanes={_LANES[level]}" if level else "")
    front = ["--canonicalize", lower, places, *_FRONT]
    if kind == "cuda":
        front.insert(2, "--mri-split-reductions")
        if "mri.tile" in text:  # one launch, and no array of its own
            front = ["--canonicalize", "--mri-walk-stencils", "--cse", "--canonicalize"]
    if text == WAVELET_LINES:  # functions and nothing around them
        front = ["--mri-lower-wavelet=library"]
        cpu = _DWT_CPU[_DWT_CPU.index("--convert-scf-to-openmp") :]
    stages = [front + (cpu if kind == "cpu" else cuda[0])]
    if kind == "cuda":
        stages.append(cuda[1])
    for i, passes in enumerate(stages):
        dst = work / f"{files}.{i}.mlir"
        run([opt, str(src), *passes, "-o", str(dst)])
        src = dst
    ll = work / f"{files}.ll"
    run([translate, "--mlir-to-llvmir", str(src), "-o", str(ll)])
    # Parallel loops call the OpenMP runtime interface; point those calls at
    # the mrlang runtime's own implementation (see runtime/cpu/threads.cpp).
    code = ll.read_text().replace("@__kmpc_", "@mrlang_kmpc_")
    if kind == "cpu":  # and its temporaries' memory (runtime/cpu/scratch.cpp)
        code = code.replace("@malloc(", "@mrlang_take(")
        code = code.replace("@free(", "@mrlang_give(")
        # A processor without the instruction calls the C library, and Windows' has no
        # `roundeven`.  `rint` is the same number: nobody changes the rounding mode.
        code = code.replace("@llvm.roundeven.", "@llvm.rint.")
        code = _once(code, target)
    if kind == "cuda" and "@memcpy" in code:
        raise CompileError(f"{name}: host memcpy in code that handles device memory")
    if "@memrefCopy" in code:
        raise CompileError(
            f"{name}: a buffer copy was left to MLIR's runner library, which is not shipped"  # noqa: E501
        )
    if kind == "cuda":
        # Launched with as many threads to a block as suit the card.
        code = code.replace("@mgpuLaunchKernel(", "@mrlang_cuda_launch_tiled(")
        code = _deflate_images(code)
    ll.write_text(code)
    return ll


_IMAGE = re.compile(
    r'(_kernel(?:_\d+)?_bin_cst = internal constant )\[(\d+) x i8\] c"([^"]*)"'
)
_ESCAPE = re.compile(rb"\\([0-9A-Fa-f]{2})")


def _deflate_images(code: str) -> str:
    """Store each kernel's PTX text deflated: it is most of a card's library
    (58 of 60 MiB of the models') and shrinks about six times.  The runtime
    inflates an image the first time its kernel is used
    (mgpuModuleLoadJIT in runtime/cuda/driver.c, with zlib's puff): a few
    milliseconds, once per kernel and process.  The image becomes "MRZ1",
    the lengths of the text and of the deflated data as 32-bit little-endian
    numbers, and the data as a raw deflate stream.  A form's second and further
    kernels are images of their own, ``..._kernel_0_bin_cst`` and so on."""

    def pack(m: re.Match) -> str:
        raw = _ESCAPE.sub(
            lambda e: bytes([int(e.group(1), 16)]), m.group(3).encode("latin-1")
        )
        assert len(raw) == int(m.group(2))
        squeeze = zlib.compressobj(9, zlib.DEFLATED, -15)
        data = squeeze.compress(raw) + squeeze.flush()
        image = b"MRZ1" + struct.pack("<II", len(raw), len(data)) + data
        text = "".join(f"\\{b:02X}" for b in image)
        return f'{m.group(1)}[{len(image)} x i8] c"{text}"'

    return _IMAGE.sub(pack, code)


#: Reals in a register of each level.
_LANES = {
    "x86-64": 4,
    "x86-64-v3": 8,
    "x86-64-v4": 16,
    "armv8-a": 4,
    "apple-m1": 4,
}


def _per_level(text: str) -> bool:
    """Whether a form's loops are written for the registers of a level: a matrix along
    an axis, an echo train, and a signal model, whose code grows with the voxels in a
    step."""
    return any(w in text for w in ("mri.mix", "mri.epg", "mri.places", "mri.echoes"))


#: Levels whose processors read or write a part of a register number by number.
_WITHOUT_MASKS = ("x86-64", "armv8-a", "apple-m1")
_PART = re.compile(r"declare ([^@]+) @llvm\.masked\.(load|store)\.(\w+)\.p0\(([^)]*)\)")
_LIST = re.compile(r", (?![^<]*>)")


def _parts_once(code: str, target: Target) -> str:
    """Reads and writes of a part of a register as functions of their own, one of each
    in a library: written out in every loop they made most of its size."""
    apart = []
    for out, what, kind, args in _PART.findall(code):
        name, there = f"mrlang_{what}_part_{kind}", f"@llvm.masked.{what}.{kind}.p0"
        code = re.sub(f"(call [^@]*){re.escape(there)}", rf"\1@{name}", code)
        types = [
            t.replace("nocapture", "").replace("immarg", "").strip()
            for t in _LIST.split(args)
        ]
        named = ", ".join(f"{t} %a{i}" for i, t in enumerate(types))
        given = named.replace(f"i32 %a{types.index('i32')}", "i32 4")
        answer = "ret void" if out == "void" else f"ret {out} %r"
        apart.append(
            f"define linkonce_odr {out} @{name}({named}) noinline {{\n"
            f"  {'' if out == 'void' else '%r = '}call {out} {there}({given})\n"
            f"  {answer}\n}}\n"
        )
    return _once(code + "\n" + "".join(apart), target)


def _object(
    ll: pathlib.Path, kind: str, level: str | None, target: Target
) -> pathlib.Path:
    clang = tool("CLANG", "clang-18", "clang")
    flags = ["-O3", *_level_flags(level)] if kind == "cpu" else ["-O2"]
    if target != host_target():
        flags.append(f"--target={target.triple}")
    if target.suffix != ".dll":  # Windows code is relocatable as it is
        flags.append("-fPIC")
    obj = ll.with_suffix(f".{level or kind}.o")
    if level in _WITHOUT_MASKS:
        code = _parts_once(ll.read_text(), target)
        ll = ll.with_suffix(f".{level}.ll")
        ll.write_text(code)
    run([clang, *flags, "-c", "-Wno-override-module", str(ll), "-o", str(obj)])
    return obj


class Kept:
    """Compiled forms kept from one build of a library to the next, in the folder
    MRLANG_OBJECTS, which tools/objects.py uses too.  An object is found by the form,
    the level and the compiler that made it, so whatever else changed, only new forms
    are compiled.  Without the variable every one is.  Nothing here is ever deleted."""

    def __init__(self, kind: str, target: Target):
        folder = os.environ.get("MRLANG_OBJECTS")
        self.folder = pathlib.Path(folder) if folder else None
        if self.folder is None and kind != "cuda":
            return
        opt = str(_ROOT / "build" / "compiler" / "mrlang-opt")
        made = hashlib.sha256(f"{kind}\0{target}\0{PIPELINE_VERSION}".encode())
        made.update(pathlib.Path(tool("MRLANG_OPT", opt, "mrlang-opt")).read_bytes())
        made.update(pathlib.Path(__file__).read_bytes())  # the passes and what follows
        for name in (
            ("MLIR_TRANSLATE", "mlir-translate-18", "mlir-translate"),
            ("CLANG", "clang-18", "clang"),
        ):
            says = subprocess.run([tool(*name), "--version"], capture_output=True)
            made.update(says.stdout)
        self.made = made

    def place(self, text: str, even: bool, level: str | None) -> pathlib.Path | None:
        if self.folder is None:
            return None
        key = self.made.copy()
        key.update(f"{level}\0{symbol(text, even)}".encode())
        return self.folder / f"{key.hexdigest()}.o"

    @staticmethod
    def keep(obj: pathlib.Path, place: pathlib.Path | None) -> pathlib.Path:
        if place is not None:
            place.parent.mkdir(parents=True, exist_ok=True)
            part = place.with_suffix(f".{os.getpid()}.{obj.stem}")
            shutil.copy(obj, part)
            os.replace(part, place)
        return obj


def build_library(
    forms: list[tuple[str, bool]],
    kind: str,
    out: pathlib.Path,
    levels: tuple[str, ...] | None = None,
    target: Target | None = None,
) -> list[str]:
    """Compile forms into one kernel library; returns their symbols.

    For the CPU, one library is written per level in CPU_LEVELS, as
    ``<stem>_<level>.so`` beside ``out``.  The forms are
    lowered once; only the last step differs between levels.

    The runtime's symbols stay undefined: the runtime library is loaded
    first, globally, and they bind to it.  Windows has no undefined symbols
    in a DLL, so there the kernels are linked against the import library of
    the runtime of the same level, which build_runtime leaves beside it.
    """
    target = target or host_target()
    levels = levels or target.levels
    # On x86-64 Linux the host's clang links; everything else goes through zig.
    native = target == host_target() and target.name == "linux-x86_64"
    link = [tool("CLANG", "clang-18", "clang")] if native else _zig("cc", target)
    unique = {symbol(text, even): (text, even) for text, even in forms}.values()
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        # The work is in subprocesses, so threads run it in parallel.
        pool = concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 1)
        with pool:
            kept = Kept(kind, target)
            irs: dict = {}  # of a form whose code is one for all levels

            def compiled(form, level):
                place = kept.place(*form, level)
                if place is not None and place.is_file():
                    os.utime(place)  # who clears the folder sees what is in use
                    return str(place)
                if form in irs:
                    ll = irs[form].result()
                else:
                    ll = _ir(*form, kind, work, target, level)
                return str(kept.keep(_object(ll, kind, level, target), place))

            each = levels if kind == "cpu" else (None,)
            for form in unique:
                if kind == "cpu" and _per_level(form[0]):
                    continue
                places = [kept.place(*form, level) for level in each]
                if not all(p is not None and p.is_file() for p in places):
                    irs[form] = pool.submit(_ir, *form, kind, work, target)
            for level in each:
                objects = list(pool.map(compiled, unique, [level] * len(unique)))
                dst = leveled(out, level)
                extra = []
                if kind == "cuda" and native:
                    # Keep the compiler, pipeline and target identity through
                    # stripping, even when building without an object cache.
                    stamp = work / "cuda_build.c"
                    stamp.write_text(
                        'const char mrlang_mlir_build[] = "MRLANG_MLIR_BUILD_V1:'
                        + kept.made.hexdigest()
                        + '";'
                    )
                    extra += ["-fPIC", str(stamp)]
                if target.suffix == ".dylib":
                    extra = ["-Wl,-undefined,dynamic_lookup"]
                elif target.suffix == ".dll":
                    runtime = out.with_name(f"runtime_{kind}{target.suffix}")
                    extra = [
                        str(leveled(runtime, level).with_suffix(".lib")),
                        f"-Wl,--out-implib={work / 'kernels.lib'}",  # not shipped
                    ]
                tmp_out = dst.with_suffix(f".{os.getpid()}.tmp")
                run([*link, "-shared", "-s", *objects, *extra, "-o", str(tmp_out)])
                os.replace(tmp_out, dst)
    return [symbol(text, even) for text, even in unique]


def leveled(path: pathlib.Path, level: str | None) -> pathlib.Path:
    """``kernels_cpu.so`` -> ``kernels_cpu_x86-64-v3.so``."""
    return (
        path if level is None else path.with_name(f"{path.stem}_{level}{path.suffix}")
    )


def build_runtime(kind: str, out: pathlib.Path, target: Target | None = None) -> None:
    """Compile the runtime library for a device kind (per level on the CPU)."""
    target = target or host_target()
    rt = _ROOT / "runtime"
    if kind == "cpu":
        inc = [f"-I{rt}", f"-I{_ROOT / 'third_party' / 'ducc0' / 'src'}"]
        # The other sources in runtime/cpu are modules of their own
        # (tools/build_nufft.py, tools/build_modules.py).
        src = [
            str(rt / "cpu" / name) for name in ("fft.cpp", "threads.cpp", "scratch.cpp")
        ]
        zig = (
            subprocess.run(
                [sys.executable, "-m", "ziglang", "version"], capture_output=True
            ).returncode
            == 0
        )
        if target != host_target() and not zig:
            raise CompileError(
                f"building for {target.name} needs `pip install ziglang`"
            )
        for level in target.levels:
            dst = leveled(out, level)
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            flags = ["-O3", "-std=c++17", "-shared", *inc, *src]
            if target.suffix == ".dll":
                # The DLL is named here, not renamed afterwards: its import
                # library records the name kernels will look for.
                flags += ["-D_USE_MATH_DEFINES", "-s"]
                with tempfile.TemporaryDirectory() as tmp_dir:
                    built = pathlib.Path(tmp_dir) / dst.name
                    implib = built.with_suffix(".lib")
                    run(
                        [
                            *_zig("c++", target),
                            *_level_flags(level, zig=True),
                            *flags,
                            f"-Wl,--out-implib={implib}",
                            "-o",
                            str(built),
                        ]
                    )
                    shutil.copy(implib, dst.with_suffix(".lib"))
                    shutil.copy(built, dst)
                continue
            flags.append("-fPIC")
            if zig:  # old-glibc target, C++ library linked statically
                run(
                    [
                        *_zig("c++", target),
                        *_level_flags(level, zig=True),
                        *flags,
                        "-s",
                        "-o",
                        str(tmp),
                    ]
                )
            else:
                cxx = tool("CLANGXX", "clang++-18", "clang++")
                # Our copy of the C++ library is for us alone. Some of its symbols are
                # unique in a process: NVIDIA's cuDNN took ours and crashed.
                hidden = ["-Wl,--exclude-libs,ALL"] if target.suffix == ".so" else []
                run(
                    [
                        cxx,
                        *_level_flags(level),
                        *flags,
                        "-static-libstdc++",
                        "-static-libgcc",
                        *hidden,
                        "-o",
                        str(tmp),
                    ]
                )
            os.replace(tmp, dst)
    else:
        if target.name != "linux-x86_64":
            raise CompileError(f"the CUDA runtime is not built for {target.name} yet")
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        clang = tool("CLANG", "clang-18", "clang")
        run(
            [
                clang,
                "-O2",
                "-fPIC",
                "-shared",
                f"-I{rt}",
                f"-I{_ROOT / 'third_party' / 'puff'}",
                *[str(p) for p in (rt / "cuda").glob("*.c")],
                str(_ROOT / "third_party" / "puff" / "puff.c"),
                "-l:libdl.so.2",
                "-o",
                str(tmp),
            ]
        )
        os.replace(tmp, out)
