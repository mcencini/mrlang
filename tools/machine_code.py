"""What a card's kernels became in its machine code: loads that are slower than they
look, and arithmetic that went missing.

    PYTHONPATH=src NVCC=... python tools/machine_code.py FILE.cu ... [--against REF]

    ... python tools/machine_code.py NEW/lines_cuda.so --against OLD/lines_cuda.so

    ... python tools/machine_code.py UNIT.cu --generated 50 --against REF

Each file, a unit that mri-emit-lines wrote (tools/build_lines.py --emit,
bench/traffic.py --units) or one of runtime/cuda, is compiled to the text we ship, that
for an A40, and read back with cuobjdump. It fails where the text holds instructions of
newer cards only, which a driver refuses. A kernel should have

- no *stack* loads: an array read at a place known only at run time lies in the card's
  memory, up to 8 times slower; *frame* tells the bytes of that stack;
- no *generic* loads: the compiler lost track of which memory a pointer means;
- no *spill*, bytes of registers that found no room and go through that same memory.

``--against REF`` compiles the same unit with the headers of a commit as well, and tells
which kernels changed. Fewer floating-point operations without a reason means that
ptxas proved code dead and deleted it: PTX does not show that, nor does any test on a
processor. Nor may *registers* grow so far that fewer blocks fit a processor at once.
What the older one had too is no fault then. The shared memory of a block, which limits
their number too, is asked for at a launch: the emulated card of the tests records it
(src/tests/card_on_host/cuda_lines.h, ``card_launch``). The branch for more than
8 coefficients, which seldom runs and takes the stack, is left out. Only instructions
are counted, not how often they run: that is bench/traffic.py.

A unit that says it has parts is compiled a part at a time. ``--generated N`` takes each
N-th of the kernels that the compiler generates as well (it needs build/compiler), as
this tree's compiler writes them, for both sets of headers. A unit whose text after the
preprocessor is the same for both is not compiled: nothing changed for a card.

Of two builds of a library every kernel is compared whose text differs, also those that
a change did not mean to touch: its registers, spill and stack, some 2 s a file of text
and 6,600 of them for the line kernels; ``--every`` takes a part.

cuobjdump and nvdisasm come with CUDA's toolkit or from conda (-c nvidia cuda-cuobjdump
cuda-nvdisasm).
"""

import argparse
import concurrent.futures
import hashlib
import io
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Instructions of a kernel by what they do (Volta and later).
KINDS = {
    "shared": r"\bLDS\b",
    "stored": r"\bSTS\b",
    "card": r"\b(LDG|STG)\b",
    "generic": r"\b(LD|ST)\b",
    "stack": r"\b(LDL|STL)\b",
    "float": r"\b(FFMA|FMUL|FADD)",
}
SLOW = "generic", "stack"
#: What ptxas says of each kernel.
SAID = {
    "registers": r"Used (\d+) registers",
    "spill": r"(\d+) bytes spill stores",
    "frame": r"(\d+) bytes stack frame",
}
#: On NVIDIA's cards since Volta the registers of a processor lie in four parts, and a
#: warp's in one of them, that many a lane; and the threads of a usual block.
PARTS, LANE, THREADS = 4, 512, 256
#: For an A40, out of the text that is shipped for every card: its driver refuses the
#: whole file for one instruction that this text's generation does not know.
SHIPPED = "arch=compute_60,code=sm_86"


def counted(sass: str) -> dict[str, dict[str, int]]:
    """Instructions of each kernel in what ``cuobjdump -sass`` printed."""
    kernels: dict = {}
    now = None
    for line in sass.splitlines():
        if "Function :" in line:
            now = kernels.setdefault(line.split()[-1], dict.fromkeys(KINDS, 0))
        elif now is not None and re.match(r"\s+/\*[0-9a-f]{4,}\*/\s", line):
            what = line.split("*/", 1)[1]
            for kind, pattern in KINDS.items():
                now[kind] += bool(re.search(pattern, what))
    return kernels


def reported(said: str) -> dict[str, dict[str, int]]:
    """Registers, spill and stack of each kernel in what ``ptxas -v`` printed."""
    kernels: dict = {}
    now = None
    for line in said.splitlines():
        if entry := re.search(r"Compiling entry function '(\S+)'", line):
            now = kernels.setdefault(entry[1], dict.fromkeys(SAID, 0))
        elif now is not None:
            for kind, pattern in SAID.items():
                if found := re.search(pattern, line):
                    now[kind] = int(found[1])
    return kernels


def at_once(registers: int) -> int:
    """Blocks that a processor has registers for; it gives them out in eights."""
    warps = PARTS * (LANE // max(8, -(-registers // 8) * 8))
    return warps // (THREADS // 32)


def expanded(unit: pathlib.Path, headers: pathlib.Path, part: int | None) -> str:
    """The text that the card's compiler gets of a unit, without its comments."""
    run = [os.environ.get("NVCC", "nvcc"), "-E", "-std=c++17", "-gencode", SHIPPED]
    run += ["-ccbin", os.environ.get("CXX", "g++"), "-I", headers, unit]
    run += [] if part is None else [f"-DMRLANG_PART={part}"]
    done = subprocess.run(run, capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr)
    return re.sub(r"^#.*\n|^\s*\n", "", done.stdout, flags=re.M)


def machine_code(
    unit: pathlib.Path, headers: pathlib.Path, part: int | None = None
) -> dict:
    nvcc = os.environ.get("NVCC", "nvcc")
    dump = pathlib.Path(nvcc).with_name("cuobjdump")
    flags = ["-O3", "-std=c++17", "-Xptxas", "-v", "-gencode", SHIPPED]
    flags += ["-ccbin", os.environ.get("CXX", "g++"), "-I", headers]
    flags += [] if part is None else [f"-DMRLANG_PART={part}"]
    with tempfile.TemporaryDirectory() as work:
        obj = pathlib.Path(work) / "unit.o"
        run = [nvcc, *flags, "-c", unit, "-o", obj]
        built = subprocess.run(run, stderr=subprocess.PIPE, text=True)
        if built.returncode:
            sys.exit(built.stderr)
        path = f"{dump.parent}{os.pathsep}{os.environ['PATH']}"
        env = os.environ | {"PATH": path}  # it calls nvdisasm
        run = [dump if dump.exists() else "cuobjdump", "-sass", obj]
        said = subprocess.run(run, check=True, stdout=subprocess.PIPE, env=env)
    kernels = counted(said.stdout.decode())
    for name, has in reported(built.stderr).items():
        kernels.setdefault(name, dict.fromkeys(KINDS, 0)).update(has)
    return kernels


def texts(library: pathlib.Path, out: pathlib.Path) -> dict[str, pathlib.Path]:
    """The files of text that a library carries for cards, by their content."""
    out.mkdir()
    dump = pathlib.Path(os.environ.get("NVCC", "nvcc")).with_name("cuobjdump")
    run = [dump if dump.exists() else "cuobjdump", "-xptx", "all", library.resolve()]
    subprocess.run(run, check=True, cwd=out, stdout=subprocess.DEVNULL)
    found = {}
    for path in sorted(out.glob("*.ptx")):
        text = re.sub(r"^//.*\n", "", path.read_text(), flags=re.M)
        if ".entry" in text:
            found[hashlib.sha256(text.encode()).hexdigest()] = path
    return found


def translated(text: pathlib.Path) -> dict[str, dict[str, int]]:
    """What the driver's compiler would make of a file of text, on an A40."""
    asm = pathlib.Path(os.environ.get("NVCC", "nvcc")).with_name("ptxas")
    run = [asm if asm.exists() else "ptxas", "-arch=sm_86", "-v", text, "-o"]
    done = subprocess.run([*run, os.devnull], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{text.name}: {done.stderr}")
    return reported(done.stderr + done.stdout)


def variants(text: str) -> dict[str, str]:
    """The kernels in a file of text: name, and what tells one from another of that name
    in another file, where labels have other numbers."""
    found = {}
    for part in re.split(r"(?=^(?:\.\w+ )*\.entry )", text, flags=re.M)[1:]:
        name = re.search(r"\.entry (\w+)", part)[1]
        body = re.sub(
            r"BB\d+_|^\s*\.loc.*\n", "", part.partition("\n}")[0], flags=re.M
        )
        found[name] = hashlib.sha256(body.encode()).hexdigest()
    return found


def libraries(new: pathlib.Path, old: pathlib.Path, every: int, work) -> int:
    """Compare the kernels of two builds; how many became worse.  Files share names of
    kernels, not always their text: one is worse if it is worse than all that the older
    build has under its name, and unclear if only than some."""
    now, before = texts(new, work / "now"), texts(old, work / "before")
    changed = [p for made, p in now.items() if made not in before]
    names = {n for p in changed[::every] for n in variants(p.read_text())}
    # Where they lie there, each text once: files have other numbers.
    others, seen = [], set()
    for path in before.values():
        here = {kv for kv in variants(path.read_text()).items() if kv[0] in names}
        if here - seen:
            others.append((path, here - seen))
            seen |= here
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        has = [*pool.map(translated, changed[::every])]
        made = [*pool.map(translated, [path for path, _ in others])]
    had: dict = {}
    for (_, here), said in zip(others, made, strict=True):
        for name, _ in here:
            had.setdefault(name, []).append(said[name])
    print(f"{new.name}: {len(changed)} of {len(now)} files of text differ", end="")
    print(f", {len(has)} looked at, {len(names - {*had})} kernels are new")
    lines, bad = compared([kv for one in has for kv in one.items()], had)
    print("\n".join(lines), end="\n" if lines else "")
    return bad


def compared(now: list[tuple[str, dict]], had: dict[str, list]) -> tuple[list, int]:
    """What to say of kernels against all those of their name before, and the faults."""
    none, lines, bad = dict.fromkeys(KINDS, 0), [], 0
    for name, what in sorted(
        {(k, *v.items()): (k, v) for k, v in now}.values(), key=str
    ):
        said = [faults(none | what, none | one) for one in had.get(name, [])]
        if not any(said):
            continue
        worse = all(said)
        bad += worse
        lines.append(f"  {readable(name)}")
        for one in min(filter(None, said), key=len):
            how = "FAULT" if worse else f"unclear, {len(said)} of this name before"
            lines.append(f"    {how}: {one}")
    return lines, bad


def sources(ref: str | None, out: pathlib.Path) -> pathlib.Path:
    """``runtime`` as it is, or was at a commit, without the branch for any rank."""
    if ref:
        _archive(ref, out)
    else:
        no = shutil.ignore_patterns("*.so", "*.o", "*.a")
        shutil.copytree(ROOT / "runtime", out / "runtime", ignore=no)
    header = out / "runtime" / "cuda" / "lines" / "lines.cuh"
    text = header.read_text()
    header.write_text(re.sub(r"default: middle_tile<0>\(.*?\);", "default:;", text))
    return out


def _archive(ref: str, out: pathlib.Path) -> None:
    run = ["git", "-C", ROOT, "archive", ref, "runtime"]
    packed = subprocess.run(run, check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(packed)).extractall(out, filter="data")


def readable(name: str) -> str:
    said = subprocess.run(["c++filt", name], capture_output=True, text=True)
    name = said.stdout.strip() or name
    return re.sub(r"mrlang_k_\w+?::|mrlang_lines::|\(.*", "", name)[:90]


def faults(now: dict, before: dict | None) -> list[str]:
    least = before or dict.fromkeys(KINDS, 0)
    was = ", {} before" if before else ""
    found = [
        f"{now[k]} {k} loads and stores" + was.format(least[k])
        for k in SLOW
        if now[k] > least[k]
    ]
    for kind, what in ("spill", "registers spilled"), ("frame", "stack"):
        has, least = now.get(kind, 0), (before or {}).get(kind, 0)
        if has > least:
            found.append(f"{has} bytes of {what}" + was.format(least))
    if before and "registers" in now and "registers" in before:
        fit, did = at_once(now["registers"]), at_once(before["registers"])
        if fit < did:
            found.append(
                f"{now['registers']} registers, {before['registers']} before: "
                f"{fit} blocks of {THREADS} threads at once, not {did}"
            )
    if before and now["float"] < 0.99 * before["float"]:
        found.append(f"{now['float']} float operations, {before['float']} before")
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    p.add_argument("unit", nargs="*", type=pathlib.Path)
    p.add_argument("--against", metavar="REF", help="a commit, or an older library")
    p.add_argument(
        "--every", type=int, default=1, help="of a library's files each N-th"
    )
    p.add_argument("--all", action="store_true", help="kernels without a fault as well")
    p.add_argument("--part", type=int, help="only this part of units that have parts")
    p.add_argument("--generated", metavar="N", type=int, help="each N-th of them too")
    p.add_argument("--report", action="store_true", help="faults are no failure")
    a = p.parse_args()
    if not (a.unit or a.generated):
        p.error("no unit")
    lines, bad = pathlib.Path("runtime", "cuda", "lines"), 0
    with tempfile.TemporaryDirectory() as work:
        if a.unit and a.unit[0].suffix == ".so":
            old = pathlib.Path(a.against or p.error("--against: another library"))
            return bool(libraries(a.unit[0], old, a.every, pathlib.Path(work)))
        new, old = pathlib.Path(work, "new"), pathlib.Path(work, "old")
        sources(None, new)
        if a.against:
            sources(a.against, old)
        import build_lines  # only here: a library is compared without PyTorch

        units = [u.resolve() for u in a.unit]
        if a.generated:
            made = pathlib.Path(work, "generated")
            made.mkdir()
            found = build_lines.for_cards(build_lines.emitted(made))
            units += found[:: a.generated]
        jobs = [
            (u, k)
            for u in units
            for u, k in build_lines.parts(u, False)
            if a.part is None or k == a.part
        ]

        def read(job):
            unit, part = job
            ours = unit.is_relative_to(ROOT / "runtime")
            here = [at / unit.relative_to(ROOT) if ours else unit for at in (new, old)]
            now, before = [
                (u, at / lines, part) for u, at in zip(here, (new, old), strict=True)
            ]
            if not (a.against and here[1].exists()):  # the commit may not have it yet
                return machine_code(*now), {}
            if expanded(*now) == expanded(*before):
                return None
            return machine_code(*now), machine_code(*before)

        alike = 0
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            for (unit, part), code in zip(jobs, pool.map(read, jobs), strict=True):
                if code is None:
                    alike += 1
                    continue
                now, before = code
                which = "" if part is None else f", part {part}"
                print(f"{unit.name}{which}: {len(now)} kernels", flush=True)
                for name, has in now.items():
                    said = faults(has, before.get(name))
                    bad += len(said)
                    if said or a.all:
                        each = ", ".join(f"{k} {n}" for k, n in has.items())
                        print(f"  {readable(name)}: {each}")
                    for s in said:
                        print(f"    FAULT: {s}")
    if alike:
        print(f"{alike} of {len(jobs)} files are the same text for a card")
    if a.report:
        print(f"{bad} faults")
        return 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
