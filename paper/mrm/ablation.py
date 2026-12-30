"""What each stage of the compiler gives: the normal operator of five encodings.

    python paper/mrm/ablation.py run RESULTS/ablation --revision SHA
    python paper/mrm/ablation.py run RESULTS/ablation --revision SHA --cases radial
    python paper/mrm/ablation.py panels RESULTS/ablation

All stages compute the same ``A^H A x`` from the same arrays:

=============  ========================================================================
``eager``      PyTorch, one operation after the other through every frame and coil;
               off the grid FINUFFT's own plans with mrlang's tolerance
``by-hand``    PyTorch after the simplification that an expert writes down: transforms
               that cancel left out, frames and samples summed into one table (off the
               grid on the doubled grid); coils in one batch
``operators``  mrlang, every factor of ``A`` and then of ``A.H`` a kernel of its own
``fused``      mrlang, ``A`` whole and then ``A.H`` whole: loops fused, no algebra
``algebra``    mrlang, ``A.N`` simplified, every factor of it a kernel of its own
``compiled``   mrlang, ``A.N`` as a user calls it
``budget``     the same with a memory budget of a quarter of what it held while applied
=============  ========================================================================

``operators``, ``fused``, ``algebra`` and ``compiled`` are the four corners of loop
fusion off and on, algebra off and on.  Nothing in the compiler is switched off.

Time and memory come from processes of their own, and time from several of them: the
middle is the median of their medians, the range that of their medians. The memory run
gives freed memory back to the system at once, which makes calls slower. Its numbers are
beyond the inputs, after a small problem of the same kind has loaded the libraries:
``applying_bytes`` is the peak of a repeated call with all that the operator keeps
between calls (tables, work space, the result), ``setup_peak_bytes`` that of making it
and calling it the first time. Errors are against ``complex128``, off the grid by
FINUFFT at 1e-12. The cases are development cases, none of issue 412's."""

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import torch

STAGES = "eager by-hand operators fused algebra compiled budget".split()
LABELS = {
    "eager": "PyTorch, eager",
    "by-hand": "PyTorch, simplified by hand",
    "operators": "MRLang, operator by operator",
    "fused": "MRLang, loop fusion only",
    "algebra": "MRLang, algebra only",
    "compiled": "MRLang, compiled",
    "budget": "MRLang, compiled, tight budget",
}
#: Where the renderer has no room for more.
SHORT = {
    "eager": "PyTorch",
    "by-hand": "By hand",
    "operators": "Operators",
    "fused": "Fusion only",
    "algebra": "Algebra only",
    "compiled": "MRLang",
}
#: name: (what it is, shape, coils, coefficients, frames, segments, on the grid)
CASES = {
    "lines2d": ("Cartesian 2-D", (256, 256), 16, 1, 1, 1, True),
    "lines3d": ("Cartesian 3-D", (128, 128, 128), 8, 1, 1, 1, True),
    "subspace": ("Cartesian subspace", (256, 256), 8, 4, 200, 1, True),
    "radial": ("Radial subspace", (256, 256), 8, 4, 200, 1, False),
    "field": ("Radial subspace, off-resonance", (256, 256), 8, 4, 200, 4, False),
}
#: Sizes on a card, where the others would be over in no time.
CARD = {"lines3d": ("Cartesian 3-D", (256, 256, 256), 8, 1, 1, 1, True)}
SMALL = {2: (32, 32), 3: (16, 16, 16)}
TOLERANCE, UPSAMPLING = 1e-3, 1.25  # mrlang's defaults, given to all
SEED = 20261230


def problem(name: str, small: bool = False) -> dict:
    """The arrays that every stage gets."""
    _, shape, coils, rank, frames, segments, cartesian = CASES[name]
    shape = SMALL[len(shape)] if small else shape
    g = torch.Generator().manual_seed(SEED)
    axes = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    turn = torch.arange(coils) * 2 * math.pi / coils
    maps = torch.stack(
        [
            torch.exp(-((axes[-2] - a.sin()) ** 2) - (axes[-1] - a.cos()) ** 2)
            * torch.polar(torch.ones(shape), a * axes[-1] + axes[0])
            for a in turn
        ]
    ).to(torch.complex64)
    maps /= maps.abs().square().sum(0).sqrt()
    out = {"maps": maps, "shape": shape}
    whole = (rank, *shape) if rank > 1 else shape
    out["x"] = torch.randn(whole, dtype=torch.complex64, generator=g)
    if rank > 1:  # decays, as of a train of echoes
        t = torch.arange(1, frames + 1) / frames * 1.5
        decays = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
        basis = torch.linalg.svd(decays, full_matrices=False)[2][:rank]
        out["basis"] = basis.to(torch.complex64).contiguous()
    if cartesian:
        if rank > 1:
            keep = torch.rand(frames, *shape, generator=g) < 0.05
        else:  # whole readouts
            keep = torch.rand(*shape[:-1], 1, generator=g) < 0.33
        out["mask"] = keep.float()
    else:
        n, spokes = shape[-1], 4
        angle = torch.arange(frames * spokes) * math.pi * (math.sqrt(5) - 1) / 2
        r = torch.arange(2 * n) / 2 - n / 2
        traj = torch.stack(
            [angle.cos()[:, None] * r, angle.sin()[:, None] * r], -1
        )  # x, y
        out["traj"] = traj.reshape(frames, -1, 2).contiguous()
    if segments > 1:  # 5 ms of readout, up to 100 Hz off resonance, linear in between
        time_ = torch.linspace(0, 5e-3, 2 * shape[-1]).repeat(4)
        nodes = torch.linspace(0, 5e-3, segments)
        step = nodes[1] - nodes[0]
        out["b"] = (1 - (time_ - nodes[:, None]).abs() / step).clamp_min(0)
        out["b"] = out["b"][:, None].to(torch.complex64)  # (segments, 1, samples)
        field = 100 * torch.exp(-2 * (axes[0] ** 2 + axes[1] ** 2))
        c = torch.exp(2j * math.pi * nodes[:, None, None] * field)
        out["c"] = c.to(torch.complex64)[:, None]  # (segments, 1, y, x)
    return out


# --- PyTorch ------------------------------------------------------------------------


def _shifted(v, axes, inverse=False):
    fft = torch.fft.ifftn if inverse else torch.fft.fftn
    v = fft(torch.fft.ifftshift(v, axes), dim=axes, norm="ortho")
    return torch.fft.fftshift(v, axes)


class _Plans:
    """FINUFFT there and back for ``(batch, y, x)``, unitary scaling as in mrlang."""

    def __init__(self, traj, shape, dtype, eps, upsampling, threads):
        import finufft

        at = (traj.reshape(-1, len(shape)).double() * 2 * math.pi).unbind(-1)[::-1]
        real = torch.float32 if dtype == torch.complex64 else torch.float64
        self.at = [
            (a / n).to(real).numpy().copy() for a, n in zip(at, shape, strict=True)
        ]
        self.shape, self.dtype, self.scale = (
            shape,
            dtype,
            1 / math.sqrt(math.prod(shape)),
        )
        self.how = dict(eps=eps, upsampfac=upsampling, nthreads=threads)
        self.how["dtype"] = "complex64" if dtype == torch.complex64 else "complex128"
        self.make, self.plans = finufft.Plan, {}

    def _plan(self, kind, batch):
        if (kind, batch) not in self.plans:
            sign = -1 if kind == 2 else 1
            plan = self.make(kind, self.shape, n_trans=batch, isign=sign, **self.how)
            plan.setpts(*self.at)
            self.plans[kind, batch] = plan
        return self.plans[kind, batch]

    def forward(self, v):  # (batch, *shape) -> (batch, samples)
        out = self._plan(2, v.shape[0]).execute(v.contiguous().numpy())
        return torch.from_numpy(out).view(v.shape[0], -1).mul_(self.scale)

    def adjoint(self, k):
        out = self._plan(1, k.shape[0]).execute(k.contiguous().numpy())
        return torch.from_numpy(out).view(k.shape[0], *self.shape).mul_(self.scale)


class _CardPlans:
    """The same on a card: mrlang's NUFFT as a black box, the same for every stage."""

    def __init__(self, traj, shape, dtype, eps, upsampling, threads):
        self.at, self.shape, self.ops = traj.reshape(-1, len(shape)), shape, {}
        self.how = dict(tolerance=eps, upsampling=upsampling, toeplitz=False)

    def _of(self, batch):
        import mrlang as mr

        if batch not in self.ops:
            self.ops[batch] = mr.NUFFT(self.at, (batch, *self.shape), **self.how)
        return self.ops[batch]

    def forward(self, v):
        return self._of(len(v))(v)

    def adjoint(self, k):
        return self._of(len(k)).H(k)


def eager(p, dtype=torch.complex64, eps=TOLERANCE, upsampling=UPSAMPLING, coils=None):
    """Every operation as it is written; ``coils`` at a time, all if None."""
    shape, axes = p["shape"], tuple(range(-len(p["shape"]), 0))
    maps, basis = p["maps"].to(dtype), p.get("basis")
    basis = None if basis is None else basis.to(dtype)
    if "traj" in p:
        frames, samples = p["traj"].shape[:2]
        how = (dtype, eps, upsampling, torch.get_num_threads())
        F = (_CardPlans if maps.is_cuda else _Plans)(p["traj"], shape, *how)
        in_time = basis[:, :, None]  # (coefficients, frames, 1)

        def E(x, m):
            each = (m[:, None] * x).flatten(0, 1)
            y = F.forward(each).view(len(m), len(x), frames, samples)
            return (y * in_time).sum(1)

        def EH(y, m):
            each = (y[:, None] * in_time.conj()).flatten(0, 1).flatten(1)
            back = F.adjoint(each).view(len(m), -1, *shape)
            return (m[:, None].conj() * back).sum(0)

        if "b" in p:
            b, c = p["b"].to(dtype), p["c"].to(dtype)

            def part(x, m):
                y = sum(b[s] * E(c[s] * x, m) for s in range(len(b)))
                return sum(c[s].conj() * EH(b[s].conj() * y, m) for s in range(len(b)))

        else:

            def part(x, m):
                return EH(E(x, m), m)

    elif basis is not None:
        mask = p["mask"]

        def part(x, m):
            k = _shifted(m[:, None] * x, axes)
            y = mask * torch.einsum("kt,ck...->ct...", basis, k)
            k = torch.einsum("kt,ct...->ck...", basis.conj(), mask * y)
            return (m[:, None].conj() * _shifted(k, axes, True)).sum(0)

    else:
        mask = p["mask"]

        def part(x, m):
            y = mask * _shifted(m * x, axes)
            return (m.conj() * _shifted(mask * y, axes, True)).sum(0)

    def normal(x):
        return sum(part(x.to(dtype), m) for m in maps.split(coils or len(maps)))

    return normal


def by_hand(p):
    """The simplified product: one transform there, one table, one transform back."""
    on = p["maps"].device
    p = {k: v.cpu() if torch.is_tensor(v) else v for k, v in p.items()}
    shape, maps, basis = p["shape"], p["maps"], p.get("basis")
    nd = len(shape)
    if "mask" in p and basis is None:  # the readout's transforms cancel
        axes = tuple(range(-nd, -1))
        table, maps = torch.fft.ifftshift(p["mask"], axes).to(on), maps.to(on)

        def normal(x):
            k = torch.fft.fftn(maps * x, dim=axes).mul_(table)
            return (maps.conj() * torch.fft.ifftn(k, dim=axes)).sum(0)

        # Centred transforms start in the middle: a shift there and back, which cancels
        # for even lengths but for the order of the table.
        return normal
    axes = tuple(range(-nd, 0))
    if "mask" in p:
        table = torch.einsum("at,bt,t...->ab...", basis.conj(), basis, p["mask"] + 0j)
        table, fine = torch.fft.ifftshift(table, axes), shape
    else:
        fine = tuple(2 * n for n in shape)
        F = _Plans(p["traj"] * 2, fine, torch.complex128, 1e-6, 2.0, 4)
        parts = basis[:, :, None]
        if "b" in p:  # (segments, coefficients) in one
            parts = (p["b"][:, None] * parts).flatten(0, 1)
        parts = parts.expand(-1, -1, p["traj"].shape[1]).to(torch.complex128).flatten(1)
        table = torch.empty(len(parts), len(parts), *fine, dtype=torch.complex64)
        for a in range(len(parts)):
            psf = F.adjoint(parts[a].conj() * parts)
            psf = torch.fft.fftn(torch.fft.ifftshift(psf, axes), dim=axes)
            table[a] = psf * (math.sqrt(math.prod(fine)) / math.prod(shape))
    table, maps = table.to(on), maps.to(on)
    p = {"c": p["c"].to(on)} if "c" in p else {}

    def normal(x):
        if "c" in p:
            x = (p["c"] * x).flatten(0, 1)
        k = torch.fft.fftn(maps[:, None] * x, s=fine, dim=axes)
        k = torch.einsum("ab...,cb...->ca...", table, k)
        v = torch.fft.ifftn(k, dim=axes)[(..., *(slice(n) for n in shape))]
        y = (maps[:, None].conj() * v).sum(0)
        if "c" in p:
            y = (p["c"].conj() * y.view(len(p["c"]), -1, *shape)).sum(0)
        return y

    return normal


# --- mrlang -------------------------------------------------------------------------


def encoding(p):
    import mrlang as mr

    how = {k: p[k] for k in ("mask", "traj", "basis") if k in p}
    if "traj" in p:
        how |= dict(tolerance=TOLERANCE, upsampling=UPSAMPLING)
    A = mr.Sense(p["maps"], tuple(p["x"].shape), **how)
    return mr.Segmented(A, p["b"], p["c"]) if "b" in p else A


def _one_by_one(op, x):
    for factor in reversed(op._factors()):
        x = factor(x)
    return x


def stage(name: str, p):
    """``x -> A^H A x`` by this stage, and the operators it runs."""
    if name == "eager":
        return eager(p), ()
    if name == "by-hand":
        return by_hand(p), ()
    A = encoding(p)
    if name == "operators":
        return lambda x: _one_by_one(A.H, _one_by_one(A, x)), (
            *A.H._factors(),
            *A._factors(),
        )
    if name == "fused":
        return lambda x: A.H(A(x)), (A.H, A)
    N = A.N
    if name == "algebra":
        return lambda x: _one_by_one(N, x), N._factors()
    return N, (N,)


# --- measuring ----------------------------------------------------------------------


def held(what: str) -> int:
    rows = pathlib.Path("/proc/self/status").read_text().splitlines()
    return next(int(r.split()[1]) << 10 for r in rows if r.startswith(what))


def digest(p) -> str:
    out = hashlib.sha256()
    for key in sorted(p):
        if torch.is_tensor(p[key]):
            out.update(key.encode() + p[key].contiguous().numpy().tobytes())
    return out.hexdigest()


def one(args) -> dict:
    """One stage of one case, in this process."""
    torch.set_num_threads(args.threads)
    card = args.device == "cuda"
    p, x = None, None

    def there(p):
        to = args.device
        return {k: v.to(to) if torch.is_tensor(v) else v for k, v in p.items()}

    if args.what == "memory":
        q = there(problem(args.case, small=True))
        stage(args.stage, q)[0](q["x"])
        del q
    p = problem(args.case)
    row = {"input_sha256": digest(p)}
    p = there(p)
    x = p["x"]
    if args.what == "memory" and card:  # what PyTorch gave out, plans' work space too
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run, ops = stage(args.stage, p)
        run(x), run(x)
        row["setup_peak_bytes"] = torch.cuda.max_memory_allocated() - before
        row["kept_bytes"] = torch.cuda.memory_allocated() - before
        torch.cuda.reset_peak_memory_stats()
        run(x)
        row["applying_bytes"] = torch.cuda.max_memory_allocated() - before
        return row
    if args.what == "memory":
        before = held("VmRSS")
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        run, ops = stage(args.stage, p)
        run(x), run(x)
        row["setup_peak_bytes"] = held("VmHWM") - before
        row["kept_bytes"] = held("VmRSS") - before
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        run(x)
        row["applying_bytes"] = held("VmHWM") - before
        return row

    def done():
        if card:
            torch.cuda.synchronize()

    done()
    start = time.perf_counter()
    run, ops = stage(args.stage, p)
    y = run(x)
    done()
    row["first_result_ms"] = 1e3 * (time.perf_counter() - start)
    for _ in range(2):
        y = run(x)
    times, since = [], time.perf_counter()
    while len(times) < 7 or (time.perf_counter() - since < 4 and len(times) < 200):
        start = time.perf_counter()
        y = run(x)
        done()
        times.append(1e3 * (time.perf_counter() - start))
    row["evaluation_ms"] = times
    want = torch.load(args.reference)
    if want["input_sha256"] != row["input_sha256"]:
        raise ValueError("the reference is of other inputs")
    want, y = want["y"], y.cpu()
    row["relative_l2"] = float((y.to(want) - want).norm() / want.norm())
    if ops:
        row["plan"] = [op.plan(args.device) for op in ops if hasattr(op, "plan")]
    return row


def reference(args) -> None:
    torch.set_num_threads(args.threads)
    p = problem(args.case)
    y = eager(p, torch.complex128, 1e-12, 2.0, coils=1)(p["x"])
    torch.save({"y": y, "input_sha256": digest(p)}, args.reference)


def processor(device="cpu") -> str:
    if device == "cuda":
        return torch.cuda.get_device_name()
    rows = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
    return next(r.split(":")[1].strip() for r in rows if r.startswith("model name"))


def _child(args, case, name, what, reference_, budget=None) -> dict:
    env = dict(os.environ)
    if what == "memory":
        env |= {"MALLOC_MMAP_THRESHOLD_": "65536", "MALLOC_TRIM_THRESHOLD_": "0"}
    held = ["flock", args.lock] if args.lock else []  # a card that others use too
    with tempfile.TemporaryDirectory() as cache:  # nothing remembered from before
        env["MRLANG_CACHE"] = cache
        run = [sys.executable, __file__, "one", str(args.dir), "--case", case]
        run += ["--stage", name, "--what", what, "--reference", str(reference_)]
        run += ["--threads", str(args.threads), "--device", args.device]
        if budget:
            env["MRLANG_MEMORY_BUDGET"] = str(budget)
        how = dict(env=env, capture_output=True, text=True)
        done = subprocess.run([*held, *run], timeout=3600 if held else 900, **how)
    if done.returncode:
        last = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        return {"status": "failed", "reason": last[:300]}
    return json.loads(done.stdout.splitlines()[-1])


def run(args) -> None:
    args.dir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        title, shape, coils, rank, frames, segments, cartesian = CASES[case]
        with tempfile.TemporaryDirectory() as work:
            ref = pathlib.Path(work) / "reference.pt"
            _reference = [sys.executable, __file__, "reference", str(args.dir)]
            _reference += ["--case", case, "--reference", str(ref)]
            _reference += ["--device", args.device]
            subprocess.run([*_reference, "--threads", str(args.threads)], check=True)
            compiled = None
            for name in args.stages:
                budget = None
                if name == "budget":
                    if not compiled:
                        continue
                    budget = max(compiled // 4, 1 << 20)
                row = {
                    "schemaVersion": 1,
                    "case": case,
                    "stage": name,
                    "revision": args.revision,
                    "scope": "development",
                    "configuration": {
                        "title": title,
                        "shape": shape,
                        "coils": coils,
                        "rank": rank,
                        "frames": frames,
                        "segments": segments,
                        "cartesian": cartesian,
                        "tolerance": None if cartesian else TOLERANCE,
                        "upsampling": None if cartesian else UPSAMPLING,
                        "seed": SEED,
                        "threads": args.threads,
                        "torch": torch.__version__,
                        "processor": processor(args.device),
                        "platform": platform.platform(),
                        "rtol": args.rtol if cartesian else args.rtol_nufft,
                    },
                    "budget_bytes": budget,
                    "status": "ok",
                }
                times = []
                for _ in range(args.starts):
                    row |= _child(args, case, name, "time", ref, budget)
                    if row["status"] != "ok":
                        break
                    times.append(row.pop("evaluation_ms"))
                if row["status"] == "ok":
                    row |= _child(args, case, name, "memory", ref, budget)
                    row["evaluation_ms"] = times
                    middles = [statistics.median(t) for t in times]
                    row["median_ms"] = statistics.median(middles)
                    row["range_ms"] = [min(middles), max(middles)]
                if row["status"] == "ok":
                    if not row["relative_l2"] <= row["configuration"]["rtol"]:
                        row |= dict(status="incorrect", reason="above the tolerance")
                    if name == "compiled":
                        compiled = row["applying_bytes"]
                out = args.dir / f"{case}.{name}.json"
                out.write_text(json.dumps(row, indent=1) + "\n")
                said = {
                    k: row.get(k) for k in ("status", "median_ms", "first_result_ms")
                }
                said |= {
                    k: round(row[k] / 2**20, 1)
                    for k in ("setup_peak_bytes", "kept_bytes", "applying_bytes")
                    if k in row
                }
                print(
                    case,
                    name,
                    said,
                    row.get("relative_l2"),
                    row.get("reason", ""),
                    flush=True,
                )


def rows_of(folder: pathlib.Path) -> dict:
    """``{case: {stage: row}}``; all of one revision, inputs alike within a case."""
    rows: dict = {}
    for case in CASES:
        for name in STAGES:
            path = folder / f"{case}.{name}.json"
            if path.is_file():
                rows.setdefault(case, {})[name] = json.loads(path.read_text())
    if not rows:
        raise SystemExit(f"no rows in {folder}")
    if len({r["revision"] for case in rows.values() for r in case.values()}) != 1:
        raise SystemExit("rows of several revisions")
    for case, found in rows.items():
        if len({r["input_sha256"] for r in found.values() if "input_sha256" in r}) != 1:
            raise SystemExit(f"{case}: rows of different inputs")
    return rows


def panels(args) -> None:
    """The renderer's panels 2B and 2D, a table of all rows, and the finished figure."""
    rows = rows_of(args.dir)
    first = next(iter(next(iter(rows.values())).values()))
    where = first["configuration"]["processor"]

    def said(what, configuration):
        return {
            "dataset": what,
            "revision": first["revision"],
            "configuration": configuration,
            "source": "paper/mrm/ablation.py, one JSON file per case and stage",
            "scope": "development",
        }

    def bar(row, value, lo=None, hi=None):
        family = "reference" if row["stage"] in ("eager", "by-hand") else "MRLang"
        out = {
            "label": SHORT[row["stage"]],
            "family": family,
        }
        if row["status"] != "ok":
            return out | {"status": row["status"], "reason": row["reason"]}
        out |= {"status": "ok", "value": value(row)}
        return out | ({"lo": lo(row), "hi": hi(row)} if lo else {})

    shown = [c for c in ("field", "radial", "subspace") if c in rows][0]
    four = [rows[shown][k] for k in ("eager", "by-hand", "fused", "compiled")]
    time_ = [
        bar(
            r,
            lambda r: r["median_ms"],
            lambda r: r["range_ms"][0],
            lambda r: r["range_ms"][1],
        )
        for r in four
    ]
    memory = [bar(r, lambda r: r["applying_bytes"] / 2**20) for r in four]
    series = []
    for name in STAGES[:-1]:
        points = []
        for found in rows.values():
            r = found[name]
            if r["status"] == "ok":
                points.append(
                    {"x": r["median_ms"], "y": r["relative_l2"], "status": "ok"}
                )
            else:
                points.append({"status": r["status"], "reason": r["reason"]})
        series.append({"label": SHORT[name], "points": points})
    title = CASES[shown][0]
    out = {
        "2B": {
            "kind": "bars",
            "provenance": said(title, f"{shown}; {where}; normal operator"),
            "metrics": [
                {
                    "label": "Median time (range of starts)",
                    "unit": "ms",
                    "values": time_,
                },
                {"label": "Working memory", "unit": "MiB", "values": memory},
            ],
        },
        "2D": {
            "kind": "xy",
            "provenance": said(
                f"{len(rows)} encodings", f"all cases; {where}; normal operator"
            ),
            "xLabel": "Median time (ms)",
            "yLabel": "Relative L2 error",
            "xScale": "log",
            "yScale": "log",
            "connect": False,
            "series": series,
        },
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1)
    (args.dir / "panels.json").write_text(text + "\n")
    keys = "status median_ms first_result_ms relative_l2 "
    keys += "setup_peak_bytes kept_bytes applying_bytes"
    table = [",".join(["case", "stage", *keys.split()])]
    for case, found in rows.items():
        for name, r in found.items():
            table.append(
                ",".join([case, name, *(str(r.get(k, "")) for k in keys.split())])
            )
    (args.dir / "ablation.csv").write_text("\n".join(table) + "\n")
    figure(rows, args.dir / "ablation")


def figure(rows, to) -> None:
    """Time and working memory of every stage, a column per encoding, logarithmic."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    colour = {"eager": "#f47230", "by-hand": "#f47230", "compiled": "#257de0"}
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    plt.rcParams.update(
        {"text.color": ink, "axes.labelcolor": ink, "svg.fonttype": "none"}
    )
    names = [n for n in STAGES if any(n in found for found in rows.values())]
    fig, axes = plt.subplots(
        2,
        len(rows),
        figsize=(7.1, 3.9),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    metrics = [
        ("Time of one $A^HA\\,x$ (ms)", lambda r: r["median_ms"]),
        ("Working memory (MiB)", lambda r: r["applying_bytes"] / 2**20),
    ]
    for i, (label, value) in enumerate(metrics):
        for ax, (case, found) in zip(axes[i], rows.items(), strict=True):
            for y, name in enumerate(names):
                r = found.get(name)
                if r is None:
                    continue
                if r["status"] != "ok":
                    ax.text(
                        0.02,
                        y,
                        r["status"],
                        transform=ax.get_yaxis_transform(),
                        va="center",
                    )
                    continue
                c = colour.get(name, "#8fbdf0")
                if i == 0:
                    ax.plot(r["range_ms"], [y, y], color=soft, lw=0.8, zorder=2)
                ax.plot(value(r), y, "o", ms=5.5, color=c, zorder=3)
            ax.set_xscale("log")
            good = [value(r) for r in found.values() if r["status"] == "ok"]
            low, high = min(good) / 1.8, max(good) * 5
            some = [m * 10**e for e in range(-1, 6) for m in (1, 3)]
            some = [v for v in some if low <= v <= high]
            some = (
                some if len(some) < 5 else [v for v in some if math.log10(v) % 1 == 0]
            )
            ax.set_xticks(some, [f"{v:g}" for v in some])
            ax.set_xlim(low, high)
            for name in ("eager", "compiled"):
                if found.get(name, {}).get("status") == "ok":
                    v = value(found[name])
                    text = f"{v:.0f}" if v >= 10 else f"{v:.2g}"
                    at = (v, names.index(name))
                    ax.annotate(
                        text, at, (5, 0), textcoords="offset points", va="center"
                    )
            ax.grid(axis="x", color=grid, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(soft)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", which="both", color=soft, labelcolor=soft)
            ax.minorticks_off()
            if i == 0:
                how = next(iter(found.values()))["configuration"]
                keys = ("shape", "coils", "rank", "frames", "segments")
                shape, coils, rank, frames, segments = (how[k] for k in keys)
                size = "×".join(map(str, shape)) + f", {coils} coils"
                size += f"\nrank {rank}, {frames} frames" if rank > 1 else "\n"
                size += f", {segments} seg." if segments > 1 else ""
                ax.set_title(
                    CASES[case][0].replace(", ", ",\n") + "\n",
                    fontsize=7.5,
                    weight="bold",
                )
                ax.text(
                    0.5,
                    1.02,
                    size,
                    transform=ax.transAxes,
                    ha="center",
                    color=soft,
                    fontsize=6,
                )
        axes[i][0].set_yticks(range(len(names)), [LABELS[n] for n in names])
        axes[i][0].set_ylim(len(names) - 0.5, -0.5)
        axes[i][len(rows) // 2].set_xlabel(label)
    for end in ("pdf", "svg", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "one", "reference", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--rtol-nufft", type=float, default=1e-2)
    ap.add_argument("--case", choices=list(CASES))
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--what", choices=["time", "memory"])
    ap.add_argument("--reference", type=pathlib.Path)
    ap.add_argument("--starts", type=int, default=3, help="processes that are timed")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--lock", default="", help="file that a card's users lock")
    args = ap.parse_args()
    if args.device == "cuda":
        CASES.update(CARD)
    if args.do == "run":
        if not args.revision:
            ap.error("--revision: the exact commit of the source and its libraries")
        run(args)
    elif args.do == "one":
        print(json.dumps(one(args)))
    elif args.do == "reference":
        reference(args)
    else:
        panels(args)


if __name__ == "__main__":
    main()
