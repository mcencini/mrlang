"""Development only. Exercise #419 using the processor test library.

PYTHONPATH=src:src/tests python -m bench.schedule_forced --count 100
Needs a matching CPU runtime. Use one process and one Python thread.
The test-only shim can go away once the library exposes named plans.
"""

import argparse
import ctypes
import json
import random
import tempfile
from pathlib import Path
from unittest.mock import patch

import card_on_host
import test_composed as ref
import torch
from mrlang import _packed, _runtime

from bench.schedule_experiment import evaluate_native
from bench.schedule_trace import decision

# Interpose only at the planner call in a temporary translation unit. Keep
# the library's real limits, setup, workspace sizing and execution paths.
HOOK = r"""
static std::string requested, actual;
static std::vector<compose::Candidate> choices;
extern "C" void ask(const char *name) {
  requested = name;
  actual.clear();
  choices.clear();
}
extern "C" const char *selected() { return actual.c_str(); }
extern "C" int entries() { return int(choices.size()); }
extern "C" const char *entry(int i, int *state, const char **reason) {
  const auto &c = choices.at(i);
  *state = int(c.state);
  *reason = c.plan.why;
  return c.name.c_str();
}
static compose::Plan probe(const compose::Factor *f, int64_t n,
                           const compose::Limits &l) {
  if (requested.empty())
    choices = compose::plans(f, n, l);
  auto p = requested.empty() ? compose::plan(f, n, l)
                             : compose::plan(f, n, l, requested);
  if (p.good)
    actual = compose::name_of(p);
  return p;
}
"""


def library(out):
    source = card_on_host.RUNTIME / "cuda/lines/any.cu"
    text = source.read_text()
    start = 'extern "C" void* mrlang_lines_any('
    site = "any->plan = compose::plan("
    if text.count(start) != 1 or text.count(site) != 1:
        raise RuntimeError("review the native forcing interface")
    text = text.replace(start, HOOK + start).replace(site, "any->plan = probe(")
    (out / "probe.cu").write_text(text)
    lib = card_on_host.for_processor(out, str(out / "probe"))
    lib.ask.argtypes = [ctypes.c_char_p]
    lib.ask.restype = None
    lib.entry.restype = lib.selected.restype = ctypes.c_char_p
    return ref._composed._entries(lib)


def product(seed):
    if seed % 2:
        return ref._sheared(seed, 24)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    grid = tuple(rng.choice((2, 4, 6, 8, 10, 12, 16)) for _ in range(3))
    count = rng.randint(2, 5)
    row = torch.randn(1, count, dtype=torch.complex64, generator=gen)
    factors = [ref.mr.Mix(row, (count, *grid)), ref.Reshape(grid, (1, *grid))]
    for axis in rng.sample(range(3), rng.randint(1, 3)):
        f = ref.FFT(grid, (axis,), centered=False)
        k = torch.randn(3, dtype=torch.float64, generator=gen)
        factors.extend([f, ref.Ramp(grid, k, axis), f.H])
    back = [f.H for f in reversed(factors)]
    return rng.choice([factors, back, factors + back])


def audit(lib, seed, factors, context, repeats, reference=None):
    op = ref._Compose(factors[::-1], simple=True)

    def make(name):
        lib.ask(name.encode())
        return ref._composed.composed(op, torch.device("cpu"))

    default = make("")
    selected = lib.selected().decode()
    candidates = []
    for i in range(lib.entries()):
        state, reason = ctypes.c_int(), ctypes.c_char_p()
        name = lib.entry(i, ctypes.byref(state), ctypes.byref(reason)).decode()
        candidates.append(
            dict(
                name=name,
                state=("eligible", "not_representable", "not_compiled")[state.value],
                reason=(reason.value or b"").decode(),
            )
        )
    if isinstance(default, str):
        return decision(
            dict(
                case=dict(context, seed=seed),
                refused=default,
                candidates=candidates,
                level="plan",
                parent="cpu",
                decision="none",
                selected=None,
                trial_ms={},
                skip_reason=default,
            )
        )
    row = dict(
        case=dict(context, seed=seed, input=op.ishape, output=op.oshape),
        level="plan",
        parent="cpu",
        candidates=candidates,
        selected=selected,
        decision="formula",
        trial_ms={},
        skip_reason="numerical validation",
    )
    decision(row)
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=gen)
    before = torch.randn(op.oshape, dtype=torch.complex64, generator=gen)
    if reference is None:
        want = x.to(torch.complex128)
        for f in factors:
            want = ref.applied(f, want)
    else:
        want = reference(x)
    errors = {}
    for c in candidates:
        if c["state"] != "eligible":
            continue
        name = c["name"]
        made = make(name)
        if isinstance(made, str) or lib.selected().decode() != name:
            raise RuntimeError((seed, name, made))
        c.update(work_bytes=8 * made.work, moved_bytes=made.moved)
        for add in (False, True):
            got = made._apply_native(x.clone(), before.clone(), add=add)
            expected = want + before if add else want
            err = float((got - expected).abs().max() / expected.abs().max())
            if not err < 2e-5:
                errors[name] = f"add={add} relative max error {err}"
    row["wrong_results"] = errors
    if not repeats:
        return decision(row)

    def prepare(name):
        made = make(name)
        if isinstance(made, str):
            raise RuntimeError((seed, name, made))
        forced = dict(row, selected=lib.selected().decode(), decision="forced")
        return forced, lambda: made._apply_native(x, out)

    def check(name, got):
        if not (got - want).abs().max() < 2e-5 * want.abs().max():
            raise ArithmeticError((seed, name))

    out = torch.empty_like(before)
    return evaluate_native(
        row,
        prepare,
        check=check,
        synchronize=lambda: None,
        repeats=repeats,
        seed=context.get("order_seed", seed),
    )


def sense(lib, context, repeats):
    """Run the same lowered product under every available CPU plan."""
    from mrlang import _lattice

    from bench import schedule_cpu_routes as routes

    for case, operator, pattern in (
        ("plane256", "adjoint", "explicit"),
        ("plane512", "adjoint", "explicit"),
        ("pf48", "normal", "explicit"),
        ("pf96", "normal", "explicit"),
        ("3x2", "normal", "explicit"),
        ("3x2-control", "normal", "explicit"),
        ("3x2-control", "normal", "shifted"),
    ):
        shape, stride = routes.CASES[case]
        mask = routes._mask(pattern, shape, stride, partial=case.startswith("pf"))
        info = dict(context, workload=case, operator=operator, pattern=pattern)
        fold = routes._grid(_lattice, mask, shape, info)
        if fold != (2 if case == "3x2" else 2 * stride):
            raise routes.Miss("unexpected lattice")
        if len(shape) == 3:
            mask = mask[..., None]
        gen = torch.Generator().manual_seed(404)
        maps = torch.randn(8, *shape, dtype=torch.complex64, generator=gen)
        a = ref.mr.Sense(maps, mask=mask)
        target = a.N if operator == "normal" else a.H
        op = _lattice.stand_in(target, torch.device("cpu"))
        routes._check_folds(_lattice, op, fold, info)

        def reference(x, operator=operator, maps=maps, mask=mask):
            return routes._reference(
                operator, maps.to(torch.complex128), mask, x.to(torch.complex128)
            )

        yield audit(lib, 404, list(reversed(op._factors())), info, repeats, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="explicit development draws"
    )
    parser.add_argument(
        "--order-offset", type=int, default=0, help="change timing order only"
    )
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--start", type=int, default=41200)
    parser.add_argument("--repeats", type=int, default=0, help="paired timing rounds")
    parser.add_argument("--sense", action="store_true", help="fixed CPU fold cases")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.count < 1 or args.repeats < 0 or args.repeats == 1:
        parser.error("need products and either zero or at least two rounds")
    if args.sense and (args.seeds or args.order_offset):
        parser.error("seed options apply only to development draws")
    seeds = args.seeds or range(args.start, args.start + args.count)

    def metadata(seed):
        if args.order_offset:
            return dict(context, order_seed=seed + args.order_offset)
        return context

    torch.set_num_threads(args.threads)
    with tempfile.TemporaryDirectory() as tmp:
        lib = library(Path(tmp))
        context = dict(
            probe=_packed.content(Path(lib._name)),
            runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
            fft=_runtime.fft_library(),
            torch=torch.__version__,
            threads=torch.get_num_threads(),
            precision="complex64",
        )
        failed = False
        tested = 0
        with patch.object(ref._composed, "_library", return_value=lib):
            rows = (
                sense(lib, context, args.repeats)
                if args.sense
                else (
                    audit(lib, seed, product(seed), metadata(seed), args.repeats)
                    for seed in seeds
                )
            )
            for row in rows:
                tested += row["selected"] is not None
                print(json.dumps(row, allow_nan=False), flush=True)
                failed |= bool(row.get("wrong_results"))
        raise SystemExit(int(failed or not tested))
