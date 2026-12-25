"""The splits of total variation in half precision (runtime/common/halves.h): less
memory for ADMM, and the same image to a ten thousandth."""

import mrlang as mr
import pytest
import torch
from mrlang import _native
from test_generalized_variation import problem
from test_one_array import cards  # noqa: F401

P = mr.priors
AXES = (0, 1, 2)
LITTLE = 4e-4  # these images are noise, and the weights remove most of it
PRIORS = {
    "tv": lambda w: P.TotalVariation(AXES, 0.1 * w),
    "a direction alone": lambda w: P.TotalVariation(AXES, 0.1 * w, isotropic=False),
    "tgv": lambda w: P.TotalGeneralizedVariation(AXES, 0.1 * w),
    "tv and l1": lambda w: [P.TotalVariation(AXES, 0.1 * w), P.L1(0.05 * w)],
}


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.fixture
def solve(monkeypatch):
    """The image, and how many images the loop holds."""
    monkeypatch.setenv("MRLANG_PLACES", "0")
    held, own = [], _native._launch

    def launch(name, pool, *rest):
        if name == "admm":
            arrays = {t.untyped_storage().data_ptr(): t for t in pool.buffers}
            held.append(sum(t.untyped_storage().nbytes() for t in arrays.values()))
        return own(name, pool, *rest)

    monkeypatch.setattr(_native, "_launch", launch)

    def run(name, halves, scale=1.0, **how):
        monkeypatch.setenv("MRLANG_HALVES", str(int(halves)))
        normal, b = problem((18, 12, 14))
        given = {"iters": 60} | how
        with torch.no_grad():
            x = mr.admm(normal, scale * b, PRIORS[name](scale), **given)
        return x, held[-1] / (8 * b.numel())

    return run


@pytest.mark.parametrize("name", list(PRIORS))
def test_halves_change_little_and_save_memory(name, solve):
    want, more = solve(name, False)
    got, less = solve(name, True)
    assert 0 < rel(got, want) < LITTLE
    assert more - less == pytest.approx(4.5 if name == "tgv" else 1.5, abs=0.01)


def test_no_halves_where_digits_are_asked_for(solve):
    many = solve("tv", True, iters=_native.ROUGH + 1)
    assert torch.equal(many[0], solve("tv", False, iters=_native.ROUGH + 1)[0])


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_halves_know_no_unit(scale, solve):
    want = solve("tgv", False, scale)[0]
    assert rel(solve("tgv", True, scale)[0], want) < LITTLE


@pytest.mark.parametrize(
    "how", [{"rho": [0.5, 0.3, 0.2]}, {"hogwild": True, "iters": 30}, {"x0": 0.7}]
)
def test_halves_with_other_settings(how, solve):
    if "x0" in how:
        how = {"x0": how["x0"] * problem((18, 12, 14))[1]}
    want = solve("tgv", False, **how)[0]
    assert rel(solve("tgv", True, **how)[0], want) < LITTLE


def test_halves_where_nothing_is_differentiated(solve):
    """Gradients enabled, but nobody can ask for one: the same as without."""
    normal, b = problem((18, 12, 14))
    want, held = solve("tv", True)
    x = mr.admm(normal, b, PRIORS["tv"](1.0), iters=60)
    assert torch.equal(x, want)
    prior = P.TotalVariation(AXES, torch.tensor(0.1, requires_grad=True))
    y = mr.admm(normal, b, prior, iters=60)
    assert y.requires_grad and 0 < rel(y.detach(), want) < LITTLE


def test_halves_on_a_card(cards, monkeypatch, solve):  # noqa: F811
    """The card's code, built for the CPU."""
    if cards is None:
        pytest.skip("no g++ or no C++ sources")
    shape = (5, 4, 6)
    b, d = problem(shape)[1], torch.rand(shape) + 0.2

    def run(halves):
        monkeypatch.setenv("MRLANG_HALVES", str(halves))
        with torch.no_grad():
            return mr.admm(lambda v: d * v, b, PRIORS["tgv"](1.0), iters=5, cg_iters=3)

    want = run(1)
    monkeypatch.setattr(_native, "solver_library", lambda _, wide=False: cards[wide])
    assert rel(run(1), want) < LITTLE
    assert 0 < rel(run(1), run(0)) < LITTLE
