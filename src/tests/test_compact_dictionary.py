"""Numerics and memory contract for approximate compact dictionary storage."""

import weakref

import mrlang as mr
import pytest
import torch
from mrlang._compact_dictionary import CompactDictionary


@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_against_decoded_double(kind, signal, monkeypatch):
    gen = torch.Generator().manual_seed(254)
    atoms = torch.randn(1025, 7, dtype=kind, generator=gen)
    raw = atoms.to(torch.complex128 if atoms.is_complex() else torch.float64)
    size = raw.norm(dim=1, keepdim=True)
    unit = raw / size
    if atoms.is_complex():
        unit = torch.view_as_complex(torch.view_as_real(unit).half().double())
    else:
        unit = unit.half().double()
    unit = unit / unit.norm(dim=1, keepdim=True)
    values = torch.arange(len(atoms) * 2).view(-1, 2)
    d = CompactDictionary(atoms, values)
    ptr = weakref.ref(atoms)
    del atoms
    assert ptr() is None
    assert d._codes.dtype == torch.float16
    assert d._codes.nbytes + d._over.nbytes == len(d) * (7 * kind.itemsize // 2 + 4)
    seen = []
    decode = d._decode

    def track(where):
        result = decode(where)
        seen.append(len(result))
        return result

    monkeypatch.setattr(d, "_decode", track)
    x = torch.randn(3, 24, 7, dtype=signal, generator=gen).transpose(1, 2)
    z = x.movedim(1, -1).cdouble()
    ref = (z @ unit.cdouble().mH).abs().argmax(-1)
    row = unit[ref]
    by = (row.conj() * z).sum(-1)
    with torch.autocast("cpu"):
        fit = d.match(x, 1)
    assert fit.index.dtype == torch.int32
    assert torch.equal(fit.index, ref)
    assert torch.equal(fit.values, values[ref].movedim(-1, 0))
    torch.testing.assert_close(
        fit.scale.cdouble(), by / size[ref, 0], atol=2e-6, rtol=2e-6
    )
    result = d.project(x, -2)
    assert result is x
    torch.testing.assert_close(
        x.cdouble(), (row * by[..., None]).movedim(-1, 1), rtol=2e-6, atol=2e-6
    )
    # The two score blocks (64 + 8) share a single pass over the rows.
    # The last decode gathers the selected rows for all 72 voxels.
    assert seen == [512, 512, 1, 72] * 2


@pytest.mark.parametrize("native", [False, True])
def test_saved_gradient_and_jvp(monkeypatch, native):
    gen = torch.Generator().manual_seed(255)
    d = CompactDictionary(
        torch.randn(72, 5, dtype=torch.complex64, generator=gen), native=native
    )
    prior = mr.priors.InDictionary(d, axis=-1)
    x = torch.randn(67, 5, dtype=torch.complex64, generator=gen, requires_grad=True)
    v = torch.randn(67, 5, dtype=torch.complex64, generator=gen)
    row = d._decode(d.match(x, -1).index.long())
    expected = row * (row.conj() * v).sum(-1, keepdim=True)
    with torch.autograd.forward_ad.dual_level():
        z = torch.autograd.forward_ad.make_dual(x, v)
        actual = torch.autograd.forward_ad.unpack_dual(prior.prox(z, 1.0)).tangent
        torch.testing.assert_close(actual, expected)
    y = prior.prox(x, 1.0)

    def refuse(*_):
        raise AssertionError("saved-label derivative must not search")

    monkeypatch.setattr(d, "_nearest" if native else "_best", refuse)
    monkeypatch.setattr(d, "_dense_indices", refuse)
    (grad,) = torch.autograd.grad(y, x, v)
    torch.testing.assert_close(grad, expected)


def test_ties_and_scale():
    atoms = torch.tensor([[1.0, 0.0]]).repeat(1025, 1)
    atoms[511] = torch.tensor([0.0, 1e12])
    atoms[-1] = torch.tensor([0.0, 1e-12])
    d = CompactDictionary(atoms)
    fit = d.match(torch.tensor([[0.0, 0.0], [0.0, 2j]]))
    assert fit.index.tolist() == [0, 511]
    torch.testing.assert_close(
        fit.scale, torch.tensor([0.0, 2e-12j]), atol=0.0, rtol=1e-6
    )
    assert d.match(torch.empty(2, 0)).index.shape == (0,)
    assert d.match(torch.ones(2)).index.ndim == 0


def test_invalid():
    for value in (0.0, float("nan"), float("inf"), 1e-40):
        with pytest.raises(ValueError):
            CompactDictionary(torch.tensor([[value]]))
    d = CompactDictionary(torch.ones(2, 3, dtype=torch.complex64))
    for image, error in (
        (torch.ones(3), ValueError),
        (torch.ones(3, dtype=torch.complex128), TypeError),
        (torch.full((3,), torch.inf, dtype=torch.complex64), ValueError),
    ):
        with pytest.raises(error):
            d.match(image)


def test_approximation_can_switch_a_label():
    # The second direction is an exact match before its small component rounds away.
    rows = torch.tensor([[1.0, 0.0], [1.0, 1.0e-8]])
    assert torch.equal(rows.half()[0], rows.half()[1])
    d = CompactDictionary(rows)
    assert d.match(rows[1]).index.item() == 0


def test_small_and_large_voxel_batches_agree():
    gen = torch.Generator().manual_seed(1254)
    d = CompactDictionary(torch.randn(400, 4, dtype=torch.complex64, generator=gen))
    x = torch.randn(4, 576, dtype=torch.complex64, generator=gen)
    assert d._tile() * min(d._voxels, d._scores // d._tile()) <= 32768
    expected = d.match(x)
    onto = d.project(x.clone())
    d._voxels = 64
    got = d.match(x)
    assert torch.equal(got.index, expected.index)
    assert torch.equal(got.scale, expected.scale)
    assert torch.equal(d.project(x.clone()), onto)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_inplace_discards_labels(axis, monkeypatch):
    gen = torch.Generator().manual_seed(762)
    d = CompactDictionary(torch.randn(16, 5, generator=gen))
    x = torch.randn(19, 17, 5, generator=gen).movedim(-1, axis).contiguous()
    ref = mr.priors.InDictionary(d, axis=axis).prox(x.clone().requires_grad_(), 1)
    original = torch.Tensor.new_empty

    def checked(tensor, *args, **kwargs):
        if kwargs.get("dtype") == torch.int32:
            raise AssertionError("in-place projection allocated a full label map")
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_empty", checked)
    assert d.project(x, axis) is x
    assert torch.equal(x, ref)


@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_native_tail_and_group_bounds(kind, signal, monkeypatch):
    gen = torch.Generator().manual_seed(765)
    atoms = torch.randn(1025, 5, dtype=kind, generator=gen)
    atoms[511] = atoms[512] = atoms[1024] = atoms[63]
    d = CompactDictionary(atoms, native=True)
    x = torch.randn(1031, 5, dtype=signal, generator=gen)
    x[0] = atoms[63]
    x[1] = 0
    x[-1] = atoms[1023]
    x[1024] = atoms[63]
    rows = d._decode(slice(None))
    z = x.cdouble()
    scores = (z @ rows.cdouble().mH).abs()
    seen = []
    decode = d._decode

    def track(where):
        result = decode(where)
        if isinstance(where, slice):
            seen.append(len(result))
        return result

    monkeypatch.setattr(d, "_decode", track)
    fit = d.match(x, 1)
    assert seen == [512, 512, 1] * 2
    assert fit.index[[0, 1, 1024, -1]].tolist() == [63, 0, 63, 1023]
    selected = fit.index.long()
    loss = scores.amax(1) - scores.gather(1, selected[:, None]).flatten()
    assert (loss <= 2e-6 * z.norm(dim=1)).all()
    unit = rows[selected].cdouble()
    by = (unit.conj() * z).sum(1)
    torch.testing.assert_close(
        fit.scale.cdouble(), by * d._over[selected], rtol=2e-6, atol=2e-6
    )
    torch.testing.assert_close(
        d.project(x.clone(), 1).cdouble(), unit * by[:, None], rtol=2e-6, atol=2e-6
    )


@pytest.mark.parametrize("n", [1, 63, 64, 65, 511, 512, 513])
def test_native_singleton_winner_and_zero_signal(n):
    rows = torch.tensor([[1.0, 0.0]]).repeat(n, 1)
    rows[-1] = torch.tensor([0.0, 1.0])
    d = CompactDictionary(rows, native=True)
    x = torch.tensor([[0.0, 0.0, 0.0], [1e-30, 0.0, 1e30]])
    assert d.match(x).index.tolist() == [n - 1, 0, n - 1]
    with pytest.raises(ValueError):
        d.match(torch.full((2, 1), torch.nan))


def test_older_cpu_module(monkeypatch):
    from mrlang import _compact_dictionary

    monkeypatch.setattr(_compact_dictionary, "formula_library", lambda kind: object())
    atoms = torch.eye(3)
    assert CompactDictionary(atoms).match(atoms).index.tolist() == [0, 1, 2]
    with pytest.raises(NotImplementedError, match="newer CPU formula"):
        CompactDictionary(atoms, native=True)


@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_reuse_matches_one_block(kind, signal, monkeypatch):
    gen = torch.Generator().manual_seed(765)
    atoms = torch.randn(1025, 4, dtype=kind, generator=gen)
    atoms[512] = atoms[1024] = atoms[7]
    d = CompactDictionary(atoms)
    x = torch.randn(4, 1103, dtype=signal, generator=gen)
    x[:, 0] = atoms[7]
    x[:, 1024] = 0
    before = CompactDictionary(atoms)
    monkeypatch.setattr(before, "_batch", lambda: 64)
    assert d._batch() == 1024
    first = before.match(x)
    fit = d.match(x)
    assert fit.index[[0, 1024]].tolist() == [7, 0]
    assert torch.equal(first.index, fit.index)
    assert torch.equal(first.scale, fit.scale)
    assert torch.equal(before.project(x.clone()), d.project(x.clone()))
    probe = torch.randn(x.shape, dtype=signal, generator=gen)

    def derivative(dictionary):
        v = x.clone().requires_grad_()
        y = mr.priors.InDictionary(dictionary).prox(v, 1.0)
        return torch.autograd.grad(y, v, probe)[0]

    assert torch.equal(derivative(before), derivative(d))


@pytest.mark.parametrize("k", [1, 31, 255, 513])
def test_query_budget(k):
    d = CompactDictionary(torch.ones(1025, k))
    step = min(d._voxels, d._scores // d._tile())
    assert step * d._tile() <= d._scores
    assert d._batch() % step == 0
    assert d._batch() <= 1024
    assert d._batch() == step or d._batch() * k <= d._scores


@pytest.mark.parametrize(
    "k,rows",
    [(1, 1), (3, 63), (4, 400), (8, 512), (1, 513), (3, 1024), (4, 1025), (8, 1537)],
)
@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_dense_native_matches_grouped_search(k, rows, kind, signal):
    class Grouped(CompactDictionary):
        _short = 0

    gen = torch.Generator().manual_seed(775)
    atoms = torch.randn(rows, k, dtype=kind, generator=gen)
    atoms[-1] = atoms[0]
    d = CompactDictionary(atoms, native=True)
    ref = Grouped(atoms, native=True)
    assert d._dense == (rows <= 512)
    assert d._stream == (rows > 512)
    assert not ref._dense and not ref._stream
    assert (d._length is not None) == (atoms.is_complex() and d._dense)
    if d._length is not None:
        assert d._length.nbytes == 4 * rows
    x = torch.randn(17, 61, k, dtype=signal, generator=gen)
    x[0, 0] = atoms[0]
    x[0, 1] = 0
    x[-1, -1] *= 1e-30
    x[-1, -2] *= 1e30
    for axis in (0, 1, 2):
        a = x.movedim(-1, axis).contiguous()
        match = d.match(a, axis)
        expected = ref.match(a, axis)
        # Every nonzero one-coefficient direction spans the same line.
        # Rounding its magnitude can favor a different row in both paths.
        if k > 1 or rows == 1:
            assert match.index[0, 0] == 0
        assert match.index[0, 1] == 0
        assert torch.equal(match.index, expected.index)
        assert torch.equal(match.scale, expected.scale)
        assert torch.equal(d.project(a.clone(), axis), ref.project(a.clone(), axis))
    for value in (float("inf"), float("nan")):
        x[0, 0, 0] = value
        with pytest.raises(ValueError, match="finite"):
            d.match(x, -1)


def test_native_dense_limits_and_older_abi(monkeypatch):
    from mrlang import _compact_dictionary

    lib = _compact_dictionary._library()

    class Previous:
        mrlang_cpu_formula_nearest = lib.mrlang_cpu_formula_nearest
        mrlang_cpu_formula_group = lib.mrlang_cpu_formula_group

    for shape in [(513, 9), (32, 9)]:
        d = CompactDictionary(torch.ones(shape), native=True)
        assert not d._dense and not d._stream
    monkeypatch.setattr(_compact_dictionary, "formula_library", lambda kind: Previous())
    d = CompactDictionary(torch.eye(4), native=True)
    assert not d._dense
    assert d.match(torch.eye(4)).index.tolist() == list(range(4))


def test_native_index_only_module(monkeypatch):
    from mrlang import _compact_dictionary

    lib = _compact_dictionary._library()

    class IndexOnly:
        mrlang_cpu_formula_nearest = lib.mrlang_cpu_formula_nearest
        mrlang_cpu_formula_group = lib.mrlang_cpu_formula_group
        mrlang_cpu_formula_nearest_dense = lib.mrlang_cpu_formula_nearest_dense

    monkeypatch.setattr(
        _compact_dictionary, "formula_library", lambda kind: IndexOnly()
    )
    d = CompactDictionary(torch.eye(4), native=True)
    assert d._dense and d.match(torch.eye(4)).index.tolist() == list(range(4))
    atoms = torch.eye(4).repeat(256, 1)
    d = CompactDictionary(atoms, native=True)
    assert not d._dense and not d._stream
    assert d.match(torch.eye(4)).index.tolist() == list(range(4))


@pytest.mark.parametrize("option", [{}, {"ordered": True}, {"regroup": True}])
def test_native_streamed_derivatives(option):
    class Grouped(CompactDictionary):
        _short = 0

    gen = torch.Generator().manual_seed(778)
    atoms = torch.randn(1025, 4, dtype=torch.complex64, generator=gen)
    atoms[511] = atoms[512] = atoms[1024]
    x = torch.randn(4, 1033, dtype=torch.complex64, generator=gen)
    x[:, 0] = atoms[-1]
    x[:, 1] = 0
    v = torch.randn(4, 1033, dtype=torch.complex64, generator=gen)

    def derivatives(cls):
        d = cls(atoms, native=True, **option)
        assert d.match(x).index[:2].tolist() == [511, 0]
        prior = mr.priors.InDictionary(d)
        primal = x.clone().requires_grad_()
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(primal, v)
            tangent = torch.autograd.forward_ad.unpack_dual(
                prior.prox(dual, 1.0)
            ).tangent
        y = prior.prox(primal, 1.0)
        (grad,) = torch.autograd.grad(y, primal, v)
        return y, tangent, grad

    for new, old in zip(
        derivatives(CompactDictionary), derivatives(Grouped), strict=True
    ):
        assert torch.equal(new, old)


@pytest.mark.parametrize("regroup", [False, True])
@pytest.mark.parametrize("k,rows", [(1, 513), (4, 1025), (5, 4096), (8, 4179)])
@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_ordered_native_matches_exhaustive(k, rows, kind, signal, regroup):
    from mrlang._compact_dictionary import _library

    symbol = "mrlang_cpu_formula_compact" + ("_indexed" if regroup else "")
    if not hasattr(_library(), symbol):
        pytest.skip("CPU module lacks requested native FP16 search")
    rng = torch.Generator().manual_seed(781)

    def sample(n, dtype=kind):
        return torch.randn(n, k, dtype=dtype, generator=rng)

    # Tight clusters, a loose group, a nearly coincident group, and an
    # identical atom in the final group. The last panel can have a tail.
    atoms = sample((rows + 63) // 64).repeat_interleave(64, 0)[:rows]
    atoms += 1e-4 * sample(rows)
    atoms[64:128] = sample(64)
    atoms[-1] = atoms[0]
    if regroup:
        atoms = atoms[torch.randperm(rows, generator=rng)]
    d = CompactDictionary(atoms, native=True, ordered=not regroup, regroup=regroup)
    ref = CompactDictionary(atoms, native=True)
    assert d._reach is not None
    assert d._length.nbytes == rows * 4
    assert d._reach.nbytes == ((rows + 63) // 64) * (12 if regroup else 8)
    if regroup:
        assert d._order.nbytes == rows * 4
        assert torch.equal(d._order.sort().values, torch.arange(rows))
        for group in d._order.split(64):
            assert (group[1:] > group[:-1]).all()
    x = sample(1035, signal)
    x[:8] = atoms[::64][:8]
    x[8] = 0
    x[9] *= 1e-38
    x[10] *= 1e35
    x = x.view(15, 69, k).movedim(2, 1)
    for axis, image in [(1, x), (0, x.movedim(1, 0))]:
        got, want = d.match(image, axis), ref.match(image, axis)
        assert torch.equal(got.index, want.index)
        assert torch.equal(got.scale, want.scale)
        assert torch.equal(
            d.project(image.clone(), axis), ref.project(image.clone(), axis)
        )
    x[-1, :, -1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        d.match(x, 1)


def test_ordered_native_fallback(monkeypatch):
    from mrlang import _compact_dictionary as compact

    atoms = torch.eye(4).repeat(257, 1)
    with pytest.raises(ValueError, match="native"):
        CompactDictionary(atoms, ordered=True)
    with pytest.raises(TypeError, match="ordered"):
        CompactDictionary(atoms, native=True, ordered=1)
    lib = compact._library()

    class Previous:
        mrlang_cpu_formula_group = lib.mrlang_cpu_formula_group
        mrlang_cpu_formula_nearest = lib.mrlang_cpu_formula_nearest
        mrlang_cpu_formula_nearest_dense_scores = (
            lib.mrlang_cpu_formula_nearest_dense_scores
        )

    class Reject(Previous):
        def mrlang_cpu_formula_compact_prepare(*args):
            return 0

        def mrlang_cpu_formula_compact(*args):
            pytest.fail("unvalidated decoder")

    for module in (Previous, Reject):
        monkeypatch.setattr(compact, "formula_library", lambda kind, m=module: m)
        d = CompactDictionary(atoms, native=True, ordered=True)
        assert d._reach is d._length is None
        assert d.match(torch.eye(4)).index.tolist() == list(range(4))


def test_regroup_ties_and_original_values():
    # The first maximum is in the last panel visited. All negative
    # directions tie with it, but have different scales and values.
    from mrlang._compact_dictionary import _library

    if not hasattr(_library(), "mrlang_cpu_formula_compact_indexed"):
        pytest.skip("CPU module lacks indexed compact matching")
    atoms = torch.zeros(4098, 2)
    atoms[:, 0] = -3
    atoms[0] = torch.tensor([0, 2])
    atoms[1, 0] = 4
    values = torch.arange(len(atoms)).view(-1, 1)
    d = CompactDictionary(atoms, values, native=True, regroup=True)
    assert d._order[-1] == 1
    x = torch.tensor([[8, 0, 0], [0, 6, 0]], dtype=torch.float32)
    match = d.match(x)
    assert match.index.tolist() == [1, 0, 0]
    assert match.values.tolist() == [[1, 0, 0]]
    assert match.scale.tolist() == [2, 3, 0]
    torch.testing.assert_close(d.project(x.clone()), x)


def test_regroup_controls_and_previous_module(monkeypatch):
    from mrlang import _compact_dictionary as compact

    atoms = torch.eye(4).repeat(256, 1)
    with pytest.raises(ValueError, match="native"):
        CompactDictionary(atoms, regroup=True)
    with pytest.raises(TypeError, match="regroup"):
        CompactDictionary(atoms, native=True, regroup=1)
    with pytest.raises(ValueError, match="only one"):
        CompactDictionary(atoms, native=True, ordered=True, regroup=True)
    lib = compact._library()

    class Previous:
        def __getattr__(self, name):
            if name.endswith(("_indexed", "_groups")):
                raise AttributeError(name)
            return getattr(lib, name)

    monkeypatch.setattr(compact, "formula_library", lambda kind: Previous())
    d = CompactDictionary(atoms, native=True, regroup=True)
    assert d._order is d._length is d._reach is None
    assert d.match(torch.eye(4)).index.tolist() == list(range(4))
