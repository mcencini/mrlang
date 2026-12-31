"""``mr.distribute``: an encoding in parts gives what the whole one gives, with
the parts in one process and in several (Gloo, on the CPU)."""

import math
import os
import sys
import traceback
from unittest.mock import patch

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.distributed as dist
import torch.multiprocessing as mp

COILS, N = 5, 16  # coils that no number of parts here divides


def rand(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def radial(spokes=24, samples=32, ndim=2):
    angle = torch.arange(spokes) * 2.39996
    r = (torch.arange(samples) - samples // 2) * (N / samples)
    k = torch.stack([r * torch.cos(angle)[:, None], r * torch.sin(angle)[:, None]], -1)
    if ndim == 3:
        k = torch.cat([k, (angle.cos() * 0.9)[:, None, None] * r[:, None]], -1)
    return k


def stack():
    k = radial(12)
    z = (torch.arange(8) - 4.0).reshape(8, 1, 1, 1).expand(8, *k.shape[:-1], 1)
    return torch.cat([k.expand(8, *k.shape), z], -1)


def encodings():
    """Every kind of encoding: its maps, and what makes it from some of them."""
    flat, deep = rand(COILS, N, N), rand(COILS, 8, N, N)
    mask = (rand(N, N, seed=3).real > 0).float()
    basis = torch.linalg.qr(rand(6, 3, seed=4).real)[0].T.contiguous()
    frames = (rand(6, N, N, seed=5).real > 0).float()
    traj = radial()
    even = torch.arange(0, N, 2)
    positions = torch.cartesian_prod(even, even)
    reached = torch.stack([positions.roll(i, 0)[:40] for i in range(6)])
    shots = traj.reshape(6, 4, 32, 2)
    balls = radial(48, ndim=3).reshape(6, 8, 32, 3) * torch.tensor([1.0, 1.0, 0.5])
    kernels = mr.coil_kernels(flat, 6)

    def from_kernels(c):
        return mr.FFT((len(c), N, N), (1, 2)) @ mr.CoilKernels(c, (N, N))

    # Gridded tightly: with several threads, coils one at a time and together
    # differ by 2e-6 at the default tolerance, whose own error is 6e-4.
    tight = {"traj": balls, "basis": basis, "tolerance": 1e-6, "upsampling": 2.0}

    def whole_maps(c):
        return mr.Sense(c, **tight)

    def narrow(c):
        return mr.Sense(c, storage=torch.bfloat16, **tight)

    small, volume = rand(COILS, 4, 6, 6, seed=6), (8, N, N)
    lines = (rand(8, N, 1, seed=3).real > 0).float()
    grids = (rand(6, *volume, seed=5).real > 0).float()
    psf = rand(8, N, 40, seed=9)
    psf = psf / psf.abs()

    def kept(c, *lead, **more):
        """Maps that are never made whole: ``c`` are their k-space kernels."""
        return mr.Sense(c, (*lead, *volume), kernels=True, **more)

    def wave(c, **more):
        return mr.Wave(c, 40, psf, mask=lines, **more)

    return {
        "cartesian, kernels": (small, lambda c: kept(c, mask=grids[0])),
        "series, kernels": (small, lambda c: kept(c, 6, mask=grids)),
        "cartesian subspace, kernels": (
            small,
            lambda c: kept(c, 3, mask=grids, basis=basis),
        ),
        "3-D radial, kernels": (small, lambda c: kept(c, **{**tight, "basis": None})),
        "3-D subspace, kernels": (small, lambda c: kept(c, 3, **tight)),
        "wave": (deep, wave),
        "wave, kernels": (small, lambda c: wave(c, image_shape=volume, kernels=True)),
        "frames, a trajectory each": (
            flat,
            lambda c: mr.Sense(c, traj=shots, basis=(None,)),
        ),
        "gridded subspace": (
            flat,
            lambda c: mr.Sense(c, positions=reached, basis=basis),
        ),
        "cartesian": (flat, lambda c: mr.Sense(c, mask=mask)),
        "cartesian subspace": (flat, lambda c: mr.Sense(c, mask=frames, basis=basis)),
        "radial": (flat, lambda c: mr.Sense(c, traj=traj)),
        "radial subspace": (flat, lambda c: mr.Sense(c, traj=shots, basis=basis)),
        "3-D subspace": (deep, whole_maps),
        "3-D subspace, narrow maps": (deep, narrow),
        "stack": (
            deep,
            lambda c: mr.Sense(c, traj=stack(), tolerance=1e-6, upsampling=2.0),
        ),
        "positions": (flat, lambda c: mr.Sense(c, positions=positions)),
        "narrow maps": (flat, lambda c: mr.Sense(c, mask=mask, storage=torch.bfloat16)),
        "kernels": (kernels, from_kernels),
    }


KINDS = list(encodings())
#: An operator for each frame: its parts are built, not cut out of the whole.
BUILT = ("frames, a trajectory each",)


def close(a, b, tol=2e-6):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    assert a.shape == b.shape
    error = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))
    assert error < tol, error


def agrees(A, D, tol=2e-6):
    """``D`` is ``A``, wherever its samples are."""
    x, y = rand(*A.ishape, seed=7), rand(*A.oshape, seed=8)
    close(D(x), D.share(A(x)), tol)
    close(D.H(D.share(y)), A.H(y), tol)
    close(D.N(x), A.N(x), tol)
    b = A.H(y)
    assert torch.equal(D.N.H(x), D.N(x))
    several = torch.stack([x, b])  # a batch in front of the operator's axes
    close(D.N(several), A.N(several), tol)
    close(D.H(D(several)), A.H(A(several)), tol)
    close(mr.cg(D.N, b, iters=4, lam=0.1), mr.cg(A.N, b, iters=4, lam=0.1), 1e-4)


# --- several parts in one process -----------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_parts_on_devices_agree_with_the_whole(kind):
    maps, make = encodings()[kind]
    A = make(maps)
    three = ["cpu"] * 3
    if kind in BUILT:
        with pytest.raises(ValueError, match="Give a function that builds a part"):
            mr.distribute(A, devices=three)
    else:
        agrees(A, mr.distribute(A, devices=three))
    agrees(A, mr.distribute(lambda part: make(part(maps)), devices=three))


@pytest.mark.parametrize(
    ("parts", "low_memory", "splits"),
    [(2, None, 1), (3, None, 0), (4, None, 1), (4, True, 2), (4, False, 0)],
)
def test_the_function_of_the_normal_is_divided(parts, low_memory, splits):
    """Every device keeps ``2^-splits`` of the Toeplitz function, the largest
    thing of a subspace reconstruction, and the answer is the same."""
    maps, make = encodings()["3-D subspace"]
    A = make(maps)
    D = mr.distribute(A, devices=["cpu"] * parts, low_memory=low_memory)
    agrees(A, D)
    whole = 8 * 6 * maps[0].numel()
    for normal, _ in D.N.parts:
        held = [
            f.weights.numel() for f in normal._factors() if type(f).__name__ == "Mix"
        ]
        assert held == [whole // 2**splits]


@pytest.mark.parametrize("parts", [2, 4])
def test_kernels_stay_kernels_when_the_function_is_divided(parts):
    """No map of all the coils is made to share the function out, and the
    neighbours' coils are kernels as well."""
    kernels, make = encodings()["3-D subspace, kernels"]
    D = mr.distribute(make(kernels), devices=["cpu"] * parts)
    assert len(D._makers) == parts
    for op in (*D._makers, *(op for op, _ in D.parts)):
        C = op._factors()[1]
        assert type(C) is mr.CoilKernels and C._bank.made is None


def test_the_function_is_divided_when_it_does_not_fit():
    maps, make = encodings()["3-D subspace"]
    A = make(maps)
    with mr.memory(budget=100_000):
        D = mr.distribute(A, devices=["cpu"] * 4)
    assert len(D._makers[0]._factors()[0]._part) == 2


def test_maps_that_are_differentiated_stay_with_their_part():
    maps, make = encodings()["3-D subspace"]
    D = mr.distribute(make(maps.requires_grad_()), devices=["cpu"] * 2)
    assert D._makers is None


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_one_coil_keeps_one_map_for_all_coefficients(storage):
    """Half-precision maps of a single coil had no kernel with a basis."""
    maps = rand(1, 8, N, N)
    basis = torch.linalg.qr(rand(6, 3, seed=4).real)[0].T.contiguous()
    traj = radial(48, ndim=3).reshape(6, 8, 32, 3) * torch.tensor([1.0, 1.0, 0.5])
    A = mr.Sense(maps, traj=traj, basis=basis, storage=storage)
    assert A._factors()[1].weights.shape[:2] == (1, 1)
    x = rand(*A.ishape)
    close(A.N(x), mr.Sense(maps, traj=traj, basis=basis).N(x), 5e-3)


def test_a_slab_of_a_stack_keeps_its_own_normal():
    """The normal of some of the coils of a stack is that of these coils."""
    from mrlang import _stream

    maps, make = encodings()["stack"]
    A = make(maps)
    order = list(reversed(A._factors()))
    builders = [_stream._restrict(f, i > 0)[1] for i, f in enumerate(order)]
    some = [b(2, lambda w: w[1:3]) for b in builders]
    x = rand(*A.ishape)
    close((some[1] @ some[0]).N(x), make(maps[1:3]).N(x))


def test_one_part_is_the_operator_itself():
    maps, make = encodings()["cartesian"]
    A = make(maps)
    assert mr.distribute(A, devices=["cpu"]) is A
    if torch.cuda.device_count() < 2:
        assert mr.distribute(A) is A


def test_what_cannot_be_divided_says_so():
    maps, make = encodings()["cartesian"]
    with pytest.raises(ValueError, match="5 entries cannot be shared by 6 parts"):
        mr.distribute(make(maps), devices=["cpu"] * 6)
    with pytest.raises(ValueError, match="no axis along which"):
        mr.distribute(mr.FFT((N, N), (0, 1)), devices=["cpu"] * 2)


def frames_of(maps, mask):
    """Frames of a series, each under its own mask, all with every coil."""
    frames = mask.shape[0]
    whole = mr.Sense(maps, (frames, N, N), mask=mask)
    return whole, lambda part: mr.Sense(
        part.whole(maps), (part(mask).shape[0], N, N), mask=part(mask)
    )


def test_parts_along_an_axis_of_the_image():
    maps, mask = rand(COILS, N, N), (rand(7, N, N, seed=3).real > 0).float()
    A, make = frames_of(maps, mask)
    D = mr.distribute(make, devices=["cpu"] * 3, axis=1, image_axis=0)
    agrees(A, D)


def test_the_plan_names_the_parts():
    maps, make = encodings()["cartesian"]
    D = mr.distribute(make(maps), devices=["cpu"] * 2)
    text = D.N.plan()
    assert "2 parts on cpu, cpu; results added up" in text
    assert text.count("1 fused kernel") == 2


def test_nothing_is_left_when_it_goes():
    import gc
    import weakref

    from mrlang import _distributed

    gc.collect()
    maps, make = encodings()["radial"]
    gc.disable()
    try:
        D = mr.distribute(make(maps), devices=["cpu"] * 2)
        D.H(D(rand(N, N))), D.N(rand(N, N))
        seen = [weakref.ref(op) for op, _ in D.parts] + [weakref.ref(D.N)]
        del D
        assert [r() for r in seen] == [None] * len(seen)
        assert not any(isinstance(o, _distributed.Part) for o in gc.get_objects())
    finally:
        gc.enable()


# --- several processes ----------------------------------------------------------------


def _process(rank, size, folder, work, given):
    torch.set_num_threads(1)
    # The BSD loopback interface is named lo0, not Linux's lo.
    # Windows has no name for it that all have: Gloo asks for this machine's address.
    if sys.platform != "win32":
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/store", rank=rank, world_size=size
    )
    error = None
    try:
        globals()[work](rank, size, *given)
    except BaseException:
        error = traceback.format_exc()
    if error:
        raise RuntimeError(error)
    dist.destroy_process_group()


def processes(size, work, tmp_path, *given):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("PyTorch without Gloo")
    args = (size, str(tmp_path), work.__name__, given)
    mp.spawn(_process, args, size)


def same_everywhere(x):
    """Equal to the last bit in all processes."""
    first = x.detach().clone()
    dist.broadcast(torch.view_as_real(first), 0)
    assert torch.equal(first, x)


def work_by_host(rank, size):
    """The exchange of two processes that share a card through Gloo, which
    sends only the host's memory."""
    from mrlang import _distributed, _nufft

    _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = 1e-6, 2.0
    _distributed._by_host = lambda t, group: True
    for kind in ("3-D subspace", "3-D subspace, narrow maps", "3-D subspace, kernels"):
        maps, make = encodings()[kind]
        D = mr.distribute(make(maps))
        assert D._makers is not None
        agrees(make(maps), D)


def test_neighbours_exchange_maps_by_way_of_the_host(tmp_path):
    processes(2, work_by_host, tmp_path)


def work_all_kinds(rank, size):
    from mrlang import _nufft

    _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = 1e-6, 2.0
    for kind, (maps, make) in encodings().items():
        try:
            A = make(maps)
            built = mr.distribute(lambda part, m=make, c=maps: m(part(c)))
            D = built if kind in BUILT else mr.distribute(A)
            assert D.oshape[0] < COILS
            if kind.startswith("3-D"):  # its function in two halves
                assert (D._makers is not None) == (size == 2)
            agrees(A, D)
            agrees(A, built)
            same_everywhere(D.N(rand(*A.ishape)))
        except Exception as error:
            raise AssertionError(kind) from error


@pytest.mark.parametrize("size", [2, 3])
def test_processes_agree_with_the_whole(size, tmp_path):
    processes(size, work_all_kinds, tmp_path)


def work_solvers(rank, size):
    maps, make = encodings()["radial"]
    A = make(maps)
    D = mr.distribute(lambda part: make(part(maps)))
    y = A(rand(N, N, seed=2))
    b = D.H(D.share(y))
    step = 0.9 / mr.max_eig(A.N, b)
    tv = mr.priors.TotalVariation((-2, -1), 0.01)

    def wavelet():
        return mr.priors.Wavelet((-2, -1), 0.01)

    for solve in (
        lambda E: mr.cg(E.N, b, tol=1e-3, iters=30),
        lambda E: mr.admm(E.N, b, tv, iters=8),
        lambda E: mr.fista(E.N, b, wavelet(), step=step, iters=8),
        lambda E: mr.cg(E.N, b, iters=6, precond=mr.Circulant(E)),
    ):
        x = solve(D)
        same_everywhere(x)
        close(x, solve(A), 1e-3)

    # Frames: each process has some, and everybody all the images.
    mask = (rand(7, N, N, seed=3).real > 0).float()
    A, make = frames_of(maps, mask)
    D = mr.distribute(make, axis=1, image_axis=0)
    agrees(A, D)
    same_everywhere(D.N(rand(7, N, N)))
    # Two parts in each process, as with several cards to a computer.
    D = mr.distribute(make, axis=1, image_axis=0, devices=["cpu"] * 2)
    agrees(A, D)


def test_solvers_run_the_same_in_every_process(tmp_path):
    processes(2, work_solvers, tmp_path)


def work_cg_collectives(rank, size):
    """Replicated CG vectors leave scalar dot products local to each rank."""
    from mrlang import _native

    maps = rand(COILS, N, N)
    mask = (rand(N, N, seed=3).real > 0).float()
    a = mr.Sense(maps, mask=mask)
    normal = mr.distribute(a).N
    b = rand(N, N, seed=4)
    for count in (1, 5):
        settings = dict(iters=count, tol=0.0, lam=0.1)
        _native.solves(b)  # discard counts from the previous unsplit reference
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as calls:
            x = mr.cg(normal, b, **settings)
        steps = _native.solves(x)[0].steps
        same_everywhere(x)
        close(x, mr.cg(a.N, b, **settings), 1e-4)
        assert steps == count
        assert [c.args[0].nbytes for c in calls.call_args_list] == [b.nbytes] * steps


def test_replicated_cg_reduces_images_only(tmp_path):
    processes(2, work_cg_collectives, tmp_path)


def work_gradients(rank, size):
    maps, make = encodings()["radial"]
    y = make(maps)(rand(N, N, seed=2)) + 0.1 * rand(COILS, 24, 32, seed=5)
    target = rand(N, N, seed=6)

    def everything(E, share, c, lam):
        """An image and two losses, one of them on the samples."""
        b = E.H(share(y))
        x = mr.cg(E.N, b, lam=lam, iters=60, tol=1e-7)
        fit = (E(x) - share(y)).abs().square().sum()
        return x, (x - target).abs().square().sum(), fit

    grads = []
    for cut in (False, True):
        c = maps.clone().requires_grad_()
        lam = torch.tensor(0.5, requires_grad=True)
        if cut:
            E = mr.distribute(lambda part, c=c: make(part(c)))
            x, loss, fit = everything(E, E.share, c, lam)
            same_everywhere(x)
        else:
            x, loss, fit = everything(make(c), lambda v: v, c, lam)
        first = torch.autograd.grad(loss, (c, lam), retain_graph=True)
        # The samples' loss is each process's share: only the sum is whole.
        (second,) = torch.autograd.grad(fit, c)
        grads.append((*first, second))
    for whole, parts in zip(*grads, strict=True):
        close(parts, whole, 2e-3)

    # Weights that are not differentiated: the image alone.
    A = make(maps)
    D = mr.distribute(A)
    v = [rand(N, N, seed=9).requires_grad_() for _ in range(2)]
    for x, E, share in zip(v, (A, D), (lambda s: s, D.share), strict=True):
        (E(x) - share(y)).abs().square().sum().backward()
    close(v[1].grad, v[0].grad)

    # Forward mode.
    x, dx = rand(N, N), rand(N, N, seed=1)
    with fwAD.dual_level():
        there = fwAD.unpack_dual(D.N(fwAD.make_dual(x, dx))).tangent
    close(there, A.N(dx))


def test_gradients_are_those_of_the_whole(tmp_path):
    processes(2, work_gradients, tmp_path)


def work_written_maps(rank, size):
    """Maps written into, by every process and by one: each notices for itself."""
    maps, make = encodings()["cartesian"]
    x = rand(N, N)
    for learned in (False, True):
        c = maps.clone().requires_grad_(learned)
        whole = make(c)
        D = mr.distribute(whole)
        normal, back = D.N, D.H
        with torch.no_grad():
            normal(x)
            c.mul_(2)
            close(D(x), 2 * D.share(make(maps)(x)))
            same_everywhere(normal(x))
            close(normal(x), 4 * make(maps).N(x))
            close(back(D(x)), 4 * make(maps).N(x))
            if rank == 0:
                c.div_(2)  # its coils count once from here on, the others' four times
            close(D(x), (1 + (rank > 0)) * D.share(make(maps)(x)))
            same_everywhere(normal(x))


def test_maps_written_into_in_processes(tmp_path):
    processes(2, work_written_maps, tmp_path)


def work_training(rank, size):
    """An unrolled network under DistributedDataParallel (each process its own
    subjects), and the same on one encoding shared by the processes."""
    maps, make = encodings()["cartesian"]

    def network():
        torch.manual_seed(0)
        net = torch.nn.Conv2d(2, 2, 3, padding=1)

        class Two(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, x, sigma=None):
                both = torch.view_as_real(x).movedim(-1, -3)
                both = both.reshape(-1, 2, *x.shape[-2:])
                out = self.net(both).movedim(1, -1).contiguous()
                return x + torch.view_as_complex(out).reshape(x.shape)

        prior = mr.priors.ImplicitPrior(Two(), sigma=0.05)
        return mr.Unrolled(mr.ADMMBlock(prior, cg_iters=5), iterations=2)

    subjects = [rand(N, N, seed=20 + s) for s in range(size)]
    A = make(maps)

    def loss(model, E, s, share=lambda v: v):
        x = subjects[s]
        return (model(E.N, E.H(share(A(x)))) - x).abs().square().mean()

    alone = network()
    (sum(loss(alone, A, s) for s in range(size)) / size).backward()
    data = torch.nn.parallel.DistributedDataParallel(network())
    loss(data, A, rank).backward()
    for a, b in zip(data.parameters(), alone.parameters(), strict=True):
        if b.grad is not None:
            close(a.grad, b.grad, 1e-3)

    alone, shared = network(), network()
    loss(alone, A, 0).backward()
    D = mr.distribute(A)
    loss(shared, D, 0, D.share).backward()
    for a, b in zip(shared.parameters(), alone.parameters(), strict=True):
        if b.grad is not None:
            close(a.grad, b.grad, 1e-3)


def test_networks_train_in_parallel(tmp_path):
    processes(2, work_training, tmp_path)


def work_errors(rank, size):
    maps, make = encodings()["cartesian"]

    def broken(part):
        if part.index == 1:
            raise OSError("no such file")
        return make(part(maps))

    with pytest.raises((OSError, RuntimeError), match="no such file"):
        mr.distribute(broken)
    with pytest.raises(ValueError, match="do not fit"):
        mr.distribute(lambda part: mr.FFT((2, 8 + part.index), (1,)))
    # And the processes still agree on what comes next.
    agrees(make(maps), mr.distribute(make(maps)))
    # A group of one's own: nothing to share.
    alone = dist.new_subgroups(group_size=1)[0]
    A = make(maps)
    assert mr.distribute(A, group=alone) is A


def test_a_process_that_fails_is_an_error_in_all(tmp_path):
    processes(2, work_errors, tmp_path)


def test_part_ranges_cover_everything_once():
    from mrlang._distributed import Part

    for n in (4, 5, 17):
        for count in (1, 2, 4):
            seen = [i for k in range(count) for i in range(n)[Part(k, count).range(n)]]
            assert seen == list(range(n))
            sizes = [len(range(n)[Part(k, count).range(n)]) for k in range(count)]
            assert max(sizes) == math.ceil(n / count) and max(sizes) - min(sizes) <= 1
