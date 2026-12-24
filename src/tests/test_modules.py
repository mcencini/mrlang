"""A network written in mrlang (encodings, solver steps, a denoiser) is used as any
PyTorch module: trained, saved, copied, compiled, loaded in workers, distributed."""

import copy
import dataclasses
import io
import pickle

import mrlang as mr
import pytest
import torch
from test_algebra import DEVICES, cplx, rel
from torch import nn

N = 16


def scan(seed: int):
    """Maps, a trajectory, samples and an image, as a dataset would give them."""
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(3, N, N, dtype=torch.complex64, generator=g)
    maps = maps / maps.abs().square().sum(0).sqrt()
    traj = (torch.rand(400, 2, generator=g) - 0.5) * N
    y = torch.randn(3, 400, dtype=torch.complex64, generator=g)
    return maps, traj, y, torch.randn(N, N, dtype=torch.complex64, generator=g)


class Scans(torch.utils.data.Dataset):
    """Scans whose operators are made by the dataset."""

    def __len__(self):
        return 4

    def __getitem__(self, i):
        maps, traj, y, truth = scan(i)
        return mr.Sense(maps, traj=traj), y, truth


class Model(nn.Module):
    """MoDL: two steps of ADMM around a small network."""

    def __init__(self, seed: int = 0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Conv2d(2, 8, 3, padding=1),
                nn.GroupNorm(2, 8),
                nn.SiLU(),
                nn.Conv2d(8, 2, 3, padding=1),
            )
        D = mr.Denoiser(net, None, spatial=2, device="cpu", dtype=None)
        prior = mr.priors.ImplicitPrior(D)
        self.steps = mr.Unrolled(mr.ADMMBlock(prior, rho=0.5, cg_iters=3), 2)

    def forward(self, A, y):
        return self.steps(A.N, A.H(y))


@pytest.fixture
def given():
    maps, traj, y, truth = scan(0)
    return mr.Sense(maps, traj=traj), y, truth


def loss_of(model, A, y, truth):
    return (model(A, y) - truth).abs().square().mean()


def operators(device="cpu"):
    maps, traj, _, _ = scan(0)
    maps, traj = maps.to(device), traj.to(device)
    g = torch.Generator().manual_seed(1)
    basis = torch.linalg.qr(torch.randn(6, 2, generator=g))[0].T.contiguous()
    mask = (torch.rand(6, N, N, generator=g) > 0.5).float()
    lines = torch.randint(0, N, (50, 2), generator=g).to(device)
    frames = torch.stack([traj[60 * i : 60 * i + 60] for i in range(6)])
    basis, mask = basis.to(device), mask.to(device)
    kernels = mr.CoilKernels(mr.coil_kernels(maps, 5), (N, N))
    return {
        "coils": mr.Coils(maps, (N, N)),
        "kernels": mr.FFT((3, N, N), axes=(1, 2)) @ kernels,
        "cartesian": mr.Sense(maps, mask=mask[0]),
        "cartesian subspace": mr.Sense(maps, mask=mask, basis=basis),
        "on the grid": mr.Sense(maps, positions=lines),
        "nufft": mr.NUFFT(traj, (3, N, N)),
        "non-Cartesian": mr.Sense(maps, traj=traj),
        "without its function": mr.Sense(maps, traj=traj, toeplitz=False),
        "non-Cartesian subspace": mr.Sense(maps, traj=frames, basis=basis),
        "sum": mr.FFT((N, N), axes=(0, 1)) + 2 * mr.Diagonal(maps[0]),
        "part": mr.Sense(maps, traj=traj)[0:2],
    }


KINDS = list(operators())
COPIES = {
    "pickle": lambda A: pickle.loads(pickle.dumps(A)),
    "deepcopy": copy.deepcopy,
    "to": lambda A: A.to(next(iter(tensors(A))).device, copy=True),
}


def tensors(A):
    """The tensors in what an operator is made of."""
    todo = [A.__getstate__()]
    while todo:
        v = todo.pop()
        if isinstance(v, torch.Tensor):
            yield v
        elif isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, list | tuple):
            todo.extend(v)
        elif isinstance(v, mr.LinearOperator):
            todo.append(v.__getstate__())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("kind", KINDS)
def test_an_operator_is_copied_before_and_after_use(device, how, kind):
    A = operators(device)[kind]
    x = cplx(*A.ishape, seed=3).to(device)
    fresh = COPIES[how](A)
    y, normal = A(x), A.N(x)
    for B in (fresh, COPIES[how](A)):
        assert rel(B(x), y) < 1e-5
        assert rel(B.H(y), A.H(y)) < 1e-5
        assert rel(B.N(x), normal) < 1e-5
        mine = {t.data_ptr() for t in tensors(A)}
        assert not mine & {t.data_ptr() for t in tensors(B)}
    back = COPIES[how](A.H)
    assert rel(back(y), A.H(y)) < 1e-5


def test_moving_an_operator_where_it_is_gives_itself():
    for A in operators().values():
        assert A.to("cpu") is A and A.cpu() is A


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA card")
@pytest.mark.parametrize("kind", KINDS)
def test_an_operator_moves_to_a_card_and_back(kind):
    A = operators()[kind]
    x = cplx(*A.ishape, seed=3)
    B = A.cuda()
    # Two kernels for the same samples, each within the tolerance of a NUFFT.
    limit = 1e-2 if any(k in kind for k in ("nufft", "non-", "func", "part")) else 1e-4
    assert rel(B(x.cuda()).cpu(), A(x)) < limit
    assert rel(B.N(x.cuda()).cpu(), A.N(x)) < 1e-2
    assert {t.device.type for t in tensors(B)} == {"cuda"}
    assert rel(B.cpu()(x), A(x)) < 1e-5


@pytest.mark.parametrize("workers", [0, 2])
def test_a_data_loader_gives_operators(workers):
    loader = torch.utils.data.DataLoader(Scans(), None, num_workers=workers, timeout=60 * bool(workers))  # fmt: skip # noqa: E501
    for i, (A, y, truth) in enumerate(loader):
        maps, traj, *_ = scan(i)
        assert rel(A.H(y), mr.Sense(maps, traj=traj).H(y)) < 1e-5
        assert truth.shape == A.ishape


def test_a_network_is_trained_saved_and_copied(given):
    model = Model()
    names = {k for k, _ in model.named_parameters()}
    assert any(k.endswith("rho") for k in names)
    assert sum(k.endswith("weight") for k in names) == 3
    # Gridding with several threads adds up in no fixed order (4e-7 of A^H y).
    before = pytest.approx(float(loss_of(model, *given)), rel=1e-5)
    other = Model(1)
    assert loss_of(other, *given).item() != before
    other.load_state_dict(model.state_dict())
    file = io.BytesIO()
    torch.save(model, file)
    file.seek(0)
    whole = torch.load(file, weights_only=False)
    for twin in (other, whole, copy.deepcopy(model)):
        assert loss_of(twin, *given).item() == before
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(5):
        optimizer.zero_grad()
        loss = loss_of(model, *given)
        loss.backward()
        optimizer.step()
    assert loss < 0.95 * before.expected
    assert loss_of(other, *given).item() == before  # nothing is shared


def test_weights_given_from_outside(given):
    """``functional_call``, and the average of weights that uses copies."""
    model, other = Model(), Model(1)
    weights = dict(other.named_parameters())
    swapped = torch.func.functional_call(model, weights, given[:2])
    assert rel(swapped, other(*given[:2])) < 1e-6
    mean = torch.optim.swa_utils.AveragedModel(model)
    mean.update_parameters(model)
    assert rel(mean(*given[:2]), model(*given[:2])) < 1e-6


def test_half_precision_of_the_network(given):
    model = Model()
    want = model(*given[:2])
    with torch.autocast("cpu", torch.bfloat16):
        got = model(*given[:2])
    assert got.dtype == want.dtype and rel(got, want) < 3e-2
    cast = copy.deepcopy(model).to(torch.bfloat16)
    got = cast(*given[:2])
    assert got.dtype == want.dtype and rel(got, want) < 3e-2


def test_torch_compile_leaves_it_as_it_is(given):
    model = Model()
    loss_of(model, *given).backward()
    twin = Model()
    compiled = torch.compile(twin, backend="eager")
    assert rel(compiled(*given[:2]), model(*given[:2])) < 1e-6
    loss_of(compiled, *given).backward()
    for p, q in zip(twin.parameters(), model.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        assert p.grad is None or rel(p.grad, q.grad) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_operators_inside_the_transforms_of_torch_func(device):
    maps, traj, _, _ = (v.to(device) for v in scan(0))
    A = mr.Sense(maps, traj=traj)
    x = cplx(4, N, N, seed=5).to(device)
    one = torch.stack([A(v) for v in x])
    assert rel(torch.vmap(A)(x), one) < 1e-6
    assert rel(torch.vmap(A, 1, 1)(x.movedim(0, 1)), one.movedim(0, 1)) < 1e-6

    def energy(v):
        return A(v).abs().square().sum() / 2

    want = torch.stack([A.H(A(v)) for v in x])
    assert rel(torch.vmap(torch.func.grad(energy))(x), want) < 1e-5
    assert rel(torch.func.jvp(A, (x[0],), (x[1],))[1], one[1]) < 1e-6

    def made_inside(v):
        return mr.Sense(maps, traj=1.0 * traj).N(v).abs().square().sum() / 2

    got = torch.func.grad(made_inside)(x[0])
    assert rel(got, A.N(A.N(x[0]))) < 1e-5
    # Nothing of the transforms stays in what the operators keep.
    assert rel(mr.Sense(maps, traj=1.0 * traj).N(x[0]), A.N(x[0])) < 1e-5


def test_distributed_training_takes_it(given, tmp_path):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/group", rank=0, world_size=1
    )
    try:
        model = Model()
        loss_of(nn.parallel.DistributedDataParallel(model), *given).backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    finally:
        dist.destroy_process_group()


def test_lightning_trains_it(tmp_path):
    L = pytest.importorskip("lightning")

    class Trained(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = Model()

        def training_step(self, batch, _):
            return loss_of(self.model, *batch)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), 1e-2)

    trainer = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trained = Trained()
    trainer.fit(trained, torch.utils.data.DataLoader(Scans(), None))
    trainer.save_checkpoint(tmp_path / "last.ckpt")
    again = Trained.load_from_checkpoint(tmp_path / "last.ckpt")
    for p, q in zip(again.parameters(), trained.parameters(), strict=True):
        assert torch.equal(p, q)


# --- several scans at once --------------------------------------------------------


def batch(count: int = 3):
    given = [Scans()[i] for i in range(count)]
    return torch.utils.data.default_collate(given)


def test_a_batch_applies_each_operator_to_its_entry():
    A, y, truth = batch()
    assert isinstance(A, mr.Batch) and len(A) == 3
    for made, one in (
        (A(truth), [op(x) for op, x in zip(A, truth, strict=True)]),
        (A.H(y), [op.H(v) for op, v in zip(A, y, strict=True)]),
        (A.N(truth), [op.N(x) for op, x in zip(A, truth, strict=True)]),
    ):
        assert rel(made, torch.stack(one)) < 1e-5
    assert A.to("cpu") is A and len(A[1:]) == 2
    assert not {id(op) for op in A.to("cpu", copy=True)} & {id(op) for op in A}
    with pytest.raises(ValueError, match="3 scans"):
        A(truth[:2])


def test_scans_of_different_shapes_give_lists():
    maps, traj, *_ = scan(0)
    A = mr.Batch([mr.Sense(maps, traj=traj), mr.Sense(maps, traj=traj[:300])])
    x = cplx(2, N, N, seed=5)
    y = A(x)
    assert [v.shape for v in y] == [(3, 400), (3, 300)]
    assert A.H(y).shape == x.shape


def test_a_network_takes_one_scan_or_a_batch_from_the_loader():
    model = Model()
    loader = torch.utils.data.DataLoader(Scans(), batch_size=2, num_workers=1, timeout=60)  # fmt: skip # noqa: E501
    one = torch.stack([model(*scan_of) for *scan_of, _ in (Scans()[0], Scans()[1])])
    A, y, truth = next(iter(loader))
    assert rel(model(A, y), one) < 1e-5
    learned = [p for p in model.parameters() if p.requires_grad]
    grads = []
    for loss in (loss_of(model, A, y, truth), (one - truth).abs().square().mean()):
        grads.append(torch.autograd.grad(loss, learned))
    for a, b in zip(*grads, strict=True):
        assert rel(a, b) < 1e-4


def test_one_operator_serves_every_entry_of_a_batch(given):
    model, (A, y, _) = Model(), given
    many = torch.stack([y, 2 * y])
    want = torch.stack([model(A, v) for v in many])
    assert rel(model(A, many), want) < 1e-5
    assert rel(model.steps(A.N, A.H(many), want), torch.stack([model.steps(A.N, A.H(v), w) for v, w in zip(many, want, strict=True)])) < 1e-5  # fmt: skip # noqa: E501
    with pytest.raises(ValueError, match="one scan"):
        next(model.steps.steps(A.N, A.H(many)))


def test_the_plan_of_a_network_names_its_parts(given):
    model, (A, y, _) = Model(), given
    text = model.steps.plan(A.N, A.H(y))
    for part in ("2 iterations", "ADMMBlock", "3 steps of CG", "Sequential", "norms run fused"):  # fmt: skip # noqa: E501
        assert part in text
    assert A.N.plan().splitlines()[0] in text
    many, b, _ = batch()
    assert "3 scans" in model.steps.plan(many.N, many.H(b))


def test_torchio_takes_operators_with_the_images():
    tio = pytest.importorskip("torchio")
    subjects = []
    for A, y, truth in (Scans()[0], Scans()[1]):
        image = torch.view_as_real(truth).permute(2, 0, 1)[..., None]
        image = tio.ScalarImage(tensor=image)
        subjects.append(tio.Subject(truth=image, A=A, y=y))
    data = tio.SubjectsDataset(subjects, transform=tio.RandomNoise(std=0.0))
    given = next(iter(tio.SubjectsLoader(data, batch_size=2)))
    x = Model()(mr.Batch(given["A"]), given["y"])
    assert x.shape == (2, N, N)


# --- a signal model inside --------------------------------------------------------


def fit(seed: int, device="cpu"):
    """A T2 map measured by a spin-echo train, with a mask for every echo."""
    g = torch.Generator().manual_seed(seed)
    train = mr.FSE(torch.full((8,), 150.0), 8.0, TR=900.0)
    T1 = torch.full((N, N), 1000.0)
    M = train.operator((N, N), "T2", known={"T1": T1}, bounds={"T2": (5, 500)})
    mask = (torch.rand(8, N, N, generator=g) > 0.5).float()
    A = mr.Sense(scan(seed)[0], mask=mask, basis=torch.eye(8))
    truth = M.initial(1 + 0.3j, T2=40 + 60 * torch.rand(N, N, generator=g))
    F = A @ M
    start = M.initial(1 + 0j, T2=torch.full((N, N), 70.0))
    return F, F(truth), start, truth


class Quantitative(nn.Module):
    """Gauss-Newton steps through signal model and encoding, with a network between."""

    def __init__(self, device="cpu"):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(0)
            net = nn.Sequential(
                nn.Conv2d(4, 8, 3, padding=1),
                nn.GroupNorm(2, 8),
                nn.SiLU(),
                nn.Conv2d(8, 4, 3, padding=1),
            )
        self.net = mr.Denoiser(net, None, spatial=2, channels=1, device=device)
        self.step = mr.IRGNMBlock(alpha=0.1, cg_iters=8)
        self.step.alpha.requires_grad_()

    def forward(self, F, y, x):
        if isinstance(F, mr.Batch):
            return torch.stack([self(*one) for one in zip(F, y, x, strict=True)])
        state = self.step.start(F, y, x, x)
        for _ in range(3):
            state = self.step(state)
            state = dataclasses.replace(state, xref=state.x + self.net(state.x))
        return state.xref


@pytest.mark.parametrize("device", DEVICES)
def test_a_network_with_a_signal_model_is_trained(device):
    model = Quantitative(device).to(device)
    given = [fit(i) for i in range(2)]
    F, y, x0, truth = torch.utils.data.default_collate(given)
    F, y, x0, truth = (v.to(device) for v in (F, y, x0, truth))
    assert rel(F(truth), y) < 1e-4
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    losses = []
    for _ in range(6):
        optimizer.zero_grad()
        loss = (model(F, y, x0) - truth).abs().square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    assert model.step.alpha.grad.abs() > 0


@pytest.mark.parametrize("how", COPIES)
def test_a_signal_model_is_copied(how):
    F, y, _, truth = fit(0)
    if how == "to":
        G = F.to("cpu", copy=True)
        assert F.to("cpu") is F and G is not F
    else:
        G = COPIES[how](F)
    d = cplx(*F.ishape, seed=4)
    assert rel(G(truth), y) < 1e-6
    assert rel(G.linearize(truth)(d), F.linearize(truth)(d)) < 1e-5
