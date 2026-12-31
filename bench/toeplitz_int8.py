"""CPU numerical experiment only. Decode storage before applying the operator.

PYTHONPATH=src python -m bench.toeplitz_int8
"""

import json

import torch

N = 8
RANK = 4
FRAMES = 8
SIZE = N * N * RANK


def pack(weights, width, *, dtype=torch.int8):
    """One FP32 scale per contiguous spatial block within a triangular entry."""
    if weights.dtype != torch.float32 or not torch.isfinite(weights).all():
        raise ValueError("need finite real FP32 coefficients")
    if width <= 0 or weights[0].numel() % width:
        raise ValueError("block must divide the spatial grid")
    if dtype not in (torch.int8, torch.int16):
        raise ValueError("need signed 8- or 16-bit codes")
    limit = torch.iinfo(dtype).max
    blocks = weights.reshape(len(weights), -1, width)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / limit)
    if not (scale > 0).all():
        raise ValueError("scale underflow")
    code = (blocks / scale).round().clamp(-limit, limit).to(dtype)
    return code, scale


def quantize(weights, width):
    code, scale = pack(weights, width)
    decoded = (code.float() * scale).reshape_as(weights)
    if not torch.isfinite(decoded).all():
        raise ValueError("decoded overflow")
    return decoded, code.nbytes, scale.nbytes


def formats(weights):
    yield "fp32", weights, weights.nbytes, 0
    for name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        stored = weights.to(dtype)
        yield name, stored.float(), stored.nbytes, 0
    for width in (256, 64, 16):
        yield f"int8_{width}", *quantize(weights, width)


def direct(traj, basis):
    # Trajectory axes are x,y. Image memory order is coefficient,y,x.
    coord = torch.arange(N, dtype=torch.float64) - N // 2
    pos = torch.cartesian_prod(coord, coord).flip(-1)
    waves = torch.exp((-2j * torch.pi / N) * (traj.double() @ pos.T)) / N
    return (waves[:, :, None, :] * basis.T.double()[:, None, :, None]).reshape(-1, SIZE)


def expand(weights):
    i, j = torch.tril_indices(RANK, RANK)
    grid = weights.new_empty((RANK, RANK, 2 * N, 2 * N))
    grid[i, j] = grid[j, i] = weights
    return torch.fft.ifftshift(grid, dim=(-2, -1))


def apply(grid, x):
    # Same spatial offset for pad and crop cancels in a circular convolution.
    spec = torch.fft.fft2(x.reshape(-1, RANK, N, N), s=(2 * N, 2 * N))
    mixed = torch.einsum("abij,rbij->raij", grid, spec)
    return torch.fft.ifft2(mixed)[..., :N, :N].reshape_as(x)


def matrix(grid):
    eye = torch.eye(SIZE, dtype=torch.complex128)
    return apply(grid.cdouble(), eye).T.contiguous()


def rel(x, ref):
    return float(((x - ref).norm() / ref.norm()).detach())


def cg(op, b):
    x = torch.zeros_like(b)
    r = p = b
    rr = torch.vdot(r, r).real
    for step in range(40):
        q = op(p)
        curvature = torch.vdot(p, q).real
        if not torch.isfinite(curvature) or curvature <= 0:
            return x, step, "nonpositive" if torch.isfinite(curvature) else "nonfinite"
        alpha = rr / curvature
        x = x + alpha * p
        r = r - alpha * q
        new = torch.vdot(r, r).real
        if new == 0:
            return x, step + 1, "zero"
        p = r + (new / rr) * p
        rr = new
    return x, 40, "limit"


def problem(samples, seed):
    import mrlang as mr

    gen = torch.Generator().manual_seed(seed)
    traj = (torch.rand(FRAMES, samples, 2, generator=gen) - 0.5) * N
    basis = torch.linalg.qr(torch.randn(FRAMES, RANK, generator=gen))[0].T.contiguous()
    op = mr.NUFFT(
        traj,
        (RANK, N, N),
        basis=basis,
        toeplitz="grid",
        storage=torch.float32,
        psf_tolerance=1e-6,
        psf_upsampling=2,
    )
    (weights,) = (f.weights for f in op.N._factors() if type(f) is mr.Mix)
    A = direct(traj, basis)
    truth = torch.randn(SIZE, dtype=torch.complex64, generator=gen)
    noise = torch.randn(len(A), dtype=torch.complex64, generator=gen)
    data = (A @ truth.cdouble()).cfloat() + 0.01 * noise
    probe = torch.randn(SIZE, dtype=torch.complex64, generator=gen)
    return weights, A, data, probe


def experiment(samples, seed):
    weights, A, data, probe = problem(samples, seed)
    full = matrix(expand(weights))
    gram = A.mH @ A
    eye = torch.eye(SIZE, dtype=gram.dtype)
    lam = 0.1
    # Gradient of Re <probe, (A^H A + lambda I)^-1 A^H data>.
    target_grad = A @ torch.linalg.solve(gram + lam * eye, probe.cdouble())
    exact_rhs = A.mH @ data.cdouble()
    reference = {}
    rows = []
    for name, w, payload, metadata in formats(weights):
        grid = expand(w)
        mat = matrix(grid)
        eig = torch.linalg.eigvalsh(mat)
        freq = torch.linalg.eigvalsh(grid.permute(2, 3, 0, 1).double())
        row = dict(
            format=name,
            payload_bytes=payload,
            scale_bytes=metadata,
            transfer_error=rel(w, weights),
            normal_error=rel(mat, full),
            direct_error=rel(mat, gram),
            hermitian_error=rel(mat, mat.mH),
            min_grid=float(freq.min()),
            min_normal=float(eig.min()),
            negative=int((eig < -1e-5).sum()),
        )
        kernel = grid.cfloat()
        for key, reg in (("cg", 0.0), ("ridge", lam)):
            y = data.detach().requires_grad_(bool(reg))
            b = A.cfloat().mH @ y
            x, steps, status = cg(
                lambda z, kernel=kernel, reg=reg: apply(kernel, z) + reg * z, b
            )
            if name == "fp32":
                reference[key] = x.detach()
            out = dict(
                steps=steps,
                status=status,
                image_error=rel(x, reference[key]),
                fp32_residual=rel(full @ x.cdouble() + reg * x, exact_rhs),
                own_residual=rel(mat @ x.cdouble() + reg * x, exact_rhs),
            )
            if reg:
                (grad,) = torch.autograd.grad(torch.vdot(probe, x).real, y)
                if name == "fp32":
                    reference["grad"] = grad
                out.update(
                    gradient_error=rel(grad, reference["grad"]),
                    direct_gradient_error=rel(grad, target_grad),
                )
            row[key] = out
        rows.append(row)
    return dict(seed=seed, samples=samples, torch=torch.__version__, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for count in (80, 20):
        for seed in range(254, 257):
            print(json.dumps(experiment(count, seed), allow_nan=False), flush=True)
