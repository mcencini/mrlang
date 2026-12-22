"""Self-check of the spike kernels on this machine.  Run: python check_device.py

Each check is independent and reports its own reason, so the first failure
is the thing to fix.  Paste the whole output when reporting a result.
"""

import platform
import time
import traceback

import mrlang_spike as ms
import torch


def _rand(n, seed, device):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(n, generator=g), torch.randn(n, generator=g)).to(
        device
    )


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _best(fn, device, reps=7):
    times = []
    for _ in range(reps):
        _sync(device)
        t = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


def check_forward(device):
    x, a, b = (_rand(100_003, s, device) for s in range(3))
    err = (
        (ms.diag_chain(x, a, b) - a * (b * x)).abs().max() / (a * b * x).abs().max()
    ).item()
    assert err < 1e-5, f"relative error {err:.2e}"
    return f"relative error {err:.1e}"


def check_adjoint(device):
    x, y, a, b = (_rand(100_003, s, device) for s in range(4))
    lhs = torch.vdot(y, ms.diag_chain(x, a, b))
    rhs = torch.vdot(ms.diag_chain_adjoint(y, a, b), x)
    err = (abs(lhs - rhs) / abs(lhs)).item()
    assert err < 1e-4, f"<y, A x> and <A^H y, x> differ by {err:.2e}"
    return f"inner products agree to {err:.1e}"


def check_gradient(device):
    a, b, target = (_rand(4097, s, device) for s in (1, 2, 3))
    grads = []
    for op in (ms.diag_chain, lambda x, a, b: a * (b * x)):
        x = _rand(4097, 0, device).requires_grad_(True)
        (g,) = torch.autograd.grad((op(x, a, b) - target).abs().pow(2).sum(), x)
        grads.append(g)
    err = ((grads[0] - grads[1]).abs().max() / grads[1].abs().max()).item()
    assert err < 1e-4, f"gradient differs from PyTorch's by {err:.2e}"
    return f"gradient matches PyTorch to {err:.1e}"


def check_ran_on_card(device):
    before = ms.cuda_launch_count()
    x, a, b = (_rand(1000, s, device) for s in range(3))
    ms.diag_chain(x, a, b)
    n = ms.cuda_launch_count() - before
    assert n == 1, f"{n} kernel launches recorded, expected 1"
    return "1 kernel launch recorded by the runtime"


def check_ordering_with_torch(device):
    """Interleave torch and mrlang work without synchronising in between."""
    x, a, b = (_rand(1 << 20, s, device) for s in range(3))
    y = x
    ref = x
    for _ in range(20):
        y = ms.diag_chain(y * 0.5, a, b) + 1.0
        ref = a * (b * (ref * 0.5)) + 1.0
    err = ((y - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-3, f"interleaved result differs by {err:.2e}"
    return f"20 interleaved steps agree to {err:.1e}"


def check_timing(device):
    n = 8 * 160**3 // 4
    x, a, b = (_rand(n, s, device) for s in range(3))
    with torch.no_grad():
        t_mr = _best(lambda: ms.diag_chain(x, a, b), device)
        t_torch = _best(lambda: a * (b * x), device)
    return f"{n} samples: mrlang {t_mr:.2f} ms, PyTorch {t_torch:.2f} ms"


def main():
    print(f"platform: {platform.platform()}")
    print(f"python {platform.python_version()}, torch {torch.__version__}")
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
        print(f"cuda: {torch.cuda.get_device_name(0)}, runtime {torch.version.cuda}")
    else:
        print("cuda: not available to PyTorch")
    failed = 0
    for device in devices:
        checks = [check_forward, check_adjoint, check_gradient]
        if device == "cuda":
            checks += [check_ran_on_card, check_ordering_with_torch]
        checks.append(check_timing)
        for check in checks:
            try:
                print(f"[PASS] {device:4} {check.__name__[6:]:20} {check(device)}")
            except Exception as exc:  # report and go on to the next check
                failed += 1
                line = traceback.format_exception_only(type(exc), exc)[-1].strip()
                print(f"[FAIL] {device:4} {check.__name__[6:]:20} {line}")
    print("all checks passed" if not failed else f"{failed} check(s) failed")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
