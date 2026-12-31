"""Standalone CPU check of Noisy constructor operand conversion (#230).

Source-transcribed conversion from uncertainty.py blob 6374c7fa. Not an
installed MRLang or native launch test. The reference multiplies the factors
in FP64 before conversion to the native precision.
"""

import torch


def native_std(std):
    std = (
        std.detach()
        if isinstance(std, torch.Tensor)
        else torch.tensor(float(std), dtype=torch.float64)
    )
    if std.is_complex() or not bool(((std >= 0) & std.isfinite()).all()):
        raise ValueError("std: real numbers, none below zero")
    if std.dtype != torch.float32:
        std = std.to(torch.float32)
        if not bool(std.isfinite().all()):
            raise ValueError("std: must be finite in float32")
    return std


def native_factor(coils, C, data):
    psi = torch.as_tensor(coils).detach().to(torch.complex128)
    if tuple(psi.shape) != (C, C):
        raise ValueError(f"coils: ({C}, {C}), not {tuple(psi.shape)}")
    if not data.is_complex() and bool((psi.imag != 0).any()):
        raise ValueError("coils: real, as the data are")
    size = psi.abs().max()
    if not bool((psi - psi.mH).abs().max() <= 1e-5 * size):
        raise ValueError("coils: a covariance is its own conjugate transpose")
    L, failed = torch.linalg.cholesky_ex((psi + psi.mH) / 2)
    if int(failed):
        raise ValueError("coils: a covariance has no eigenvalue at or below zero")
    L = L.to(torch.complex64)
    if not bool(L.isfinite().all()):
        raise ValueError("coils: factor must be finite in complex64")
    return torch.view_as_real(L).contiguous().to(data.device)


def main():
    torch.set_num_threads(1)
    failures = controls = 0
    for dtype in (torch.float32, torch.complex64):
        for c in (1, 2):
            data = torch.zeros(c, 4, dtype=dtype)
            for mode in ("scalar", "tensor"):
                for s_exp, l_exp in ((-160, 100), (100, -160), (-20, 10), (0, 0), (10, -20)):
                    std = 2.0**s_exp
                    if mode == "tensor":
                        std = torch.full((1, 4), std, dtype=torch.float64)
                    psi = torch.eye(c, dtype=torch.float64) * 2.0 ** (2 * l_exp)
                    scale = native_std(std)
                    factor = torch.view_as_complex(native_factor(psi, c, data)).real.diag()
                    got = (scale.double() * factor.double().reshape(c, 1)).square().float()
                    reference = torch.full_like(got, 2.0 ** (2 * (s_exp + l_exp)))
                    assert (reference > 0).all() and reference.isfinite().all()
                    if min(s_exp, l_exp) == -160:
                        assert (got == 0).all()
                        failures += 1
                    else:
                        torch.testing.assert_close(got, reference, rtol=0, atol=0)
                        controls += 1
    assert failures == 16 and controls == 24
    print(f"{failures} conversion-loss reproductions; {controls} exact controls; torch {torch.__version__}")
    print("reference for extreme cases:", 2.0**-120)


if __name__ == "__main__":
    main()
