"""The kernel cuFINUFFT spreads with at an upsampling of 1.25, as polynomials.

    python tools/nufft_kernel.py      writes runtime/cuda/nufft_kernel_125.inc

cuFINUFFT still has the kernel exp(beta sqrt(1 - z^2)) of 2018 there.  FINUFFT on
the CPU went over to the prolate spheroidal function of order 0, which at the same
width leaves about half the error (src/common/{kernel,pswf}.cpp of FINUFFT, whose
choice of the shape is taken here: kerformula 8, "PSWF (beta shift)").  The file
has the form and the degrees of cuFINUFFT's own, so that a transform takes the same
time: cufinufft/contrib/ker_lowupsampfac_horner_allw_loop.inc, which
tools/build_nufft.py puts it in the place of.
"""

import math
import pathlib

import numpy as np

UPSAMPLING = 1.25
# Coefficients by width, from 2: cuFINUFFT's.
COUNTS = (4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12, 13, 13, 14)


def shape(width: int, upsampling: float = UPSAMPLING) -> float:
    """FINUFFT's `set_kernel_shape_given_ns`, kerformula 8."""
    return math.pi * width * (1 - 1 / (2 * upsampling)) - 0.05


def prolate(c: float, z: np.ndarray) -> np.ndarray:
    """The function of order 0 on [-1, 1], 1 at 0: the first eigenvector of its
    differential operator in normalized Legendre polynomials of even degree."""
    n = 2.0 * np.arange(int(c) + 30)
    middle = n * (n + 1) + (2 * n * (n + 1) - 1) / ((2 * n + 3) * (2 * n - 1)) * c**2
    beside = (n + 2) * (n + 1) / ((2 * n + 3) * np.sqrt((2 * n + 1) * (2 * n + 5)))
    beside = beside[:-1] * c**2
    _, vectors = np.linalg.eigh(
        np.diag(middle) + np.diag(beside, 1) + np.diag(beside, -1)
    )
    series = np.zeros(2 * n.size)
    series[::2] = vectors[:, 0] * np.sqrt(n + 0.5)
    value = np.polynomial.legendre.legval
    return value(z, series) / value(0.0, series)


def polynomials(width: int, count: int) -> np.ndarray:
    """[power, grid point] in z = 2 x + width - 1, through Chebyshev's points."""
    z = np.cos(np.pi * (np.arange(count) + 0.5) / count)
    at = (z[:, None] + 1 - width + 2 * np.arange(width)) / width
    values = prolate(shape(width), at.ravel()).reshape(at.shape)
    return np.linalg.solve(np.vander(z, count, increasing=True), values)


def text() -> str:
    lines = ["// Written by tools/nufft_kernel.py."]
    for width, count in enumerate(COUNTS, 2):
        head = "  if" if width == 2 else "  } else if"
        lines.append(f"{head} constexpr (w=={width}) {{")
        for power, row in enumerate(polynomials(width, count)):
            row = ", ".join(f"{v:.16E}" for v in row)
            lines.append(f"    constexpr FLT c{power}[] = {{{row}}};")
        sum_ = f"c{count - 1}[i]"
        for power in reversed(range(count - 1)):
            sum_ = f"c{power}[i] + z*({sum_})"
        lines.append(f"    for (int i=0; i<{width}; i++) ker[i] = {sum_};")
    lines += [
        "  } else",
        '    printf("width not implemented!\\n");',
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parents[1]
    (root / "runtime" / "cuda" / "nufft_kernel_125.inc").write_text(text())
