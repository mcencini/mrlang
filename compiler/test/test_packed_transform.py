"""Half-length FFT lowering under CPU and GPU-emulated address sanitizers."""

import itertools
import subprocess

import numpy as np
import pytest
import test_card_lowering
import test_lowering
from mrlang import _compile


class Packed(test_lowering.Form):
    def __init__(self, seed, dims, centered, inverse, dual, double, storage="plain"):
        self.storage = storage
        self.dims, self.centered, self.inverse, self.dual, self.fp64 = (
            dims,
            centered,
            inverse,
            dual,
            double,
        )
        super().__init__(seed)

    def written(self):
        self.double = self.fp64
        n = self.dims
        small = (*n[:-1], n[-1] // 2)
        pair = self.emit(f"mri.pairs as {self.linop(small,n)}"), small, n
        self.axes = tuple(range(len(n)))
        if self.dual is None and self.seed % 3 == 1:
            self.axes = self.axes[1:] or self.axes
        axes = ", ".join(map(str, self.axes))
        how = ", centered" * self.centered + ", inverse" * self.inverse
        name = self.emit(
            f"mri.fft {{axes = array<i64: {axes}>{how}, mri.packed_real}} : "
            f"{self.linop(n)}"
        )
        if self.dual is None:
            fft = (name, n, n)
            layout = n[1:] if self.seed % 3 == 2 and len(n) > 1 else n
            kind = "real" if self.seed % 4 == 2 else "complex"
            attrs = ()
            if self.storage != "plain":
                layout = list(n)
                if "each" in self.storage:
                    layout[1] //= 2
                    attrs = ("each",)
                if "pairs" in self.storage:
                    kind = "pairs"
            diagonal = self.weights(n, w=layout, kind=kind, attrs=attrs)
            if self.seed % 5 == 1:
                diagonal = self.adjoint(diagonal)
            return self.kernel(
                self.product(self.adjoint(pair), self.adjoint(fft), diagonal, fft, pair)
            )
        op = self.product((name, n, n), pair)
        return self.kernel(self.adjoint(op) if self.dual else op)

    def meant(self, _):
        def transform(x, dual=False):
            if self.centered:
                x = np.fft.ifftshift(x, axes=self.axes)
            f = np.fft.ifftn if self.inverse != dual else np.fft.fftn
            y = f(x, axes=self.axes, norm="ortho")
            return np.fft.fftshift(y, axes=self.axes) if self.centered else y

        x = self.x.astype(np.complex128)
        if self.dual is None:
            weights = test_lowering.exact(self.values[0])
            if "pairs" in self.storage:
                weights = weights[..., 0] + 1j * weights[..., 1]
            if "each" in self.storage:
                weights = weights.repeat(2, axis=1)
            x = transform(x.view(np.float64)) * (
                weights.conj() if self.seed % 5 == 1 else weights
            )
        if self.dual is not False:
            y = transform(x, True).real
            return y[..., ::2] + 1j * y[..., 1::2]
        return transform(x.view(np.float64))


@pytest.mark.parametrize("card", [False, True])
def test_half_length_fft(card, monkeypatch):
    cases = [
        Packed(i, *spec)
        for i, spec in enumerate(
            itertools.product(
                [(2,), (14,), (3, 10), (2, 5, 8)],
                [False, True],
                [False, True],
                [False, True],
                [False, True],
            )
        )
    ]
    for dims, centered, inverse, double in itertools.product(
        ((2,), (3, 10), (5, 7, 18), (2, 6, 16)),
        (False, True),
        (False, True),
        (False, True),
    ):
        cases.append(Packed(len(cases), dims, centered, inverse, None, double))
    for dims, centered, storage, inverse in itertools.product(
        ((3, 10), (5, 6, 14)),
        (False, True),
        ("each", "pairs", "each-pairs"),
        (False, True),
    ):
        cases.append(Packed(len(cases), dims, centered, inverse, None, False, storage))
    monkeypatch.setattr(
        test_lowering, "rewritten", lambda text: {f"s{c.seed}": None for c in cases}
    )
    assert not test_lowering.differences(
        cases, "x86-64", build=test_card_lowering.compiled if card else None
    )


def test_packed_ir():
    text = Packed(0, (6, 10), True, False, False, False).text

    def run(source):
        return subprocess.check_output(
            [str(test_lowering.OPT), "--mri-lower-to-linalg"],
            input=source,
            text=True,
        ).count("mri.fft_kernel")

    assert run(text) == 2
    assert run(text.replace(", mri.packed_real", "")) == 1
    assert run(text.replace("array<i64: 0, 1>", "array<i64: 0>")) == 1
    scalar = "tensor<?x?xcomplex<f32>>"
    scaled = text.replace("mri.pairs as", f"mri.pairs scale %x : {scalar} as")
    assert run(scaled) == 1

    chain = Packed(0, (5, 7, 18), True, False, None, False).text
    lowered = subprocess.check_output(
        [str(test_lowering.OPT), "--canonicalize", "--mri-lower-to-linalg"],
        input=chain,
        text=True,
    )
    assert lowered.count("mri.fft_kernel") == 2
    assert lowered.count("linalg.generic") == 1


@pytest.mark.parametrize(
    "dual,double,storage",
    [
        *itertools.product((False, True, None), (False, True), ("plain",)),
        (None, False, "each-pairs"),
        (None, True, "each"),
    ],
)
def test_device_image(tmp_path, dual, double, storage):
    """Assemble the actual deployed images even on hosts without a driver."""
    import ctypes
    import shutil
    import time

    import torch
    from mrlang import _apply, _runtime

    from bench.schedule_kernel_records import _images

    assembler = shutil.which("ptxas")
    if not assembler and not torch.cuda.is_available():
        pytest.skip("needs ptxas or a CUDA device")
    shape = (17, 127, 190) if storage == "plain" else (7, 126, 190)
    case = Packed(0, shape, True, False, dual, double, storage)
    packed = case.text.replace("@s0", "@mrlang_kernel")
    full = packed.replace(", mri.packed_real", "")
    path = tmp_path / "compare.so"
    _compile.build_library([(full, False), (packed, False)], "cuda", path)
    if assembler:
        images = list(_images(path))
        assert images
        for image in images:
            source = tmp_path / "kernel.ptx"
            source.write_text(image)
            subprocess.run(
                [
                    assembler,
                    "-arch=sm_86",
                    str(source),
                    "-o",
                    str(tmp_path / "kernel.o"),
                ],
                check=True,
            )

    if not torch.cuda.is_available():
        return
    runtime = _runtime.runtime("cuda")
    library = ctypes.CDLL(str(path))
    reference = case.meant(None)
    x = torch.from_numpy(case.x).cuda()
    y = x.new_empty(reference.shape)
    weights = [torch.from_numpy(a).cuda() for a in case.values]
    args = [p for a in (x, *weights, y) for p in _apply._memref(a)]
    for label, text in (("full", full), ("packed", packed)):
        fn = getattr(library, _compile.symbol(text, False))
        fn.restype = None
        y.fill_(float("nan"))
        torch.cuda.synchronize()
        runtime.mrlang_cuda_clear_error()
        before = runtime.mrlang_cuda_launch_count()
        times = []
        for calls in (1, 20):
            start = time.perf_counter()
            for _ in range(calls):
                fn(*args)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start) / calls)
            assert not runtime.mrlang_cuda_last_error()
        assert runtime.mrlang_cuda_launch_count() > before
        error = np.linalg.norm(y.cpu().numpy() - reference) / np.linalg.norm(reference)
        print(
            label,
            dual,
            double,
            "relative error",
            error,
            "first and warm ms",
            times,
            "scratch and FFT retained bytes",
            runtime.mrlang_cuda_cached_bytes(),
            runtime.mrlang_cuda_fft_held_bytes(),
        )
        assert error < (1e-11 if double else 2e-5)
        np.testing.assert_array_equal(x.cpu().numpy(), case.x)
        for actual, expected in zip(weights, case.values, strict=True):
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
