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
        (None, False, "chain"),
        (None, True, "chain"),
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
    case = (
        FilterChain(0, (128, 128, 128), True, double)
        if storage == "chain"
        else Packed(0, shape, True, False, dual, double, storage)
    )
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

    def compare(label, text):
        torch.cuda.synchronize()
        runtime.mrlang_cuda_fft_release()
        runtime.mrlang_cuda_release_cache()
        assert runtime.mrlang_cuda_cached_bytes() == 0
        assert runtime.mrlang_cuda_fft_held_bytes() == 0
        baseline = torch.cuda.memory_allocated() - y.nbytes
        if text is not None:
            fn = getattr(library, _compile.symbol(text, False))
            fn.restype = None

            def apply():
                fn(*args)

        else:
            native = case.handwritten(weights)

            def apply():
                native._apply_native(x, y)

        y.fill_(float("nan"))
        torch.cuda.synchronize()
        runtime.mrlang_cuda_clear_error()
        before = runtime.mrlang_cuda_launch_count()
        times = []
        for calls in (1, 20):
            if calls > 1:
                # The steady-state peak includes the output, turn tables,
                # all cached scratch and the shared FFT work area. A new
                # temporary outside either cache invalidates this measure.
                torch.cuda.reset_peak_memory_stats()
                allocations = runtime.mrlang_cuda_allocation_count()
                scratch = runtime.mrlang_cuda_cached_bytes()
                fft = runtime.mrlang_cuda_fft_held_bytes()
            start = time.perf_counter()
            for _ in range(calls):
                apply()
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start) / calls)
            assert not runtime.mrlang_cuda_last_error()
        assert allocations == runtime.mrlang_cuda_allocation_count()
        assert scratch == runtime.mrlang_cuda_cached_bytes()
        assert fft == runtime.mrlang_cuda_fft_held_bytes()
        peak = torch.cuda.max_memory_allocated() - baseline + scratch + fft
        assert peak >= y.nbytes
        if text is not None:
            assert runtime.mrlang_cuda_launch_count() > before
        error = np.linalg.norm(y.cpu().numpy() - reference) / np.linalg.norm(reference)
        print(
            label,
            storage,
            dual,
            double,
            "relative error",
            error,
            "first and warm ms",
            times,
            "warm peak bytes (including output)",
            peak,
            "scratch and FFT retained bytes",
            scratch,
            fft,
        )
        assert error < (1e-11 if double else 2e-5)
        np.testing.assert_array_equal(x.cpu().numpy(), case.x)
        for actual, expected in zip(weights, case.values, strict=True):
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)

    compare("full", full)
    compare("packed", packed)
    if storage == "chain" and not double:
        compare("handwritten", None)


class FilterChain(test_lowering.Form):
    """Four frequency diagonals interleaved with spatial weights, on pairs."""

    def __init__(self, seed, dims, centered, double):
        self.dims, self.centered, self.fp64 = dims, centered, double
        super().__init__(seed)

    def written(self):
        self.double = self.fp64
        n = self.dims
        small = (*n[:-1], n[-1] // 2)
        pair = self.emit(f"mri.pairs as {self.linop(small,n)}"), small, n
        axes = ", ".join(map(str, range(len(n))))
        how = ", centered" * self.centered
        fft = (
            self.emit(
                f"mri.fft {{axes = array<i64: {axes}>{how}, mri.packed_real}} : "
                f"{self.linop(n)}"
            ),
            n,
            n,
        )

        def spatial():
            w = self.weights(n, w=n, kind="real")
            self.values[-1] = 0.5 + np.abs(self.values[-1])
            return self.product(self.adjoint(pair), w, pair)

        def frequency(kind):
            h = self.weights(n, w=n, kind=kind)
            # Exact Hermitian symmetry, including DC and Nyquist planes.
            raw = self.values[-1]
            reflected = np.roll(np.flip(raw), 1, axis=tuple(range(len(n))))
            even = (raw + reflected.conj()) / 2
            self.values[-1] = np.fft.fftshift(even) if self.centered else even
            return self.product(self.adjoint(pair), self.adjoint(fft), h, fft, pair)

        f, g = frequency("complex"), frequency("real")
        a, b, c = spatial(), spatial(), spatial()
        return self.kernel(
            self.product(a, self.adjoint(f), b, self.adjoint(g), c, g, b, f, a)
        )

    def handwritten(self, weights):
        import mrlang as mr
        from mrlang import _real_filter
        from mrlang._linop import RealPairs

        fft = mr.FFT(self.dims, tuple(range(len(self.dims))), centred=self.centered)
        h, k, a, b, c = map(mr.Diagonal, weights)
        left = fft.H @ k @ fft @ b @ fft.H @ h @ fft @ a
        native = _real_filter.of(
            left.H @ c @ left, RealPairs(self.dims), weights[0].device
        )
        assert isinstance(native, _real_filter.RealFilter)
        assert len(native.functions) == 4
        return native

    def meant(self, _):
        h, k, a, b, c = map(test_lowering.exact, self.values)
        if self.centered:
            h, k = map(np.fft.ifftshift, (h, k))
        x = self.x.astype(np.complex128).view(np.float64) * a
        for d, w in ((h, b), (k, c), (k, b), (h.conj(), a)):
            x = np.fft.ifftn(np.fft.fftn(x) * d) * w
        assert np.linalg.norm(x.imag) < 1e-12 * np.linalg.norm(x)
        return x.real[..., ::2] + 1j * x.real[..., 1::2]


@pytest.mark.parametrize("card", [False, True])
def test_filter_chain(card, monkeypatch):
    cases = [
        FilterChain(i, *spec)
        for i, spec in enumerate(
            itertools.product(((5, 10), (3, 6, 14)), (False, True), (False, True))
        )
    ]
    text = cases[-1].text
    for packed in (True, False):
        lowered = subprocess.check_output(
            [str(test_lowering.OPT), "--canonicalize", "--mri-lower-to-linalg"],
            input=text if packed else text.replace(", mri.packed_real", ""),
            text=True,
        )
        ffts = [line for line in lowered.splitlines() if "mri.fft_kernel" in line]
        assert len(ffts) == 8
        # The compact pass absorbs centering into its diagonal and runs
        # uncentered transforms on the original packed dimensions.
        assert all(("centered" not in line) == packed for line in ffts)
    monkeypatch.setattr(
        test_lowering, "rewritten", lambda text: {f"s{c.seed}": None for c in cases}
    )
    assert not test_lowering.differences(
        cases,
        "x86-64",
        build=test_card_lowering.compiled if card else None,
        rtol32=2e-5,
    )
