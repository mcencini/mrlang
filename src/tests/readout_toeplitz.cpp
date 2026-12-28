// Independent centred DFT and convolution comparisons for the C++ rule.
#include "common/readout_toeplitz.h"

#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <vector>

using namespace mrlang::readout_toeplitz;
using Float = std::complex<float>;

constexpr double pi = 3.141592653589793238462643383279502884;

// Small unnormalised DFT used only by the test, not the bounded adapter.
struct Direct {
    unsigned calls = 0;
    unsigned fail_after = 0;

    bool operator()(Complex* data, Index rows, Index cols, unsigned axis, bool forward, double scale)
    {
        if (++calls == fail_after)
            return false;
        const double sign = forward ? -1 : 1;
        const Index n = axis == 0 ? rows : cols, batch = axis == 0 ? cols : rows;
        std::vector<Complex> out(n);
        for (Index line = 0; line < batch; ++line) {
            auto index = [&](Index k) { return axis == 0 ? k * cols + line : line * cols + k; };
            for (Index k = 0; k < n; ++k) {
                Complex s = 0;
                for (Index j = 0; j < n; ++j)
                    s += data[index(j)] * std::polar(1.0, sign * 2 * pi * double(j * k) / double(n));
                out[k] = scale * s;
            }
            for (Index k = 0; k < n; ++k)
                data[index(k)] = out[k];
        }
        return true;
    }
};

// A separate centred DFT spelling: F(row,col), including the shift of odd lengths.
Complex centred(Index row, Index col, Index n)
{
    const double r = double(row) - double(n / 2), c = double(col) - double(n / 2);
    return std::polar(1.0 / std::sqrt(double(n)), -2 * pi * r * c / double(n));
}

std::vector<Complex> product(const std::vector<Complex>& a, const std::vector<Complex>& b, Index n)
{
    std::vector<Complex> out(n * n);
    for (Index i = 0; i < n; ++i)
        for (Index k = 0; k < n; ++k)
            for (Index j = 0; j < n; ++j)
                out[i * n + j] += a[i * n + k] * b[k * n + j];
    return out;
}

void one(unsigned seed, bool bounded)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniform(-1, 1);
    Index n = 2 + rng() % 15, p = 2 * n - 1 + rng() % 10, count = 1 + rng() % (n + 4);
    std::vector<Complex> F(n * n), H(n * n), T(n * n);
    // Positive semidefinite Toeplitz normal from arbitrary off-grid frequencies.
    // These are not tied to a particular ramp shape, parity or number of samples.
    for (Index k = 0; k < count; ++k) {
        double f = pi * uniform(rng), w = (1 + uniform(rng)) / double(count);
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j)
                T[i * n + j] += w * std::polar(1.0, f * (double(i) - double(j)));
    }
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            F[i * n + j] = centred(i, j, n);
            H[i * n + j] = std::conj(centred(j, i, n));
        }
    auto R = product(product(F, T, n), H, n);
    // Preserve the usual rounding of the actual stored normal. Check a
    // strided bank with gaps rather than passing a copied contiguous double R.
    const Index stride = n + 3;
    std::vector<Float> stored(n * stride, Float{99, 99});
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            stored[i * stride + j] = Float(R[i * n + j]);
            R[i * n + j] = Complex(stored[i * stride + j]);
        }
    const auto reference = product(product(H, R, n), F, n);
    auto read = [&](Index i, Index j) { return Complex(stored.at(i * stride + j)); };
    Direct d;
    Bytes cost{};
    // Reserve workspace of the test Fourier callback (one line).
    Index fft_room = std::max(n, p) * sizeof(Complex);
    assert(bounded ? bounded_bytes(n, p, cost, fft_room) : bytes(n, p, fft_room, cost));
    assert(cost.matrix == n * n * sizeof(Complex));
    assert(cost.total == cost.matrix + p * (sizeof(Complex) + sizeof(float)) + fft_room);
    std::vector<float> out(p, -123);
    auto make = [&](auto reader, Index budget) {
        return bounded ? prepare_bounded(n, p, reader, out.data(), budget)
                       : prepare(n, p, reader, std::ref(d), out.data(), budget, fft_room);
    };
    unsigned reads = 0;
    auto counted = [&](Index i, Index j) { ++reads; return read(i, j); };
    assert(make(counted, cost.total - 1) == Result::workspace);
    assert(reads == 0);
    assert(d.calls == 0);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));
    assert(make(read, cost.total) == Result::accepted);
    assert(d.calls == (bounded ? 0u : 3u));

    // Independent check of the actual *operator* on a random complex image:
    // dense F^H R F versus padded convolution with the resulting real transfer.
    std::vector<Complex> x(n), padded(p), direct(n);
    for (Index i = 0; i < n; ++i)
        x[i] = {uniform(rng), uniform(rng)};
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j)
            direct[i] += reference[i * n + j] * x[j];
    for (Index k = 0; k < p; ++k) {
        for (Index j = 0; j < n; ++j)
            padded[k] += x[j] * std::polar(1.0, -2 * pi * double(k * j) / double(p));
        padded[k] *= out[k];
    }
    double err = 0, norm = 0;
    for (Index i = 0; i < n; ++i) {
        Complex v = 0;
        for (Index k = 0; k < p; ++k)
            v += padded[k] * std::polar(1.0, 2 * pi * double(k * i) / double(p)) / double(p);
        err += std::norm(v - direct[i]);
        norm += std::norm(direct[i]);
    }
    assert(std::sqrt(err) <= 2e-6 * (1 + std::sqrt(norm)));

    // Non-Toeplitz Hermitian matrix; a true departure must not be averaged
    // away by the native admission. Construct it in the image domain.
    T[(n - 1) * n + n - 1] += 0.1;
    auto bad = product(product(F, T, n), H, n);
    auto rejected = [&](Index i, Index j) { return bad.at(i * n + j); };
    std::fill(out.begin(), out.end(), -123);
    assert(make(rejected, cost.total) == Result::not_toeplitz);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));

    // A Toeplitz but non-Hermitian matrix has a complex transfer: refuse
    // rather than erase its imaginary part.
    bad = product(product(F, reference, n), H, n);
    for (Index i = 0; i < n; ++i)
        bad[i * n + i] += Complex(0, 0.1);
    assert(make(rejected, cost.total) == Result::not_toeplitz);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));
}

// A direct DFT compares the bounded callback itself, including strided batch
// axes and both signs/scales. Check natural ordering, exact scratch size and
// the deliberately short arena before testing the full readout preparation.
void fourier(unsigned seed, Index n)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniform(-1, 1);
    namespace fft = mrlang::bounded_fft;
    fft::Work work{};
    assert(fft::workspace(n, work));
    if (fft::power_of_two(n))
        assert(work.entries == 0);
    else {
        assert(fft::power_of_two(work.convolution));
        assert(work.convolution >= 2 * n - 1 && work.convolution / 2 < 2 * n - 1);
        assert(work.entries == 2 * work.convolution + n);
    }
    // Guard both ends of a caller-owned arena. No space beyond the certified
    // entry count belongs to the FFT, even for the final partial convolution.
    const Complex guard = {1e90, -1e90};
    std::vector<Complex> scratch(work.entries + 2, guard);
    fft::Fourier transform{scratch.data() + 1, work.entries};
    for (unsigned axis = 0; axis < 2; ++axis) {
        const Index rows = axis == 0 ? n : 3, cols = axis == 0 ? 3 : n;
        std::vector<Complex> values(rows * cols);
        for (auto& v : values)
            v = Complex(uniform(rng), uniform(rng));
        for (bool forward : {true, false}) {
            auto got = values, want = values;
            const double scale = uniform(rng);
            if (work.entries) {
                fft::Fourier short_work{scratch.data() + 1, work.entries - 1};
                assert(!short_work(got.data(), rows, cols, axis, forward, scale));
                assert(got == values);
            }
            Direct d;
            assert(d(want.data(), rows, cols, axis, forward, scale));
            assert(transform(got.data(), rows, cols, axis, forward, scale));
            double err = 0, norm = 0;
            for (Index k = 0; k < got.size(); ++k) {
                err += std::norm(got[k] - want[k]);
                norm += std::norm(want[k]);
            }
            assert(std::sqrt(err) <= 2e-11 * (1 + std::sqrt(norm)));
            assert(scratch.front() == guard && scratch.back() == guard);
        }
    }
}

int main()
{
    for (unsigned seed = 928000; seed < 928384; ++seed)
        one(seed, false);
    for (unsigned seed = 931000; seed < 931384; ++seed)
        one(seed, true);
    for (Index n = 1; n <= 80; ++n)
        fourier(unsigned(932000 + n), n);
    for (Index n : {127, 128, 255, 256, 257, 432, 496, 511, 512, 620, 708})
        fourier(unsigned(933000 + n), n);
    Bytes cost{};
    assert(!bytes(1, 2, 0, cost));
    assert(!bytes(5, 8, 0, cost));
    assert(!bytes(unlimited, unlimited, 0, cost));
    assert(!bytes(2, unlimited, 0, cost));
    assert(!bytes(2, 4, unlimited, cost));
    Index scratch_bytes = 0;
    assert(!bounded_bytes(1, 2, cost, scratch_bytes));
    assert(!bounded_bytes(5, 8, cost, scratch_bytes));
    assert(!bounded_bytes(unlimited, unlimited, cost, scratch_bytes));
    assert(!bounded_bytes(2, unlimited, cost, scratch_bytes));
    mrlang::bounded_fft::Work work{};
    assert(!mrlang::bounded_fft::workspace(0, work));
    assert(!mrlang::bounded_fft::workspace(unlimited, work));
    assert(!mrlang::bounded_fft::workspace(mrlang::bounded_fft::max_entries, work));
    std::vector<Complex> malformed(4, Complex{1, 2});
    const auto untouched = malformed;
    mrlang::bounded_fft::Fourier no_scratch{nullptr, 0};
    assert(!no_scratch(malformed.data(), 2, 2, 2, true, 1));
    assert(!no_scratch(malformed.data(), 0, 2, 0, true, 1));
    assert(!no_scratch(malformed.data(), unlimited, 2, 0, true, 1));
    assert(!no_scratch(malformed.data(), 2, 2, 0, true,
                       std::numeric_limits<double>::quiet_NaN()));
    assert(malformed == untouched);

    std::vector<float> output(4, -123);
    auto identity = [](Index i, Index j) { return Complex(i == j ? 1 : 0); };
    assert(bytes(2, 4, 4 * sizeof(Complex), cost));
    auto nan = [](Index, Index) { return Complex(std::numeric_limits<double>::quiet_NaN(), 0); };
    Direct d;
    assert(prepare(2, 4, nan, std::ref(d), output.data(), cost.total, 4 * sizeof(Complex)) == Result::invalid);
    assert(prepare_bounded(2, 4, nan, output.data(), cost.total) == Result::invalid);
    assert(prepare_bounded(2, 4, identity, nullptr, cost.total) == Result::invalid);
    assert(std::all_of(output.begin(), output.end(), [](float v) { return v == -123; }));
    assert(d.calls == 0);
    for (unsigned stage = 1; stage <= 3; ++stage) {
        Direct failed{0, stage};
        assert(prepare(2, 4, identity, std::ref(failed), output.data(), cost.total, 4 * sizeof(Complex)) ==
               Result::transform);
        assert(std::all_of(output.begin(), output.end(), [](float v) { return v == -123; }));
    }
    auto zero = [](Index, Index) { return Complex{}; };
    assert(prepare(2, 4, zero, std::ref(d), output.data(), cost.total, 4 * sizeof(Complex)) == Result::accepted);
    assert(std::all_of(output.begin(), output.end(), [](float v) { return v == 0; }));
    assert(bounded_bytes(2, 4, cost, scratch_bytes) && scratch_bytes == 0);
    assert(prepare_bounded(2, 4, zero, output.data(), cost.total) == Result::accepted);
    assert(std::all_of(output.begin(), output.end(), [](float v) { return v == 0; }));
    std::cout << "384 direct + 384 fresh bounded FFT Toeplitz operators, 364 FFT comparisons, "
                 "non-Toeplitz and non-Hermitian refusals, workspace guards passed\n";
}
