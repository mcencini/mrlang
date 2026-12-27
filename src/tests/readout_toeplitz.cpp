// Independent centred DFT and convolution comparisons for the C++ rule.
#include "common/readout_toeplitz.h"

#include <cassert>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>

using namespace mrlang::readout_toeplitz;
using Float = std::complex<float>;

constexpr double pi = 3.141592653589793238462643383279502884;

// Small unnormalised DFT used only by the test. The production integration
// will use the batched CPU FFT interface in runtime/cpu/fft.cpp.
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

void one(unsigned seed)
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
    const Index fft_room = std::max(n, p) * sizeof(Complex);
    assert(bytes(n, p, fft_room, cost));
    assert(cost.matrix == n * n * sizeof(Complex));
    assert(cost.total == cost.matrix + p * (sizeof(Complex) + sizeof(float)) + fft_room);
    std::vector<float> out(p, -123);
    assert(prepare(n, p, read, std::ref(d), out.data(), cost.total - 1, fft_room) == Result::workspace);
    assert(d.calls == 0);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));
    assert(prepare(n, p, read, std::ref(d), out.data(), cost.total, fft_room) == Result::accepted);
    assert(d.calls == 3);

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
    assert(prepare(n, p, rejected, std::ref(d), out.data(), cost.total, fft_room) == Result::not_toeplitz);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));

    // A Toeplitz but non-Hermitian matrix has a complex transfer: refuse
    // rather than erase its imaginary part.
    bad = product(product(F, reference, n), H, n);
    for (Index i = 0; i < n; ++i)
        bad[i * n + i] += Complex(0, 0.1);
    assert(prepare(n, p, rejected, std::ref(d), out.data(), cost.total, fft_room) == Result::not_toeplitz);
    assert(std::all_of(out.begin(), out.end(), [](float v) { return v == -123; }));
}

int main()
{
    for (unsigned seed = 928000; seed < 928384; ++seed)
        one(seed);
    Bytes cost{};
    assert(!bytes(1, 2, 0, cost));
    assert(!bytes(5, 8, 0, cost));
    assert(!bytes(unlimited, unlimited, 0, cost));
    assert(!bytes(2, unlimited, 0, cost));
    assert(!bytes(2, 4, unlimited, cost));

    std::vector<float> output(4, -123);
    auto identity = [](Index i, Index j) { return Complex(i == j ? 1 : 0); };
    assert(bytes(2, 4, 4 * sizeof(Complex), cost));
    auto nan = [](Index, Index) { return Complex(std::numeric_limits<double>::quiet_NaN(), 0); };
    Direct d;
    assert(prepare(2, 4, nan, std::ref(d), output.data(), cost.total, 4 * sizeof(Complex)) == Result::invalid);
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
    std::cout << "384 fresh Toeplitz operators, non-Toeplitz and non-Hermitian refusals, workspace guards passed\n";
}
