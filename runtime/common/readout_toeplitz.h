// Recognition and preparation for F^H R F as a zero-filled convolution.
// The tested algebra is in src/mrlang/_lattice.py::_along_readout; a
// production caller can use runtime/cpu/fft.cpp::mrlang_cpu_fft_strided_f64
// for the in-place transforms instead of constructing a dense DFT matrix.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace mrlang::readout_toeplitz {

using Index = std::size_t;
using Complex = std::complex<double>;
constexpr Index unlimited = std::numeric_limits<Index>::max();
// The admission tolerance of _lattice._along_readout, for float32 rounding.
constexpr double tolerance = 3e-6;

enum class Result { accepted, invalid, workspace, transform, not_toeplitz };

struct Bytes {
    Index matrix, transfer, output, total;
};

inline bool multiply(Index a, Index b, Index& out)
{
    if (b && a > unlimited / b)
        return false;
    out = a * b;
    return true;
}

inline bool add(Index a, Index b, Index& out)
{
    if (a > unlimited - b)
        return false;
    out = a + b;
    return true;
}

// The input matrix already exists and is read through the caller's reader.
// Count all explicitly live preparation arrays, the output, and a bound on
// additional FFT workspace supplied by the backend. The budget is available
// working memory beside other live data, not a prediction of GPU memory.
inline bool bytes(Index n, Index length, Index fft_workspace, Bytes& cost)
{
    if (n < 2 || n - 1 > unlimited - n || length < n + (n - 1))
        return false;
    Bytes b{};
    if (!multiply(n, n, b.matrix) || !multiply(b.matrix, sizeof(Complex), b.matrix) ||
        !multiply(length, sizeof(Complex), b.transfer) ||
        !multiply(length, sizeof(float), b.output) ||
        !add(b.matrix, b.transfer, b.total) || !add(b.total, b.output, b.total) ||
        !add(b.total, fft_workspace, b.total))
        return false;
    cost = b;
    return true;
}

inline Index shifted(Index i, Index centre, Index n)
{
    return i >= centre ? i - centre : n - (centre - i);
}

inline Index lag(Index i, Index j, Index length)
{
    return i >= j ? i - j : length - (j - i);
}

inline bool finite(Complex v)
{
    return std::isfinite(v.real()) && std::isfinite(v.imag());
}

// read(i,j) gives an entry of R in centred k-space order; storage may be
// real, complex or a phased real matrix. Fourier is a batched in-place
// unnormalised DFT, with signature
//   bool(Complex*, rows, cols, axis, forward, scale)
// over a row-major matrix, multiplying its result by scale. No transform
// is attempted if the caller's shape or workspace bound is inadmissible.
// On any refusal, no output entries are written.
template <class Read, class Fourier>
Result prepare(Index n, Index length, Read read, Fourier fft, float* output,
               Index budget, Index fft_workspace)
{
    Bytes cost{};
    if (!output || !bytes(n, length, fft_workspace, cost))
        return Result::invalid;
    if (cost.total > budget)
        return Result::workspace;

    try {
        std::vector<Complex> image(cost.matrix / sizeof(Complex));
        std::vector<Complex> transfer(length);
        const Index centre = n / 2;
        // IFFT-shift both k-space axes on the way into the only matrix-sized
        // working array. F^H R F: inverse transform along rows, forward along
        // columns, with the unitary normalization of the two combined.
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                Complex v = read(i, j);
                if (!finite(v))
                    return Result::invalid;
                image[shifted(i, centre, n) * n + shifted(j, centre, n)] = v;
            }
        if (!fft(image.data(), n, n, 0, false, 1.0 / double(n)) ||
            !fft(image.data(), n, n, 1, true, 1.0))
            return Result::transform;

        auto at = [&](Index i, Index j) {
            return image[shifted(i, centre, n) * n + shifted(j, centre, n)];
        };
        double largest = 0;
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                Complex v = at(i, j);
                if (!finite(v) || !std::isfinite(std::abs(v)))
                    return Result::invalid;
                largest = std::max(largest, std::abs(v));
                transfer[lag(i, j, length)] += v;
            }
        // Mean of each diagonal; division counts the entries without
        // materializing arrays of distances or counts.
        transfer[0] = Complex(transfer[0].real() / double(n), 0);
        for (Index d = 1; d < n; ++d) {
            const double count = double(n - d);
            // The real transfer requires Hermitian lags. Check the original
            // matrix against this Hermitianized candidate below: do not
            // discard a significant non-Hermitian component silently.
            Complex v = (transfer[d] / count + std::conj(transfer[length - d] / count)) * 0.5;
            transfer[d] = v;
            transfer[length - d] = std::conj(v);
        }
        // Compare with the actual transformed matrix, not just the mean of
        // a few representative diagonals. The tolerance is not tunable.
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                Complex v = transfer[lag(i, j, length)];
                if (!finite(v) || !(std::abs(at(i, j) - v) <= tolerance * largest))
                    return Result::not_toeplitz;
            }

        // All unused lags are already zero. The same transfer is obtained
        // from the Fourier series in _along_readout without a length-by-lags
        // matrix of angles, cosines or sines.
        std::vector<Complex>().swap(image);
        if (!fft(transfer.data(), 1, length, 1, true, 1.0))
            return Result::transform;
        double largest_transfer = 0;
        for (Complex v : transfer) {
            if (!finite(v) || !std::isfinite(std::abs(v)) ||
                std::abs(v.real()) > double(std::numeric_limits<float>::max()))
                return Result::invalid;
            largest_transfer = std::max(largest_transfer, std::abs(v));
        }
        for (Complex v : transfer)
            if (std::abs(v.imag()) > tolerance * largest_transfer)
                return Result::not_toeplitz;
        for (Index k = 0; k < length; ++k)
            output[k] = static_cast<float>(transfer[k].real());
        return Result::accepted;
    } catch (const std::bad_alloc&) {
        return Result::workspace;
    } catch (const std::length_error&) {
        return Result::workspace;
    }
}

} // namespace mrlang::readout_toeplitz
