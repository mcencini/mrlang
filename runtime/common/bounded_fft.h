// Bounded scalar complex128 FFT for numerical preparation, not the execution
// kernels. The radix-2 DIF/DIT order and butterflies are adapted from
// runtime/cuda/lines/transform.h. Bluestein's convolution follows DUCC0's
// third_party/ducc0/src/ducc0/fft/fft1d_impl.h (cfftpblue), used under the
// BSD-3-Clause license there (Copyright (C) 2010-2023 Max-Planck-Society,
// Copyright (C) 2019 Peter Bell; see that file for the notice).
// No plans, library dispatch, thread-local caches or hidden work arrays: the
// caller supplies all scratch. Transforms in both directions are unnormalised.
/* DUCC0 derived material, BSD-3-Clause:
 * Copyright (C) 2010-2023 Max-Planck-Society
 * Copyright (C) 2019 Peter Bell
 * Authors: Martin Reinecke, Peter Bell
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 * Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>

namespace mrlang::bounded_fft {

using Index = std::size_t;
using Complex = std::complex<double>;
constexpr Index max_entries = std::numeric_limits<Index>::max() / sizeof(Complex);
constexpr double pi = 3.141592653589793238462643383279502884;

struct Work {
    Index convolution, entries;
};

inline bool power_of_two(Index n)
{
    return n && !(n & (n - 1));
}

// Bluestein uses one chirp spectrum, one convolution vector and N chirps.
// Both convolution arrays have power-of-two length >= 2 N - 1. Count exact
// array entries, checking representable byte counts before any allocation.
inline bool workspace(Index n, Work& work)
{
    if (!n || n > max_entries)
        return false;
    if (power_of_two(n)) {
        work = {n, 0};
        return true;
    }
    const Index wanted = n + (n - 1);
    Index m = 1;
    while (m < wanted) {
        if (m > max_entries / 2)
            return false;
        m *= 2;
    }
    if (m > (max_entries - n) / 2)
        return false;
    work = {m, 2 * m + n};
    return true;
}

// DIF: natural input, bit-reversed output; DIT does the reverse. Inside
// Bluestein the permutation is shared by the two forward FFTs and can be
// omitted entirely on both sides of their pointwise product.
inline void radix2(Complex* data, Index n, Index stride, bool forward, bool dif)
{
    const double sign = forward ? -1.0 : 1.0;
    for (Index half = dif ? n / 2 : 1; half && half < n;
         half = dif ? half / 2 : 2 * half) {
        const double angle = sign * pi / double(half);
        const Complex root = std::polar(1.0, angle);
        Complex turn = 1;
        for (Index k = 0; k < half; ++k) {
            // Bound recurrence drift without a table of twiddles.
            if (k % 64 == 0)
                turn = std::polar(1.0, angle * double(k));
            for (Index base = k; base < n; base += 2 * half) {
                Complex& a = data[base * stride];
                Complex& b = data[(base + half) * stride];
                const Complex first = a, second = dif ? b : turn * b;
                a = first + second;
                b = dif ? turn * (first - second) : first - second;
            }
            turn *= root;
        }
    }
}

inline void natural_order(Complex* data, Index n, Index stride)
{
    // The usual bit reversal: walk the index in reverse-bit order by binary
    // carry, as in transform.h::reversed, instead of storing a table.
    for (Index i = 1, j = 0; i < n; ++i) {
        Index bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(data[i * stride], data[j * stride]);
    }
}

// The same caller-owned arena can be reused for all three preparation FFTs.
// It must not alias data. On invalid shape or insufficient work, no data is
// written. No dynamic allocations are made inside this adapter.
struct Fourier {
    Complex* scratch;
    Index entries;

    bool operator()(Complex* data, Index rows, Index cols, unsigned axis,
                    bool forward, double scale) const
    {
        if (!data || !rows || !cols || axis > 1 || rows > max_entries / cols ||
            !std::isfinite(scale))
            return false;
        const Index n = axis == 0 ? rows : cols, batch = axis == 0 ? cols : rows;
        const Index stride = axis == 0 ? cols : 1, distance = axis == 0 ? 1 : cols;
        Work work{};
        if (!workspace(n, work) || work.entries > entries || (work.entries && !scratch))
            return false;
        if (!work.entries) {
            for (Index line = 0; line < batch; ++line) {
                Complex* here = data + line * distance;
                radix2(here, n, stride, forward, true);
                natural_order(here, n, stride);
                if (scale != 1)
                    for (Index k = 0; k < n; ++k)
                        here[k * stride] *= scale;
            }
            return true;
        }

        const Index m = work.convolution;
        Complex* vector = scratch;
        Complex* spectrum = scratch + m;
        Complex* chirp = scratch + 2 * m;
        std::fill_n(spectrum, m, Complex{});
        const double sign = forward ? -1.0 : 1.0;
        // exp(sign i pi k^2 / n), reducing k^2 modulo 2n without an
        // overflowing square. n <= max_entries ensures the recurrence fits.
        Index square = 0;
        for (Index k = 0; k < n; ++k) {
            chirp[k] = std::polar(1.0, sign * pi * double(square) / double(n));
            spectrum[k] = std::conj(chirp[k]);
            if (k)
                spectrum[m - k] = spectrum[k];
            square = (square + 2 * k + 1) % (2 * n);
        }
        radix2(spectrum, m, 1, true, true);
        for (Index line = 0; line < batch; ++line) {
            Complex* here = data + line * distance;
            for (Index k = 0; k < n; ++k)
                vector[k] = here[k * stride] * chirp[k];
            std::fill(vector + n, vector + m, Complex{});
            radix2(vector, m, 1, true, true);
            for (Index k = 0; k < m; ++k)
                vector[k] *= spectrum[k];
            radix2(vector, m, 1, false, false);
            const double normalization = scale / double(m);
            for (Index k = 0; k < n; ++k)
                here[k * stride] = vector[k] * chirp[k] * normalization;
        }
        return true;
    }
};

} // namespace mrlang::bounded_fft
