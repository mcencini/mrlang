// Standalone arithmetic candidate for #230, not a native/package test.
// Pinned runtime/moments.h at 060b1ef0, blob 54a7dec2:
// back_place sums L^H (s g); s can vary with channel.
// A widened, compensated sum of rounded triple products is not sufficient.
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>

struct Product {
    double hi, lo;
};

static Product split_product(float a, float b, float c) {
    const double ab = double(a) * double(b); // exact for binary32 operands
    const double hi = ab * double(c);
    return {hi, std::fma(ab, double(c), -hi)};
}

int main() {
    const std::array<std::array<int, 3>, 7> scales{{
        {0, 0, 0}, {80, -80, 0}, {-100, 100, 0}, {-70, -30, 0},
        {100, -20, 20}, {0, 0, -120}, {90, 90, -90}
    }};
    int cancellations = 0, ordinary = 0;
    for (int power = 20; power <= 23; ++power) {
        const int x = 1 << power;
        // (x-1)^2*(x+2) - (x+1)^2*(x-2) == 4 exactly.
        for (auto e : scales) {
            const float a = std::ldexp(float(x - 1), e[0]);
            const float b = std::ldexp(float(x - 1), e[1]);
            const float c = std::ldexp(float(x + 2), e[2]);
            const float d = std::ldexp(float(x + 1), e[0]);
            const float f = std::ldexp(float(x + 1), e[1]);
            const float g = -std::ldexp(float(x - 2), e[2]);
            const double expected = std::ldexp(4.0, e[0] + e[1] + e[2]);
            assert(std::isfinite(float(expected)) && float(expected) != 0);
            auto p = split_product(a, b, c), q = split_product(d, f, g);
            auto r = split_product(c, a, b), t = split_product(g, d, f);
            // Even perfect summation of the rounded high terms gives zero.
            assert(p.hi + q.hi == 0 && r.hi + t.hi == 0);
            assert(p.lo + q.lo == expected && r.lo + t.lo == expected);
            ++cancellations;
        }
        // Two-factor products are exact in FP64; ordinary triple products
        // with small integer factors also have zero product residual.
        for (int i = 1; i <= 8; ++i) {
            auto p = split_product(float(x), float(i), float(i + 1));
            assert(p.hi == double(x) * i * (i + 1) && p.lo == 0);
            ++ordinary;
        }
    }
    std::cout << cancellations << " cancellation controls, " << ordinary
              << " ordinary controls passed\n";
}
