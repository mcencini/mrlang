#include "turns.cuh"
using namespace mrlang_lines;

// Identity-coil/no-basis wrapper matching emitTurns's no-weight Run.
// Uses actual existing pass (no alternate numerical kernel).
struct Run {
    const cplx* src;
    cplx* dst;
    size_t n[3], V, coils;
    bool adds, spends;
    MRLANG_DEVICE cplx load(size_t c, size_t g) const { return src[c * V + g]; }
    MRLANG_DEVICE void store(size_t c, size_t g, cplx v) const {
        dst[c * V + g] = adds ? cadd(dst[c * V + g], v) : v;
    }
    MRLANG_DEVICE cplx taken(size_t, cplx v) const { return v; }
    MRLANG_DEVICE cplx given(size_t, cplx v) const { return v; }
    enum { Plain = 1, Taken = 0 };
};

extern "C" MRLANG_SHARED int host_pose_gather(void* ap, void* bp, const double* params,
    double* gradient, unsigned z, unsigned y, unsigned x) {
    auto a = static_cast<cplx*>(ap);
    auto b = static_cast<cplx*>(bp);
    const size_t V = (size_t)z * y * x;
    const Run r[2] = {
        {a, a, {z, y, x}, V, 1, false, false},
        {b, b, {z, y, x}, V, 1, false, false},
    };
    constexpr unsigned axes[5] = {2, 1, 0, 1, 2};
    Leg legs[5]{};
    double inv[15];
    for (unsigned j = 0; j < 5; j++) {
        legs[j].axis = axes[j];
        for (unsigned c = 0; c < 3; c++)
            inv[3*j+c] = -params[3*(4-j)+c];
        legs[j].add(inv + 3*j, 1.);
        legs[j].change(gradient + 3*(4-j));
    }
    return turn_volumes<false, false, TURNS_GATHER>(r, legs, 5);
}
