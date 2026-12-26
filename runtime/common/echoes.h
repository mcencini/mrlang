// An echo train by a transform along it, on a processor (LowerTrains.cpp).
//
// From an echo to the next the phase of a voxel goes on by the same step, so the lines
// of a train are the transform of the image at places of their own: a voxel goes onto a
// grid through a window, and the grid is transformed.  How long the grid and how wide
// the window is, for the kernel and for whoever asks what it costs.

#ifndef MRLANG_COMMON_ECHOES_H
#define MRLANG_COMMON_ECHOES_H

namespace mrlang {
namespace echoes {

/// Cells that a voxel goes to, and how many times longer than the train the grid is at
/// least.  Of 60 to 82 lines the error of A^H A is 3e-7 to 4e-7, that of the sums as
/// they stand 6e-7 to 1e-6; a window of 6 cells gives 2e-6 to 3e-6.
constexpr int WIDTH = 7;
constexpr double LONGER = 2.3;

/// The grids there are: a transform takes steps of 4, and one of 2 or 3.  144 and 288
/// cells for 128 and 256 are not faster (96 lines, one thread: 6.2 ms for 4.6).
constexpr int GRIDS[] = {16,  24,  32,  48,  64,   96,   128, 192,
                         256, 384, 512, 768, 1024, 1536, 2048};

/// Lines of the longest train.
constexpr int LONGEST = int(2048 / LONGER);

/// Cells of the grid for a train of `lines`.
constexpr int grid(int lines) {
  for (int n : GRIDS)
    if (n >= LONGER * lines)
      return n;
  return 0;
}

} // namespace echoes
} // namespace mrlang

#endif
