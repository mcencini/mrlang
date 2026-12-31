// What nufft.cpp asks of nufft_sense.cu, which reaches into cuFINUFFT's plan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "../common/nufft_maps.h"

struct MrlangTransform {
  int adjoint, add;    // add: to what the output holds
  int transforms;      // coils, or images of a batch
  void *image;         // image sets if there are maps, otherwise one a transform
  void *samples;       // transforms x count, complex
  const void *maps;    // strided voxelwise matrix, or null
  const void *weights; // count, complex, or null; conjugated in the adjoint
  float scale;
  void *room;          // `mrlang_sense_room` bytes on the card, for this call
  void *stream;
  MrlangMapLayout layout; // used only with maps
};

// How a transform is made, for measurements (`mrlang_cuda_nufft_tune`).
enum {
  MRLANG_NUFFT_SPREADER,  // 0: in fixed point; 1 to 3: cuFINUFFT's gpu_method
  MRLANG_NUFFT_CALLBACKS, // 0: passes beside the transform
  MRLANG_NUFFT_BIN,       // grid points along a bin's edge; 0: cuFINUFFT's choice
  MRLANG_NUFFT_PER,       // samples of a block of threads
  MRLANG_NUFFT_TIMED,     // 1: wait after each stage and add its time up
  MRLANG_NUFFT_THREADS,   // of a block that spreads; 0: 256
  MRLANG_NUFFT_TUNES
};
extern int mrlang_nufft_tuned[MRLANG_NUFFT_TUNES];

// Milliseconds since last asked: image to grid, or grid to image, where that is
// a pass; the transform; the samples.
extern double mrlang_nufft_stages[3];

// Once cuFINUFFT has sorted the samples: puts those of a bin in the order they were given
// in, in `room` where the coordinates were unless the plan goes on reading them, and lets
// go of what a plan holds that these transforms do not use: its cuFFT plan with its work
// area, and what only the sorting read.  1 with the reason in `error`, else 0.
int mrlang_sense_settle(void *plan, float *room, void *stream, std::string &error);

// The trajectory, borrowed: count x dim on the card, kx first, and what turns it
// into radians per pixel.
struct MrlangPlaces {
  const float *at;
  float turn[3];
};

// The coordinates in radians per pixel, an array an axis after the other in `out`.
int mrlang_sense_radians(const MrlangPlaces &at, int dim, int64_t count, float *out, void *stream,
                         std::string &error);
// Whether a plan goes on reading those arrays: where cuFINUFFT's own kernels run.
bool mrlang_sense_keeps(void *plan);

// Bytes that say which parts of the fine grid the samples touch, so that the others are
// left out; 0 where that does not pay.
size_t mrlang_sense_bits(void *plan);

size_t mrlang_sense_room(void *plan, const MrlangTransform &how);
int mrlang_sense_execute(void *plan, const MrlangPlaces &at, const MrlangTransform &how,
                         std::string &error);

// The samples' side alone, for kernels that do the transforms themselves
// (lines/samples.h), of one image: `row` as in MrlangSamples.
int mrlang_sense_gather(void *plan, const MrlangPlaces &at, const void *weights, const void *row,
                        int64_t each, const void *grid, void *samples, int add, void *stream);
int mrlang_sense_spread(void *plan, const MrlangPlaces &at, const void *weights, const void *row,
                        int64_t each, const void *samples, void *grid, void *stream);
// The fine grid, z, y and x, and whether both directions of it are ours; the first `touched`
// bits where those are asked for.
int mrlang_sense_volume(void *plan, const MrlangPlaces &at, int64_t size[3], unsigned *touched,
                        void *stream);
// The kernel's transform at 0, 1, ... steps from the middle of axis d, x first, into
// host memory.
int mrlang_sense_kernel(void *plan, int d, int64_t count, float *out);
