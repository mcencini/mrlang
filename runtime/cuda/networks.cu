// Steps of denoising networks and learned potentials on NVIDIA cards, on the caller's stream and in the
// CUDA context of the calling thread (PyTorch's).  The convolutions between them
// stay PyTorch's.

#include "attention.cuh"
#include "group_norm.cuh"
#include "potential.cuh"
