# Denoisers, unrolled networks and learned regularizers

## What there is

| | What it does |
|---|---|
| `mr.Denoiser(net, patch=64)` | any PyTorch network on complex images, a patch at a time, from host memory, in half precision |
| `mr.priors.ImplicitPrior(D, sigma)` | such a denoiser in `mr.fista`, `mr.admm` or a step |
| `mr.Unrolled(step, iterations)` | a few steps of a solver as one network: `model(A.N, A.H(y))` |
| `mr.priors.SmoothPrior(net, weight, sigma)` with `mr.nmapg` | a network that is an energy, minimized |
| `mr.nets.UNet`, `DRUNet`, `WCRR` | ready-made networks |
| `mr.nets.fused()` | the fused norm in a training loop of one's own |

Loss, optimizer, data and training loop are PyTorch's: there is no trainer here.

## Where it comes from

| Here | Source |
|---|---|
| patches, random shift, half precision, streams, CUDA graph | mri2qmap-bartorch `src/mri2qmap/denoiser.py` |
| complex channels, scaling, patches in training | bartorch `src/bartorch/learning/_channels.py`, `_patches.py` |
| fused norm, neighbourhood attention | bartorch `src/csrc/ops/groupnorm.cu`, `attention.cu` |
| `UNet`, `Unrolled` | bartorch `src/bartorch/learning/_nets.py`, `_unrolled.py` |
| `DRUNet` | cszn/DPIR through deepinverse `deepinv/models/drunet.py`; same output |
| `WCRR`, `nmapg` | Shamachrist7/wcrr-noncartesian-3d-mri; same result (3e-6) in as many iterations |

New here: the gradient of the fused norm, its CPU version, fusing in any network,
patches read around the edge without rolling the volume, the gradient patch by patch,
WCRR in slabs, one normal operator per iteration in `nmapg`.

## The fused norm

`GroupNorm`, a scale and shift made from the noise level, and `SiLU` are three passes
over the features in PyTorch and one here. It is one kernel for any network, not one
per architecture. `fused()` finds it as the network runs: a norm returns a tensor that
is not computed yet, a multiplication or addition of one value per channel is noted on
it, and `SiLU`, or any other use, computes it. Nothing is traced or compiled, so a
network with Python control flow works.

The gradient keeps only the input. From two sums per group and channel, taken in one
pass, it gets the gradients of input, scale and shift in a second. PyTorch keeps three
arrays of that size.

## Patches

- The image stays where it is. A patch over the edge of the shifted grid is read around
  the edge, so nothing the size of the volume is copied.
- Two streams: the next patches go up and the last come down while the network runs.
- `batch="auto"` measures the first pass and fits the rest to the free memory less the
  headroom, up to 4. A pass that does not fit is split.
- In training, only the image is kept, and each patch runs again for its gradient, so a
  volume takes the memory of one pass.

## Limits

- The gradient through patches that run again can be taken once. `recompute=False,
  fuse=False` for a second derivative or forward mode.
- A network that uses `torch.utils.checkpoint` itself needs `recompute=True` or
  `fuse=False` in training.
- `BatchNorm` in training mode updates its averages twice where patches run again.
- On the CPU, norms in half precision are PyTorch's.
- `mr.Unrolled` takes the ISTA, FISTA and ADMM steps, not `mr.IRGNMBlock`.
- `mr.nmapg` runs in Python: each iteration is a network and a normal operator. It
  treats a stack as one problem, and has no forward mode.

## Weights

WCRR's (22 KB, MIT) are in the package, with the licence beside them. DRUNet's are not:
their page states neither a licence nor the training data. WCRR was trained on
Calgary-Campinas brain volumes scaled to values of order one: set `scale` for others.
