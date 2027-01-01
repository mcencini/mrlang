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
WCRR a few planes at a time, one normal operator per iteration in `nmapg`.

## Attention, and memory between steps

- PyTorch's `scaled_dot_product_attention` has a fused kernel only for dense queries, keys
  and values with an axis of heads. Inside `mr.Denoiser` those of any network are made so
  (mri2qmap `models/unet.py`: 123 to 42 ms a patch of 64^3 for an attention UNet, A40).
- After a call the denoiser gives its activations back to the card if they were more than
  64 MiB, wherever the images are: a solver's next step may need the memory.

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
- `batch`, `graphs` and `channels_last` are `"auto"`: the first passes over patches of a
  shape are timed, one change is tried at a time, and one that needs more memory is kept
  only if it is a tenth faster. A pass that does not fit the memory is split.
  More patches are tried again in a later call if the program was seen to take more than
  the first one knew of. A graph that is not kept between calls is charged three times
  its recording (A40, 8 patches of 32^3, 224 a call: recorded in 13 ms, a call 42 longer).
- In training, only the image is kept, and each patch runs again for its gradient, so a
  volume takes the memory of one pass.

## Measured

RTX 4060 laptop, PyTorch 2.14.1, bfloat16, medians. "UNet" is `mr.nets.UNet` with 32 to
256 channels; peaks are PyTorch's, above what was held before. Differences under about
10 % are within the variation between runs.

A group norm with scale, shift and SiLU, 64 channels of 64^3: 3.1 ms and 128 MiB in
PyTorch, 0.8 ms and 32 MiB fused; with its gradient 6.1 ms and 224 MiB against 1.9 ms and
64 MiB. A convolution there takes 3 to 4 ms.

What a CUDA graph changes, one pass:

| Network | Patches | From Python | From a graph | The graph holds |
|---|---|---|---|---|
| 2-D UNet | 1 x 64^2 | 12.0 ms | 1.1 ms | 26 MiB |
| 3-D UNet | 1 x 16^3 | 13.5 ms | 1.6 ms | 24 MiB |
| 3-D UNet | 1 x 32^3 | 11.1 ms | 3.3 ms | 46 MiB |
| 3-D UNet | 4 x 32^3 | 13.8 ms | 10.6 ms | 124 MiB |
| 3-D UNet | 1 x 64^3 | 22.0 ms | 21.8 ms | 228 MiB |
| DRUNet | 1 x 64^3 | 112 ms | 108 ms | 290 MiB |

About 11 ms of a pass of the UNet are Python launching some hundred kernels. A graph, or
more patches at once, hides them where the kernels themselves take less; elsewhere neither
does anything. The solver loops do not record: conjugate gradients gave wrong numbers from
a graph and ADMM an error, since they read values back while they run.

A volume of 192^3 from host memory, 3-D UNet, patches of 64^3:

| | Time | Peak |
|---|---|---|
| 1 patch per pass | 0.68 to 0.73 s | 186 MiB |
| 4 patches per pass | 0.67 to 0.69 s | 744 MiB |
| not fused, 1 per pass | 1.07 s | 214 MiB |
| DRUNet, 1 per pass | 3.1 to 3.5 s | 215 MiB |

Channels last, DRUNet is 15 % faster (109 to 93 ms a patch of 64^3) in 30 % less memory;
the UNet is 10 % slower.

Forward and backward through 128^3, 3-D UNet: 1.27 s in 473 MiB with patches run again,
0.78 s in 2693 MiB with everything recorded, and 0.95 s in 6627 MiB recorded and not fused.

WCRR's energy and gradient over 192^3 took 1.16 s and 2.8 GiB with PyTorch's convolutions,
in slabs as thick as free memory allowed. That was wrong, see below.

### Several patches together on a processor

There too a pass takes more than one patch where that is faster (`patches.h`; the clock is
`_Pace`'s). A deep level of a UNet is a few voxels wide, too little for all threads, and
PyTorch leaves oneDNN out for a single small image in float32. What a patch takes is read
from the network without running it (`_reading.py`), since a processor counts no peak; the
gradient takes no more patches than was best forward. Four threads of a Xeon with AMX,
`mr.nets.UNet(8)`, patches of 32:

| | one patch, s | MiB more | as chosen, s | MiB more |
|---|---|---|---|---|
| 64x64x128, float32, gradient | 6.6 | 180 | 5.2 to 5.8 (2 patches) | 307 to 332 |
| the same, bfloat16 | 2.4 | 111 | 2.0 (2) | 170 |
| 32x216x248, 2 iterations, bfloat16: network forward + backward | 1.9 + 7.5 | | 1.4 + 5.5 (4) | |

The peak of that last step goes from 5.6 to 11 images of 52 MiB above what was there,
about 290 MiB: the allowance of 256 MiB, which does not grow with the image.

### Low memory comes first

Free memory is a limit, not a target.

- **WCRR** keeps a few planes on the card, whatever the volume (`_Rolling` in `_wcrr.py`).
  A filter needs one plane above and one below, so each keeps the last two planes it was
  given until the next ones come. Nothing is computed twice, as slabs with an overlap
  would. For planes of 192^2, eight go through together. The answer does not depend on
  how many do. Training goes through it in the
  same way, see below.
  On the card this is 103 MiB for 192^3, whatever the depth. On the CPU its kernel (`runtime/potential.h`) takes 0.65 s for 96^3 and
  the process 321 MiB at most; with PyTorch's convolutions it was 1.9 s and 685 MiB
  (4 threads, AVX-512).
- **`"auto"`** in the denoiser weighs speed against memory. A choice that takes less memory
  is kept if it is at most 5 % slower; one that takes more must be 1.1 times as fast, and
  is not tried beyond 256 MiB, or a tenth of what the program holds on the card
  (`_room`). Alone, four patches of 64^3 per pass (744 MiB) are out. `batch=`,
  `graphs=` and `channels_last=` overrule it.
- **`nmapg`** keeps 10 arrays of the image's size, `b` not counted, and one more while
  the gradient of the energy is made.

### On an A40

Images at 81463b6, training at ab03889, single passes at 7199bd0. With 8 GiB as the limit all of
them take the same time (within 2 %, one within 6 %) and the same memory.

Peak above what was held, and all that PyTorch had taken from the card:

| 192^3 | Time | Peak | In all |
|---|---|---|---|
| WCRR, energy and gradient, from the host | 151 ms | 103 MiB | 176 MiB |
| the same as before, whole, PyTorch's convolutions | 316 ms | 3992 MiB | 5560 MiB |
| the same on the card | 109 ms | 157 MiB | 278 MiB |
| WCRR, 10 iterations of `nmapg` on the card | 2417 ms | 589 MiB | 704 MiB |
| UNet, as `"auto"` runs it (1 patch of 64^3 per pass), from the host | 248 ms | 181 MiB | 250 MiB |
| UNet, 4 patches per pass | 212 ms | 744 MiB | 842 MiB |
| UNet, not fused | 481 ms | 214 MiB | 340 MiB |
| UNet, patches of 32^3, `"auto"` | 234 ms | 180 MiB | 332 MiB |
| UNet, patches of 32^3, no graphs | 308 ms | 170 MiB | 246 MiB |
| UNet, patches of 16^3, `"auto"` | 290 ms | 3 MiB | 112 MiB |
| UNet, patches of 16^3, no graphs | 1022 ms | 43 MiB | 84 MiB |
| DRUNet, 1 per pass | 620 ms | 151 MiB | 448 MiB |
| 2-D UNet, one 256^2 image, `"auto"` | 4.6 ms | 3 MiB | 92 MiB |
| 2-D UNet, one 256^2 image, no graphs | 9.3 ms | 36 MiB | 68 MiB |

What a graph holds is in the last column, not in the peak.

| Forward and backward, 128^3, UNet | Time | Peak |
|---|---|---|
| fused, patches run again | 336 ms | 480 MiB |
| fused, recorded | 227 ms | 2706 MiB |
| not fused, patches run again | 490 ms | 966 MiB |
| not fused, recorded | 319 ms | 6624 MiB |

One pass, from Python and from a graph: UNet 32^3 6.8 and 1.7 ms, 64^3 9.1 and 7.6 ms;
2-D UNet 256^2 6.6 and 2.0 ms; DRUNet 64^3 28.5 and 28.1 ms. A graph takes about 20 MiB
more than the pass. For small patches fusing costs time in Python (6.8 against 4.6 ms for
32^3), which a graph hides.

### Training through WCRR

Only the image is kept for the derivatives, as in `CheckpointFunction` of
mri2qmap-bartorch (`models/nn.py`), but the volume is not made again as it does. WCRR's
gradient is `W^T phi(W x)`, `W` the filters. For a cotangent `g` its derivatives, of the
image, `beta`, the scales and the filters, are those of the number

    sum over voxels of  phi(W x) * (W g)

which is a sum over parts of the volume. A part needs three planes above and below, of
`x` and `g` (`_Pull` in `_wcrr.py`). The derivatives match float64 to 5e-5 or better.
Where a potential turns flat its second derivative jumps, so the last digit of a voxel
may count there; the tests avoid such images.

A step on the A40 at 6c44a4f, 192^3 (peak, and all PyTorch held). "All at once" is
PyTorch's own derivatives; with 8 GiB as the limit none of those fit, and by planes takes
the same time and memory.

| Image | Gradients of | By planes | All at once |
|---|---|---|---|
| on the host | image | 425 ms, 97 MiB (170) | 608 ms, 8910 MiB (10058) |
| on the host | weights | 646 ms, 134 MiB (210) | 770 ms, 12744 MiB (14386) |
| on the host | both | 675 ms, 141 MiB (210) | 828 ms, 12744 MiB (14386) |
| on the card | image | 315 ms, 202 MiB (576) | 509 ms, 8910 MiB (10220) |
| on the card | weights | 564 ms, 189 MiB (522) | 708 ms, 12744 MiB (14494) |
| on the card | both | 575 ms, 250 MiB (576) | 734 ms, 12744 MiB (14548) |

Two kernels in `runtime/potential.h` made the difference, `weights3` for the gradients of
the weights and `bend` for the step between the filters. With PyTorch's operations in
their place, both from the host took 1104 ms and 247 MiB.

On the CPU, 96^3, 4 threads: 2.4 s and 0.42 GB for the process at most; all at once with
PyTorch's own derivatives 4.9 s and 2.0 GB. A second derivative or forward mode still
takes the whole volume at once.

## Limits

- The gradient through patches that run again can be taken once. `recompute=False,
  fuse=False` for a second derivative or forward mode.
- A network that uses `torch.utils.checkpoint` itself needs `recompute=True` or
  `fuse=False` in training.
- `BatchNorm` in training mode updates its averages twice where patches run again.
- On the CPU, norms in half precision are PyTorch's.
- `mr.Unrolled` takes the ISTA, FISTA and ADMM steps, not `mr.IRGNMBlock`.
- `mr.nmapg` and the proximal step of an energy have their loops in C++
  (`runtime/smooth.h`), and the network is called back. An iteration was 12 % vector
  operations (96^3, 8 coils, 4 cores), so this saves up to a tenth. `mr.nmapg`
  treats a stack as one problem, and has no forward mode.

- Do not write into slices in anything that is recorded for a gradient; use `_Assembled`
  or `torch.cat`. In PyTorch 2.14.1 the gradient of such a write adds to a table of the
  engine without a lock, while the thread of another device may be reading it. With the
  image on the card and `sigma` on the CPU the gradient stopped now and then with
  `RuntimeError: unordered_map::at`: 2 of 1200 tests on the A40, and 0 of 3600 since the
  patches are assembled in one step. PyTorch alone fails too (`bench/autograd_map_at.py`):
  18 of 300 with slices, 0 of 300 with `cat`. The first of those 18 said that `level` was
  not used in the graph, which is the other lookup in the same table (`engine.cpp`); it
  is not known whether any of the rest said `unordered_map::at`.

## Weights

WCRR's (22 KB, MIT) are in the package, with the licence beside them. DRUNet's are not:
their page states neither a licence nor the training data. WCRR was trained on
Calgary-Campinas brain volumes scaled to values of order one: set `scale` for others.

### Native operand and lifetime checks (#173, #287)

Group statistics, reductions and attention scores use FP32 storage even
when the ambient tensor default is half or double. Shared scale and shift
are expanded to every batch row before the raw call. The potential kernel
requires FP32 parameters. Its CUDA wrapper checks tap and bank bounds,
grid arithmetic and the permutation used for concurrent gradient writes.
These checks assume the native caller provides valid buffers of the
declared lengths. Host tap tables are read synchronously or copied before
return. Device storage is recorded on the consuming stream before raw
launches. The caller must order the producer before the consumer.

Run on the card with the matching networks library, LLVM 18 and optimizer:

```bash
python -m pytest -q -rs src/tests/test_denoiser.py -k 'norm or network_raw or neighbourhood_attention or native_storage or half_filters'
python -m pytest -q -rs src/tests/test_stencil_filters.py src/tests/test_pretrained_nets.py -k 'the_kernel_of_a_card or test_wcrr or test_convolution'
```

The learned stencil test builds CPU and CUDA together, then disables JIT.
Compare the energy, slope, smooth prior and the image, scale and parameter
pullbacks against PyTorch. Require relative error at most 1e-4 with 2e-6
absolute allowance for values and 2e-5 for pullbacks. The two-stream norm
case requires 2e-5 relative and absolute even under allocator reuse.
Host emulation cannot exercise allocator retirement or driver ordering.
Retain existing implementations pending whole-network time and peak
comparisons under the same budgets.
