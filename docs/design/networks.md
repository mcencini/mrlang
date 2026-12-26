# Networks written in mrlang

A reconstruction network made of mrlang's parts (encoding, solver steps, denoiser)
is an ordinary `torch.nn.Module`, and what runs inside it are compiled kernels. This
note says what that means today, and what is missing. Code: `_unrolled.py`,
`_blocks.py`, `_denoiser.py`, `_networks.py`, `_batch.py`; tests: `test_modules.py`.

## An example

```python
class MoDL(nn.Module):
    def __init__(self, net):
        super().__init__()
        prior = mr.priors.ImplicitPrior(mr.Denoiser(net, patch=64), sigma=0.05)
        self.steps = mr.Unrolled(mr.ADMMBlock(prior, cg_iters=5), 8, checkpoint=True)

    def forward(self, A, y):
        return self.steps(A.N, A.H(y))


class Scans(Dataset):
    def __getitem__(self, i):
        maps, traj, y, truth = ...
        return mr.Sense(maps, traj=traj), y, truth


for A, y, truth in DataLoader(Scans(), batch_size=4, num_workers=2):
    loss = (model(A.to("cuda"), y.to("cuda")) - truth.to("cuda")).abs().square().mean()
```

`net` is any PyTorch network, with the weights it already has. Every scan has its own
coil maps and trajectory, so a batch of them cannot be one tensor: PyTorch's
`DataLoader` makes an `mr.Batch` of their operators, and `forward` stays the same.
Scans run one after another, so working memory is that of one, and each has the step
lengths of its own conjugate gradients. (`mr.block_diag` would share them between
patients.) While training, what is recorded for the gradient still grows with the batch.

`print(model.steps.plan(A.N, A.H(y)))` says what will run: the steps of an iteration, the
network's patches and passes, and the kernels of the normal operator.

## What works with it

Tested: `parameters`, `state_dict`, `torch.save`, `copy.deepcopy`, pickling (operators
too, so data loader workers may build them), `.to` of operators, `functional_call`,
`AveragedModel`, autocast and half-precision weights, `DistributedDataParallel`,
Lightning's `Trainer`, TorchIO's `SubjectsLoader` (its operators are a list, for
`mr.Batch`), `torch.compile` (see "Inside `torch.compile`"), `torch.func` on operators.

Not possible:

- `torch.func.grad` through a solver block (`loss.backward()` and
  `torch.autograd.grad` work).
- Second derivatives through the fused norm; it is differentiable once.
- A solver that gets an `mr.Batch` directly: `mr.cg` and the blocks take one scan,
  `mr.Unrolled` loops over them.
- Double precision where no kernel was built for it.

## What is fused

| Part | One kernel or loop | Between parts |
|---|---|---|
| `A.N` | coils, transforms, weights, subspace: one kernel, or a few with little memory | reads and writes the solver's own vectors |
| CG in a block | a loop in C++, or on the card | next: its update inside the kernel's ends (`fused-ends.md`) |
| proximal and dual update | PyTorch operations in `ADMMBlock`, C++ in `mr.admm` | next: blocks in C++ |
| denoiser | the bias before a norm, the norm, its scale and shift, and SiLU in one kernel; a grid doubled and convolved in one convolution; attention in PyTorch's fused form | patches overlap their copies |
| convolutions | PyTorch's (cuDNN, oneDNN) | |

With a signal model (Bloch), the steps are Gauss-Newton ones, `mr.IRGNMBlock`, through
`F = A @ train.operator(...)`, with a denoiser between them:

```python
def forward(self, F, y, x):
    state = self.step.start(F, y, x, x)          # self.step: mr.IRGNMBlock
    for _ in range(3):
        state = self.step(state)                 # simulate, linearise, solve by CG
        state = replace(state, xref=state.x + self.net(state.x))
    return state.xref
```

The simulation and its derivative are compiled, and the derivative, one small matrix per
voxel, is part of the encoding's kernel. `mr.Unrolled` has no such steps yet, so the loop
is written out. It is trained this way in `test_modules.py`.

## Inside a backbone

What could a compiled kernel do in a denoiser's convolutions, beyond the norms? The
answer differs between a card and a processor.

### Where the time goes

Counted for one patch of 64^3: the arithmetic of the convolutions, and which operations
move data between memory and the processor (share of all bytes read and written).

| | convolutions, 10^9 products | convolution | attention | norm | SiLU or ReLU | sums | concatenation |
|---|---|---|---|---|---|---|---|
| mri2qmap's teacher | 975 | 24 % | 27 % | 13 % | 13 % | 11 % | 6 % |
| `mr.nets.UNet` | 95 | 30 % | | 19 % | 19 % | 16 % | 6 % |
| `mr.nets.DRUNet` | 862 | 48 % | | | 19 % | 29 % | |

These are PyTorch's operations one by one; the fused norm already takes the norm, its
scale and shift and the SiLU in three passes over the data.

### On a card

Measured on the A40: a patch takes 37 ms through the teacher and 23 ms through DRUNet,
so 53 and 75 x 10^12 operations a second. An A40 does 37 x 10^12 in ordinary code; its
data sheet gives 150 x 10^12 for the tensor cores, which only NVIDIA's libraries use, and
large matrix products reach 108 (next section). So a convolution of our own, written or
generated, cannot be faster than half the speed DRUNet has now, whatever it is fused with. The exception is a layer with few channels, which waits for memory and
not for arithmetic: there our own kernels won (WCRR, twice as fast as PyTorch).

What is left is what lies between the convolutions. For a residual block (convolution,
ReLU, convolution, sum) in bfloat16, with convolutions as fast as in DRUNet and memory
at 600 GB/s:

| channels | two convolutions | ReLU and sum | at most saved by fusing both |
|---|---|---|---|
| 32 | 46 ps per voxel and channel | 17 ps | 21 % |
| 64 | 92 | 17 | 12 % |
| 128 | 184 | 17 | 7 % |
| 256 | 369 | 17 | 3 % |

Half of DRUNet's arithmetic is at 64 channels and a quarter at 128, so at most about 9 %
of its time. The way to it is `torch.cudnn_convolution_relu` and
`torch.cudnn_convolution_add_relu`, NVIDIA's own fused calls, not a kernel of ours.

Measured since, one convolution of 64^3 voxels with the channels last, on the A40
(`bench_backbone.py cuda one`), in ms:

| channels | bfloat16: alone | then ReLU | with ReLU | float32: alone | then ReLU | with ReLU |
|---|---|---|---|---|---|---|
| 32 | 0.26 | 0.33 | 0.28 | 0.50 | 0.62 | 0.51 |
| 64 | 0.58 | 0.71 | 0.61 | 1.46 | 1.70 | 1.91 |
| 128 | 2.02 | 2.24 | 1.99 | 4.06 | 4.71 | 8.58 |
| 256 | 7.49 | 7.96 | 7.50 | 14.65 | 16.68 | 36.30 |
| 512 (32^3) | 0.60 | 0.61 | 0.66 | 1.28 | 1.31 | 2.18 |

In bfloat16 the ReLU comes for free, which is 6 to 15 % of that pair, and DRUNet has one
such pair in every two convolutions: 3 to 7 % of its time. In float32 the fused call
is up to twice as slow. That is too little for a special case, so it is not used.

- Winograd's shortcut needs a third of the products for 3^3 filters but moves eight values
  per voxel in and out of memory twice. It was measured since: see the next section.
- A residual sum before a norm cannot be left out: the next sum reads it again. The norm
  could make it on its way, which saves one of about seven passes, 2 to 3 % of the traffic.
- Planes instead of whole volumes save memory, as in WCRR, but in a deep UNet or DRUNet
  every level needs neighbours of the one before; patches do the same for less.

#### DRUNet's convolutions against the card's limit

`bench/convolutions.py` on the A40: every convolution of DRUNet for eight patches of 32^3,
bfloat16, channels last, by itself in cuDNN, in 10^12 operations a second. Products of
matrices of 8192^2 reach 108, which is taken as the most the tensor cores do (the card is
at its 300 W then).

| channels, grid | share of the arithmetic | forward | gradient of the input | of the weights |
|---|---|---|---|---|
| 64, 32^3 | 55 % | 107 | 97 | 73 |
| 128, 16^3 | 27 % | 97 | 97 | 94 |
| 256, 8^3 | 14 % | 86 | 76 | 76 |
| 512, 4^3 | 3 % | 96 | 66 | 79 |
| all layers | | 94 | 87 | 75 |
| all layers, 16 patches | | 101 | 93 | 78 |

A training step at 256^3 in 8 GB (75 s) holds 5.2 x 10^15 operations: at least 48 s at 108 x
10^12. Its convolutions take 57 s, **1.2 times the least**. That is a limit, not a gap:

- float16 is no faster than bfloat16, channels first is a quarter to a third slower, and
  cuDNN's search for a better algorithm finds none.
- Winograd's matrix products alone, without its transforms, take twice the time of cuDNN's whole
  forward convolution at 64 channels (1.15 and 0.54 ms). At 128 and 256 channels they take 0.8 and
  0.5 of it, which leaves the transforms 0.05 and 0.08 ms for two trips over the memory each.
- The other 18 s of the step: 12 s in the network around the convolutions (sums of residual
  blocks, ReLU and its gradient, copies of weights), 4 s in encodings, solves and patches, 2 s idle.

### On a processor: measured

On 4 cores of a Xeon with matrix units (Intel's AMX, since 2023), a residual block of 64
channels and 48^3 voxels:

| | ms |
|---|---|
| one convolution, float32 | 44 |
| the same in bfloat16 | 14 |
| the same with the channels of a voxel side by side | 4.3 |
| ReLU, and sum, in bfloat16 | 0.7 and 0.5 |
| block in bfloat16, operations one by one | 10.4 |
| block with convolution and ReLU in one call of oneDNN | 9.6 |

Element type and layout matter ten times, fusion 4 to 10 % (`src/tests/bench_backbone.py`). In float32 fusing changes
nothing, and working by planes of 8 was slower (97 against 86 ms). So `mr.Denoiser` now
uses bfloat16 and channels last on processors that have matrix units, and casts the
weights once per call. Without them bfloat16 can be many times slower than float32, so
there the default stays float32. A volume of 64^3 in patches of 32^3, in ms:

| | float32 | bfloat16 | and channels last |
|---|---|---|---|
| `mr.nets.UNet` | 592 | 210 | 134 |
| `mr.nets.DRUNet` | 3463 | 2235 | 817 |

With memory (the process's peak above what it held before, from the first call):

| 64^3 in patches of 32^3 | float32 | bfloat16, channels last |
|---|---|---|
| UNet, applied | 598 ms, 68 MiB | 145 ms, 60 MiB |
| UNet, gradient of one patch | 253 ms, 160 MiB | 67 ms, 140 MiB |
| DRUNet, applied | 3216 ms, 89 MiB | 683 ms, 386 MiB |
| DRUNet, gradient of one patch | 1357 ms, 556 MiB | 482 ms, 618 MiB |

DRUNet's 0.3 GB more are its weights, cast once per call; cast in every pass it takes
1493 ms and 70 MiB. `mr.Denoiser` casts once only where the cast weights take at most
256 MiB.

These float32 times are from before the following change, which helps every processor.
PyTorch leaves oneDNN out for a single 3-D image in float32 whose first axes multiply to
20480 or less: small patches, and the deep levels of a UNet. Applied to an image,
`mr.Denoiser` now calls oneDNN there (`_left_slow` in `_networks.py`), 2 to 10 times as
fast for up to 64 channels. For 64^3, together with the fused norm:

| | patches | without | with |
|---|---|---|---|
| UNet | 32^3 | 567 ms | 418 ms |
| UNet, limited to AVX2 | 32^3 | 820 | 643 |
| UNet | 64^3 | 465 | 436 |

While a gradient is recorded the convolutions stay PyTorch's, as its derivative of
oneDNN's takes the slow way again.

What bfloat16 costs, with trained weights. DRUNet with its published 3-D complex weights,
on a phantom of 96^3 with noise added, error against the clean image:

| noise | noisy | float32 | bfloat16 |
|---|---|---|---|
| 0.02 | 0.0478 | 0.03233 | 0.03245 |
| 0.05 | 0.1195 | 0.04947 | 0.04963 |
| 0.1 | 0.2390 | 0.06493 | 0.06500 |
| 0.2 | 0.4780 | 0.08673 | 0.08677 |

The gradient of a loss through it differs by 1.4 % for the weights (5.5 % in the worst
layer) and 2.9 % for the image. A small UNet trained 400 steps from the same start ends
at an error of 0.156, 0.181 and 0.384 in float32 and 0.157, 0.183 and 0.369 in bfloat16
(three starts, noisy image 0.247; the third start does not train well in either).

The fused norm takes bfloat16 and channels last on the processor too, with its gradient:
1.4 ms against PyTorch's 2.2 for 64 channels of 48^3. In patches of 32^3 its call from
Python costs as much as it saves; in larger ones it gains about 6 %.

## A network as one step of a whole iteration

For a plan of a whole iteration (encoding, solver, proximal step) a prior says how far
it looks along every axis of the image, and can take the axes in another order:

| | `reach(shape)` | `moved(order)` |
|---|---|---|
| `Denoiser` | images of a stack 0; channels, frames: the whole axis; space: the patch less one voxel, the whole axis where patches wrap around or without patches; everywhere with `scale="peak"` or `"whiten"`, unless those numbers are known (`scaled=True`) | patches are copied through a view of the image, so the network sees what it saw |
| `WCRR` (its gradient) | 6 voxels in space (two times three filters of 3) | the filters are turned, the parameters shared |

The proximal step of `SmoothPrior` is a minimization of its own and looks everywhere;
its gradient, which `mr.nmapg` uses, does not.

`python src/tests/bench_iteration.py cpu n=128 coils=6` (4 cores with AMX, 3-D radial,
rank 4, images of 64 MiB; one process a line; the memory is the process's, of which
815 MiB are the Toeplitz function, maps, data and what is loaded). `lend=1` returns to
the system what the solver does not need while the network runs.

| | encoding and solver, s | peak, MiB | network, s | peak, MiB | highest |
|---|---|---|---|---|---|
| ADMM (10 CG steps), UNet | 14.9 | 1260 | 1.97 | 1389 | 1389 |
| the same, `lend=1` | 13.4 | 1260 | 1.89 | 1262 | 1262 |
| FISTA, UNet | 1.27 | 1070 | 1.59 | 1198 | 1198 |
| the same, `lend=1` (*) | 1.28 | 1068 | 1.41 | 1134 | 1134 |
| ADMM, DRUNet | 14.0 | 1631 | 38.9 | 1942 | 1942 |
| FISTA, WCRR's proximal step, before | 1.40 | 1028 | 75.9 | 1774 | 1774 |
| the same, now (lends the gradient) | 1.32 | 1019 | 3.52 | 1133 | 1133 |
| ADMM, the same | 13.0 | 1213 | 21.3 | 1326 | 1326 |

(*) with FISTA's loop reading the gradient's address again after the proximal step; as
it is, lending makes it crash.

- The UNet needs 137 MiB beside its input and output. ADMM leaves two images (128 MiB)
  idle meanwhile, FISTA one, the gradient. With them the network adds almost nothing
  to ADMM's peak. ADMM lends them today only where the card is short of memory.
- The other way round, the network holds its weights while the encoding runs: 370 MiB
  for DRUNet, in single precision. On a card short of memory they wait in host memory.
- The time is the encoding's with a UNet and ADMM, and the network's otherwise.
- WCRR in `fista` or `admm` pays for an inner minimization, next section. `mr.nmapg`
  takes one gradient a step of its own.

On an A40 at the size of the Deli-CS experiment (256^3, rank 4, 6 coils), one iteration;
the peaks are of the whole card:

| | encoding and solver, s | peak, MiB | network, s | peak, MiB |
|---|---|---|---|---|
| ADMM (10 CG steps), UNet | 2.22 | 8596 | 0.47 | 7974 |
| the same, `lend=1` | 2.22 | 8596 | 0.54 | 7772 |
| FISTA, UNet | 0.22 | 7060 | 0.47 | 6950 |
| ADMM, DRUNet | 2.22 | 8815 | 5.79 | 7904 |
| FISTA, WCRR's proximal step | 0.24 | 6992 | 2.30 | 8234 |
| ADMM, the same | 2.24 | 8530 | 2.30 | 9527 |

The whole reconstruction with mri2qmap's teacher network (`bench_plug_and_play.py`,
3 patches a pass), in s, with the card's highest use:

| | samples | Toeplitz function | CG | denoiser | all | MiB |
|---|---|---|---|---|---|---|
| whole card | 0.78 | 4.45 | 10.2 | 58.9 | 76.3 | 8250 |
| 8 GB | 0.84 | 6.71 | 18.2 | 58.9 | 86.7 | 5424 |
| 8 GB, coil maps as kernels of 24 | 0.83 | 6.72 | 18.5 | 59.1 | 87.1 | 4432 |
| iGROG's samples, whole card | 0.42 | 3.55 | 5.5 | 59.2 | 70.6 | 5114 |

### WCRR's proximal step

It was `nmapg` on `g(z) + |z - v|^2 / (2 step)`: at a small weight 2 gradients with
their energies and 3 energies, for which gradients were made too and thrown away. Now:

- The filters run along lines with one channel after the other, a full register at any
  number of channels, and prefetch: 7.9 to 3.5 ms for four planes of 128^2 through all
  six (AVX-512), 17.3 to 8.8 (AVX2), 33.9 to 23.0 (SSE). Energy and gradient of a 128^3
  volume: 1.54 to 0.55 s; the energy alone 0.23.
- Where the network knows bounds of its curvature (`WCRR.curvature`) and the sum is
  convex, steps along the gradient replace the line search (`_smooth._descend`): no
  energies, 4.6 arrays in place of 8.6. It ends when the gradient proves the error to
  be below 1e-4, or as `nmapg` does, after five short steps.

Gradients of the new, gradients + energies of the old, and errors (40^3, step 1; the
new one was counted with the first of its two endings only):

| sigma, weight | old | error | new | error |
|---|---|---|---|---|
| 0.05, 0.001 | 2 + 3 | 2e-7 | 2 | below 1e-6 |
| 0.05, 0.01 | 2 + 3 | 3e-6 | 2 | 2e-5 |
| 0.05, 0.05 | 4 + 5 | 3e-5 | 4 | 5e-5 |
| 0.02, 0.05 | 16 + 22 | 3e-4 | 12 | 7e-5 |
| 0.05, 0.2 | 10 + 11 | 1e-4 | 16 | 7e-5 |

Tried in ADMM (32^3, 20 iterations) and left out:

- A start from the gradient of the previous iteration: 21 gradients in place of 38 at
  weight 0.001, 37 for 48 at 0.01, 194 for 228 at 0.05, for one more array.
- One gradient step in place of the minimization: 19 gradients. The image is as far
  from the converged one after 20 iterations at weights up to 0.01 (9.7e-2); at 0.2 it
  is 7.3e-2 away in place of 4.6e-2, and plain steps end at another image.

For its gradient a proximal step keeps its result alone, on a card in host memory, and
takes the gradient of the energy there once more in the backward pass. Before, it kept
the residual of its equation with all that went into it: in a training step of six
iterations (48^3, rank 4, CPU) 25 images are held now where 38 were, in the same time.

The linear solve of that gradient asks for the energy's second derivative at the result,
times an image, three times or more. PyTorch tells a function what its inputs need in
general, not what is asked for, so each time the gradients of all weights were made too.
Now none are (`images_only`), both images go through the filters side by side with no
plane filtered twice (`_wcrr._Bent`), and what is between the filters and their adjoints
is a pass of its own (`turn_on` in runtime/potential.h). One such product for 4 x 48^3
takes 217 ms where a gradient of the energy takes 130 (four cores, AVX-512); the three
solves of a training step 2.0 s in place of 5.3, its whole backward pass 5.0 in place of
8.1. In a deep equilibrium network these solves also stop at the digits that the term of
the gradient's sum needs (`_tape.within`), as the image's do: 919 products in place of
1777 for 60 steps at 16 x 24 x 20, 13.3 s in place of 29.6, gradients 0.3 % apart at a
`backward_tol` of 1e-3.

Of what a card holds in that backward pass, two to three images are gone (512 MiB each
at 256^3, rank 4):

- `WCRR.bending` gives the second derivative times an image as a function of its own.
  PyTorch's way needed the gradient of the energy first, with the graph around it. The
  result of the proximal step stays on the host: a few planes of it cross at a time.
- What the weights, the noise level, the prior's weight and `rho` get follows from one
  number, the inner product of the energy's gradient and the solution `u` of the linear
  system. `WCRR.along` adds it up plane by plane and has it as a scalar to be
  differentiated; the gradient is never there as an image.
- `u` itself, which a step of conjugate gradients only adds to, waits on the host where
  the card is short of memory (`_stream.apart`, as in the solvers).

In ADMM the step starts from the image `x` of that iteration, not from `v = x + u`: the
two come together, so ever fewer gradients are needed, and `x` is there anyway
(`_native.starting`). 16 x 24 x 20, weight 0.05: 60 iterations take 267 gradients in place
of 510, 4 iterations 21 in place of 22, both as far from an exact solution as before
(2.3e-4 and 2.6e-4). Where the sum is not convex `nmapg` still starts from `v`: it ends
when its steps are short, and from nearby that was too early (6.5e-3 off for 2.1e-3).

The weights' gradient went through the filters part by part, each part with the planes that
the filters reach on both sides: at 256^2 and four planes a part twice the work, at
432x496 and two planes three times. Now what entered a filter waits a few planes until its
derivative comes back (`_wcrr._Pull`), and no plane is filtered twice. The numbers are the
same to 1e-5. On the CPU, 2 x 64 x 192^2, eight planes a part, it is within 10 % of
before: 2.7 of 6.8 s are the filters, 1.9 the weights' sums, 1.3 the potential.  The
potential was computed a channel at a time, since a compiler does not reorder a sum of
floats unasked; 16 at once (`MRLANG_CHANNELS` in runtime/potential.h) it takes 0.2 s: the
weights' gradient 6.1 to 5.0 s, energy and gradient of the same images 1.6 to 1.25.

A40, 32x432x496, rank 4, a training step: 22.2 to 19.6 s.  The first version held 48 images
there in place of 7: what waits referred to the filters that hold it, a cycle that keeps
every array until Python looks for one (`test_a_gradient_of_wcrr_leaves_nothing_behind`).
Planes of all four orientations waited side by side, 2.9 GB in the weights' gradient there
(98a9dd54).  Now one orientation goes through the volume after another.  Counted on the
CPU, with as many planes together as a card takes: 2270 to 750 MiB with planes of 432x496,
1343 to 321 with 192x192, in about the same time.  On the A40 (e304bf58,
two runs alike): 19.6 s and 3754 MiB in all, before 19.6 s and 5182.  256^3 with 8 GB is
as before, 37.1 s and 6808 MiB, in six of seven runs; one had an image less, unexplained.

The kernels of a card were a quarter as fast as the arithmetic they do.  What they waited
for was the memory: a thread went along x, so the 32 threads that run in step read lines
of voxels far apart.  Now they stand side by side along x and read whole cache lines, each
makes a few rows of voxels from the same neighbours, and the filters are in the card's
constant memory (`k_filter3` in runtime/cuda/potential.cuh).  Constant memory alone gained
2 %, and storing the channels in another order nothing.  The gradient of the weights takes
eight voxels at a time.  A40, 16 planes of 256^2, one orientation: all six filters 2.8 to
1.7 ms, the weights' gradients 2.8 to 1.2.

The linear solve in the gradient filtered its image, the same one, in every step.  Of it the
second derivative needs only whether each of the potential's two parts is still curved: 32
bits for the 16 channels of a voxel.  The first step notes them (`_Curved` in `_wcrr.py`),
for as many of the four orientations as fit half of what is to spare beside the whole
headroom, 256 MiB each at 256^3 with 4 coefficients.  All four in 8 GB took 1.3 s less than
the two that fit there now, but the peak of the step was 300 MiB higher.

More planes a pass have less to do at their ends.  A40, 256^3 and 32x464x464, one image,
everything noted, ms / MiB beside what was there:

| planes | gradient | curvature times an image | gradient of the weights |
|---|---|---|---|
| 256^2: 4 | 209 / 143 | 209 / 156 | 667 / 304 |
| 10 | 162 / 185 | 163 / 205 | 581 / 397 |
| 16 | 141 / 235 | 144 / 260 | 525 / 685 |
| 32 | 123 / 361 | 128 / 402 | 495 / 1198 |
| 464^2: 2 | 105 / 414 | 103 / 462 | 292 / 739 |
| 4 | 88 / 463 | 84 / 516 | 262 / 947 |
| 8 | 78 / 560 | 74 / 625 | 251 / 1367 |

So a card takes as many as fit the 256 MiB that need no asking (`planes` in
runtime/common/patches.h), 23 for a gradient at 256^2, and never fewer than 4 unless its
budget asks for that.

A training step on the A40 (rank 4, 4 iterations, s / our peak in MiB):

| | before | 9982d891 |
|---|---|---|
| 256^3 with 8 GB | 36.7 / 6820 | 25.4 / 6820, 25.5 / 6609 at 73bf2386 |
| 256^3, whole card | | 23.1 / 7384 |
| 32x432x496, whole card | 19.6 / 3754 | 11.8 / 4479 |
| 32x432x496 with 8 GB | | 11.8 / 4483 |

At 256^3 in 8 GB 9.8 s of the 25.4 are the linear solves, 8.0 the gradient of the weights,
2.6 the minimizations and 4.7 the solves with the encoding.

Around a network ADMM held three images that nobody read (`bench_whole.py held=1` names
the lines that hold a card's peak):

- the residual of the last iteration: it has no gradient, and the tensor detached for that
  did not count as one whose memory is free (`Native.resume` in `_tape.py`);
- in the first iteration a copy of what the network is given, since a proximal step may
  write there. `Prior._only_reads` says that it does not: `SmoothPrior`, and a `Denoiser`
  that is being trained;
- the same copy in loops without a gradient, so in every iteration of deep equilibrium
  forward (`Compiled::original` in runtime/common/list.h).

A40, 256^3 with 8 GB, our peak in MiB, times unchanged: U-Net unrolled 6220 to 5710
(9.2 s), WCRR unrolled 6820 to 6609, WCRR in deep equilibrium 6906 to 6661 (21.5 s).
DRUNet's peak (6655) is inside its gradient.

PyTorch keeps freed memory in blocks that the next array may not fit. With
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the environment, set before Python
starts, they grow instead. The same steps then peak at 6362 MiB (WCRR, 25.6 s) and 5537
(U-Net, 9.3 s), and at 6657 for DRUNet, where nothing is gained (one run each, e427b883).
mrlang does not set it: it is one for the whole program, whatever else runs in it.

With the eleventh round (12a0943d), alone on the card and without that setting, 256^3 with
8 GB: U-Net 8.8 s / 5070 MiB, WCRR 25.5 s / 6479, DRUNet 75.1 s / 6011 (what CUDA itself
holds, 318, what is there before the step and its peak). At least 20 % stays free in all
three.

WCRR's linear solves were 9.7 s of its 25.5. They take few steps, 3 to 4, since the matrix
is a multiple of the identity to within 7 % at this weight; a circulant preconditioner
takes one more. So the products count. The energy takes each coefficient by itself, and
now the systems are solved one after another (`_smooth._inverses`), to the same tolerance
for all together: a quarter of the arrays, and the notes of where the potential is curved
fit for all four orientations. A40 (fa75dfa9), 256^3 with 8 GB: solves 9.7 to 7.7 s, a step
25.5 to 23.6 s, our peak 6479 to 5609 MiB, as fast as on the whole card (23.7 s). In deep
equilibrium 21.3 to 20.1 s, 6481 to 5752 MiB. 32x432x496: 11.8 s as before, 3183 MiB on the
whole card.

The gradient of its weights then took 7 planes a pass at 256^2, as many as fit 256 MiB. It
may have 512 now, which its peak leaves room for: 16 planes at 256^2, and still 4 at
432x496, where more only cost memory. A40, 256^3 with 8 GB, by planes:

| planes | weights' gradient, s | its peak, MiB | a step, s | peak of the step |
|---|---|---|---|---|
| 7 | 8.1 | 2061 | 23.6 | 3198 |
| 12 | 7.2 | 2275 | 22.7 | 3198 |
| 16 | 6.8 | 2618 | 22.5 | 3198 |
| 24 | 6.8 | 2730 | 22.4 | 3198 |
| 32 | 6.4 | 4033 | 22.0 | 4033 |

A fourth image is gone from the forward pass: the minimizer in C++ adds the energy's gradient
to an array of its own, and the planes now go straight there (`SmoothPrior._climb`).

## Training an unrolled network in a given memory

`mr.Unrolled(block, 8, memory="8G")` lets a training step take that much, beside what
is held before it. Without `memory=` it takes as little as it can. The gradient is the
same.

Take ADMM with 8 iterations and a UNet on patches of 32^3. For the gradient, PyTorch
keeps every result of every iteration, some 400 images' worth in each. Of these:

| what | how it is made again | cost |
|---|---|---|
| the steps of the linear solve | not needed: its gradient is one more solve (`docs/design/solvers.md`) | nothing kept |
| the results inside the network | the patch runs again from the image it was given | a quarter to a third of a step |
| the image between two iterations | not made again | one image an iteration |

What is decided for the whole network, before it runs:

- **How many patches stay recorded.** All patches of all iterations cost the same time
  to run again and the same memory to keep, so only their number matters. The last ones
  stay: the gradient begins with them and gives their memory back, and what runs again
  later finds it free (`_keeping.py`).
- **What a recorded patch keeps.** The result of a norm and its activation is made again
  from the norm's input, which is kept anyway, and so are the weights in half precision
  (`_networks.lean`). A patch of the UNet keeps 46 MiB in place of 77, in bfloat16 23 in
  place of 55, with the same gradient to the last bit.
- **What is not run.** The priors' step after ADMM's last solve does not change the
  image (`ProximalBlock.finish`). One of 8 runs of the network goes. Weights that only
  the last iteration has get no gradient, as before.

- **One sum of the weights' gradients.** A 3-D DRUNet has 368 MiB of weights. PyTorch would hold their gradients three
  times: those of a patch until its backward pass is over, the sum over the patches, and
  the sum over the iterations. Each is added to the sum as soon as it is there
  (`_denoiser._adding`), and the sum goes on from an iteration to the one before it
  (`_Patched.backward`).

The numbers for the plan come from the network itself. `_reading.py` runs a patch on
PyTorch's fake tensors, which have sizes and no values, and reads its arithmetic, what
it keeps and its peak: 0.2 to 1.3 s once, with nothing allocated. A UNet patch of 32^3
is 24 GFLOP, a DRUNet patch 213 GFLOP and 190 MiB (95 in bfloat16). A network whose
control flow looks at values, or that `torch.compile` has compiled, is measured on its
first patch. Nothing here needs a compiler on the user's machine.

Networks with random layers (dropout) run again with the same numbers and are never
kept. `checkpoint=True` and `detach=True` leave `memory=` out.

`python src/tests/bench_unrolled.py cpu how=... n=...`: one training step (forward,
backward), 4 coils, random Cartesian samples, 10 CG steps, 4 cores with AMX. The
memory is what the step adds. "By hand" is PyTorch with `torch.utils.checkpoint` around
every iteration, or also around every solve and patch. All reach the same loss to 7
digits. The gradients agree to 2e-6 in float32 where the CG steps converge, and those
of mrlang in bfloat16 differ from float32 by 0.3 %.

| | 64^3, s | MiB | 96^3, s | MiB | 128^3, s | MiB | 192^3, s | MiB | largest in 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| plain PyTorch | 32.7 | 6494 | | | | | | | 69^3 |
| by hand, iterations | 42.1 | 1088 | 154 | 3406 | | | | | 130^3 |
| by hand, solves and patches too | 51.1 | 285 | 189 | 598 | | | | | 250^3 |
| mrlang, float32 | 34.8 | 258 | | | | | | | |
| mrlang, bfloat16 | 12.7 | 222 | | | 122 | 385 | 391 | 1257 | 360^3 |
| the same, `memory="1G"` | 11.2 | 1007 | | | | | | | |
| the same, `memory="8G"` | 11.1 | 1515 | | | 86 | 8072 | 278 | 8608 (*) | |

(*) before the estimate counted all that a solver works in; the others keep within it.

- The largest volumes are calculated from the sizes measured (memory grows with the
  voxels, beside a constant part); none was trained at that size.
- The PyTorch versions are in float32. At equal precision mrlang is no faster than
  plain PyTorch on this machine at 64^3 (34.8 s against 32.7, or 30.4 with all patches
  kept); it takes 1/25 of the memory. bfloat16 brings the speed, and PyTorch's own
  autocast should bring most of it there too (not measured).
- A budget of 8 GB saves a third of the time at 128^3 and 192^3.

### On a card

The same step on an A40, UNet on patches of 32^3, bfloat16 (plain PyTorch by autocast):
forward + backward in s, and the peak in MiB beside what was held before.

| | 64^3 | MiB | 128^3 | MiB | 192^3 | MiB | largest trained in 8 GB |
|---|---|---|---|---|---|---|---|
| plain PyTorch | 0.4 + 0.4 | 6560 | out of memory in 8 GB | | | | 64^3 |
| by hand, iterations | 0.3 + 0.7 | 968 | 2.9 + 5.9 | 6712 | | | 128^3 |
| by hand, solves and patches too | 0.4 + 0.8 | 337 | 3.0 + 8.9 | 1527 | | | 224^3 |
| mrlang, a patch at a time | 0.2 + 1.0 | 575 | 0.8 + 8.6 | 695 | 2.5 + 29.2 | 1363 | 320^3 |
| mrlang, 8 patches at a time | | | 0.8 + 1.7 | 1005 | | | |
| mrlang as it comes | 0.2 + 0.2 | 542 | 0.8 + 1.6 | 1626 | 2.7 + 5.8 | 999 | 384^3 |
| the same, `memory="8G"` | | | 0.9 + 1.3 | 8350 | 2.8 + 5.0 | 7664 | |

All reach the same loss to 7 digits. What made the difference, and what did not:

- **Several patches in one pass.** One patch of 32^3 does not fill the card: the backward
  pass at 128^3 made 340 000 launches from Python and waited for them. With 1, 2, 4, 8
  and 16 patches at a time a step takes 10.3, 6.2, 3.6, 2.6 and 2.3 s, with peaks of
  685, 659, 779, 774 and 1501 MiB. By itself `mr.Denoiser` takes as many as stay below
  256 MiB or below the peak the program has had already, or `batch=` of them.
- **The images between iterations** wait in page-locked host memory where one takes 32 MiB
  or more (`_aside`). That is 0.01 s an image against seconds an iteration.

| 8 GB free | 256^3 | 320^3 | 352^3 | 384^3 |
|---|---|---|---|---|
| images on the card, a patch at a time | 76.7 s, 2697 MiB | 145.9 s, 4594 MiB | out of memory | |
| images on the host, several patches | 23.5 s, 1675 MiB | 37.4 s, 2963 MiB | 51.4 s, 3707 MiB | 62.8 s, 4558 MiB |

  At 416^3 the solver's own arrays no longer fit.
- **Channels last** changes the time by less than 0.2 s at 128^3, with patches of 32^3 or
  64^3, and lowers the peak by 3 to 23 %.
- **A larger budget** saves little here: 2.6 to 2.2 s at 128^3 for 7 GB more. Running a
  patch again costs a card less than the gradient's own work.
- **Moving a patch's results to the host** in place of running it again would cost as much
  as it saves (calculated from 24.5 GB/s, not tried).

The ideas are PyTorch's activation memory budget, a knapsack over the results of one
network, and its min-cut partitioner, which finds what is cheap to make again from what
is kept anyway (both in `torch/_functorch/partitioners.py`). They need the graph that
`torch.compile` makes, see one network at a time, and do not know that a solve needs no
steps kept. BART keeps the input of a part and evaluates it again
(`nlop_checkpoint_create`), as `checkpoint=True` does.

Not done yet: several different denoisers in one network, where time per byte decides.

### Whole small trainings

`src/tests/bench_training.py` trains small networks on synthetic volumes (16 x 24 x 20,
four coils, a third of the phase encodes, 8 volumes in turn, Adam with its rate falling
to zero), twice from the same weights: with `mr.Unrolled`, `mr.FixedPoint` or `mr.admm`,
the network in bfloat16 and implicit gradients, and written out in plain PyTorch in
float32 with everything recorded. Loss at the end (mean of the last 8 steps) and errors
of two volumes not trained on, ours / plain; CPU, one thread each and several beside one
another, so the times are rough:

| | steps | s | loss | error 1 | error 2 |
|---|---|---|---|---|---|
| Unrolled, UNet | 300 | 74 / 205 | 0.0345 / 0.0344 | 0.192 / 0.191 | 0.217 / 0.217 |
| Unrolled, DRUNet | 300 | 61 / 180 | 0.0877 / 0.0917 | 0.282 / 0.292 | 0.307 / 0.311 |
| Unrolled, WCRR | 80 | 369 / 1522 | 0.0458 / 0.0461 | 0.198 / 0.199 | 0.209 / 0.210 |
| Plug-and-play, UNet | 300 | 11 / 38 | 0.0205 / 0.0206 | 0.239 / 0.241 | 0.272 / 0.272 |
| Plug-and-play, DRUNet | 300 | 7 / 30 | 0.0718 / 0.0711 | 0.284 / 0.283 | 0.328 / 0.326 |
| Plug-and-play, WCRR | 80 | 44 / 577 | 0.0208 / 0.0208 | 0.177 / 0.178 | 0.194 / 0.195 |
| Deep equilibrium, UNet | 150 | 461 / 797 | 0.0545 / 0.0521 | 0.232 / 0.226 | 0.242 / 0.243 |
| Deep equilibrium, DRUNet | 300 | 376 / 652 | 0.1040 / 0.1014 | 0.314 / 0.310 | 0.324 / 0.323 |
| Deep equilibrium, WCRR | 10 | 101 / 2387 | 0.0064 / 0.0062 | 0.140 / 0.140 | 0.154 / 0.155 |

The last row has three threads to itself, and the loss of its last two steps.

The deep equilibrium UNet starts as the identity, close to where there is no fixed point
any more: its loss jumps from 0.07 to 0.4 and back within the first steps both ways, and
the runs part there. Their first gradients are 1.4 % apart, 0.3 % in float32 (DRUNet:
0.2 %, 5e-6). Every parameter gets a gradient and moves in all nine cases, `rho`, `alpha`,
WCRR's weight and noise level included; `test_training.py` checks that, and the first
steps of three of the comparisons.

## Encoding and denoiser in one memory plan

At rank 4 the image is what counts: 512 MiB at 256^3. `python src/tests/bench_whole.py cpu`
takes one training step apart: ADMM with 4 iterations of 10 CG steps, 6 coils as kernels
of 24, a UNet on all coefficients together. In images, above what the operator and the
data hold (about 1.5 of them belong to the loss of the benchmark):

| | 96^3, radial, before | now | 96^3, Cartesian, before | now | 32x216x248, before | now |
|---|---|---|---|---|---|---|
| solve, forward: held | 10.5 | 8.5 | 10.5 | 8.5 | 10.3 | 8.3 |
| its peak | 11.7 | 9.6 | 19.5 | 17.5 | 19.3 | 17.3 |
| denoiser, forward: held | 9.5 | 7.0 | 9.5 | 7.0 | 9.3 | 7.0 |
| its peak | 11.7 | 9.6 | 11.7 | 9.6 | 10.9 | 8.8 |
| solve, backward: peak | 9.6 | 9.7 | 17.6 | 17.5 | 16.3 | 16.3 |
| denoiser, backward: peak | 12.6 | 12.6 | 12.6 | 12.6 | 9.3 | 9.3 |

- **A step takes over the arrays of the last one.** The image, its residual, `z` and `u`
  of the iteration before stayed until the new ones were made. `mr.Unrolled` now tells a
  step that nobody else reads them, and the step's list (`_tape.py`) places its own
  vectors there. It does so only for an array to which PyTorch counts no other view,
  graph or tensor, and only where all code between the steps is mrlang's and has no hook.
- **What a solve does not need waits in host memory** where a card is short of it: `z`
  and `u`, by the rule of `mr.cg` and `mr.admm` (`_stream.apart`).
- **Lending the denoiser's memory to the CG vectors** gains nothing: the two never run
  together, and each gives its memory back. The other way round, the denoiser's
  activations are a few hundred MiB, less than one image at 256^3.
- **One order of axes and patches for both** has little to gain (calculated): copying the
  patches of a 512 MiB image out and back is 1 GiB read and 1 GiB written, about 4 ms at
  600 GB/s, against 470 ms in the network. A transform needs its whole axis, so patches
  cannot follow it slab by slab without waiting for the last one.

On an A40, one run each: "before" is ce0cb5a, "PR 70" 4d5e8fd (69352cb for 256^3
Cartesian), "now" 81683d7. The peak is that of the whole card: operator, `b`, image,
network and step.

| rank 4, 6 coils | a step, s: before, PR 70, now | peak, MiB: before, PR 70, now |
|---|---|---|
| 192^3, Cartesian | 6.6, 6.6, 6.7 | 4078, 3414, 3156 |
| 192^3, radial | 14.2, 13.7, - | 5047, 4786, - |
| 32x432x496, Cartesian | 6.6, 6.6, 7.2 | 4016, 3386, 3086 |
| 256^3, Cartesian | 14.0, 15.4, 14.1 | 9398, 7168, 6454 |
| the same with 8 GB | out of memory, 15.4, 14.1 | -, 7168, 6454 |
| 256^3, radial | 26.8, 27.3, 26.2 | 11080, 10770, 9552 |
| the same with 8 GB | 44.0, 44.3, 43.1 | 6975, 6463, 6463 |

- What a step takes from the last one is worth one image in the solves, two for 192^3
  radial. On a card the images kept for the gradient wait in host memory already, which
  is why less is left to save than on the CPU, and in some cases the denoiser's own
  memory is the peak. The larger gains of the Cartesian cases come from how the
  operator is built, whose temporary arrays left the card's pool in pieces.
- Since PR 70 the first step writes into the arrays that `start` made (three images of
  zeros stayed beside the new ones), the last iterate is not read where its factor is a
  fixed zero (`alpha=1`), and what a learned setting keeps of every step waits in host
  memory (`_stream.aside`). On the CPU, 96^3 radial: 8.5 to 7.5 images held in the
  forward solves. `PRIDUBlock` takes over arrays too.
- At 256^3 Cartesian the subspace normal was made from the mask written out for every
  sample, 3 GiB with 48 frames; now from one sample a readout, so it fits in 8 GB.
  A mask of 32 MiB or more that a kernel does want in full is written out for one call,
  one slab or one solve and dropped after it (`_linop.Spread`). CPU, 160^3, 6 frames, 2
  coils, two threads: 94 MiB less held between the calls, 0.47 s in place of 0.44 for a
  normal operator of 6 frames, the peak inside a call the same.
- That step took 15.4 s for a while in place of 14.0. "auto" batches used memory only up
  to the peak the program had had already, and with that peak gone they stayed at 8
  patches. With a tenth of what the program holds as the limit (`_room`) they take 16.
  Fixed batches of 1, 2, 4, 8 and 16 patches: 42.7, 28.7, 19.2, 15.2 and 14.1 s.
- 32x432x496 takes 7.2 s and 3086 MiB where it took 6.6 s and 3390 (three pairs of
  runs, the same each time). The difference is the denoiser's forward pass, 0.65 to
  1.05 s. The cause: `_room` lets the denoiser take less now that the
  program holds less, so it runs 8 patches at a time in place of 16, and from a graph
  that is recorded anew in every call ("Where the time of a step goes on a card"). At
  6985dee: 5.7 s, with 8 patches asked for 5.6 s, with 16 5.1 s.
- **256^3 radial on 8 GB** trains, at 33 s a step in place of 26: the Toeplitz function
  then waits on the host. With a free card 5866 MiB are held before the step: 2560 the
  function, 1024 `b` and the image, about 1020 the scratch of the line kernels, 513 free
  in PyTorch's pool, the rest small arrays and the CUDA context. The step adds 3686,
  seven images of the solve. Two units at a time in place of all would save about 1 GiB
  and cost about 17 % (estimated), and still need 8.5 GB: no schedule keeps the function
  on such a card with any headroom.
- It was 43 s: 17 s of transforms done twice, not of transfers. The schedules in such a
  step, 08000c4, one run each, 8 coils (the memory is what the normal adds):

  | schedule | a normal, ms | adds, MiB | a step, s |
  |---|---|---|---|
  | the function on the card (free card) | 283 | 2315 | 26.2 |
  | pairs, one slot (chosen then) | 520 | 1152 | 43.0 |
  | pairs, two slots | 474 | | 39.8 |
  | four units by parity, two slots | 467 | | 39.6 |
  | four units by parity, one slot | 547 | | 45.0 |
  | two units by parity, one slot | 558 | 2059 | 46.2 |
  | two units by parity, two slots | 503 | | out of memory |
  | eight units by parity | 1187 | | 89.6 |

  A unit is 640 MiB and crosses in about 27 ms, behind the work where there are two
  slots. Splitting y by parity takes the passes along z once more for each half.

  Two units by parity had our own transform where the pairs have cuFFTDx. With cuFFTDx
  too (`FAST` in `tools/build_lines.py`; d02bb86, one run each) they are what the cost
  model chooses:

  | schedule | a normal, ms | adds, MiB | a step, s | the card's peak, MiB |
  |---|---|---|---|---|
  | pairs, one slot, before | 520 | 1152 | 43.0 | 6463 |
  | two units by parity, one slot | 372 | 2059 | 33.0 | 7309 |

  The other volumes of that run: 192^3 keeps the function on the card, 13.2 s and 4392
  MiB with 8 GB.
- **416^3 Cartesian in 8 GB** trains (a123ff4, `bench_unrolled.py`, 4 coils, 8
  iterations, coil maps as kernels of 24): 76.3 s a step, 5807 MiB beside the image, the
  data and the mask, which are about 1.4 GB. With whole maps, 2197 MiB, it does not fit.
  Of the 8192 MiB, 5807 and 1400 leave 985, so whole maps can only be there a part at a
  time. They may be given in host memory (`mr.Sense(maps, mask=mask.cuda())`): a solve
  that is taken apart along the readout needs those of a few places, 88 MiB for 16
  places with 4 coils, and each crosses once in a solve. The next places are gathered
  into page-locked memory while the card computes (`_layout._Crossing`). It fits (6985dee with 1f987d8's `_layout.py`, one run each; our
  peak in a card of 8192 MiB):

  | 8 iterations, bfloat16 | a step, s | peak, MiB |
  |---|---|---|
  | 416^3, 8 GB, whole maps in host memory | 75.4 | 7524 |
  | 416^3, 8 GB, maps as kernels of 24 | 70.3 | 6478 |
  | 256^3, free card, whole maps in host memory | 17.6 | 3036 |
  | 256^3, free card, whole maps on the card | 17.3 | 3284 |

Whole runs of the other two kinds, 256^3, rank 4, 6 or 8 coils, 4 iterations, a123ff4
(`bench_whole.py how=deq`, `how=pnp`; the memory is the whole card's peak):

| | Cartesian, s | MiB | radial, s | MiB | radial with 8 GB, s | MiB |
|---|---|---|---|---|---|---|
| plug-and-play, `mr.admm` | 6.3 | 6201 | 13.1 | 9295 | 22.8 | 5943 |
| deep equilibrium, a training step | 14.6 | 8152 | 58.2 | 11353 | 100.9 | 7799 |

Again at 59da742, with the two units by parity and ADMM's state in the gradient as `z + u`
alone (solvers.md, "Deep equilibrium"), all with 8 GB:

| 8 GB | Cartesian, s | MiB | radial, s | MiB |
|---|---|---|---|---|
| unrolled, a training step | 13.1 | 6815 | 32.9 | 7540 |
| plug-and-play, `mr.admm` | 6.3 | 6201 | 17.5 | 7276 |
| deep equilibrium, a training step | 14.3 | 7817 | out of memory | |
| the same at a111cdd | | | 75.2 | 7542 |

The radial deep equilibrium step was 90 MiB short in the step that is recorded: the
function's schedule holds 2 GB more than the slow one did (3846 MiB against 1890 before
the step). Since then that step works in the arrays of the one before, as the others do,
and the gradient's sum waits in host memory, so it fits (last row).  A gradient step
takes 8.7 s against 4.7 s forward, because its linear solve starts from zero and has to
converge.  `mr.Circulant` does not shorten that solve (this case at 48^3 on the CPU, `rho`
0.5, largest eigenvalue 44: 1.3e-3 off after 25 steps without it, 1.9e-3 with it).

The other two networks on the same card, Cartesian, 256^3 with 8 GB, one run each. The memory is our peak beside what blocks the card (b5dd381: one step
only, with what is set up once):

| 8 GB | a111cdd, s | MiB | b5dd381, s | MiB | 6985dee, s | MiB |
|---|---|---|---|---|---|---|
| unrolled, WCRR | 89.9 | 7752 | 59.8 | 7266 | 46.2 | 6624 |
| unrolled, DRUNet | out of memory | | 222.3 | 7266 | 98.7 | 7830 |
| deep equilibrium, WCRR | out of memory | | 67.9 | 7710 | 38.9 | 6624 |

Now: WCRR unrolled 25.4 s / 6820 MiB (9982d891), DRUNet unrolled 82.6 s / 6944 MiB
(98a9dd54).

DRUNet spent 178 s of its 222 in the denoiser's gradient, one patch at a time; several go
together since e0089a8, 69 s. How many, the same case (a step in s / our peak in MiB):

| patches together in the gradient | f5f0b4c | 8efbc4c |
|---|---|---|
| 2 | 153.4 / 6296 | |
| 4 | 116.8 / 6526 | |
| 8 | 101.8 / 7014 | 84.6 / 6918 |
| chosen | 103.1 / 7834 | 149.9 / 6562 |

The first choice was made while the image was computed, and did not count the image and
its gradient that the backward pass holds. The second took the first patch, which has to
run anyway, out of what may be taken for speed, and so ran nearly one at a time. Since
98a9dd54 they are as many as a pass without a gradient was timed to be faster with, up to
a fifth of what the program holds and beside the whole headroom: 82.6 / 6944. That still
leaves 15 % of the card, not 20: about 0.4 GB of a pass is not in what the planner reads
from the network (`bench/recorded_patches.py`). Four at a time would keep them for some
15 % more time. The sums of the weights' gradients are made before the first pass: made in
it, each kept a large block of PyTorch's from going back, 0.6 GB after the gradient.

 Of WCRR's 46 s at 6985dee, 19 are the linear solves of its gradient and
14 the gradient of its weights.

The rule for the headroom, which was a share of what each plan finds free and is one of
the whole card now (`runtime/common/budget.h`), was compared at a0db4e4, 8 GB, one run
each (`bench_whole.py rule=each`, `rule=all`):

| 8 GB, the step in s / our peak in MiB | of what is free | of the whole |
|---|---|---|
| unrolled, Cartesian | 12.4 / 6104 | 12.5 / 6306 |
| unrolled, radial | 33.1 / 7382 | 33.4 / 7254 |
| plug-and-play, Cartesian | 4.8 / 5806 | 4.8 / 5806 |
| plug-and-play, radial | 17.1 / 7248 | 17.5 / 6736 |
| deep equilibrium, Cartesian | 29.4 / 6450 | 29.3 / 6450 |
| deep equilibrium, radial | 76.3 / 7354 | 76.7 / 7354 |

It costs no time to speak of. The Cartesian cases leave 21 to 29 % of the card free. The
radial ones leave 10 to 18 %, and that is a choice: half of what a plan finds free may be
used in any case (`budget::allowed`), so the function goes in two units by parity, 2059
MiB. As pairs, 1152 MiB, the unrolled step left 21 % free and took 43 s in place of 33.

Deep equilibrium took 14.7 s in the Cartesian case before. The recorded step goes on from
the residual that the last one left, to a tolerance. Since 1b5b1ae its solve, which takes
a few places of the readout at a time, was not told how large that residual is, so it
always did all 200 steps it may take (`solve_apart` in runtime/parts.h; layer forward 19.2
s in place of 4.0). On the CPU, 48^3: 6.8 s, repaired 0.5. On the card, 6985dee: 14.4 s, of
which 3.6 are the solves forward; radial 75.5 s / 7322 MiB.

On the CPU, what a network frees stays with the C library, which cannot return a piece
while others above it are in use, and large arrays never come from there: 0.8 GB after
the gradient of a DRUNet. `_runtime.heap_returned` hands it back after a long run (20 ms),
as `empty_cache` does on a card. MiB held between the network's runs in a gradient, 48^3,
patches of 32, before and after: DRUNet unrolled 1599 and 413, of which its weights and
their gradients are most, UNet unrolled 174 and 108, UNet as deep equilibrium 99 and 53.

The Cartesian solve's peak is that of its normal operator, which holds several coils at
once; there the operator's own plan decides.

### Where the time of a step goes on a card

`bench_whole.py profile=1`, A40, 6985dee, rank 4, 6 coils, coil kernels of 24, 4
iterations, one run each; the share of the time, by the kernels PyTorch's profiler sees:

| | a step, s | encodings, solves, patches | convolutions | rest of the network, norms | card idle |
|---|---|---|---|---|---|
| UNet, 32x432x496 | 5.7 | 50 % | 22 % | 14 % | 13 % |
| the same with 8 GB | 5.8 | 48 % | 21 % | 13 % | 16 % |
| UNet, 256^3 | 12.7 | 50 % | 22 % | 13 % | 14 % |
| the same with 8 GB | 12.7 | 49 % | 21 % | 13 % | 15 % |
| DRUNet, 32x432x496 | 45.2 | 6 % | 78 % | 12 % | 3 % |
| plug-and-play, UNet, 32x432x496, any memory | 2.2 | 80 % | 12 % | 2 % | 5 % |
| plug-and-play, UNet, 256^3, 8 GB | 4.8 | 73 % | 12 % | 10 % | 5 % |

8 GB cost no time that can be told from one run to the next. Two things came out of it:
(At 98a9dd54, one run each, a step in s and the process's peak in MiB: UNet, 32x432x496,
5.7 / 3148; UNet, 256^3 with 8 GB, 11.7 / 6096; DRUNet, 32x432x496, 38.8 / 4340; deep
equilibrium, 256^3 with 8 GB and nothing timed before, 13.0 / 5986.  At e304bf58, after
enough steps for the denoiser to have settled: UNet, 32x432x496, 5.0 / 3328 to 3538; with
8 GB, 256^3, 11.6 / 5602, radial 33.5 / 7128, deep equilibrium 13.0 / 6560, DRUNet
80.7 / 6946; radial on the whole card 26.2 / 9684. After the seventh
round radial with 8 GB takes 28.9 s: its solves run by gridding, and the function no
longer crosses from the host.  Stage peaks add up to about 5.8 GiB with CUDA's own
memory, 28 % free.)

- **DRUNet changed the order of the axes back and forth**, 8.9 of 44 s (`nchwToNhwc` and
  back, inside cuDNN). Its first layer joins the image and a map of the noise level,
  PyTorch gives up channels last where one part is not, and no convolution after it had
  it. Parts that are joined are now brought into one order (`_networks._alike`, for any
  network). On the CPU, 64^3 in patches of 32, four together, bfloat16: a gradient 6.2
  to about 4.6 s. On the card, 256^3 with 8 GB, eight
  patches in the gradient: 101.8 to 84.6 s a step (f5f0b4c, 8efbc4c).
- **CUDA graphs too large to stay were recorded anew in every call**, and the choice did
  not count that. At 32x432x496 eight patches from a graph took 1.04 s forward in three
  calls, eight without one 0.78 s, with 560 MiB less at the peak; sixteen 0.66 s, 0.5 GB
  more. The time to record counts now (`over_a_call` in runtime/common/patches.h).

### Around the convolutions of a UNet

A step of the U-Net at 256^3 (512 patches of 32, 16 in a pass, three iterations that reach
the network, each forward, forward again and back) spent 5.6 s in the network. Its arithmetic
runs at about 55 x 10^12 operations a second, a third of what the data sheet gives the tensor
cores, and that is cuDNN's to change; what stood around it was ours:

- **A grid doubled and then convolved** is one transposed convolution
  (`_networks.doubled_convolution`). On the way up a UNet repeats every voxel, 2 x 2 x 2, and
  convolves with 3 x 3 x 3 weights. Of three weights along an axis two always fall on the same
  value, so they are added first: 8 products a voxel in place of 27, and the larger grid is
  never made. It is a fifth of the network's arithmetic. 32^3, 64 to 32 channels, 16 patches on
  the A40: 1.50 to 0.84 ms, with the gradient 4.87 to 1.79 ms, and 290 to 113 MiB. In float32 the
  result is the same to 2e-7. Below 2^15 voxels in all the sums of weights cost more than they
  save, and the grid is made.
- **The bias of a convolution** is a pass over the whole array on a card, since cuDNN has none.
  The norm that follows now adds it as it reads (`offset` in `runtime/group_norm.h`); a
  residual sum or a join in between hands it on (`_networks._Biased`).
- **Statistics of a norm** are kept, 2 numbers a group, where its result is made again for
  the gradient of the next convolution.
- **Weights** are cast, summed for a doubled grid, and given their gradients once for all
  passes of a call (`_networks._Ready`), and empty patches are found an axis at a time. A pass and
  its gradient were 484 operations sent to the card, and are 232.

Any network that calls PyTorch's functions gets all four (`fuse=True`). A40, s and MiB of
the process at its peak, before and after:

| | 256^3, 8 GB | 256^3, whole card | 32x432x496, whole card |
| --- | --- | --- | --- |
| the network's part, s | 5.59, 4.42 | 5.61, 4.41 | -, 1.96 |
| a step, s | 11.1, 9.9 | 11.1, 9.9 | 5.0, 4.4 |
| peak, MiB | 5736 to 6218, 6220 | 6227, 6218 | 3328 to 3538, 3158 |

(The peak at 256^3 is that of the solves, which take one image more or less from run to run; what the
network adds to what is held fell from 1934 to 1640 MiB.) What is left of the network at 256^3: 2.3 s of
convolutions, 0.8 s of norms, 0.8 s of sums, joins and casts. Patches 32 at a time gain nothing more.

### What a network's gradient holds

Each of these needs nothing from the user, and holds for any network:

- **An image waits for its gradient as the network reads it**, real and imaginary parts in
  bfloat16 (`_Job._rough`): half as much in host memory, on the way back and on the card. The
  gradient is taken at the same numbers.
- **The gradient by the image is written over the one it is made from**, a pass of patches at a
  time, where patches do not overlap, only mrlang's own code sees the array
  (`_autograd.unseen`), and nobody else holds it (`_tape.alone`). One image less.
- **One sum of the weights' gradients** goes from call to call in any backward pass. It did
  only with `memory=`; PyTorch holds a sum and a term.
- **Patches together** are counted with what they take of the card, a third more than their
  arrays (`_TAKEN`), and what the solves' kernels keep as work space goes before patches do.

A40, 256^3, what the network's gradient takes of the card beside what is there before the step,
MiB, and the step, s:

| 8 GB | before | now |
| --- | --- | --- |
| U-Net | 3090, 9.9 | 1990, 9.9 |
| radial U-Net | 3145, 27.7 | 2072, 27.7 |
| DRUNet | 4105, 77.1 | 3353, 74.3 |

The process with DRUNet has 6655 MiB at its peak, 19 % of the card free (it was 7407, 10 %), and
takes as long as on the whole card. In the other two the solves have the peak: 6220 for the
U-Net.

## Inside `torch.compile`

It is never needed: it wants a C++ compiler on the user's machine for a CPU. Where it is
used, this is what it does with mrlang.

**A network of one's own around an encoding** stays one graph:

    def forward(self, A, y):
        x = b = A.H(y)
        for _ in range(3):
            x = x - self.step * (A.N(x) - b)
            x = x + self.net(x)
        return x

`A(x)`, `A.H(y)` and `A.N(x)` are each one operation of PyTorch's, `mrlang::apply`
(`_traced.py`), with a rule for the shape of the result and one for the gradient. Our
kernels run as they are; `torch.compile` plans and compiles what is around them. The
operator is an input of the graph, so the next scan of the same size runs what is
compiled. Another size is compiled again, and coil maps that are being learned end the
graph, since their gradient needs the operator's own code. Before, it
looked into our own code and stopped in it, 3 graphs for this network.

**Solvers and `mr.Unrolled`, `mr.Denoiser`** are left out: the graph ends before them and
goes on after. They plan their own memory, and a solver that stops at a tolerance has no
fixed list of operations. A denoiser that is itself the result of `torch.compile` works
inside them.

The way is PyTorch's for custom operators (`torch.library.custom_op`, `register_fake`,
`register_autograd`). That an operator takes a Python object uses
`torch._library.opaque_object`, which is new and may change; without it
`torch.compile` stops at an encoding and goes on after it.

**A backend of our own** (`torch.compile(net, backend="mrlang")`) was considered: it
would get the whole graph, run the MRI parts, plan the memory and hand the rest to
PyTorch's own compiler. On the CPU that compiler has nothing to add for these networks,
since convolutions take most of the time and are the same library calls in all three.
One patch of 32^3, forward / forward and gradient in ms, 4 cores with AMX
(`src/tests/bench_compiled.py`; two runs differed by up to a half, so only the lack of
a clear gain counts):

| network | type | plain | mrlang | torch.compile |
|---|---|---|---|---|
| UNet | float32 | 101 / 293 | 57 / 282 | 80 / 275 |
| UNet | bfloat16 | 20 / 87 | 21 / 77 | 33 / 85 |
| DRUNet | float32 | 677 / 1541 | 445 / 2138 | 652 / 2085 |
| DRUNet | bfloat16 | 219 / 575 | 146 / 594 | 233 / 556 |

The planning that such a backend would do is there without it.

On an A40, one patch, forward / forward and gradient in ms:

| network | type | patch | plain | mrlang | torch.compile |
|---|---|---|---|---|---|
| UNet | float32 | 64^3 | 25 / 67 | 13 / 44 | 13 / 45 |
| UNet | bfloat16 | 64^3 | 20 / 48 | 8 / 22 | 6 / 20 |
| DRUNet | float32 | 64^3 | 52 / 173 | 52 / 174 | 52 / 173 |
| DRUNet | bfloat16 | 64^3 | 23 / 72 | 23 / 72 | 30 / 71 |
| UNet | bfloat16 | 32^3 | 4 / 12 | 5 / 13 | 2 / 7 |

- DRUNet has nothing to fuse, and the UNet's patches of 64^3 are level, or 2 ms apart in
  bfloat16. mrlang's gradient took 29 ms before two things that the comparison
  uncovered: its norm turned the features to channels first and back, and one thread
  added up the sums of up to 256 blocks.
- A single patch of 32^3 waits for Python: 5 ms, of which the card works 1.8. There
  `torch.compile` launches less. `mr.Denoiser` takes several such patches in a pass, or
  launches them from a CUDA graph, which needs no compiler.
- `mr.Denoiser(torch.compile(net))` works too, and leaves the network's steps to it.

So there is no backend of our own.
