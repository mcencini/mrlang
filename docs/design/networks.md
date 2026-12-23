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
`mr.Batch`), `torch.compile` (which leaves these parts as they are, since they
are compiled already), `torch.func` on operators.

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
| denoiser | norm, its scale and shift, and SiLU in one kernel; attention in PyTorch's fused form | patches overlap their copies |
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

## Where a denoiser's time can still go

Counted for one patch of 64^3: the arithmetic of the convolutions, and which operations
move data between memory and the processor (share of all bytes read and written).

| | convolutions, 10^9 products | convolution | attention | norm | SiLU or ReLU | sums | concatenation |
|---|---|---|---|---|---|---|---|
| mri2qmap's teacher | 975 | 24 % | 27 % | 13 % | 13 % | 11 % | 6 % |
| `mr.nets.UNet` | 95 | 30 % | | 19 % | 19 % | 16 % | 6 % |
| `mr.nets.DRUNet` | 862 | 48 % | | | 19 % | 29 % | |

These are PyTorch's operations one by one; the fused norm already takes the norm, its
scale and shift and the SiLU in three passes over the data.

- The teacher does about 2 x 10^12 operations per patch and takes 37 ms on an A40: a
  third of the card's nominal speed, in convolutions that are PyTorch's. No fusion around
  them brings a large factor; fewer patches or a smaller network does.
- Residual sums. In `h = x + f(x)`, followed by a norm, the norm's kernel could read
  `x` and `f(x)` itself. But the next residual sum reads `h` again, so it has to be
  written anyway, and what is saved is one of about seven passes over the data: 2 to 3 %
  of the traffic, less of the time. The same holds for the concatenations of a UNet, which
  the shortcut convolution reads too. Not done.
- Taking images to patches and back works on 2 to 8 channels, against 32 or more inside
  the network: nothing to gain.
- To try on a card: PyTorch's `cudnn_convolution_relu`, one call for a convolution and the
  ReLU after it, for DRUNet.
