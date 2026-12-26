# Several cards, several processes

```python
A = mr.distribute(mr.Sense(maps, traj=traj))
x = mr.cg(A.N, A.H(y))
```

The same lines run

- on every card of one process, one part to a card;
- in the processes of `torch.distributed` (`torchrun --nproc-per-node 4 recon.py`),
  one card or a share of the CPU cores to a process;
- unchanged on one card or in one process, where `distribute` returns the
  operator it was given.

When the parts should be read or made separately, a function builds one:

```python
A = mr.distribute(lambda part: mr.Sense(part(maps), traj=part.whole(traj)))
```

`part(t, axis)` is a share of a tensor, `part.whole(t)` a tensor every part
needs, `part.range(n)` the slice to read from a file. `image_axis=` cuts the
image itself, for frames or slices that are encoded independently.

## Layout

It is BART's (`--mpi`: `src/num/vptr.c`, `src/num/mpi_ops.c`). K-space stays
where it is computed. Every process holds the whole image. The one
communication is the sum of the image over the parts in `A^H` and `A^H A`
(`mpi_reduce_sum_vector`); with `image_axis` the parts of the image are
exchanged instead. Solvers, priors and preconditioners only see images, so they
run unchanged and take the same steps in every process.

Sums use PyTorch's communication: NCCL between cards, Gloo between CPUs.
bartorch has no multi-card code to reuse.

Gradients follow Megatron-LM's `mappings.py`: what every process holds is
summed on the way back (`_Enter`), and a sum over the parts goes back to each
as it is (`_Leave`). A network trained with `DistributedDataParallel` around a
distributed encoding needs nothing more.

Every part is an ordinary operator: planned, fused and streamed where it lies.
Processes that share one CPU or one card share its free memory in the plan.

## Time and memory

`src/tests/bench_distributed.py`, cloud CPU, 4 cores. Peak is the largest
process, on top of what it held at the start.

| Case | Processes | One normal | CG, 5 steps | Peak |
|---|---|---|---|---|
| Cartesian 48x256x192, 16 coils, 4 cores in all | 1 | 170 ms | 783 ms | 715 MiB |
| | 2 | 195 ms | 995 ms | 435 MiB |
| | 4 | 203 ms | 1129 ms | 290 MiB |
| Cartesian, one core a process | 1 | 379 ms | 1915 ms | 716 MiB |
| | 4 | 135 ms | 747 ms | 291 MiB |

On one CPU a single process with threads is already as fast for Cartesian
data: several processes pay when each brings cores or a card of its own. The
sum of a 64 MiB image takes 38 ms with 2 processes and 72 ms with 4.

## The Toeplitz function

With a subspace basis the largest thing a device holds is not its coils but the
function of `A^H A`: rank 4 has 10 entries on a grid of 8 times the image. Split
over the coils alone, every device holds all of it. So neighbouring devices
divide it: one takes the even frequencies along z, the other the odd ones, each
for the coils of both (`NUFFT._units`, bartorch's sets by parity in
`nufft_finufft.c`). The coils a device encodes with are a view of these maps.

Radial, rank 4, 64x160x128, 8 coils, one core a process, measured in one run:

| Processes | Function on each | One normal | CG, 5 steps | First normal, with setup | Peak |
|---|---|---|---|---|---|
| 1 | whole | 3029 ms | 15.0 s | 8.1 s | 832 MiB |
| 2 | whole | 2153 ms | 11.2 s | 10.4 s | 799 MiB |
| 2 | half (default) | 1892 ms | 11.7 s | 5.5 s | 590 MiB |
| 4 | whole | 1260 ms | 6.6 s | 10.4 s | 777 MiB |
| 4 | half (default) | 1073 ms | 7.3 s | 4.9 s | 573 MiB |
| 4 | quarter (`low_memory=True`) | 2616 ms | 12.3 s | 4.0 s | 524 MiB |

Halves cost little time, since two transforms of n along z are as much work as
one of 2n. Quarters repeat the passes along y as well, so they are taken only
where half does not fit half of the memory budget, or by hand. The division
needs a number of devices that is a multiple of 2 and three axes off the grid.
It is skipped where the maps of the other coils weigh more than what it saves,
and where the maps are being differentiated.

## On a card

No machine with several usable cards was at hand, so **the speed-up over
several cards is not measured**. On one A40 (torch 2.14.1, driver 580), at
1126920:

- two parts in one process on `cuda:0`: Cartesian, radial in 2-D and 3-D, rank
  4, with maps and with coil kernels, all agree with the undivided encoding
  (`tests/bench_one_card.py`);
- two processes that share the card through Gloo agree as well
  (`tests/bench_distributed.py --device cuda --one-card --check`).

At rank 4 the normal operator with a divided function differs from the
undivided one by 3e-3, the accuracy both have at the default tolerance: against
tightly gridded samples the divided one is 2.1e-3 off, the undivided one 3.0e-3.
Five steps of CG differ by 5e-4 at 192^3.

What a process holds on the card as the driver counts it, 8 coils, rank 4,
192^3:

| Function on each | Processes | Maps | Coil kernels |
|---|---|---|---|
| whole | 1 | 3576 MiB | 3614 MiB |
| whole | 2 | 3380 MiB | 3404 MiB |
| half (default) | 2 | 2734 MiB | 2770 MiB |

Cartesian, 48x256x192, 16 coils: 734 MiB with one process, 610 with two. The
times of two processes on one card say nothing about two cards: they take turns
on it, and Gloo adds the images up in host memory (120 to 200 ms for 216 MiB).
A normal took 148 ms with one process, 464 and 406 ms with two.

## Limits

- **Several real cards are untested**: NCCL, copies between cards, and the
  speed-up. The per-card state of the runtime (`runtime/cuda/driver.c`,
  `runtime/cuda/lines/support.cu`) is tested with an emulated driver.
- An encoding with a trajectory for each frame has no coil axis to cut: give
  `distribute` the function that builds a part.
- The image is not divided. It must fit on every card or in every host.
- The image, the solver's vectors and the trajectory are what remains of the
  peak above.
- Priors and denoisers are repeated in every process, not shared out.
- Frames that no prior couples are better solved separately, one solve a
  process.
- `torchrun` sets `OMP_NUM_THREADS=1` when it is unset. Set it to the cores a
  process may use.
- An error while the operator is made is an error in every process. A process
  that dies during a solve leaves the others waiting until PyTorch's timeout.
- Several cards in one process are fed by one thread. They overlap as long as
  no part makes the host wait; streamed parts do, so use one process a card
  then.
