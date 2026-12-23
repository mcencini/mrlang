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
| Radial, rank 4, 64x160x128, 8 coils, 4 cores in all | 1 | 1205 ms | 6313 ms | 877 MiB |
| | 2 | 1082 ms | 5395 ms | 826 MiB |
| | 4 | 878 ms | 4234 ms | 779 MiB |
| Cartesian, one core a process | 1 | 379 ms | 1915 ms | 716 MiB |
| | 4 | 135 ms | 747 ms | 291 MiB |
| Radial, one core a process | 1 | 2804 ms | 14306 ms | 832 MiB |
| | 4 | 857 ms | 4512 ms | 779 MiB |

On one CPU a single process with threads is already as fast for Cartesian
data: several processes pay when each brings cores or a card of its own. The
sum of a 64 MiB image takes 38 ms with 2 processes and 72 ms with 4.

The peak of the radial subspace case hardly falls, because every part holds the
whole Toeplitz function. Giving each card some of the function's units instead
would divide it.

## Limits

- **Not run on real cards.** Copies between cards, NCCL, and the speed-up are
  untested. The per-card state of the runtime (`runtime/cuda/driver.c`,
  `runtime/cuda/lines/support.cu`) is tested with an emulated driver.
- The libraries `runtime_cuda.so`, `lines_cuda.so` and `lines_fast_cuda.so`
  must be rebuilt before two cards in one process work.
- The image is not divided. It must fit on every card or in every host.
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
