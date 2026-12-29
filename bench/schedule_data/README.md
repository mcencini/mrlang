Measured on an A40 (driver 580.196.07), 8 coils, main 8a35ccca with the shears of #422, for issue 412.
For development of the score only; the frozen protocol's cases are not in here.

- `groups-SIZE.jsonl`: times of `bench/groups.py`, three turns, by hand and by the passes, with
  PyTorch's peak (without the scratch of the kernels' library).
- `launches-SIZE.jsonl`: every kernel of these products: launches, time, blocks, threads, registers,
  shared memory, blocks at once, stack and spills. `null` is unknown. The peak has the scratch in it.
  Regular 2 x 2 with partial Fourier, A and A^H at 192, are as without partial Fourier.
- `launches-256-first.jsonl`: ten rows by the passes at 256, not repeated in `launches-256.jsonl`.
- `plans.txt`: parts, passes, work, launches and bytes moved of each plan.
- `ways-256.jsonl`: every named way of 45 products, forced and timed in shuffled rounds (#440), with
  peak, prediction, registers and shared memory. `best_within_cap` counts only ways whose peak is
  at most 2 MiB above the larger one of the kernel by hand and of the way by the rules.
