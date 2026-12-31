# Byte scales for CPU SENSE maps (#254 M2)

At the 1% image target, replacing [128 fitted FP32 scales](cg-map-int16.md)
with 128 bytes and one shared FP32 value reduced the required map cap
from 4,896 to **4,516 bytes** on the same 24 development systems.
Only six systems used block scales. Mean selected storage therefore
fell by 95 bytes to 4,421. All returned images passed the dense audit.

## Representation and range

The [benchmark](../../bench/cg_map_formats.py) takes the largest
absolute real or imaginary component across coils. Choose the smallest
power of two $u$ whose product with $255 \times 32767$ covers that
maximum. Use one for an all-zero map. Reject nonfinite maps, a shared
unit that underflows FP32 and unrepresentable blocks.

Each 16-component block uses one positive byte $q$. The peak control
chooses the smallest byte for which $32767qu$ covers its local maximum.
The fitted version also tries up to 32 larger bytes, retaining the
smallest squared error after actual FP32 decode. For each candidate,
divide the original components by $qu$, round to nearest and clamp
to the symmetric INT16 range. A shared unit couples the dynamic range
of different blocks. Small signals can round to zero even with $q=1$.
The spatial estimate still checks the decoded representation.

At solve time, multiply decoded integers by their byte and then by
the shared unit in [borrowed FFT storage](cg-map-reuse.md). The first
product fits exactly in FP32. This costs one additional multiply per
component compared with the FP32 scales. The budget counts 4,096
code bytes, 132 scale bytes and 288 bytes of error metadata. It
excludes source and packing temporaries, signals, diagnostics and
FFT and solver workspaces.

## Paired development replay

[Raw rows](data/cg-map-byte.jsonl). Each policy selected FP16 on 12
systems and coil INT16 on six. The peak control refused the remaining
six with estimates between 1.0297% and 1.2024%. Fitting byte scales
admitted all six. Their estimates ranged from 0.8222% to **0.9876%**
and their largest measured error was 0.00243%. The largest measured
error across all systems was 0.192% on coil INT16.

Both policies used 1,513 normal products and 102 extra screening
adjoints, matching the prior replay. These counts omit scale fitting
and decode arithmetic. No speed claim follows. The development cases
informed the scale design. One coarser fixed unit of $2^{-22}$
missed the target on one case in exploration.

Run with native CPU CG and encoding support from 083ef002 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_byte
python -m unittest bench.test_cg_map_byte bench.test_cg_map_int16 bench.test_cg_map_three bench.test_cg_map_reuse bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard bench.test_toeplitz_int8
```
