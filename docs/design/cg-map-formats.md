# Map precision under an image-error budget (#254)

On the [24 normalized Cartesian SENSE fixtures](cg-image.md), FP16
admitted twice as many solutions as BF16 at 1% relative image tolerance
with the same storage. Every FP16 solution was within 2% of the original
shifted solution. The estimate remained conservative and admitted only
half at that threshold. A range check matters. A component of 65,536
is representable in BF16 and overflows FP16.

## Admission

[Paired results](data/cg-map-formats.jsonl). Each cell gives the number
admitted by the spatial estimate, then the number actually within budget
in the independent dense complex128 audit. Counts are out of 24 per format.
Every admission met its target on these fixtures.

| Storage | 0.2% | 1% | 2% | 5% | Worst measured error |
|---|---:|---:|---:|---:|---:|
| FP16 | 12 / 18 | 12 / 18 | 12 / 24 | 12 / 24 | 1.89% |
| BF16 | 0 / 4 | 6 / 18 | 12 / 18 | 12 / 18 | 14.91% |
| INT8 per coil | 0 / 0 | 0 / 18 | 0 / 18 | 12 / 18 | 47.22% |
| INT8 per 16 components | 0 / 0 | 0 / 18 | 0 / 18 | 12 / 18 | 35.60% |

For 20% sampling and shift 0.001, median measured image error fell
from 13.21% (BF16) to 1.59% (FP16). Across all four sampling and shift
groups, smaller INT8 blocks improved median image accuracy but made
no difference to admission at the thresholds above. For a 5% budget,
the per-coil INT8 option admitted the same twelve strongly shifted cases
as FP16 with fewer bytes. These estimates inherit the [real-arithmetic
assumptions](cg-image.md). No guarantee covers machine roundoff.
Refused solves would need a new encoding or a higher precision reference.

## Memory and time

The [bench](../../bench/cg_map_formats.py) uses native CPU CG with
counted callbacks and a common PyTorch operator for all four formats.
Each coil widens into the same reusable FP32 buffer before multiplication.
INT8 reuses the [block quantizer](../../bench/toeplitz_int8.py) on
interleaved real and imaginary components with one FP32 scale per block.
The adjoint uses the same decoded weights. Tests cover adjointness,
normal products, repeated application, overflow and budgets one byte short.

| Storage | Retained bytes | Including decode buffer | Setup ms | Solve ms |
|---|---:|---:|---:|---:|
| FP16 | 4,384 | 6,432 | 3.42 | 4.11 |
| BF16 | 4,384 | 6,432 | 3.43 | 4.18 |
| INT8 per coil | 2,352 | 4,400 | 3.97 | 5.88 |
| INT8 per 16 components | 2,848 | 4,896 | 3.68 | 5.14 |

Retained bytes include weights, scales and 288 bytes of error metadata.
The original 8,192-byte map storage is released before solving. The
budget excludes mask, signals, coil images, solver vectors, Python
objects, FFT and estimate workspaces. Setup holds original and decoded
maps to compute the envelope. Linux process peak RSS reached 313,600 KiB
including verification. Setup includes fixture and RHS generation.
Solve medians pool three warm trials per fixture including image checks.
Format order was fixed. No speed ranking or production change is proposed.

Run on CPU 2 with one worker and CPU solver support from 32759d43 plus
this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_formats
python -m unittest bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
