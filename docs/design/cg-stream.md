# One-coil replay for mixed SENSE CG (#254 M3)

The [CPU experiment](../../bench/cg_stream.py) released the original
four-coil tensor before solving. Live map tensors during the solve fell
from 12 KiB to 6 KiB, compared with 8 KiB for the FP32 maps alone.
The price was an 8 KiB temporary file and up to 736 KiB of logical reads
per solve. Retain the existing default. These small fixtures demonstrate
a storage tradeoff and incurred substantial runtime costs.

## Scope of the budget

Build the original RHS, BF16 encoding and private unbuffered file while
the source maps are still resident. Check via a weak storage reference
that the source has been released before the first solve. The map budget
covers 4,096 bytes of BF16 pairs and one 2,048-byte complex64 read buffer.
It rejects a budget one byte short. A checksum per coil guards against
accidental changes and short reads fail closed.

The budget excludes initialization, file and OS cache, four CRC32 values,
mask, Python objects, solver vectors and FFT workspace. The file may reside
in RAM. This demonstrates reduced tensor storage only. Linux process peak
RSS reached 311,032 KiB including comparisons and dense diagnostics.
The resident operator and dense reference for each case are constructed
only after the streamed solves for that case.

## Checks and fallback

Use the [early restart rule](cg-cost.md) and native CPU CG with counted
callbacks in both arms. Every original normal product in the streamed
arm reads the four maps in order. Apply centered orthonormal PyTorch FFT,
binary mask, inverse FFT and conjugate coil multiplication per map.
Reuse the input buffer for conjugation. This operation is serial.
The resident control uses the original MRLang normal. Timings therefore
include differences in dispatch, FFT implementation and summation order.

[Results](data/cg-stream.jsonl) across three seeds and three warm runs
per seed, medians in milliseconds. One worker pinned to CPU 2. Streaming
ran first. Median streaming setup including fixture creation, original
RHS, map conversion and writing the file was 11.74 ms outside the solve.

| Sampling | Shift | Original products | Reads per solve, KiB | Resident ms | Stream ms |
|---|---:|---:|---:|---:|---:|
| 50% | 0.1 | 2 | 16 | 3.16 | 7.46 |
| 50% | 0.001 | 2–3 | 16–24 | 7.62 | 10.11 |
| 20% | 0.1 | 2 | 16 | 6.59 | 9.99 |
| 20% | 0.001 | 49–92 | 392–736 | 15.04 | 96.10 |

Both arms refined nine systems and restarted three in FP32. Every
reported solution passed the independent dense complex128 residual test
at 1e-5. The maximum relative image error was below 1.66e-5.

Run with CPU solver and encoding support from 625a25e8 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_stream
python -m unittest bench.test_cg_stream bench.test_cg_refinement bench.test_toeplitz_guard
```
