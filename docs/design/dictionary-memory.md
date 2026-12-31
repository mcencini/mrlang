# CPU dictionary selection and refinement memory (#254.09)

**The compact search tables cost more overall when the original directions
stay available for refinement.** On 16,384 complex atoms with 32 coefficients
and 4,096 noisy queries, grouped FP32 used 10.77 MB of live buffers. Refining
INT8 used 11.98 MB, FP16 and BF16 used 13.03 MB, and three-byte storage used
14.08 MB. One dense FP32 score matrix alone would take 256 MiB.

## What stays live

The [CPU driver](../../bench/dictionary_memory.py) reads the explicit
`mr.memory(budget=...)` limit before allocating. It chooses the largest
query batch up to 256 that fits, or refuses if one query cannot fit. It
charges the whole backing allocations of the caller's atoms and queries,
once for shared storage. All other arrays are allocated together before
calibration, so their summed actual storage plus inputs gives the explicit
peak. The driver checks this separately from the preflight calculation.

Let N be the number of rows, V the queries, C the 32 real or 64 split
complex components per signal, T the batch size and B the bytes per stored
component. In addition to input storage the peak includes these bytes.

| Arrays | Bytes |
|---|---:|
| Grouped table | N × C × B |
| FP32 original unit directions for refinement | 4 × N × C |
| FP64 decoding norms for refinement | 8 × N |
| FP32 reciprocal original lengths | 4 × N |
| Limits and scan counters | 32 |
| Split queries and scaled copies | 8 × T × C |
| Query norms | 8 × T |
| Prefix of 16 plus first excluded candidate, each score and ID | 8 × 17 × T |
| Group decode, reused for calibration and FP32 gathers | 4 × 64 × C |
| Group scores | 4 × 64 |
| Output IDs and refinement widths | 8 × V |
| Complex or real scales and projected signals | V × (C / 8 + 4 × C) |

Grouped FP32 stores unit directions directly. It omits both refinement
arrays and retains one best candidate per query. INT8 uses one symmetric
scale per row. The common multiplier cancels when the codes are normalized,
so its retained decoder metadata is the FP64 norm of each row of codes.
The other formats round each raw component before normalization.

[Calibration](../../bench/dictionary_memory.cpp) computes the largest
direction change one row at a time, reusing the group buffer. During
[online search](../../bench/dictionary_timed.cpp), the FP32 prefix and
[second scan](dictionary-rescan.md) reuse that buffer. A 64-bit scalar
mask represents survivors. Even a complete second scan makes no further
array allocations. The selector can revisit every atom. There are zero
device transfers and zero regenerated rows, since the originals are counted
and available on CPU. The explicit limit excludes scalar locals, compiler
stack, object and allocator overhead. Linux process peaks below cover those
costs too, along with the interpreter and libraries.

## Measurements

[Raw results](data/dictionary-memory.jsonl) use the existing rotating
two-decay signal family, phase and amplitude variation and noise of 1% of
the mean absolute signal. The 16³ query volume is synthetic. Each arm ran
once in a fresh Linux child after input generation and library loading.
The 256-query arms had no explicit limit. The tight arms each had exactly
the listed number of bytes via `mr.memory`. Times are synchronous CPU wall
times. Setup includes planning, allocation, packing and calibration. The
second stage includes the full search, refinement, scaling and projection.
Treat these single observations as memory probes.

| Storage | T | Explicit bytes | Peak RSS MiB | Setup ms | Search and project ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 256 | 10,768,672 | 185.60 | 8.4 | 296.1 | 304.6 |
| FP32 | 32 | 10,650,400 | 185.48 | 7.7 | 294.7 | 302.4 |
| FP16 | 256 | 13,029,664 | 187.72 | 25.0 | 287.2 | 312.2 |
| FP16 | 32 | 12,882,720 | 187.35 | 27.7 | 510.1 | 537.9 |
| BF16 | 256 | 13,029,664 | 187.72 | 17.9 | 288.9 | 306.8 |
| BF16 | 32 | 12,882,720 | 187.59 | 20.2 | 519.3 | 539.5 |
| Three-byte | 256 | 14,078,240 | 188.72 | 15.3 | 287.2 | 302.4 |
| Three-byte | 32 | 13,931,296 | 188.59 | 16.6 | 438.4 | 455.0 |
| INT8 | 256 | 11,981,088 | 186.72 | 19.1 | 571.5 | 590.6 |
| INT8 | 32 | 11,834,144 | 186.60 | 20.5 | 549.0 | 569.5 |

All ten runs produced identical digests for IDs, scales and projections.
Each INT8 run rescanned 47 queries and scored 549 additional FP32 groups.
The other compact runs resolved the queries in the prefix. The angular
test includes empirical floating-point slack. Agreement on this fixture
does not establish general FP32 equivalence.

## Public calibration

The final two records exercise [tune_dictionary](../../src/mrlang/_tune_dictionary.py)
separately with one match and one projection. Its budget covers the
selected table's retained storage. Both unrestricted and 2,162,688-byte
calibrations built an ordinary reference retaining 25,709,056 bytes,
including source atoms. Both selected a compact table retaining 2,162,688
bytes in addition to the caller's 5,242,880 input bytes. Two of 4,096
labels changed under the explicit 25% allowance. This approximate policy
has no FP32 rerank.

The two calibrations took 3.97 and 3.78 seconds. Process peaks reached
290.40 and 290.54 MiB, respectively, about 117 MiB above pre-calibration
high water. **The public retained budget cannot cap calibration RSS.**
The guarded refinement experiment has its own explicit array budget.
This evidence covers CPU selection and refinement. Whole reconstruction
budgets, device transfers and hardware-specific speed remain separate.

## Reproduction

The [tests](../../bench/test_dictionary_memory.py) count allocations,
compare to a streamed FP64 reference, exercise a 64-way tie, validate
partial batches and shared storage, and check refusal one byte short.
The native fixture requires contiguous, finite, nonzero CPU signals, 32
coefficients, complete groups of 64 atoms and moderate query amplitudes.
Run on Linux with CPU formula support, PyTorch and g++ supporting
`_Float16`. The recorded machine used a Xeon Platinum 8573C and one thread.

```sh
export OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests
python -m bench.dictionary_memory
python -m pytest -q bench/test_dictionary_memory.py bench/test_dictionary_{timed,three_rescore,adaptive,tiles,rescore,int8}.py src/tests/test_tune_dictionary.py
```
