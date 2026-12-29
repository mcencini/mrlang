# Streaming compact CPU queries and projections (#254 M1)

The [bench](../../bench/dictionary_queries.py) matched 513 length-32
signals under **64 KiB for all query, result and scratch tensors**. The
[resident matcher](dictionary-workspace.md) would hold 135,432 real or
268,812 complex input and result bytes alone. Both require a separate
resident [compact dictionary](dictionary-stream.md).

| Signals | Limit | Batch | Tensor bytes | Table passes |
|---|---:|---:|---:|---:|
| Real | 64 KiB | 213 | 65,532 | 3 |
| Complex | 64 KiB | 92 | 65,216 | 6 |
| Real | 256 KiB | 513 | 145,932 | 1 |
| Complex | 256 KiB | 464 | 261,632 | 2 |

The driver reads each voxel directly into a reusable buffer. The CPU loop
scores the batch and then fits each selected row. Once the fit consumes
the last coefficient of a voxel, its projection can overwrite that voxel.
This avoids a second signal buffer and a transpose. For B voxels and S
bytes per coefficient (4 or 8), the explicit storage is

    (64 + B) × (32S + 4) + B × (33S + 4) bytes.

The first term covers search scratch. The second covers the shared signal
and projection buffer, scale and int32 index. The largest fitting B is
capped at 65,536 and the signal count. This bound excludes object overhead,
allocator rounding, stack, caller buffering and OS cache. The test harness
also holds full inputs and reference outputs outside the streaming call.

## Stream contract

Pass a blocking source with readinto, a positive voxel count and three
synchronous sinks with write. Input and projected output are raw contiguous
voxel-major records of 32 native-endian float32 or complex64 values matching
the table's signal type. The first sink receives int32 indices, the second
receives one scale of the signal type per voxel and the third receives
projections. Sinks must consume the bytes before returning. Short transfers
are retried without seeking. An incomplete read, nonfinite signal or
stalled write aborts the call. Discard partial outputs on failure since
the three streams may have advanced by different amounts.

## CPU check

[36 runs](data/dictionary-queries.jsonl) cover random, decay and clustered
16,384-row tables, real and complex signals, FP32, FP16 and BF16 storage and
both budgets. Every index matched the resident implementation **at the
same storage precision**. Real fits differed slightly with the changed
memory layout. Absolute errors reached 4.77e-7 for scales and 9.54e-7 for
projections. Complex errors were zero here. Both floating outputs passed
the existing 2e-6 absolute and relative tolerances. This comparison checks
streaming, leaving quantization error relative to original FP32 unchanged
as a separate concern.

Each recorded time covers a single call including allocations and unbuffered
temporary file I/O. Fixture creation, compilation, verification and durable
storage sync are excluded. These times depend on page cache and CPU load.
Reproduce with NumPy, CPU PyTorch, the native test environment and GCC
(14.2 here), choosing an available CPU.

```sh
PYTHONPATH=.:src:src/tests OMP_NUM_THREADS=1 taskset -c 3 python -m bench.dictionary_queries
python -m unittest bench.test_dictionary_queries bench.test_dictionary_workspace
```
