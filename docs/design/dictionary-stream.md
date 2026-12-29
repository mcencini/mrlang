# Build the compact CPU dictionary from a stream (#254 M1)

The [bench packer](../../bench/dictionary_stream.py) reads atom rows into
a reusable input buffer and rounds directly into the [compact table](dictionary-compact.md).
It does not require the entire raw dictionary in RAM. At an 8 KiB scratch
limit the 4 MiB complex source needs a read buffer of just 2,560 bytes.
Both tested limits reproduced every stored component and double row norm
of the original tensor-based packer across all 36 comparisons.

## Budgets

The retained table budget includes the final group padded to 64 rows and
one double norm per stored row. A separate construction budget covers the
raw FP32 input buffer, a double buffer for the decoded coefficients used to
compute norms, and one double reduction scalar. For C real components per
row and B buffered rows the explicit scratch is

    4 B C + 8 B C + 8 bytes.

The packer checks both budgets before reading. It chooses the largest
block that fits up to 64 rows, stopping at each group boundary. A single
row needs 392 bytes real or 776 bytes complex. Once construction returns,
this scratch is released. The [application workspace](dictionary-workspace.md)
is independent.

| Rows | Limit | Block | Read buffer | Total scratch | Full raw source |
|---|---:|---:|---:|---:|---:|
| Real | 8 KiB | 21 | 2,688 B | 8,072 B | 2 MiB |
| Real | 64 KiB | 64 | 8,192 B | 24,584 B | 2 MiB |
| Complex | 8 KiB | 10 | 2,560 B | 7,688 B | 4 MiB |
| Complex | 64 KiB | 64 | 16,384 B | 49,160 B | 4 MiB |

For example, the complex FP16 table for 16,384 rows of 32 coefficients
occupies 2,228,224 bytes including norms. With the smaller limit, explicit
table and construction buffers together use 2,235,912 bytes. This counts
tensor payloads, excluding allocator and library internals, Python and
NumPy headers, stream buffering and filesystem cache. It is not a peak RSS
measurement. The validation process also retains the source and an independent
reference table for comparison.

## Input and verification

`pack(source, count, kind, storage, budget, scratch)` expects a blocking
binary stream with `readinto`, a known row count and 32 coefficients per
row. Rows are contiguous, native-endian float32 or complex64 with interleaved
real and imaginary components. Short reads are completed without seeking.
Reading stops after exactly the requested bytes. Truncation, invalid stored
norms and a row lost to half-precision underflow raise errors. Rounding
precedes normalization, preserving the [known precision tradeoffs](dictionary-half.md).

The [archive](data/dictionary-stream.jsonl) covers random, decay and
near-duplicate fixtures in real and complex form, each packed as FP32,
FP16 and BF16 at both limits. Each record includes one elapsed construction
time from an unbuffered temporary file after writing it. The page cache
and differing read counts affect these samples. Tests also use a non-seekable
source limited to 37 bytes per read, verify trailing data and final padding,
and check one-byte budget failures before the first read.

Recorded on 05dd65f6, PyTorch 2.16.0+cpu, NumPy 2.3.5, one worker on CPU 3.
Regeneration uses the existing signal fixtures and test dependencies.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_stream
python -m unittest bench.test_dictionary_stream bench.test_dictionary_compact bench.test_dictionary_workspace
```
