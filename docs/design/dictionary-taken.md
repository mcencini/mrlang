# Exact storage for selected dictionary atoms

After finding a match, the formula needs the selected atom for scaling and
projection. For complex atoms this lookup retained a second copy of the
normalized dictionary as rows of FP64 real parts followed by imaginary parts.
The dictionary already owns immutable complex128 normalized rows. Its three
lookup formulas now identify that exact tensor to the reader. A different
tensor, even with equal values, or a slice of oversized storage takes the old
snapshot path. The identity check happens before detaching the tensor.

A real view with shape `(N, K, 2)` gives the table cache a distinct key from
ordinary rank-two lookup tables. On CPU the packer writes straight into the
existing FP32 layout, real parts then imaginary parts and padding to a multiple
of four. The arithmetic, search and stored input atoms stay unchanged. Double
precision still uses the original normalized rows. This addresses retained
host storage only. It leaves compressed execution and accelerator validation open.

## CPU check

Run `taskset -c 2 python src/tests/bench_dictionary_taken.py` with the CPU
modules installed. The [records](data/dictionary-taken.jsonl) cover one thread,
64 complex64 voxels, seed 254 and fresh dictionaries in control, shared, shared,
control order. Both use the same search-row compaction. The control suppresses
the ownership hint. Indices, scales and projections had to match exactly.

| Input rows | K | Separate bytes | Shared bytes | Saved bytes |
|---|---:|---:|---:|---:|
| 37,000 real | 5 | 5,941,056 | 5,941,056 | 0 |
| 37,000 complex | 5 | 13,208,256 | 10,248,256 | 2,960,000 |
| 37,000 complex | 10 | 24,782,656 | 18,862,656 | 5,920,000 |
| 300,000 complex | 5 | 107,034,880 | 83,034,880 | 24,000,000 |

Counts deduplicate underlying tensor storage for atoms, normalization and
the host and native tables retained after matching and projection. The saving
is exactly 16 bytes per complex entry for these inputs. The process high-water
mark is cumulative and timings vary across runs. Neither demonstrates a peak
RSS or latency improvement. The focused tests additionally check padded and
unpadded layout bits, projection gradients and snapshot isolation.
