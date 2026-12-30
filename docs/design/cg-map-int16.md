# Fitting INT16 block scales for CPU SENSE (#254 M2)

At the 1% relative image target all 24 development systems passed
the dense audit with a **4,896-byte map cap**. The earlier
[three-byte option](cg-map-three.md) needed 6,432 bytes. Mean
selected storage fell from 5,408 to 4,516 bytes, 45% below uniform
FP32. Maximum observed error rose from 0.0554% to 0.192%.

## Equal-storage comparison

The [selector](../../bench/cg_map_int16.py) checks the cheaper
representations first, including FP16 and BF16 at 4,384 bytes.
A signed INT16 code per real component plus one FP32 scale per coil
costs 4,400 bytes including the error envelope. For remaining systems,
one scale per 16 consecutive real components costs 4,896 bytes.
Both paths use [borrowed FFT storage](cg-map-reuse.md) and FP32
arithmetic. The cap excludes source and packing temporaries,
signals, solver and FFT workspaces and diagnostics.

The control divides each block's largest absolute component by
32,767. The fitted variant also tries that scale multiplied by
$1+k/8192$ for $k=1,\ldots,32$. This changes rounding positions
without shrinking the representable range. Choose independently
per block by minimum sum of squared differences from the original
components after actual FP32 decode. Break ties in favor of the
smaller scale. Zero blocks use scale one. This search costs extra
packing work without extra retained state. It cannot increase that
block's measured squared error, but it can increase individual errors.
The [spatial estimate](cg-image.md) still gates each solution.

[Paired replay](data/cg-map-int16.jsonl) on the same 24 development
systems. The peak-scale control admitted 18. Its remaining six block
estimates ranged from 1.000117% to 1.166%, exceeding the unchanged
target. These refusals describe the estimate alone. Fitting the
scales admitted all six. Results for the fitted policy follow.

| Selected format | Cases | Map bytes | Maximum estimate | Maximum measured error |
|---|---:|---:|---:|---:|
| FP16 | 12 | 4,384 | 0.1513% | 0.0399% |
| Coil INT16 | 6 | 4,400 | 0.7518% | 0.1919% |
| Fitted block INT16 | 6 | 4,896 | 0.8949% | 0.0020% |

Both variants used 1,513 normal products and 102 extra screening
adjoints including failed attempts. The earlier three-byte replay
used 1,358 and 96. This comparison concerns storage at a fixed
target. It does not establish a speed benefit. These development
cases also informed the scale search design.

Run with native CPU CG and encoding support from 88105751 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_int16
python -m unittest bench.test_cg_map_int16 bench.test_cg_map_three bench.test_cg_map_reuse bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard bench.test_toeplitz_int8
```
