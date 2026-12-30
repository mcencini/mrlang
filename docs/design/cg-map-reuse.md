# Borrowing FFT storage for compact SENSE maps (#254 M2)

The [CPU operator](../../bench/cg_map_formats.py) can release its
dedicated decode buffer altogether. At 1% relative image tolerance,
the same 12 of 24 systems qualified for FP16 with a 4,384-byte map
cap as with 6,432 bytes. With FP32 fallback available, the average
selected map cost fell from 7,312 to 6,288 bytes. Half the systems
still needed 8,192 bytes.

## Workspace lifetime

* Before the forward FFT, decode each coil into its own slice of the
  image stack. Multiply in place by the input image. The original
  stack allocation already provided this space.
* After the out-of-place inverse FFT, the private masked and shifted
  input is dead. Decode each map into its first coil, conjugate in
  place and accumulate against the corresponding inverse image.
  Neither operation borrows caller storage.
* Charge zero additional decode bytes only on this path. Keep the
  [previous layout](cg-map-formats.md) as the control. The cap still
  charges codes, scales, error grid and scalars. Checks include actual
  retained storage sizes, source expiry before compact solves and
  release of packed storage between retries.

This saves one complex64 image (2,048 bytes here) throughout each
compact solve. FFT arrays, signals, solver workspaces, diagnostics and
initial packing remain outside the map cap. The change concerns live
map storage only. Process RSS includes allocator caching and audits.

## Paired CPU replay

[Raw rows](data/cg-map-reuse.jsonl) cover the same 24 development
systems per row of this table. The [pre-solve check](cg-map-prune.md)
ran on both sides. The compact caps decreased by exactly one coil.
FP32 needs no decode space so its cap stayed fixed.

| Previous bytes | New bytes | Target | Accepted | Refused |
|---:|---:|---:|---|---:|
| 4,400 | 2,352 | 5% | 12 coil INT8 | 12 |
| 4,896 | 2,848 | 3% | 1 coil INT8, 8 block INT8 | 15 |
| 6,432 | 4,384 | 1% | 12 FP16 | 12 |
| 8,192 | 8,192 | 1% | 12 FP16, 12 FP32 | 0 |

All 96 decisions, bounds, product counts and dense image audits
matched exactly. The focused unit test also checks repeated forward,
adjoint and normal products and input immutability. Contiguous inputs
matched exactly on this CPU. Transposed inputs differed by up to
1.23e-7 absolute in a separate check, so the test allows small FP32
rounding differences there. This experiment makes no speed claim.

Run with native CPU CG and encoding support from 78dabbe1 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_reuse
python -m unittest bench.test_cg_map_reuse bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
