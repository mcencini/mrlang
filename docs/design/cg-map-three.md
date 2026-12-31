# Three-byte components for CPU SENSE maps (#254 M2)

All 24 development systems met the 1% relative image target with a
6,432-byte map cap. The [previous selector](cg-map-reuse.md) required
8,192 bytes on 12 of them. With a three-byte option, those 12 now
use E8M15 and the others keep FP16. Mean selected map cost fell from
6,288 to 5,408 bytes, 34% below uniform FP32.

## Storage and admission

The [CPU benchmark](../../bench/cg_map_formats.py) keeps the FP32 sign,
eight exponent bits and fifteen fraction bits, as in the
[three-byte dictionary](../../bench/dictionary_three.py). It rounds to
nearest with ties to even and rejects nonfinite inputs and overflow.
It discards the low byte of each rounded component. On little-endian
CPUs the decoder copies three bytes and zeros the fourth directly
in borrowed FFT storage. Arithmetic stays FP32.

For four 16 × 16 complex maps, codes take 6,144 bytes. A 256-byte
error grid and four eight-byte scalars bring the total to 6,432.
A dedicated coil buffer would raise it to 8,480 and erase the saving.
The cap covers retained map storage during solves. Packing still
requires the original maps and temporary copies. Signals, FFT arrays,
solver workspaces and diagnostics remain outside this cap.

The [selector](../../bench/cg_map_choice.py) tries formats by increasing
storage. E8M15 follows both half formats and FP32 exceeds this cap.
The same [pre-solve check](cg-map-prune.md) and [spatial estimate](cg-image.md)
apply. The dense audit runs after selection. The estimate assumes
exact arithmetic and the empirical audit covers these fixtures alone.

## Accuracy and work

[Raw rows](data/cg-map-three.jsonl) match the same systems at 1% in
the [earlier replay](data/cg-map-reuse.jsonl). Each group has 12 systems.
Counts include failed attempts and selection checks.

| Selected format | Bytes | Maximum estimate | Maximum measured error | Normal products | Extra adjoints |
|---|---:|---:|---:|---:|---:|
| FP16, both runs | 4,384 | 0.1513% | 0.0399% | 201 | 36 |
| Previous FP32 fallback | 8,192 | 0.1007% | 0.00165% | 1,085 | 48 |
| E8M15 replacement | 6,432 | 0.5048% | 0.0554% | 1,157 | 60 |

The new option increases both error and work on the fallback group.
These results support storage savings at a fixed target. They establish
no latency benefit or general guarantee against refusal.

Run with native CPU CG and encoding support from 07c02113 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_three
python -m unittest bench.test_cg_map_three bench.test_cg_map_reuse bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
