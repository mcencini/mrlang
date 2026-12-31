# Bounding CPU SENSE map setup storage (#254 M2)

Tiling [byte-scale fitting](cg-map-byte.md) and error measurement
reduced the peak tracked tensor storage for four 256 × 256 maps from
18,972,676 to **4,882,436 bytes** with 2,048 sites per tile. The same
1,146,916-byte map payload remained after setup. These counts describe
the setup path separately from [right-hand-side reuse](cg-map-batch.md).

## Preserve the fitted representation

The [optional packing path](../../bench/cg_map_formats.py) takes one
global minimum and maximum of the original FP32 components. It chooses
the same power of two as full packing. For each tile, fit complete
16-component blocks and copy codes and scale bytes directly into the
final arrays. Tile lengths are positive multiples of eight complex
sites per coil. A shorter last tile can hold any whole number of blocks.

Decode one tile across all coils to measure per-site error and maximum
coil norms. This avoids full decoded and complex128 map copies.
The full spatial error grid remains live until the global maximum
determines the rounding scale. The source maps, output codes and
per-site error storage still grow with grid size. Only the fit and
decode temporaries are bounded by tile length and coil count.

Across the measured sizes and seeds, both tile choices matched the
full path exactly on integer codes, scale bytes, shared unit, error
grid and all scalar metadata. Focused tests also compare normal
products with zeros, nonuniform scales and a short final tile.

## CPU measurements

[Raw rows](data/cg-map-setup.jsonl) cover four coils, seeds 254 and
255 and a binary mask. Each cell gives peak bytes and median setup
milliseconds across six runs, with three rotating orders per seed.

| Grid | Full | 2,048 sites | 8,192 sites |
|---|---:|---:|---:|
| 64 × 64 | 1,185,796 / 57.3 | 728,076 / 37.8 | 1,253,388 / 25.6 |
| 128 × 128 | 4,743,172 / 135.6 | 1,417,220 / 142.7 | 2,912,268 / 160.2 |
| 256 × 256 | 18,972,676 / 974.5 | 4,882,436 / 670.1 | 5,668,868 / 492.1 |

At 64 × 64 the larger tile spans the whole image and adds a staging
copy, exceeding the original peak. Both tiled runs took longer on
128 × 128. Timing varied considerably. The experiment establishes
no general latency benefit.

The [driver](../../bench/cg_map_setup.py) measures time separately
from memory. In the memory pass, PyTorch dispatch observes returned
tensor storages, drops expired weak references and counts each
storage once across views. Inputs include the source maps and mask.
At 256 × 256 those account for 2,162,688 bytes. The counter excludes
operation-internal scratch, allocator caches, Python objects, the
independent reference and unrelated tensors. The payload convention
also charges 32 bytes for four scalar values. The reported peak
covers only visible live tensor storage. Timings
exclude generating inputs and verifying equivalence.

This CPU benchmark requires PyTorch and no native solver build.
Production behavior is unchanged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_setup
python -m unittest bench.test_cg_map_setup bench.test_cg_map_byte
```
