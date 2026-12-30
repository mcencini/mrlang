# Where the first CPU SENSE trial fails (#254 M4)

Across **12 shifts** the [first-format estimate](cg-map-direct.md)
admitted 126 of 144 systems on its first trial at 1% and 4,516 map
bytes. It refused the remaining 18 after exhausting the cap. Every
refusal had at least one affordable solution within 1% according to
the subsequent dense audit. All 12 cases at shift 0.00025 and the six
at shift 0.0005 with sampling probability 0.5 were refused.

## Exhaustive CPU audit

[Raw rows](data/cg-map-sweep.jsonl) cover the same twelve normalized
four-coil development fixtures at shifts 0.00025, 0.0005, 0.001,
0.002, 0.005, 0.01, 0.02, 0.04, 0.05, 0.06, 0.1 and 0.25. These
are repeated measurements on the same fixtures. Measure all eight
formats per system with native CPU CG. Record the pre-solve screen
without skipping any solve. Audit all outputs against the original
dense system after measurement. All 1,047 finite estimates covered
the observed relative image error. The other 105 trials lacked a
positive denominator. This is empirical evidence on these inputs.

[Replay](../../bench/cg_map_sweep.py) applies the original screen and
acceptance rule to those 1,152 trials. The target affects admission
and ordering only. CG tolerances stay fixed. Dense errors never decide
the order or admission. The last column counts refusals where the
audit found an accurate affordable trial.

| Target | Map cap | Passed on first estimate | Passed after search | Refused despite accurate trial |
|---:|---:|---:|---:|---:|
| 0.1% | 4,516 | 85 | 85 | 44 |
| 0.1% | 6,432 | 85 | 97 | 38 |
| 0.1% | 8,192 | 85 | 126 | 18 |
| 1% | 4,516 | 126 | 126 | 18 |
| 1% | 6,432 | 126 | 136 | 8 |
| 1% | 8,192 | 126 | 144 | 0 |
| 5% | any of these | 144 | 144 | 0 |

## Which trial should follow a failure?

Try the estimated format, then the largest affordable representation,
then all remaining formats by size. At 8,192 bytes this puts FP32
second. At 6,432 it puts E8M15 second. Work counts below include
refusals. Selected bytes are means over admissions. All policies
used the same admission checks and reached the same coverage.

| Target and cap | Policy | Normal products | Screening adjoints | Mean bytes |
|---|---|---:|---:|---:|
| 1%, 8,192 | Smallest first | 9,657 | 612 | 4,753 |
| 1%, 8,192 | Fitted block first | 6,491 | 252 | 4,853 |
| 1%, 8,192 | Estimate then smallest | 6,491 | 252 | 4,809 |
| 1%, 8,192 | Estimate then largest | 5,245 | 144 | 4,932 |
| 0.1%, 8,192 | Estimate then smallest | 11,007 | 498 | 5,545 |
| 0.1%, 8,192 | Estimate then largest | 7,745 | 252 | 5,712 |

The advantage is workload dependent. At 5% with any tested cap,
smallest-first used 3,864 bytes on average versus 4,450 with the
estimate. Fitted block first needed one fewer product than the
estimate. At 0.1% even FP32 availability left 18 refusals. Improving
residual verification is worth testing before enlarging the format
set. These are replayed work counts. Packing, decode cost and latency
require separate measurement. No production policy changes.

Run with native CPU CG and encoding support from 59bdba38 plus this change.
The replay reads the archive without calling the native solver.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_sweep
python -m bench.cg_map_sweep --replay docs/design/data/cg-map-sweep.jsonl
python -m unittest bench.test_cg_map_sweep bench.test_cg_map_direct
```
