# Which acquired-line calls wait for their tables?

CPU control for #412, comments 8206385107 and 8206105019. The public
kernel trace for c00-39 contains two device-to-host copies with a
stream wait after each. The two paths in a shot differ.

* `_ShotLines._products` passes the shot's host `uncentred` tables to
  `_line_product` for repeated kernel execution.
* `_ShotLines._on_trial` on a card passes `_there(s)`, which moves
  those tables to the same device as the maps. A product assembled
  directly with device tables has this placement too.

In `runtime/cuda/lines/acquired.cu`, `lined_by` first needs the places
and weights on the host for `Entries`. Each device pointer makes
`Near` copy its array to the host and wait. A mixing matrix already on
the device stays there. A host matrix joins the outgoing packed data.

## Reproduction

Build `build/compiler/mrlang-opt` and the CPU runtime. With a C++20
compiler and the test dependencies installed, run from the repository root.

```sh
PYTHONPATH=src:src/tests python -m bench.check_schedule_shot_tables
PYTHONPATH=src:src/tests python -m pytest -q src/tests/test_rigid.py \
    -k trial_of_a_shot_has_all_it_reads_on_the_device
```

## Observations

The existing CPU emulator runs a generated forward kernel with full maps,
three coils, an 8 × 18 × 37 image and a 3 × 8 mixing matrix. Only the
emulator's reported pointer locations change. The probe intercepts the
runtime calls in a temporary build of `acquired.cu`. It counts explicit
stream waits and asynchronous copies in that unit only.

| Host metadata | Device to host bytes, 20 / 200 lines | Waits | Host to device bytes, 20 / 200 lines |
|---|---:|---:|---:|
| All three | 0 / 0 | 0 | 1408 / 5120 |
| None | 240 / 2400 | 2 | 1216 / 4928 |
| Places only | 160 / 1600 | 1 | 1216 / 4928 |
| Weights only | 80 / 800 | 1 | 1216 / 4928 |
| Places and weights | 0 / 0 | 0 | 1216 / 4928 |

Each line has a 4-byte place and an 8-byte weight. The matrix adds
192 bytes to the outgoing transfer when on the host. There is one
outgoing copy per call at these small sizes. Repeating the all-host
case after the other placements gives twelve calls in total. Within
each size all results were bitwise equal, with relative error below
1.4e-7 against the FFT and matrix reference. The program prints case,
host bitmask (places 1, weights 2, matrix 4), relative error, incoming
count and bytes, outgoing count and bytes, and waits.

The two readbacks are consistent with device-resident product tables.
They should be absent from a shot's kernel via `_products` and `_written`,
which passes the stored pointers. This matters when comparing trial
costs with repeated shots. A direct measurement should separate trial
and warm calls and report table placement. The emulator does not time
a card, exercise the full motion operator or establish the placement
of a particular archived run.
