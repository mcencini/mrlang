# Do odd shot lengths always fail?

No. In the [A40 report](https://github.com/mcencini/mrlang/issues/412#issuecomment-8215556711)
for #727, the trial declined all 23 odd lengths with status 1 and
accepted 38 even lengths. In a separate CPU control, the generated
acquired-line entry points accepted **20 odd and 10 even calls**.
For this family a parity filter would discard valid calls. Testing
whether the specific call can write its result, as in #727, handles
that distinction.

## Control

The host emulator runs generated C++ directly, bypassing Python trial
selection. The full-map fixture from `test_lined_on_host.product` has
three coils, an 8 × 18 × 37 volume, and either a transform or a 3 × 8
mixing matrix across the first dimension. Keep each generated form
fixed and shorten the place and weight tables together to 19, 20 and
21 rows. Forward and adjoint calls use either packed lines or a slice
with three spare rows on each side per coil. The normal has no external
line buffer and runs once per length and form.

The maximum relative error was 1.94e-7 against the explicit reference
and its autograd adjoint (unused rows zeroed), below the 2e-6 threshold.
All returned 0 and preserved inputs and padding. For each of the 24
forward and adjoint calls, shortening the line tensor by one row while
keeping both tables fixed returned 1 and left the target unchanged.

The extent checks in `compiler/lib/Dialect/MRI/EmitLines.cpp` include
the line count against the place table and the weight length against
the place table. A refusal code alone cannot identify the failing
condition. Record the emitted symbol and each argument's shape and
strides at the first device refusal. The CPU control neither reproduces
the A40 failure nor establishes an extent mismatch there.

## Reproduction

Use a CPU installation with C++20 and `build/compiler/mrlang-opt`.
Run from the root with Python assertions enabled.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m bench.check_schedule_shot_parity
```

Columns give the mixing flag, count, operation (0 forward, 1 adjoint,
2 normal), padding, status and relative error. Negative controls use
assertions. The run used 32088181, PyTorch 2.16.0+cpu, the CPU runtime
build from #686 and an 8a35ccca compiler build with unchanged
`EmitLines.cpp`. Host emulation used -O0 and provides no device timings.

Separately, on #727 at f72167ae, the following trial tests passed on
CPU (six passed, six device skips).

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m pytest -q src/tests/test_rigid.py \
  -k 'trial_leaves_out or timed_as_its_scan or trial_of_a_shot'
```
