# Code that fits the card and the processor

What a CPU gains by vector instructions a card gains elsewhere: its 32 threads
of a warp already are the lanes, and what is left inside a thread is how many
instructions a number takes. This page says what the kernels do there, how the
machine is recognised when they run, and which sizes are found on it.

## Inside a thread

Read in the machine code (`nvcc -cubin`, `nvdisasm`), sm_86, 24 of the 708 line
kernels, instructions before and after:

| | before | after |
| --- | --- | --- |
| reads of the card's memory | 4,208 | 2,907 |
| writes to it | 508 | 255 |
| reads of a block's shared memory | 27,697 | 18,403 |
| writes to it | 14,811 | 8,018 |
| reads and writes of spilled arrays | 12,976 | 11,870 |

These are counts in the code, not times. No card has run it yet.

- **A complex number is one 64-bit access.** `cplx` (`transform.h`) is aligned
  to 8 bytes on a card, as `float2` is, and only there: the CPU's layout is
  unchanged. Before, each half had an instruction and an address of its own.
  A pair of bfloat16 is one 32-bit word (`pair_of`, `lines.cuh`).
- **The plain kernels likewise.** `mri-paired-accesses` (`DevicePasses.cpp`)
  turns loads and stores of `complex<f32>` in the kernel's arguments into
  `vector<2xf32>`; a kernel's own stack is left alone, as it need not be aligned.
- **A product joins the sum it goes into** (`fma`). LLVM marks each operation as
  rounded by itself (`mul.rn`, `add.rn`), which the driver's compiler respects,
  so the plain kernels had no `fma` at all. `--nvptx-fma-level=1` leaves the mark
  out. Results differ from before in the last bit. The signal models keep the
  products they join by themselves (`LowerEPG.cpp`).
- **The matrix in the middle is in registers.** The number of coefficients is
  chosen outside the loop over frequencies (`middle_of`), for 2 to 8 of them. As
  an index read inside it, it made the values an array in the card's memory.

What is left of the arrays is the direct transform of an odd factor other than 3
and 5 (`odd_forward<0>`). Code of its own for 7 and 9 would add a tenth to every
kernel; whether it is worth it is a question to the card.

## Which machine

- **CPU:** every library is built per instruction level (x86-64, -v3 with AVX2,
  -v4 with AVX-512) and `cpu_level()` picks the newest the processor runs when
  the first is loaded. ARM has one level, which includes NEON.
- **Cards:** our own kernels are PTX for sm_60, compiled by the driver for the
  card it finds: any from Pascal on, those not made yet among them. Kernels with
  cuFFTDx inside (`lines_fast_cuda.so`, `paired_cuda.so`) are machine code for the
  architectures they were built for, and say which (`mrlang_lines_archs`,
  `mrlang_cuda_paired_archs`). Such code runs on later members of its generation
  only. `_runtime.runs_on_card` asks before either library is considered, and
  other cards take the generated kernels. Before, a normal operator of
  192^3 ended in an error on an A100 or an H100.

## Which blocks

How many threads a block has and how many lines lie side by side in it depends on
the card's registers and shared memory, on the length, and on how many lines
there are for each processor. The rule in `lines.cuh` (`threads_for`, `tile_of`,
`spread`) was read off an RTX 4060 and an A40. Now it is where the search starts:

1. A pass asks `found()` (`support.cu`) for the blocks of its launch: its kind,
   length, coefficients and the lines a processor has as a power of two. From 64
   lines on they count as the same. An unknown launch runs by the rule and is
   noted.
2. After the kernel, `_choices.blocks` takes the notes. `mrlang_lines_try`
   (`trial.cu`) runs one such pass on zeros in the scratch memory the kernel has
   just used, so nothing is added to the peak. First the lines are chosen, then
   the threads, among 12 ways or fewer.
3. `_choices.pick` times them and keeps the winner as wisdom, as it does for every
   other choice. The rule stays unless another is 3 % faster.

The answer does not change with the blocks, to the last bit: the arithmetic is the
same and only shared out differently (`tests/test_card_blocks.py`, which runs the
card's code with a CPU thread for each of its threads). With `MRLANG_WISDOM=0`, in a
process group without wisdom, and while `tune_lines` has set something by hand,
the rule holds.

FFTW times its codelets for each length in the same way. Nothing is compiled on
the user's machine.

### The kernels without shared memory

The plain kernels and the signal models are a loop over elements or voxels, a
thread each. The size of a block changes neither the answer nor the work, only
how many threads a processor can hold: it has 65,536 registers and takes whole
blocks. A model of 176 registers has room for 11 warps of 32 threads; blocks of
128 threads use 8 of them, blocks of 64 use 10. How many registers a kernel takes
is decided by the driver's compiler, for each card anew, so it is asked there:

- `mri-blocks-at-launch` (`DevicePasses.cpp`) makes a kernel read the size of its
  block instead of holding it as a number.
- `mrlang_cuda_launch_tiled` (`driver.c`) asks the driver for the kernel's
  registers and the card's processors, once a kernel, and picks the largest block
  that fills at least nine tenths of what is possible. Blocks are halved while
  there are fewer than two and a half to a processor, as in the line kernels.

No timing is needed for that. `MRLANG_BLOCK=64` sets a size by hand, to compare.
On sm_86 (from `ptxas -v`) the plain kernels take 40 registers or fewer, and
blocks of 256 already fill it: they change for small images only. Of 1,020
signal models 134 run with 12 to 25 % more threads at once. Whether they are as
much faster is for a card to say.

The hand-written kernels of the priors, solvers and networks take 24 to 72
registers for the most part, where the size of a block makes no difference
either, and cuFINUFFT's were compared by hand on the A40. cuFFTDx has its own.
