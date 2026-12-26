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

### Fewer trips through shared memory

cuFFTDx does a line of 256 in two steps of 16 values, all held in a thread's
registers. Ours took 4, 4 and 16, and read even the fixed turns inside a step
from the table. Now a power of two is split into as few steps of up to 16 values
as there are (`passes_of` in `transform.h`), a step's own turns are numbers in
the code, and of the turns between steps only the first, second, fourth and
eighth power are read. Reads and writes of shared memory for each value, the
transform alone:

| length | before | after |
| --- | --- | --- |
| 128 | 7.6 | 4.4 |
| 192 | 8.2 | 7.0 |
| 256 | 8.1 | 4.3 |
| 384 | 10.3 | 7.0 |
| 512 | 10.1 | 6.8 |

The frequencies come out in the same order, so nothing around the transform
changes, and a kernel's code grows by 3 %. Taking the factor 3 together with two
steps (192 = 12 x 16, two trips and not three) was written and works, but with
its relatives for 384 and 320 it makes a kernel's code half as large again: not
in.

**Tried and left out: the step of two of a zero-filled line where it is read and
written** (7bd08652, 2026-12-26). A line of 512 with 256 filled is 2 x 16 x 16, and its
step of two is a pass of its own from the tile to the tile. Done on the way in and out it
saves two trips and two synchronisations there and back; the pass that mixes
coefficients also asked for four values at a time and not for one after the other. A40,
before / after: the CG iteration on a stack of stars, rank 4, 54.7 / 53.3 ms (the middle
pass 21.5 / 20.4), radial 256^3 33.2 / 33.2, radial 192^3 rank 4 65.8 / 66.5, CG on
Cartesian lines 15.2 / 15.4. Not worth 3 % more code. What that middle pass takes beside
its bytes (336 us a launch; 186 at the memory's full speed, 236 without the transform)
is neither trips through shared memory nor waiting for one coefficient after another.

Nor do other sizes help there: threads from 128 to 512 and 4, 8 or 16 lines are at best
as fast as the rule. The last pass goes through the coils in 256 large blocks, which
looked like too few for the card's 84 processors; but with 3, 4, 5 and 6 coils, which make
640, 512, 384 and 256 blocks, it takes 2.6, 2.8, 2.7 and 2.5 ms a coil. An iteration takes
7 to 9 ms a coil from 3 coils to 10 (`bench/by_kernel.py cg-stack-128x256x256-c6-r4 --coils 3`).

### Odd factors

310, 432 and 496 have a factor of 31 or 27. Its stage kept the values in an
array indexed at run time, which a card puts into its own slow memory. The
thread that wrote `rigid.cu` (now `turns.cuh`) found a pass at 496 took 0.96 ms that way and 0.6
with the values in registers. There every factor is written out by itself, which
in 700 kernels would be too much code. `odd<0>` writes out the loop over the
values and leaves it at the factor's half: one piece of code for all, no array.

The kernels are held to 96 registers a thread for it (`MRLANG_REGISTERS`).

### Two kinds of kernel

cuFFTDx was still ahead on the A40: a rank 4 Toeplitz normal took 79.5 ms against
70.9 at 192^3 and 92.9 against 70.3 at 256^3, with the same peak memory (3.2 to
3.5 GB, 7.2 to 7.4 GB). Its lines are 384 and 512 long. The machine code of both,
compiled for the A40, side by side:

| | ours | cuFFTDx |
| --- | --- | --- |
| registers a thread, passes along outer axes | 96 | 48 (384), 40 (512) |
| registers a thread, the innermost pass | 96 | 59 to 72 |
| threads a processor keeps under way, 384 | 512 | 768 |
| threads a processor keeps under way, 512 | 512 | 1,024 |
| the innermost pass loads into | shared memory, then registers | registers |
| the transform's table | read into shared memory by every block | not in shared memory |

A processor waits for the card's memory with as many threads as it can hold, so
the first rows weigh most. At 256^3 our passes take as long with their transforms
left out (71.1 ms) as cuFFTDx's do with them. The other two are smaller: two more
accesses to shared memory a value, of about nine, and one read of the table for
eight of the data (four in the innermost pass), nearly always from the card's cache.

Our 96 registers come from the stage for factors up to 31, which every kernel
carried whatever its length. Now a kernel exists twice: `Light`, for powers of
two times 3, 5, 7 or two of these, has no such stage and needs 64 registers with
nothing kept in the card's memory; `Heavy` takes the other lengths. The library
doubles (56 to 108 MB, 8 packed with xz).

A third, `Wide`, takes lengths with a factor of 11 or 13 (176, 208, 220, 416), at 64
registers too, with some 20 trips to the stack. Six units are 9 % larger packed for it.

Two other ways were timed on the A40 (ms, by the rule, the same peak within 20 MiB):

| case | one kernel, 64 registers | two kinds | straight into registers | cuFFTDx |
| --- | --- | --- | --- | --- |
| rank 4 Toeplitz, 192^3, 4 coils (3.2 GB) | 79.5 | 73.4 | 68.4 | 71.1 |
| rank 4 Toeplitz, 256^3, 2 coils (7.2 GB) | 84.5 | 79.5 | 77.3 | 70.3 |
| Cartesian, 192^3, 8 coils (1.0 GB) | | 16.3 | 16.8 | |
| subspace, 192^3, 8 coils (3.1 GB) | | 53.6 | 55.7 | |
| Cartesian, 32 x 432 x 496, 8 coils (1.0 GB) | 19.0 | 16.3 | | |
| subspace, 32 x 432 x 496, 8 coils (3.0 GB) | 70.6 | 61.0 | 61.0 | |

One kernel held to 64 keeps values of the factors above 7 in the card's memory and
is slower everywhere. Straight into registers, 384 as 6 8 8, saves two accesses to
shared memory a value at each end of a pass, but the library is 85 MB packed. It is
taken out again: the queue of a warp's threads at one bank of shared memory, which
their order in the middle pass caused, was the larger loss, and without it the two
kinds take 67.7 and 72.5 ms.

Counted again over 24 kernels: reads and writes of arrays and spills 10,751
before both changes, 1,825 after. What is left is the matrix of nine or more
coefficients.

### In the card's cache

The passes over a volume wait for the slow memory, which hides what the transform
itself costs. In the cache it shows. A transform by itself on an A40, 5 MiB of lines, us a
launch (an empty one takes 1.9):

| | rows 256 | rows 512 | columns 256 | columns 512 |
| --- | --- | --- | --- | --- |
| before | 9.6 | 11.6 | | |
| the frequencies' order by the card's bit reversal | 7.1 | 8.9 | 7.4 | 9.0 |
| straight between cache and registers | 5.8 | 8.0 | 5.9 | 7.3 |
| the same, length known to the compiler | 5.1 | 6.5 | 5.1 | 6.2 |
| cuFFTDx | 5.5 | 5.4 | 9.5 | 17.6 |
| cuFFT | 5.0 | 5.2 | | |

The order of the frequencies was found bit by bit, some five instructions a bit. The
bit reversal is one, and every kernel has it. Straight ends (`straight.h`) and lengths in
the code are for the planes in the cache only (`planes-in-cache.md`): a volume gains
nothing from the first (above).

Two blocks that meet at a counter wait 0.8 to 1.05 us each time.

## Which machine

- **CPU:** every library is built per instruction level (x86-64, -v3 with AVX2,
  -v4 with AVX-512) and `cpu_level()` picks the newest the processor runs when
  the first is loaded. ARM has one level, which includes NEON.
- **Cards:** our own kernels are PTX for sm_60, compiled by the driver for the
  card it finds: any from Pascal on, those not made yet among them. Kernels with
  cuFFTDx inside (`lines_fast_cuda.so`) are machine code for the
  architectures they were built for, and say which (`mrlang_lines_archs`).
  Such code runs on later members of its generation
  only. `_runtime.runs_on_card` asks before the library is considered, and
  other cards take the generated kernels. Before, a normal operator of
  192^3 ended in an error on an A100 or an H100.

## Which blocks

How many threads a block has and how many lines lie side by side in it depends on
the card's registers and shared memory, on the length, and on how many lines
there are for each processor. The rule in `lines.cuh` (`threads_for`, `tile_of`,
`spread`) was read off an RTX 4060 and an A40. With `MRLANG_FIND_BLOCKS=1` it is where
a search starts (off by default, see the table):

1. A pass that is about to launch makes a `Launch` (`lines.cuh`), which asks
   `found()` (`support.cu`) for its blocks. The launch is known by its kernel, its
   direction and its sizes. A new one runs by the rule and is noted, and
   `_choices.hear` looks it up in the wisdom.
2. If nothing is known, the next launches of the solve are the trials. Two marks
   (`cudaEvent`) around each give its time on the card. They are read when they
   have arrived; nothing waits for them, and while the card is behind the best
   blocks so far run, untimed.
3. `climb.h` picks what to try: twice and half the lines, then 64 threads more and
   fewer, each way for as long as it gets faster. A way runs in turns with the best
   so far, four launches each, the least time counts, and it has to be 3 % faster.
   Launches under 20 us keep the rule. What is left at the end is timed against the
   rule once more, and has to be 3 % faster there too.
4. What was found goes into the wisdom, as every other choice does.

The answer does not change with the blocks, to the last bit: the arithmetic is the
same and only shared out differently (`tests/test_card_blocks.py`, which runs the
card's code with a CPU thread for each of its threads). So the solve is right while
it tries, and nothing is run or held besides it. With `MRLANG_WISDOM=0`, in a
process group without wisdom, and while `tune_lines` has set something by hand,
the rule holds.

On an A40, median ms by the rule and as found, with the same memory and bits:

| normal operator | rule | found | whole card, MiB |
|---|---|---|---|
| Cartesian 192^3, 8 coils, rank 4 | 56.80 | 55.16 | 1912 |
| Cartesian 192^3, 8 coils, two runs | 9.56, 10.10 | 9.40, 9.79 | 966 |
| Toeplitz 192^3, 4 coils, two runs | 16.16, 16.24 | 15.97, 16.01 | 990 |
| the same, rank 4, our transform | 66.90 | 66.22 | 2936 |
| Toeplitz 128^3 and 256^3, rank 1 and 4; 32 x 432 x 496, rank 4; 512^2, 64 coils, rank 4 | | within 0.1 % | |
| Cartesian 32 x 432 x 496, 8 coils, two runs | 8.77, 8.78 | 8.84, 8.84 | 954 |

The last row loses 0.7 %, both times: a pass of length 32 is faster by itself with the
blocks found (0.38 to 0.30 ms) and the whole is not. Why is not known. One to three
percent in some cases does not pay for a loss in another, so the search stays off
unless it is asked for. It takes some 10 to 300 applications, which are slower meanwhile.

Trials on a likeness came first: one pass on zeros in the scratch memory. They
chose worse than the rule on an A40: 256^3 went from 35.5 to 40.7 ms, 128^3 from 4.28 to
4.69, 128^3 with rank 4 from 18.7 to 20.8. The time of the first way held the clearing
of the scratch memory, so the rule could not win, and the lines were full, where
those of a Toeplitz pass are half empty. A pass is its own best likeness.

FFTW times its codelets for each length in the same way. Nothing is compiled on
the user's machine.

### The kernels without shared memory

The plain kernels and the signal models are a loop over elements or voxels, a
thread each. The size of a block changes neither the answer nor the work, only
how many threads a processor can hold: it has 65,536 registers, takes whole
blocks and keeps track of so many warps and blocks (48 and 16 on an A40, 64 and
32 on an A100, 48 and 24 on an RTX 4090; `fitted.h`, after the CUDA programming
guide). A model of 176 registers has room for 11 warps of 32 threads; blocks of
128 threads use 8 of them, blocks of 64 use 10. How many registers a kernel takes
is decided by the driver's compiler, for each card anew, so it is asked there:

- `mri-blocks-at-launch` (`DevicePasses.cpp`) makes a kernel read the size of its
  block instead of holding it as a number.
- `mrlang_cuda_launch_tiled` (`driver.c`) asks the driver for the kernel's
  registers and for the card's generation and processors, once a kernel, and picks the largest block
  that fills at least nine tenths of what is possible. Blocks are halved while
  there are fewer than two and a half to a processor, as in the line kernels.

No timing is needed for that. `MRLANG_BLOCK=64` sets a size by hand, to compare.
On sm_86 (from `ptxas -v`) the plain kernels take 40 registers or fewer, and
blocks of 256 already fill it: they change for small images only. Of 1,020
signal models 134 run with 12 to 25 % more threads at once. Whether they are as
much faster is for a card to say.

The hand-written kernels were read the same way (`Fitted` in `fitted.h` is the
same rule for them). Most take 24 to 48 registers and fill the card as they are.
Three kinds did not, and now ask:

| on an A40 | registers | before | now |
|---|---|---|---|
| signal models backwards, one and two pools | 136 to 176 | 8 or 12 warps of 128-thread blocks | 10 or 14 |
| overlapping low rank: products along a row, and writing | 40 to 48 | 32 warps: 16 blocks of 64 | 48 or 40: blocks of 128, where rows are long enough |
| overlapping low rank: 3 and 4 contrasts, eigenvalues | 136 to 174 | 8 or 12 warps | 10 or 14 |

These are counts too, not times. The first and the third sum over warps, so the
answers stay; blocks of 128 along a row also read fewer entries twice. The
solvers sum over blocks and stay at 256 threads, and cuFINUFFT's blocks were
compared by hand on the A40. cuFFTDx has its own.

## On a processor

**The instruction set.** Every CPU library, generated or written by hand, is built
three times on x86-64: for any processor, for AVX2 with FMA and F16C
(`x86-64-v3`), and for AVX-512 (`x86-64-v4`). `_runtime.cpu_level` picks once for
all of them, from what PyTorch reads of the processor (`MRLANG_CPU_LEVEL`
overrides). The one exception is the runtime library with DUCC0's transform, whose
AVX-512 file is the AVX2 one, as it is written for eight numbers at a time. ARM
Linux (`armv8-a`) and Apple have one level each, which includes NEON. The hot loops
were sampled while they ran (`perf`, Xeon with AVX-512). Signal models, exchanging
pools and motion spend 57 to 95 % of their samples in 512-bit instructions, the rest
in addresses and loops; locally low rank mostly waits for memory, as a block's
voxels are far apart. Wider
registers for the plain kernels, which LLVM keeps mostly at 256 bits, gave nothing.

**What was not vector code**, 4 threads, before and after:

| | ms | peak, MiB |
| --- | --- | --- |
| soft threshold by itself, 4 x 128 x 128 x 96 | 31 to 6 | 74 to 0 beside the image |
| the same with the 4 contrasts shrunk together | 412 to 3 | 0, 0 |

PyTorch takes a norm along an outer axis one number at a time; a prior called by
itself now takes the solvers' own loop (`mrlang_cpu_shrink`). The wavelet
also collected the lines of its last axis number by number; its lines are the
compiler's by now. Pulses in double precision still run a point at a time.

**Threads.** A loop of a generated kernel gave each thread one equal part, and every
loop waited for the slowest core: an efficient core of a laptop, or one that another
program uses. Each part is now taken in eighths, and a thread that is through takes
from the others (`Shares` in `runtime/cpu/threads.cpp`). On a quiet machine the times
are the same. With one of 4 cores kept busy, the normal at 96^3 with 4 coefficients
took 161 ms instead of 314 (median), flat images with 4 coefficients 47 instead of
102, other forms 0 to 25 % less. The memory is the same. The parts do not depend on
each other, so the answers have the same bits.

**Caches.** A tile of lines may hold 64 KiB to 1.5 MiB without a difference, so its
256 KiB are fixed. What does depend on the machine is how large an image a thread
may keep for itself, in place of all threads sharing each pass: with several
coefficients that pays up to its share of the last cache, which is now asked of the
system (`runtime/common/caches.h`; the planner asks the same function). It was
2.5 MiB, which is still the least. 8 coils, 4 coefficients, 4 threads, 266 MiB of last
cache, median ms and peak MiB of the process:

| | before | after |
| --- | --- | --- |
| 320 x 320 | 25.8, 348 | 16.7, 323 |
| 512 x 512 | 119, 424 | 65, 400 |
| 1024 x 1024 | 554, 782 | 388, 719 |

With one coefficient the shared passes are as fast or faster beyond 9 MiB, so nothing
changes there. None of this was timed on ARM, AMD or a processor with fast and
efficient cores.
