# Steps on patches: one rule

Status: a design, of which the steps on a group are built on the processor
(`runtime/cpu/patches.h`) and on a card (`runtime/cuda/patches.h`). It is to replace, and delete:

| today | what it does | lines |
| --- | --- | --- |
| `low_rank.h`, `low_rank_everywhere.h`, `{cpu,cuda}/low_rank.*` | locally low rank | 2,281 |
| `similar.h`, `{cpu,cuda}/similar.*` | low rank among similar patches | 1,265 |
| `block_transform.h`, `{cpu,cuda}/block_transform.*` (now `block_steps`) | sparse coefficients of blocks | 585 |

## The three are one

Each takes groups of patches out of an image, does something to every group alike, and puts
the result back. They differ in three choices, and share all else.

1. **Where the patches lie.** A grid of blocks with a shift, a side and a window (`blocks.h`),
   and for each block the places of `K` patches, found before. Locally low rank is `K = 1` and
   no search.
2. **What is done to a group**, an array of `K` patches x `L` joint entries x `V` voxels.
3. **How it goes back.** In its own place where no two groups meet; else as a mean, over a
   known number of blocks or a counted one.

The second is what the user writes, in PyTorch, for one group, as with signal equations
(`signal-equations.md`):

```python
def low(M, t):                      # rows x columns
    u, s, v = torch.linalg.svd(M, full_matrices=False)
    return u @ ((s - t).clamp(min=0)[:, None] * v)

def similar(x):                     # (K, L, V)
    x = low(x.flatten(1), a).view(x.shape)
    return low(x.transpose(0, 1).flatten(1), b).view(...).transpose(0, 1)
```

## A program of few steps

Read once, a group's function is a list of

- `SPECTRAL(rows, f)`: `M <- u f(s) v^H` for the array unfolded along `rows`. It needs only the
  small matrix of products, `S = V f(sqrt e)/sqrt e V^H`, and `M <- S M`, as `low_rank.h` does.
  `f` is a formula of one number, so lowering, cutting off or a Schatten norm are not cases;
- `TURN(axis, T)`: a small matrix along one axis;
- `POINT(f, along)`: a formula of one number, or of the norm over an axis;

and sums of such lists. There is no list of allowed combinations. The derivative follows from
the list: each step has its own (for `SPECTRAL` that of Daleckii and Krein, `derivative` in
`low_rank.h`), taken in the opposite order for the way back.

## What the compiler may change

- **Box sums.** Where a list is one `SPECTRAL` along the joint entries and the result is the
  mean over all places of the grid, matrices take the place of blocks: the mean of `S_b x` is
  the mean of `S_b`, times `x`, and both sums run over boxes. That is
  `low_rank_everywhere.h`, 0.7 s where one block after another takes 512 times one grid. It holds
  as `S_b` does not depend on the voxel, so it is a rule about the list, not about a prior.
- **No copy of the image** where groups write only what they alone read: they are read from the
  image and go back at once.
- **Few planes beside the image** else: as many as the groups of a plane reach.
- **As many groups side by side** as a register has lanes, or one for each block of threads.

## What has to be matched

Same accuracy, memory and time as each kernel by hand, on the processor and on the A40, before
that kernel is deleted; the table in issue 151 gets every row that is not.

The first gap is measured. Locally low rank through today's kernel for similar patches, with one
patch and no search, 96 x 160 x 160 and 5 contrasts, 4 threads:

| | by hand | as similar patches | with the places known |
| --- | --- | --- | --- |
| blocks of 8 | 15 ms | 46 ms | 44 ms |
| blocks of 4 | 19 ms | 56 ms | 55 ms |

So it is not the search that costs, but the way through a copy of the planes and the sums.

**On the processor both now run the same steps** (`Steps` in `runtime/cpu/patches.h`), and each
says only where its groups lie. One thread, milliseconds, by hand / now, the shorter of two turns:

| | step | gradient |
| --- | --- | --- |
| low rank, 5 x 64 x 160 x 160, blocks of 8 | 39.0 / 30.1 | |
| the same with 32 planes | | 49.8 / 41.1 |
| the same, the grid shifted | | 43.2 / 49.7 |
| the same, blocks of 4 | 50.3 / 34.3 | with 32 planes 50.2 / 43.3 |
| 10 contrasts, blocks of 8 | 110.6 / 92.6 | with 32 planes 144.5 / 145.2 |
| 100 frames x 192 x 192, blocks of 6 | 105.7 / 103.4 | |
| 5 x 32 x 160 x 160, blocks of 5 with windows of 3 | 115.9 / 126.0 | |
| similar, 5 x 16 x 48 x 48, 10 patches of 5, places known | 56.3 / 51.2 | 130.3 / 121.7 |
| the same, 8 patches of 4 | 10.0 / 10.5 | 21.3 / 21.3 |
| the same, 6 patches of 3 | 28.8 / 31.6 | 62.8 / 63.2 |

**On a card** a thread block takes a group. It reads the group's voxels some at a time into
shared memory, once for each step and once for the result; a single step has them where its
eigenvectors are at other times. A single step along up to 8 joint entries needs no voxel in
shared memory at all: that is chosen by the list and its sizes, not by the prior. Its derivative
takes up to 10 more registers a thread than the kernel by hand did (116 against 106 for 5
contrasts), the other kernels about as many or fewer. Times on the A40 are to come.

What made blocks faster is the order of reading: a group is asked for while the one beside it is
read. Windows and the gradient on a shifted grid are still 5 to 15 % slower. A thread holds 17
arrays of a group, 0.4 MiB for 5 contrasts and blocks of 8, where low rank held some columns
before; similar
patches hold half of what they did.

**Transforms of blocks are a list too** on the processor: turns by a matrix along each axis,
`SOFTEN` (the size of a voxel's joint entries lowered by t, the first `POINT`), and the turns
back. Lines of 4 to 8 voxels do not fill a register, so where a list lowers no singular values
and the arrays take at most 2 MiB a thread, 4 to 16 blocks lie side by side in one array, each
number beside those of the other blocks; every step is then done in place. One thread,
AVX-512 but for the last two columns, 0.5 as the threshold, milliseconds, by hand / now:

| | step | gradient | step, AVX2 | gradient, AVX2 |
| --- | --- | --- | --- | --- |
| 4 x 48 x 128 x 128, blocks of 8, joint | 21.0 / 12.3 | 43.4 / 28.2 | 15.3 / 15.4 | 34.6 / 33.1 |
| the same, 1 contrast | 5.4 / 3.2 | 10.5 / 6.0 | 4.0 / 4.1 | 7.7 / 7.4 |
| the same, blocks of 4 | 11.0 / 8.7 | 27.5 / 22.3 | 12.1 / 11.5 | 26.9 / 26.5 |
| 8 x 256 x 256, blocks of 8 | 2.0 / 1.7 | 3.7 / 3.6 | 2.3 / 2.0 | 4.5 / 4.2 |
| 32 x 48 x 64 x 64, blocks of 8 | 65.3 / 31.7 | 151.5 / 161.3 | 48.3 / 35.8 | 119.2 / 93.1 |
| 8 x 256 x 256, first axis turned too | 3.7 / 2.2 | 6.8 / 4.2 | 2.8 / 2.7 | 5.2 / 4.8 |
| 5 x 48 x 120 x 120, blocks of 6 x 6 x 5 | 17.4 / 14.5 | 39.3 / 32.8 | 21.5 / 16.5 | 45.5 / 38.1 |

Three things made blocks of 4 as fast as by hand: a quarter of a register of a block's voxels is
read and written at once and turned by registers; matrices turn as many rows at a time as the
first cache holds; and these three are functions of their own, because within the loop over
blocks GCC runs out of registers (20 % with AVX2). The arrays took 0.5 MiB a thread at most before.
Registers that begin where a line of the cache does, and loads that are no function calls,
made similar patches faster as well: step 53.3 / 43.5, 10.2 / 8.6, 28.6 / 26.7, gradient
134.6 / 105.8, 21.5 / 17.7, 63.7 / 54.7 for the last three rows of the first table.

On a card transforms of blocks are the same list, too. The array stays in shared memory from step
to step where it fits (47 KiB), and else one joint entry does at a time. A matrix is applied in
place: each thread has one number of a line in a register while the line is replaced, so nothing
holds a second array. The list lies in shared memory as well, because steps are asked for by
number, which an argument of a kernel allows only by way of the stack.

Loops over products go on from address to address by fixed steps. With addresses worked out for
every number, nvcc made 163 instructions for eight products of a turn (100 now, 86 to 100 by hand)
and 57 for four of a sum (40 now, 34 by hand).

## A step written in PyTorch

`priors.Blockwise(function, axes, weight, joint_axes)` takes the function of one block.
`src/mrlang/_steps.py` runs it once on stand-ins and gives the list, which
`runtime/block_steps.h` describes to both devices behind the table of the blocks. The
transforms of blocks (`LocallySparse`) are such a list too, so there is one module for all.

What is read is not how the function is written:

- an array is known by which entry of the block lies at each of its places, so any change of
  shape or order is only another table of numbers, and a real matrix along one axis is found
  wherever that axis lies;
- a function of a size (of an entry, of a voxel's joint entries, of a singular value) is known
  exactly, as sums of powers of the size between the few places where it bends. Comparisons,
  `clamp` and `where` move those places; a sum over them is another such function. So
  `x * (1 - t / n).clamp(min=0)`, `x - x * (t / n).clamp(max=1)` and `where(n > t, ...)` are one;
- a function whose thresholds are multiples of t is read once for every t, and solvers call it
  from C++. Any other, with a guard such as `n.clamp(min=1e-12)`, is read for each t.

On the devices a function is `max(1 - t / s, 0)`, which has code of its own, or `a + b (t / s) +
c (t / s)^2` in parts (`Shaped` in `runtime/low_rank.h`): hard and firm thresholds, the garrote, a
largest size. The derivative of a matrix needs (f(a) - f(b)) / (a^2 - b^2), which within a part has
a formula without a difference of close numbers. The adjoint takes the steps in the opposite order;
on a card this is left out for one threshold between turns and the turns back.

What is not read runs in PyTorch, 256 blocks at a time: complex matrices, matrices along joint
axes or over two axes at once, thresholds that differ from entry to entry, other functions of a
size, sums of different steps. Lists hold up to 17 steps, sides 32 entries, and 48 joint entries
where singular values are taken; on a card the block has to fit in 47 KiB where they are.

One thread, AVX-512, 5 x 48 x 128 x 128, blocks of 8, step / gradient in ms, and the memory of a
step beside the image of 30 MiB:

| | ready-made prior | the same in PyTorch, read | not read | memory, read / not read |
| --- | --- | --- | --- | --- |
| cosine transform, joint threshold | 14.5 / 29.5 | 18.5 / 29.9 | 829 / 3866 | under 1 / 107 MiB |
| low rank | 27.2 / 79.8 | 22.2 / 56.5 | 220 / 169 | under 1 / 120 MiB |
| hard threshold of singular values | none | 20.0 / 52.8 | | |
| the first, then the second | none | 54.7 / 115.7 | | |

Low rank is the same code in both columns: its difference is that of two runs. Reading takes
4 ms for the first row, at every call of `prox`, but once in a solve.

## Qualifying the combined drafts on the A40

The candidate combines #369, #378 through 66d4ab97 and #383 through fc63c0ff.
Only an isolated candidate build may replace the production modules before
the comparison above. A single known lowering step now gives the same
general loop one immutable entry. It no longer copies a variable-length
list into shared memory. On CUDA 13.2 for sm_86 the isolated forward
`k_blocks<0, STEP>` went from 10,456 to 9,304 static instructions with
48 registers and zero stack and spills. The handwritten `k_low_rank<0>`
had 8,824 static instructions and 56 registers. These counts include
branches that a given block will never run.

On a quiet card, run the tests on the candidate and the benchmarks in
handwritten, candidate, candidate, handwritten order in separate processes.
Point `PYTHONPATH` and `MRLANG_KERNELS` to each revision's own Python and
rebuilt libraries, including its matching wavelet and solver kernels. Use
the same toolkit and clocks. With the candidate as the working directory,
the benchmark sources are the same in both runs.

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0
python -m pytest -q -rs src/tests/test_{block_steps,blockwise,blocks,similar}.py
python bench/low_rank_step.py --device cuda
python bench/low_rank_step.py --device cuda --gradient
python bench/block_priors.py --device cuda
python bench/similar_step.py --device cuda --size 192
```

Check every CUDA result against the test tolerances, including relative
errors below 3e-6 and 3e-5 for Blockwise steps and gradients. Keep both
allocator and device peaks where reported. Similar-step reports the
PyTorch peak only. [The earlier A40 comparison](https://github.com/mcencini/mrlang/pull/378#issuecomment-8183610663)
measured 17.89 vs 20.01 ms for 32 × 128³ with 8³ blocks on the preceding
revision, at equal peaks. Check that row, both 32 × 256² block sizes,
and the first-axis transform in particular. A remaining slowdown or
larger peak blocks retirement of the corresponding handwritten kernel.

## Order

1. Processor: where, what and back as above, with `SPECTRAL` alone. Similar patches and locally
   low rank move to it, with their derivatives. Blocks one after another first, box sums as the
   rule on top.
2. The same on a card.
3. `TURN` and `POINT`; the transforms of blocks move to it.
4. Reading the function from PyTorch, so that a user's own step on patches is as fast as ours.

The search for similar places stays a step of its own. It is 87 to 89 % of a full step on the
A40, and is a sum of local expressions over displacements (issue 287).
