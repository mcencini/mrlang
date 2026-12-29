# Steps on patches: one rule

Status: a design. Nothing of it is built yet. It is to replace, and delete:

| today | what it does | lines |
| --- | --- | --- |
| `low_rank.h`, `low_rank_everywhere.h`, `{cpu,cuda}/low_rank.*` | locally low rank | 2,281 |
| `similar.h`, `{cpu,cuda}/similar.*` | low rank among similar patches | 1,265 |
| `block_transform.h`, `{cpu,cuda}/block_transform.*` | sparse coefficients of blocks | 585 |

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

So it is not the search that costs, but the way through a copy of the planes and the sums. The
same step without them is the first thing to build.

## Order

1. Processor: where, what and back as above, with `SPECTRAL` alone. Similar patches and locally
   low rank move to it, with their derivatives. Blocks one after another first, box sums as the
   rule on top.
2. The same on a card.
3. `TURN` and `POINT`; the transforms of blocks move to it.
4. Reading the function from PyTorch, so that a user's own step on patches is as fast as ours.

The search for similar places stays a step of its own. It is 87 to 89 % of a full step on the
A40, and is a sum of local expressions over displacements (issue 287).
