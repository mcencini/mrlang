# Leading-axis loops in MLIR

For [#151, Part 1.3](https://github.com/mcencini/mrlang/issues/151),
`mri.each` has two distinct forms. A batch groups terms of a sum or a
stack and may carry basis weights in `along`. A slab instead gives the
product inside a loop, in the same right-to-left order as `mri.compose`.
All operator types describe the whole arrays. In this example the maps
add a five-entry coil axis, the transform preserves it, and the adjoint
maps sum it away.

```mlir
%loop = mri.each %back, %fft, %maps {repeat, slab = array<i64: 5, 0, 3>, sum}
    : !back, !fft, !maps as !image
```

The slab attribute stores the extent and the half-open interval of
factors that take restricted weights, **in application order**. An
input is sliced unless the loop repeats it. Results concatenate unless
the loop sums them. A factor outside the interval but inside the loop
uses all its weights, as when a map of the segments goes into each
coil. Prefix and suffix factors outside the loop run once. Multiple
reductions may change floating-point order.

## From restrictions to execution

1. [The frontend](../../src/mrlang/_stream.py) asks each factor how it
   can be restricted with and without a leading axis. The interface on
   `mri.opaque` is `mri.restrict = array<i64: kind, adjoint, absent,
   present, axes>`. Kind and rank follow [slabs.h](../../runtime/common/slabs.h).
   A transition is forbidden (−1), removes the axis (0), or leaves it
   present (1). Extent equality alone confers no permission. The
   operator author remains responsible for the restriction law.
2. [The compiler rule](../../compiler/lib/Dialect/MRI/NormalRules.cpp)
   uses the existing native search over those declarations, including
   the order of candidate cuts around views. It forms one loop with
   the invariant prefix and suffix outside it. Run the developer driver
   with `--mri-simplify-products=slabs=true` to see the same rule used
   by the [installed rewriter](../../compiler/lib/Rewriter/Rewriter.cpp).
   The verifier checks the product types, interval, transitions and
   extent. The batch rewrite cannot fold this loop as a sum of terms.
3. The rewriter lowers the loop to the factor interval, restricted
   interval, count, input slicing and output reduction. Only shape and
   capability facts are cached. The [native binder](../../runtime/python/planner.h)
   checks the interval and transitions and binds the live core without
   rerunning the search. Budget, stream count and width remain late
   choices. [Walk](../../runtime/python/walk.h) dispatches existing
   kernels with the actual tail length. No end-user compiler tool,
   per-product kernel or new catalogue entry is needed.

This covers a single leading-axis loop over a declared linear product.
It does not infer a split for unknown factors, reassign solver-list
layouts, hoist arbitrary pure functions or move device launch and
synchronization policy into MLIR. The existing `_restrict` builders
still materialize a restricted operator on first use. The call extension and rewriter
are built together so the schedule always passes through the same binder.

## CPU replay

Build `mrlang-opt`, `rewrite_cpu` and `call` from the same sources.
Point `MRLANG_KERNELS` at a CPU bundle with these libraries and the
runtime and line modules. The controls use synthetic data only.

```bash
export CUDA_VISIBLE_DEVICES='' MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q compiler/test/test_slab_each.py
python -m pytest -q src/tests/test_each_slabs.py
```

The shape cache holds up to 1,024 entries. The rewriter rotates the
dedicated MLIR context after 1,024 requests to release interned types.
CPU checks crossed that boundary with 1,030 distinct extents, compared
128 seeded products to independent interval expectations and the earlier
native search, and compared five-coil forward, adjoint and normal calls
at widths 1, 2 and 3 to double-precision FFT references. With invariant
transforms on both ends the native walk ran each transform once around
coil widths 2, 2 and 1. These checks cover correctness and dispatch,
without claiming a device speedup.
