# Historical planner replay for #412 S1

Run from the repository root with a CPU lines library, C++17 and PyTorch.

```sh
PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.schedule_history
PYTHONPATH=src python -m pytest -q bench/test_schedule_history.py
```

Each JSON line contains the ordinary CPU planner report from `_composed.told`,
a separate structural probe and the error of the public normal against
explicit complex128 coil sums and centered transforms. The structural probe
calls `compose::detail::planned` on live factor records with three spatial
axes, default limits except for table support and a grouping cap of 1024.
This tests representability independently of which schedule a particular
backend accepts. The public CPU path can use separate picks around a round
where the structural probe puts the table in the transform.

Five 16³ development examples with eight coils on 8c4861d7 gave relative
errors below 1.2e-7. The following checks exercise properties of the plans.
No historical issue number is an input to a decision.

| Regression | Planner observation | Control |
| --- | --- | --- |
| #332 repeated real sampling | Eight squared middle weights, one per coil | Identical values in distinct storage give sixteen ordinary real weights |
| #372 partial Fourier | A 2 × 2 lattice with 3/4 coverage on the second axis produces eight table-fed ROUND passes in a single group | Before lattice reduction the plan has 24 passes and no table loads |
| #402 whole planes | A mask constant along any one of the three axes gives one plane group | A fully varying volume gives none |

The #372 probe establishes the grouped fold shape that can feed coil
retention. It cannot say whether a particular launch keeps a sum in shared
memory. The #402 probe reaches the plane grouping rule without measuring
registers or spills. Likewise, `moved_bytes` is the planner estimate. Neither
the CPU trace nor the structural probe identifies a compiled card kernel.
Joining per-kernel resources to launches and linking remembered decisions
to original trials remain separate S1 obligations.
