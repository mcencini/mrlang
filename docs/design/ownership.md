# Who holds an operator's memory

An operator's weights, plans and NUFFT handles are freed when the last reference to the
operator goes, without waiting for Python's garbage collector. On a card, waiting means
that the next allocation finds the last operator's maps still there.

An operator keeps what it has worked out: its adjoint, its normal operator, its plans, its
split into slabs. Each of those needs the operator's data too, so if they held the
operator itself, each would close a reference cycle.

## The rule

What an operator keeps is in `op._kept`, a dictionary outside `op.__dict__`. Whatever is
kept there refers to `bare(op)`, never to `op`. `bare(op)` is a second handle on the same
operator: it shares `__dict__`, so weights, phases and NUFFT plans exist once, but it has
no `_kept` of its own. The arrow from the operator to what it keeps therefore never comes
back.

- Define `_reversed()` and `_normal()` in a new operator class, not `H` and `N`, and build
  them on `bare(self)` where they need the operator.
- Compare operators with `same(a, b)`, not `a is b`, and an operator with an adjoint with
  `adjoint_pair(a, b)`: two handles are two Python objects.
- Key a dictionary by `id(op.__dict__)` or by the id of a weight, not by `id(op)`.
- Store nothing on an operator that refers to it: no bound method, no closure over `self`.
  Override the method, or give the closure the tensors it needs.
- A function that calls itself through a closure is a cycle as well, and holds everything
  else it closes over. Write a loop.

`op.H.H` is `op` while `op` is alive, and an equal operator afterwards. A copy or a pickle
of an operator starts with nothing kept.

## The test

`src/tests/test_release.py` turns the collector off, builds, applies and drops each kind
of operator and runs each solver with its gradient, and checks that no operator, plan or
tensor is left. Add new operator classes to its `OPERATORS`.

Four rounds of `Sense` with 128 MiB of maps (16 coils, 64 x 128 x 128) and two steps of
`cg`, on the CPU: the process kept 140, 272, 404 and 536 MiB after each round before, and
12 MiB after every round now. Peak 1065 MiB before, 669 now.

The planner still runs the collector before it calls memory short, for operators caught
in a cycle of the caller's own.
