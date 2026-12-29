# Current-main correspondence revalidation (29 December 2026)

This checkpoint carries the original developer-only SMT diagnostic and its
historical evidence unchanged from bc6216dab0b0e52507eec86c754df282880f2a02.
Parent main reviewed: dc9b70d5626996c06e9e319f66d118f0ef38a6ca.

- runtime/cpu/scratch.cpp blob 1174e53a2c3a511bc8e9a147742b30aef7d6fc02:
  unchanged from the original source snapshot.
- runtime/common/budget.h blob a1dcb3cd76acc6670800ac50727e772d4d43030a:
  unchanged.
- runtime/common/list.h changed to e79a640c3491b05ef77b14b8501652d9b5abfad2.
  The entire contiguous entries and half_entries definitions (700 characters)
  compare byte-for-byte identical between the original and current GitHub
  content. Other changes in that header are outside this model.

Reconstructed the original hand-translated SMT obligations in isolated CPU
Python and reran all 26 queries against actual system Z3 4.13.3.0, with a
5-second timeout per query: 20 expected UNSAT and six expected SAT, no
unexpected or unknown result. This was a re-execution of the modeled
formulas, not an installed-package test or an exact-checkout invocation of
the original script. The unchanged historical script is the reproducible
diagnostic; its original blob is a9fd1a0542f8c8aaafd82efd6501d6b15c4db11f.

The current result supports the arithmetic feasibility claims only. It is
not an independently checked proof object, native C++ translation, MLIR
certificate, or proof of arbitrary planner memory safety. Original native
test results are historical; they were not rerun here. No Lean, full package
or GPU validation was performed in this run. No runtime change or new
dependency is proposed. Formal verification's certificate, correspondence,
and Alive2 milestones remain open; the budget heuristic's accuracy and other
budget helpers are outside this model.
