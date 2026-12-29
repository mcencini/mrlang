# Exact-script correspondence revalidation (29 December 2026)

This checkpoint preserves the developer-only SMT diagnostic and its historical
evidence from 966c25b36ebd7db3ad0e9a3b45441eb9401f3320. The earlier
checkpoint and its source history remain unchanged.

Parent main: cfe3fdb1db8da3bf84dfedf5a92222e8335f0e58.
The entire scratch.cpp, budget.h and list.h blobs on this parent match the
previously reviewed current-main snapshot dc9b70d5626996c06e9e319f66d118f0ef38a6ca:

- runtime/cpu/scratch.cpp: 1174e53a2c3a511bc8e9a147742b30aef7d6fc02
- runtime/common/budget.h: a1dcb3cd76acc6670800ac50727e772d4d43030a
- runtime/common/list.h: e79a640c3491b05ef77b14b8501652d9b5abfad2

The last blob differs elsewhere from the original historical snapshot, but
the entries and half_entries definitions were previously compared byte for byte.

Materialized the actual 302-line SMT script in the CPU executor. Git
hash-object returned a9fd1a0542f8c8aaafd82efd6501d6b15c4db11f, identical to
the remote script. Python py_compile succeeded. Executed the byte-identical
script itself (not a reimplementation of the formulas) with system Z3
4.13.3.0 and its unchanged 5-second timeout per query:

| Domain | Expected UNSAT | Expected SAT mutants |
| --- | ---: | ---: |
| Scratch size, 32- and 64-bit | 6 | 3 |
| Cardinality and packed-half count | 3 | 2 |
| Memory budget, binary64 | 11 | 1 |
| Total | 20 | 6 |

Every expected result was observed; no unknown or unexpected result.
The six concrete mutant witnesses reproduced those in the historical note.
The script is optional developer tooling, with no runtime dependency.

This is exact-script execution and source-identity evidence, not an
independently checked proof object or C++-to-SMT translation. The native
sanitizer runs in the historical note were not repeated; no full checkout,
Lean, installed package, A40 or compiler certificate validation was run.
Alive2 and the emitted-guard certificate interface remain open.
No production behavior or numerical policy changes.
