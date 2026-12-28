# A shared description before choosing passes

Part 1.2 of the compiler roadmap first needs the same description of a
factor at build time and when asking the rules from a source program. The
semantic rules live in `runtime/common/rules.h`. The two readers are
`described()` in `compiler/lib/Dialect/MRI/EmitLines.cpp` (MLIR), and
`describe()` in `src/mrlang/_rules.py` with its reader in
`runtime/cpu/rules.cpp` (a canonical Python operator product). Python
supplies the same facts, not another set of rules.

- A wrapped pad is not a centered pad. Preserve the `wraps` flag in the
  eight-word descriptor (flag bit 16). The shared `Lines` rule refuses
  it; `Gridded` recognizes it separately. The Python pad emits only
  `corner` when both flags were given, and its description does likewise.
- Both complex bfloat16 pairs and maps made by `mri.expand` feed
  `mri.multiply`. Their factor kind is Multiply. Their storage and the
  shape of the weights still matter to the emitter.
- An inverse Python FFT is written as an adjoint of the ordinary
  transform; use the same direction. Ramps (including dual ramps) and
  gridding have their own kinds; they are not admitted to `Lines` merely
  because they are known. A mix over preceding axes (Matrices) remains
  Other.
- `passes()` reports one part per source factor. An odd-sized centered
  FFT actually emits two phase multiplications and an uncentered FFT,
  so this diagnostic declines such products rather than presenting a
  false one-to-one mapping. This is independent of whether the emitted
  product can fuse. The fixed-width descriptor also refuses transforms
  over more than four axes.

This is a structural description, not a catalogue or kernel availability
test. For instance, a structural four-axis transform need not have an
emitter for that rank, a multiply may need further weight-layout checks,
and a separate emitter for turns or gridding may take a product that
`Lines` refuses. Neither the layout-specific guards nor the actual
dispatch are changed here; a diagnostic must not dispatch a kernel that
was not built. Axis-wise splitting and readout rules have different
descriptors and are not broadened by these changes.

For composable passes the next step is a native description of the
actual operation, storage/layout and load/store roles with these extra
guards factored into the admissible AOT pass signatures. Costing the
candidate sequences can then account for their workspace and live edges
before time. The existing specialized kernels remain candidates, not an
exception to the memory-first cost rule.

In a source checkout, rebuild `rules_cpu_*.so` from the exact source
(`tools/build_modules.py --only rules`) before using the changed
descriptor. Do not mix the new producer with an old native reader: it
would silently omit the wraps flag. Wheels build the readers together.
`src/tests/test_rule_descriptors.py` builds the native reader in a
temporary directory, independently reads the emitted MLIR from forward
and adjoint products, and checks the rules on both descriptions. With
`mrlang-opt` it also tests examples at the actual emitter boundary,
including cases where its guards differ from structural admission. No
new kernel or device performance claim is made by this prerequisite.
