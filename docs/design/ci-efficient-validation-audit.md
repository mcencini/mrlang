# CI efficiency without weakening validation

Cloud read-only coordination proposal, 2026-12-28. Reviewed source:
[main 18646758](https://github.com/mcencini/mrlang/commit/1864675833b7e56fa6ca004aa1806d762603f030).
The build/workflow lane remains Claude's
([#151 ownership](https://github.com/mcencini/mrlang/issues/151#issuecomment-8163281595));
this checkpoint changes no workflow, settings, labels, caches, billing,
tests, or required checks. No workflow was dispatched. It implements
the earlier consolidation request
([#151](https://github.com/mcencini/mrlang/issues/151#issuecomment-8164881361))
as a practical coordination policy, not a proposal to reduce scientific
or release acceptance standards.

## 1. Use the existing lanes

The current arrangement already makes a useful distinction. See
[tests.yml:3–85, 158–173](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/workflows/tests.yml#L3-L85)
and
[wheels.yml:13–65](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/workflows/wheels.yml#L13-L65).

| Lane | Existing trigger and work | Appropriate use |
| --- | --- | --- |
| Local work and durable non-PR checkpoint | Feature branch push alone is not a trigger in the reviewed workflows | Parallel independent references, investigations, and preparation; run cheap local deterministic tests, syntax/formatting and isolated native checks; push coherent checkpoints |
| PR into another PR's branch | Host tests: three library builds and two targeted frontend shards; compiler tests on part 0; no wheels PR trigger for that base | Dependent changes requiring early integration feedback while the parent remains intact; coordinate base/head ownership |
| PR into main | Host tests: three builds and eight full frontend shards; compiler tests on part 0; wheels PR work only for matching paths and labels | Frozen integration candidate with all accumulated changes, not each intermediate checkpoint |
| Proof/document-only PR | Native `tests` ignores PRs changing only `verification/**`, `docs/**`, and the formal workflow; formal workflow has its own paths; pre-commit remains | Batch standalone checked proofs separately when independent; proof preparation without root integration/check is not a proved theorem |
| Main push | Both host and full wheels workflows trigger on every main push (including docs/proofs-only merges); pre-commit and relevant formal checks also | Retain final integration/platform validation; group independently reviewed maintenance work when appropriate rather than drip-merging tiny commits |

These are workflow source facts, not billing figures. A normal main-target
PR schedules 11 host-test jobs (3 library + 8 core); a child schedules 5
(3 + 2). Six fewer job slots do **not** mean 55% less runner time: builds
remain, child tests have different workload, runners differ, and cache hits
are variable. For illustration, nine separate full PRs would schedule 99
host jobs; one consolidated parent 11; nine child PRs plus one parent 56.
This is prospective job-slot arithmetic, not measured historical savings.
Use no child PR at all for a standalone reference which can be developed
and checkpointed without integration CI.

Wheel work is larger: with `wheels` label the Linux x86-64 graph has
15 active jobs (including 4 installed-wheel and 4 bare-container shards);
the full graph with `all-platforms` is 38 (including the separate macOS
graph and its 4 test shards). Counts are theoretical from the matrices and
conditions, assuming no failures/early cancellations. They do not price
runner minutes. Use the existing labels only for the required platform
validation at the frozen candidate, not repeatedly on each push or
diagnostic child. A label alone is not a substitute for matching the
workflow's PR path/base trigger; if required wheel evidence lies outside
that trigger, agree a truly exact-candidate build using the existing
dispatch/build lane, rather than treating a skipped wheels run as green.
macOS jobs use `continue-on-error`; their actual failures must remain
visible even if the workflow aggregate is successful.

## 2. Targeted results are preliminary, not sufficient for merge

[tools/pick_tests.py:19–47](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/tools/pick_tests.py#L19-L47)
selects directly changed test files, files naming a changed Python module
stem or a runtime/compiler filename, all `*_on_host` tests for any
runtime/compiler path change, and `ALWAYS` (`test_layout`,
`test_native_solvers`, `test_algebra`). It is a lexical heuristic,
not a transitive dependency analysis. `__init__` is explicitly removed;
tools, third-party sources and ordinary fixture/helper changes do not
supply regex names at all. It is not safe to promote it to a full gate.

A small source-verified local probe ran the actual picker against six
fetched tests (the three ALWAYS files, dictionary, random encodings and
turns-on-host), using one changed path at a time. Observed results:

* Direct `src/tests/test_dictionary.py` and `src/mrlang/_dictionary.py`
  selected dictionary plus ALWAYS.
* `src/mrlang/__init__.py`, `src/tests/conftest.py`,
  `tools/build_modules.py`, vendored DUCC header, and
  `.github/workflows/tests.yml` selected only ALWAYS in this sample.
  The actual
  [conftest.py:14–37](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/src/tests/conftest.py#L14-L37)
  contains an autouse fixture and native-kernel guard; the actual package
  [__init__.py:40–42](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/src/mrlang/__init__.py#L40-L42)
  exports Dictionary. The unselected
  [test_dictionary.py:7–11](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/src/tests/test_dictionary.py#L7-L11)
  uses the package. Thus a real common dependency can be missed.
* `runtime/common/compose.h` selected turns-on-host and ALWAYS in this
  sample. This does not imply every consumer of the planner was selected.

The sample is deliberately **not** a full-suite count; no native test
was run. The picker script and all eight inspected Python source files
(including conftest and package init) were verified against their Git
blob SHAs. The exact probe can be repeated after checking out the reviewed
tree, by importing `tools/pick_tests.py` and calling `picked([path])`
with its genuine TESTS path (results over all files will be broader
than the six-file sample where lexical names happen to match).

Do not treat a child PR with passing targeted shards as ready for main,
even if it changes only tests. Never retarget/merge to main based on
old targeted results. Require the actual final parent/full main-target
run on the integration tree. The CI checkout in a PR normally represents
the merge candidate, as the workflow uses `HEAD^1` for the base diff;
base advancement can change that tree without editing a child source
file. Record actual checked-out commit and tree, compare with the
intended result of integration, and require fresh full validation when
they differ. Do not equate head labels or previous green marks with
tree identity. Verify that a retarget really produces the required new
run; do not assume that changing a base automatically does so.

Escalate shared compiler/runtime/ABI/toolchain/build-helper/package
initialization/fixture/third-party changes to the full parent gate.
The additional 200 fresh encodings and 50 fresh gradient loop in
[tests.yml:116–157](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/workflows/tests.yml#L116-L157)
is conditional on a narrow NUFFT diff regex. If adjacent shared
dependencies alter NUFFT behavior but do not match that regex, the
owner should run the relevant fresh randomized gate as well; do not
claim it ran merely because part 0 passed. Preserve all tolerances,
fresh-seed thresholds, host/card-on-host and A40 obligations.

## 3. Reuse artifacts only with exact provenance

**Already safe and implemented:** host jobs build all three library
groups once per workflow, stamp each tar with `HEAD^{tree}`, then all
frontend shards download the same run's artifacts and compare
`SOURCE_TREE.kernels`, `SOURCE_TREE.lines`, and
`SOURCE_TREE.modules` to their checked-out tree
([tests.yml:38–75, 102–115](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/workflows/tests.yml#L38-L75)).
Use that, not a previous run's `_kernels` directory. Host artifacts
expire after 3 days; they can be overwritten by a rerun of the exact
run. Never rewrite a SOURCE_TREE marker or combine tars from different
trees to make these checks pass. No fallback to copied older binaries.

**No extra build for a test-only rerun where appropriate:** if a
transient runner failure or unexplained flaky test needs investigation
and the exact candidate has not changed, inspect the existing
successful jobs and the three present, unexpired, matching-run artifacts
first. Rerun the affected test job(s) when available, retaining the
existing source-tree guard. If a builder failed, source changed, artifacts
expired/are missing, provenance differs, or dependencies are no longer
compatible, rebuild what the actual gate requires. Never rerun an old
head to validate a repair on a new head. A passing retry alone does
not explain a real numerical regression; retain both results and
diagnose the failure before acceptance. No automatic retries of
expensive failures while another owner is already investigating.

**Wheels/A40:** keep complete candidate and baseline wheels/modules
separate. Wheels upload the generated sources and build components with
7-day retention and final wheels with 14-day retention. Their
artifact downloads are same-run; the x86-64 Linux module job prints
`HEAD`, `HEAD^{tree}`, and NUFFT library SHA256
([wheels.yml:162–172](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/workflows/wheels.yml#L162-L172)).
This is not a universal per-component embedded provenance manifest.
For external/card-side handoff record and verify:

- Intended candidate and baseline commits, actual checked-out commit
  and tree, matching source checkout and test script version.
- Repository, workflow run ID and attempt, named build/test jobs and
  their conclusions, artifact IDs and recorded digests where available,
  expiry, target/platform/CPU level/CUDA architecture, toolchains and
  dependency versions.
- Hash the exact downloaded archive and contained wheel or library
  files; compare the recorded producer digest and per-file hashes.
  Reject missing/ambiguous/mismatching provenance. Same name does
  not mean same artifact, especially across attempts.
- Install complete corresponding wheels in isolated environments;
  verify the loaded library paths and hashes, including unpacked
  cached line libraries. Do not copy different commits' Python and
  libraries together even if imports work; do not commit generated
  .so files. Preserve the measured baseline independently.

This follows the project's exact-source/no-ABI-mixing handoff rule
([#151](https://github.com/mcencini/mrlang/issues/151#issuecomment-8142675412))
and
[packaging.md:85–88](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/docs/design/packaging.md#L85-L88)
on packed-line provenance. It does not claim that a host tar is a
manylinux installable wheel. Until the build owner implements and
validates stronger dependency manifests, no whole-library cross-tree
reuse shortcut is proposed. If two commits have identical **full**
trees and compatible exact provenance, record that identity, but
retain all required actual checks for the candidate.

Observed example (read-only): [#329 run 52396541758](https://github.com/mcencini/mrlang/actions/runs/52396541758)
on the stacked dictionary branch had successful kernels/modules jobs,
line compilation still active, and only the host-kernels and
host-modules artifacts present when queried. The two present artifacts
do not establish a complete host gate; wait for lines and core
results. Do not start another three-library run simply to obtain
the already-present groups.

## 4. Cache objects, not validation results

Actual current cache design:

- `tests.yml` restores `host-{kernels|lines}-...` to `build/objects`;
  a build prunes unused objects using `build/started` and object mtimes.
  Only main or a PR build lasting over 900 seconds saves these caches;
  modules have no object cache. The comment notes 10 GB of shared
  repository cache space.
- `wheels.yml` saves generated kernel objects only on non-PR runs,
  saves line objects even for an interrupted build, and prunes unused
  objects; caches are scoped by target or line build kind.
- [_compile.py:451–487, 520–555](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/src/mrlang/_compile.py#L451-L487)
  hashes kind, target, pipeline version, actual driver binary,
  `_compile.py` bytes, translate/clang version, form symbol and level.
  Existing .o hits are linked into a fresh output library; writes are
  atomic and hits update mtime.
- [tools/objects.py:20–65](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/tools/objects.py#L20-L65)
  hashes invocation, compiler version, and preprocessed CPU TU (or
  recursive quoted local includes for the CUDA route). Cache hits
  update mtimes and output writes are atomic.
- [tools/build_lines.py:474–506](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/tools/build_lines.py#L474-L506)
  supplies CUDA build flags and the quoted-header route; the fast
  kernels also include MathDx/CUTLASS external headers. The wheel
  currently pins MathDx 25.6.0 and requests CUDA 12.6 and GCC 13.

Keep current content-addressed compilation and storage policy; no
duplicate cache per agent, no new large persistent cache or broad
cache save. Restore prefixes are not a pass/fail proof, and a completed
library stamped with a tree still depends on correct cached objects.

**Specific boundary of the current object key:** the CUDA
`read_by` helper only follows quoted includes relative to its two
search directories, not angle-bracket or external/toolchain include
closures. A local probe of the exact blob showed a root unit,
local.h and nested.h were selected while an angle-bracket
external.hpp was not, even when present in the given directory.
Changing external.hpp did not change the returned dependency list.
Similarly the version query is for the compiler launcher, not a
complete SDK/sysroot identity. This is not evidence that a current
cache object is incorrect or that the pinned MathDx package changed;
it is an explicit limitation that matters if considering wider reuse.
Keep dependency and toolchain identities compatible with the producing
cache; bypass incompatible caches and rebuild instead of broadening
prefixes. Future owner-directed improvements may include the
toolchain-image/compiler/host compiler/header/SDK/package lock
fingerprints and explicit input manifests in the key namespace.
Validate a changed-header and changed-toolchain cache miss, an
unchanged-input hit, and clean-vs-warm exact-candidate numerical/ABI
checks before relaxing any build step. No cache invalidation or
settings changes requested now.

## 5. Optional next improvement after Claude's build lane is free

A concrete source-level duplication to evaluate **once**, not on
each ongoing PR: `tests.yml:28–57` invokes the entire compiler
composite action separately on each host library matrix entry. The
[action](https://github.com/mcencini/mrlang/blob/1864675833b7e56fa6ca004aa1806d762603f030/.github/actions/compiler/action.yml#L7-L28)
installs LLVM/MLIR18, Python/torch/zig, builds mrlang-opt/rewriter and
builds the call module as a catalogue prerequisite.
The `modules` entry subsequently just calls `tools/build_nufft.py`
and `tools/build_modules.py`. Those use native GCC/CMake/toolchain
helpers on Linux and do not call the compiler driver on their
shown host build paths (they import its Python target descriptions).
The analogous wheel modules-linux job already builds them without
running the compiler action. There is a credible opportunity to avoid
one of the three redundant compiler builds using a host-module-specific
setup with the same Python/torch/native toolchain dependencies.

Do not remove the driver from any generator or change compiler or
module flags. The prerequisite is an owner-validated clean native
modules run with the narrower setup, complete three-tar exact-tree
installation, and full test/wheel/A40 gates as appropriate. Confirm
build dependencies freshly rather than relying on installed remnants.
If useful later, evaluate sharing an exact-tree compiler/rewriter/call
build artifact between kernels and lines (toolchain/ABI and digest
checked; no cross-tree library reuse). Compare total runner seconds,
critical-path queue/wall time, actual cache hits, and artifact
download overhead from existing logs. A serialized dependency can
increase wall time despite reducing runner seconds, so retain
parallelism if it wins. This is an experiment proposal, not a tested
workflow change. No setup or billing changes accompany this note.

## 6. Operational checklist for the current queue

1. Claim work in #151 and keep Claude's reserved files and A40 lane
   intact. Work locally in parallel, push isolated diagnostic/reference
   checkpoint branches, retain exact commit links and independent
   execution evidence. Avoid PRs solely to persist intermediate work.
2. Finish relevant fast local checks; freeze coherent changes, prepare
   a consolidated parent or use an existing dependent PR lane only when
   it gives needed integration feedback. Check for running tests and
   artifact availability before requesting another build.
3. At the final intended integration candidate, retain every required
   exact-tree full host shard, compiler/lint/formal checks, and installed
   wheel/bare/platform tests as appropriate. Treat skipped, canceled,
   absent, old-source or failed checks honestly. If an owner's existing
   policy explicitly permits host-validated pre-A40 integration, retain
   and track the hardware debt; do not assert that A40 passed.
4. Only revalidate what is truly reusable on identical input/source
   and environment; prefer a frozen candidate over repeated pushes and
   retain the full final gate. Batch documentation/proofs-only merges
   sensibly because even these trigger the current main push builds.
5. Keep the issue checklist separate from work-in-progress: tick only
   demonstrated acceptance criteria. Report closure only after the
   actual appropriate gates. Change no numerical algorithms, precision
   defaults, tolerances, solver, stop rules, or user control.

This is a no-extra-CI proposal: it uses the workflows already present,
promotes no targeted-only pass to full validation, and asks for no
new paid runner, configuration change or financial commitment. Actual
GitHub billing, resource limits or minutes were not inspected, and no
cash savings were estimated.
