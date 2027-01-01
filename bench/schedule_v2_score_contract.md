# Public scoring contract, pre-freeze amendment to #412

The judge's ruling is
[8214528483](https://github.com/mcencini/mrlang/issues/412#issuecomment-8214528483).
The original manifest, case counts, seeds, three-start aggregation and pass bars
are unchanged. This is a producer/consumer contract; **no final draw** may occur
until the runner emits it, the judge audits actual development evidence, and
the freeze including hashes is acknowledged. The scorer does not itself prove
the instrumentation or numerical reference implementation.

## Scored record (one process, one case)

The existing identity, status, hashes, first_error, first_s, cold_peak_bytes,
device_limit_bytes, by_hand_is, copy_error, listed/generated/rules, routes and
order fields remain. Named routes are raw diagnostics and must cover the
predeclared runnable set. New requirements on an OK record:

* `ways`: array of unique candidate names with state and reason if noneligible.
  Eligible names equal generated; listed equals named routes (C,H,K if present
  plus generated). A route failing to execute is not a reason to delete it.
  `rules` refers to its original enumerated name; a genuinely structurally
  absent rule requires rules_structurally_absent=true and rules_absent_reason.
  Similarly absent K needs kernels_structurally_absent=true and a reason.
* `expected_plans`: map of every listed name to a vector of nonempty canonical
  plan identifiers in shot order (one element for non-ShotSense cases; exactly
  manifest shots for motion). Include enough identity to distinguish different
  schedules (form-independent only for demonstrably identical short/given
  plans), including H, concrete K and the initially selected C. Derive these
  from the enumerator/first decision, not from the measured public output or
  the post-call actual plan. Keep raw selection and enumeration traces.
* `public.routes`: dict route -> {ms: nine synchronized times, errors: ten
  relative L2 errors (setup output, nine timed outputs), peak_bytes: three
  isolated measured peaks, max_abs, worst}. max_abs includes setup and all
  scored outputs. Public timing never uses named times.
* `public.aliases`: dict missing short name -> timed given name, only for
  listed-line core IDs 25–44. `public.refused` must enumerate exactly those
  aliases with nonempty reasons. Both names must have identical expected plan
  vectors. All remaining listed routes must occur, no extras. No loss of a
  rules plan, or of a control, is allowed.
* `public.plans`: dict timed name -> {peak: [three actual plan vectors],
  warm: [two actual vectors], rounds: [nine actual vectors]}. Capture actual
  execution identity after each call outside timed interval; a force request
  or a single final decision is not evidence. Every actual vector must equal
  expected_plans, including every shot.
* `public.order`: the nine permutations from Random(order_seed XOR 2), sampling
  sorted public labels. Original named order still uses order_seed. No
  result-triggered repetition or missing rounds.
* `public.against`: fixed reference key per timed route: C uses C (first
  encoding), H/K/generated use H (the second encoding); composition C/H keys
  denote the same independent reference. `public.reference_hashes` and
  `public.reference_norms` map C,H to bytes digests (SHA-256) and finite
  nonnegative L2 norms, respectively; set before calls, no selecting the
  closest output afterward. For composition both keys must agree. For
  off-grid core 50–55 record copy_error from both independent hand copies;
  only K on 53–55 gets max(2e-6, 2*copy_error). Every other output retains
  2e-6, including ordinary first and warm. For a zero reference errors and
  max_abs must be zero; provide first_max_abs and warm_max_abs in that case.
* `storage`: map shared input/map/mask/etc. tensor names to positive actual
  storage addresses (include every actual shared tensor, not just x);
  `public.storage` gives the same map per timed route. `addresses_mod_2mib`
  is the corresponding map of remainders modulo 2097152. `public.setup_order`
  is the actual list of route setup order. Keep any additional scratch/output
  addresses and allocation provenance separately. Equal hashes alone do not
  establish shared storage. Distinct choice state must not duplicate tensors.
* `public.resident_bytes`: per timed route, route-specific resident table
  bytes charged once in its measured live peak, no subtraction. Report
  `baseline_bytes` (shared pre-call allocation baseline), with a consistent
  definition of device_limit_bytes and measured incremental peaks so no
  allocation escapes the hard budget or is counted twice. Log additional
  shared table residency separately if already accounted in baseline.
* For single-shot N core IDs 35/38/41/44, `spends` is the actual resolved
  bool from the frozen build's _ShotLines._in_place predicate. `in_place`
  maps every timed label to {peak_bytes: three whole-normal measurements,
  errors: three corresponding output errors, plans: {peak: three actual
  plan vectors}}. Optional verified alias entries must meet the same checks.
  All peaks and output checks are mandatory; no fallback to out-of-place
  peaks. The public time remains the ordinary call time. Whole ShotSense
  compositions already measure the full public operator.
* `first`: existing driver_peak_bytes plus plan (actual choice vector),
  polled=false. `warm_error`: first warm ordinary output error. `watched`:
  driver_peak_bytes, plan (actual vector, possibly different), polled=true,
  error, hashes matching original row, wisdom_empty=true, cold_state
  ("fresh_process" or "equivalent_initial_state", supported by audited
  resource/allocator/library provenance). Provide watched.max_abs for zero
  reference. The watched repeat is precommitted for memory only; never use its
  winner for selection or retry the first. cold_peak_bytes must equal the
  maximum of the two measurements. Never claim replay equivalence based on
  empty wisdom alone.
* `public.elapsed_s` is elapsed for the public evaluation phase.
  `scored_elapsed_s` is wall time from original first call through completed
  public evidence, including necessary setup and checks, excluding only
  separately timed diagnostic named work and retirement. Must be at least
  first_s + public.elapsed_s. Archive phase boundaries and exclusions;
  retain original elapsed_s as diagnostic. No allowance to the 180 s limit.

The scorer validates declared evidence consistency, not truth of raw plan IDs,
storage pointers, cold state, reference hashes, allocation accounting or time
boundaries. The independent judge must check the frozen producer's measurement
and provenance from development traces. Any confirmed contamination is
unresolved; an otherwise valid over-cap start is a miss. No selective retries.

## Mandatory execution and hard-cap evidence (second producer amendment)

For every public OK row require instrumented and inputs_unchanged true, empty
public.contradictions, and public.verified with exactly the timed route keys.
Each witness has by ("a second copy" or "each shot alone"), counted (bool),
positive integer launches, and agrees=true. Bare/unwatched controls are not
public evidence. This does not substitute for auditing the raw launch signatures.

Require card_bytes minus baseline_bytes to equal device_limit_bytes; the
watched replay independently reports baseline_bytes and limit_bytes against the
same card capacity. Reconstruct each entry of account for ordinary and applicable
in-place routes: max(raw peak_bytes) minus public.kept[name].beside and
library_work, plus shared_tables_and_code_bytes, fft_plans_bytes and
blas_work_bytes. All terms are nonnegative integers; no allocation may be
subtracted twice. Check the exact account key set and values, highest route and
bytes, highest.cold.first, and the original producer over_the_hard_limit flag
(which predates the replay). The absolute hard cap applies independently to the
aggregate, every raw ordinary/in-place peak, the cold max-of-two, and to the
watched peak against its own capacity. A valid exceedance is a resolved miss;
a missing or contradictory field is unresolved. The relative cap, sensitivity,
retirement and direction gates are unchanged.

The archive-level immutable library/source provenance (including the watched
process, required off-grid library, and complete matching mapped identities) and
contention audit remain separate mandatory pre-freeze checks. A numerical score
alone does not certify either; the current producer stamps are not sufficient
cryptographic evidence of loaded binaries.

## Memory and output

Primary ("strict") uses max(H peak, actual rules peak) + 2,097,152 bytes,
or H alone plus that allowance for structural rule absence. "zero_allowance"
and "sensitivity" respectively use the unamended cap and 101% of the unamended
cap, computed independently, never compounded. The hard device budget and
cold maximum do not receive any allowance. Retirement keeps the original
memory cap and separate screen; no retirement authorization follows from a
search pass.

`--named-diagnostic` explicitly scores archived **development** records with
named times and the original cap. It is rejected for any final manifest and
cannot produce a passing certification. Public scoring is default and fails
closed on missing evidence, including for development preflight. Existing
practice results are historical; do not overwrite or reclassify them.
