# Fresh CPU development check of the four-worker traversal choice

## Protocol recorded before timing

Keep [#792's rule](cpu-worker-ties.md) unchanged. Consider the same
plan by parts instead of strips only with four parts on four workers
and no extra reported work bytes. The two products that motivated it
were small. Test transfer to the following deliberately constructed
families, selected after checking plan availability without timing.

- Use uncentered unitary FFT, a deterministic phase ramp varying over
  the last batch axis and inverse FFT. Test each spatial axis in turn
  on 6×18×20, 12×20×30, 32×36×40 and 40×54×60. These grids include
  extents outside the earlier development generator's size choices.
- Test both a single batch of four and two axes of two (24 products).
  Include a single batch of three as a control on every axis and size
  (12 products). Show the hypothetical result of removing the team
  guard for those controls. No timing-based exclusions or retuning.
- Run two fresh processes, pinned to CPUs 0–3. Reverse product order
  in the second process. Use the existing named CPU measurement with
  two warmups and eleven shuffled rounds, changing only the shuffle
  key by 1000 between recordings. Include the unforced control. Check
  every eligible name, its explicitly forced handle and the control for
  overwrite and addition against the complex128 factor chain at 2e-5.
- Compare each switched median with first-listed strips and separately
  with the unforced median. Count ratios over 1.05, including repeated
  regressions on the same product. Report coverage within 5% of the
  fastest named median before and after the rule, and median ratios
  by axis and spatial size. A repeatable regression beyond 5% disproves
  a general safe-switch claim. No new threshold will be fit here.

This is CPU development work only. It reads no campaign cases or timings.
