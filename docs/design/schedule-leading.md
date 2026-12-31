# Does protecting the rules prevent a large shortlist miss? (#412)

**A fourth slot still missed a plan twice as fast** on the #448
256 subset. For the 3% matrix slab normal (lines, ordinal 7), the
rules entry and all three score leaders use `launches`. Reserving one
slot for another traversal kept the winning `images` execution. Changing
the statistic used to select among retained names could not recover it.

## Equal-width comparison

Use only the [three pinned development exports](schedule-a40-rounds.md).
Before ranking, filter eligible names by reported peak bytes. Strict
uses the larger of the handwritten and rules peaks. The second scenario
adds 1%, rounding down to bytes.

- **Leading** reproduces the `_choices.leading` filter at #457 commit
  `372a0229`. Take the union of the rules and the three lowest predicted
  times. This takes four names if the rules are outside the top three.
- **Spill** keeps the rules and highest ranked challenger. Prefer a
  different traversal family for slot three, falling back to score
  order. If leading takes four names, fill slot four by score among
  remaining candidates.

Both lists return to native order. All ties keep that order. Select
by minimum or median over rounds 1–3 and evaluate against the lowest
median over rounds 4–9 across **all feasible names**. The oracle uses
later timings to choose among retained names. This separates pruning
loss from selection error.

## Coverage and worst loss

Both statistics and the oracle give the same counts within 5%. Worst
loss and median sum of trial samples are for minimum selection. Paired
cells give leading / spill.

| Export | Cap | Feasible names | Four slots | Different lists | Within 5% | Worst loss | Trial ms |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| #448 192 | Strict | 402 | 9 | 7 | 43 / 43 of 45 | 12.94% / 12.94% | 34.65 / 34.65 |
| #448 192 | +1% | 410 | 9 | 7 | 43 / 43 of 45 | 12.94% / 12.94% | 34.65 / 34.65 |
| #440 256 | Strict | 346 | 1 | 7 | 44 / 45 of 45 | 6.60% / 0.58% | 50.75 / 56.46 |
| #440 256 | +1% | 369 | 1 | 7 | 43 / 44 of 45 | 6.60% / 6.26% | 50.75 / 51.24 |
| #448 256 subset | Strict | 183 | 6 | 3 | 31 / 32 of 32 | 108.06% / 0% | 68.67 / 67.83 |
| #448 256 subset | +1% | 183 | 6 | 3 | 31 / 32 of 32 | 108.06% / 0% | 68.67 / 67.83 |

Median changes one choice at 192 for either policy under both caps.
Its worst loss becomes 12.95%. Both policies miss partial Fourier N
and readout last N. On #440 the only coverage gain comes from the
off-grid plane normal with uncertain peak measurements. Removing that
row gives 44/44 for both under strict and 43/44 under +1%. The same
exclusion at 192 gives 42/44 under both caps. Ten rows in each full
file and five in the subset lack named decisions.

For the #448 subset miss, the strict cap is 68 MiB. The rules entry
uses 68 MiB and takes 6.6490 ms. Three fused variants rank ahead of
`images` by score. The last of those predicts 3.1722 ms and takes
8.4176 ms. Spill exchanges it for the unfused `images` execution,
which predicts 3.2431 ms and takes 3.1958 ms with 36 MiB. The row
has no flagged peaks below workspace.

## Scope and reproduction

The measured caps are retrospective. Runtime admission uses workspace,
available room and slack. The replay omits wisdom, additional kernels,
near-score filtering, batched timing, patience and the memory preference
at final selection. The archived full sweeps interleave other names.
Trial sums exclude setup and warmups. These figures cannot establish
runtime speedups, memory feasibility or performance on new products.

```sh
for size in 192 256 256-chosen; do
  git show "a7a5eec6:bench/schedule_data/schedules-$size.jsonl.gz" |
    python -m bench.schedule_leading > "/tmp/leading-$size.json"
done
python -m unittest bench.test_schedule_leading
```
