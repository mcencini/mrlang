# Why the #457 leading filter keeps 116 of 122 within 5%

At commit `011a7911` the three requested roles do not necessarily
produce three names. **Four normal operators lose a winning third
name** on the strict [#456 development replay](schedule-a40-rounds.md).
That explains the difference between 116/122 for the pinned function
and 120/122 for spill. Even perfect selection from the retained names
gives those same counts. The [earlier filter](schedule-leading.md)
at `372a0229` used a different rule.

## Three filters

Start in native order after applying the retrospective peak cap.
Break prediction ties in that order. Return each list to native order.

- **Leading** keeps the rules name, the fastest predicted name and
  the fastest predicted name in another traversal family than the
  prediction winner. It takes their union. Traversal is the first
  word of the final name component, so `planes 16` and `planes 8`
  count as one family.
- **Fill** starts with leading and fills vacant slots in prediction
  order until it has three distinct names or runs out.
- **Spill** from #456 keeps the rules and the fastest predicted
  challenger distinct from the rules. For slot three it prefers
  a traversal family absent from both and otherwise uses score order.

Among 122 strict rows, leading takes one name on 45, two on 74 and
three on 3. On 93 rows it could have kept more. Of those, 58 have
only one traversal family. Of the rest, the rules are already the
prediction winner on 22 and already the alternate on 13. Fill and
spill agree on 121 lists. On the #448 256 subset's 25% matrix slab
normal both retain the winning `images` name but disagree on a peer.

## What the lost slots cost

The four additional misses all come from the full #440 256 export.
Ordinals count from zero, including rows without decisions. Times are
medians over rounds 4–9 in ms. None of these rows has a flagged peak.

| Ordinal | Normal | Best retained by leading | Added winner | Loss |
| ---: | --- | ---: | ---: | ---: |
| 10 | Volume 25% | 19.7656 | 18.3452 | 7.74% |
| 13 | Volume 3% | 19.7902 | 18.4026 | 7.54% |
| 16 | Matrix slab 25% | 21.2905 | 12.9935 | 63.86% |
| 47 | Readout last | 19.8093 | 18.3501 | 7.95% |

On the volume and readout rows the predicted leader is `planes 16`.
The rules entry `launches 1` also fills the alternate role. Both
comparators add second-ranked `planes 8`. The slab has only `launches`.
Leading keeps widths 3 and 4 of a fused sequence. Both comparators
also keep the third-ranked unfused sequence at width 4.

Select the smallest time in rounds 1–3, then compare the selected
name to the fastest feasible median over rounds 4–9. Each pair below
gives leading / spill. Fill has the same width and coverage as spill.

| Export | Decisions | Strict names | Strict within 5% | +1% names | +1% within 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| #448 192 | 45 | 77 / 124 | 43 / 43 | 80 / 124 | 43 / 43 |
| #440 256 | 45 | 66 / 115 | 41 / 45 | 66 / 115 | 40 / 44 |
| #448 256 subset | 32 | 59 / 86 | 32 / 32 | 59 / 86 | 32 / 32 |
| Total | 122 | 202 / 325 | 116 / 120 | 205 / 325 | 115 / 119 |

The remaining two strict misses are the partial Fourier and readout
last normals at 192. Adding 1% to the cap adds a partial Fourier miss
on #440 for all three policies. Excluding the two uncertain off-grid
rows gives 114/120 versus 118/120 strict. All 25 rows without named
decisions stay outside the comparison.

Spill retains 123 extra names under the strict cap. The sum of the
three archived trial times across names and products rises from 7.24
to 11.64 seconds (11.69 for fill). These are interleaved full sweeps.
The cap uses the larger measured peak of the rules and handwritten
reference. This replay cannot establish runtime admission, isolated
trial latency, the effect of wisdom or generalization to new products.

## Reproduction

The command pins both the decompressed exports and the complete source
file by SHA-256. With `--choices`, it isolates just `leading` from that
file and checks its ordered output against an independent reconstruction
on every decision under each cap, 244 comparisons. It skips module
initialization and needs no GPU. Without that option the replay reports
`checked=false` and uses only the reconstruction.

```sh
out=$(mktemp -d)
git show 011a7911:src/mrlang/_choices.py > "$out/choices.py"
for size in 192 256 256-chosen; do
  git show "a7a5eec6:bench/schedule_data/schedules-$size.jsonl.gz" |
    python -m bench.schedule_overlap --choices "$out/choices.py" > "$out/$size.json"
done
python -m unittest bench.test_schedule_leading bench.test_schedule_overlap
```

## Should every vacancy be filled?

[Selective backfill](../../bench/schedule_selective.py) takes the
leading list unchanged when it has one or three names. With exactly
two names, add the lowest predicted cost outside the list if available.
Keep native order for ties and for the final list. This post hoc rule
recovers the four omitted winners above while skipping the expansion
of singleton lists.

At #457 revision `92cd2fcc`, the complete `_choices.py` has the same
digest as at `011a7911`. The replay checks the pinned function for both
caps on all 122 decisions. Using rounds 1–3 as before gives the following
totals. Each sample is one name in one archived round.

| Cap | Filter | Names | Samples | Sum, s | Within 5% | Worst loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strict | Leading | 202 | 606 | 7.24 | 116 | 63.86% |
| Strict | Selective | 262 | 786 | 9.54 | 120 | 12.94% |
| Strict | Fill | 325 | 975 | 11.69 | 120 | 12.94% |
| +1% | Leading | 205 | 615 | 7.26 | 115 | 63.86% |
| +1% | Selective | 268 | 804 | 9.57 | 119 | 12.94% |
| +1% | Fill | 325 | 975 | 11.64 | 119 | 12.94% |

Try every choice of three trial rounds from nine. Select by minimum
on those three and score against the fastest feasible median on the
other six. All 84 splits give the same coverage counts in the table.
At either cap, leading's worst loss ranges from 63.83% to 63.99%
(#440 256 ordinal 16). Both alternatives range from 12.94% to 13.10%
(#448 192 ordinal 47). These splits reuse measurements and only test
round sensitivity.

**One decision changes despite equal coverage.** Under the strict cap
on regular 3 × 2 forward (#448 192 ordinal 40), selective keeps
`launches 7` where fill selects `launches 4`. Its median is 2.85–3.13%
slower across splits. All other strict selections agree, and all
selections agree at +1%. Selective saves 189 samples (19.4%) and
2.143–2.149 summed seconds against strict fill. At +1% it saves
171 samples (17.5%) and 2.064–2.070 seconds.

The sums count even singleton lists. In #457, `_composed.py` may
adjust costs and add a separate kernel option after leading.
`_choices.pick` can skip trials entirely, filter by predicted proximity,
stop on a time budget or prefer lower memory. A live comparison would
need first-call time and the actual names tried under these controls.

```sh
out=$(mktemp -d)
git show 92cd2fcc:src/mrlang/_choices.py > "$out/choices.py"
for size in 192 256 256-chosen; do
  git show "a7a5eec6:bench/schedule_data/schedules-$size.jsonl.gz" > "$out/$size.gz"
done
python -m bench.schedule_selective "$out/choices.py" "$out"/*.gz > "$out/splits.json"
python -m unittest bench.test_schedule_selective
```
