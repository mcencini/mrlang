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
