# Compose guard checkpoints consolidated and revalidated

The earlier two restricted correspondence diagnostics and their historical
notes are included **byte-for-byte** from their checkpoint branches:

- Window guards, `1e086da492018c21c7c2f0380204eccd6c77ad28`.
- Transform-cancellation guards, `ea8fc1464593eec471de4aee5141a40b2fafbfb4`.

This batch is based on main `ac82db120bb8574f35057ee26d33e9d5f6a5aeda`
after #365/#371/#372. The current header `runtime/common/compose.h`
was fetched and its local Git blob verified as
`09e6836241a5165c5541f69414bf24869e8c0d5a`.
The original header was `c742034904e00495f43ae9387de2cf826ae154ea`.
A full header diff shows the changed code is in the later grouping/plane
planning section; the checked `Maker::read`, `Maker::windows`,
`Maker::cancelled`, and `Token::even` bodies did not change.
The proof source blobs in both historical notes are also unchanged on
this main.

All original source diagnostics were compiled anew against the current
header using G++ 14.2.0. All original seeds were rerun, reproducing their
exact counts, and each diagnostic also received a fresh seed under UBSan.
No tolerance or test source changed.

## Window correspondence

| seed | admitted | empty-support refusal | partial-roll refusal | windows | positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72239223 | 2,291 | 298 | 418 | 13,643 | 368,793 |
| 921744889 | 3,903 | 466 | 638 | 23,129 | 629,701 |
| 6429304 | 3,859 | 482 | 666 | 22,871 | 622,266 |
| 839171009 (fresh, UBSan) | 3,880 | 484 | 643 | 22,951 | 617,307 |
| total | 13,933 | 1,730 | 2,365 | 82,594 | 2,238,067 |

18,028 chains (18,000 random + 28 fixed), no required live index omitted.
No memory-minimality claim: the actual extra positions were 29,105
in 2,864 conservative roll-chain windows. The remaining scope is that
of the original note.

## Cancellation correspondence

| seed | canceled | retained | LINEs removed | real/imag basis actions | quadrature comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72239224 | 615 | 603 | 1,232 | 77,072 | 5,268,480 |
| 921745003 | 1,043 | 975 | 2,088 | 128,048 | 8,559,872 |
| 6429461 | 1,027 | 991 | 2,056 | 129,008 | 8,684,800 |
| 839171017 (fresh, UBSan) | 1,060 | 958 | 2,122 | 129,008 | 8,802,304 |
| total | 3,745 | 3,527 | 7,498 | 463,136 | 31,315,456 |

7,272 chains (7,200 random + 72 fixed) checked without exact operator
mismatch; two previous and one new UBSan run passed. The original eight
negative witnesses were exercised on every seed.

Run the commands in the original notes, then use the same corresponding
UBSan binaries with arguments `839171009 5000` for the windows check and
`839171017 2000` for cancellation. Original guard mutants were checked on
the old source (the targeted guards are unchanged); they have not been
recompiled as part of this revalidation.

This only consolidates two independently executable diagnostics, their
historical notes, and new exact-current-source test evidence. No new
production/runtime/compiler/workflow or proof claims are made; in
particular, the recently added grouping / plane / last-store fusion paths
are **not** exercised by these diagnostics, and their validation remains
separate. No packaged native MRLang, Lean rerun, A40, or end-to-end
whole-program certificate is implied.
