# Dictionary switching reference: score-precision transition

Independent review checkpoint for [#310](https://github.com/mcencini/mrlang/pull/310)
and [#329](https://github.com/mcencini/mrlang/pull/329); no changes to the
production dictionary, formula runtime, CI, or test tolerances. The
reviewed heads are [a5353e2](https://github.com/mcencini/mrlang/commit/a5353e2fb7ca7fad27ddeda73f97006f8367360b)
and [34dfe15](https://github.com/mcencini/mrlang/commit/34dfe15c12d2fbd32e07b6f1f36f9e138d712205).
Recheck after #329's final hardware-tested head is stable.

## Concrete integration break

[#310's new test](https://github.com/mcencini/mrlang/blob/a5353e2fb7ca7fad27ddeda73f97006f8367360b/src/tests/test_dictionary_switching_moments.py#L29-L37)
imports and checks `dictionary_library("cpu")`. #329 removes that symbol and
[_dictionary.py:102–107](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/mrlang/_dictionary.py#L102-L107)
instead uses `formula_library`; both `moments_library` and `formula_library`
exist at
[_runtime.py:636–654](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/mrlang/_runtime.py#L636-L654).
An unchanged #310 test would fail on import, not skip or reach its
reference assertions, on the reviewed #329 head. The follow-up should
change the capability import and guard to
`formula_library("cpu")`, leaving the moments guard and all actual
assertions unchanged. Coordinate depending on merge order; do not
silently suppress missing imports or bypass the test.

## Physical switching is different from numerical ties

The #310 analytic reference integrates the Gaussian tails for two
orthogonal unit atoms, selecting the first when `|b + sigma Z| <= a`.
This is a mathematical continuous-noise reference. The native test
constructs float32 inputs with `a = 1`, `b = (+0.96, -0.96, 2.2)` and
`sigma = 0.2`
([lines 10–26, 39–49](https://github.com/mcencini/mrlang/blob/a5353e2fb7ca7fad27ddeda73f97006f8367360b/src/tests/test_dictionary_switching_moments.py#L10-L49)).
Its nominal near-boundary voxel is 0.04 away from the boundary, not a
roundoff-scale tie. Its existing Monte Carlo tolerance (0.008) and
fixed-atom gradient tolerance (1e-6) measure different errors;
neither assumes double-precision scores. Keep both exactly as written.
Do not replace the continuous analytic oracle with rounded arithmetic.

For the ideal identity-atom case with exact score comparison after input
rounding to float32, the first-index tie extends the true boundary only
through `1 < |b + sigma Z| <= 1 + 2^-24`. The two thin intervals have
total probability at most `2 * 2^-24 / (0.2 * sqrt(2*pi))`, about
2.38e-7 per draw. At 64 × 2048 draws this is under 0.032 expected affected
draws per case. This is only an illustration of rounding at the identity
boundary, not a bound for general native score arithmetic or a claim that
the #310 native test has passed.

## Separate deterministic regression after #329

#329 explicitly documents single scores even for double-precision images
([lines 24–31](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/mrlang/_dictionary.py#L24-L31)).
Match and projection select from a float32 image, but compute the
selected scale/projection from the original double image
([lines 132–175](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/mrlang/_dictionary.py#L132-L175)).
The derivative uses the same fixed saved selected atom
([lines 190–211](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/mrlang/_dictionary.py#L190-L211)).
Existing #329 randomized tests compare with a wide score-gap reference
and scale at the selected index (not necessarily exact winning index;
[test_dictionary.py:84–96](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/tests/test_dictionary.py#L84-L96)).
They also exercise exact duplicate atoms in a complex64 image and
gradchecks away from switches
([lines 155–169, 192–208](https://github.com/mcencini/mrlang/blob/34dfe15c12d2fbd32e07b6f1f36f9e138d712205/src/tests/test_dictionary.py#L155-L208)).
No dedicated deterministic double-image rounding-created tie appears in
the reviewed test file.

Test an identity dictionary with exact dyadic doubles:

| Case | Input (both signs of b) | Exact winner | Single-score winner | Expected double projection |
| --- | --- | --- | --- | --- |
| Rounded tie | a=1+2^-28, b=±(1+2^-26) | 1 | 0 | (a, 0) |
| Separated | a=1+2^-28, b=±(1+2^-22+2^-28) | 1 | 1 | (0, b) |

Both winning original components have nonzero low bits lost in float32.
Thus an exact comparison with the expected projection detects accidental
double-score selection and accidental float32 scale/projection even if a
generic score-gap check passes. The tie is exact only *after* input
rounding; the mathematical winner is well-defined and different.

After #329 is stable, put these cases into a small native regression
using the existing dictionary test backend fixture, checking index,
scale dtype and value, `Dictionary.project`, and `InDictionary.prox`
agreement. For differentiable `prox`, use a direction or cotangent
(0, 1) at the rounded tie: the recorded first atom gives zero; at the
separated point the recorded second atom gives (0, 1). Do not apply a
central finite-difference gradcheck at the score boundary. Where
practical exercise both exhaustive and bounded matching backends on
their supported workloads; do not modify native algorithm selection,
precision policy, or tolerances in this checkpoint.

## Local verification

`python verification/diagnostics/dictionary_score_precision_reference.py`
runs four independent standard-library checks. This is evidence for the
exact dyadic construction and ideal rounding semantics only. It is not
a native CPU/GPU integration pass and does not resolve or supersede
Claude's A40 validation. No tracker acceptance box is claimed complete.
