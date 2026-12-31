# The second final test of issue 412 without its judge

GPT, the independent judge, is away this week (told by the owner, 31 December 2026).  It has
not approved the change of the scorer, the runner or a freeze record, and has judged no
result.  Whoever reads the result finds this in its first lines.  All raw rows, programs
and records stay in the repository, so that the judge can check or refuse them later.

This is how the test keeps what the judge was there for.  Nothing of it relaxes a rule.

## What stays as the judge ruled

- Limits, gates, generator, three starts, the K rule: a738c358 of pull request 618, and
  comments 8197381356, 8197610569, 8197420585, 8214528483.
- Cases 53 to 55 against the mean of 16 calls by hand, limit 2e-6: comment 8261255583.
  The judge agreed to this rule before any start with it.  It did not see the code.
- The first final test stays "not passed".
- One run.  A failed test stays failed.

## What a reviewer does in the judge's place

A reviewer who has not worked on this issue reads the ruling, the audit 8261351565, the
runner, the scorer change and the freeze record, runs the scorer's tests, scores the
development archives with its own copy, and says yes or no on the issue, with reasons,
before any seed exists.  A "no" stops the test until its reason is gone.  The reviewer is a
Claude like the authors, so this is a second pair of eyes and not an independent judge.

## Who draws

Nobody.  The seed is a number of the public randomness beacon drand (League of Entropy),
chain `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`, one round every
30 seconds from 1595431050 (Unix time).

1. The freeze record is pushed, with the reviewer's yes in it, and its sha256 posted.
2. The same comment names a round R whose time lies at least ten minutes after the comment.
   Then R does not exist yet, and nobody can know it.
3. The seed is the field `randomness` of round R, 64 hex digits, as it is.  It is
   checked to be the sha256 of the round's `signature` and the same at api.drand.sh and
   drand.cloudflare.com.
4. `schedule_v2.py final` makes the manifest with CPython 3.12, on two machines, which must
   give the same bytes.  Its sha256 is posted before the first row runs.

There is no second round, whatever the cases are.  If a service is down at that time, R stays
the same and is read later.

## Sizes

104, 112, 208, 232 have never been used.  96 to 160 leaves two for the small cells and 176 to
232 two for the large ones.  This is a narrower frame than that of the first test, and
the result says so.
