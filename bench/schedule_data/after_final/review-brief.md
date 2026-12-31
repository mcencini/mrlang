# For the reviewer of the freeze (issue 412, second final test)

You decide whether this may be frozen.  You have not worked on it.  Do not ask the authors
what they think before you have written down your own answer.

Read, in this order:

1. The protocol: issue 412, comments 8197381356, 8197610569, 8197420585, 8214528483, and
   `bench/schedule_v2_score_contract.md` at a738c358.
2. The first result: comment 8252435771, and its causes in 8252868891.
3. The judge's ruling 8261255583 and its audit 8261351565.
4. `second-test.md` beside this file.
5. The scorer change, `mean_reference.patch`, against a738c358.
6. The runner and `check_runner.py`: `bench/schedule_data/frozen_v2/`, on the branch and
   with the sha256 that the freeze record names.
7. The freeze record and the development archives that it names.

Answer each with yes or no, and what you looked at:

- Does the scorer change do what the ruling says, and nothing else?  Try to get a wrong row
  past it.  Is there a way in which it makes a pass easier that the ruling does not name?
- Does the runner meet each condition of the ruling and each point of the audit?
- Do your own runs of the scorer on the raw development rows give the numbers of the record,
  with the mean and with `--single-reference`?
- Are commit, libraries, runner, generator and scorer those that the campaign used?
- Was any of 104, 112, 208 and 232 measured or looked at before?
- Is something known to be wrong, and not named in the record?
- Does the way of drawing leave anybody a choice?

Post the answer on issue 412.  One "no" is enough to stop.
