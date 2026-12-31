"""Audit the fixed CPU checklist against the original cross-target rows.

This reports recorded decisions. It cannot certify the linked evidence.
Run from any directory. No repository network access is needed.
"""

import re
from pathlib import Path

CHECKLIST = Path(__file__).resolve().parents[1] / "docs/design/acceptance-checklist.md"
# Total original rows and the subset assigned to evaluation.
BASE = {
    294: (4, {4}),
    254: (20, {10, 13, 16, 20}),
    259: (10, {10}),
    290: (11, {3, 11}),
    287: (8, {8}),
    173: (5, {4, 5}),
    412: (7, {7}),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def audit(text):
    before, implementation = text.split("## 1. Complete implementation and integration")
    implementation, evaluation = implementation.split(
        "## 2. Validate complete programs"
    )
    evaluation, review = evaluation.split("## 3. Review evidence")
    states = []
    for phase, section in enumerate((implementation, evaluation), start=1):
        rows = re.findall(r"^- \[([ x])\] \*\*(\d+\.\d+)\*\*", section, re.M)
        wanted = {
            f"{issue}.{n:02}"
            for issue, (total, later) in BASE.items()
            for n in range(1, total + 1)
            if (n in later) == (phase == 2)
        }
        seen = {key for _, key in rows}
        require(
            len(rows) == len(seen) and seen == wanted,
            f"duplicate or misplaced Phase {phase} rows {seen ^ wanted}",
        )
        states.append({key for mark, key in rows if mark == "x"})
    implemented, evaluated = states
    remaining = 65 - len(implemented) - len(evaluated)
    require(f"**{remaining} remain open**" in before, "stale baseline count")
    require(
        f"{53-len(implemented)} are in phase 1 and {12-len(evaluated)} in phase 2"
        in before,
        "stale phase counts",
    )
    # A partial CPU decision must be recorded separately and link to evidence.
    host = set()
    for block in re.split(r"(?m)(?=^- \[[ x]\] \*\*\d+\.\d+\*\*)", implementation)[1:]:
        key = block.split("**")[1]
        marks = re.findall(r"^  - \[([ x])\] CPU scope\. (.+)$", block, re.M)
        require(len(marks) <= 1, f"duplicate CPU decision for {key}")
        if marks and marks[0][0] == "x":
            require("](" in marks[0][1], f"missing CPU evidence for {key}")
            host.add(key)
        if key in host or key in implemented:
            require(
                not re.search(r"^  - \[ \] (?!Device scope\.)", block, re.M),
                f"unfinished CPU substep for {key}",
            )
    summary = re.findall(
        r"^\| #(\d+) \| (\d+)/(\d+) \| ([^|]+) \|", implementation, re.M
    )
    require(
        len(summary) == len(BASE) and {int(n) for n, *_ in summary} == set(BASE),
        "missing or duplicate workstream",
    )
    for n, checked, count, extra in summary:
        ids, later = BASE[int(n)]
        complete = {k for k in implemented if k.startswith(n + ".")}
        partial = {k for k in host - implemented if k.startswith(n + ".")}
        listed = set() if extra == "—" else {n + "." + i for i in extra.split(", ")}
        require(
            (int(checked), int(count)) == (len(complete), ids - len(later)),
            f"stale row count for {n}",
        )
        require(listed == partial, f"CPU scope mismatch for {n}")
    require(len(implemented | host) == 53, "incomplete CPU implementation review")
    require(
        "**" + str(len(implemented)) + "** meet the original requirement"
        in implementation,
        "stale full requirement count",
    )
    require(
        "**" + str(len(host - implemented)) + "** have a separate checked CPU scope"
        in implementation,
        "stale CPU scope count",
    )
    reviews = re.findall(r"^- \[([ x])\] CPU review for #(\d+)", review, re.M)
    require(
        len(reviews) == len(BASE) and {int(n) for _, n in reviews} == set(BASE),
        "missing or duplicate CPU review",
    )
    return (
        len(implemented | host),
        len(implemented),
        len(evaluated),
        sum(m == "x" for m, _ in reviews),
    )


if __name__ == "__main__":
    cpu, full, evaluation, reviews = audit(CHECKLIST.read_text())
    print(f"Phase 1 CPU {cpu}/53, full requirements {full}/53")
    print(f"Phase 2 full evaluations {evaluation}/12")
    print(f"Phase 3 CPU reviews {reviews}/7")
