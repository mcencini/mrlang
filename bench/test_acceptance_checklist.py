"""Check CPU decisions independently of full hardware acceptance."""

import pytest

from tools.check_acceptance import CHECKLIST, audit, host_decisions


def test_cpu_coverage():
    implemented, full, evaluated, completed, _ = audit(CHECKLIST.read_text())
    assert implemented == 53 and evaluated == 12
    assert full <= implemented and completed <= evaluated


def test_partial_evidence():
    row = "- [ ] **412.07** experiment\n"
    proof = "  - [x] CPU scope. [Host experiment](report.md)\n"
    assert host_decisions(row + proof + "  - [ ] Device scope. Timing", set()) == {
        "412.07"
    }
    for suffix in (
        proof + proof,
        proof + "  - [ ] Measure solve",
        "  - [x] CPU scope. Missing report",
    ):
        with pytest.raises(ValueError):
            host_decisions(row + suffix, set())


def test_unfinished_shared_checks():
    before, shared = CHECKLIST.read_text().split(
        "### Shared evidence required by the parents"
    )
    missing = shared.replace("  - [x] CPU scope.", "  - [ ] CPU scope.", 1)
    with pytest.raises(ValueError, match="missing shared CPU evidence"):
        audit(before + "### Shared evidence required by the parents" + missing)
