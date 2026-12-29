"""Diagnostic witness for #412, against main 8a4742b973bd1723966daeaab807c16965b72625.

Run from repository root with PYTHONPATH=. python docs/design/data/point4-peak-gate-witness.py.
These assertions describe current behavior, NOT desired acceptance criteria.
A zero *incremental* peak is not universally impossible: the specific known
invalid observation is the nonempty off-grid plane P4 reported in #412
issuecomment-8185585836. Do not treat unknown or invalid evidence as proof.
This fixture does not test CUDA allocation or claim that a real suite passed.
"""
from bench.schedule_evaluation import report

def observe(picked, reference, *, scope=True, candidate_peak=None):
    ref = dict(
        image_ok=True, paired=True, ms=[1.0] * 3, peak_measured=True,
        peak_bytes=reference, picked_peak_bytes=picked,
    )
    if scope:
        ref["peak_scope"] = "same measured scope"
    row = dict(
        case="nonempty-output-example", parent="passes", level="plan",
        decision="only", selected="a", trial_ms={}, skip_reason="only",
        candidates=[dict(name="a", state="eligible",
                         peak_bytes=picked if candidate_peak is None else candidate_peak)],
        evaluation_ms={"a": [1.0] * 3}, wrong_results={},
        enumeration_complete=True, reference=ref,
    )
    manifest = dict(cases=[row["case"]], handwritten=[row["case"]])
    return report(manifest, [row])["point4"]

if __name__ == "__main__":
    cases = [
        ("positive control", 64, 80, True, None, True),
        ("higher peak", 81, 80, True, None, False),
        ("unknown peak", None, 80, True, None, False),
        ("zero picked peak", 0, 80, True, None, True),
        ("zero both", 0, 0, True, None, True),
        ("missing scope", 64, 80, False, None, True),
        ("stale picked peak: candidate actually exceeds cap", 64, 80, True, 128, True),
    ]
    for name, picked, ref, scope, candidate, observed in cases:
        got = observe(picked, ref, scope=scope, candidate_peak=candidate)
        print(name, got)
        assert got == observed, (name, got, observed)
