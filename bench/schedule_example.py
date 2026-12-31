"""Emit a synthetic plan file or its independent manifest for #412."""

import argparse
import json


def case(name):
    return dict(
        product=name,
        direction="A",
        input=[8, 8],
        split="synthetic",
        target="synthetic",
        build="demo",
        precision="complex64",
        budget_bytes=8192,
    )


def manifest():
    cases = [case("mixed"), case("refused")]
    return dict(cases=cases, handwritten=cases)


def rows():
    yield dict(
        case=case("mixed"),
        level="plan",
        parent="synthetic",
        candidates=[
            dict(
                name="wide",
                state="eligible",
                work_bytes=512,
                moved_bytes=4096,
                peak_bytes=4096,
                image_error=1e-7,
                launches=1,
                kernels=[
                    dict(
                        blocks=8,
                        threads=128,
                        shared_bytes=1024,
                        registers_per_thread=32,
                        stack_bytes=None,
                        spill_bytes=None,
                    )
                ],
            ),
            dict(
                name="small",
                state="eligible",
                work_bytes=256,
                moved_bytes=6144,
                peak_bytes=3072,
                image_error=2e-7,
                launches=2,
                kernels=None,
            ),
            dict(
                name="oversized",
                state="over_budget",
                reason="workspace exceeds budget",
                work_bytes=16384,
            ),
        ],
        selected="wide",
        decision="trial",
        shortlist=["wide", "small"],
        trial_ms={"wide": 1.01, "small": 1.07},
        wrong_results={},
        evaluation_ms={"wide": [1.03, 1.04, 1.05], "small": [1.01, 1.00, 0.99]},
        reference=dict(
            paired=True,
            ms=[1.10, 1.11, 1.09],
            image_ok=True,
            peak_measured=True,
            picked_peak_bytes=4096,
            peak_bytes=5120,
        ),
    )
    yield dict(
        case=case("refused"),
        level="plan",
        parent="synthetic",
        candidates=[
            dict(name="absent", state="not_compiled", reason="missing specialization"),
            dict(name="", state="not_representable", reason="unsupported factor"),
        ],
        selected=None,
        decision="none",
        skip_reason="no eligible way",
        trial_ms={},
        wrong_results={},
        evaluation_ms={},
        reference=dict(
            paired=True, ms=[2.0, 2.1, 2.0], peak_bytes=4096, peak_measured=False
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true")
    for record in [manifest()] if parser.parse_args().manifest else rows():
        print(json.dumps(record, allow_nan=False))
