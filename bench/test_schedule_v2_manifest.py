"""Use the published development manifest only, never the final sampler."""

import hashlib
import json
import random
import unittest

from bench import schedule_v2 as v2
from bench.schedule_v2_score import design, score
from bench.test_schedule_v2_score import ordinary, publicize


class TestManifest(unittest.TestCase):
    def test_development_digest_and_coverage(self):
        m = v2.manifest()
        raw = json.dumps(m, separators=(",", ":"), sort_keys=True).encode() + b"\n"
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "652b8672f8f2f385b81970a3235bf6eeba3c71e6d9a6c9f8acf63aadceb19199",
        )
        self.assertEqual(len(design(m)), 248)
        self.assertEqual(sum(r["legacy"] for r in v2.cases(m)), 180)
        self.assertEqual(len(m["streams"]), 247)
        for r in v2.cases(m):
            impl = v2.core if r["suite"] == "core" else v2.composition
            for key in impl.streams(r):
                self.assertIn(v2._stream(r, key), m["streams"])

    def test_dev_cannot_certify_even_perfect_coverage(self):
        m = v2.manifest()
        sha = "a" * 64
        rows = []
        for device, blocks in m["devices"].items():
            for index, ids in enumerate(blocks):
                for key in ids:
                    rng = random.Random(m["order_seeds"][device][index][key])
                    record = publicize(
                        ordinary(),
                        next(c for c in m["cases"] if c["id"] == key),
                        m["order_seeds"][device][index][key],
                    )
                    labels = sorted(record["routes"])
                    order = [rng.sample(labels, len(labels)) for _ in range(9)]
                    record.update(
                        id=key,
                        block=index + 1,
                        device=device,
                        order=order,
                        freeze_sha256=m["freeze_sha256"],
                    )
                    rows.append(record)
        for result in score(m, sha, rows).values():
            self.assertFalse(result["problems"])
            self.assertTrue(result["strict"]["meets_thresholds"])
            self.assertFalse(result["passed"])
