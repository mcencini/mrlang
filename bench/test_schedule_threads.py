import unittest

from bench.schedule_threads import THREADS, cross_model, matched, transfer


class ThreadTransfer(unittest.TestCase):
    def setUp(self):
        common = dict(
            case="items",
            device="host",
            shape=[8, 8],
            draw="a",
            slab=2,
            coils=4,
            split="fit",
        )
        self.rows = []
        for n in THREADS:
            row = dict(common, threads=n)
            self.rows.append(dict(row, variant="plain", ms=2, working_MiB=1))
            self.rows.append(dict(row, variant="lines", ms=n, working_MiB=2))

    def test_flip_and_tie(self):
        pairs = list(matched(self.rows + [dict(self.rows[0], split="held", ms=0)]))
        result = transfer(pairs)
        self.assertEqual(result["mean_loss"], 1)
        self.assertEqual(result["clear_flips"], 1)
        self.assertEqual(transfer(pairs, 2)["mean_loss"], 0)

    def test_count_each_configuration_once(self):
        pairs = [
            (dict(draw=i, device=device), {4: ratio})
            for i, (device, ratio) in enumerate([("a", 0.6), ("a", 0.9), ("b", 1.2)])
        ]
        self.assertEqual(cross_model(pairs, 4)["opposite_over_5pct"], 1)
        self.assertEqual(cross_model(pairs[:2], 4)["configurations"], 0)

    def test_exact_matching(self):
        for field in ("draw", "device", "slab", "shape", "coils"):
            with self.subTest(field=field):
                changed = dict(self.rows[0], **{field: "different"})
                self.assertEqual(list(matched([changed, *self.rows[1:]])), [])
        with self.assertRaises(ValueError):
            list(matched(self.rows + self.rows))
