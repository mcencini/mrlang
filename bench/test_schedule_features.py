import unittest

from bench.schedule_features import crossover, reuse_bound, unbatched_lines, witnesses


class Features(unittest.TestCase):
    def test_missing_is_unknown(self):
        self.assertIsNone(unbatched_lines(["LINE"], None))
        self.assertIsNone(unbatched_lines(None, True))
        self.assertIsNone(crossover(None, 1, 0.5))
        self.assertIsNone(crossover(1, None, 0.5))
        for args in ((0, 2, 1), (2, False, 0), (1, 1, float("nan")), (4, 2, 2)):
            with self.assertRaises(ValueError):
                crossover(*args)

    def test_threshold(self):
        for old, new in ((4, 2), (7, 3), (3, 5), (1, 1)):
            for alpha in (0, 0.1, 0.5, 1):
                saving = crossover(old, new, alpha)
                self.assertAlmostEqual(1 / old**alpha, (1 - saving) / new**alpha)

    def test_retrospective_witnesses(self):
        report = witnesses()
        losses = report["372_traffic_only_loss"]
        self.assertAlmostEqual(losses[192], 3.74 / 3.32 - 1)
        self.assertEqual(losses[128], 0)
        self.assertEqual(losses[256], 0)
        self.assertEqual(report["402_moved"]["tied"], 6)
        self.assertEqual(report["402_moved_then_unbatched"]["agree"], 3)
        self.assertEqual(report["402_moved_then_unbatched"]["tied"], 3)
        self.assertEqual(report["371_unbatched"]["agree"], 1)
        self.assertIsNone(report["375_traffic_saving"])
        sweep = report["sweep"]
        self.assertEqual(sweep[0]["372_pairs"]["agree"], 3)
        self.assertEqual(sweep[-1]["372_pairs"]["agree"], 2)

    def test_shelved_input_alone(self):
        self.assertEqual(reuse_bound(1, 8, 8), 0)
        self.assertEqual(reuse_bound(8, 8, 0), 7 / 8)
        self.assertIsNone(reuse_bound(8, 8, None))
        for args in ((True, 8, 8), (2, 0, 4), (2, 8, -1)):
            with self.assertRaises(ValueError):
                reuse_bound(*args)
        report = witnesses()
        sweep = report["sweep"]
        middle = next(row for row in sweep if row["alpha"] == 0.5)
        bound = report["375_forward_max_saving_by_map_bytes"]
        self.assertEqual(bound[8], 56 / 128)
        self.assertEqual(bound[4], 56 / 96)
        self.assertLess(bound[8], middle["375_forward_required_saving"])
        self.assertGreater(bound[4], middle["375_forward_required_saving"])
        self.assertEqual(middle["372_pairs"]["agree"], 3)
