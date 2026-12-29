"""Grouped validation and paired comparisons on synthetic traces."""

import unittest

from bench.schedule_rank import (
    cross_fit,
    features,
    fit,
    orders,
    prepare,
    recurring,
    replay,
)


def row(seed, shape):
    return dict(
        level="plan",
        case=dict(seed=seed, input=shape, output=shape, threads=1),
        parent="cpu",
        candidates=[
            dict(name="3d [round1]", state="eligible", moved_bytes=512, work_bytes=0),
            dict(
                name="3d [2*line1]", state="eligible", moved_bytes=1024, work_bytes=256
            ),
        ],
        selected="3d [round1]",
        evaluation_ms={"3d [round1]": [4] * 6, "3d [2*line1]": [1] * 6},
        wrong_results={},
        trial_ms={},
        decision="formula",
        skip_reason="development",
    )


class Rank(unittest.TestCase):
    def test_structure_with_repeated_parts(self):
        c = dict(
            name="3d 3*[+round0 2*round0 line2(2|1) round0+]",
            work_bytes=0,
            moved_bytes=512,
        )
        x = features(c, (12, 4, 8), rich=True)
        self.assertEqual(x["round_repeat"], 2 / 5)
        self.assertEqual(x["round_log_stride"], 4)
        self.assertAlmostEqual(x["round_log_odd"], 1.267970000576925)
        self.assertEqual(x["round_row"], 2 / 5)
        self.assertEqual(x["line_extra"], 2 / 5)

    def test_miss_must_repeat(self):
        first = prepare([row(0, [4, 4, 4])])
        weights = {0: fit(first)}
        second = row(0, [4, 4, 4])
        self.assertIn(0, recurring(first, prepare([second]), weights))
        second["evaluation_ms"][second["selected"]] = [1] * 6
        self.assertEqual(recurring(first, prepare([second]), weights), {})

    def test_expanded_axes(self):
        c = dict(name="3d 3*[2*round2 inner line0]", work_bytes=0, moved_bytes=1024)
        counts = features(c, (2, 4, 8))
        self.assertEqual(counts["round"], 0.5)
        self.assertEqual(counts["inner"], 0.25)
        self.assertEqual(counts["last"], 0.75)
        self.assertEqual(counts["round_log_length"], 1.5)
        with self.assertRaises(ValueError):
            features(dict(c, work_bytes=None), (2, 4, 8))

    def test_neither_orientation_leaks(self):
        rows = [row(i, [2, 4, i + 2]) for i in range(8)]
        rows.append(row(11, [4, 2, 2]))
        first = cross_fit(prepare(rows))
        for r in (rows[0], rows[-1]):
            r["evaluation_ms"]["3d [round1]"] = [0.01] * 6
        second = cross_fit(prepare(rows))
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[11], second[11])
        self.assertEqual(first[0], first[11])

    def test_separate_trials(self):
        trace = row(0, [4, 4, 4])
        data = prepare([trace])
        weights = fit(data)
        self.assertEqual(orders(data[0], weights)["pair"][0], "3d [2*line1]")
        trace["evaluation_ms"]["3d [round1]"] = [0.1] * 3 + [4] * 3
        stats = replay(prepare([trace]), {0: weights}, trials=3)
        self.assertEqual(stats["pair"]["max_loss"], 0)
        self.assertEqual(stats["pair_trial"]["max_loss"], 3)

    def test_require_matched_rounds(self):
        trace = row(0, [2, 4, 6])
        trace["evaluation_ms"]["3d [2*line1]"].pop()
        with self.assertRaises(ValueError):
            prepare([trace])

    def test_paired_fit_ignores_common_clock_drift(self):
        trace = row(0, [2, 4, 6])
        baseline = fit(prepare([trace]))
        for times in trace["evaluation_ms"].values():
            times[0] *= 30
            times[1] *= 100
            times[2] *= 3
        self.assertEqual(fit(prepare([trace])), baseline)

    def test_missing_numerical_check(self):
        trace = row(0, [2, 4, 6])
        del trace["wrong_results"]
        with self.assertRaises(ValueError):
            prepare([trace])
