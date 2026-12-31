import unittest

from bench.schedule_residuals import report


def way(plan, ms, traversal="launches 1", **changes):
    candidate = dict(
        name=f"given / 2d 8*[{plan}] / {traversal}",
        state="eligible",
        off=0,
        round_ms=[ms, ms * 2, ms / 2],
        median_ms=99,
        predicted_s=0.001,
    )
    return candidate | changes


def row(*ways, ordinal=0, build="lib"):
    case = dict(
        run={"build": build},
        generator="fixture",
        seed=1,
        size=32,
        coils=8,
        group="lines",
        ordinal=ordinal,
        way="A",
    )
    return dict(case=case, candidates=ways, wrong_results={})


class Residuals(unittest.TestCase):
    def test_width_and_traversal_match_the_same_plan(self):
        x = row(
            way("line1", 1),
            way("line1", 4, "launches 12"),
            way("line1", 1, "planes 8"),
            way("line1", 8, "images"),
            way("line0", 10, "planes 8"),
        )
        factors = report([x])["factors"]
        width = factors["widest_vs_narrowest_launches"]
        self.assertAlmostEqual(width["median_factor"], 4)
        self.assertAlmostEqual(factors["planes_vs_launches"]["median_factor"], 0.5)
        self.assertAlmostEqual(factors["images_vs_launches"]["median_factor"], 4)

    def test_pick_ratio_uses_predictions_and_controls_for_axes(self):
        x = row(
            way("line1>", 4),
            way("line1 pick", 6, predicted_s=0.003),
            way("line1 pick", 7, "launches 3"),
            way("line0 pick", 9),
            way("line1> pick", 8),
        )
        result = report([x])["factors"]["separate_vs_attached_pick"]
        self.assertAlmostEqual(result["median_factor"], 0.5)
        self.assertEqual(result["below_one"], 1)

    def test_one_vote_per_row_and_missing_name_features(self):
        wide = row(*(way("line1", 8, f"launches {i}") for i in range(1, 21)))
        narrow = row(way("line1", 2, "unknown"), ordinal=1)
        result = report([wide, narrow])
        total = result["factors"]["observed_vs_predicted"]
        self.assertAlmostEqual(total["median_factor"], 4)
        self.assertEqual(result["skipped"]["unparsed_for_contrasts"], 1)

    def test_missing_and_external_evidence(self):
        x = row(
            way("line0", 1, predicted_by="another"),
            way("line1", 1, state="not_compiled"),
            way("line2", 1, predicted_s=None),
            way("pick", 1, off=2e-6),
            way("round1", 1, round_ms=[float("nan")]),
            way("inner", 1),
        )
        x["wrong_results"][x["candidates"][-1]["name"]] = "bad"
        result = report([x])
        self.assertEqual(result["factors"], {})
        expected = dict(
            external_score=1,
            unavailable=1,
            no_score=1,
            wrong_or_unverified=2,
            bad_samples=1,
            empty_rows=1,
        )
        self.assertEqual(result["skipped"], expected)

    def test_no_silent_pooling(self):
        a = way("pick", 1)
        mixed = [row(), row(ordinal=1, build="other")]
        for rows in ([row(), row()], [row(a, a)], mixed):
            with self.assertRaises(ValueError):
                report(rows)
