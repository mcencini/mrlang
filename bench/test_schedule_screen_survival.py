"""Small controls for archived screen injection, without a runtime build."""

import unittest
from types import SimpleNamespace

from bench.schedule_screen_survival import replay, target


class Screen(unittest.TestCase):
    def test_target(self):
        def route(ms, peak):
            return dict(ms=[ms], peak_bytes=[peak])

        routes = {
            "H": route(2, 5),
            "K": route(1, 6),
            "A": route(0.1, 7),
            "B": route(1.05, 6),
        }
        other = dict(public=dict(routes=routes), rules="K")
        self.assertEqual(target(other), {"K", "given / B"})

    def test_injection(self):
        choices = SimpleNamespace(MANY=1, BRIEF=2, _best=None, _give_back=None)

        def screen(ways, labels, device, spent):
            # Inspect the injected first call alone for the tail control.
            times = {
                n: choices._best(ways[n], device, least=0, times=1) for n in labels
            }
            return times, [min(times, key=times.get)]

        choices._in_turns = screen
        samples = {"a": [1] * 9, "b": [0.5] * 9}
        goal = {"b"}
        result = replay(choices, samples, goal, 2, {"a": 1, "b": 1.5}, tail=True)
        self.assertEqual(result, dict(total=84, miss=0, repeat=84, retimed=84))
        result = replay(choices, samples, goal, 2, {"a": 1, "b": 2}, tail=True)
        self.assertEqual(result["miss"], 84)
        self.assertNotIn("repeat", result)
        self.assertEqual(replay(choices, samples, goal, 2)["total"], 504)
        self.assertIsNone(choices._best)
        self.assertEqual(choices.BRIEF, 2)
        samples["b"].pop()
        with self.assertRaises(ValueError):
            replay(choices, samples, goal, 2)
