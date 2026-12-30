"""Controls for the x-01 launch split."""

import unittest

from bench.schedule_motion_delta import stages


def trace():
    motion = [dict(kernel="any_round_kernel<", us=1)] * 4
    pair = [
        dict(kernel="any_strided_kernel<mrlang_lines::AnyLine<0>", us=2),
        dict(kernel="any_strided_kernel<mrlang_lines::AnyGathering<1,", us=3),
    ]
    return (motion + pair * 4) * 3 + [dict(kernel="other", us=4)] * 4


class Motion(unittest.TestCase):
    def test_accounting(self):
        parts = stages(trace(), 0)
        self.assertEqual(parts, dict(first_us=[8] * 3, second_us=[12] * 3, rest_us=28))

    def test_layout(self):
        with self.assertRaises(ValueError):
            stages(trace(), 1)
        with self.assertRaises(ValueError):
            stages(trace()[:-1], 0)
        changed = trace()
        changed[12], changed[16] = changed[16], changed[12]
        with self.assertRaises(ValueError):
            stages(changed, 0)
