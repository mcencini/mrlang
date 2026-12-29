"""Isolate the #329 place-buffer dtype contract without native MRLang.

This does not call the formula ABI: the wrong dtype has to be rejected or
avoided before that boundary. The helper is copied verbatim from the reviewed
head, and the two allocations below model the old and proposed constructors.
"""

import unittest

import torch


def _whole(place: torch.Tensor) -> torch.Tensor:
    """Whole numbers below 2^24 as int32, in the same memory."""
    return place.view(torch.int32).copy_(place)


class PlaceDtype(unittest.TestCase):
    def test_explicit_dtype_keeps_shape_and_indices(self):
        previous = torch.get_default_dtype()
        try:
            for default in (torch.float32, torch.float64):
                torch.set_default_dtype(default)
                for shape in ((3,), (2, 3), (3, 2, 1)):
                    with self.subTest(default=default, shape=shape):
                        place = torch.empty(shape, dtype=torch.float32)
                        indices = torch.arange(place.numel(), dtype=torch.int32)
                        indices = indices.reshape(shape)
                        place.copy_(indices)
                        result = _whole(place)
                        self.assertEqual(result.shape, indices.shape)
                        self.assertEqual(result.dtype, torch.int32)
                        self.assertTrue(torch.equal(result, indices))
        finally:
            torch.set_default_dtype(previous)

    def test_unpinned_allocation_is_not_a_valid_float32_buffer(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            place = torch.empty((3,))  # exact allocation expression in #329
            place.copy_(torch.arange(3))
            self.assertEqual(place.dtype, torch.float64)
            self.assertEqual(place.view(torch.int32).shape, (6,))
            with self.assertRaises(RuntimeError):
                _whole(place)
        finally:
            torch.set_default_dtype(previous)


if __name__ == "__main__":
    unittest.main()
