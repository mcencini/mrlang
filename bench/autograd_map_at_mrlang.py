"""The test in which `RuntimeError: unordered_map::at` was seen, again and again.

From src: python ../bench/autograd_map_at_mrlang.py 300
"""

import sys

import pytest


class Count:
    failed = passed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.passed += report.passed
            self.failed += report.failed


count = Count()
for _ in range(int(sys.argv[1])):
    pytest.main(
        ["-q", "-x", "--no-header", "-p", "no:cacheprovider", "tests/test_denoiser.py"]
        + ["-k", "test_gradients_patch_by_patch"],
        plugins=[count],
    )
print(f"passed {count.passed}, failed {count.failed}")
