"""Include offline schedule tests in the existing compiler job."""

import subprocess
import sys
from pathlib import Path


def test_schedule_audit():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "bench",
            "-p",
            "test_schedule*.py",
            "-v",
        ],
        cwd=root,
        check=True,
    )
