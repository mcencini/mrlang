"""The motion handoff must not silently report a failed child as a result."""

import errno
import subprocess
import sys

import bench_motion
import bench_motion_generated
import bench_motion_solves
import bench_pose_kernels
import pytest


@pytest.mark.parametrize(
    "runner", [bench_motion_generated, bench_motion_solves, bench_pose_kernels]
)
def test_failed_motion_workload_stops_the_runner(monkeypatch, runner):
    run = subprocess.run

    def failing_child(command, **kwargs):
        return run([sys.executable, "-c", "raise SystemExit(13)"], **kwargs)

    monkeypatch.setattr(subprocess, "run", failing_child)
    monkeypatch.setattr(sys, "argv", [runner.__file__])
    with pytest.raises(subprocess.CalledProcessError) as failed:
        runner.main()
    assert failed.value.returncode == 13


def test_read_only_procfs_has_no_peak(monkeypatch):
    def denied(path, mode):
        raise OSError(errno.EROFS, "read-only procfs", path)

    monkeypatch.setattr(bench_motion, "open", denied, raising=False)
    assert bench_motion.start_cpu_peak() is None
