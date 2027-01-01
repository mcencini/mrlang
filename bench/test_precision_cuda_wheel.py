"""Wheel record checks without a toolkit, driver or hardware."""

import base64
import csv
import hashlib
from importlib.metadata import PathDistribution

import pytest

from tools.check_precision_cuda import recorded


def entry(tmp_path, packed):
    path = tmp_path / "mrlang_cuda" / "_kernels"
    path.mkdir(parents=True)
    lib = path / ("formula_cuda.so.xz" if packed else "formula_cuda.so")
    data = b"fixture"
    lib.write_bytes(data)
    info = tmp_path / "mrlang_cuda-0.1.0.dist-info"
    info.mkdir()
    digest = hashlib.sha256(data)
    code = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode()
    with (info / "RECORD").open("w") as file:
        csv.writer(file).writerow(
            [lib.relative_to(tmp_path), f"sha256={code}", len(data)]
        )
    return PathDistribution(info), lib, digest.hexdigest()


@pytest.mark.parametrize("packed", [False, True])
def test_recorded_artifacts(tmp_path, packed):
    dist, lib, digest = entry(tmp_path, packed)
    assert recorded(dist, "formula") == (lib, digest)
    with pytest.raises(ValueError, match="exactly one"):
        recorded(dist, "sampled")
    lib.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        recorded(dist, "formula")
