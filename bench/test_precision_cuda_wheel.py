"""Wheel record checks without a toolkit, driver or hardware."""

import base64
import csv
import hashlib
import lzma
from importlib.metadata import PathDistribution

import pytest

from tools.check_precision_cuda import recorded, verify_loaded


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


@pytest.mark.parametrize("packed", [False, True])
def test_actual_unpacked_bytes_must_match_record(tmp_path, packed):
    path = tmp_path / ("formula_cuda.so.xz" if packed else "formula_cuda.so")
    data = b"library from this revision"
    path.write_bytes(lzma.compress(data) if packed else data)
    loaded = tmp_path / "cache.so"
    loaded.write_bytes(data)
    assert verify_loaded(path, loaded) == hashlib.sha256(data).hexdigest()
    loaded.write_bytes(b"stale cached variant")
    with pytest.raises(ValueError, match="unrecorded bytes"):
        verify_loaded(path, loaded)


def test_wrong_owner_and_ambiguous_packaging(tmp_path):
    dist, lib, _ = entry(tmp_path, False)
    with pytest.raises(ValueError, match="exactly one"):
        recorded(dist, "formula", "mrlang_cuda_lines")
    info = next(tmp_path.glob("*.dist-info"))
    lib.with_suffix(".so.xz").write_bytes(lzma.compress(lib.read_bytes()))
    with (info / "RECORD").open("a") as file:
        csv.writer(file).writerow([str(lib.relative_to(tmp_path)) + ".xz", "", 0])
    with pytest.raises(ValueError, match="exactly one"):
        recorded(dist, "formula")


def test_catalog_symbols_without_a_card():
    from tools.check_precision_cuda import forms

    coils, normal, model = forms()
    assert len(set([*coils, normal, model])) == 10
    assert all(name.startswith("mrlang_k_") for name in (*coils, normal, model))
