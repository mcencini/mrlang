import pytest
import torch

from bench import joint_series as joint


@pytest.mark.parametrize("way", ["tv", "llr"])
def test_joint_replay(monkeypatch, tmp_path, way):
    monkeypatch.setitem(joint.CASES, "check", ((4, 8, 13), 2, 2, 1.0))
    monkeypatch.setattr(joint, "rss_reset", lambda: None)
    inner = 60 if way == "tv" else None
    whole = joint.run("check", way, 5, None, 4, tmp_path, cg_iters=inner)
    assert whole["device"] == "cpu" and "error" not in whole
    split = joint.run("check", way, 5, 1, 4, tmp_path, cg_iters=inner)
    assert split["error"] < (3e-4 if way == "tv" else 2e-6)
    if torch.cuda.is_available():
        for memory in (None, 1):
            card = joint.run("check", way, 5, memory, 4, tmp_path, "cuda", inner)
            assert card["error"] < (3e-4 if way == "tv" else 2e-5)
            assert card["allocated_peak_bytes"] > 0
    else:
        with pytest.raises(RuntimeError, match="CUDA"):
            joint.run("check", way, 5, 1, 4, tmp_path, "cuda", inner)
