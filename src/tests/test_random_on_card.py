"""random_on_card.py on small grids of a processor: it runs, and it can fail."""

import math
import subprocess
import sys

import pytest
import random_on_card
import test_random_encodings
import torch
from mrlang import _runtime

pytestmark = pytest.mark.filterwarnings("ignore:Converting a tensor")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(random_on_card, "DEVICE", "cpu")


def test_the_first_of_every_kind():
    for seed in range(len(random_on_card.KINDS)):
        wrong, *_ = random_on_card.off_by(seed)
        assert not wrong, (seed, wrong)


def test_admm_as_a_network_with_a_basis_and_slices_in_front():
    """Its preconditioner met coil maps laid out by place, which it took for kernels."""
    wrong, *_ = random_on_card.off_by(69)
    assert not wrong, wrong


def test_a_case_that_needs_a_switch_gets_it(monkeypatch):
    monkeypatch.delenv("MRLANG_PLANES", raising=False)
    seed, ran = 700652, []

    def run(command, env):
        ran.append((command, env["MRLANG_PLANES"]))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", run)
    assert not random_on_card.switched(seed)
    ((command, planes),) = ran
    assert str(seed) in command and planes == "0"
    monkeypatch.setenv("MRLANG_PLANES", "0")  # as the process it starts
    assert not random_on_card.lacking(seed)


def test_an_image_of_zeros_is_seen(monkeypatch):
    class Zeros:
        """What the ninth round's kernels gave."""

        def __init__(self, A):
            self.A, self.oshape = A, A.oshape
            self.H = lambda y: 0 * A.H(y)
            self.N = 1.0 * A.N

        def __call__(self, x):
            return self.A(x)

    made = test_random_encodings.made
    monkeypatch.setattr(test_random_encodings, "made", lambda *a: Zeros(made(*a)))
    off, close = test_random_encodings.differences(0, random_on_card.draw)
    assert off["adjoint"] > 0.9 and off["normal"] < close


def _planned(monkeypatch, seed):
    """A case as a card gets it, but in host memory."""
    monkeypatch.setattr(random_on_card, "DEVICE", "cuda")
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda x, *a, **k: x if a[:1] == ("cuda",) else to(x, *a, **k),
    )
    return random_on_card.draw(seed)


@pytest.mark.parametrize("seed", [975197, 985069])
def test_the_exponentials_of_a_reference_fit_a_card(monkeypatch, seed):
    """Stacks of 112 slices, whose references asked for 68.9 and 26 GiB."""
    at, a = _planned(monkeypatch, seed)
    entries = a["traj"][..., 0].numel() * math.prod(at["spatial"])
    assert at["what"] == "stack" and entries <= random_on_card.LARGEST
    assert a["maps"].shape[1:] == at["spatial"] == at["image"][1:]


def test_a_reference_without_memory_does_not_end_the_run(monkeypatch, capsys):
    """Seed 975197 failed for memory, and once more as it was described."""

    def full(*of):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 68.9 GiB")

    monkeypatch.setattr(test_random_encodings, "Written", full)
    monkeypatch.setattr(random_on_card.solves, "Written", full)
    monkeypatch.setattr(sys, "argv", ["", "1", "3", "--device", "cpu"])
    with pytest.raises(SystemExit) as end:
        random_on_card.main()
    out = capsys.readouterr().out
    assert end.value.code == 1 and "2 failed: [1, 2]" in out
    assert "case 1: {" in out and "cannot be told, OutOfMemoryError" in out


def test_the_drivers_errors_are_read_once(monkeypatch, tmp_path):
    log = tmp_path / "driver.log"
    monkeypatch.setattr(random_on_card, "LOG", str(log), raising=False)
    driver = random_on_card.Driver()
    assert driver.said() == []
    one, two = "[07:02:01.160][14][CUDA][E] ", "[07:02:01.161][15][CUDA][E] "
    healthy = [
        one + "No CUDA context is current to the calling thread",
        two
        + "Kernel ($__internal_250_$__cuda_sm20_div_s64) cannot be found in library",
        two
        + "Kernel ($_ZN12mrlang_lines13folded_kernel$_ZN37_INTERNAL_ea55"  # cut
        + one
        + "Returning 201 (CUDA_ERROR_INVALID_CONTEXT) from cuCtxGetDevice_v2",
    ]
    log.write_text("\n".join(healthy) + "\n")
    assert driver.said() == []
    refused = "Returning 218 (CUDA_ERROR_INVALID_PTX) from cuModuleLoadDataEx"
    lost = "No CUDA context is current to the calling thread"
    with open(log, "a") as f:
        f.write("\n".join([one + refused, two + refused, two + lost, *healthy]) + "\n")
    assert driver.said() == [refused, lost] and driver.said() == []


def test_the_cases_are_the_same_every_time():
    (at, a), (again, b) = random_on_card.draw(3), random_on_card.draw(3)
    assert at == again and torch.equal(a["traj"], b["traj"])
    assert set(_runtime.LINE_CALLS) == {"fused", "plain"}
