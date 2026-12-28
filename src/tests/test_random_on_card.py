"""random_on_card.py on small grids of a processor: it runs, and it can fail."""

import subprocess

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
