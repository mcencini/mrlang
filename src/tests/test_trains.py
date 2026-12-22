"""Refocusing trains: the flips an inversion returns give the echoes it was
asked for, and a Busse train plays the angles it is asked for.

BlochSim's tests of ``blochsim.trains`` (tests/trains), on tensors.  The
echoes are checked by isochromat summation, which shares nothing with the
phase graph the inversion walks, against the closed forms a CPMG train has,
against a frozen reconstruction of the 106-pulse train of Busse et al. 2008,
Figure 1, and against ``mr.FSE``, the simulation that plays the trains.
"""

import itertools
import json
import math
from pathlib import Path

import mrlang as mr
import pytest
import torch
from mrlang._hybrid import hybrid_root
from mrlang._trains import _pss, _Trains, forward_rows, inverse_rows
from mrlang.trains import (
    centre_echo_for_te,
    effective_te,
    prescribed_flips,
    variable_refocusing_flips,
)

F = torch.float64
NAN, INF = math.nan, math.inf


def tensor(values) -> torch.Tensor:
    return torch.as_tensor(values, dtype=F)


def near(a, b, atol: float) -> None:
    worst = float((tensor(a) - tensor(b)).abs().max())
    assert worst <= atol, worst


def same(a, b) -> None:
    assert torch.equal(tensor(a), tensor(b))


def cpmg_echoes(flip_deg, ESP=None, first_ESP=None, T1=INF, T2=INF, count=4096):
    """Complex echoes of one train by isochromat summation (BlochSim's
    tests/utils/isochromats.py): every isochromat precesses through its own
    angle in each half interval, a whole number of turns across the ensemble,
    and is turned by every pulse about the axis the excitation left it along."""
    precession = torch.exp(2j * math.pi * torch.arange(count, dtype=F) / count)
    transverse = torch.ones(count, dtype=torch.complex128)
    longitudinal = torch.zeros(count, dtype=F)
    echoes = []
    for echo, angle in enumerate(torch.deg2rad(tensor(flip_deg)).tolist()):
        half = 0.0
        if ESP is not None:
            half = (first_ESP if echo == 0 and first_ESP else ESP) / 2
        e1, e2 = math.exp(-half / T1), math.exp(-half / T2)
        for after_pulse in (False, True):
            if after_pulse:
                across = transverse.imag.clone()
                transverse = torch.complex(
                    transverse.real,
                    math.cos(angle) * across - math.sin(angle) * longitudinal,
                )
                longitudinal = math.sin(angle) * across + math.cos(angle) * longitudinal
            transverse = transverse * e2
            longitudinal = longitudinal * e1 + (1 - e1)
            transverse = transverse * precession
        echoes.append(transverse.mean())
    return torch.stack(echoes)


def random(seed: int, low: float, high: float, shape) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=F)


def normal(seed: int, shape) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=F)


# The inversion.


def test_unit_echoes_are_a_train_of_180_degree_pulses():
    flip, achieved = prescribed_flips(torch.ones(12))
    assert flip.dtype == achieved.dtype == F
    near(flip, 180.0, 1e-12)
    near(achieved, 1.0, 1e-14)


@pytest.mark.parametrize("amplitude", [0.05, 0.25, 0.5, 0.9])
def test_first_echo_is_the_squared_sine_of_half_the_first_angle(amplitude):
    flip, achieved = prescribed_flips([amplitude])
    expected = 2 * math.degrees(math.asin(math.sqrt(amplitude)))
    assert float(flip[0]) == pytest.approx(expected)
    assert float(achieved[0]) == pytest.approx(amplitude, abs=1e-15)


@pytest.mark.parametrize("amplitude", [0.3, 0.5, 0.8])
def test_isochromats_give_a_constant_prescription(amplitude):
    target = torch.full((40,), amplitude, dtype=F)
    flip, achieved = prescribed_flips(target)
    near(achieved, target, 1e-13)
    echoes = cpmg_echoes(flip)
    near(echoes.real, target, 1e-12)
    near(echoes.imag, 0.0, 1e-12)


def test_isochromats_give_a_prescription_under_relaxation():
    timing = {"ESP": 4.0, "first_ESP": 5.0, "T1": 900.0, "T2": 70.0}
    echo_time = 5.0 + 4.0 * torch.arange(48, dtype=F)
    target = 0.45 * torch.exp(-echo_time / 250.0)
    flip, achieved = prescribed_flips(target, **timing)
    near(achieved, target, 1e-13)
    # What recovers during the train is excited across the axis and
    # refocuses at the pulses: no echo holds any of it.
    echoes = cpmg_echoes(flip, **timing)
    near(echoes.real, target, 1e-12)
    near(echoes.imag, 0.0, 1e-12)


def test_the_first_angle_can_be_given_and_its_echo_follows():
    flip, achieved = prescribed_flips([0.0, 0.5, 0.5, 0.5], first_flip=120.0)
    assert float(flip[0]) == pytest.approx(120.0)
    assert float(achieved[0]) == pytest.approx(math.sin(math.radians(60.0)) ** 2)
    near(achieved[1:], 0.5, 1e-14)
    near(cpmg_echoes(flip).real, achieved, 1e-12)


def test_of_two_angles_that_meet_an_echo_the_smaller_is_taken():
    target = [0.0, 0.7]
    flip, _ = prescribed_flips(target, first_flip=100.0)
    scan = torch.linspace(0.0, 180.0, 3601, dtype=F)
    trials = torch.stack((torch.full_like(scan, 100.0), scan), dim=1)
    played = torch.full((len(scan),), 2)
    second = forward_rows(torch.deg2rad(trials), played, (1.0, 1.0, 1.0, 1.0))[:, 1]
    crossings = torch.nonzero(torch.diff(torch.sign(second - target[1]))).reshape(-1)
    assert len(crossings) == 2
    assert scan[crossings[0]] <= flip[1] <= scan[crossings[0] + 1]
    for index in (300, 1500, 3000):
        echo = cpmg_echoes([100.0, float(scan[index])]).real[1]
        near(second[index], echo, 1e-12)


@pytest.mark.parametrize(
    ("amplitude", "angle", "echo"), [(1.5, 180.0, 1.0), (-0.5, 0.0, 0.0)]
)
def test_an_echo_out_of_reach_gets_the_nearest_angle(amplitude, angle, echo):
    flip, achieved = prescribed_flips([amplitude])
    assert float(flip[0]) == pytest.approx(angle, abs=1e-12)
    assert float(achieved[0]) == pytest.approx(echo, abs=1e-15)


def test_trains_of_a_batch_are_solved_as_they_are_alone():
    target = random(0, 0.2, 0.7, (3, 5, 24))
    generator = torch.Generator().manual_seed(1)
    lengths = torch.randint(4, 25, (3, 5), generator=generator)
    flip, achieved = prescribed_flips(target, lengths=lengths, threads=4)
    assert flip.shape == achieved.shape == target.shape
    for where in itertools.product(range(3), range(5)):
        length = int(lengths[where])
        alone, echoes = prescribed_flips(target[where][:length], threads=1)
        same(flip[where][:length], alone)
        same(achieved[where][:length], echoes)
        assert not flip[where][length:].any()
        assert not achieved[where][length:].any()


@pytest.mark.parametrize(
    "arguments",
    [
        {"signal": []},
        {"signal": 0.5},
        {"signal": [0.5, NAN, 0.5]},
        {"signal": [0.5, INF]},
        {"first_flip": NAN},
        {"T2": 80.0},
        {"first_ESP": 5.0},
        {"ESP": 0.0},
        {"ESP": 4.0, "T1": -1.0},
        {"ESP": 4.0, "T2": NAN},
        {"ESP": 4.0, "first_ESP": INF},
        {"lengths": 0},
        {"lengths": 9},
        {"maximum_flip": 0.0},
        {"maximum_flip": 181.0},
        {"maximum_flip": NAN},
    ],
)
def test_an_invalid_prescription_of_echoes_is_refused(arguments):
    with pytest.raises(ValueError):
        prescribed_flips(**({"signal": torch.full((8,), 0.5)} | arguments))


def test_what_is_not_a_number_stays_one_in_the_kernel():
    # The Busse solver hands the kernel trial prescriptions that may not be
    # numbers; no angle after one may pass for a solution.
    target = torch.full((1, 6), 0.5, dtype=F)
    target[0, 2] = NAN
    flip, achieved = inverse_rows(target, torch.tensor([6]), None, (1.0,) * 4)
    assert torch.isfinite(flip[0, :2]).all()
    assert torch.isnan(flip[0, 2:]).all()
    assert torch.isnan(achieved[0, 2:]).all()


def test_a_batch_that_is_not_one_is_refused_by_the_module():
    target = torch.full((2, 6), 0.5, dtype=F)
    with pytest.raises(ValueError, match="length"):
        inverse_rows(target, torch.tensor([6, 7]), None, (1.0,) * 4)
    flip, achieved = inverse_rows(target[:0], torch.tensor([]), None, (1.0,) * 4)
    assert flip.shape == achieved.shape == (0, 6)


@pytest.mark.parametrize(
    "timing", [{}, {"ESP": 4.0, "first_ESP": 5.0, "T1": 900.0, "T2": 70.0}]
)
def test_flip_tangents_are_the_derivative_of_the_inversion(timing):
    target = torch.stack(
        [torch.linspace(0.6, 0.35, 48, dtype=F), torch.full((48,), 0.5, dtype=F)]
    )
    first = tensor([150.0, 130.0])
    signal_tangents = 0.01 * normal(3, (3, *target.shape))
    first_tangents = normal(4, (3, 2))
    flip, achieved, d_flip, d_achieved = prescribed_flips(
        target,
        first_flip=first,
        signal_tangents=signal_tangents,
        first_flip_tangents=first_tangents,
        **timing,
    )
    plain = prescribed_flips(target, first_flip=first, **timing)
    same(flip, plain[0])
    same(achieved, plain[1])
    for direction in range(3):
        moved = [
            prescribed_flips(
                target + sign * 1e-6 * signal_tangents[direction],
                first_flip=first + sign * 1e-6 * first_tangents[direction],
                **timing,
            )
            for sign in (1, -1)
        ]
        near(d_flip[direction], (moved[0][0] - moved[1][0]) / 2e-6, 1e-6)
        near(d_achieved[direction], (moved[0][1] - moved[1][1]) / 2e-6, 1e-8)


def test_an_echo_out_of_reach_has_an_angle_that_ignores_its_target():
    # The third echo asks for more than any angle gives, so it takes the
    # nearest angle, which a change of that target does not move.
    target = tensor([0.5, 0.5, 2.0, 0.5])
    tangent = torch.zeros((1, 4), dtype=F)
    tangent[0, 2] = 1.0
    _, _, d_flip, _ = prescribed_flips(target, signal_tangents=tangent)
    same(d_flip[0, :3], torch.zeros(3))


@pytest.mark.parametrize(
    "arguments",
    [
        {"signal_tangents": torch.zeros((2, 5))},
        {"signal_tangents": torch.zeros((1, 4)), "first_flip_tangents": [1.0]},
        {"first_flip_tangents": [1.0], "first_flip": 120.0},
        {"signal_tangents": torch.full((1, 4), NAN)},
    ],
)
def test_tangents_not_shaped_as_the_signal_are_refused(arguments):
    with pytest.raises(ValueError):
        prescribed_flips(torch.full((4,), 0.5), **arguments)


def test_a_maximum_of_180_degrees_is_no_bound():
    target = torch.stack(
        [torch.linspace(0.9, 0.2, 40, dtype=F), torch.full((40,), 0.95, dtype=F)]
    )
    timing = {"ESP": 4.0, "T1": 900.0, "T2": 70.0, "first_flip": 150.0}
    bounded = prescribed_flips(target, maximum_flip=180.0, **timing)
    free = prescribed_flips(target, **timing)
    same(bounded[0], free[0])
    same(bounded[1], free[1])


def test_a_bounded_train_holds_at_its_maximum_and_echoes_what_it_plays():
    # Unit echoes ask for 180 degree pulses; a bound of 150 degrees plays
    # 150 degree pulses instead, and their echoes are what those give.
    flip, achieved = prescribed_flips(torch.ones(12), maximum_flip=150.0)
    near(flip, 150.0, 1e-12)
    near(achieved, cpmg_echoes(flip).real, 1e-6)


def test_each_train_of_a_batch_keeps_its_own_maximum():
    target = torch.full((2, 20), 0.97, dtype=F)
    flip, _ = prescribed_flips(target, maximum_flip=[140.0, 160.0])
    assert flip[0].max() <= 140.0 + 1e-12
    assert flip[1].max() <= 160.0 + 1e-12
    alone = prescribed_flips(target[1], maximum_flip=160.0)[0]
    same(flip[1], alone)


def test_a_bounded_angle_comes_nearest_its_target_within_the_bound():
    # Within [0, maximum] the echo of the chosen angle is the nearest any
    # angle gives after the same pulses, searched on a fine grid.
    target = torch.cat([tensor([0.5]), torch.full((9,), 0.99, dtype=F)])
    flip, achieved = prescribed_flips(target, maximum_flip=130.0)
    grid = torch.linspace(0.0, 130.0, 2601, dtype=F)
    for echo in range(1, 10):
        trials = torch.column_stack([flip[:echo].repeat(len(grid), 1), grid])
        played = torch.full((len(grid),), echo + 1)
        echoes = forward_rows(torch.deg2rad(trials), played, (1.0,) * 4)[:, -1]
        nearest = float((echoes - target[echo]).abs().min())
        assert abs(float(achieved[echo] - target[echo])) <= nearest + 1e-9


@pytest.mark.parametrize(
    "timing", [{}, {"ESP": 4.0, "first_ESP": 5.0, "T1": 900.0, "T2": 70.0}]
)
def test_bounded_flip_tangents_are_the_derivative_of_the_inversion(timing):
    target = torch.stack(
        [torch.linspace(0.995, 0.35, 48, dtype=F), torch.full((48,), 0.6, dtype=F)]
    )
    first = tensor([110.0, 130.0])
    maximum = tensor([140.0, 150.0])
    signal_tangents = 0.01 * normal(5, (3, *target.shape))
    first_tangents = normal(6, (3, 2))
    flip, achieved, d_flip, d_achieved = prescribed_flips(
        target,
        first_flip=first,
        maximum_flip=maximum,
        signal_tangents=signal_tangents,
        first_flip_tangents=first_tangents,
        **timing,
    )
    held = (flip[:, 1:] - maximum[:, None]).abs() <= 1e-9
    assert held.any() and not held.all()
    for direction in range(3):
        moved = [
            prescribed_flips(
                target + sign * 1e-6 * signal_tangents[direction],
                first_flip=first + sign * 1e-6 * first_tangents[direction],
                maximum_flip=maximum,
                **timing,
            )
            for sign in (1, -1)
        ]
        near(d_flip[direction], (moved[0][0] - moved[1][0]) / 2e-6, 1e-6)
        near(d_achieved[direction], (moved[0][1] - moved[1][1]) / 2e-6, 1e-8)


# The echo time a train's contrast is that of.


def test_180_degree_pulses_give_the_echo_time():
    equivalent = effective_te(torch.full((6,), 180.0), 4.0, first_ESP=6.0)
    near(equivalent, 6.0 + 4.0 * torch.arange(6), 1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_isochromats_give_the_same_decay(seed):
    flip = random(seed, 30.0, 170.0, 40)
    timing = {"ESP": 3.6, "first_ESP": 4.2, "T1": 1200.0, "T2": 85.0}
    relaxed = cpmg_echoes(flip, **timing).abs()
    free = cpmg_echoes(flip).abs()
    near(effective_te(flip, **timing), -85.0 * torch.log(relaxed / free), 1e-9)


def test_reduced_angles_shorten_the_equivalent_echo_time():
    equivalent = effective_te(torch.full((30,), 60.0), 4.0)
    echo_time = 4.0 * torch.arange(1, 31)
    assert float(equivalent[0]) == pytest.approx(4.0)
    assert (equivalent[1:] < echo_time[1:]).all()
    assert (torch.diff(equivalent) > 0).all()


def test_a_batch_of_echo_times_keeps_its_shape_and_its_trains():
    flip = random(2, 20.0, 180.0, (2, 3, 16))
    together = effective_te(flip, 5.0, threads=3)
    assert together.shape == flip.shape
    for where in itertools.product(range(2), range(3)):
        same(together[where], effective_te(flip[where], 5.0))


def test_an_echo_without_signal_has_no_echo_time():
    assert math.isnan(effective_te([0.0, 90.0], 4.0)[0])


@pytest.mark.parametrize(
    "arguments",
    [
        {"flip": []},
        {"flip": [181.0]},
        {"flip": [-1.0]},
        {"flip": [NAN]},
        {"ESP": 0.0},
        {"ESP": INF},
        {"first_ESP": -1.0},
        {"T1": INF},
        {"T2": 0.0},
    ],
)
def test_an_invalid_train_is_refused(arguments):
    with pytest.raises(ValueError):
        effective_te(**({"flip": [120.0, 90.0], "ESP": 4.0} | arguments))


def test_tangents_are_the_derivative_of_the_echo_time():
    flip = 60.0 + 100.0 * random(4, 0.0, 1.0, (2, 30))
    directions = normal(7, (3, 2, 30))
    timing = {"first_ESP": 5.0, "T1": 900.0, "T2": 70.0}
    equivalent, slopes = effective_te(flip, 4.0, flip_tangents=directions, **timing)
    same(equivalent, effective_te(flip, 4.0, **timing))
    step = 1e-6
    for direction in range(3):
        moved = [
            effective_te(flip + sign * step * directions[direction], 4.0, **timing)
            for sign in (1, -1)
        ]
        near(slopes[direction], (moved[0] - moved[1]) / (2 * step), 1e-6)


def test_tangents_not_shaped_as_the_train_are_refused():
    with pytest.raises(ValueError, match="flip_tangents"):
        effective_te(torch.full((4,), 120.0), 4.0, flip_tangents=torch.zeros((1, 5)))


# Busse trains.


@pytest.fixture(scope="module")
def figure1():
    return json.loads((Path(__file__).parent / "busse_figure1.json").read_text())


def legendre_minus_half(argument: torch.Tensor) -> torch.Tensor:
    """P of degree -1/2 at arguments of one or more, by Laplace's integral:
    the mean over half a turn of ``(x + sqrt(x^2 - 1) cos(phi)) ** -0.5``."""
    phi = (torch.arange(40000, dtype=F) + 0.5) * (math.pi / 40000)
    spread = torch.sqrt((argument**2 - 1).clamp(min=0))
    return ((argument[:, None] + spread[:, None] * torch.cos(phi)) ** -0.5).mean(1)


def test_pseudo_steady_state_is_the_legendre_form():
    angle = torch.linspace(1.0, 180.0, 359, dtype=F)
    sine = torch.sin(torch.deg2rad(angle) / 2)
    argument = sine * (1 + torch.sin(torch.deg2rad(angle)) ** 2 / (8 * sine**4))
    expected = torch.sqrt(sine) * legendre_minus_half(argument)
    assert float(((_pss(angle)[0] - expected) / expected).abs().max()) < 1e-12
    assert float(_pss(tensor(180.0))[0]) == pytest.approx(1.0)
    special = pytest.importorskip("scipy.special")
    scipys = special.eval_legendre(-0.5, argument.numpy())
    expected = torch.sqrt(sine) * torch.as_tensor(scipys)
    assert float(((_pss(angle)[0] - expected) / expected).abs().max()) < 1e-13


def test_pseudo_steady_state_slope_is_its_derivative_per_degree():
    angle = torch.linspace(5.0, 175.0, 69, dtype=F)
    step = 1e-6
    central = (_pss(angle + step)[0] - _pss(angle - step)[0]) / (2 * step)
    value = _pss(angle)[1]
    assert ((value - central).abs() <= 1e-10 + 1e-7 * central.abs()).all()


def test_the_default_train_is_figure_1(figure1):
    flip = variable_refocusing_flips(figure1["length"])
    near(flip, figure1["angles_deg"], 1e-8)
    echoes = cpmg_echoes(flip, count=2048)
    near(echoes.real, tensor(figure1["static_signal"]), 1e-11)
    near(echoes.imag, 0.0, 1e-11)


@pytest.mark.parametrize("acquired", [40, 80, 100, 120, 160])
def test_a_train_plays_the_angles_asked_for(acquired):
    flip = variable_refocusing_flips(acquired + 6)
    centre = 6 + (acquired - 1) // 2
    assert flip.shape == (acquired + 6,)
    near(
        torch.stack([flip[1:centre].min(), flip[centre], flip[-1]]),
        [25.0, 70.0, 120.0],
        1e-8,
    )
    assert float(flip[0]) == pytest.approx(120.0, abs=1e-12)
    assert flip.max() <= 120.0 + 1e-8
    assert flip.min() >= 25.0 - 1e-8


def test_the_echoes_rise_linearly_past_the_centre():
    flip = variable_refocusing_flips(126, centre_echo=50)
    echoes = cpmg_echoes(flip).real
    past = echoes[50:]
    near(torch.diff(past, 2), 0.0, 1e-11)
    assert (torch.diff(past) > 0).all()
    # Before it they rise faster than linearly: a power above one.
    assert (torch.diff(echoes[20:51], 2) > 0).all()


def test_the_simulation_plays_a_train_to_the_echoes_prescribed():
    # mr.FSE, with every state a train of this length reaches, in single
    # precision: the echoes of the train kernels, with and without relaxation.
    flip = variable_refocusing_flips(66)
    for T1, T2 in ((900.0, 70.0), (4000.0, 2000.0)):
        relax = (math.exp(-2.0 / T1), math.exp(-2.0 / T2)) * 2
        echoes = forward_rows(torch.deg2rad(flip)[None], torch.tensor([66]), relax)[0]
        played = mr.FSE(flip, 4.0, states=70, TR=1e7)(tensor([T1]), tensor([T2]))
        near(played[:, 0].real, echoes, 1e-6)
        near(played[:, 0].imag, 0.0, 1e-6)


def test_trains_of_a_batch_are_designed_as_they_are_alone():
    lengths = torch.tensor([46, 51, 66, 86, 106])
    controls = tensor(
        [[25, 70, 120], [27, 68, 118], [30, 65, 115], [22, 74, 125], [20, 75, 130]]
    )
    together = variable_refocusing_flips(
        lengths,
        min_flip=controls[:, 0],
        centre_flip=controls[:, 1],
        max_flip=controls[:, 2],
        centre_echo=25,
        threads=3,
    )
    assert together.shape == (5, 106)
    trains = zip(lengths.tolist(), controls.tolist(), strict=True)
    for row, (length, wanted) in enumerate(trains):
        alone = variable_refocusing_flips(
            length,
            min_flip=wanted[0],
            centre_flip=wanted[1],
            max_flip=wanted[2],
            centre_echo=25,
            threads=1,
        )
        same(together[row, :length], alone)
        assert not together[row, length:].any()


def test_arguments_broadcast_to_the_batch_shape():
    flip = variable_refocusing_flips(
        [[60], [66]], centre_flip=[60.0, 70.0, 80.0], centre_echo=30
    )
    assert flip.shape == (2, 3, 66)
    near(flip[..., 30], [[60.0, 70.0, 80.0]] * 2, 1e-8)


def test_a_train_centred_on_its_first_acquired_echo_is_found():
    # Newton steps leave the reachable echoes here; the hybrid solver does not.
    flip = variable_refocusing_flips(66, centre_echo=6)
    near(torch.stack([flip[1:6].min(), flip[6], flip[-1]]), [25.0, 70.0, 120.0], 1e-6)
    echoes = cpmg_echoes(flip).real
    # The opening transient is below the tolerance from the fortieth echo.
    near(torch.diff(echoes[40:], 2), 0.0, 1e-11)


@pytest.fixture
def hybrid_calls(monkeypatch):
    """Count the trains handed to the fallback."""
    calls = []
    hybrid = _Trains.hybrid

    def counted(self, row):
        calls.append(row)
        return hybrid(self, row)

    monkeypatch.setattr(_Trains, "hybrid", counted)
    return calls


def test_a_train_the_newton_steps_stall_on_is_found_by_the_fallback(hybrid_calls):
    prescription = {"min_flip": 15.0, "centre_flip": 80.0, "max_flip": 170.0}
    flip = variable_refocusing_flips(66, centre_echo=6, **prescription)
    assert hybrid_calls == [0]
    near(torch.stack([flip[1:6].min(), flip[6], flip[-1]]), [15.0, 80.0, 170.0], 1e-8)
    assert flip.min() >= 15.0 - 1e-8
    assert flip.max() <= 170.0 + 1e-8
    # The echoes are the prescription's: linear past the centre.
    echoes = cpmg_echoes(flip).real
    near(torch.diff(echoes[40:], 2), 0.0, 1e-11)
    # In a batch only the stalled train goes to the fallback, and it comes
    # back as it does alone.
    del hybrid_calls[:]
    both = variable_refocusing_flips(66, centre_echo=[30, 6], **prescription)
    assert hybrid_calls == [1]
    same(both[1], flip)


def test_a_train_the_fallback_cannot_find_either_is_refused(hybrid_calls):
    with pytest.raises(ValueError, match="no Busse train"):
        variable_refocusing_flips(
            30, min_flip=15.0, centre_flip=100.0, max_flip=150.0, centre_echo=6
        )
    assert hybrid_calls == [0]


def test_a_prescription_no_train_meets_is_refused():
    with pytest.raises(ValueError, match="no Busse train"):
        variable_refocusing_flips(66, max_flip=100.0, centre_echo=6)
    with pytest.raises(ValueError, match="trains 1"):
        variable_refocusing_flips(66, max_flip=[120.0, 100.0], centre_echo=6)


@pytest.mark.parametrize(
    "arguments",
    [
        {"length": 0},
        {"length": 106.5},
        {"length": True},
        {"startup_echoes": -1},
        {"startup_echoes": 106},
        {"startup_echoes": 6.5},
        {"centre_echo": 5},
        {"centre_echo": 105},
        {"centre_echo": 55.5},
        {"min_flip": 0.0},
        {"min_flip": NAN},
        {"centre_flip": 20.0},
        {"max_flip": 180.0},
        {"initial_decay": 0.0},
        {"initial_decay": INF},
    ],
)
def test_an_invalid_prescription_is_refused(arguments):
    with pytest.raises(ValueError):
        variable_refocusing_flips(**({"length": 106} | arguments))


@pytest.mark.parametrize(
    "prescription",
    [
        {},
        {"min_flip": 35.0, "centre_flip": 60.0, "max_flip": 140.0, "centre_echo": 30},
    ],
)
def test_jacobian_is_the_derivative_of_the_design(prescription):
    flip, jacobian = variable_refocusing_flips(106, jacobian=True, **prescription)
    same(flip, variable_refocusing_flips(106, **prescription))
    angles = {"min_flip": 25.0, "centre_flip": 70.0, "max_flip": 120.0}
    angles |= {name: prescription[name] for name in angles if name in prescription}
    rest = {name: value for name, value in prescription.items() if name not in angles}
    step = 1e-5
    for column, name in enumerate(angles):
        moved = [
            variable_refocusing_flips(
                106, **rest, **(angles | {name: angles[name] + sign * step})
            )
            for sign in (1, -1)
        ]
        near(jacobian[:, column], (moved[0] - moved[1]) / (2 * step), 1e-6)


def test_jacobian_plays_each_angle_asked_for_one_to_one():
    flip, jacobian = variable_refocusing_flips(106, jacobian=True)
    lowest = 1 + int(flip[1:55].argmin())
    near(jacobian[lowest], [1.0, 0.0, 0.0], 1e-9)
    near(jacobian[55], [0.0, 1.0, 0.0], 1e-9)
    near(jacobian[[0, -1]], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], 1e-9)


def test_jacobian_of_a_batch_is_zero_past_each_train():
    flip, jacobian = variable_refocusing_flips([66, 106], jacobian=True)
    assert jacobian.shape == (2, 106, 3)
    assert not jacobian[0, 66:].any()
    _, alone = variable_refocusing_flips(66, jacobian=True)
    near(jacobian[0, :66], alone, 1e-12)


# The centre echo for an echo time.

TIMING = {"ESP": 3.416, "first_ESP": 4.162}


def one_at_a_time(length, startup=6, **prescription):
    """Equivalent echo time of every centre a train can be designed for."""
    equivalent = {}
    for centre in range(max(startup, 6), length - 1):
        try:
            flip = variable_refocusing_flips(length, centre_echo=centre, **prescription)
        except ValueError:
            continue
        equivalent[centre] = float(effective_te(flip[: centre + 1], **TIMING)[-1])
    return equivalent


@pytest.mark.parametrize("TE", [20.0, 54.0, 80.0, 400.0])
def test_the_centre_is_the_nearest_of_every_feasible_one(TE):
    equivalent = one_at_a_time(46)
    expected = min(
        equivalent, key=lambda centre: (abs(equivalent[centre] - TE), centre)
    )
    centre, achieved = centre_echo_for_te(TE, 46, **TIMING)
    assert centre == expected
    assert achieved == pytest.approx(equivalent[expected], abs=1e-12)


def test_the_equivalent_echo_time_grows_with_the_centre():
    equivalent = one_at_a_time(66, max_flip=100.0)
    times = [equivalent[centre] for centre in sorted(equivalent)]
    assert all(times[i + 1] > times[i] for i in range(len(times) - 1))


def test_a_centre_is_kept_only_when_every_train_has_a_design():
    # Centred on its first acquired echo, the 120 degree train has a design
    # and the 100 degree one has none.
    alone, _ = centre_echo_for_te(1.0, 66, **TIMING)
    assert alone == 6
    shared, _ = centre_echo_for_te(1.0, 66, max_flip=[120.0, 100.0], **TIMING)
    assert shared == 7
    with pytest.raises(ValueError):
        variable_refocusing_flips(66, max_flip=100.0, centre_echo=6)


def test_the_echo_time_is_the_first_train_s():
    centre, achieved = centre_echo_for_te(
        60.0, [66, 46], centre_flip=[70.0, 60.0], **TIMING
    )
    flip = variable_refocusing_flips(66, centre_echo=centre)
    expected = float(effective_te(flip[: centre + 1], **TIMING)[-1])
    assert achieved == pytest.approx(expected)
    assert centre < 45


def test_trains_no_centre_suits_are_refused():
    with pytest.raises(ValueError, match="no centre echo"):
        centre_echo_for_te(20.0, 8, 3.4, min_flip=60.0, centre_flip=65.0, max_flip=70.0)


def test_startup_echoes_are_not_centres():
    centre, _ = centre_echo_for_te(1.0, 66, startup_echoes=12, **TIMING)
    assert centre == 12


@pytest.mark.parametrize(
    "arguments",
    [
        {"TE": 0.0},
        {"TE": NAN},
        {"ESP": 0.0},
        {"T2": INF},
        {"length": 7},
        {"startup_echoes": -1},
        {"max_flip": 180.0},
        {"length": 46, "startup_echoes": 45},
    ],
)
def test_an_invalid_request_is_refused(arguments):
    with pytest.raises(ValueError):
        centre_echo_for_te(**({"TE": 60.0, "length": 46, "ESP": 3.4} | arguments))


# The root finder the Busse trains fall back on.


def powell(x):
    """Powell's badly scaled function, and its derivatives."""
    a, b = x
    values = [1e4 * a * b - 1.0, math.exp(-a) + math.exp(-b) - 1.0001]
    return values, [[1e4 * b, 1e4 * a], [-math.exp(-a), -math.exp(-b)]]


def rosenbrock(x):
    a, b = x
    return [10.0 * (b - a * a), 1.0 - a], [[-20.0 * a, 10.0], [-1.0, 0.0]]


def trigonometric(x):
    """Three equations whose first derivatives a Newton step overshoots."""
    values = [
        3.0 * x[0] - math.cos(x[1] * x[2]) - 0.5,
        x[0] ** 2 - 81.0 * (x[1] + 0.1) ** 2 + math.sin(x[2]) + 1.06,
        math.exp(-x[0] * x[1]) + 20.0 * x[2] + (10.0 * math.pi - 3.0) / 3.0,
    ]
    sine = math.sin(x[1] * x[2])
    decay = math.exp(-x[0] * x[1])
    jacobian = [
        [3.0, x[2] * sine, x[1] * sine],
        [2.0 * x[0], -162.0 * (x[1] + 0.1), math.cos(x[2])],
        [-x[1] * decay, -x[0] * decay, 20.0],
    ]
    return values, jacobian


@pytest.mark.parametrize(
    ("function", "start", "tolerance"),
    [
        (rosenbrock, [-1.2, 1.0], 1e-12),
        (powell, [0.0, 1.0], 1e-9),
        (trigonometric, [0.1, 0.1, -0.1], 1e-12),
    ],
)
def test_the_hybrid_method_finds_roots_and_is_minpacks(function, start, tolerance):
    root = hybrid_root(function, start, tol=1e-12)
    assert max(abs(value) for value in function(root)[0]) < tolerance
    # The same steps as MINPACK takes through SciPy, which calls the function
    # at the start more than once before the search begins.
    optimize = pytest.importorskip("scipy.optimize")
    ours, scipys = [], []

    def values(x):
        scipys.append(x.tolist())
        return function(x.tolist())[0]

    found = optimize.root(
        values, start, jac=lambda x: function(x.tolist())[1], tol=1e-12
    )
    assert found.success
    hybrid_root(lambda x: (ours.append(list(x)), function(x))[1], start, tol=1e-12)
    while scipys[1] == scipys[0]:
        del scipys[0]
    assert len(ours) == len(scipys)
    scale = max(1.0, max(abs(v) for point in ours for v in point))
    near(ours, scipys, 1e-9 * scale)


def test_the_hybrid_method_returns_where_it_stopped_without_a_root():
    def no_root(x):
        return [x[0] ** 2 + 1.0], [[2.0 * x[0]]]

    stopped = hybrid_root(no_root, [3.0])
    assert abs(stopped[0]) < 1.0


# Gradients in PyTorch, formed from the kernels' tangents.


def test_the_inversion_is_differentiable_by_its_echoes_and_first_angle():
    signal = random(8, 0.3, 0.7, (2, 10)).requires_grad_()
    first = tensor([120.0, 150.0]).requires_grad_()
    timing = {"ESP": 4.0, "T1": 900.0, "T2": 70.0}
    settings = {"eps": 1e-6, "atol": 1e-5, "rtol": 1e-4}
    assert torch.autograd.gradcheck(
        lambda s, f: prescribed_flips(s, first_flip=f, **timing),
        (signal, first),
        **settings,
    )
    assert torch.autograd.gradcheck(
        lambda s: prescribed_flips(s, maximum_flip=140.0, **timing),
        (signal,),
        **settings,
    )
    # The numbers are those of the plain call, whatever asks for the gradient.
    plain = prescribed_flips(signal.detach(), first_flip=first.detach(), **timing)
    linked = prescribed_flips(signal, first_flip=first, **timing)
    same(linked[0].detach(), plain[0])
    same(linked[1].detach(), plain[1])
    with torch.no_grad():
        assert not prescribed_flips(signal, **timing)[0].requires_grad


def test_a_gradient_comes_back_in_the_kind_its_tensor_has():
    signal = torch.full((8,), 0.5, requires_grad=True)
    flip, _ = prescribed_flips(signal)
    (gradient,) = torch.autograd.grad(flip.sum(), signal)
    assert flip.dtype == F and gradient.dtype == torch.float32
    assert gradient.shape == signal.shape


def test_the_echo_time_is_differentiable_by_the_angles():
    flip = random(9, 40.0, 160.0, (3, 12)).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda f: effective_te(f, 4.0, first_ESP=5.0),
        (flip,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    with pytest.raises(ValueError, match="tangents or for a gradient"):
        effective_te(flip, 4.0, flip_tangents=torch.zeros(1, 3, 12))
    # An echo without signal has no echo time, and moves no angle.
    silent = tensor([0.0, 90.0, 120.0]).requires_grad_()
    times = effective_te(silent, 4.0)
    (gradient,) = torch.autograd.grad(times[1:].sum(), silent)
    assert torch.isfinite(gradient).all()


def test_a_busse_train_is_differentiable_by_the_angles_asked_for():
    controls = tensor([[25.0, 70.0, 120.0], [30.0, 65.0, 110.0]]).requires_grad_()

    def trains_of(c):
        return variable_refocusing_flips(
            [40, 46], min_flip=c[:, 0], centre_flip=c[:, 1], max_flip=c[:, 2]
        )

    assert torch.autograd.gradcheck(
        trains_of, (controls,), eps=1e-5, atol=1e-4, rtol=1e-3
    )
    flip, jacobian = variable_refocusing_flips(
        40, min_flip=tensor(25.0).requires_grad_(), jacobian=True
    )
    assert flip.requires_grad and jacobian.shape == (40, 3)
    same(flip.detach(), variable_refocusing_flips(40))


# Trains designed for a sequence (mr.design).


def test_a_designed_busse_train_is_the_trains_in_radians_with_a_gradient():
    train = mr.design.busse_train(106)
    near(torch.rad2deg(train), variable_refocusing_flips(106), 1e-12)
    chosen = mr.design.busse_train(
        66,
        minimum_flip_angle=math.radians(30.0),
        centre_flip_angle=math.radians(60.0),
        maximum_flip_angle=math.radians(140.0),
        centre_echo=30,
    )
    expected = variable_refocusing_flips(
        66, min_flip=30.0, centre_flip=60.0, max_flip=140.0, centre_echo=30
    )
    near(torch.rad2deg(chosen), expected, 1e-10)
    angles = tensor([math.radians(a) for a in (25.0, 70.0, 120.0)]).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda a: mr.design.busse_train(
            40, minimum_flip_angle=a[0], centre_flip_angle=a[1], maximum_flip_angle=a[2]
        ),
        (angles,),
        eps=1e-7,
        atol=1e-4,
        rtol=1e-3,
    )
    for wrong in (
        {"length": 106.5},
        {"startup_echoes": 106},
        {"centre_echo": 5},
        {"minimum_flip_angle": math.radians(80.0)},
        {"maximum_flip_angle": math.pi},
        {"initial_decay": 0.0},
    ):
        with pytest.raises(ValueError):
            mr.design.busse_train(**({"length": 106} | wrong))
    with pytest.raises(ValueError, match="feasible"):
        mr.design.busse_train(66, maximum_flip_angle=math.radians(100), centre_echo=6)


def test_a_pd_train_gives_its_target_until_the_bound_holds_it():
    timing = {"echo_spacing": 3.416e-3, "first_echo_time": 4.162e-3}
    train = mr.design.pd_train(60, **timing)
    assert train.shape == (60,) and train.dtype == F
    degrees = torch.rad2deg(train)
    assert float(degrees[0]) == pytest.approx(mr.design.PD_CENTRE[0])
    assert degrees.max() <= 150.0 + 1e-9
    target = mr.design.pd_target(60, mr.design.PD_CENTRE)
    echoes = cpmg_echoes(degrees, ESP=3.416, first_ESP=4.162, T1=1000.0, T2=100.0)
    free = degrees[1:] < 150.0 - 1e-6
    reached = (echoes.real[1:] - target[1:]).abs()
    assert free.sum() > 30
    assert float(reached[free].max()) < 1e-10
    # Where the bound holds an angle, the echo is below the target.
    assert (echoes.real[1:][~free] <= target[1:][~free] + 1e-12).all()
    for wrong in (
        {"length": 1},
        {"length": 40.5},
        {"echo_spacing": 0.0},
        {"plateau_signal": 1.5},
        {"plateau_fraction": 1.0},
        {"maximum_flip_angle": math.pi},
        {"first_flip_angle": math.radians(160.0)},
        {"reference_t2": math.inf},
    ):
        with pytest.raises(ValueError):
            mr.design.pd_train(**({"length": 40, "echo_spacing": 4e-3} | wrong))


def test_train_designs_are_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    pytest.importorskip("blochsim.trains")
    for length, settings in (
        (106, {}),
        (66, {"centre_echo": 30, "minimum_flip_angle": math.radians(30.0)}),
        (40, {"startup_echoes": 2, "initial_decay": 1.6}),
    ):
        theirs = torch.as_tensor(pp.make_busse_schedule(length, **settings))
        near(mr.design.busse_train(length, **settings), theirs, 1e-12)
    names = (
        "first_flip_angle plateau_signal plateau_slope plateau_fraction "
        "tail_signal tail_exponent initial_signal initial_decay"
    ).split()
    periphery = dict(zip(names, mr.design.PD_PERIPHERY, strict=True))
    periphery["first_flip_angle"] = math.radians(periphery["first_flip_angle"])
    for length, spacing, settings in (
        (40, 0.003416, {"first_echo_time": 0.004162}),
        (64, 0.0035, periphery),
        (30, 0.005, {"maximum_flip_angle": math.radians(110), "reference_t2": 0.06}),
    ):
        theirs = pp.make_pd_target_schedule(length, spacing, **settings)
        ours = mr.design.pd_train(length, spacing, **settings)
        near(ours, torch.as_tensor(theirs), 1e-12)


def echo_ordering(length: int, shape: tuple[int, int]) -> torch.Tensor:
    """A plane whose centre is acquired at the centre echo: the echo index
    grows with the radius on one half and falls on the other."""
    acquired = length - 6
    y, z = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    radius = torch.hypot(
        (y - shape[0] // 2) / (shape[0] / 2), (z - shape[1] // 2) / (shape[1] / 2)
    )
    centre = (acquired - 1) // 2
    side = torch.where(y >= shape[0] // 2, 1, -1)
    echo = torch.round(centre + side * radius * (acquired - 1 - centre))
    return echo.clamp(0, acquired - 1).long()


def test_point_spread_forms_of_an_echo_ordering():
    plane = echo_ordering(26, (20, 16))
    energy, moment = mr.design.psf_forms(plane, 20)
    assert energy.shape == moment.shape == (20, 20)
    near(energy, energy.T, 0.0)
    near(moment, moment.T, 1e-12)
    # A flat signal over the ellipse is the narrowest point it can make; a
    # signal that falls off along the train makes a wider one.
    flat = torch.ones(20, dtype=F)
    falling = torch.linspace(1.0, 0.2, 20, dtype=F)

    def radius(signal):
        return math.sqrt(
            float(signal @ moment @ signal) / float(signal @ energy @ signal)
        )

    assert radius(falling) > 1.1 * radius(flat)
    # A point not sampled takes its nearest neighbour's echo: a plane with
    # every second line dropped has the forms of the lines that fill it.
    thinned = plane.clone()
    thinned[:, 1::2] = -1
    filled = plane.clone()
    filled[:, 1::2] = plane[:, 0::2]
    for ours, expected in zip(
        mr.design.psf_forms(thinned, 20), mr.design.psf_forms(filled, 20), strict=True
    ):
        near(ours, expected, 1e-12)
    with pytest.raises(ValueError, match="beyond"):
        mr.design.psf_forms(plane, 19)
    with pytest.raises(ValueError, match="two-dimensional"):
        mr.design.psf_forms(plane[:2], 20)
    optimizer = pytest.importorskip("pypulseqpp._busse_opt")
    theirs = optimizer.psf_weights(plane.numpy(), 20)
    near(energy, torch.as_tensor(theirs[0].copy()), 1e-12)
    near(moment, torch.as_tensor(theirs[1].copy()), 1e-9 * float(moment.abs().max()))


FIT = {
    "echo_spacing": 5e-3,
    "first_echo_time": 5e-3,
    "repetition_time": 0.5,
    "t1": (1.2, 1.4, 3.6),
    "t2": (0.035, 0.03, 0.25),
    "b1_scales": (0.9, 1.1),
    "contrast_pair": (2, 0),
}


def test_a_fitted_busse_train_costs_less_and_keeps_what_it_must():
    plane = echo_ordering(26, (20, 16))
    fitted = mr.design.fit_busse(26, echo_map=plane, iters=40, **FIT)
    assert fitted.tuned.improved and fitted.tuned.feasible
    low, middle, high = (math.degrees(c) for c in fitted.controls.tolist())
    assert 5.0 <= low <= 45.0 and 50.0 <= middle <= 90.0 and 100.0 <= high <= 120.0
    assert middle - low >= 5.0 - 1e-9 and high - middle >= 5.0 - 1e-9
    # The train is the Busse train of those angles, and plays none above the
    # prescribed maximum.
    again = mr.design.busse_train(
        26,
        minimum_flip_angle=fitted.controls[0],
        centre_flip_angle=fitted.controls[1],
        maximum_flip_angle=fitted.controls[2],
        startup_echoes=6,
    )
    near(fitted.flip, again, 1e-9)
    assert fitted.flip.max() <= math.radians(120.0) + 1e-9
    # Less to pay than the prescription, within the energy and the contrast.
    assert fitted.energy + fitted.radius < 2.0 - 0.05
    assert fitted.energy <= 1.0 + 1e-9
    assert fitted.contrast >= 1.0 - 0.045 - 1e-6
    prescribed = mr.design.busse_train(26)
    assert float((fitted.flip**2).sum() / (prescribed**2).sum()) == pytest.approx(
        fitted.energy, rel=1e-9
    )
    # The echo time at the centre echo is the prescription's.
    centre = 6 + (26 - 6 - 1) // 2
    times = [
        float(effective_te(torch.rad2deg(train[: centre + 1]), 5.0)[-1])
        for train in (fitted.flip, prescribed)
    ]
    assert times[0] == pytest.approx(times[1], abs=1e-6)
    assert fitted.effective_te == pytest.approx(1e-3 * times[1], abs=1e-12)
    # The forms themselves may be given, and another echo time held.
    forms = mr.design.psf_forms(plane, 20)
    held = mr.design.fit_busse(
        26, forms=forms, iters=10, effective_te=1e-3 * times[1] - 2e-3, **FIT
    )
    time = float(effective_te(torch.rad2deg(held.flip[: centre + 1]), 5.0)[-1])
    assert time == pytest.approx(times[1] - 2.0, abs=1e-6)
    with pytest.raises(ValueError, match="echo_map or forms"):
        mr.design.fit_busse(26, **FIT)
    with pytest.raises(ValueError, match="echo_map or forms"):
        mr.design.fit_busse(26, echo_map=plane, forms=forms, **FIT)


def test_a_fitted_busse_train_is_as_good_as_pypulseqpps():
    pp = pytest.importorskip("pypulseqpp")
    pytest.importorskip("blochsim.models")
    pytest.importorskip("scipy.optimize")
    plane = echo_ordering(26, (20, 16))
    theirs = torch.as_tensor(pp.fit_busse_schedule(26, echo_map=plane.numpy(), **FIT))
    ours = mr.design.fit_busse(26, echo_map=plane, **FIT)
    prescribed = mr.design.busse_train(26)
    forms = mr.design.psf_forms(plane, 20)
    from mrlang._train_design import _echo_magnitudes, _psf_radius

    def cost(train):
        signal = _echo_magnitudes(
            train, 5e-3, 5e-3, 0.5, [1200, 1400, 3600], [35, 30, 250], [0.9, 1.1], 8
        )
        return (train**2).sum(), _psf_radius(signal[:, :, 6:].reshape(-1, 20), *forms)

    reference = cost(prescribed)
    sums = [
        float(energy / reference[0] + radius.mean() / reference[1].mean())
        for energy, radius in (cost(theirs), cost(ours.flip))
    ]
    # pypulseqpp lets the echo time fall by a tenth of a millisecond, which
    # is worth a little; the echo time is held exactly here.
    assert sums[1] < sums[0] + 0.01
    assert sums[1] == pytest.approx(ours.energy + ours.radius, abs=1e-6)
