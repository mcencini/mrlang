"""The two checks of a card's kernels that run without a card: bytes moved
(bench/traffic.py) and machine code (tools/machine_code.py)."""

import pathlib
import sys

import card_on_host
import mrlang as mr
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if not (ROOT / "bench" / "traffic.py").exists():
    pytest.skip("the benchmarks are in the repository only", allow_module_level=True)
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "tools")]
OPT = ROOT / "build" / "compiler" / "mrlang-opt"


@pytest.mark.skipif(
    not card_on_host.COUNTING or not OPT.exists(), reason="needs clang and mrlang-opt"
)
def test_bytes_a_voxel_are_those_of_the_passes(card_kernels):
    """Radial, 2 coils: the image and the maps once each way for every coil, the
    function once, the answer added up, and four half-done copies between passes."""
    import limits
    import traffic

    coils = 2
    with traffic.cost_cases.there():
        op = limits.toeplitz((8, 8, 8), coils)
    slow, cached = traffic.moved(traffic.kernel_counts(op, 32.0**3))
    planned = limits.today(op, "lines") / 512
    assert slow == pytest.approx(planned, rel=0.15)
    assert cached > 0
    # What is cleared before the first launch is cleared once, however many calls.
    launches = [{"answer": (0.0, 8.0)}, {"maps": (16.0, 0.0), "cached": (4.0, 0.0)}]
    assert traffic.moved(launches, 3) == (56.0, 12.0)


@pytest.mark.skipif(
    not card_on_host.COUNTING or not OPT.exists(), reason="needs clang and mrlang-opt"
)
@pytest.mark.parametrize("size, twice", [(192, 0), (256, 1 / 8)])
def test_slices_in_the_cache_read_image_and_maps_once(size, twice):
    """The maps again in the rows that shared memory has no room for (planes.h)."""
    import limits
    import traffic

    coils, n = 2, 16
    with traffic.cost_cases.there():
        op = limits.lines_of_a_volume((32, n, n), coils)
    slow, cached = traffic.moved(
        traffic.kernel_counts(op, (size / n) ** 2, planes=True)
    )
    assert slow == pytest.approx(8 * coils * (1 + twice) + 8 + 8)
    assert cached > 0


def test_calls_that_move_more_than_one_would_are_faults():
    import traffic

    row = {"case": "a", "calls": 8, "bytes_per_voxel": 640.0, "in_one_call": 584.0}
    assert len(traffic.faults(row, {})) == 1
    good = row | {"calls": 1, "in_one_call": 640.0}
    assert not traffic.faults(good, {"a": {"bytes_per_voxel": 640.0}})
    assert len(traffic.faults(good, {"a": {"bytes_per_voxel": 600.0}})) == 1


def test_the_plan_is_made_as_on_an_a40_and_leaves_no_trace():
    import limits
    import traffic
    from mrlang import _choices

    before = _choices.name
    if not traffic._runtime.kernel_path("callbacks_cuda.so").exists():
        pytest.skip("needs the kernel libraries")
    plan = traffic.plan_of(limits.toeplitz((256,) * 3, 4))
    assert (plan.way, plan.calls, plan.coils) == ("lines", 1, 4)
    assert _choices.name is before
    assert not torch.cuda.is_available() or torch.cuda.memory_allocated() == 0


@pytest.mark.parametrize("coils, together", [(12, 12), (32, 12)])
def test_short_transforms_take_the_coils_together_within_six_images(
    coils, together, card_kernels
):
    """Else each call reads, or writes and adds, the whole image for one coil."""
    import traffic
    from bench_epi import CASES, lattice
    from mrlang import _lattice

    shape, *steps = CASES["lam3d"]
    maps = torch.zeros(1, dtype=torch.complex64).expand(coils, *shape)
    A = mr.Sense(maps, mask=lattice(shape, *steps)[:, :, None].float())
    for op in (A, A.H):
        with traffic.an_a40() as device:
            short = _lattice.stand_in(op, device)
            assert short is not op
            if not traffic._runtime.has_kernel(short, device):
                pytest.skip("needs the kernel libraries")
        plan = traffic.plan_of(short)
        assert (plan.way, plan.coils) == ("plain", together)


SASS = """
		Function : pass_kernel
        /*0000*/                   LDL R1, [R1+0x8] ;
        /*0010*/                   LDS.64 R4, [R2] ;
        /*0020*/                   FFMA R0, R4, R5, R6 ;
        /*0030*/                   LD.E R3, [R8] ;
        /*0040*/                   LDG.E.64 R8, [R8] ;
        /*0050*/                   STS [R2], R4 ;
                                                                /* 0x000fe200 */
		Function : other
        /*0000*/                   FADD R0, R4, R5 ;
"""


def test_slow_loads_and_lost_arithmetic_are_faults():
    import machine_code

    found = machine_code.counted(SASS)
    kinds = ("shared", "stored", "card", "generic", "stack", "float")
    assert found["pass_kernel"] == dict.fromkeys(kinds, 1)
    assert not machine_code.faults(found["other"], None)
    now = found["pass_kernel"]
    assert len(machine_code.faults(now, None)) == 2
    assert not machine_code.faults(now, now)
    assert len(machine_code.faults(now, now | {"float": 2})) == 1


PTXAS = """
ptxas info    : Compiling entry function 'pass_kernel' for 'sm_86'
ptxas info    : Function properties for pass_kernel
    344 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 62 registers, used 1 barriers, 440 bytes cmem[0]
"""


def test_registers_that_spill_or_leave_room_for_fewer_blocks_are_faults():
    import machine_code

    found = machine_code.reported(PTXAS)
    assert found == {"pass_kernel": {"registers": 62, "spill": 16, "frame": 344}}
    now = dict.fromkeys(machine_code.KINDS, 0) | found["pass_kernel"]
    assert len(machine_code.faults(now, None)) == 2
    assert not machine_code.faults(now, now)
    assert not machine_code.faults(now, now | {"registers": 57})  # of eight, as many
    assert len(machine_code.faults(now, now | {"registers": 32})) == 1
    assert len(machine_code.faults(now, now | {"registers": 32, "spill": 8})) == 2
    # The registers lie in four parts: 768 threads with 80 of them, not 819.
    assert machine_code.at_once(80) == 3
    assert machine_code.at_once(88) == 2


def test_kernels_of_one_name_in_several_files_are_told_apart():
    """The order of the files decided which one a kernel was compared with (#430)."""
    import machine_code

    now = [("k", {"registers": 128}), ("k", {"registers": 64})]
    small, large = {"registers": 32}, {"registers": 128}
    for before in ([small, large], [large, small]):
        lines, bad = machine_code.compared(now, {"k": before})
        assert bad == 0
        assert [n for n in lines if "unclear, 2 of this name before" in n]
    lines, bad = machine_code.compared(now, {"k": [small]})
    assert bad == 2
    assert machine_code.compared(now, {}) == ([], 0)

    text = ".visible .entry k(\n)\n{{\n$L__BB{}_2:\n{}\n}}\n"
    text += ".weak .entry other(\n)\n{{\n}}\n"
    first = machine_code.variants(text.format(1, "add"))
    assert set(first) == {"k", "other"}
    assert machine_code.variants(text.format(7, "add")) == first
    assert machine_code.variants(text.format(1, "mul"))["k"] != first["k"]


def test_a_volume_short_of_lines_along_one_axis_only_is_slices():
    """Every place of the first axis is an image of its own then, as it lies: no
    transform along that axis, and no turning of the maps."""
    import traffic
    from mrlang import _lattice, _runtime

    if _runtime.lines() is None:
        pytest.skip("no line kernels for a card are installed")
    shape = (40, 256, 256)
    for partitions, axes in ((1, (2,)), (40, (1, 2))):
        some = torch.arange(256)[:, None] % 7 % 3 == 0
        some = some.repeat(partitions, 1, 1)
        some[0, 100] = True  # one line that no other partition has
        maps = torch.ones(8, *shape, dtype=torch.complex64)
        op = traffic.on_card(mr.Sense(maps, mask=some.float()).N)
        with traffic.an_a40() as device:
            made = _lattice.stand_in(op, device)
        assert [f.axes for f in made._factors() if type(f) is mr.FFT] == [axes]


@pytest.mark.parametrize("regular", [True, False])
def test_a_solve_on_a_regular_pattern_keeps_its_short_transforms(regular, monkeypatch):
    """A few places at a time are for whole ones: 68 ms for 51 on an A40.  And for
    volumes that are not thin: 32 x 192 x 192 takes 1.8 ms whole and 3.9 by places."""
    import traffic
    from mrlang import _layout, _places, _runtime

    if _runtime.lines() is None:
        pytest.skip("no line kernels for a card are installed")
    some = torch.zeros(64, 128, 1)
    some[::2, ::4] = 1
    if not regular:
        some = (torch.rand(some.shape, generator=torch.Generator()) < 0.3).float()
    op = mr.Sense(torch.ones(8, 64, 128, 128, dtype=torch.complex64), mask=some).N
    flat = _layout._flat(op)
    flat.maps = flat.maps.as_subclass(traffic.OnCard)
    own, op = _layout._flat, traffic.on_card(op)
    monkeypatch.setattr(
        _layout, "_flat", lambda op, *a, **k: own(op, *a, **k) if a or k else flat
    )
    b = torch.ones(op.ishape, dtype=torch.complex64).as_subclass(traffic.OnCard)
    monkeypatch.setattr(_places, "Places", lambda *_: _places)
    with traffic.an_a40() as device:
        made = _places.plan(op, [], b, device, 10, 4)
        assert (made is None) == regular
        assert _layout.folded(op, device) == regular
