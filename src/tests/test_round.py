"""The benchmark of every merge (bench/round.py): what it calls worse, and its cases on
small grids against their references."""

import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if not (ROOT / "bench" / "round.py").exists():
    pytest.skip("the benchmarks are in the repository only", allow_module_level=True)
sys.path.insert(0, str(ROOT / "bench"))
import cases  # noqa: E402
import round as rounds  # noqa: E402

ROW = {"card": "a card", "ms": 10.0, "spread": 0.01, "peak_mib": 100.0, "held_mib": 9}
ROW |= {"setup_mib": 200, "own_mib": 900, "reserved_mib": 800}
ROW |= {"error": 1e-3, "reference": "the truth"}
ROW |= {"sketch": [3.0, 4.0], "noise": 0.0}


def said(capsys, was=None, **now):
    old = {"a": {"case": "a", **ROW, **(was or {})}}
    code = rounds.report(old, {"a": {"case": "a", **ROW, **now}})
    return code, capsys.readouterr().out.split("\n| case")[0]


@pytest.mark.parametrize(
    "now, word",
    [
        ({"ms": 10.5}, "slower"),
        ({"peak_mib": 110.0}, "larger  a: peak"),
        ({"reserved_mib": 840}, "larger  a: reserved"),
        ({"own_mib": 940}, "larger  a: own"),
        ({"error": 2e-3}, "less accurate"),
        ({"error": float("nan")}, "less accurate"),
        ({"failed": "exit 1"}, "FAILED"),
    ],
)
def test_worse_is_said(capsys, now, word):
    code, text = said(capsys, **now)
    assert code == 1 and word in text


@pytest.mark.parametrize(
    "now",
    [
        {"ms": 10.2},
        {"ms": 11.0, "spread": 0.06},  # the processes were as far apart
        {"ms": 11.0, "again": [10.6, 10.7], "again_spread": 0.0},  # as was the old code
        {"peak_mib": 102.0},
        {"own_mib": 920},
        {"error": 1e-3 + 1e-7},
    ],
)
def test_noise_is_not_worse(capsys, now):
    code, text = said(capsys, **now)
    assert code == 0 and "Nothing got worse" in text


def test_memory_that_only_moved_is_not_worse(capsys):
    """Radial volumes, 256^3: gridding keeps no Toeplitz function, so its calls take
    more and it needs less in all."""
    was = {"peak_mib": 128.0, "held_mib": 256}
    code, text = said(capsys, was=was, peak_mib=350.0, held_mib=0)
    assert code == 0 and "peak 128 to 350 MiB, in all 384 to 350" in text
    code, text = said(capsys, was=was, peak_mib=442.0, held_mib=0)
    assert code == 1 and "larger  a: peak" in text
    # A little beside much that is held is still said.
    code, text = said(capsys, was={"held_mib": 5000}, held_mib=5000, peak_mib=120.0)
    assert code == 1 and "larger  a: peak" in text


def test_the_table_shows_what_is_held(capsys):
    row = {"case": "a", **ROW}
    rounds.table({"a": row}, {"a": row | {"held_mib": 0}})
    assert "| 100 + 9 | 100 + 0 | 900 |" in capsys.readouterr().out


def test_a_lost_case_is_worse(capsys):
    assert rounds.report({"a": {"case": "a", **ROW}}, {}) == 1


def test_another_image_is_said(capsys):
    code, text = said(capsys, sketch=[3.0, 4.1])
    assert code == 0 and "differs by 2.0e-02" in text


def test_a_result_without_reference_is_held_to_the_last(capsys):
    none = {"error": None}
    code, text = said(capsys, none, **none, sketch=[3.0, 4.01])
    assert code == 0 and "Nothing got worse" in text
    for sketch in ([3.0, 4.1], [3.0, float("nan")]):
        code, text = said(capsys, none, **none, sketch=sketch)
        assert code == 1 and "another result  a: the result differs" in text


@pytest.mark.parametrize("error, sketch", [(1.0, [3.0, 4.0]), (None, [30.0, 4.0])])
def test_a_wrong_result_is_never_better(capsys, error, sketch):
    now = {"error": error, "sketch": sketch, "ms": 1.0, "peak_mib": 10.0}
    code, text = said(capsys, {"error": error and 1e-3}, **now)
    assert code == 1 and "Better" not in text


def test_sketches_are_as_far_apart_as_images():
    x = torch.randn(3, 50, 70, dtype=torch.complex64)
    for off in (1e-2, 1e-5):
        y = x + off * torch.randn_like(x)
        far = rounds.distance(rounds.sketch(y), rounds.sketch(x))
        assert far == pytest.approx(off, rel=0.5)


@pytest.mark.parametrize("name", [n for n in cases.CASES if "bloch" not in n])
def test_cases_against_their_references(name):
    case = cases.CASES[name].small(8)
    run = case.build(case.data("cpu"))
    x = run.apply()
    assert torch.isfinite(torch.view_as_real(x + 0j)).all()
    if run.error is not None:
        # Solves stop long before their end; fast gridding is off by some 1e-3.
        most = 0.7 if case.reference == cases.TRUTH else 5e-3
        most = 2e-6 if case.reference == cases.OUT else most
        assert run.error(x) < most


@pytest.mark.skipif(sys.platform != "linux", reason="memory is read from /proc")
def test_a_round_by_the_command_line(tmp_path):
    command = [sys.executable, str(ROOT / "bench" / "round.py"), "run", "--small"]
    command += ["--device", "cpu", "--only", "normal-cine", "--seconds", "0.1"]
    out = tmp_path / "a.jsonl"
    subprocess.run([*command, "--out", str(out)], check=True)
    row = json.loads(out.read_text())
    assert row["ms"] > 0 and len(row["runs"]) == 2 and row["error"] < 2e-6
    assert len(row["sketch"]) == 128


def test_kernels_of_a_trace_are_added_up_by_name():
    import by_kernel

    def ran(name, ts, dur, grid):
        args = {"grid": [grid, 1, 1], "block": [256, 1, 1]}
        return {"cat": "kernel", "name": name, "ts": ts, "dur": dur, "args": args}

    first = "void mrlang_lines::strided_kernel<mrlang_k_1a_ns::In>(int, long)"
    events = [ran(first, 0, 10, 4), ran("k_axpy(float)", 12, 5, 9)]
    events += [ran(first, 17, 30, 8), {"cat": "cpu_op", "ts": 0, "dur": 99}]
    rows, idle = by_kernel.grouped(events)
    assert idle == 2
    assert [(r[1], r[3], r[4]) for r in rows] == [(8, 2, 40), (9, 1, 5)]
    assert rows[0][0].startswith("strided_kernel<") and rows[1][0] == "k_axpy"
    assert by_kernel.waits(events) == [(2, rows[0][0], "k_axpy")]
