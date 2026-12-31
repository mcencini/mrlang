"""Cross-check profile worker signatures and the projected scratch multiplier."""

import re

import pytest
import test_indirect_certificate as indirect
from mrlang import _epg

pytestmark = indirect.pytestmark


def signature(kind, derivatives, back):
    # Independent host packet order. A bare index has no memref descriptor.
    ranks = [2, 2, 2, 2, 3] + [1] * 6
    if "diffusion" in kind:
        ranks.extend([1, 1])
    ranks.append(3)
    if "shims" in kind:
        ranks.append(2)
    ranks.extend([0, 2])
    if derivatives:
        ranks.extend([1, 1, 2, 3])
    if back:
        ranks.extend([2, 2, 2, 0])
        if "shims" in kind:
            ranks.append(2)
    return [
        ty
        for rank in ranks
        for ty in (["ptr", "ptr"] * bool(rank) + ["i64"] * (2 * rank + 1))
    ]


@pytest.mark.parametrize(
    "kind,wrt",
    [
        (k, w)
        for k, ws in _epg.DERIVATIVES.items()
        if k.startswith("profile")
        for w in ws
    ],
)
@pytest.mark.parametrize("back", [False, True])
def test_profile_layout(kind, wrt, back):
    form = _epg.epg_form(wrt, True, True, not back, 0, kind, back=back)
    text = indirect.compile_cpu(form, "--mri-lower-epg=lanes=4")
    (args,) = re.findall(r"^define void @mrlang_kernel\((.*)\) \{", text, re.M)
    assert [a.split()[0] for a in args.split(", ")] == signature(kind, wrt, back)
    if not back:
        # Worker %34 is the factor-column extent. It follows the four
        # rank-two pulse/sample descriptors and two worker arguments.
        count = 2 * (len(wrt) + 1)
        op = (
            f"mul i64 %34, {count}"
            if count & (count - 1)
            else f"shl i64 %34, {count.bit_length()-1}"
        )
        worker = text.split("define internal void @mrlang_kernel_voxels(")[1].split(
            "\n}"
        )[0]
        sizes = re.findall(r"(%\d+) = " + op + r"$", worker, re.M)
        assert any(f"alloca <4 x float>, i64 {size}," in worker for size in sizes)
