"""IR correspondence for MriVerification.gram_{paired,once}_rewrite in Lean.

Run the actual SubspaceGram rule via mrlang-opt, not a second implementation
of its matcher. The Lean proofs check the algebra universally; this test
checks that the real rewrite emits the intended Gram, operand order, axis,
and packed interpretation, and guards the scope of its applicability. It
does not assert equivalence of generated floating-point code.
"""

import re

import pytest
from test_rules import END, simplified


def rewrite_gram(
    *,
    once=False,
    varied=False,
    normal=True,
    mask_type="tensor<?x?xcomplex<f32>>",
    basis_type="tensor<?x?xcomplex<f32>>",
    axis=0,
    packed=False,
    pairs=False,
    distinct_basis=False,
):
    basis_attrs = f"axis = {axis} : i64" + (", packed = true" if packed else "")
    mask_attrs = []
    if varied:
        mask_attrs.append("varies = 3 : i64")
    if pairs:
        mask_attrs.append("pairs")
    mask_attrs = f" {{{', '.join(mask_attrs)}}}" if mask_attrs else ""
    left_basis = "%b"
    other_basis = ""
    if distinct_basis:
        left_basis = "%different"
        other_basis = (
            f"  %different = mri.mix %other {{{basis_attrs}}} : {basis_type}"
            " as !image\n"
        )
    if once:
        middle = "  %a = mri.compose %bh, %m, %b : !image, !image, !image"
    else:
        middle = (
            "  %mh = mri.adjoint %m : !image\n"
            "  %a = mri.compose %bh, %mh, %m, %b : !image, !image, !image, !image"
        )

    return simplified(
        f"""  %b = mri.mix %w {{{basis_attrs}}} : {basis_type} as !image
{other_basis}  %bh = mri.adjoint {left_basis} : !image
  %m = mri.multiply %mask{mask_attrs} : {mask_type} as !image
{middle}
{END}""",
        f", %w: {basis_type}, %mask: {mask_type}"
        + (f", %other: {basis_type}" if distinct_basis else ""),
        normal,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"mask_type": "tensor<?x?xf32>"},
        {"once": True, "varied": True, "mask_type": "tensor<?x?xf32>"},
        {"axis": 1, "mask_type": "tensor<?xf32>"},
        {"axis": 1, "once": True, "varied": True, "mask_type": "tensor<?xf32>"},
    ],
)
def test_verified_subspace_gram_mapping(kwargs):
    out = rewrite_gram(**kwargs)
    # The function arguments are x, basis, mask. Identify the real emitted
    # arguments from the printer instead of depending on their chosen names.
    signature = out.split("func.func @f(", 1)[1].split(") ->", 1)[0]
    _, basis, mask = re.findall(r"(%[\w]+): tensor", signature)
    assert out.count("mri.gram ") == 1
    gram_line = next(line for line in out.splitlines() if "mri.gram " in line)
    assert f"mri.gram {mask}, {basis}" in gram_line
    assert ("once" in gram_line) == kwargs.get("once", False)
    result = gram_line.split("=", 1)[0].strip()
    mix_line = next(line for line in out.splitlines() if "mri.mix " in line)
    assert f"mri.mix {result}" in mix_line
    assert "packed = true" in mix_line
    assert f"axis = {kwargs.get('axis', 0)} : i64" in mix_line
    assert "mri.multiply " not in out
    assert out.count("mri.mix ") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"normal": False},
        # A single complex weight is not Hermitian, even if it is diagonal.
        {"once": True, "varied": True},
        {"once": True, "mask_type": "tensor<?x?xf32>"},
        {"basis_type": "tensor<?x?x?xcomplex<f32>>"},
        {"packed": True},
        # At axis 1, a rank-two mask can vary along an earlier axis.
        {"axis": 1},
        {"pairs": True, "mask_type": "tensor<?x?x2xf32>"},
        {"distinct_basis": True},
    ],
)
def test_verified_subspace_gram_refuses_outside_scope(kwargs):
    out = rewrite_gram(**kwargs)
    assert "mri.gram " not in out
