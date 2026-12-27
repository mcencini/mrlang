"""The rules for products (NormalRules.cpp) on MLIR's text."""

import pathlib
import subprocess

import pytest

OPT = pathlib.Path(__file__).parents[2] / "build" / "compiler" / "mrlang-opt"
IMAGE = "tensor<?x?xcomplex<f32>>"
COILS = "tensor<?x?x?xcomplex<f32>>"

HEAD = f"""
!image = !mri.linop<{IMAGE} -> {IMAGE}>
!coils = !mri.linop<{COILS} -> {COILS}>
!maps = !mri.linop<{IMAGE} -> {COILS}>
"""


def simplified(body, given="", normal=False):
    text = f"{HEAD}\nfunc.func @f(%x: {IMAGE}{given}) -> {IMAGE} {{\n{body}\n}}\n"
    how = f"--mri-simplify-products=normal={str(normal).lower()}"
    done = subprocess.run(
        [str(OPT), how, "-"], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


END = f"  %y = mri.apply %a, %x : !image, {IMAGE}\n  return %y : {IMAGE}"


def test_a_transform_and_its_adjoint_cancel_and_the_coils_leave_their_energy():
    out = simplified(
        f"""  %c = mri.multiply %w : {COILS} as !maps
  %f = mri.fft {{axes = array<i64: 1, 2>, centered}} : !coils
  %e = mri.compose %f, %c : !coils, !maps
  %h = mri.adjoint %e : !maps
  %a = mri.compose %h, %e : !mri.linop<{COILS} -> {IMAGE}>, !maps
{END}""",
        f", %w: {COILS}",
    )
    assert "mri.fft" not in out and "mri.compose" not in out
    assert out.count("mri.energy") == out.count("mri.multiply") == 1


@pytest.mark.parametrize("normal", [False, True])
def test_a_mask_and_a_basis_are_one_matrix_in_a_normal_operator_alone(normal):
    out = simplified(
        f"""  %b = mri.mix %w {{axis = 0 : i64}} : tensor<?x?xf32> as !image
  %m = mri.multiply %k : tensor<?x?xf32> as !image
  %e = mri.compose %m, %b : !image, !image
  %h = mri.adjoint %e : !image
  %a = mri.compose %h, %e : !image, !image
{END}""",
        ", %w: tensor<?x?xf32>, %k: tensor<?x?xf32>",
        normal,
    )
    assert ("mri.gram" in out) == normal
    assert ("packed = true" in out) == normal


@pytest.mark.parametrize(
    "masks, one",
    [
        ((3, 3), True),
        ((3, 1), True),
        ((1, 3), True),
        ((1, 2), False),
        ((3, None), False),
    ],
)
def test_weights_around_weights_are_one(masks, one):
    """Where the axes the product varies along are those of one of them, and both stay
    what they are."""
    pattern, middle = (f" {{varies = {v} : i64}}" if v else "" for v in masks)
    out = simplified(
        f"""  %s = mri.multiply %w{pattern} : tensor<?x?xf32> as !image
  %d = mri.multiply %k{middle} : tensor<?x?xf32> as !image
  %h = mri.adjoint %s : !image
  %a = mri.compose %h, %d, %s : !image, !image, !image
{END}""",
        ", %w: tensor<?x?xf32>, %k: tensor<?x?xf32>",
    )
    assert out.count("mri.multiply") == (1 if one else 2)
    assert ("adjoint = array<i1: true, false, false>" in out) == one


def test_weights_beside_their_adjoint_behind_a_rearrangement_go_through_it():
    def carried(name):
        body = f"""  %r = mri.opaque 7 {{isometry, coisometry}} as !image
  %d = mri.multiply %k {{varies = 1 : i64, carried = {name} : i64}} :
    tensor<?x?xf32> as !image
  %g = mri.adjoint %r : !image
  %a = mri.compose %g, %d, %r : !image, !image, !image
{END}"""
        return simplified(body, ", %k: tensor<?x?xf32>")

    assert "mri.carried" in carried(7) and "mri.opaque" in carried(7)
    assert "mri.carried" not in carried(8)  # it is another that can take them


def test_a_real_number_goes_to_the_front_and_a_complex_one_waits():
    body = """  %i = mri.scale 0.0, 1.0 as !image
  %two = mri.scale 2.0, 0.0 as !image
  %j = mri.opaque 7 as !image
  %a = mri.compose %j, %i, %j, %two, %j : !image, !image, !image, !image, !image
"""
    out = simplified(body + END)
    names = {}
    for line in out.splitlines():
        name, _, what = line.strip().partition(" = ")
        if what.startswith("mri.scale"):
            names[name] = "i" if "0.000000e+00, 1.0" in what else "2"
        elif what.startswith("mri.opaque"):
            names[name] = "j"
        elif what.startswith("mri.compose"):
            order = what.split(" : ")[0].removeprefix("mri.compose ").split(", ")
    assert [names[n] for n in order] == ["2", "j", "i", "j", "j"]


@pytest.mark.parametrize("known", ["isometry", "coisometry"])
def test_an_adjoint_cancels_on_the_side_that_is_known(known):
    out = simplified(
        f"""  %j = mri.opaque 7 {{{known}}} as !image
  %h = mri.adjoint %j : !image
  %a = mri.compose %h, %j : !image, !image
{END}"""
    )
    assert ("mri.opaque" in out) == (known == "coisometry")


def test_samples_off_the_grid_are_a_convolution_in_units():
    out = simplified(
        f"""  %n = arith.constant 8 : index
  %f = mri.nufft %w sizes(%n, %n, %n, %n) {{axes = array<i64: 0, 1>,
    parity = array<i64: 0>, periodic = array<i64>}} : {COILS} as !image
  %c = mri.multiply %w : {COILS} as !maps
  %e = mri.multiply %w : {COILS} as !maps
  %h = mri.adjoint %f : !image
  %a = mri.compose %h, %f : !image, !image
{END}""",
        f", %w: {COILS}",
        normal=True,
    )
    assert "mri.nufft" not in out and out.count("mri.units") == 1
    order = [line for line in out.splitlines() if "mri.compose" in line]
    assert len(order) == 1 and out.count("mri.transfer") == 1
    assert out.count("mri.phase") == out.count("mri.pad") == out.count("mri.fft") == 1


@pytest.mark.parametrize("filled", ["", ", filled"])
def test_a_matrix_goes_into_units_that_have_their_maps(filled):
    out = simplified(
        f"""  %o = mri.opaque 1 as !image
  %u = mri.units %o {{parity = array<i64: 0>, matrix{filled}}} : !image as !image
  %j = mri.mix %w {{axis = 0 : i64}} : {COILS.replace("complex<f32>", "f32")} as !image
  %h = mri.adjoint %j : !image
  %a = mri.compose %h, %u, %j : !image, !image, !image
{END}""",
        f", %w: {COILS.replace('complex<f32>', 'f32')}",
    )
    apply = next(line for line in out.splitlines() if "mri.apply" in line)
    of = apply.split("mri.apply ")[1].split(",")[0]
    made = next(line for line in out.splitlines() if line.strip().startswith(of + " ="))
    assert ("mri.units" in made) == bool(filled)


@pytest.mark.parametrize("facts", ["maps", "maps, apart"])
def test_sets_of_maps_go_into_units_that_take_the_coils_apart(facts):
    out = simplified(
        f"""  %o = mri.opaque 1 as !image
  %u = mri.units %o {{parity = array<i64: 0>, {facts}}} : !image as !image
  %j = mri.mix %w {{axis = 0 : i64}} : {COILS} as !image
  %h = mri.adjoint %j : !image
  %a = mri.compose %h, %u, %j : !image, !image, !image
{END}""",
        f", %w: {COILS}",
    )
    apply = next(line for line in out.splitlines() if "mri.apply" in line)
    of = apply.split("mri.apply ")[1].split(",")[0]
    made = next(line for line in out.splitlines() if line.strip().startswith(of + " ="))
    assert ("mri.units" in made) == ("apart" in facts)


PLANE = "tensor<?x?xcomplex<f32>>"


def batch(ends, attributes, inner="%f"):
    """Two terms ``D_l F M_l``; ``ends``: whether each has weights of its own."""
    second = "%w, %v" if ends else "%v, %v"
    a, b = second.split(", ")
    return f"""  %f = mri.fft {{axes = array<i64: 0, 1>}} : !image
  %d = mri.multiply %v : {PLANE} as !image
  %e = mri.multiply {a} : {PLANE} as !image
  %p = mri.compose %d, {inner}, %d : !image, !image, !image
  %q = mri.compose %e, {inner}, %e : !image, !image, !image
  %a = mri.batch %p, %q {{{attributes}}} : !image, !image as !image
{END}"""


def test_terms_side_by_side_are_one_product():
    more = f", %v: {PLANE}, %w: {PLANE}"
    out = simplified(batch(True, ""), more)
    each = [line for line in out.splitlines() if "mri.each" in line]
    assert "mri.batch" not in out and len(each) == 3
    assert [line.split("mri.each ")[1].count("%") for line in each] == [2, 1, 2]


def test_a_sum_over_segments_repeats_the_image_and_adds_the_samples():
    more = f", %v: {PLANE}, %w: {PLANE}"
    out = simplified(batch(True, "repeat, sum"), more)
    each = [line for line in out.splitlines() if "mri.each" in line]
    assert ["sum" in line for line in each] == [True, False, False]
    assert ["repeat" in line for line in each] == [False, False, True]


def test_terms_with_factors_of_their_own_stay_apart():
    out = simplified(
        f"""  %o = mri.opaque 1 as !image
  %q = mri.opaque 2 as !image
  %a = mri.batch %o, %q : !image, !image as !image
{END}"""
    )
    assert "mri.batch" in out and "mri.each" not in out


def added(terms, numbers, more=""):
    """A sum over two transforms, two that are equal and the identity."""
    of = ", ".join(terms)
    types = ", ".join(["!image"] * len(terms))
    re = ", ".join(str(float(n)) for n in numbers)
    im = ", ".join("0.0" for _ in numbers)
    return f"""  %f = mri.fft {{axes = array<i64: 0, 1>}} : !image
  %g = mri.fft {{axes = array<i64: 0, 1>}} : !image
  %d = mri.multiply %v : {PLANE} as !image
  %p = mri.compose %f, %d : !image, !image
  %q = mri.compose %g, %d : !image, !image
  %two = mri.scale 2.0, 0.0 as !image
  %t = mri.compose %two, %q : !image, !image
  %none = mri.zero as !image
{more}  %a = mri.sum {of} times [{re}] [{im}] : {types} as !image
{END}"""


def the_sum(out):
    lines = [line for line in out.splitlines() if "mri.sum" in line]
    assert len(lines) == 1
    return lines[0]


def test_equal_products_in_a_sum_are_one_term():
    out = simplified(
        added(["%p", "%two", "%t", "%none"], [1, 1, 3, 1]), f", %v: {PLANE}"
    )
    # F D + 2 I + 3 (2 F D) + 0
    assert "[7.000000e+00, 2.000000e+00]" in the_sum(out)


def test_what_cancels_in_a_sum_leaves_zero():
    out = simplified(added(["%p", "%t"], [-2, 1]), f", %v: {PLANE}")
    assert "mri.sum" not in out and "mri.zero" in out


@pytest.mark.parametrize("apart", [False, True])
def test_a_sum_in_a_sum_is_opened_and_blocks_take_its_number(apart):
    inner = f"""  %s = mri.sum %f, %p times [1.0, 2.0] [0.0, 0.0]
    {"{apart}" if apart else ""} : !image, !image as !image
"""
    out = the_sum(simplified(added(["%s"], [3], inner), f", %v: {PLANE}"))
    assert "[3.000000e+00, 6.000000e+00]" in out and ("apart" in out) == apart


def test_a_product_with_zero_is_zero():
    out = simplified(
        f"""  %f = mri.fft {{axes = array<i64: 0, 1>}} : !image
  %n = mri.zero as !image
  %a = mri.compose %f, %n : !image, !image
{END}"""
    )
    assert "mri.zero" in out and "mri.compose" not in out


MASK = "tensor<?x?xf32>"


def grappa(factors, kernels="wrap", axes=2):
    """A product of coil maps, a transform, GRAPPA and masks: ``C`` and ``Ch``,
    ``F`` and ``Fh``, ``G`` and ``Gh``, its lattice ``M`` and another mask ``O``."""
    types = {"C": "!maps", "Ch": f"!mri.linop<{COILS} -> {IMAGE}>"}
    names = ", ".join(f"%{f}" for f in factors)
    kinds = ", ".join(types.get(f, "!coils") for f in factors)
    return simplified(
        f"""  %C = mri.multiply %w : {COILS} as !maps
  %F = mri.fft {{axes = array<i64: 1, 2>, centered}} : !coils
  %G = mri.kernels 1, %m axes {axes} {{{kernels}}} : {MASK} as !coils
  %M = mri.multiply %m : {MASK} as !coils
  %O = mri.multiply %o : {MASK} as !coils
  %Ch = mri.adjoint %C : !maps
  %Fh = mri.adjoint %F : !coils
  %Gh = mri.adjoint %G : !coils
  %a = mri.compose {names} : {kinds}
{END}""",
        f", %w: {COILS}, %m: {MASK}, %o: {MASK}",
    )


@pytest.mark.parametrize("factors", [["Ch", "Fh", "G", "C"], ["Ch", "Gh", "F", "C"]])
def test_grappa_goes_into_the_coil_maps_from_either_end(factors):
    out = grappa(factors)
    assert out.count("mri.merged") == 1
    assert "mri.merged" not in grappa(factors, kernels="")  # zeros at the edges
    assert "mri.merged" not in grappa(factors, axes=1)


def test_only_kernels_that_take_slices_apart_pass_their_own_mask():
    behind = "wrap, slices"
    assert "mri.merged" in grappa(["Ch", "Fh", "M", "G", "C"], behind)
    assert "mri.merged" in grappa(["Ch", "Gh", "M", "F", "C"], behind)
    assert "mri.merged" not in grappa(["Ch", "Fh", "O", "G", "C"], behind)
    assert "mri.merged" not in grappa(["Ch", "Fh", "M", "G", "C"])


def short(factors, lattice, along="-1, 1"):
    """``Fh``, ``R`` and ``F``: a pattern and the transform around it."""
    types = ", ".join(["!image"] * len(factors))
    return simplified(
        f"""  %F = mri.fft {{axes = array<i64: 0, 1>, centered}} : !image
  %R = mri.regular %m along {along} {{{lattice}}} : {MASK} as !image
  %Fh = mri.adjoint %F : !image
  %a = mri.compose {", ".join("%" + f for f in factors)} : {types}
{END}""",
        f", %m: {MASK}",
    )


@pytest.mark.parametrize(
    "lattice, folds, transforms",
    [
        ("together", 1, 0),  # an acceleration alone: the unfolding of SENSE
        ("together, lines_vary", 1, 1),  # and partial Fourier along the lines
        ("shifted, lines_vary", 2, 1),  # lines apart by parts of a place
        ("shifted, other_varies, lines_vary", 2, 2),
    ],
)
def test_places_fold_before_the_transform(lattice, folds, transforms):
    out = short(["Fh", "R", "F"], lattice, "0, 1")
    assert out.count("= mri.fold") == folds and "mri.regular" not in out
    assert out.count("= mri.fft") == transforms
    assert out.count("= mri.held") == ("shifted, lines_vary" != lattice)


@pytest.mark.parametrize("factors", [["R", "F"], ["Fh", "R"]])
def test_an_encoding_alone_picks_its_samples(factors):
    out = short(factors, "together, lines_vary")
    assert out.count("= mri.fold") == 2 and '"samples"' in out
    # The axis the pattern says nothing about keeps its centered transform.
    assert out.count("= mri.fft") == 2 and out.count("centered") == 1


def test_a_pattern_without_its_transform_stays():
    assert "mri.regular" in short(["R", "R"], "together")


def together(factors, bands):
    """Slices excited together, ``M``, beside the coil images' transform, and coil
    maps on either side."""
    names = ", ".join(f"%{f}" for f in ["Ch", *factors, "C"])
    kinds = ", ".join(["!coils"] * len(factors))
    return simplified(
        f"""  %C = mri.multiply %w : {COILS} as !maps
  %Ch = mri.adjoint %C : !maps
  %F = mri.fft {{axes = array<i64: 1, 2>, centered}} : !coils
  %M = mri.bands %m along 0 {{{bands}}} : {MASK} as !coils
  %Fh = mri.adjoint %F : !coils
  %Mh = mri.adjoint %M : !coils
  %a = mri.compose {names} : !mri.linop<{COILS} -> {IMAGE}>, {kinds}, !maps
{END}""",
        f", %w: {COILS}, %m: {MASK}",
    )


@pytest.mark.parametrize(
    "bands, folds, transforms, weights",
    [
        ("", 2, 1, 0),  # any phases: lines first, then the slices on each line
        ("moved", 1, 1, 1),  # by whole places, and lines of several weights
        ("moved, even", 1, 0, 0),
    ],
)
def test_slices_excited_together_fold_with_their_lines(
    bands, folds, transforms, weights
):
    out = together(["Fh", "Mh", "M", "F"], bands)
    assert "mri.bands" not in out and "centered" not in out  # the readout cancels
    assert out.count("= mri.fold") == folds
    assert out.count("= mri.fft") == transforms
    assert out.count("= mri.held") == weights


@pytest.mark.parametrize("factors", [["M", "F"], ["Fh", "Mh"]])
def test_the_readout_is_transformed_once_for_slices_together(factors):
    out = together(factors, "moved, even")
    assert out.count("= mri.fold") == 3 and '"samples"' in out
    assert out.count("= mri.fft") == 3 and out.count("centered") == 1


def test_slices_together_need_their_transform_beside_them():
    assert "mri.bands" in together(["F", "M"], "moved")


@pytest.mark.parametrize("states, side", [("normal", 0), ("conormal", 1), ("", 0)])
def test_an_operator_brings_a_normal_of_its_own(states, side):
    """Samples on the grid: a matrix a place in the stead of gather and scatter."""
    order = ["%h, %o", "%o, %h"][side]
    out = simplified(
        f"""  %o = mri.opaque 1 {{{states}}} as !image
  %h = mri.adjoint %o : !image
  %a = mri.compose {order} : !image, !image
{END}"""
    )
    assert ("mri.normal" in out) == bool(states)


@pytest.mark.parametrize(
    "sizes, axes", [("?x1", "0"), ("1x?", "0, 1"), ("?x?", "0, 1"), ("1", "0")]
)
def test_no_transform_along_an_axis_the_pattern_is_alike_along(sizes, axes):
    """The readout of a Cartesian scan; not where the first axis would go, which
    no kernel does."""
    mask = f"tensor<{sizes}xf32>"
    more = sizes == "1"  # one that varies, beside one that does not
    factors = ["%h", "%d", *["%e"] * more, "%f"]
    types = ", ".join(["!image"] * len(factors))
    out = simplified(
        f"""  %f = mri.fft {{axes = array<i64: 0, 1>, centered}} : !image
  %d = mri.multiply %m : {mask} as !image
  %e = mri.multiply %v : {MASK.replace("?x?", "?x1")} as !image
  %h = mri.adjoint %f : !image
  %a = mri.compose {', '.join(factors)} : {types}
{END}""",
        f", %m: {mask}, %v: {MASK.replace('?x?', '?x1')}",
    )
    assert f"axes = array<i64: {axes}>" in out and out.count("= mri.fft") == 1


VOLUME = "tensor<?x?x?xcomplex<f32>>"


def volume(weights, *, axes="1, 2, 3", fill=None, between="%d", matrix=False):
    """The normal of a volume with a pattern of the given sizes, as MLIR has it
    when it is asked for planes.  ``matrix``: its first axis is that of coefficients,
    with a matrix across them."""
    factors = ["%ch", "%fh", *between.split(", "), "%f", "%c"]
    if fill is not None:
        factors = ["%ch", "%zh", *factors[1:-1], "%z", "%c"]
    types = ", ".join(["!back", *["!coils"] * (len(factors) - 2), "!maps"])
    pattern = "mix %m {axis = 1, packed = true}" if matrix else "multiply %m"
    text = f"""
!image = !mri.linop<{VOLUME} -> {VOLUME}>
!maps = !mri.linop<{VOLUME} -> tensor<?x?x?x?xcomplex<f32>>>
!back = !mri.linop<tensor<?x?x?x?xcomplex<f32>> -> {VOLUME}>
!coils = !mri.linop<tensor<?x?x?x?xcomplex<f32>> -> tensor<?x?x?x?xcomplex<f32>>>
func.func @f(%x: {VOLUME}, %w: tensor<?x?x?x?xcomplex<f32>>,
    %m: tensor<{weights}xf32>) -> {VOLUME} {{
  %c = mri.multiply %w : tensor<?x?x?x?xcomplex<f32>> as !maps
  %z = mri.opaque 1 {{along = array<i64: {fill or 1}>}} as !coils
  %f = mri.fft {{axes = array<i64: {axes}>, centered}} : !coils
  %d = mri.{pattern} : tensor<{weights}xf32> as !coils
  %ch = mri.adjoint %c : !maps
  %zh = mri.adjoint %z : !coils
  %fh = mri.adjoint %f : !coils
  %a = mri.compose {", ".join(factors)} : {types}
  %y = mri.apply %a, %x : !image, {VOLUME}
  return %y : {VOLUME}
}}
"""
    how = "--mri-simplify-products=planes=true"
    done = subprocess.run(
        [str(OPT), how, "-"], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return next((s for s in done.stdout.splitlines() if "mri.flat" in s), None)


@pytest.mark.parametrize(
    "weights, more, axis",
    [
        ("1x?x1", {}, "2 {also = array<i64: 0>}"),  # one phase encode undersampled
        ("?x1x1", {}, "2 {also = array<i64: 1>}"),
        ("1x1x?", {}, "1 {also = array<i64: 0>}"),
        ("1x?x1", {"fill": "3"}, "0 :"),  # filled along the readout
        ("?x?x1", {}, 2),  # the readout
        ("?x?", {}, "0 :"),  # an axis the pattern does not have
        ("1x1x?", {}, 1),
        ("?x?x?", {}, None),
        ("?x?x1", {"axes": "2, 3"}, 2),  # flat images, alike along their readout
        ("?x1x?", {"axes": "2, 3"}, None),
        ("?x?x1", {"axes": "2, 3", "matrix": True}, 2),  # of a slice's coefficients
        ("?x?x?", {"axes": "2, 3", "matrix": True}, None),
        ("?x?x1", {"matrix": True}, None),
        ("1x?x?", {"axes": "2, 3"}, 0),
        ("1x?x1", {"fill": "3"}, 0),  # no longer than the grid along the readout
        ("?x?x1", {"fill": "3"}, None),
        ("?x?x1", {"between": "%d, %d"}, 2),
        ("?x?x1", {"between": "%d, %f"}, None),
    ],
)
def test_a_volume_is_planes_where_its_pattern_is_alike(weights, more, axis):
    out = volume(weights, **more)
    assert (out is None) if axis is None else f"along {axis}" in out


FRAMES = "tensor<?x?x?x?xcomplex<f32>>"


def frames(weights, *, axes="2, 3, 4", maps="?x1x?x?x?", matrix=None):
    """The normal of an image (frames, z, y, x), or (coefficients, frames, y, x)
    with a ``matrix`` across the first axis, asked for its items."""
    between = "multiply %m"
    if matrix is not None:
        between = f"mix %m {{axis = {matrix}, packed = true}}"
    text = f"""
!image = !mri.linop<{FRAMES} -> {FRAMES}>
!maps = !mri.linop<{FRAMES} -> tensor<?x?x?x?x?xcomplex<f32>>>
!back = !mri.linop<tensor<?x?x?x?x?xcomplex<f32>> -> {FRAMES}>
!coils = !mri.linop<tensor<?x?x?x?x?xcomplex<f32>> -> tensor<?x?x?x?x?xcomplex<f32>>>
func.func @f(%x: {FRAMES}, %w: tensor<{maps}xcomplex<f32>>,
    %m: tensor<{weights}xf32>) -> {FRAMES} {{
  %c = mri.multiply %w : tensor<{maps}xcomplex<f32>> as !maps
  %f = mri.fft {{axes = array<i64: {axes}>, centered}} : !coils
  %d = mri.{between} : tensor<{weights}xf32> as !coils
  %ch = mri.adjoint %c : !maps
  %fh = mri.adjoint %f : !coils
  %a = mri.compose %ch, %fh, %d, %f, %c : !back, !coils, !coils, !coils, !maps
  %y = mri.apply %a, %x : !image, {FRAMES}
  return %y : {FRAMES}
}}
"""
    how = "--mri-simplify-products=items=true"
    done = subprocess.run(
        [str(OPT), how, "-"], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return next((s for s in done.stdout.splitlines() if "mri.items" in s), None)


@pytest.mark.parametrize(
    "weights, more, axis",
    [
        ("?x?x?x?", {}, 0),  # a pattern for every frame
        ("?x?x?", {}, 0),  # one for all
        ("?x?x?x?", {"maps": "?x?x?x?x?"}, None),  # and maps for every frame
        ("?x?x?x?", {"axes": "1, 2, 3, 4"}, None),  # a transform along time
        ("?x?x?x?", {"axes": "3, 4"}, 0),
        ("?x?x?x?", {"axes": "3, 4", "matrix": 1, "maps": "?x1x1x?x?"}, 1),
        ("?x?x?x?", {"matrix": 1}, None),
        ("?x?x?", {"axes": "3, 4", "matrix": 2, "maps": "?x1x1x?x?"}, None),
    ],
)
def test_frames_that_are_never_joined_are_items(weights, more, axis):
    out = frames(weights, **more)
    assert (out is None) if axis is None else f"along {axis}" in out
