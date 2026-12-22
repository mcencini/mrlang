"""Emit the MLIR for the spike operator ``Diagonal(a) @ Diagonal(b)``.

Stands in for the future frontend: each diagonal becomes its own
``linalg.generic`` (the graph as written); fusing them is left to MLIR.
Complex products are spelled out on real and imaginary parts so the lowering
does not go through C99 NaN-recovery code.
"""

import sys

T = "tensor<?xcomplex<f32>>"
M = "memref<?xcomplex<f32>>"


def mul(name: str, lhs: str, rhs: str, conj_lhs: bool) -> str:
    """Payload computing ``name = (conj?)(lhs) * rhs``."""
    sign = "arith.negf %{n}_li0 : f32" if conj_lhs else None
    lines = [
        f"%{name}_lr = complex.re %{lhs} : complex<f32>",
        f"%{name}_li{'0' if conj_lhs else ''} = complex.im %{lhs} : complex<f32>",
    ]
    if conj_lhs:
        lines.append(f"%{name}_li = " + sign.format(n=name))
    lines += [
        f"%{name}_rr = complex.re %{rhs} : complex<f32>",
        f"%{name}_ri = complex.im %{rhs} : complex<f32>",
        f"%{name}_a = arith.mulf %{name}_lr, %{name}_rr : f32",
        f"%{name}_b = arith.mulf %{name}_li, %{name}_ri : f32",
        f"%{name}_c = arith.mulf %{name}_lr, %{name}_ri : f32",
        f"%{name}_d = arith.mulf %{name}_li, %{name}_rr : f32",
        f"%{name}_re = arith.subf %{name}_a, %{name}_b : f32",
        f"%{name}_im = arith.addf %{name}_c, %{name}_d : f32",
        f"%{name} = complex.create %{name}_re, %{name}_im : complex<f32>",
    ]
    return "\n      ".join(lines)


def generic(result: str, data: str, weight: str, conj: bool) -> str:
    return f"""  %{result} = linalg.generic
      {{indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}}
      ins(%{data}, %{weight} : {T}, {T}) outs(%empty : {T}) {{
    ^bb0(%v: complex<f32>, %w: complex<f32>, %o: complex<f32>):
      {mul("p", "w", "v", conj)}
      linalg.yield %p : complex<f32>
  }} -> {T}"""


def function(name: str, first: str, second: str, conj: bool) -> str:
    return f"""func.func @{name}(%in_m: {M}, %a_m: {M}, %b_m: {M}, %out_m: {M}) {{
  %in = bufferization.to_tensor %in_m restrict : {M}
  %a = bufferization.to_tensor %a_m restrict : {M}
  %b = bufferization.to_tensor %b_m restrict : {M}
  %c0 = arith.constant 0 : index
  %n = tensor.dim %in, %c0 : {T}
  %empty = tensor.empty(%n) : {T}
{generic("t", "in", first, conj)}
{generic("r", "t", second, conj)}
  bufferization.materialize_in_destination %r in restrict writable %out_m : ({T}, {M}) -> ()
  return
}}"""


def module() -> str:
    return "\n\n".join(
        [
            "#map = affine_map<(i) -> (i)>",
            # y = a * (b * x)
            function("mrlang_diag_chain_apply", "b", "a", conj=False),
            # x = conj(b) * (conj(a) * y)
            function("mrlang_diag_chain_adjoint", "a", "b", conj=True),
        ]
    ) + "\n"


if __name__ == "__main__":
    sys.stdout.write(module())
