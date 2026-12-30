import MriVerification.StencilClamp

open MriVerification.StencilClamp

/-- Each row gives the extent, queried coordinate and original signed offset.
The output is the forward index and the half-open adjoint range. -/
def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let [some n, some i, some delta] := (line.trim.splitOn " ").map String.toInt?
      | throw (IO.userError "expected three integers")
    let (a, b) := bounds (2^64) n i delta
    IO.println s!"{forward (2^64) n i delta} {a} {b}"
