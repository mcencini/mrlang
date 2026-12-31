import MriVerification.StencilShift

open MriVerification.StencilClamp
open MriVerification.StencilShift

/-- Encode a masked-out read as -1, outside the range of valid coordinates. -/
def masked (n i delta : Int) : Int :=
  let (j, valid) := zeroIndex (2^64) n i delta
  if valid then j else -1

/-- For each extent, coordinate and displacement return forward and
transpose reads in boundary enum order. Clamp uses a half-open interval. -/
def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let [some n, some i, some delta] := (line.trim.splitOn " ").map String.toInt?
      | throw (IO.userError "expected three integers")
    let (a, b) := bounds (2^64) n i delta
    let z := s!"{masked n i delta} {masked n i (-delta)}"
    let p := s!"{periodic n i delta} {periodic n i (-delta)}"
    IO.println s!"{z} {p} {forward (2^64) n i delta} {a} {b}"
