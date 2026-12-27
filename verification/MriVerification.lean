import MriVerification.StridedMaps

-- Review trusted axioms explicitly in CI. The guarded commands also reject
-- a changed assumption set (e.g. sorryAx); do not just grep for "sorry".
/-- info: 'MriVerification.forward_fusion' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.forward_fusion

/-- info: 'MriVerification.backward_fusion' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.backward_fusion

/-- info: 'MriVerification.fused_pairing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.fused_pairing

/-- info: 'MriVerification.MapLayout.address' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MapLayout.address

/-- info: 'MriVerification.strided_fusion' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.strided_fusion

#print axioms MriVerification.forward_fusion
#print axioms MriVerification.backward_fusion
#print axioms MriVerification.fused_pairing
#print axioms MriVerification.MapLayout.address
#print axioms MriVerification.strided_fusion
