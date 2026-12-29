import MriVerification.Calibration
import MriVerification.StridedMaps
import MriVerification.SubspaceGram
import MriVerification.PlaceLanes
import MriVerification.ProductRules
import MriVerification.ShortTransforms
import MriVerification.Convolutions
import MriVerification.Uncertainty
import MriVerification.Sensitivities
import MriVerification.FixedPointError
import MriVerification.Passes
import MriVerification.LocalEdges
import MriVerification.SolverLastUse
import MriVerification.ScratchBounds
import MriVerification.DictionaryRerank
import MriVerification.LocalityMasks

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

/-- info: 'MriVerification.weighted_normal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.weighted_normal

/-- info: 'MriVerification.gram_hermitian' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.gram_hermitian

/-- info: 'MriVerification.unpack_gram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.unpack_gram

/-- info: 'MriVerification.gram_paired_rewrite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.gram_paired_rewrite

/-- info: 'MriVerification.gram_once_rewrite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.gram_once_rewrite

/-- info: 'MriVerification.upper_offset_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.upper_offset_bound

/-- info: 'MriVerification.upper_offset_injective' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.upper_offset_injective

#print axioms MriVerification.weighted_normal
#print axioms MriVerification.gram_hermitian
#print axioms MriVerification.unpack_gram
#print axioms MriVerification.gram_paired_rewrite
#print axioms MriVerification.gram_once_rewrite
#print axioms MriVerification.upper_offset_bound
#print axioms MriVerification.upper_offset_injective
