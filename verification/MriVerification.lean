import MriVerification.AliasFold
import MriVerification.Calibration
import MriVerification.StridedMaps
import MriVerification.SubspaceGram
import MriVerification.PlaceLanes
import MriVerification.ProductRules
import MriVerification.ShortTransforms
import MriVerification.Convolutions
import MriVerification.SourcePartition
import MriVerification.Uncertainty
import MriVerification.Sensitivities
import MriVerification.FixedPointError
import MriVerification.Passes
import MriVerification.LocalEdges
import MriVerification.PlanOwnership
import MriVerification.CacheRelease
import MriVerification.Incremental
import MriVerification.Propagation
import MriVerification.StreamLifetime
import MriVerification.SolverOrder
import MriVerification.ViewBounds
import MriVerification.ParallelProducts
import MriVerification.LoweredProducts
import MriVerification.TranslatedProducts
import MriVerification.OptimizedProducts
import MriVerification.VectorProducts
import MriVerification.MaskedProducts
import MriVerification.IndirectProducts
import MriVerification.NativeProfileProducts
import MriVerification.ProfileGuardProducts
import MriVerification.ProfileConversion
import MriVerification.ProfileFlowProducts
import MriVerification.ProfileLaunchProducts
import MriVerification.ProfileStoreProducts
import MriVerification.ProfileShares
import MriVerification.ProfileProjectionProducts
import MriVerification.ProfileDerivativeProducts
import MriVerification.ProfileAlias
import MriVerification.ProfileLayout
import MriVerification.ProfileSamples
import MriVerification.PassBindings
import MriVerification.PassScratch
import MriVerification.PassBorrow
import MriVerification.PassSync
import MriVerification.PassIndirect
import MriVerification.PassBlocks
import MriVerification.PassAtomic
import MriVerification.PassOrdering
import MriVerification.PassFallback
import MriVerification.BFloatPairs
import MriVerification.ConcurrentAccess
import MriVerification.SolverLastUse
import MriVerification.SolverOverlay
import MriVerification.OverlayCapacity
import MriVerification.SolverPanels
import MriVerification.ScratchBounds
import MriVerification.DictionaryRerank
import MriVerification.LocalityMasks
import MriVerification.StencilClamp
import MriVerification.StencilShift
import MriVerification.StencilProducts
import MriVerification.StencilAccessProducts
import MriVerification.Slabs
import MriVerification.SlabExecution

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

/-- info: 'MriVerification.StencilClamp.step_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.step_safe

/-- info: 'MriVerification.StencilClamp.index_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.index_safe

/-- info: 'MriVerification.StencilClamp.bits_eq_mod' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.bits_eq_mod

/-- info: 'MriVerification.StencilClamp.forward_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.forward_eq

/-- info: 'MriVerification.StencilClamp.bounds_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.bounds_safe

/-- info: 'MriVerification.StencilClamp.preimage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.preimage

/-- info: 'MriVerification.StencilClamp.forward_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.forward_safe

/-- info: 'MriVerification.StencilClamp.transpose' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilClamp.transpose

/-- info: 'MriVerification.StencilShift.clip_reverse' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.clip_reverse

/-- info: 'MriVerification.StencilShift.zero_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.zero_spec

/-- info: 'MriVerification.StencilShift.zero_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.zero_safe

/-- info: 'MriVerification.StencilShift.zero_transpose' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.zero_transpose

/-- info: 'MriVerification.StencilShift.periodic_reverse' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.periodic_reverse

/-- info: 'MriVerification.StencilShift.normalize_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.normalize_eq

/-- info: 'MriVerification.StencilShift.periodic_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.periodic_safe

/-- info: 'MriVerification.StencilShift.periodic_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.periodic_eq

/-- info: 'MriVerification.StencilShift.periodic_inverse' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.periodic_inverse

/-- info: 'MriVerification.StencilShift.periodic_transpose' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilShift.periodic_transpose

/-- info: 'MriVerification.StencilEdges.conjugate' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.conjugate

/-- info: 'MriVerification.StencilEdges.multiplicity' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.multiplicity

/-- info: 'MriVerification.StencilEdges.exactSum' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.exactSum

/-- info: 'MriVerification.StencilEdges.zeroLowering' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.zeroLowering

/-- info: 'MriVerification.StencilEdges.periodicLowering' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.periodicLowering

/-- info: 'MriVerification.StencilEdges.clampLowering' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StencilEdges.clampLowering

/-- info: 'MriVerification.AliasFold.covers' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.AliasFold.covers

/-- info: 'MriVerification.AliasFold.unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.AliasFold.unique

/-- info: 'MriVerification.AliasFold.bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.AliasFold.bounded

/-- info: 'MriVerification.AliasFold.projection' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.AliasFold.projection

-- Stored launch weights and post-trial cleanup.
/-- info: 'MriVerification.PlanOwnership.planned' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.planned

/-- info: 'MriVerification.PlanOwnership.retained' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.retained

/-- info: 'MriVerification.PlanOwnership.replay' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.replay

/-- info: 'MriVerification.PlanOwnership.swept' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.swept

/-- info: 'MriVerification.PlanOwnership.winner' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.winner

/-- info: 'MriVerification.PlanOwnership.pinned' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.pinned

/-- info: 'MriVerification.PlanOwnership.collect' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlanOwnership.collect

-- Reference counts, byte spans and ordered concurrent use.

/-- info: 'MriVerification.CacheRelease.kept' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.CacheRelease.kept

/-- info: 'MriVerification.CacheRelease.exact_live' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.CacheRelease.exact_live

/-- info: 'MriVerification.CacheRelease.released' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.CacheRelease.released

/-- info: 'MriVerification.Incremental.one' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.Incremental.one

/-- info: 'MriVerification.Incremental.program' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Incremental.program

/-- info: 'MriVerification.Incremental.geometry' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.Incremental.geometry

/-- info: 'MriVerification.Propagation.live' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Propagation.live

/-- info: 'MriVerification.Propagation.cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Propagation.cover

/-- info: 'MriVerification.Propagation.probes' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Propagation.probes

/-- info: 'MriVerification.StreamLifetime.initialized' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.initialized

/-- info: 'MriVerification.StreamLifetime.overwrite' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.overwrite

/-- info: 'MriVerification.StreamLifetime.lane_safe' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.lane_safe

/-- info: 'MriVerification.StreamLifetime.reclaim_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.reclaim_iff

/-- info: 'MriVerification.StreamLifetime.safe_reuse' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.safe_reuse

/-- info: 'MriVerification.StreamLifetime.missing_release' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.StreamLifetime.missing_release

/-- info: 'MriVerification.ViewBounds.in_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.in_bounds

/-- info: 'MriVerification.ViewBounds.unique_byte' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.unique_byte

/-- info: 'MriVerification.ViewBounds.shared_read' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.shared_read

/-- info: 'MriVerification.ViewBounds.retained_byte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.retained_byte

/-- info: 'MriVerification.ViewBounds.tight' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.tight

/-- info: 'MriVerification.ViewBounds.address_fits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ViewBounds.address_fits

/-- info: 'MriVerification.ConcurrentAccess.exclusive' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ConcurrentAccess.exclusive

/-- info: 'MriVerification.BFloatPairs.decode_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.BFloatPairs.decode_eq

/-- info: 'MriVerification.BFloatPairs.fields' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.BFloatPairs.fields

/-- info: 'MriVerification.BFloatPairs.map_load' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.BFloatPairs.map_load

/-- info: 'MriVerification.PassBindings.covered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBindings.covered

/-- info: 'MriVerification.PassBindings.read_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBindings.read_safe

/-- info: 'MriVerification.PassBindings.write_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBindings.write_safe

/-- info: 'MriVerification.PassBindings.input_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBindings.input_safe

/-- info: 'MriVerification.PassScratch.arena' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassScratch.arena

/-- info: 'MriVerification.PassScratch.bounded' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassScratch.bounded

/-- info: 'MriVerification.PassScratch.workers_separate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassScratch.workers_separate

/-- info: 'MriVerification.PassScratch.live_separate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassScratch.live_separate

/-- info: 'MriVerification.PassScratch.side' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassScratch.side

/-- info: 'MriVerification.PassBorrow.permissions' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBorrow.permissions

/-- info: 'MriVerification.PassBorrow.boundary' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBorrow.boundary

/-- info: 'MriVerification.PassBorrow.byte_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBorrow.byte_bound

/-- info: 'MriVerification.PassSync.shrinks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassSync.shrinks

/-- info: 'MriVerification.PassSync.bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassSync.bounded

/-- info: 'MriVerification.PassSync.terminal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassSync.terminal

/-- info: 'MriVerification.PassSync.reuse' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.PassSync.reuse

/-- info: 'MriVerification.PassSync.exclusive' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassSync.exclusive

/-- info: 'MriVerification.PassIndirect.pinned' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassIndirect.pinned

/-- info: 'MriVerification.PassIndirect.read_only' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassIndirect.read_only

/-- info: 'MriVerification.PassIndirect.selected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassIndirect.selected

/-- info: 'MriVerification.PassIndirect.access_safe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassIndirect.access_safe

/-- info: 'MriVerification.PassBlocks.in_range' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBlocks.in_range

/-- info: 'MriVerification.PassBlocks.fresh' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBlocks.fresh

/-- info: 'MriVerification.PassBlocks.exact_slot' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBlocks.exact_slot

/-- info: 'MriVerification.PassBlocks.membership' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassBlocks.membership

/-- info: 'MriVerification.PassAtomic.predecessor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassAtomic.predecessor

/-- info: 'MriVerification.PassAtomic.generation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassAtomic.generation

/-- info: 'MriVerification.PassAtomic.linearizes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassAtomic.linearizes

/-- info: 'MriVerification.PassAtomic.exact_slot' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassAtomic.exact_slot

/-- info: 'MriVerification.PassOrdering.before_of_link' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.before_of_link

/-- info: 'MriVerification.PassOrdering.initialized' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.initialized

/-- info: 'MriVerification.PassOrdering.published' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.published

/-- info: 'MriVerification.PassOrdering.exact_at_read' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.exact_at_read

/-- info: 'MriVerification.PassOrdering.reuse' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.reuse

/-- info: 'MriVerification.PassOrdering.retired' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassOrdering.retired

/-- info: 'MriVerification.PassFallback.reset' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.reset

/-- info: 'MriVerification.PassFallback.ready' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.ready

/-- info: 'MriVerification.PassFallback.kept' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.kept

/-- info: 'MriVerification.PassFallback.private_slots' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.private_slots

/-- info: 'MriVerification.PassFallback.replaced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.replaced

/-- info: 'MriVerification.PassFallback.drained' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PassFallback.drained

/-- info: 'MriVerification.ParallelAccess.projected' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.ParallelAccess.projected

/-- info: 'MriVerification.ParallelAccess.in_range' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ParallelAccess.in_range

/-- info: 'MriVerification.ParallelAccess.exclusive' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ParallelAccess.exclusive

/-- info: 'MriVerification.ParallelAccess.read_separate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ParallelAccess.read_separate

/-- info: 'MriVerification.ParallelAccess.coverage' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ParallelAccess.coverage

/-- info: 'MriVerification.LoweredAccess.address' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LoweredAccess.address

/-- info: 'MriVerification.LoweredAccess.certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LoweredAccess.certified

/-- info: 'MriVerification.LoweredAccess.translated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LoweredAccess.translated

/-- info: 'MriVerification.LoweredAccess.optimized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LoweredAccess.optimized

/-- info: 'MriVerification.VectorAccess.indices' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.VectorAccess.indices

/-- info: 'MriVerification.VectorAccess.transition' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.VectorAccess.transition

/-- info: 'MriVerification.VectorAccess.coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.VectorAccess.coverage

/-- info: 'MriVerification.VectorAccess.certified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.VectorAccess.certified

/-- info: 'MriVerification.VectorAccess.whole' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.VectorAccess.whole

/-- info: 'MriVerification.MaskedAccess.trip' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.trip

/-- info: 'MriVerification.MaskedAccess.disjoint' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.disjoint

/-- info: 'MriVerification.MaskedAccess.active' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.active

/-- info: 'MriVerification.MaskedAccess.coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.coverage

/-- info: 'MriVerification.MaskedAccess.whole' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.whole

/-- info: 'MriVerification.MaskedAccess.fallback' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.MaskedAccess.fallback

/-- info: 'MriVerification.IndirectAccess.profileIndex' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.IndirectAccess.profileIndex

/-- info: 'MriVerification.IndirectAccess.profileByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.IndirectAccess.profileByte

/-- info: 'MriVerification.IndirectAccess.nativeProfileByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.IndirectAccess.nativeProfileByte

/-- info: 'MriVerification.IndirectAccess.moveBounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.IndirectAccess.moveBounds

/-- info: 'MriVerification.IndirectAccess.scatterExclusive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.IndirectAccess.scatterExclusive

/-- info: 'MriVerification.ProfileConversion.endpoint' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileConversion.endpoint

/-- info: 'MriVerification.ProfileConversion.conversion' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileConversion.conversion

/-- info: 'MriVerification.ProfileConversion.gather' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileConversion.gather

/-- info: 'MriVerification.ProfileFlow.invariant' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileFlow.invariant

/-- info: 'MriVerification.ProfileFlow.readByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileFlow.readByte

/-- info: 'MriVerification.ProfileFlow.gatherByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileFlow.gatherByte

/-- info: 'MriVerification.ProfileLaunch.forwarded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLaunch.forwarded

/-- info: 'MriVerification.ProfileLaunch.sizedWorker' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLaunch.sizedWorker

/-- info: 'MriVerification.ProfileLaunch.worker' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLaunch.worker

/-- info: 'MriVerification.ProfileLaunch.groupBound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLaunch.groupBound

/-- info: 'MriVerification.ProfileLaunch.b1Byte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLaunch.b1Byte

/-- info: 'MriVerification.ProfileStore.empty' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.empty

/-- info: 'MriVerification.ProfileStore.group' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.group

/-- info: 'MriVerification.ProfileStore.maskExact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.maskExact

/-- info: 'MriVerification.ProfileStore.signalByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.signalByte

/-- info: 'MriVerification.ProfileStore.launchedByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.launchedByte

/-- info: 'MriVerification.ProfileStore.coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.coverage

/-- info: 'MriVerification.ProfileStore.exclusive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileStore.exclusive

/-- info: 'MriVerification.ProfileShares.adjacent' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.adjacent

/-- info: 'MriVerification.ProfileShares.partition' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.partition

/-- info: 'MriVerification.ProfileShares.unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.unique

/-- info: 'MriVerification.ProfileShares.countBound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.countBound

/-- info: 'MriVerification.ProfileShares.noWrap' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.noWrap

/-- info: 'MriVerification.ProfileShares.counter' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.counter

/-- info: 'MriVerification.ProfileShares.useful' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.useful

/-- info: 'MriVerification.ProfileShares.covered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.covered

/-- info: 'MriVerification.ProfileShares.inRange' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.inRange

/-- info: 'MriVerification.ProfileShares.exclusive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.exclusive

/-- info: 'MriVerification.ProfileShares.signal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileShares.signal

/-- info: 'MriVerification.ProfileProjection.scratch' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileProjection.scratch

/-- info: 'MriVerification.ProfileProjection.boundaries' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileProjection.boundaries

/-- info: 'MriVerification.ProfileProjection.factor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileProjection.factor

/-- info: 'MriVerification.ProfileProjection.rows' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileProjection.rows

/-- info: 'MriVerification.ProfileProjection.projectedByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileProjection.projectedByte

/-- info: 'MriVerification.ProfileSamples.replay' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileSamples.replay

/-- info: 'MriVerification.ProfileSamples.factor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileSamples.factor

/-- info: 'MriVerification.ProfileSamples.mean' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileSamples.mean

/-- info: 'MriVerification.ProfileSamples.readPair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileSamples.readPair

/-- info: 'MriVerification.ProfileAlias.envelopes' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileAlias.envelopes

/-- info: 'MriVerification.ProfileAlias.pitched' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileAlias.pitched

/-- info: 'MriVerification.ProfileAlias.workers' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileAlias.workers

/-- info: 'MriVerification.ProfileDerivative.unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileDerivative.unique

/-- info: 'MriVerification.ProfileDerivative.readout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileDerivative.readout

/-- info: 'MriVerification.ProfileDerivative.jacobianByte' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileDerivative.jacobianByte

/-- info: 'MriVerification.ProfileDerivative.input' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileDerivative.input

/-- info: 'MriVerification.ProfileGuards.shapeRow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileGuards.shapeRow

/-- info: 'MriVerification.ProfileGuards.gathered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileGuards.gathered

/-- info: 'MriVerification.ProfileGuards.rotation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileGuards.rotation

/-- info: 'MriVerification.ProfileLayout.grow' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLayout.grow

/-- info: 'MriVerification.ProfileLayout.separate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLayout.separate

/-- info: 'MriVerification.ProfileLayout.owner' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLayout.owner

/-- info: 'MriVerification.ProfileLayout.accumulation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLayout.accumulation

/-- info: 'MriVerification.ProfileLayout.physics' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProfileLayout.physics

/-- info: 'MriVerification.SourcePartition.source' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.source

/-- info: 'MriVerification.SourcePartition.planes' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.planes

/-- info: 'MriVerification.SourcePartition.channels' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.channels

/-- info: 'MriVerification.SourcePartition.scale' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.scale

/-- info: 'MriVerification.SourcePartition.blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.blocks

/-- info: 'MriVerification.SourcePartition.factor' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.factor

/-- info: 'MriVerification.SourcePartition.unpack' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.unpack

/-- info: 'MriVerification.SourcePartition.counter_injective' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.counter_injective

/-- info: 'MriVerification.SourcePartition.fits_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.fits_iff

/-- info: 'MriVerification.SourcePartition.scale_bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.scale_bounded

/-- info: 'MriVerification.SourcePartition.grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.grid

/-- info: 'MriVerification.SourcePartition.shared' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.shared

/-- info: 'MriVerification.SourcePartition.nonlinear_laws' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.nonlinear_laws

/-- info: 'MriVerification.SourcePartition.extent' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.extent

/-- info: 'MriVerification.SourcePartition.at_bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.at_bounded

/-- info: 'MriVerification.SourcePartition.view_bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.view_bounded

/-- info: 'MriVerification.SourcePartition.sigma_bounded' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SourcePartition.sigma_bounded

/-- info: 'MriVerification.Slabs.into_slabs' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.into_slabs

/-- info: 'MriVerification.Slabs.sliced_joined' depends on axioms: [Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.sliced_joined

/-- info: 'MriVerification.Slabs.repeated_joined' depends on axioms: [Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.repeated_joined

/-- info: 'MriVerification.Slabs.sliced_summed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.sliced_summed

/-- info: 'MriVerification.Slabs.any_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.any_order

/-- info: 'MriVerification.Slabs.keeps_each' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.Slabs.keeps_each

/-- info: 'MriVerification.Slabs.makes_each' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.Slabs.makes_each

/-- info: 'MriVerification.Slabs.drops_each' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.drops_each

/-- info: 'MriVerification.Slabs.mixes_is_not_restricted' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Slabs.mixes_is_not_restricted

/-- info: 'MriVerification.SlabExecution.advance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.advance

/-- info: 'MriVerification.SlabExecution.coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.coverage

/-- info: 'MriVerification.SlabExecution.Wavefront.lane_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.lane_identity

/-- info: 'MriVerification.SlabExecution.Wavefront.covered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.covered

/-- info: 'MriVerification.SlabExecution.Wavefront.periodic_owner' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.periodic_owner

/-- info: 'MriVerification.SlabExecution.Wavefront.mutual_padding' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.mutual_padding

/-- info: 'MriVerification.SlabExecution.Wavefront.staging_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.staging_bound

/-- info: 'MriVerification.SlabExecution.Wavefront.stable_source' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.stable_source

/-- info: 'MriVerification.SlabExecution.Wavefront.untouched' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.untouched

/-- info: 'MriVerification.SlabExecution.Wavefront.cycle_example' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.SlabExecution.Wavefront.cycle_example

/-- info: 'MriVerification.SolverOrder.initialized' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.SolverOrder.initialized

/-- info: 'MriVerification.SolverOrder.retired' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.SolverOrder.retired

/-- info: 'MriVerification.SolverOrder.missing_return' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOrder.missing_return

/-- info: 'MriVerification.SolverOrder.allocation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOrder.allocation
