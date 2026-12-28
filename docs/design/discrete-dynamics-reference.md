# Discrete dynamics and event-time semantics (#291)

Reference groundwork for #291/#173, read against main
`c0448d44ea57f4e493e6bdd811c87a8af1bfcb83`. This is not a public API, a new
integrator, a change to the physical models or a general solver implementation.
Development of those waits for stable #151. All existing user-selected
physical and numerical methods, precision, steps and tolerances remain binding.

## Existing specialized contracts

- [Train](../../src/mrlang/_epg.py) records events in order. `wait(seconds)`
  rejects negative time, `sample(phase)` records demodulated signal and
  `pulse` applies a rotation of zero duration unless a shaped pulse is played
  in user-requested `parts`, when the corresponding half-waits are inserted
  around each part. `array_pulse` takes user-prescribed waveforms, dwell and
  gradients. These are instructions for a physical/discrete program, not
  requests to choose a generic numerical integrator. The event tables fold
  waits/gradients/sampling only under the assumptions documented in that
  module. `mri.epg` and [LowerEPG.cpp](../../compiler/lib/Dialect/MRI/LowerEPG.cpp)
  express this prescribed traversal and tissue derivatives, with CPU
  voxel-vector lanes, GPU voxel/order layouts and an existing real subspace.
- The [sampled pulse frontend](../../src/mrlang/_pulse.py) exposes
  `spinors` and `play_pulse`, with drive in tesla, `dt` in seconds,
  relaxation times in milliseconds and off-resonance in Hz. It converts the
  drive/gradient into integrated angle and resolves the dwell dependence of
  the offset. The forward primitive `runtime/pulse.h::forward` rotates
  about the field once per sample; when relaxation is requested its precise
  discrete composition is half relaxation, that rotation, half relaxation.
  The Python frontend explicitly rejects a variable dwell with relaxation
  and computes the two constant half-step decay coefficients. A future
  general variable-dwell or unsplit integration method would be a different
  algorithm, not automatically interchangeable with this existing one.
  `runtime/pulse.h::backward` stores segment-entry checkpoints and reverses
  the two relaxations and rotation, yielding cotangents by input fields,
  starting state and the discrete coefficients; Python propagates through
  the coefficient and unit-conversion formulas.
- [Gradient links](../../src/mrlang/_links.py) preserve which input tensor
  numbers contributed to row or sample-table entries, and sum weighted
  cotangents back to those numbers (timing, flip, phase, efficiency and
  moment, and sample delay/turn/sway). The [EPG adjoint frontend](../../src/mrlang/_adjoint.py)
  and [model-kernels design](model-kernels.md) describe checkpoint/replay and
  the compiler's tape for sequence and tissue derivatives. This is a useful
  starting point for generic event/sample differentiation, not an already
  implemented interface for arbitrary event roots or adaptive decisions.
- [The solver design](solvers.md) already distinguishes implicit
  converged-solution gradients from derivatives of steps as written. For
  models, [steady state](../../src/mrlang/_settling.py) likewise has
  specific solved/extrapolated initialization and derivative semantics.
  Discrete evolution, continuous sensitivity, implicit solve sensitivity and
  converged fixed-point sensitivity are different contracts; do not switch
  among them implicitly. The ordered affine scan work (#256)
  is complementary when applicable, but a general nonlinear RHS need not
  admit a finite affine propagator.

## The selected discrete program

The compiler should distinguish a supplied discrete map from a differential
equation that still needs a specified integration scheme. A representation
should carry state layout and units, initial conditions, parameter and input
dependencies, boundary conditions for spatial states, ordered event/reset
and control boundaries, observation maps and timing (including before/after
an event at the same time), and a requested method and derivative contract.
No step is allowed to straddle a required discontinuity or extend beyond a
specified integration window. An observation strictly inside a step must
either be a declared step boundary or evaluated by the **chosen**
interpolation/dense-output rule; moving an observation to a convenient node
can change the problem. A recorded observation is not automatically a state
update.

For a fixed step schedule, an explicit chosen method defines a finite map.
For example (all variables may depend on model parameters):

    Euler:    k1 = f(x,t,p,u), x_next = x + h*k1
    Midpoint: k1 = f(x,t,p,u), z = x + h*k1/2
              k2 = f(z,t+h/2,p,u), x_next = x + h*k2

Differentiating the first gives

    dk1 = f_x dx + f_t dt + f_p dp + f_u du
    dx_next = dx + dh*k1 + h*dk1

and the second gives

    dz = dx + (dh*k1 + h*dk1)/2
    dk2 = f_x(z) dz + f_t(z) (dt+dh/2) + f_p(z) dp + f_u(z) du
    dx_next = dx + dh*k2 + h*dk2.

The transposed discrete stage updates, in reverse order, give the VJP
including cotangents of h, t, p and u. These expressions are for smooth
f within the chosen step, not a continuous adjoint or a convergence proof.
For a smooth reset `x_plus = R(x_minus,t,p)`, differentiate
`dx_plus = R_x dx_minus + R_t dt + R_p dp`, and transpose in reverse.
For an observation `s = O(x,t,p)`, add its own derivative or VJP at the
declared pre/post state; do not feedback the observed value unless that
is a separate prescribed event. A real-inner-product convention for complex
states and outputs should match the existing operator semantics.

### Event-time derivatives are a policy, not hidden indexing

A differentiable prescribed event time can be part of the numeric program.
The test below uses fixed **numbers** of steps in [0,tau] and [tau,1]; the
step lengths are tau/n_left and (1-tau)/n_right. Start times, stage times,
step sizes and observation times relative to the segment boundaries all
depend on tau. Their derivatives must reach the output; freezing the
schedule's lengths silently changes the requested derivative. The right
control applies only after the event. For this reference tau is strictly
interior, the topology (step counts, side, reset and sample identity) is
unchanged over a neighborhood, and each map is smooth there. This is
different from changing a fixed **absolute** timestep schedule or shifting
an absolute sample across a discontinuity.

At event coincidence an explicit pre/post observation convention specifies
the value, but may not make event-time derivatives exist. For example, a
state initially zero, constant between events with a prescribed +1 jump at
tau, sampled at t=0.5 after the event if tied, has output 1 for tau <= 0.5
and 0 for tau > 0.5. At tau=0.5 there is no derivative. In a discrete
program a change of active event topology or number of steps may also be
nonsmooth. A general state-triggered event/root is not just a prescribed
time: its location and dependence on trajectory require an additional
explicit rule, including behavior at grazing/simultaneous events. This
reference does not derive or validate such a rule.

For adaptive stepping, the choice of method, error norm/per-state scaling,
absolute/relative tolerances, step-rejection and final/event alignment,
acceptance/status and any implicit solve contract must be specified. A
derivative conditional on a fixed accepted mesh differs from one of the
actual mesh-selection algorithm; differentiability can fail at branch
boundaries. Expose which semantics was chosen, report unsupported or
nondifferentiable cases and never present a frozen-mesh or continuous
sensitivity as the exact derivative of the finite adaptive program.

### Optimization boundaries

Preserve the user's method selection, step/mesh policy, stages, order,
event alignment, discrete/continuous/custom derivative policy and declared
physical approximation. An explicit user lock must prevent automatic
method/precision/tolerance/splitting/step-count replacement. Only documented
and opted-in delegation permits algorithm selection; diagnostics should
report actual method, step counts, accepted/rejected steps if applicable,
status, memory and derivative/checkpoint policy. An unsupported requested
combination needs a transparent fallback to the user's method or an error,
never substitution of a different method.

Eligible current specialized maps should remain available. Generic
optimizations can include fusing stages without changing them, reuse of
known inputs, sparse/structured state layout, permitted affine compositions
and exact replay of the selected discrete schedule. Checkpointing must
preserve the controls, event times, stages and accepted-step decisions needed
by the chosen VJP. Memory/cost depends on state dimension, stage counts,
mesh, required observations, checkpoints, derivative directions, scratch
and communication, not only the number of voxels. Independent batches may
be scheduled to balance their adaptive work without changing individual
decisions. Spatially coupled ODE discretizations need the local-operator
planner and halo/boundary dependencies; they must not be interpreted as
independent voxels. The numerical stability/accuracy of a method is not
guaranteed by an algebraic identity or by checkpoint equivalence.

## Executable reference and evidence

    python compiler/test/test_discrete_dynamics_reference.py
    MRLANG_DYNAMICS_SEED=12028 python compiler/test/test_discrete_dynamics_reference.py

The toy has a two-entry, nonlinear, time-dependent RHS, distinct controls
before and after an interior time, nonlinear reset, separately recorded
pre/post event observations, and a parameter-dependent fixed-count segment
schedule. Its state-only FP64 Euler or explicit-midpoint evaluation is
differentiated by independently written analytic stage tangent and reverse
rules. For all eight scalar inputs (initial state, kinetic/coupling
coefficients, both controls, event time and reset gain), the checks compare
every sample directional derivative with a central difference of the
value-only program; arbitrary sample cotangents compare the reverse rule
to JVP contraction and independent differences. Two seeds each passed
7,472 scalar derivative comparisons for 64 toy cases and both chosen
methods, with worst sample JVP absolute errors 8.33e-11 and 6.78e-11.
A manufactured scalar relaxation component also checks first/second-order
refinement behavior of the methods and their finite-program sensitivities.

Counterexamples show that a coarse Euler step and the exact continuous
solution have different values and gradients; the two chosen methods differ
on the nonlinear problem; moving an additive event across an update
changes the result; a fixed absolute observation on a jump boundary has
no event-time derivative; and invalid/undeclared methods and event windows
are rejected. These are illustrations of discrete contracts, not proof of
arbitrary integrator stability.

A separate native probe compiles the unchanged
[runtime/pulse.h](../../runtime/pulse.h) with its actual number headers under
UBSan, using double scalar storage and calling its `forward` and
`backward` directly. It varies prescribed rotations, offset, starting
state, zero through 65 samples (including 31/32/33 around checkpoint
boundaries), and either constant half-relaxation factors or variable dwell
without relaxation. Independent FP64 Rodrigues rotations with the same
split provide the reference values; central parameter displacements of that
value-only reference check the dot product of all returned gradient entries
with a seeded direction. The probe additionally verifies a case where
moving the first half-relaxation after the rotation changes results. Two
seeds each passed 64 native cases / 256 value-gradient comparisons, with
worst absolute errors 4.25e-10 and 6.71e-10. These are fixture-specific
new thresholds, not changes to production tolerances.

This checks the existing sampled-pulse primitive, not a generic production
dynamical-system IR or integrator. It bypasses Python unit conversion and
autograd, transmit/gradient-map layouts, GPU, and compiled EPG sequence
table paths. No adaptive integrator, implicit or stiff solver, spatial
coupling, full mixed gradients, or state-triggered event derivative was
implemented or tested. No timing, memory peaks or hardware performance
were measured. Those remain #291 milestones, including validated
discretization and error/stiffness studies against trusted references,
independent and spatially coupled applications, and matched-accuracy
CPU/A40/Ada tests under tight/unrestricted memory before closure.
