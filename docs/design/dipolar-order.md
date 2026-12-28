# A semisolid pool with dipolar order

Protons bound to macromolecules and membranes have no signal of their own, but
exchange magnetization with water. A pulse far off resonance does two things to them.
It saturates their longitudinal magnetization (Zeeman order), which is ordinary
magnetization transfer, and it turns part of it into dipolar order, which couples back
into the magnetization while the pulse is on and decays in between with a time of its
own, T1D. A pulse at the offsets +f and -f at once makes no dipolar order. The difference
between the two is inhomogeneous magnetization transfer (ihMT). It is seen mostly
where T1D is long, as in myelin.

```python
shape = mr.PulseShape(envelope, dwell_s)
one_side = shape.off_resonance(7e3)
both_sides = shape.off_resonance((-7e3, 7e3), 0.5)   # half the power at each

train = mr.Train()
train.pulse(flip, 0.0, one_side).wait(1e-3).pulse(excitation, 0.0, hann).sample()
M = mr.EPGSequence(train).operator(
    shape, "T1", "bound_fraction", "bound_T1D", known=..., basis=basis)
```

Naming `bound_T1D` (ms) gives the semisolid pool dipolar order. Without it nothing
changes and nothing is spent.

## What is computed

The theory is Provotorov's, as in Varma et al. (J Magn Reson 260, 2015) and Malik et al.
(Magn Reson Med 84, 2020). With the dipolar order measured in units of the local field,
`w = 1 / (sqrt(15) T2)` for a super-Lorentzian line, a band of a pulse at the distance
`f` from the pool's resonance acts on the two orders by

    d/dt (Z, D) = -W [[1, -a], [-a, a^2]] (Z, D),     a = 2 pi f / w,

where `W = pi w1^2 G(f)` is the rate of saturation that a pool without dipolar order has,
`G` being the lineshape. Bands add up. In those units the matrix is symmetric, and for
two bands at +f and -f its other diagonal cancels.

- **A pulse** is the exponential of a symmetric 2 x 2 matrix. The entries of the matrix
  per unit of deposited power are worked out once per voxel and pulse shape, with their
  derivatives by B0. The kernel multiplies them by the voxel's own power, `(flip B1)^2`,
  and takes the exponential by the closed form that also relaxes two pools
  (`runtime/pools.h`), which has no singular point.
- **An interval** multiplies the dipolar order by `exp(-t / T1D)`. This is one more number
  per interval beside the pools' operators.
- **Every order of dephasing** has its own dipolar order, as it has its own `Z`.

So dipolar order is one more real number per order, set and derivative, not one more
pool: a pool would make each interval's matrix larger, and it exchanges with none.

Derivatives come from the same formulas: forwards on numbers that carry their
derivatives, and on the way back by the compiler's tape. The adjoint written by
hand (`runtime/epg_adjoint.h`) knows no dipolar order, so gradients by such tissue always
take the compiler's.

## Pulses in several bands

`off_resonance` takes one offset or several, with their powers relative to the
envelope's. The rotation of the free water is that of the whole waveform: bands far from
it barely turn it, and one at zero excites as the envelope does alone. So
`shape.off_resonance((0, -8e3, 8e3), (1, 2, 2))` excites and saturates at once. The
envelope has to be sampled finely enough for the offsets.

Pulses that saturate have large flip angles by their envelope. The table of rotations
now reaches 1.5 times the largest flip that a shape is played with, up to four full
turns; it used to end at one, where a voxel with a B1 above one was held.

## Limits

- One `bound_T2` for all voxels, as before: it sizes the lineshape's table.
- At most one more pool beside the free water and the semisolid one.
- B0 does not act during a pulse on the free water, as for every shaped pulse here.

## Checks

`src/tests/test_dipolar.py`:

- Signals against a simulation in double precision of 96 magnetizations one by one, with
  matrix exponentials for everything and the lineshape integrated afresh: equal within
  1e-5, for pulses on one side, on both, on one after the other and beside an
  excitation, with a second exchanging pool and without.
- Derivatives by every property against differences of that simulation, within 2e-3.
- Gradients by the flip angles and the tissue, also of derivatives, against differences.
- A fingerprint of 240 excitations with blocks of no saturation, one side, both and the
  other side. T1, fraction and T1D of white and grey matter are fitted at once to an
  eighth of the lines of every image (6 coils, 6 coefficients, noise): the mean T1 and
  fraction come back within 1 %, T1D within 3 %.

`compiler/test/test_epg.py` compares the card's form with the processor's, both ways.

## Cost

`src/tests/bench_pools.py`, 500 excitations, 64 x 64 voxels, 10 orders, projected on 5
coefficients, 4 threads of a processor with AVX-512, in ms:

| | signal | with derivatives by T1, T2 |
| --- | --- | --- |
| semisolid pool | 7.8 | 26.1 |
| and dipolar order | 10.2 | 29.6 |
| semisolid and second pool | 16.7 | 62.9 |
| and dipolar order | 18.7 | 65.2 |

At 1,048,576 voxels, with the memory a run adds at its peak, results included:

| | signal | with derivatives by T1, T2 |
| --- | --- | --- |
| semisolid pool | 1.83 s, 57 MiB | 6.1 s, 262 to 298 MiB |
| and dipolar order | 2.29 s, 98 MiB | 6.8 s, 309 MiB |

The 40 MiB more are the nine numbers per voxel and pulse shape that the pulses' matrices
are made from (one without dipolar order), and T1D itself.

An A40, the same at 256 x 256 voxels, with the peak memory:

| | signal | with derivatives by T1, T2 |
| --- | --- | --- |
| semisolid pool | 22.3 ms, 18 MiB | 39.8 ms, 24 MiB |
| and dipolar order | 26.5 ms, 21 MiB | 46.0 ms, 27 MiB |
| semisolid and second pool | 33.9 ms, 19 MiB | 77.0 ms, 28 MiB |
| and dipolar order | 39.7 ms, 21 MiB | 87.9 ms, 31 MiB |

The kernels assemble without a call or a stack frame for one
pool and dipolar order (88 registers for the signal, 172 with two derivatives).
