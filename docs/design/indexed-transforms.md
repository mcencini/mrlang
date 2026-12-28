# Indexed Cartesian transforms

A sampling table may index a strict prefix of the spatial axes and leave
the remaining axes intact. Any transform on an intact axis commutes with
that gather. The adjoint follows by reversing the two operations; scatter
adds repeated entries, and a padded entry contributes nothing.

For a centered unitary transform of length n, write s = floor(n/2).
Its row k is the uncentered row k' = (k - s) mod n, multiplied by
exp(2 pi i s k'/n). The phase is a sample weight, not an image-sized array.
This identity holds for even and odd lengths. If the sampling prefix
leaves additional phase axes intact, enumerate them in row-major order.

The first implementation recognizes a single image multiplied by full
complex coil maps (including narrow complex pairs), an ordinary spatial
FFT and a basis-free sampled prefix, in either direction. A 2-D image is
a 3-D image with a singleton partition axis. It reuses the acquired-line
phase kernel in compiler/lib/Dialect/MRI/EmitLines.cpp and
runtime/cuda/lines/lined.cuh and acquired.cu, followed by a readout FFT on
the sample bank. No coil image or complete coil k-space is materialized
between the passes. It is not a single launch: the readout transform is
still separate. Normal operators retain their existing rewrites.

The native admission in runtime/common/indexed_lines.h compares the extra
working-set estimate with one complete coil grid and the available
budget. It counts acquired readout banks, phase tables, the partition
matrix, and the card's coil batch or the processor's readout tiles.
This is a deliberately conservative byte model, not measured peak memory.
On a card `pays`, in the same file, also compares the time of the passes with
the planner's machine model (runtime/common/card.h): 3-D volumes with few lines
gain, small flat images keep the library's transform. The pre-existing regular lattice choices
take precedence, and unsupported or nonresident maps, point samples,
temporal bases and all other forms retain the old schedule. Remaining
indexed cuts need a general indexed-pass implementation. Compact k-space
map descriptors retain their existing slab route; the dense-map ABI must
not trigger their map-bank materialization. Do not infer
a performance improvement until identical-head host/card tests and
A40 time/peak-memory pairs confirm it.

The acquired-line CUDA transform additionally requires a supported even
length along y (`runtime/cuda/lines/transform.h::length_of`). Odd y
lengths retain their original GPU schedule; the CPU phase transform and
other axes still support odd lengths. The host card simulation checks
both successful even mixed-radix lengths and explicit rejection of odd y.
