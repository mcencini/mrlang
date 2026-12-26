# MRArbGrad

Luo R, Huang H, Miao Q, Xu J, Hu P, Qi H. "Real-Time Gradient Waveform Design
for Arbitrary k-Space Trajectories." IEEE Transactions on Biomedical
Engineering, 2026. MIT, Copyright 2026 Rui Luo; the text is in `LICENSE`.

No file of it is compiled here. `runtime/design/path.h` and
`runtime/design/sweep.h` are adapted from it, at commit e5b5b6d of
<https://github.com/mcencini/MRArbGrad>, a fork of
<https://github.com/RyanShanghaitech/MRArbGrad>:

| Here | From |
| --- | --- |
| `Spline` in `path.h` | `utility/SplineIntp.h`, `utility/Intp.h` |
| `Path` in `path.h` | `Spline_TrajFunc` in `mag/Mag.h` |
| `ramp_front`, `ramp_back` in `path.h` | `mag/Mag.cpp` |
| the backward and forward sweep in `sweep.h` | `Mag::solve` in `mag/Mag.cpp`, through pypulseqpp |
