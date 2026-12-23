# AutoDiffPulses

T. Luo, D. C. Noll, J. A. Fessler and J.-F. Nielsen, "Joint Design of RF and
Gradient Waveforms via Auto-differentiation for 3D Tailored Excitation in
MRI", IEEE Transactions on Medical Imaging, 2021,
doi:10.1109/TMI.2021.3083104.
<https://github.com/tianrluo/AutoDiffPulses>, MIT, Copyright 2020 Tianrui Luo;
the text is in `LICENSE`.

No file of it is shipped.  `mr.design.large_tip` in `src/mrlang/_ptx.py`
follows it, at commit 7ced28e:

| Here | From | Changed |
| --- | --- | --- |
| the error of the magnetization per position, with weights | `err_l2`, `err_ml2xy` in `adpulses/metrics.py` | with the phase free, the longitudinal error is added to the transverse magnitude's |
| the penalty on the pulse's power | `pen_l2` in `adpulses/penalties.py` | in flip per sample, as the ridge of `mr.design.small_tip` |
| descending on the pulse from a small-tip start, against a simulation that differentiates itself | `arctanLBFGS` in `adpulses/optimizers.py` | the simulator is `mr.spinors` (MRphy there), the descent `mr.adam` with the projection `mr.priors.Ball` for the peak (L-BFGS on a tangent mapping there), and the gradient waveform is not moved |
