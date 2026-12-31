// Figure storyboard and the expected input type of each panel.
// Panel IDs are stable; captions are working labels, not results.
const p = (id, title, kind, input, span = 1, optional = false) =>
  ({ id, title, kind, input, span, optional });

export const FIGURES = [
  { id: "fig01", title: "From mathematical specification to execution", panels: [
    p("1A", "One reconstruction problem", "schematic", "objective"),
    p("1B", "Domain-specific transformation", "schematic", "fusion"),
    p("1C", "Execution follows available memory", "schematic", "memory"),
    p("1D", "Proof and numerical validation", "schematic", "proof"),
  ]},
  { id: "fig02", title: "Compiler ablation", panels: [
    p("2A", "Eliminating intermediate arrays", "schematic", "fusion"),
    p("2B", "Runtime and peak memory by pass", "bars", "Matched ablation on Cartesian, subspace and composite encodings"),
    p("2C", "Held-out schedule selection", "xy", "Independent evaluation of selected vs fastest admissible schedule"),
    p("2D", "Numerical agreement", "xy", "Operator or solve errors against independent reference"),
  ]},
  { id: "fig03", title: "Absolute reconstruction performance", panels: [
    p("3A", "Matched classical reconstructions", "images", "PI-CS and CG-SENSE images and difference maps", 2),
    p("3B", "Time to matched accuracy", "bars", "BART, MRIReco.jl, MRpro and MRLang at equivalent objectives"),
    p("3C", "Scaling across hardware", "xy", "Absolute time versus matrix size, CPU and two GPUs"),
    p("3D", "Time–memory trade-off", "xy", "Peak host or device memory and time at equivalent accuracy", 2),
  ]},
  { id: "fig04", title: "Automatic reconstruction planning", panels: [
    p("4A", "Explicit and opt-in automatic choices", "schematic", "solver"),
    p("4B", "Convergence at matched accuracy", "xy", "Pinned methods and automatic planner versus elapsed time"),
    p("4C", "Tuning overhead and break-even", "xy", "Setup-inclusive total time vs number of reuses"),
    p("4D", "Convergence on a graphics card", "xy", "The same problem and tolerance on a second device"),
  ]},
  { id: "fig05", title: "Physics-guided learning and PyTorch", panels: [
    p("5A", "Plug-and-play", "images", "Matched PnP baseline and MRLang reconstruction"),
    p("5B", "Zero-shot self-supervision", "images", "Matched scan-specific reconstruction / quantitative maps"),
    p("5C", "Implicit neural representation", "images", "Matched image reconstructed through coordinate network"),
    p("5D", "Forward/backward and training cost", "bars", "Time and memory by method and backend at fixed validation criterion"),
  ]},
  { id: "fig06", title: "Volumetric MRF — public stand-in and APULEIO", panels: [
    p("6A", "From acquisition to parameters", "schematic", "mrf"),
    p("6B", "Illustrative index cycling", "schematic", "cycling"),
    p("6C", "Quantitative maps", "images", "Deli-CS public stand-in OR APULEIO, clearly labeled; R=1 and accelerated maps", 2),
    p("6D", "Quantification and compute trade-off", "xy", "Map agreement or time/memory vs actual retained sampling fraction", 2),
  ]},
  { id: "fig07", title: "Uncertainty through composed reconstruction", panels: [
    p("7A", "Validation against reference covariance", "xy", "Analytic and simulated-replica covariance comparison"),
    p("7B", "Image and parameter uncertainty", "images", "Acquisition-noise SD / covariance with conditioning stated"),
    p("7C", "Accuracy versus estimation cost", "xy", "Probe and full-replica time and error"),
    p("7D", "Posterior dispersion (exploratory)", "images", "Separate Bayesian posterior statistics; not acquisition-noise variance", 1, true),
  ]},
  { id: "figS01", title: "Compiler representation and transformation inventory", panels: [
    p("S1A", "Worked Cartesian dataflow", "schematic", "fusion"),
    p("S1B", "Budget-driven layout", "schematic", "memory"),
    p("S1C", "Transformation trace", "table", "Real IR or pass trace, guard, plan and native/library boundary", 2),
  ]},
  { id: "figS02", title: "Formal and memory-safety contracts", panels: [
    p("S2A", "Exact algebraic rewrite", "schematic", "proof"),
    p("S2B", "Valid buffer reuse", "schematic", "lifetime"),
    p("S2C", "Verified and unverified obligations", "table", "Theorem / guard / correspondence test / numerical and device boundary", 2),
  ]},
  { id: "figS03", title: "Numerical validation across encodings", panels: [
    p("S3A", "Forward / adjoint / normal error", "xy", "Independent double-reference error by encoding and precision"),
    p("S3B", "Derivative and reconstruction error", "xy", "JVP/VJP and solve error"),
    p("S3C", "Failure and coverage inventory", "table", "All attempted, unsupported and incorrect cases", 2),
  ]},
  { id: "figS04", title: "Schedule search and performance portability", panels: [
    p("S4A", "Selected / best eligible on fresh cases", "xy", "Frozen held-out, independent evaluation only"),
    p("S4B", "Loss at each decision stage", "bars", "Generation, portfolio, shortlist and timing losses"),
    p("S4C", "Coverage and exclusions", "table", "Every planned case, device and outcome", 2),
  ]},
  { id: "figS05", title: "Whole-program memory scaling", panels: [
    p("S5A", "Peak device memory", "xy", "Volume, coils, rank and memory budget"),
    p("S5B", "Peak host resident memory", "xy", "Same conditions as S5A"),
    p("S5C", "Runtime under memory limits", "xy", "Same cases and matched numerical accuracy"),
    p("S5D", "Mixed-storage error and memory", "xy", "Separate approximate storage from exact algebraic path"),
  ]},
  { id: "figS06", title: "Automatic solver and preconditioner validation", panels: [
    p("S6A", "Full convergence curves", "xy", "Pinned vs auto residual/objective at equal stopping"),
    p("S6B", "Automatic method selection", "xy", "Selected / best admissible measured time"),
    p("S6C", "Choice evidence", "table", "Eligible and rejected methods, costs, tolerances, failure reasons", 2),
  ]},
  { id: "figS07", title: "Learning-based reconstructions", panels: [
    p("S7A", "Training validation curves", "xy", "Held-out loss vs time; PnP separately as an inference method"),
    p("S7B", "Gradient and forward agreement", "xy", "Matched backend and seed"),
    p("S7C", "Additional reconstructions", "images", "Real case-level image panels with matched scaling", 2),
  ]},
  { id: "figS08", title: "Public Deli-CS MRF", panels: [
    p("S8A", "Reference and MRLang maps", "images", "Matched Deli-CS raw reconstruction and independent output", 2),
    p("S8B", "Quantification agreement", "xy", "Agreement with reference, not truth"),
    p("S8C", "Execution and memory", "bars", "Identical basis, prior, coil calibration and numerical stopping"),
  ]},
  { id: "figS09", title: "APULEIO mask design and acceleration", panels: [
    p("S9A", "Acquisition–reconstruction relationship", "schematic", "mrf"),
    p("S9B", "Fixed vs cycled index: illustration only", "schematic", "cycling"),
    p("S9C", "Measured coverage / PSF or conditioning", "images", "Real acquisition-specific geometry and matched retained counts", 2),
    p("S9D", "Additional maps and ROI validation", "images", "Actual APULEIO or explicitly Deli-CS stand-in", 2),
    p("S9E", "Actual acceleration and agreement", "xy", "Effective R versus relative error, precision or runtime", 2),
  ]},
  { id: "figS10", title: "Uncertainty validation", panels: [
    p("S10A", "Replica and probe covariance", "xy", "Independent repetitions; separate bias and spread"),
    p("S10B", "Probe-count convergence", "xy", "Estimate accuracy, variability and cost"),
    p("S10C", "Additional SD and covariance maps", "images", "Matched simulated truth and empirical replica estimates", 2),
    p("S10D", "Posterior calibration (optional)", "xy", "Simulation with known truth, mixing and coverage", 2, true),
  ]},
];

export const PANEL_IDS = new Set(FIGURES.flatMap(f => f.panels.map(p => p.id)));
