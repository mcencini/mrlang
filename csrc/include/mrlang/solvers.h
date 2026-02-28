/// @file solvers.h
/// @brief Iterative solvers with multi-regularizer support.
#pragma once

#include "mrlang/basic_ops.h"
#include "mrlang/linop.h"
#include "mrlang/prox.h"

#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace mrlang {

// ---------------------------------------------------------------------------
// Solver base class
// ---------------------------------------------------------------------------

/// @brief Abstract iterative solver.
class Solver {
public:
    virtual ~Solver() = default;

    /// Run the solver.
    /// @param y   Right-hand-side / measurement data.
    /// @param x0  Optional initial guess.
    /// @return    Solution tensor.
    virtual torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const = 0;
};

/// Shared-pointer alias.
using SolverPtr = std::shared_ptr<Solver>;

// ---------------------------------------------------------------------------
// RegPair — damping coefficient + regularisation operator
// ---------------------------------------------------------------------------

/// A (damping_weight, regularisation_operator) pair used by several solvers.
struct RegPair {
    double damp;    ///< Damping / regularisation weight.
    LinOpPtr reg;   ///< Regularisation operator (may be Identity).
};

/// Build a vector of @ref RegPair from matching vectors of weights and ops.
///
/// If @p regs is empty but @p damp is non-empty, each entry is paired with an
/// Identity operator so that pure Tikhonov damping "just works".
///
/// If @p damp has exactly one element and @p regs has more than one, the single
/// damp value is broadcast to all regs.
///
/// @throws std::runtime_error if sizes mismatch (unless @p regs is empty or
///         @p damp has exactly one element).
inline std::vector<RegPair> normalise_regs(
    const std::vector<double>& damp,
    const std::vector<LinOpPtr>& regs) {
    std::vector<RegPair> out;
    if (regs.empty()) {
        // Pure damping — pair each weight with Identity.
        out.reserve(damp.size());
        auto id = std::make_shared<Identity>();
        for (double d : damp) {
            out.push_back({d, id});
        }
    } else if (damp.size() == 1 && regs.size() > 1) {
        // Broadcast single damp value to all regs.
        out.reserve(regs.size());
        for (const auto& r : regs) {
            out.push_back({damp[0], r});
        }
    } else {
        TORCH_CHECK(damp.size() == regs.size(),
                    "normalise_regs: damp and regs must have the same length.");
        out.reserve(damp.size());
        for (size_t i = 0; i < damp.size(); ++i) {
            out.push_back({damp[i], regs[i]});
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Conjugate Gradient (CG)
// ---------------------------------------------------------------------------

/// @brief Conjugate-gradient solver for the normal equations.
///
/// Solves:
///   (A^H A + sum_i damp_i^2 R_i^H R_i) x = A^H y
class CG : public Solver {
public:
    /// @param A      Forward model.
    /// @param niter  Maximum number of CG iterations.
    /// @param tol    Relative residual tolerance (0 = run all iterations).
    /// @param regs   Regulariser pairs (weight + operator).
    CG(LinOpPtr A, int niter, double tol = 0.0,
       std::vector<RegPair> regs = {})
        : A_(std::move(A)),
          niter_(niter),
          tol_(tol),
          regs_(std::move(regs)) {}

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override;

    LinOpPtr A() const { return A_; }
    int niter() const { return niter_; }
    double tol() const { return tol_; }
    const std::vector<RegPair>& regs() const { return regs_; }

private:
    LinOpPtr A_;
    int niter_;
    double tol_;
    std::vector<RegPair> regs_;
};

// ---------------------------------------------------------------------------
// LSQR
// ---------------------------------------------------------------------------

/// @brief LSQR solver (Paige & Saunders) for least-squares problems.
///
/// Supports an augmented-system approach:
///   min || [A; d1*R1; d2*R2; ...] x - [y; 0; 0; ...] ||^2
class LSQR : public Solver {
public:
    /// @param A      Forward model.
    /// @param niter  Maximum number of LSQR iterations.
    /// @param tol    Relative tolerance (0 = run all iterations).
    /// @param regs   Regulariser pairs (weight + operator).
    LSQR(LinOpPtr A, int niter, double tol = 0.0,
         std::vector<RegPair> regs = {})
        : A_(std::move(A)),
          niter_(niter),
          tol_(tol),
          regs_(std::move(regs)) {}

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override;

    LinOpPtr A() const { return A_; }
    int niter() const { return niter_; }
    double tol() const { return tol_; }
    const std::vector<RegPair>& regs() const { return regs_; }

private:
    LinOpPtr A_;
    int niter_;
    double tol_;
    std::vector<RegPair> regs_;
};

// ---------------------------------------------------------------------------
// LSMR
// ---------------------------------------------------------------------------

/// @brief LSMR solver (Fong & Saunders) — same interface as LSQR.
class LSMR : public Solver {
public:
    /// @param A      Forward model.
    /// @param niter  Maximum number of LSMR iterations.
    /// @param tol    Relative tolerance (0 = run all iterations).
    /// @param regs   Regulariser pairs (weight + operator).
    LSMR(LinOpPtr A, int niter, double tol = 0.0,
         std::vector<RegPair> regs = {})
        : A_(std::move(A)),
          niter_(niter),
          tol_(tol),
          regs_(std::move(regs)) {}

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override;

    LinOpPtr A() const { return A_; }
    int niter() const { return niter_; }
    double tol() const { return tol_; }
    const std::vector<RegPair>& regs() const { return regs_; }

private:
    LinOpPtr A_;
    int niter_;
    double tol_;
    std::vector<RegPair> regs_;
};

// ---------------------------------------------------------------------------
// FISTA
// ---------------------------------------------------------------------------

/// @brief Fast Iterative Shrinkage-Thresholding Algorithm (FISTA).
///
/// Solves:
///   min_x  0.5 ||A x - y||^2  +  g(x)
///
/// where g(x) is handled via its proximal operator @c prox_.
class FISTA : public Solver {
public:
    /// @param A      Forward model.
    /// @param prox   Proximal operator for the regulariser g(x).
    /// @param niter  Maximum number of FISTA iterations.
    /// @param step   Step size (gradient step).  0 = auto-estimate via
    ///               power iteration (uses 1 / ||A^H A||).
    FISTA(LinOpPtr A, ProxOpPtr prox, int niter, double step = 0.0)
        : A_(std::move(A)),
          prox_(std::move(prox)),
          niter_(niter),
          step_(step) {}

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override;

    LinOpPtr A() const { return A_; }
    ProxOpPtr prox() const { return prox_; }
    int niter() const { return niter_; }
    double step() const { return step_; }

private:
    LinOpPtr A_;
    ProxOpPtr prox_;
    int niter_;
    double step_;
};

// ---------------------------------------------------------------------------
// Power Iteration
// ---------------------------------------------------------------------------

/// @brief Estimate the largest singular value of A via power iteration.
///
/// `run()` returns a scalar (1-element) tensor containing the estimated
/// spectral norm  σ_max(A)  (i.e. sqrt of the largest eigenvalue of A^H A).
class PowerIteration : public Solver {
public:
    /// @param A      Operator whose spectral norm is sought.
    /// @param niter  Number of power-iteration steps.
    explicit PowerIteration(LinOpPtr A, int niter = 30)
        : A_(std::move(A)), niter_(niter) {}

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override;

    LinOpPtr A() const { return A_; }
    int niter() const { return niter_; }

private:
    LinOpPtr A_;
    int niter_;
};

} // namespace mrlang
