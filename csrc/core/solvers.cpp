/// @file solvers.cpp
/// @brief Iterative solver implementations (CG, LSQR, LSMR, FISTA,
///        PowerIteration).
#include "mrlang/solvers.h"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

namespace mrlang {

// ===========================================================================
// Anonymous helpers
// ===========================================================================
namespace {

/// Hermitian inner product <a, b> = sum(conj(a) * b), returned as a real
/// double.  Works for both real and complex tensors of any shape.
double rdot(const torch::Tensor& a, const torch::Tensor& b) {
    auto result = torch::dot(a.conj().flatten(), b.flatten());
    return (result.is_complex() ? torch::real(result) : result)
        .item<double>();
}

/// Stable Givens rotation: returns (c, s, r) such that
///   [ c  s] [a]   [r]
///   [-s  c] [b] = [0]
/// with r >= 0.
std::tuple<double, double, double> sym_ortho(double a, double b) {
    if (b == 0.0) {
        double c = (a >= 0.0) ? 1.0 : -1.0;
        if (a == 0.0) c = 1.0;
        return {c, 0.0, std::abs(a)};
    }
    if (a == 0.0) {
        return {0.0, std::copysign(1.0, b), std::abs(b)};
    }
    if (std::abs(b) > std::abs(a)) {
        double tau = a / b;
        double s = std::copysign(1.0 / std::sqrt(1.0 + tau * tau), b);
        double c = s * tau;
        double r = b / s;
        return {c, s, r};
    }
    double tau = b / a;
    double c = std::copysign(1.0 / std::sqrt(1.0 + tau * tau), a);
    double s = c * tau;
    double r = a / c;
    return {c, s, r};
}

// ---- Augmented-system helpers (for LSQR / LSMR with regularisers) --------

using AugVec = std::vector<torch::Tensor>;

/// Augmented forward: Ā(x) = [A(x), d₁R₁(x), d₂R₂(x), …]
AugVec aug_forward(const LinOpPtr& A,
                   const std::vector<RegPair>& regs,
                   const torch::Tensor& x) {
    AugVec out;
    out.reserve(1 + regs.size());
    out.push_back(A->forward(x));
    for (const auto& rp : regs) {
        out.push_back(rp.damp * rp.reg->forward(x));
    }
    return out;
}

/// Augmented adjoint: Ā^H([u₀,u₁,…]) = A^H u₀ + Σ dᵢ Rᵢ^H uᵢ
torch::Tensor aug_adjoint(const LinOpPtr& A,
                          const std::vector<RegPair>& regs,
                          const AugVec& u) {
    auto out = A->adjoint(u[0]);
    for (size_t i = 0; i < regs.size(); ++i) {
        out = out + regs[i].damp * regs[i].reg->adjoint(u[i + 1]);
    }
    return out;
}

/// Euclidean norm of an augmented vector.
double aug_norm(const AugVec& v) {
    double n2 = 0.0;
    for (const auto& t : v) {
        n2 += rdot(t, t);
    }
    return std::sqrt(n2);
}

/// Element-wise scaling of an augmented vector.
AugVec aug_scale(const AugVec& v, double s) {
    AugVec out;
    out.reserve(v.size());
    for (const auto& t : v) {
        out.push_back(s * t);
    }
    return out;
}

/// Build the augmented right-hand side  b̄ = [y; 0; …] − Ā x₀.
/// When x₀ = 0 this reduces to [y; 0; …] with the correct shapes.
AugVec make_aug_rhs(const LinOpPtr& A,
                    const std::vector<RegPair>& regs,
                    const torch::Tensor& y,
                    const torch::Tensor& x0) {
    auto b = aug_forward(A, regs, x0);
    b[0] = y - b[0];
    for (size_t i = 1; i < b.size(); ++i) {
        b[i] = -b[i];
    }
    return b;
}

} // anonymous namespace

// ===========================================================================
// CG — Conjugate Gradient on the normal equations
// ===========================================================================
torch::Tensor CG::run(const torch::Tensor& y,
                       std::optional<torch::Tensor> x0) const {
    torch::NoGradGuard no_grad;

    // RHS of the normal equations: b = A^H y
    auto b = A_->adjoint(y);
    auto x = x0 ? x0->clone() : torch::zeros_like(b);

    // Normal operator:  N(v) = A^H A v + Σ dᵢ² Rᵢ^H Rᵢ v
    auto apply_normal = [&](const torch::Tensor& v) {
        auto out = A_->normal(v);
        for (const auto& rp : regs_) {
            out = out + (rp.damp * rp.damp) * rp.reg->normal(v);
        }
        return out;
    };

    auto r = b - apply_normal(x);
    auto p = r.clone();

    double rs_old = rdot(r, r);
    const double rs0 = rs_old;

    for (int i = 0; i < niter_; ++i) {
        if (rs_old <= 0.0) break;

        auto Np = apply_normal(p);
        double pNp = rdot(p, Np);
        if (pNp <= 0.0) break;

        double alpha = rs_old / pNp;
        x = x + alpha * p;
        r = r - alpha * Np;

        double rs_new = rdot(r, r);
        if (tol_ > 0.0 && rs0 > 0.0 &&
            std::sqrt(rs_new / rs0) < tol_) {
            break;
        }

        double beta = rs_new / rs_old;
        p = r + beta * p;
        rs_old = rs_new;
    }
    return x;
}

// ===========================================================================
// LSQR — Golub–Kahan bidiagonalisation
// ===========================================================================
torch::Tensor LSQR::run(const torch::Tensor& y,
                         std::optional<torch::Tensor> x0) const {
    torch::NoGradGuard no_grad;

    // Domain-shape probe (also used as default x0).
    auto AHy = A_->adjoint(y);
    auto x0_val = x0.value_or(torch::zeros_like(AHy));
    auto x = x0_val.clone();

    // Augmented RHS: b̄ = [y; 0; …] − Ā x₀
    auto b_bar = make_aug_rhs(A_, regs_, y, x0_val);
    double beta = aug_norm(b_bar);
    if (beta <= 0.0) return x;

    auto u = aug_scale(b_bar, 1.0 / beta);

    // First bidiag half-step: α₁ v₁ = Ā^H u₁
    auto v_tilde = aug_adjoint(A_, regs_, u);
    double alpha = std::sqrt(rdot(v_tilde, v_tilde));
    if (alpha <= 0.0) return x;
    auto v = v_tilde / alpha;

    auto w = v.clone();
    double phi_bar = beta;
    double rho_bar = alpha;
    const double bnorm = beta;

    for (int i = 0; i < niter_; ++i) {
        // --- bidiag: β u = Ā v − α u  ---
        auto u_new = aug_forward(A_, regs_, v);
        for (size_t j = 0; j < u_new.size(); ++j) {
            u_new[j] = u_new[j] - alpha * u[j];
        }
        beta = aug_norm(u_new);
        if (beta > 0.0) {
            u = aug_scale(u_new, 1.0 / beta);
        }

        // --- bidiag: α v = Ā^H u − β v  ---
        v_tilde = aug_adjoint(A_, regs_, u) - beta * v;
        alpha = std::sqrt(rdot(v_tilde, v_tilde));
        if (alpha > 0.0) {
            v = v_tilde / alpha;
        }

        // --- Givens rotation ---
        double rho = std::sqrt(rho_bar * rho_bar + beta * beta);
        double c = rho_bar / rho;
        double s = beta / rho;
        double theta_new = s * alpha;
        rho_bar = -c * alpha;
        double phi = c * phi_bar;
        phi_bar = s * phi_bar;

        // --- update x, w ---
        x = x + (phi / rho) * w;
        w = v - (theta_new / rho) * w;

        if (tol_ > 0.0 && std::abs(phi_bar) <= tol_ * bnorm) break;
    }
    return x;
}

// ===========================================================================
// LSMR — Fong & Saunders (2011)
// ===========================================================================
torch::Tensor LSMR::run(const torch::Tensor& y,
                         std::optional<torch::Tensor> x0) const {
    torch::NoGradGuard no_grad;

    auto AHy = A_->adjoint(y);
    auto x0_val = x0.value_or(torch::zeros_like(AHy));
    auto x = x0_val.clone();

    auto b_bar = make_aug_rhs(A_, regs_, y, x0_val);
    double beta = aug_norm(b_bar);
    if (beta <= 0.0) return x;

    auto u = aug_scale(b_bar, 1.0 / beta);

    auto v_tilde = aug_adjoint(A_, regs_, u);
    double alpha = std::sqrt(rdot(v_tilde, v_tilde));
    if (alpha <= 0.0) return x;
    auto v = v_tilde / alpha;

    // LSMR-specific state
    double alphabar = alpha;
    double zetabar  = alpha * beta;
    double rho      = 1.0;
    double rhobar   = 1.0;
    double cbar     = 1.0;
    double sbar     = 0.0;

    auto h    = v.clone();
    auto hbar = torch::zeros_like(v);

    const double bnorm = beta;

    for (int i = 0; i < niter_; ++i) {
        // --- bidiag ---
        auto u_new = aug_forward(A_, regs_, v);
        for (size_t j = 0; j < u_new.size(); ++j) {
            u_new[j] = u_new[j] - alpha * u[j];
        }
        beta = aug_norm(u_new);
        if (beta > 0.0) {
            u = aug_scale(u_new, 1.0 / beta);
        }

        v_tilde = aug_adjoint(A_, regs_, u) - beta * v;
        alpha = std::sqrt(rdot(v_tilde, v_tilde));
        if (alpha > 0.0) {
            v = v_tilde / alpha;
        }

        // --- rotation Qₖ  (eliminates βₖ₊₁) ---
        double rho_old = rho;
        {
            auto [ck, sk, rk] = sym_ortho(alphabar, beta);
            rho = rk;
            double thetanew = sk * alpha;
            alphabar = ck * alpha;

            // --- rotation Q̄ₖ  (LSMR-specific) ---
            double rhobarold = rhobar;
            double thetabar_val = sbar * rho;
            double rhotemp = cbar * rho;
            {
                auto [cb, sb, rb] = sym_ortho(rhotemp, thetanew);
                cbar   = cb;
                sbar   = sb;
                rhobar = rb;
            }
            double zeta = cbar * zetabar;
            zetabar = -sbar * zetabar;

            // --- update h̄, x, h ---
            hbar = h - (thetabar_val * rho / (rho_old * rhobarold)) * hbar;
            x    = x + (zeta / (rho * rhobar)) * hbar;
            h    = v - (thetanew / rho) * h;
        }

        if (tol_ > 0.0 && std::abs(zetabar) <= tol_ * bnorm) break;
    }
    return x;
}

// ===========================================================================
// Power Iteration — spectral-norm estimation
// ===========================================================================
torch::Tensor PowerIteration::run(
    const torch::Tensor& y,
    std::optional<torch::Tensor> x0) const {
    torch::NoGradGuard no_grad;

    auto x = x0 ? x0->clone() : A_->adjoint(y);

    double xnorm = std::sqrt(rdot(x, x));
    if (xnorm == 0.0) {
        // Fallback to random initialisation.
        x = torch::randn_like(x.is_complex() ? x : x.to(x.dtype()));
        xnorm = std::sqrt(rdot(x, x));
    }
    x = x / xnorm;

    double eigenvalue = 0.0;
    for (int i = 0; i < niter_; ++i) {
        auto Mx = A_->normal(x);                    // A^H A x
        eigenvalue = rdot(x, Mx);                    // Rayleigh quotient
        double Mx_norm = std::sqrt(rdot(Mx, Mx));
        if (Mx_norm == 0.0) break;
        x = Mx / Mx_norm;
    }

    // σ_max(A) = sqrt(λ_max(A^H A))
    double sigma = std::sqrt(std::max(eigenvalue, 0.0));
    return torch::full({}, sigma,
                       torch::dtype(torch::kFloat64).device(y.device()));
}

// ===========================================================================
// FISTA — Fast Iterative Shrinkage-Thresholding
// ===========================================================================
torch::Tensor FISTA::run(const torch::Tensor& y,
                          std::optional<torch::Tensor> x0) const {
    torch::NoGradGuard no_grad;

    // Step size: 1 / σ_max²(A) if not provided.
    double tau = step_;
    if (tau <= 0.0) {
        double sigma = PowerIteration(A_, 30).run(y).item<double>();
        tau = (sigma > 0.0) ? 1.0 / (sigma * sigma) : 1.0;
    }

    auto AHy = A_->adjoint(y);
    auto x = x0 ? x0->clone() : torch::zeros_like(AHy);
    auto z = x.clone();
    double t = 1.0;

    for (int i = 0; i < niter_; ++i) {
        // Gradient of 0.5‖Az − y‖²: A^H(Az − y)
        auto grad = A_->adjoint(A_->forward(z) - y);
        // Proximal step
        auto x_new = (*prox_)(tau, z - tau * grad);
        // Nesterov momentum
        double t_new = (1.0 + std::sqrt(1.0 + 4.0 * t * t)) / 2.0;
        z = x_new + ((t - 1.0) / t_new) * (x_new - x);
        x = std::move(x_new);
        t = t_new;
    }
    return x;
}

} // namespace mrlang
