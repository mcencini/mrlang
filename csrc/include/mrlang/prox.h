/// @file prox.h
/// @brief Proximal operators for iterative algorithms.
#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

namespace mrlang {

/// @brief Abstract proximal operator.
///
/// A proximal operator computes:
///   prox_{tau * g}(x) = argmin_z { g(z) + 1/(2*tau) ||z - x||^2 }
class ProxOp {
public:
    virtual ~ProxOp() = default;

    /// Evaluate the proximal operator.
    /// @param tau  Step-size (positive scalar).
    /// @param x    Input tensor.
    /// @return     Proximal point.
    virtual torch::Tensor operator()(double tau,
                                     const torch::Tensor& x) const = 0;
};

/// Shared-pointer alias.
using ProxOpPtr = std::shared_ptr<ProxOp>;

// ---------------------------------------------------------------------------
// L1Prox  —  proximal operator for g(x) = lamda * ||x||_1
// ---------------------------------------------------------------------------

/// @brief Soft-thresholding (complex-aware).
///
/// For real tensors:
///   prox(x) = sign(x) * max(|x| - threshold, 0)
///
/// For complex tensors:
///   prox(x) = x * max(0, 1 - threshold / max(|x|, eps)) 
///           = x / |x| * max(|x| - threshold, 0)   (with safe division)
class L1Prox : public ProxOp {
public:
    /// @param lamda  Regularisation weight (>= 0).
    explicit L1Prox(double lamda) : lamda_(lamda) {
        TORCH_CHECK(lamda >= 0.0, "L1Prox: lamda must be non-negative.");
    }

    torch::Tensor operator()(double tau,
                             const torch::Tensor& x) const override {
        const double threshold = tau * lamda_;
        if (x.is_complex()) {
            auto abs_x = torch::abs(x);
            auto eps = torch::full_like(abs_x, 1e-12);
            auto safe_abs = torch::max(abs_x, eps);
            auto scale = torch::clamp(1.0 - threshold / safe_abs, /*min=*/0.0);
            return x * scale;
        }
        // Real path.
        return torch::sign(x) * torch::clamp(torch::abs(x) - threshold,
                                              /*min=*/0.0);
    }

    double lamda() const { return lamda_; }

private:
    double lamda_;
};

// ---------------------------------------------------------------------------
// L2Prox  —  proximal operator for g(x) = lamda * ||x||_2^2
// ---------------------------------------------------------------------------

/// @brief Tikhonov / L2-squared proximal operator.
///
///   prox(x) = x / (1 + 2 * tau * lamda)
class L2Prox : public ProxOp {
public:
    /// @param lamda  Regularisation weight (>= 0).
    explicit L2Prox(double lamda) : lamda_(lamda) {
        TORCH_CHECK(lamda >= 0.0, "L2Prox: lamda must be non-negative.");
    }

    torch::Tensor operator()(double tau,
                             const torch::Tensor& x) const override {
        return x / (1.0 + 2.0 * tau * lamda_);
    }

    double lamda() const { return lamda_; }

private:
    double lamda_;
};

} // namespace mrlang
