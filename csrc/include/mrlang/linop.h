/// @file linop.h
/// @brief Linear operator abstract base class and operator algebra.
#pragma once

#include <torch/torch.h>

#include <memory>
#include <vector>

namespace mrlang {

/// @brief Abstract base class for linear operators on ATen tensors.
///
/// Every concrete operator must implement `forward` and `adjoint`.
/// `normal` (A^H A) has a default implementation that chains the two.
class LinOp {
public:
    virtual ~LinOp() = default;

    /// Apply the forward operator: y = A(x).
    virtual torch::Tensor forward(const torch::Tensor& x) const = 0;

    /// Apply the adjoint (Hermitian transpose) operator: y = A^H(x).
    virtual torch::Tensor adjoint(const torch::Tensor& x) const = 0;

    /// Apply the normal operator: y = A^H(A(x)).
    /// The default implementation simply chains adjoint(forward(x)).
    virtual torch::Tensor normal(const torch::Tensor& x) const {
        return adjoint(forward(x));
    }
};

/// Shared-pointer alias used throughout the library.
using LinOpPtr = std::shared_ptr<LinOp>;

// ---------------------------------------------------------------------------
// Operator-algebra wrappers
// ---------------------------------------------------------------------------

/// @brief Wraps an operator so that forward/adjoint are swapped.
class AdjointLinOp : public LinOp {
public:
    /// @param op  The operator whose adjoint view is requested.
    explicit AdjointLinOp(LinOpPtr op) : op_(std::move(op)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return op_->adjoint(x);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return op_->forward(x);
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        // (A^H)^H (A^H) x = A (A^H x) — delegates to the inner op.
        return op_->forward(op_->adjoint(x));
    }

    /// Access the wrapped inner operator (for unwrapping A.H.H → A).
    LinOpPtr inner() const { return op_; }

private:
    LinOpPtr op_;
};

/// @brief Composition of two operators: forward = A(B(x)).
class ComposeLinOp : public LinOp {
public:
    /// @param a  Outer operator (applied second).
    /// @param b  Inner operator (applied first).
    ComposeLinOp(LinOpPtr a, LinOpPtr b)
        : a_(std::move(a)), b_(std::move(b)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return a_->forward(b_->forward(x));
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return b_->adjoint(a_->adjoint(x));
    }

private:
    LinOpPtr a_;
    LinOpPtr b_;
};

/// @brief Elementwise sum of two operators: forward = A(x) + B(x).
class SumLinOp : public LinOp {
public:
    SumLinOp(LinOpPtr a, LinOpPtr b)
        : a_(std::move(a)), b_(std::move(b)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return a_->forward(x) + b_->forward(x);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return a_->adjoint(x) + b_->adjoint(x);
    }

private:
    LinOpPtr a_;
    LinOpPtr b_;
};

/// @brief Scalar-scaled operator: forward = alpha * A(x).
///
/// For real scalars the adjoint scaling is identical (conj(alpha) == alpha).
/// A complex scalar variant can be added later if needed.
class ScaledLinOp : public LinOp {
public:
    /// @param op     Underlying operator.
    /// @param alpha  Real scaling factor.
    ScaledLinOp(LinOpPtr op, double alpha)
        : op_(std::move(op)), alpha_(alpha) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return alpha_ * op_->forward(x);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        // conj(alpha) == alpha for real scalars.
        return alpha_ * op_->adjoint(x);
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        return (alpha_ * alpha_) * op_->normal(x);
    }

private:
    LinOpPtr op_;
    double alpha_;
};

// ---------------------------------------------------------------------------
// Convenience factory functions
// ---------------------------------------------------------------------------

/// Create the adjoint view of @p op.
/// If @p op is already an AdjointLinOp, unwrap it (so that A.H.H == A).
inline LinOpPtr adjoint_op(LinOpPtr op) {
    auto adj = std::dynamic_pointer_cast<AdjointLinOp>(op);
    if (adj) {
        return adj->inner();
    }
    return std::make_shared<AdjointLinOp>(std::move(op));
}

/// Create the composition A ∘ B (forward applies B then A).
inline LinOpPtr compose_op(LinOpPtr a, LinOpPtr b) {
    return std::make_shared<ComposeLinOp>(std::move(a), std::move(b));
}

/// Create the element-wise sum A + B.
inline LinOpPtr sum_op(LinOpPtr a, LinOpPtr b) {
    return std::make_shared<SumLinOp>(std::move(a), std::move(b));
}

/// Create the scaled operator alpha * A.
inline LinOpPtr scale_op(LinOpPtr op, double alpha) {
    return std::make_shared<ScaledLinOp>(std::move(op), alpha);
}

} // namespace mrlang
