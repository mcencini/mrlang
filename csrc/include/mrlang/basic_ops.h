/// @file basic_ops.h
/// @brief Concrete linear operators for the mrlang library.
#pragma once

#include "mrlang/linop.h"

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace mrlang {

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// @brief Identity operator: returns its input unchanged.
class Identity : public LinOp {
public:
    Identity() = default;

    torch::Tensor forward(const torch::Tensor& x) const override {
        return x;
    }
    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return x;
    }
    torch::Tensor normal(const torch::Tensor& x) const override {
        return x;
    }
};

// ---------------------------------------------------------------------------
// Diagonal
// ---------------------------------------------------------------------------

/// @brief Element-wise multiplication by a diagonal vector @c d.
///
/// forward(x) = d * x, adjoint(x) = conj(d) * x.
class Diagonal : public LinOp {
public:
    /// @param d  Diagonal entries (may be complex).
    explicit Diagonal(torch::Tensor d) : d_(std::move(d)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return d_ * x;
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return torch::conj(d_) * x;
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        return (torch::conj(d_) * d_) * x;
    }

    /// @return read-only reference to the stored diagonal.
    const torch::Tensor& diag() const { return d_; }

private:
    torch::Tensor d_;
};

// ---------------------------------------------------------------------------
// Scaling
// ---------------------------------------------------------------------------

/// @brief Uniform real scaling: forward(x) = alpha * x.
class Scaling : public LinOp {
public:
    /// @param alpha  Real scaling factor.
    explicit Scaling(double alpha) : alpha_(alpha) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return alpha_ * x;
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return alpha_ * x; // real scalar
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        return (alpha_ * alpha_) * x;
    }

    double alpha() const { return alpha_; }

private:
    double alpha_;
};

// ---------------------------------------------------------------------------
// Masking
// ---------------------------------------------------------------------------

/// @brief Binary masking operator.
///
/// Multiplies every element by a boolean mask (cast to the input dtype).
class Masking : public LinOp {
public:
    /// @param mask  Boolean tensor.  Stored as-is (kBool).
    explicit Masking(torch::Tensor mask) : mask_(std::move(mask)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return x * mask_.to(x.dtype());
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        // Self-adjoint for real or complex (mask is real-valued 0/1).
        return x * mask_.to(x.dtype());
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        // mask^2 == mask for boolean masks.
        return x * mask_.to(x.dtype());
    }

    const torch::Tensor& mask() const { return mask_; }

private:
    torch::Tensor mask_;
};

// ---------------------------------------------------------------------------
// Zero
// ---------------------------------------------------------------------------

/// @brief Zero operator: always returns a tensor of zeros.
///
/// Useful as a placeholder in block-structured operators.
class Zero : public LinOp {
public:
    /// @param shape_in   Expected input shape (used by adjoint).
    /// @param shape_out  Desired output shape (used by forward).
    Zero(std::vector<int64_t> shape_in, std::vector<int64_t> shape_out)
        : shape_in_(std::move(shape_in)), shape_out_(std::move(shape_out)) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        return torch::zeros(shape_out_, x.options());
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        return torch::zeros(shape_in_, x.options());
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        return torch::zeros(shape_in_, x.options());
    }

private:
    std::vector<int64_t> shape_in_;
    std::vector<int64_t> shape_out_;
};

// ---------------------------------------------------------------------------
// Stack
// ---------------------------------------------------------------------------

/// @brief Vertical stacking: apply every operator to the *same* input and
///        concatenate the results along @c axis.
///
/// forward(x)  = cat([A_0(x), A_1(x), ...], axis)
/// adjoint(y)  = sum_i A_i^H(y_i)   where y is split along axis.
class Stack : public LinOp {
public:
    /// @param ops   Operators to stack.
    /// @param axis  Concatenation axis.
    Stack(std::vector<LinOpPtr> ops, int64_t axis)
        : ops_(std::move(ops)), axis_(axis) {}

    torch::Tensor forward(const torch::Tensor& x) const override {
        std::vector<torch::Tensor> parts;
        parts.reserve(ops_.size());
        std::vector<int64_t> splits;
        splits.reserve(ops_.size());
        for (const auto& op : ops_) {
            auto yi = op->forward(x);
            splits.push_back(yi.size(axis_));
            parts.push_back(std::move(yi));
        }
        // Cache split sizes for later adjoint calls.
        splits_ = std::move(splits);
        return torch::cat(parts, axis_);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        TORCH_CHECK(!splits_.empty(),
                    "Stack::adjoint requires a preceding forward call to "
                    "determine split sizes.");
        auto parts = torch::split_with_sizes(x, splits_, axis_);
        auto out = ops_[0]->adjoint(parts[0]);
        for (size_t i = 1; i < ops_.size(); ++i) {
            out = out + ops_[i]->adjoint(parts[i]);
        }
        return out;
    }

    const std::vector<LinOpPtr>& ops() const { return ops_; }
    int64_t axis() const { return axis_; }

private:
    std::vector<LinOpPtr> ops_;
    int64_t axis_;
    mutable std::vector<int64_t> splits_;
};

// ---------------------------------------------------------------------------
// Concat
// ---------------------------------------------------------------------------

/// @brief Horizontal concatenation: split input along @c axis, apply each
///        operator independently, and sum the results.
///
/// forward(x) = sum_i A_i(x_i)   where x is split into x_i along axis.
/// adjoint(y) = cat([A_0^H(y), A_1^H(y), ...], axis)
class Concat : public LinOp {
public:
    /// @param ops     Operators (one per input block).
    /// @param splits  Size of each block along @c axis.
    /// @param axis    Split / concatenation axis.
    Concat(std::vector<LinOpPtr> ops, std::vector<int64_t> splits,
           int64_t axis)
        : ops_(std::move(ops)),
          splits_(std::move(splits)),
          axis_(axis) {
        TORCH_CHECK(ops_.size() == splits_.size(),
                    "Concat: number of ops must match number of splits.");
    }

    torch::Tensor forward(const torch::Tensor& x) const override {
        auto parts = torch::split_with_sizes(x, splits_, axis_);
        auto out = ops_[0]->forward(parts[0]);
        for (size_t i = 1; i < ops_.size(); ++i) {
            out = out + ops_[i]->forward(parts[i]);
        }
        return out;
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        std::vector<torch::Tensor> parts;
        parts.reserve(ops_.size());
        for (const auto& op : ops_) {
            parts.push_back(op->adjoint(x));
        }
        return torch::cat(parts, axis_);
    }

    const std::vector<LinOpPtr>& ops() const { return ops_; }
    const std::vector<int64_t>& splits() const { return splits_; }
    int64_t axis() const { return axis_; }

private:
    std::vector<LinOpPtr> ops_;
    std::vector<int64_t> splits_;
    int64_t axis_;
};

// ---------------------------------------------------------------------------
// BlockDiag
// ---------------------------------------------------------------------------

/// @brief Block-diagonal operator.
///
/// forward(x)  = cat([A_0(x_0), A_1(x_1), ...], axis)   (input split by @c splits_)
/// adjoint(y)  = cat([A_0^H(y_0), A_1^H(y_1), ...], axis)
///
/// The output split sizes are discovered (and cached) on the first forward
/// call so that the adjoint can split correctly.
class BlockDiag : public LinOp {
public:
    /// @param ops     Block operators.
    /// @param splits  Input split sizes along @c axis.
    /// @param axis    Split / concatenation axis.
    BlockDiag(std::vector<LinOpPtr> ops, std::vector<int64_t> splits,
              int64_t axis)
        : ops_(std::move(ops)),
          splits_(std::move(splits)),
          axis_(axis) {
        TORCH_CHECK(ops_.size() == splits_.size(),
                    "BlockDiag: number of ops must match number of splits.");
    }

    torch::Tensor forward(const torch::Tensor& x) const override {
        auto in_parts = torch::split_with_sizes(x, splits_, axis_);
        std::vector<torch::Tensor> out_parts;
        out_parts.reserve(ops_.size());
        std::vector<int64_t> osplits;
        osplits.reserve(ops_.size());
        for (size_t i = 0; i < ops_.size(); ++i) {
            auto yi = ops_[i]->forward(in_parts[i]);
            osplits.push_back(yi.size(axis_));
            out_parts.push_back(std::move(yi));
        }
        if (!osplits_cached_) {
            osplits_ = std::move(osplits);
            osplits_cached_ = true;
        }
        return torch::cat(out_parts, axis_);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        TORCH_CHECK(osplits_cached_,
                    "BlockDiag::adjoint requires a preceding forward call to "
                    "discover output split sizes.");
        auto in_parts = torch::split_with_sizes(x, osplits_, axis_);
        std::vector<torch::Tensor> out_parts;
        out_parts.reserve(ops_.size());
        for (size_t i = 0; i < ops_.size(); ++i) {
            out_parts.push_back(ops_[i]->adjoint(in_parts[i]));
        }
        return torch::cat(out_parts, axis_);
    }

    const std::vector<LinOpPtr>& ops() const { return ops_; }
    const std::vector<int64_t>& splits() const { return splits_; }
    int64_t axis() const { return axis_; }

private:
    std::vector<LinOpPtr> ops_;
    std::vector<int64_t> splits_;
    int64_t axis_;
    mutable std::vector<int64_t> osplits_;
    mutable bool osplits_cached_ = false;
};

} // namespace mrlang
