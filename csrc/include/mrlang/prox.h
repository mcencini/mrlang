#pragma once

#include <vector>

#include "mrlang/tensor.h"

namespace mrlang {

// Abstract base class for proximal operators
class ProxOp {
public:
    virtual ~ProxOp() = default;

    // Evaluate prox_{alpha * g}(x)
    virtual TensorView operator()(float alpha, const TensorView& x) = 0;
};

// L1 soft thresholding
class L1Prox : public ProxOp {
    float lambda_;

public:
    explicit L1Prox(float lambda = 1.0f);
    ~L1Prox() override;
    TensorView operator()(float alpha, const TensorView& x) override;
};

// L2 (Tikhonov) proximal operator
class L2Prox : public ProxOp {
    float lambda_;

public:
    explicit L2Prox(float lambda = 1.0f);
    ~L2Prox() override;
    TensorView operator()(float alpha, const TensorView& x) override;
};

// Total Variation proximal operator
class TVProx : public ProxOp {
    float lambda_;
    int niter_;

public:
    TVProx(float lambda = 1.0f, int niter = 100);
    ~TVProx() override;
    TensorView operator()(float alpha, const TensorView& x) override;
};

// Nuclear Norm proximal operator (SVT)
class NuclearNormProx : public ProxOp {
    float lambda_;

public:
    explicit NuclearNormProx(float lambda = 1.0f);
    ~NuclearNormProx() override;
    TensorView operator()(float alpha, const TensorView& x) override;
};

} // namespace mrlang
