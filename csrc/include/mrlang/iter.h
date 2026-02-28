#pragma once

#include <vector>

#include "mrlang/linop.h"
#include "mrlang/prox.h"
#include "mrlang/tensor.h"

namespace mrlang {

// Abstract base class for iterative solvers
class IterSolver {
public:
    virtual ~IterSolver() = default;

    // Run the solver: given observation y, return solution x
    virtual TensorView run(const TensorView& y) = 0;
};

// Conjugate Gradient solver for A^H A x = A^H y
class CGSolver : public IterSolver {
    LinOp* A_;
    int niter_;
    float tol_;

public:
    CGSolver(LinOp* A, int niter = 100, float tol = 1e-6f);
    ~CGSolver() override;
    TensorView run(const TensorView& y) override;
};

// FISTA solver: min_x (1/2)||Ax - y||^2 + g(x)
class FISTASolver : public IterSolver {
    LinOp* A_;
    ProxOp* prox_;
    int niter_;
    float step_;

public:
    FISTASolver(LinOp* A, ProxOp* prox, int niter = 100, float step = 0.01f);
    ~FISTASolver() override;
    TensorView run(const TensorView& y) override;
};

// ADMM solver: min_x (1/2)||Ax - y||^2 + g(x)
class ADMMSolver : public IterSolver {
    LinOp* A_;
    ProxOp* prox_;
    int niter_;
    float rho_;

public:
    ADMMSolver(LinOp* A, ProxOp* prox, int niter = 50, float rho = 1.0f);
    ~ADMMSolver() override;
    TensorView run(const TensorView& y) override;
};

} // namespace mrlang
