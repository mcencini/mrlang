#pragma once

#include <string>
#include <memory>
#include <unordered_map>
#include <functional>

#include "mrlang/linop.h"
#include "mrlang/prox.h"
#include "mrlang/iter.h"

namespace mrlang {

// Factory-based registry for operators and solvers
class Registry {
public:
    using LinOpFactory = std::function<std::unique_ptr<LinOp>(const std::vector<long>&)>;
    using ProxFactory = std::function<std::unique_ptr<ProxOp>(float)>;
    using SolverFactory = std::function<std::unique_ptr<IterSolver>(LinOp*, ProxOp*)>;

    static Registry& instance();

    void register_linop(const std::string& name, LinOpFactory factory);
    void register_prox(const std::string& name, ProxFactory factory);
    void register_solver(const std::string& name, SolverFactory factory);

    std::unique_ptr<LinOp> create_linop(const std::string& name, const std::vector<long>& shape);
    std::unique_ptr<ProxOp> create_prox(const std::string& name, float lambda);
    std::unique_ptr<IterSolver> create_solver(const std::string& name, LinOp* A, ProxOp* prox);

private:
    Registry() = default;
    std::unordered_map<std::string, LinOpFactory> linop_factories_;
    std::unordered_map<std::string, ProxFactory> prox_factories_;
    std::unordered_map<std::string, SolverFactory> solver_factories_;
};

} // namespace mrlang
