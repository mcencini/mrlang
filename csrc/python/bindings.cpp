/// @file bindings.cpp
/// @brief pybind11 bindings exposing the mrlang C++ library to Python.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "mrlang/basic_ops.h"
#include "mrlang/linop.h"
#include "mrlang/prox.h"
#include "mrlang/solvers.h"

namespace py = pybind11;
using namespace mrlang;

// ---------------------------------------------------------------------------
// Trampoline classes for Python subclassing
// ---------------------------------------------------------------------------

class PyLinOp : public LinOp {
public:
    using LinOp::LinOp;

    torch::Tensor forward(const torch::Tensor& x) const override {
        PYBIND11_OVERRIDE_PURE(torch::Tensor, LinOp, forward, x);
    }

    torch::Tensor adjoint(const torch::Tensor& x) const override {
        PYBIND11_OVERRIDE_PURE(torch::Tensor, LinOp, adjoint, x);
    }

    torch::Tensor normal(const torch::Tensor& x) const override {
        PYBIND11_OVERRIDE(torch::Tensor, LinOp, normal, x);
    }
};

class PyProxOp : public ProxOp {
public:
    using ProxOp::ProxOp;

    torch::Tensor operator()(double tau,
                             const torch::Tensor& x) const override {
        PYBIND11_OVERRIDE_PURE(torch::Tensor, ProxOp, operator(), tau, x);
    }
};

class PySolver : public Solver {
public:
    using Solver::Solver;

    torch::Tensor run(
        const torch::Tensor& y,
        std::optional<torch::Tensor> x0 = std::nullopt) const override {
        PYBIND11_OVERRIDE_PURE(torch::Tensor, Solver, run, y, x0);
    }
};

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_mrlang_C, m) {
    m.doc() = "mrlang C++ core — pybind11 bindings";

    // ===================================================================
    // Submodule: linop
    // ===================================================================
    auto m_linop = m.def_submodule("linop", "Linear operators");

    // --- LinOp base (trampoline for Python subclassing) ---
    py::class_<LinOp, PyLinOp, std::shared_ptr<LinOp>>(m_linop, "LinOp")
        .def(py::init<>())
        .def("forward", &LinOp::forward, py::arg("x"))
        .def("adjoint", &LinOp::adjoint, py::arg("x"))
        .def("normal", &LinOp::normal, py::arg("x"))
        // Operator algebra via Python dunder methods
        .def_property_readonly("H", [](const std::shared_ptr<LinOp>& self) {
            return adjoint_op(self);
        })
        .def("__matmul__", [](const std::shared_ptr<LinOp>& self,
                              const std::shared_ptr<LinOp>& other) {
            return compose_op(self, other);
        }, py::arg("other"))
        .def("__add__", [](const std::shared_ptr<LinOp>& self,
                           const std::shared_ptr<LinOp>& other) {
            return sum_op(self, other);
        }, py::arg("other"))
        .def("__mul__", [](const std::shared_ptr<LinOp>& self, double s) {
            return scale_op(self, s);
        }, py::arg("scalar"))
        .def("__rmul__", [](const std::shared_ptr<LinOp>& self, double s) {
            return scale_op(self, s);
        }, py::arg("scalar"));

    // --- AdjointLinOp ---
    py::class_<AdjointLinOp, LinOp, std::shared_ptr<AdjointLinOp>>(
        m_linop, "AdjointLinOp")
        .def(py::init<LinOpPtr>(), py::arg("op"))
        .def("forward", &AdjointLinOp::forward, py::arg("x"))
        .def("adjoint", &AdjointLinOp::adjoint, py::arg("x"))
        .def("normal", &AdjointLinOp::normal, py::arg("x"));

    // --- ComposeLinOp ---
    py::class_<ComposeLinOp, LinOp, std::shared_ptr<ComposeLinOp>>(
        m_linop, "ComposeLinOp")
        .def(py::init<LinOpPtr, LinOpPtr>(), py::arg("a"), py::arg("b"))
        .def("forward", &ComposeLinOp::forward, py::arg("x"))
        .def("adjoint", &ComposeLinOp::adjoint, py::arg("x"));

    // --- SumLinOp ---
    py::class_<SumLinOp, LinOp, std::shared_ptr<SumLinOp>>(
        m_linop, "SumLinOp")
        .def(py::init<LinOpPtr, LinOpPtr>(), py::arg("a"), py::arg("b"))
        .def("forward", &SumLinOp::forward, py::arg("x"))
        .def("adjoint", &SumLinOp::adjoint, py::arg("x"));

    // --- ScaledLinOp ---
    py::class_<ScaledLinOp, LinOp, std::shared_ptr<ScaledLinOp>>(
        m_linop, "ScaledLinOp")
        .def(py::init<LinOpPtr, double>(), py::arg("op"), py::arg("alpha"))
        .def("forward", &ScaledLinOp::forward, py::arg("x"))
        .def("adjoint", &ScaledLinOp::adjoint, py::arg("x"))
        .def("normal", &ScaledLinOp::normal, py::arg("x"));

    // --- Factory functions ---
    m_linop.def("adjoint_op", &adjoint_op, py::arg("op"));
    m_linop.def("compose_op", &compose_op, py::arg("a"), py::arg("b"));
    m_linop.def("sum_op", &sum_op, py::arg("a"), py::arg("b"));
    m_linop.def("scale_op", &scale_op, py::arg("op"), py::arg("alpha"));

    // ===================================================================
    // Submodule: basic_ops
    // ===================================================================
    auto m_basic = m.def_submodule("basic_ops", "Concrete linear operators");

    // --- Identity ---
    py::class_<Identity, LinOp, std::shared_ptr<Identity>>(m_basic, "Identity")
        .def(py::init<>())
        .def("forward", &Identity::forward, py::arg("x"))
        .def("adjoint", &Identity::adjoint, py::arg("x"))
        .def("normal", &Identity::normal, py::arg("x"));

    // --- Diagonal ---
    py::class_<Diagonal, LinOp, std::shared_ptr<Diagonal>>(
        m_basic, "Diagonal")
        .def(py::init<torch::Tensor>(), py::arg("d"))
        .def("forward", &Diagonal::forward, py::arg("x"))
        .def("adjoint", &Diagonal::adjoint, py::arg("x"))
        .def("normal", &Diagonal::normal, py::arg("x"))
        .def("diag", &Diagonal::diag);

    // --- Scaling ---
    py::class_<Scaling, LinOp, std::shared_ptr<Scaling>>(m_basic, "Scaling")
        .def(py::init<double>(), py::arg("alpha"))
        .def("forward", &Scaling::forward, py::arg("x"))
        .def("adjoint", &Scaling::adjoint, py::arg("x"))
        .def("normal", &Scaling::normal, py::arg("x"))
        .def("alpha", &Scaling::alpha);

    // --- Masking ---
    py::class_<Masking, LinOp, std::shared_ptr<Masking>>(m_basic, "Masking")
        .def(py::init<torch::Tensor>(), py::arg("mask"))
        .def("forward", &Masking::forward, py::arg("x"))
        .def("adjoint", &Masking::adjoint, py::arg("x"))
        .def("normal", &Masking::normal, py::arg("x"))
        .def("mask", &Masking::mask);

    // --- Zero ---
    py::class_<Zero, LinOp, std::shared_ptr<Zero>>(m_basic, "Zero")
        .def(py::init<std::vector<int64_t>, std::vector<int64_t>>(),
             py::arg("shape_in"), py::arg("shape_out"))
        .def("forward", &Zero::forward, py::arg("x"))
        .def("adjoint", &Zero::adjoint, py::arg("x"))
        .def("normal", &Zero::normal, py::arg("x"));

    // --- Stack ---
    py::class_<Stack, LinOp, std::shared_ptr<Stack>>(m_basic, "Stack")
        .def(py::init<std::vector<LinOpPtr>, int64_t>(),
             py::arg("ops"), py::arg("axis") = 0)
        .def("forward", &Stack::forward, py::arg("x"))
        .def("adjoint", &Stack::adjoint, py::arg("x"))
        .def("ops", &Stack::ops)
        .def("axis", &Stack::axis);

    // --- Concat ---
    py::class_<Concat, LinOp, std::shared_ptr<Concat>>(m_basic, "Concat")
        .def(py::init<std::vector<LinOpPtr>, std::vector<int64_t>, int64_t>(),
             py::arg("ops"), py::arg("splits"), py::arg("axis") = 0)
        .def("forward", &Concat::forward, py::arg("x"))
        .def("adjoint", &Concat::adjoint, py::arg("x"))
        .def("ops", &Concat::ops)
        .def("splits", &Concat::splits)
        .def("axis", &Concat::axis);

    // --- BlockDiag ---
    py::class_<BlockDiag, LinOp, std::shared_ptr<BlockDiag>>(
        m_basic, "BlockDiag")
        .def(py::init<std::vector<LinOpPtr>, std::vector<int64_t>, int64_t>(),
             py::arg("ops"), py::arg("splits"), py::arg("axis") = 0)
        .def("forward", &BlockDiag::forward, py::arg("x"))
        .def("adjoint", &BlockDiag::adjoint, py::arg("x"))
        .def("ops", &BlockDiag::ops)
        .def("splits", &BlockDiag::splits)
        .def("axis", &BlockDiag::axis);

    // ===================================================================
    // Submodule: prox
    // ===================================================================
    auto m_prox = m.def_submodule("prox", "Proximal operators");

    // --- ProxOp base (trampoline for Python subclassing) ---
    py::class_<ProxOp, PyProxOp, std::shared_ptr<ProxOp>>(m_prox, "ProxOp")
        .def(py::init<>())
        .def("__call__", &ProxOp::operator(), py::arg("tau"), py::arg("x"));

    // --- L1Prox ---
    py::class_<L1Prox, ProxOp, std::shared_ptr<L1Prox>>(m_prox, "L1Prox")
        .def(py::init<double>(), py::arg("lamda"))
        .def("__call__", &L1Prox::operator(), py::arg("tau"), py::arg("x"))
        .def("lamda", &L1Prox::lamda);

    // --- L2Prox ---
    py::class_<L2Prox, ProxOp, std::shared_ptr<L2Prox>>(m_prox, "L2Prox")
        .def(py::init<double>(), py::arg("lamda"))
        .def("__call__", &L2Prox::operator(), py::arg("tau"), py::arg("x"))
        .def("lamda", &L2Prox::lamda);

    // ===================================================================
    // Submodule: solvers
    // ===================================================================
    auto m_solvers = m.def_submodule("solvers", "Iterative solvers");

    // --- RegPair ---
    py::class_<RegPair>(m_solvers, "RegPair")
        .def(py::init<double, LinOpPtr>(), py::arg("damp"), py::arg("reg"))
        .def_readwrite("damp", &RegPair::damp)
        .def_readwrite("reg", &RegPair::reg);

    // --- normalise_regs helper ---
    m_solvers.def("normalise_regs", &normalise_regs,
                  py::arg("damp"), py::arg("regs"));

    // --- Solver base (trampoline for Python subclassing) ---
    py::class_<Solver, PySolver, std::shared_ptr<Solver>>(m_solvers, "Solver")
        .def(py::init<>())
        .def("run", &Solver::run, py::arg("y"),
             py::arg("x0") = std::nullopt);

    // --- CG ---
    py::class_<CG, Solver, std::shared_ptr<CG>>(m_solvers, "CG")
        .def(py::init([](LinOpPtr A, int niter, double tol,
                         py::object damp, py::object regs) {
                 // Normalise damp: scalar -> vector
                 std::vector<double> dv;
                 if (!damp.is_none()) {
                     try { dv = damp.cast<std::vector<double>>(); }
                     catch (...) { dv = {damp.cast<double>()}; }
                 }
                 // Normalise regs: single LinOp -> vector
                 std::vector<LinOpPtr> rv;
                 if (!regs.is_none()) {
                     try { rv = regs.cast<std::vector<LinOpPtr>>(); }
                     catch (...) { rv = {regs.cast<LinOpPtr>()}; }
                 }
                 return std::make_shared<CG>(
                     std::move(A), niter, tol,
                     normalise_regs(dv, rv));
             }),
             py::arg("A"), py::arg("niter") = 50,
             py::arg("tol") = 1e-6,
             py::arg("damp") = py::none(),
             py::arg("regs") = py::none())
        .def("run", &CG::run, py::arg("y"),
             py::arg("x0") = std::nullopt)
        .def("A", &CG::A)
        .def("niter", &CG::niter)
        .def("tol", &CG::tol)
        .def("regs", &CG::regs);

    // --- LSQR ---
    py::class_<LSQR, Solver, std::shared_ptr<LSQR>>(m_solvers, "LSQR")
        .def(py::init([](LinOpPtr A, int niter, double tol,
                         py::object damp, py::object regs) {
                 std::vector<double> dv;
                 if (!damp.is_none()) {
                     try { dv = damp.cast<std::vector<double>>(); }
                     catch (...) { dv = {damp.cast<double>()}; }
                 }
                 std::vector<LinOpPtr> rv;
                 if (!regs.is_none()) {
                     try { rv = regs.cast<std::vector<LinOpPtr>>(); }
                     catch (...) { rv = {regs.cast<LinOpPtr>()}; }
                 }
                 return std::make_shared<LSQR>(
                     std::move(A), niter, tol,
                     normalise_regs(dv, rv));
             }),
             py::arg("A"), py::arg("niter") = 50,
             py::arg("tol") = 1e-6,
             py::arg("damp") = py::none(),
             py::arg("regs") = py::none())
        .def("run", &LSQR::run, py::arg("y"),
             py::arg("x0") = std::nullopt)
        .def("A", &LSQR::A)
        .def("niter", &LSQR::niter)
        .def("tol", &LSQR::tol)
        .def("regs", &LSQR::regs);

    // --- LSMR ---
    py::class_<LSMR, Solver, std::shared_ptr<LSMR>>(m_solvers, "LSMR")
        .def(py::init([](LinOpPtr A, int niter, double tol,
                         py::object damp, py::object regs) {
                 std::vector<double> dv;
                 if (!damp.is_none()) {
                     try { dv = damp.cast<std::vector<double>>(); }
                     catch (...) { dv = {damp.cast<double>()}; }
                 }
                 std::vector<LinOpPtr> rv;
                 if (!regs.is_none()) {
                     try { rv = regs.cast<std::vector<LinOpPtr>>(); }
                     catch (...) { rv = {regs.cast<LinOpPtr>()}; }
                 }
                 return std::make_shared<LSMR>(
                     std::move(A), niter, tol,
                     normalise_regs(dv, rv));
             }),
             py::arg("A"), py::arg("niter") = 50,
             py::arg("tol") = 1e-6,
             py::arg("damp") = py::none(),
             py::arg("regs") = py::none())
        .def("run", &LSMR::run, py::arg("y"),
             py::arg("x0") = std::nullopt)
        .def("A", &LSMR::A)
        .def("niter", &LSMR::niter)
        .def("tol", &LSMR::tol)
        .def("regs", &LSMR::regs);

    // --- FISTA ---
    py::class_<FISTA, Solver, std::shared_ptr<FISTA>>(m_solvers, "FISTA")
        .def(py::init<LinOpPtr, ProxOpPtr, int, double>(),
             py::arg("A"), py::arg("prox"), py::arg("niter") = 100,
             py::arg("step") = 0.0)
        .def("run", &FISTA::run, py::arg("y"),
             py::arg("x0") = std::nullopt)
        .def("A", &FISTA::A)
        .def("prox", &FISTA::prox)
        .def("niter", &FISTA::niter)
        .def("step", &FISTA::step);

    // --- PowerIteration ---
    py::class_<PowerIteration, Solver, std::shared_ptr<PowerIteration>>(
        m_solvers, "PowerIteration")
        .def(py::init<LinOpPtr, int>(),
             py::arg("A"), py::arg("niter") = 30)
        .def("run", &PowerIteration::run, py::arg("y"),
             py::arg("x0") = std::nullopt)
        .def("A", &PowerIteration::A)
        .def("niter", &PowerIteration::niter);
}
