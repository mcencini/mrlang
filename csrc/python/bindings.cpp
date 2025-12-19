#include <pybind11/pybind11.h>

#include "mrlang/linop.h"

namespace py = pybind11;

PYBIND11_MODULE(_mrlang, m) {
    py::class_<mrlang::FFTLinOp, mrlang::LinOp>(m, "FFTLinOp")
        .def(py::init<>())
        .def("forward", &mrlang::FFTLinOp::forward)
        .def("adjoint", &mrlang::FFTLinOp::adjoint);
}
