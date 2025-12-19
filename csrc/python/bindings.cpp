#include <pybind11/pybind11.h>

#include "mrlang/linop.h"

#include "numpy.h"

namespace py = pybind11;
using namespace numpy_helpers;

PYBIND11_MODULE(_mrlang, m) {

    py::class_<mrlang::FFTLinOp, mrlang::LinOp>(m, "FFTLinOp")
        .def(py::init<size_t, size_t>())
        .def("forward", &forward_wrapper<mrlang::FFTLinOp>)
        .def("adjoint", &adjoint_wrapper<mrlang::FFTLinOp>);
}
