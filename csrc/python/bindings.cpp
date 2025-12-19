#include <pybind11/pybind11.h>

#include "mrlang/linop.h"

#include "numpy.h"

namespace py = pybind11;
using namespace numpy_helpers;

PYBIND11_MODULE(_mrlang, m) {
    py::class_<mrlang::FFTLinOp, mrlang::LinOp>(m, "FFTLinOp")
        .def(py::init<
            const std::vector<long>&,
            unsigned long,
            unsigned long,
            unsigned long,
            unsigned long,
            const std::complex<float>* ,
            unsigned long,
            const std::complex<float>*
        >(),
        py::arg("shape"),
        py::arg("flags") = 0,
        py::arg("center_flags") = 0,
        py::arg("unitary_flags") = 0,
        py::arg("pre_flag") = 0,
        py::arg("pre_diag") = nullptr,
        py::arg("post_flag") = 0,
        py::arg("post_diag") = nullptr
        )
        .def("forward", &forward_wrapper<mrlang::FFTLinOp>)
        .def("adjoint", &adjoint_wrapper<mrlang::FFTLinOp>);
}
