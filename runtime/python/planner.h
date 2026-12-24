// What Python asks the planner (runtime/common/cost.h): src/mrlang/_cost.py.

#ifndef MRLANG_PYTHON_PLANNER_H
#define MRLANG_PYTHON_PLANNER_H

#include "../common/cost.h"
#include "arguments.h"
#include "list.h" // object()

namespace {

/// "torch" and "mkl" are oneMKL, "built-in" is DUCC0 (_runtime.fft_library).
template <> struct From<mrlang::cost::Library> {
  static mrlang::cost::Library get(PyObject *o) {
    auto is = [o](const char *name) { return PyUnicode_CompareWithASCIIString(o, name) == 0; };
    using L = mrlang::cost::Library;
    return is("torch") || is("mkl") ? L::OneMkl : is("built-in") ? L::BuiltIn : L::Other;
  }
};

/// A function of sizes and numbers with its answer as an object.
template <auto F> struct Answer;
template <class R, class... A, R (*F)(A...)> struct Answer<F> {
  static PyObject *get(std::decay_t<A>... a) {
    return PyErr_Occurred() ? nullptr : object(F(std::move(a)...));
  }
};
template <auto F> PyMethodDef answers(const char *name, const char *doc) {
  return python<Answer<F>::get>(name, doc);
}

} // namespace

#endif
