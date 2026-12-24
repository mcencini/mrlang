// What Python asks the planner: src/mrlang/_cost.py (runtime/common/cost.h) and
// src/mrlang/_stream.py (runtime/common/slabs.h).

#ifndef MRLANG_PYTHON_PLANNER_H
#define MRLANG_PYTHON_PLANNER_H

#include "../common/cost.h"
#include "../common/slabs.h"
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

// --- slabs --------------------------------------------------------------------------

using mrlang::slabs::Cut;

/// (kind, whether it is an adjoint, the shapes in and out, `After` without and with
/// the leading axis)
template <> struct From<mrlang::slabs::Factor> {
  static mrlang::slabs::Factor get(PyObject *o) {
    using mrlang::cost::Shape;
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {mrlang::slabs::Kind(f.at<int>(0)), f.at<bool>(1), f.at<Shape>(2),
            f.at<Shape>(3),                    f.at<int>(4),  f.at<int>(5)};
  }
};

PyTypeObject *cut_type; // set when the module is made

PyObject *cut(std::vector<mrlang::slabs::Factor> order) {
  if (PyErr_Occurred())
    return nullptr;
  auto found = mrlang::slabs::find(order);
  return found ? holder(cut_type, found.release()).release() : none();
}
PyObject *cut_places(const Cut &c) {
  return tuple(c.begin, c.end, c.first, c.last, c.count, c.sliced, c.summed).release();
}
PyObject *cut_per_entry(const Cut &c) { return object(c.per_entry()); }
PyObject *cut_zero_filled(const Cut &c) { return object(c.zero_filled()); }
PyObject *cut_volumes(const Cut &c, bool card, int64_t threads) {
  return object(c.volumes(card, threads));
}
PyObject *cut_plan(const Cut &c, bool card, int64_t threads, bool gridding, bool divides,
                   bool walks, int64_t volumes, int64_t made, int64_t weights, bool given,
                   bool locked, int64_t slab, int64_t streams, int64_t whole, int64_t target,
                   int64_t budget) {
  if (PyErr_Occurred())
    return nullptr;
  const auto s = c.plan({card, threads, gridding, divides, walks, volumes, made, weights, given,
                         locked, slab, streams, whole, target},
                        budget);
  return tuple(s.slab, s.count, s.streams, s.working, s.wanted, s.why).release();
}

PyMethodDef cut_methods[] = {
    python<cut_places>("places", "places(): the core's first factor and the one after its last, "
                                 "the same of those that take a slab, entries of the axis, "
                                 "whether the input is sliced and the output summed"),
    python<cut_per_entry>("per_entry", "per_entry(): elements of the largest array of a slab of "
                                       "one"),
    python<cut_zero_filled>("zero_filled", "zero_filled(): whether it is such a convolution"),
    python<cut_volumes>("volumes", "volumes(card, threads): bytes its line kernel holds"),
    python<cut_plan>("plan", "plan(card, threads, gridding, divides, walks, volumes, made, "
                             "weights, given, locked, slab, streams, whole, target, budget): "
                             "entries of a slab, slabs, streams, bytes, bytes wanted, why"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot cut_slots[] = {
    {Py_tp_doc, const_cast<char *>("The part of a product that goes slab by slab.")},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Cut>)},
    {Py_tp_methods, cut_methods},
    {0, nullptr}};

PyType_Spec cut_spec = {"mrlang_call.Cut", sizeof(Holder<Cut>), 0, Py_TPFLAGS_DEFAULT, cut_slots};

} // namespace

#endif
