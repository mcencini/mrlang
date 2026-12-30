// The choice of a least-squares solver (runtime/common/choice.h) as Python asks for it:
// src/mrlang/_least_squares.py and _tune_least_squares.py.

#ifndef MRLANG_PYTHON_CHOICE_H
#define MRLANG_PYTHON_CHOICE_H

#include "../common/choice.h"
#include "arguments.h"
#include "list.h" // object()

namespace {

namespace choice = mrlang::choice;

/// A text as it is, or empty for None.
template <> struct From<std::string> {
  static std::string get(PyObject *o) {
    if (o == Py_None)
      return {};
    Ref bytes(PyUnicode_AsUTF8String(o));
    const char *at = bytes ? PyBytes_AsString(bytes.get()) : nullptr;
    return at ? at : "";
  }
};
/// The method's number.
struct Name {
  int method;
};
template <> struct From<Name> {
  static Name get(PyObject *o) {
    for (int m = 0; m < choice::METHODS; ++m)
      if (PyUnicode_CompareWithASCIIString(o, choice::name(m)) == 0)
        return {m};
    PyErr_SetObject(PyExc_KeyError, o);
    return {0};
  }
};
/// (image, data, normal, implicit, card, cap or negative, why not direct or None)
template <> struct From<choice::Problem> {
  static choice::Problem get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {t.at<int64_t>(0), t.at<int64_t>(1), t.at<bool>(2),       t.at<bool>(3),
            t.at<bool>(4),    t.at<int64_t>(5), t.at<std::string>(6)};
  }
};
/// (method, check, times): what a pick looks at.
template <> struct From<choice::Trial> {
  static choice::Trial get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    choice::Trial out{t.at<Name>(0).method, t.at<int64_t>(1), {}};
    out.times = t.at<std::vector<int64_t>>(2);
    return out;
  }
};

PyObject *choice_sizes(int64_t image, int64_t data, bool both) {
  if (PyErr_Occurred())
    return nullptr;
  const choice::Sizes s(image, data, both);
  return tuple(s.of[choice::LSMR], s.of[choice::LSQR], s.of[choice::CG]).release();
}

PyObject *choice_iterative(choice::Problem p) {
  if (PyErr_Occurred())
    return nullptr;
  const choice::Chosen c = choice::iterative(p);
  return tuple(choice::name(c.method), c.reason).release();
}

/// Null with MemoryError where no method is eligible.
bool admitted(const choice::Admitted &a) {
  if (!a.any())
    PyErr_SetString(PyExc_MemoryError, "no eligible solver fits max_state_bytes");
  return a.any();
}

PyObject *choice_admit(choice::Problem p) {
  if (PyErr_Occurred())
    return nullptr;
  const choice::Admitted a = choice::admit(p);
  if (!admitted(a))
    return nullptr;
  const std::vector<std::string> why(a.refused, a.refused + choice::METHODS);
  return tuple(why, choice::name(a.baseline)).release();
}

PyObject *choice_pick(std::vector<choice::Trial> trials, Name baseline, int64_t check) {
  if (PyErr_Occurred())
    return nullptr;
  const choice::Picked p = choice::pick(trials, baseline.method, check);
  return tuple(p.index, p.reason).release();
}

/// Python's side of a tuning.
struct Asking {
  PyObject *solver, *memory, *ticks; // the last two may be None
  bool bad = false;

  bool failed() const { return bad; }
  int64_t number(PyObject *f, PyObject *argument) {
    Ref got(PyObject_CallFunctionObjArgs(f, argument, nullptr));
    const int64_t n = got ? PyLong_AsLongLong(got.get()) : -1;
    bad |= PyErr_Occurred() != nullptr;
    return n;
  }
  int64_t clock() {
    using namespace std::chrono;
    if (ticks == Py_None)
      return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    return bad ? 0 : number(ticks, nullptr);
  }
  int64_t held() { return memory == Py_None || bad ? 0 : number(memory, Py_True); }
  int64_t most() { return memory == Py_None || bad ? -1 : number(memory, Py_False); }
  /// solver(method, check, sample, back): (steps, relative residual), or why it fails.
  bool solve(int method, int64_t check, int sample, bool back, choice::Solved &out) {
    if (bad)
      return false;
    Ref with = tuple(choice::name(method), check, sample, back);
    Ref got(with ? PyObject_CallObject(solver, with.get()) : nullptr);
    if (got && PyUnicode_Check(got.get())) {
      out.refused = From<std::string>::get(got.get());
    } else if (got) {
      const Tuple t = From<Tuple>::get(got.get());
      if (!PyErr_Occurred())
        out.steps = t.at<int64_t>(0), out.residual = t.at<double>(1);
    }
    bad = PyErr_Occurred() != nullptr;
    return !bad;
  }
};

/// tune(problem, check, adaptive, rounds, samples, solve, memory, clock): the trials, which
/// of them structure picks, which won (or negative) and why, and the ns that all took.
PyObject *choice_tune(choice::Problem p, int64_t check, bool adaptive, int rounds, int samples,
                      PyObject *solve, PyObject *memory, PyObject *clock) {
  if (PyErr_Occurred())
    return nullptr;
  const choice::Admitted a = choice::admit(p);
  if (!admitted(a))
    return nullptr;
  Asking on{solve, memory, clock};
  choice::Tuned out{};
  if (!choice::tune(on, p, a, {check, adaptive, rounds, samples}, out) || on.failed())
    return nullptr;
  Ref trials = mapped(out.trials, [](const choice::Trial &t) {
    return tuple(choice::name(t.method), t.times, t.steps, t.residuals,
                 t.valid() ? Ref(none()) : Ref(object(t.refused)), t.check, t.back_steps,
                 t.back_residuals, t.peak < 0 ? Ref(none()) : Ref(object(t.peak)));
  });
  return tuple(std::move(trials), out.baseline, out.picked.index, out.picked.reason, out.elapsed)
      .release();
}

} // namespace

#endif
