// The list of a step (runtime/common/list.h) as Python writes it, one operation
// at a time, and what comes of it: src/mrlang/_tape.py.

#ifndef MRLANG_PYTHON_LIST_H
#define MRLANG_PYTHON_LIST_H

#include <algorithm>
#include <string>

#include "../common/list.h"
#include "arguments.h"

namespace {

using mrlang::list::Compiled;
using mrlang::list::Flags;
using mrlang::list::Node;
using mrlang::list::Step;
constexpr int NONE = mrlang::list::NONE;

// --- to Python ----------------------------------------------------------------------

PyObject *object(double v) { return PyFloat_FromDouble(v); }
PyObject *object(int v) { return PyLong_FromLong(v); }
PyObject *object(int64_t v) { return PyLong_FromLongLong(v); }
PyObject *object(bool v) { return PyBool_FromLong(v); }
PyObject *object(const char *v) { return PyUnicode_FromString(v); }
PyObject *object(const std::string &v) {
  return PyUnicode_FromStringAndSize(v.data(), Py_ssize_t(v.size()));
}
PyObject *object(void *v) { return PyLong_FromVoidPtr(v); }
PyObject *object(Ref v) { return v.release(); }
template <class A, class B> PyObject *object(const std::pair<A, B> &v);
template <class T> PyObject *object(const std::vector<T> &v);

/// A tuple of these; null, with an exception, if one failed.
template <class... T> Ref tuple(T &&...v) {
  Ref all(PyTuple_New(sizeof...(T)));
  Py_ssize_t i = 0;
  auto put = [&](PyObject *item) {
    if (!item || !all || PyTuple_SetItem(all.get(), i++, item))
      all = Ref();
  };
  (put(object(std::forward<T>(v))), ...);
  return all;
}
template <class A, class B> PyObject *object(const std::pair<A, B> &v) {
  return tuple(v.first, v.second).release();
}
template <class T, class F> Ref mapped(const std::vector<T> &v, F f) {
  Ref all(PyTuple_New(Py_ssize_t(v.size())));
  for (std::size_t i = 0; all && i < v.size(); ++i) {
    PyObject *item = object(f(v[i]));
    if (!item || PyTuple_SetItem(all.get(), Py_ssize_t(i), item))
      return Ref();
  }
  return all;
}
template <class T> PyObject *object(const std::vector<T> &v) {
  return mapped(v, [](const T &item) -> const T & { return item; }).release();
}

// --- from Python --------------------------------------------------------------------

/// A coefficient: (factor, scalar or -1)
template <> struct From<mrlang::list::Coefficient> {
  static mrlang::list::Coefficient get(PyObject *o) {
    const Tuple given = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    mrlang::list::Coefficient c{given.at<double>(0), {}};
    if (const int k = given.at<int>(1); k >= 0)
      c.scalars.push_back(k);
    return c;
  }
};
/// A term: (factor, scalar or -1, array)
template <> struct From<mrlang::list::Term> {
  static mrlang::list::Term get(PyObject *o) {
    return {From<mrlang::list::Coefficient>::get(o), PyErr_Occurred() ? 0 : Tuple{o}.at<int>(2)};
  }
};

/// Whether these are arrays of the step.
bool known(const Step &step, const std::vector<int> &arrays) {
  for (int v : arrays)
    if (!PyErr_Occurred() && (v < 0 || v >= int(step.shapes.size())))
      PyErr_Format(PyExc_ValueError, "no array %d", v);
  return !PyErr_Occurred();
}
bool sized(const char *what, std::size_t given, std::size_t wanted) {
  if (!PyErr_Occurred() && given != wanted)
    PyErr_Format(PyExc_ValueError, "%zu flags for %zu %s", given, wanted, what);
  return !PyErr_Occurred();
}

// --- a step -------------------------------------------------------------------------

PyTypeObject *compiled_type; // set when the module is made

PyObject *step_new(PyTypeObject *type, PyObject *, PyObject *) {
  return holder(type, new Step).release();
}

PyObject *step_array(Step &step, mrlang::list::Shape shape) {
  return PyErr_Occurred() ? nullptr : object(step.array(std::move(shape)));
}

PyObject *step_add(Step &step, int kind, mrlang::list::Terms source, int what,
                   mrlang::list::Coefficient t, int part, mrlang::list::Shape shape, bool dual) {
  std::vector<int> reads;
  for (const auto &term : source)
    reads.push_back(term.v);
  if (!known(step, reads))
    return nullptr;
  Node n;
  n.kind = kind;
  n.source = std::move(source);
  n.what = what;
  n.t = std::move(t);
  n.part = part;
  n.out = step.array(shape);
  if (dual)
    n.dual = step.array(std::move(shape));
  if (kind == mrlang_solvers::SUM || kind == mrlang_solvers::SHRINK ||
      kind == mrlang_solvers::CLAMP || kind == mrlang_solvers::LEAP)
    n.across = 0;
  step.nodes.push_back(std::move(n));
  return object(step.nodes.back().out);
}

/// The solve that was added last begins at x0, or the proximal step ends near it.
PyObject *step_start(Step &step, int x0) {
  if (!known(step, {x0}))
    return nullptr;
  step.nodes.back().start = x0;
  return none();
}
/// And knows e = b - K x0.  The number of the residual it ends with.
PyObject *step_resume(Step &step, int e, int b) {
  if (!known(step, {e, b}))
    return nullptr;
  Node &n = step.nodes.back();
  n.known = mrlang::list::Known::Both;
  n.e = e;
  n.b = b;
  n.dual = step.array(mrlang::list::Shape(step.shapes[n.out]));
  return object(n.dual);
}

/// The operation that was added last runs in some turns only, see `When`, and writes
/// into array `out` if that is one.
PyObject *step_when(Step &step, int when, int out) {
  if (out != NONE && !known(step, {out}))
    return nullptr;
  step.nodes.back().when = when;
  if (out != NONE) {
    step.nodes.back().out = out;
    step.shapes.pop_back(); // the one it had
  }
  return none();
}
/// Number k is the square of the norm of a combination, as one of the turns has it.
PyObject *step_square(Step &step, mrlang::list::Terms source, int k, int when) {
  for (const auto &term : source)
    if (!known(step, {term.v}))
      return nullptr;
  Node n;
  n.kind = mrlang_solvers::SQUARE;
  n.source = std::move(source);
  n.learned = k;
  n.by = 1;
  n.across = 0;
  n.when = when;
  step.nodes.push_back(std::move(n));
  step.measured = std::max(step.measured, k + 1);
  return none();
}

PyObject *step_measure(Step &step, int v, int k) {
  if (!known(step, {v}))
    return nullptr;
  step.measure(v, k);
  return none();
}

/// Everything that was said about the operations and arrays, as bytes: equal for
/// lists that are, if what their operators' numbers stand for is.
PyObject *step_key(const Step &step) {
  std::vector<int64_t> w;
  auto number = [&](double v) {
    static_assert(sizeof(double) == sizeof(int64_t));
    w.push_back(0);
    std::copy_n(reinterpret_cast<const char *>(&v), sizeof v, reinterpret_cast<char *>(&w.back()));
  };
  auto coefficient = [&](const mrlang::list::Coefficient &c) {
    number(c.factor);
    w.push_back(int64_t(c.scalars.size()));
    w.insert(w.end(), c.scalars.begin(), c.scalars.end());
  };
  w.push_back(int64_t(step.shapes.size()));
  for (const auto &shape : step.shapes) {
    w.push_back(int64_t(shape.size()));
    w.insert(w.end(), shape.begin(), shape.end());
  }
  for (const Node &n : step.nodes) {
    w.insert(w.end(), {n.kind, n.out, n.dual, n.what, n.part, n.start, n.e, n.b, n.learned});
    coefficient(n.t);
    w.push_back(int64_t(n.source.size()));
    for (const auto &term : n.source) {
      coefficient(term.c);
      w.push_back(term.v);
    }
  }
  return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(w.data()),
                                   Py_ssize_t(w.size() * sizeof(int64_t)));
}

mrlang::list::What &described(Step &step, int what) {
  if (what >= int(step.whats.size()))
    step.whats.resize(what + 1);
  return step.whats[what];
}

PyObject *step_near(Step &step, int what, mrlang::list::Shape image, mrlang::list::Shape result,
                    int axes, bool plain, bool back, Address grid) {
  if (PyErr_Occurred())
    return nullptr;
  auto &w = described(step, what);
  w.image = std::move(image);
  w.result = std::move(result);
  w.axes = axes;
  w.plain = plain;
  w.back = back;
  w.grid = static_cast<const mrlang_solvers::Grid *>(grid.at);
  return none();
}
PyObject *step_shrinkage(Step &step, int what, Address first, Address second, int64_t split,
                         double ratio, Address point, Address beyond, double unit,
                         double further) {
  if (PyErr_Occurred())
    return nullptr;
  auto &w = described(step, what);
  w.first = static_cast<const mrlang_solvers::Layout *>(first.at);
  w.second = static_cast<const mrlang_solvers::Layout *>(second.at);
  w.split = split;
  w.ratio = ratio;
  w.point = point.at;
  w.beyond = beyond.at;
  w.unit = unit;
  w.further = further;
  return none();
}
PyObject *step_system(Step &step, int what, int identities, std::vector<int> terms, double tol,
                      double drop, int64_t iters, bool apart) {
  if (PyErr_Occurred())
    return nullptr;
  auto &w = described(step, what);
  w.identities = identities;
  w.terms = std::move(terms);
  w.tol = tol;
  w.drop = drop;
  w.iters = iters;
  w.apart = apart;
  return none();
}

PyObject *step_real(Step &step, int what, int real) {
  if (PyErr_Occurred())
    return nullptr;
  described(step, what).real = real;
  return none();
}

PyObject *step_mixes(Step &step, int what, int64_t across) {
  if (PyErr_Occurred())
    return nullptr;
  described(step, what).across = uint32_t(across);
  return none();
}

PyObject *step_proximal(Step &step, int what, mrlang::list::Shape room,
                        mrlang::list::Shape behind) {
  if (PyErr_Occurred())
    return nullptr;
  auto &w = described(step, what);
  w.room = std::move(room);
  w.behind = std::move(behind);
  return none();
}

PyObject *step_results(Step &step) {
  step.results = true;
  return none();
}

/// The inputs' numbers.
PyObject *step_finish(Step &step, std::vector<int> outputs, Flags learned, int constant,
                      bool card) {
  if (!known(step, outputs))
    return nullptr;
  int whats = 0;
  for (const Node &n : step.nodes)
    whats = std::max(whats, n.what + 1);
  if (whats)
    described(step, whats - 1);
  step.finish(std::move(outputs), learned, constant, card);
  return object(step.inputs);
}

/// What the step keeps for its gradient: arrays, or ((factor, array), ...)
PyObject *step_saved(Step &step, Flags needs) {
  if (!sized("inputs", needs.size(), step.inputs.size()))
    return nullptr;
  return mapped(step.saved(needs),
                [](const mrlang::list::Kept &k) {
                  return Ref(k.v == NONE ? object(k.terms) : object(k.v));
                })
      .release();
}

PyObject *step_forward(Step &step, PyObject *needs, Flags lent, Flags reads) {
  const bool any = needs != Py_None;
  const Flags wants = any ? From<Flags>::get(needs) : Flags(step.inputs.size());
  if (!sized("inputs", wants.size(), step.inputs.size()) ||
      !sized("inputs", lent.size(), step.inputs.size()) ||
      !sized("outputs", reads.size(), step.outputs.size()))
    return nullptr;
  const auto saved = any ? step.saved(wants) : std::vector<mrlang::list::Kept>{};
  return holder(compiled_type, step.forward(saved, lent, reads)).release();
}

PyObject *recurrence(int64_t steps, PyObject *initial, PyObject *step, PyObject *last) {
  if (PyErr_Occurred())
    return nullptr;
  auto result = Step::recurrence(steps, Ref::borrowed(initial), [&](const Ref &carry, bool end) {
    return Ref(PyObject_CallFunctionObjArgs(end ? last : step, carry.get(), nullptr));
  });
  return result.release();
}

PyObject *walk_blocks(int64_t n, int64_t width, int64_t wide, mrlang::list::Shape shifts,
                      int64_t first, int64_t last, PyObject *run) {
  if (PyErr_Occurred())
    return nullptr;
  Step::Wavefront wave{n, width, wide, std::move(shifts)};
  auto peak = wave.walk(first, last, [&](int kind, int64_t i, const auto &places) {
    if (run == Py_None)
      return true;
    Ref args = tuple(kind, i, places);
    Ref result(args ? PyObject_CallObject(run, args.get()) : nullptr);
    return bool(result);
  });
  return PyErr_Occurred() ? nullptr : tuple(peak.places, peak.arrays).release();
}

PyObject *block_passes(int64_t n, int64_t width, int64_t wide, mrlang::list::Shape shifts,
                       int64_t room) {
  if (PyErr_Occurred())
    return nullptr;
  return object(Step::Wavefront{n, width, wide, std::move(shifts)}.passes(room));
}

PyObject *visit_parts(int64_t count, int64_t width, int64_t copies, bool reuse, PyObject *run) {
  if (PyErr_Occurred())
    return nullptr;
  const bool ok = Step::visitParts(count, width, copies, reuse,
      [&](int64_t at, int64_t owned, int64_t i) {
        Ref args = tuple(at, owned, i);
        Ref result(args ? PyObject_CallObject(run, args.get()) : nullptr);
        return bool(result);
      });
  return ok ? none() : nullptr;
}

PyObject *separate_frames(mrlang::list::Shape image, mrlang::list::Shape shape,
                          mrlang::list::Shape stride, int at) {
  if (PyErr_Occurred())
    return nullptr;
  const auto f = Step::separate(image, shape, stride, at);
  if (f.axes.empty())
    return none();
  return tuple(f.axes, f.image, f.stride, f.at).release();
}

PyObject *frame_layout(mrlang::list::Shape shape, mrlang::list::Shape stride, int at,
                       int64_t size) {
  if (PyErr_Occurred())
    return nullptr;
  const auto tile = Step::frames(shape, stride, at, size);
  if (tile.image.empty())
    return none();
  return tuple(tile.image, tile.stride, tile.near).release();
}

/// Apply once, after finish and before repeated, on an otherwise unpublished step.
PyObject *step_by_places(Step &step, std::vector<int> order, int64_t size) {
  if (PyErr_Occurred())
    return nullptr;
  const auto tile = step.by_places(order, size);
  if (tile.image.empty())
    return none();
  return tuple(tile.image, tile.shape, tile.stride, tile.near).release();
}

/// When given strides, the first axis is that of the frames, at `at` in the
/// operator of a batch. `local` allows a solve whose reductions are for that part.
PyObject *step_by_parts(Step &step, std::vector<int> order, int64_t size,
                        mrlang::list::Shape strides, int at, bool local) {
  if (PyErr_Occurred())
    return nullptr;
  const auto tile = step.by_places(order, size, std::move(strides), at, local);
  if (tile.image.empty())
    return none();
  return tuple(tile.image, tile.shape, tile.stride, tile.near).release();
}

/// The step repeated: output i is input `state[i]` of the next one.
PyObject *step_repeated(Step &step, std::vector<int> state, bool tested, Flags mixed, bool rough,
                        bool image) {
  if (!known(step, state) || !sized("outputs", state.size(), step.outputs.size()) ||
      (!mixed.empty() && !sized("outputs", mixed.size(), step.outputs.size())))
    return nullptr;
  return holder(compiled_type, step.repeated(state, tested, mixed, rough, image)).release();
}

/// (the list, which of `saved(needs)` it reads, by input that needs a gradient
/// which output that is or -1)
PyObject *step_backward(Step &step, Flags needs, Flags some, Flags given, Flags lent, bool fresh,
                        Flags packed, Flags rough) {
  if (!sized("inputs", needs.size(), step.inputs.size()) ||
      !sized("inputs", some.size(), step.inputs.size()) ||
      !sized("outputs", given.size(), step.outputs.size()) ||
      !sized("arrays", packed.size(), step.saved(needs).size()))
    return nullptr;
  const auto grads = std::size_t(std::count_if(given.begin(), given.end(), [](char g) { return g; }));
  if (!sized("gradients", rough.size(), grads))
    return nullptr;
  if (std::count(rough.begin(), rough.end(), 0) != std::ptrdiff_t(grads))
    lent.resize(grads);
  for (std::size_t i = 0; i < grads; ++i)
    if (rough[i])
      lent[i] = Compiled::ROUGH;
  auto made = step.backward(needs, some, given, lent, fresh, packed);
  Ref list = holder(compiled_type, made.list);
  return list ? tuple(std::move(list), made.wants, made.places).release() : nullptr;
}

/// (the list, which of `saved(needs)` it reads, by output which of its own that is or -1)
PyObject *step_tangent(Step &step, Flags needs, Flags moved, Flags lent) {
  if (!sized("inputs", needs.size(), step.inputs.size()) ||
      !sized("inputs", moved.size(), step.inputs.size()))
    return nullptr;
  auto made = step.tangent(needs, moved, lent);
  Ref list = holder(compiled_type, made.list);
  return list ? tuple(std::move(list), made.wants, made.places).release() : nullptr;
}

/// (the list that iterates the transpose, which of `saved(needs)` it reads)
PyObject *step_adjoint(Step &step, Flags needs, Flags some, std::vector<int> after,
                       Flags first, bool mixed, bool rough) {
  if (!sized("inputs", needs.size(), step.inputs.size()) ||
      !sized("inputs", some.size(), step.inputs.size()))
    return nullptr;
  auto made = step.adjoint(needs, some, after, first, mixed, rough);
  Ref list = holder(compiled_type, made.list);
  return list ? tuple(std::move(list), made.wants).release() : nullptr;
}

/// The passes, to look at: (kind, what, the arrays read, the coefficients, the
/// arrays written and their shapes) of each
PyObject *step_passes(const Step &step, std::vector<int> keep, std::vector<double> values) {
  if (!known(step, keep))
    return nullptr;
  auto shapes = step.shapes;
  const auto nodes = mrlang::list::simplified(step.nodes, keep, shapes);
  return mapped(nodes,
                [&](const Node &n) {
                  std::vector<int> reads, writes;
                  std::vector<mrlang::list::Shape> shapes;
                  std::vector<double> c;
                  n.reads([&](int v) { reads.push_back(v); });
                  n.writes([&](int v) {
                    writes.push_back(v);
                    shapes.push_back(step.shapes[v]);
                  });
                  for (const auto &term : n.source)
                    c.push_back(term.c.value(values));
                  return tuple(int(n.kind), n.what, reads, c, writes, shapes);
                })
      .release();
}

PyMethodDef step_methods[] = {
    python<step_array>("array", "array(shape): the number of a new array"),
    python<step_add>("add", "add(kind, terms, what, t, part, shape, dual): the number of the "
                            "array it makes; a dual has the next one"),
    python<step_start>("start", "start(x0): of the solve or proximal step that was added last"),
    python<step_resume>("resume", "resume(e, b): the same solve's; its last residual's number"),
    python<step_measure>("measure",
                         "measure(v, k): adds the square of an array's norm to number k"),
    python<step_when>("when", "when(when, out): the turns the last operation is of, and what "
                              "it writes into or -1"),
    python<step_square>("square", "square(terms, k, when): number k is the square of the norm of "
                                  "a sum"),
    python<step_key>("key", "key(): what was added, as bytes"),
    python<step_near>("near", "near(what, image, result, axes, plain, back, grid): a pass over "
                              "neighbours"),
    python<step_shrinkage>("shrinkage",
                           "shrinkage(what, first, second, split, ratio, point, beyond, unit, further): "
                           "its layouts, and where it is the derivative of one"),
    python<step_system>("system", "system(what, identities, terms, tol, drop, iters, apart): "
                                  "of a solve"),
    python<step_real>("real", "real(what, real): of a solve whose solutions are real images, "
                              "what drops an imaginary part"),
    python<step_proximal>("proximal", "proximal(what, room, behind): of a proximal step, the "
                                      "shape of the array it works in, and that of its "
                                      "derivative's"),
    python<step_mixes>("mixes", "mixes(what, across): a bit for each axis of the image, the "
                                "first the lowest, along which entries depend on others"),
    python<step_results>("results", "results(): an input that a shrinkage reads is kept as "
                                    "what that makes of it"),
    python<step_finish>("finish", "finish(outputs, learned, constant, card): the inputs"),
    python<step_saved>("saved", "saved(needs): what the step keeps for its gradient"),
    python<step_forward>("forward", "forward(needs, lent, reads): the step's list, which makes those outputs "
                                    "that somebody reads"),
    python<step_by_places>("by_places",
                           "by_places(order, size): change this step to a tile and return "
                           "its image shape and carry descriptors, or None without changes"),
    python<step_by_parts>("by_parts",
                          "by_parts(order, size, stride, at, local): apply a partition to a step "
                          "whose handles were bound on the part"),
    python<step_repeated>("repeated",
                          "repeated(state, tested, mixed, rough, image): the step again and again, "
                          "whose outputs are these inputs of the next"),
    python<step_backward>("backward", "backward(needs, some, given, lent, fresh, packed, rough): its transpose, "
                                      "what that reads, and where the gradients are"),
    python<step_tangent>("tangent", "tangent(needs, moved, lent): its derivative, what that "
                                    "reads, and where the outputs' changes are"),
    python<step_adjoint>("adjoint",
                         "adjoint(needs, some, after, first, mixed, rough): the transpose again and "
                         "again, and what that reads"),
    python<step_passes>("passes", "passes(keep, values): the operations, to look at"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot step_slots[] = {{Py_tp_doc, const_cast<char *>("The operations of a step.")},
                            {Py_tp_new, reinterpret_cast<void *>(step_new)},
                            {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Step>)},
                            {Py_tp_methods, step_methods},
                            {0, nullptr}};

PyType_Spec step_spec = {"mrlang_call.Step", sizeof(Holder<Step>), 0, Py_TPFLAGS_DEFAULT,
                         step_slots};

// --- a list that runs ---------------------------------------------------------------

/// The arrays' places: their shapes; where the inputs are; where the outputs are,
/// and which input each is, or -1; the inputs that may wait, and those whose
/// memory it uses, by place among them.
PyObject *compiled_places(const Compiled &list) {
  std::vector<int> at(list.shapes.size(), NONE);
  std::vector<int> cells, spent;
  for (int i = 0; i < int(list.inputs.size()); ++i) {
    at[list.inputs[i]] = i;
    cells.push_back(list.cell[list.inputs[i]]);
    if (list.spent[list.inputs[i]])
      spent.push_back(i);
  }
  std::vector<std::vector<int>> over;
  for (int k = 0; k < int(list.over.size()); ++k)
    if (list.over[k].count)
      over.push_back({k, list.over[k].first, list.over[k].count});
  return tuple(list.cells, cells,
               mapped(list.outputs, [&](int v) { return std::pair(list.cell[v], at[v]); }),
               mapped(list.idle, [&](int v) { return at[v]; }), spent, over)
      .release();
}
/// The operators of its RUN operations, one after another: (what, adjoint)
PyObject *compiled_programs(const Compiled &list) {
  std::vector<std::pair<int, bool>> all;
  for (const Node &n : list.steps)
    if (n.kind == mrlang_solvers::RUN)
      all.push_back({n.what, n.adjoint});
  return object(all);
}
/// Its proximal steps, one after another: (what, the place it works in or -1), and
/// for the derivative of one (-1 - what, place).
PyObject *compiled_steps(const Compiled &list) {
  std::vector<std::pair<int, int>> all;
  for (const Node &n : list.steps)
    if (mrlang::list::proximal(n))
      all.push_back({n.kind == mrlang_solvers::STEP ? n.what : -1 - n.what,
                     n.room[0] == NONE ? NONE : list.cell[n.room[0]]});
  return object(all);
}
/// The same steps by number in the list, the places that hold nothing meanwhile, and
/// the one that has what the step begins with too, or -1
PyObject *compiled_unused(const Compiled &list) {
  std::vector<std::pair<int, std::pair<std::vector<int>, int>>> all;
  for (int i = 0; i < int(list.steps.size()); ++i)
    if (mrlang::list::proximal(list.steps[i]))
      all.push_back({i, {list.unused(i), list.original(i)}});
  return object(all);
}
/// Who takes the steps that are not C++, for the runs to come
PyObject *compiled_calls(Compiled &list, Address called) {
  if (PyErr_Occurred())
    return nullptr;
  list.layer.called = reinterpret_cast<mrlang_solvers::Called>(called.at);
  return none();
}
/// The linear system it solves, or -1
PyObject *compiled_system(const Compiled &list) {
  return object(list.solve == NONE ? NONE : list.steps[list.solve].what);
}
/// The inputs in half precision, by place among them
PyObject *compiled_halves(const Compiled &list) {
  std::vector<int> found;
  for (int i = 0; i < int(list.inputs.size()); ++i)
    if (list.halves[list.inputs[i]])
      found.push_back(i);
  return object(found);
}
/// What those are multiples of, after a run, or from now on
PyObject *compiled_unit(const Compiled &list) {
  return object(list.layer.unit > 0 ? list.layer.unit : 1.0);
}
PyObject *compiled_scaled(Compiled &list, double unit) {
  list.layer.unit = unit;
  return none();
}
/// The inputs that it reads in halves if they are so, by place among them
PyObject *compiled_light(const Compiled &list) { return object(list.light); }
PyObject *compiled_pack(Compiled &list, Flags which) {
  if (!sized("inputs", which.size(), list.inputs.size()))
    return nullptr;
  list.pack(which);
  return none();
}
PyObject *compiled_shape(const Compiled &list) { return object(list.shapes[0]); }
PyObject *compiled_vectors(const Compiled &list) { return object(list.vectors()); }

PyObject *compiled_bind(Compiled &list, std::vector<Address> programs, Address system,
                        Address buffers, std::vector<Address> steps) {
  std::size_t i = 0, j = 0;
  for (std::size_t k = 0; !PyErr_Occurred() && k < list.steps.size(); ++k) {
    if (list.steps[k].kind == mrlang_solvers::SOLVE)
      list.ops[k].system = static_cast<mrlang_solvers::System *>(system.at);
    if (mrlang::list::proximal(list.steps[k])) {
      if (j == steps.size())
        PyErr_SetString(PyExc_ValueError, "fewer proximal steps than the list has");
      else
        list.ops[k].prox = static_cast<mrlang_solvers::Prox *>(steps[j++].at);
    }
    if (list.steps[k].kind != mrlang_solvers::RUN)
      continue;
    if (i == programs.size())
      PyErr_SetString(PyExc_ValueError, "fewer programs than operators");
    else
      list.ops[k].program = static_cast<const mrlang_solvers::Program *>(programs[i++].at);
  }
  list.layer.buffers = static_cast<void **>(buffers.at);
  return PyErr_Occurred() ? nullptr : object(static_cast<void *>(&list.layer));
}

PyObject *compiled_set(Compiled &list, std::vector<double> values, double loose) {
  return PyErr_Occurred() ? nullptr : object(list.set(values, loose));
}
PyObject *compiled_turns(Compiled &list, std::vector<std::vector<double>> values, int64_t count,
                         double still, double loose, double beside, Address mixing) {
  if (PyErr_Occurred())
    return nullptr;
  list.layer.unit = 0; // arrays in halves start as zero
  list.turns(std::move(values), count, still, loose, beside,
             static_cast<mrlang_solvers::Mixing *>(mixing.at));
  return none();
}
/// Makes it a solver by proximal gradient steps of these lengths and thresholds.
/// `pqr`: of FISTA's momentum, or empty for POGM's.
PyObject *compiled_gradient_steps(Compiled &list, std::vector<double> steps,
                                  std::vector<double> shrinks, int64_t check, bool started,
                                  std::vector<double> pqr, int64_t restart) {
  if (PyErr_Occurred())
    return nullptr;
  if (steps.empty() || steps.size() != shrinks.size() || (!pqr.empty() && pqr.size() != 3)) {
    PyErr_SetString(PyExc_ValueError, "a threshold for every step, and one at the least");
    return nullptr;
  }
  using namespace mrlang::list;
  Asked all{std::move(steps), std::move(shrinks), check, started};
  if (pqr.empty())
    list.solves(new Leaps(std::move(all)), started, 1);
  else
    list.solves(new Fista(std::move(all), std::move(pqr), restart), started, 1);
  return none();
}
/// Makes it one linear solve.
/// `goes`: 0 from zero, 1 from the image, 2 from a state.  `limits`: abstol, reltol, mu,
/// tau_max, or ();  `moves`: whether rho follows the residuals, its factor too, and
/// relative to their scales.
PyObject *compiled_admm(Compiled &list, std::vector<std::vector<double>> values,
                        std::vector<double> ahead, Flags shifts, int64_t count, int goes, int state,
                        int data, bool apart, double rho, std::vector<double> limits, Flags moves,
                        int64_t splits, int64_t size) {
  if (PyErr_Occurred())
    return nullptr;
  if (list.solve == NONE || values.empty() || count < 1 || state < 1 || data < state ||
      data >= int(list.inputs.size())) {
    PyErr_SetString(PyExc_ValueError, "no turns of a linear solve");
    return nullptr;
  }
  using namespace mrlang::list;
  auto rows = std::make_unique<Rows>(std::move(values), std::move(ahead), std::move(shifts), count);
  if ((rows->watched = limits.size() == 4 && moves.size() == 3)) {
    rows->rho = rho;
    rows->balance = {limits[0],      limits[1],      limits[2], limits[3], bool(moves[0]),
                     bool(moves[1]), bool(moves[2]), splits,    size};
  }
  list.layer.apart = apart;
  list.solves(rows.release(), Compiled::Start(goes), state, data);
  return none();
}
/// Whether the residuals were small enough, and the factor that rho wants.
PyObject *compiled_verdict(const Compiled &list) {
  const auto *rows = list.rows();
  return rows ? tuple(rows->balance.done, rows->balance.factor).release() : none();
}
PyObject *compiled_linear_solve(Compiled &list, double lam, int64_t check, bool started,
                                bool apart) {
  if (PyErr_Occurred())
    return nullptr;
  if (list.solve == NONE) {
    PyErr_SetString(PyExc_ValueError, "no linear solve");
    return nullptr;
  }
  list.solves(lam, check, started, apart);
  return none();
}
/// Who sees the image after every turn, or null
PyObject *compiled_watch(Compiled &list, Address watch) {
  if (PyErr_Occurred())
    return nullptr;
  list.layer.watch = reinterpret_cast<int (*)(void *, int64_t, int32_t)>(watch.at);
  return none();
}
/// It runs from the start again, to this tolerance.
PyObject *compiled_begin(Compiled &list, double tol) {
  if (PyErr_Occurred())
    return nullptr;
  list.layer.begin(&list, 0, 0, 0, tol);
  return none();
}
PyObject *compiled_done(const Compiled &list) { return object(list.layer.done); }
PyObject *compiled_gradients(Compiled &list) { return object(list.gradients()); }

PyMethodDef compiled_methods[] = {
    python<compiled_places>("places",
                            "places(): the arrays' shapes, which is what, and which lie over the "
                            "memory of others: (place, the first of them, how many)"),
    python<compiled_programs>("programs", "programs(): the operators it applies"),
    python<compiled_steps>("steps", "steps(): the proximal steps it takes"),
    python<compiled_unused>("unused", "unused(): of each such step its number, and the places "
                                      "that hold nothing while it runs"),
    python<compiled_calls>("calls", "calls(function): who takes the steps that are not C++"),
    python<compiled_system>("system", "system(): the linear system it solves, or -1"),
    python<compiled_halves>("halves", "halves(): its inputs in half precision"),
    python<compiled_unit>("unit", "unit(): what those are multiples of, after a run"),
    python<compiled_scaled>("scaled", "scaled(unit): for the next run"),
    python<compiled_light>("light", "light(): the inputs that may be packed"),
    python<compiled_pack>("pack", "pack(which): of the next runs, those that are in halves with "
                                  "units of their own (halves.h)"),
    python<compiled_shape>("shape", "shape(): of an image"),
    python<compiled_vectors>("vectors", "vectors(): the memory it needs, in images"),
    python<compiled_bind>("bind",
                          "bind(programs, system, buffers, steps): what it runs with, by address; "
                          "the address of the list (runtime/layers.h)"),
    python<compiled_set>(
        "set", "set(values, loose): the scalars, and a tolerance that is enough; the solve's rho"),
    python<compiled_turns>(
        "turns", "turns(values, count, still, loose, beside, mixing): how often it runs, and with "
                 "which scalars, the last of them again and again"),
    python<compiled_gradient_steps>("gradient_steps",
                                    "gradient_steps(steps, shrinks, check, started, pqr, restart): "
                                    "makes it FISTA, or with () for pqr POGM"),
    python<compiled_linear_solve>("linear_solve", "linear_solve(lam, check, started, apart): "
                                                  "makes it one solve"),
    python<compiled_admm>("admm",
                          "admm(values, ahead, shifts, count, goes, state, data, apart, rho, "
                          "limits, moves, splits, size): makes it ADMM"),
    python<compiled_verdict>("verdict",
                             "verdict(): of ADMM with residuals, whether it is over, and "
                             "the factor that rho wants"),
    python<compiled_watch>("watch", "watch(function): who sees the image after every turn"),
    python<compiled_begin>("begin", "begin(tol): of a solver, before it runs"),
    python<compiled_done>("done", "done(): how often it ran"),
    python<compiled_gradients>("gradients", "gradients(): the learned scalars', after a run"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot compiled_slots[] = {
    {Py_tp_doc, const_cast<char *>("A list of operations with a place for every array.")},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Compiled>)},
    {Py_tp_methods, compiled_methods},
    {0, nullptr}};

PyType_Spec compiled_spec = {"mrlang_call.Compiled", sizeof(Holder<Compiled>), 0,
                             Py_TPFLAGS_DEFAULT, compiled_slots};

} // namespace

#endif
