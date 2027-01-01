// What Python asks the planner: src/mrlang/_cost.py (runtime/common/cost.h),
// _places.py and _layout.py (arrange.h), _stream.py (slabs.h, budget.h), _keeping.py (budget.h), _denoiser.py (patches.h),
// _counts.py, _choices.py and _host.py (counts.h, card.h and host.h, both with machines.h),
// and _schedules.py (schedules.h).

#ifndef MRLANG_PYTHON_PLANNER_H
#define MRLANG_PYTHON_PLANNER_H

#include "../common/arrange.h"
#include "../common/budget.h"
#include "../common/card.h"
#include "../common/copy.h"
#include "../common/cost.h"
#include "../common/host.h"
#include "../common/indexed_lines.h"
#include "../common/machines.h"
#include "../common/patches.h"
#include "../common/pieces.h"
#include "../common/readout_toeplitz.h"
#include "../common/schedules.h"
#include "../common/slabs.h"
#include "../common/walks.h"
#include "arguments.h"
#include "list.h" // object()

namespace {

/// Pack exactly the layout read by the solver. No Python address is used
/// as a writable destination. Unsupported views retain their host path.
PyObject *solver_copy_layout(PyObject *kind, mrlang::copies::Shape input,
                             mrlang::copies::Shape output, mrlang::copies::Shape args,
                             bool adjoint, int64_t threads) {
  if (PyErr_Occurred())
    return nullptr;
  using mrlang::copies::Form;
  if (!PyUnicode_Check(kind))
    return none();
  auto is = [&](const char *name) { return PyUnicode_CompareWithASCIIString(kind, name) == 0; };
  Form form;
  if (is("permute"))
    form = Form::Permute;
  else if (is("extract"))
    form = Form::Extract;
  else if (is("wrap"))
    form = Form::Wrap;
  else if (is("constant"))
    form = Form::Constant;
  else
    return none();
  mrlang_solvers::SolverCopy copy;
  if (!mrlang::copies::compile(copy, form, input, output, args, adjoint, threads))
    return none();
  return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(&copy), sizeof(copy));
}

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

// --- how a solve is laid out --------------------------------------------------------

namespace arrange = mrlang::arrange;

/// (order, image in that order, coils, coefficients, bytes of the maps of a place that a
/// whole solve does not copy, places it goes by, a sum, a weight in its maps, a card's short transforms)
template <> struct From<arrange::Product> {
  static arrange::Product get(PyObject *o) {
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {f.at<std::vector<int>>(0), f.at<mrlang::cost::Shape>(1), f.at<int64_t>(2),
            f.at<int64_t>(3),          f.at<int64_t>(4),             f.at<int64_t>(5),
            f.at<bool>(6),             f.at<bool>(7),                f.at<bool>(8)};
  }
};
/// (axes, arrays of the whole image)
template <> struct From<arrange::Prior> {
  static arrange::Prior get(PyObject *o) {
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {uint32_t(f.at<int64_t>(0)), f.at<bool>(1)};
  }
};
/// (card, threads, applications, vectors, budget)
template <> struct From<arrange::Solve> {
  static arrange::Solve get(PyObject *o) {
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {f.at<bool>(0), f.at<int64_t>(1), f.at<int64_t>(2), f.at<double>(3), f.at<int64_t>(4)};
  }
};

PyObject *arrange_places(std::vector<arrange::Product> products, std::vector<arrange::Prior> priors,
                         std::vector<int64_t> terms, arrange::Solve solve, int64_t asked,
                         int order) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::places(products, priors, {terms.begin(), terms.end()}, solve, asked, order));
}
PyObject *volume_order(int rank, std::vector<int> axes, bool automatic, PyObject *probe) {
  if (PyErr_Occurred())
    return nullptr;
  Ref match;
  auto order = arrange::volume(rank, std::move(axes), automatic, [&](int axis) {
    match = Ref(PyObject_CallFunction(probe, "i", axis));
    return match.get() != Py_None; // stop on exceptions too
  });
  if (PyErr_Occurred())
    return nullptr;
  if (order.empty())
    return none();
  return tuple(order, std::move(match)).release();
}

PyObject *place_candidates(PyObject *base, PyObject *straight, int axis, bool several,
                           int64_t points, arrange::Solve solve, PyObject *probe) {
  if (PyErr_Occurred())
    return nullptr;
  std::vector<Ref> layouts;
  arrange::place_candidates(axis, several, points, solve,
      [&](bool prefer) {
        PyObject *layout = prefer ? straight : base;
        if (layout != Py_None)
          layouts.push_back(Ref::borrowed(layout));
      },
      [&](int other) {
        Ref found(PyObject_CallFunction(probe, "i", other));
        if (!found)
          return false;
        if (found.get() != Py_None)
          layouts.push_back(std::move(found));
        return true;
      });
  if (PyErr_Occurred())
    return nullptr;
  return mapped(layouts, [](const Ref &item) { return Ref::borrowed(item.get()); }).release();
}

PyObject *bind_places(std::vector<arrange::Product> products, std::vector<arrange::Prior> priors,
                      std::vector<int64_t> terms, arrange::Solve solve, int64_t asked,
                      int order, PyObject *bind) {
  if (PyErr_Occurred())
    return nullptr;
  for (const auto &p : products) {
    if (p.order.empty() || p.order.size() > 32 || p.image.size() < 2 ||
        !mrlang::list::entries(p.image))
      return none();
    uint32_t seen = 0;
    for (int axis : p.order) {
      if (axis < 0 || size_t(axis) >= p.order.size() || (seen & (1u << axis)))
        return none();
      seen |= 1u << axis;
    }
  }
  Ref moved;
  auto choice = arrange::select_places(
      products, priors, {terms.begin(), terms.end()}, solve, asked, order,
      [&](std::size_t k) {
        Ref axes(object(products[k].order));
        moved = Ref(axes ? PyObject_CallFunctionObjArgs(bind, axes.get(), nullptr) : nullptr);
        return moved.get() != Py_None; // null also stops selection, propagating the exception
      });
  if (PyErr_Occurred())
    return nullptr;
  if (!choice.second)
    return none();
  return tuple(choice.first, choice.second, std::move(moved)).release();
}

PyObject *arrange_fits(arrange::Product product, arrange::Solve solve, int64_t asked, int order) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::fits(product, solve, asked, order));
}
PyObject *uncertainty_plan(int method, int64_t outputs, int64_t voxels, bool joint,
                           int64_t draws, int64_t checks, int64_t source, int64_t largest,
                           bool diagnostic, int64_t room) {
  if (PyErr_Occurred())
    return nullptr;
  const auto p = mrlang::budget::propagation(method, outputs, voxels, joint, draws, checks,
                                             source, largest, diagnostic, room);
  return tuple(p.method, p.checks, p.pulls, p.live, p.moments, p.working, p.panels).release();
}

PyObject *plan_frames(std::vector<int64_t> image, std::vector<int64_t> axes,
                      std::vector<int64_t> shape, std::vector<int64_t> stride, int at,
                      bool coupled, std::vector<int64_t> reads, bool whole, bool brought,
                      arrange::Solve solve, int64_t asked) {
  if (PyErr_Occurred())
    return nullptr;
  const auto points = mrlang::list::entries(shape);
  if (!points || points > std::numeric_limits<int64_t>::max() / 8 || shape.empty() ||
      shape[0] < 2 || solve.threads <= 0 || !(solve.vectors > 0))
    return none();
  auto size = arrange::items(shape[0], points / shape[0], whole, brought, solve, asked);
  if (!size)
    return none();
  const auto p = Step::local_frames(image, axes, shape, stride, at, size, coupled, reads);
  if (p.tile.image.empty())
    return none();
  return tuple(size, p.part, p.order, p.local, p.tile.image, p.tile.stride, p.tile.near).release();
}

PyObject *arrange_items(int64_t count, int64_t each, bool whole, bool brought,
                        arrange::Solve solve, int64_t asked) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::items(count, each, whole, brought, solve, asked));
}
PyObject *arrange_crowded(int64_t points, arrange::Solve solve) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::crowded(points, solve));
}
PyObject *arrange_turned(int64_t applications, int64_t copy, int64_t points, int64_t spare,
                         bool copies, bool lend, int asked) {
  return object(int(
      arrange::turned_on_card(applications, copy, points, spare, copies, lend, asked)));
}
PyObject *arrange_apart(arrange::Product product, arrange::Solve solve, double whole, double few,
                        int64_t size, int64_t maps, int64_t terms, double memory, bool turns) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::apart_on_card(product, solve, {whole, few}, size, maps, terms, memory,
                                       turns));
}
PyObject *arrange_ordered(arrange::Product product, arrange::Solve solve, int order) {
  if (PyErr_Occurred())
    return nullptr;
  return object(arrange::ordered(product, solve, order));
}

// --- slabs --------------------------------------------------------------------------

using mrlang::slabs::Cut;

/// (kind, whether it is an adjoint, the shapes in and out, `After` without and with
/// the leading axis, axes of a transform)
template <> struct From<mrlang::slabs::Factor> {
  static mrlang::slabs::Factor get(PyObject *o) {
    using mrlang::cost::Shape;
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {mrlang::slabs::Kind(f.at<int>(0)), f.at<bool>(1), f.at<Shape>(2),
            f.at<Shape>(3),                    f.at<int>(4),  f.at<int>(5), f.at<int>(6)};
  }
};

PyTypeObject *cut_type; // set when the module is made

PyObject *cut(std::vector<mrlang::slabs::Factor> order) {
  if (PyErr_Occurred())
    return nullptr;
  auto found = mrlang::slabs::find(order);
  return found ? holder(cut_type, found.release()).release() : none();
}
/// Bind a lowered mri.each. No second choice of the loop or its order.
/// Memory and stream availability are still queried at the time of use.
PyObject *scheduled_cut(std::vector<mrlang::slabs::Factor> order, std::vector<int64_t> loop) {
  if (PyErr_Occurred())
    return nullptr;
  if (loop.size() != 7 || (loop[5] != 0 && loop[5] != 1) ||
      (loop[6] != 0 && loop[6] != 1) ||
      !mrlang::slabs::admitted(order, loop[0], loop[1], loop[2], loop[3], loop[4],
                               loop[5], loop[6])) {
    PyErr_SetString(PyExc_ValueError, "invalid slab loop");
    return nullptr;
  }
  auto c = std::make_unique<Cut>();
  c->begin = int(loop[0]);
  c->end = int(loop[1]);
  c->first = int(loop[2]);
  c->last = int(loop[3]);
  c->count = loop[4];
  c->sliced = loop[5];
  c->summed = loop[6];
  c->core.assign(order.begin() + c->begin, order.begin() + c->end);
  return holder(cut_type, c.release()).release();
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
                   bool locked, bool fused, int64_t slab, int64_t streams, int64_t whole,
                   int64_t target, int64_t budget) {
  if (PyErr_Occurred())
    return nullptr;
  const auto s = c.plan({card, threads, gridding, divides, walks, volumes, made, weights, given,
                         locked, fused, slab, streams, whole, target},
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
                             "weights, given, locked, fused, slab, streams, whole, target, budget): "
                             "entries of a slab, slabs, streams, bytes, bytes wanted, why"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot cut_slots[] = {
    {Py_tp_doc, const_cast<char *>("The part of a product that goes slab by slab.")},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Cut>)},
    {Py_tp_methods, cut_methods},
    {0, nullptr}};

PyType_Spec cut_spec = {"mrlang_call.Cut", sizeof(Holder<Cut>), 0, Py_TPFLAGS_DEFAULT, cut_slots};

// --- counts and seconds -------------------------------------------------------------

namespace card = mrlang::card;
namespace counts = mrlang::counts;
namespace host = mrlang::host;

/// (kind, whether it is an adjoint, the operator's shapes in and out, axes, what tells
/// its arrays apart, bytes of a number, their shape, entries of the table of places,
/// bytes of one, packed, places that fall on one another)
template <> struct From<counts::Factor> {
  static counts::Factor get(PyObject *o) {
    using mrlang::cost::Shape;
    const Tuple f = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {counts::Kind(f.at<int>(0)), f.at<bool>(1),    f.at<Shape>(2),
            f.at<Shape>(3),             f.at<std::vector<int>>(4), f.at<int64_t>(5),
            f.at<int64_t>(6),           f.at<Shape>(7),   f.at<int64_t>(8),
            f.at<int64_t>(9),           f.at<bool>(10),   f.at<int64_t>(11)};
  }
};

/// The fields of _counts.Pass, in order.
template <> struct From<counts::Pass> {
  static counts::Pass get(PyObject *o) {
    const Tuple p = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {p.at<double>(0), p.at<double>(1), p.at<double>(2), p.at<int64_t>(3), p.at<bool>(4),
            p.at<bool>(5),   p.at<double>(6), p.at<double>(7), p.at<bool>(8),    p.at<double>(9),
            p.at<double>(10)};
  }
};
Ref made(const counts::Pass &p) {
  return tuple(p.moved, p.work, p.flight, p.calls, p.library, p.apart, p.points, p.folds,
               p.meanwhile, p.again, p.fill);
}

/// The fields of _choices.Machine, in order.
template <> struct From<card::Machine> {
  static card::Machine get(PyObject *o) {
    const Tuple m = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    // A live card may add device limits after the twelve rate/profile fields.
    counts::Resources resources;
    if (m.size() == 17) {
      auto positive = [&](int i) { return std::max(0, m.at<int>(i)); };
      if (const int shared = positive(12))
        resources.capacity.shared = shared;
      resources.capacity.optin = positive(13);
      resources.capacity.blocks = positive(14);
      resources.reserved = positive(15);
      resources.per_block = positive(16);
    }
    return card::Machine{m.at<double>(0), m.at<double>(1), m.at<double>(2),  m.at<double>(3),
                         m.at<double>(4), m.at<double>(5), m.at<double>(6),  m.at<double>(7),
                         m.at<double>(8), m.at<double>(9), m.at<double>(10), m.at<double>(11),
                         resources}
        .complete();
  }
};

template <> struct From<host::Moved> {
  static host::Moved get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    return PyErr_Occurred() ? host::Moved{} : host::Moved{t.at<double>(0), t.at<double>(1)};
  }
};
template <> struct From<host::Lines> {
  static host::Lines get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {t.at<double>(0), t.at<int64_t>(1), t.at<int>(2) % 3};
  }
};
template <class A, class B> struct From<std::pair<A, B>> {
  static std::pair<A, B> get(PyObject *o) {
    const Tuple p = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {p.at<A>(0), p.at<B>(1)};
  }
};

/// The fields of _host.Trip, in order.
template <> struct From<host::Trip> {
  static host::Trip get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {t.at<std::vector<host::Moved>>(0),
            t.at<std::vector<host::Lines>>(1),
            t.at<double>(2),
            t.at<int64_t>(3),
            t.at<double>(4),
            t.at<double>(5),
            t.at<int64_t>(6),
            t.at<std::vector<double>>(7),
            t.at<std::vector<double>>(8),
            t.at<bool>(9)};
  }
};
Ref made(const host::Trip &t) {
  const auto moved =
      mapped(t.moved, [](const host::Moved &m) { return std::pair(m.bytes, m.far); }).release();
  const auto lines =
      mapped(t.lines, [](const host::Lines &l) { return tuple(l.points, l.length, l.lie); })
          .release();
  return tuple(Ref(moved), Ref(lines), t.mixed, t.rank, t.turned, t.pieces, t.regions, t.filled,
               t.held, t.panels);
}

/// The fields of _host.Processor, in order.
template <> struct From<host::Processor> {
  static host::Processor get(PyObject *o) {
    const Tuple m = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {m.at<host::Curve>(0), m.at<double>(1), m.at<double>(2),
            m.at<double>(3),      m.at<host::Curve>(4), m.at<double>(5),
            m.at<double>(6),      m.at<double>(7), m.at<int64_t>(8),
            m.at<mrlang::cost::Library>(9), m.at<bool>(10)};
  }
};
template <> struct From<host::Reached> {
  static host::Reached get(PyObject *o) {
    const Tuple k = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {k.at<double>(0), k.at<double>(1), k.at<double>(2), k.at<double>(3), k.at<double>(4),
            k.at<double>(5), k.at<double>(6), k.at<double>(7), k.at<double>(8), k.at<double>(9)};
  }
};

Ref made(const card::Machine &m) {
  return tuple(m.memory, m.cache, m.holds, m.library, m.apart, m.lines, m.launch, m.products,
               m.fast, m.folds, m.crossing, m.processors);
}
Ref made(const host::Processor &m, PyObject *library) {
  return tuple(m.moving, m.along, m.across, m.within, m.moving_alone, m.along_alone, m.fresh,
               m.region, m.threads, Ref::borrowed(library), m.wide);
}

namespace machines = mrlang::machines;

PyObject *machines_known() {
  const auto &k = machines::HOST_REACHED;
  auto card = [](const machines::Card &c) { return tuple(c.name, made(c.raw.complete())); };
  return tuple(mapped(machines::CARDS, card),
               made(machines::CARD_REACHED),
               tuple(k.moving, k.along, k.across, k.within, k.mixed, k.paired, k.turned, k.region,
                     k.fresh, k.huge))
      .release();
}
PyObject *machines_scaled(card::Machine raw, card::Machine reached) {
  return PyErr_Occurred() ? nullptr : made(machines::scaled(raw, reached)).release();
}
PyObject *machines_shipped(int64_t threads, PyObject *library, bool wide) {
  const auto known = From<mrlang::cost::Library>::get(library);
  if (PyErr_Occurred())
    return nullptr;
  return made(machines::shipped(threads, known, wide), library).release();
}

PyTypeObject *counted_type; // set when the module is made

PyObject *counted_new(std::vector<counts::Factor> factors) {
  if (PyErr_Occurred())
    return nullptr;
  return holder(counted_type, new counts::Operator(std::move(factors))).release();
}

/// 0: plain kernels, 1: line kernels, 2: inside the library's transform, 3: the same
/// where the transforms along the last axis cancel
std::vector<counts::Pass> passes(const counts::Operator &op, int way, int64_t processors = 0,
                                 counts::Resources resources = {}) {
  return way == 0   ? counts::plain(op)
         : way == 1 ? counts::lines(op, processors, resources)
                    : counts::callbacks(op, way == 3);
}
std::vector<host::Trip> trips(const counts::Operator &op, int way, int64_t threads) {
  return way == 0 ? host::plain(op, threads) : host::lines(op, threads);
}

PyObject *counted_passes(const counts::Operator &op, int way, int64_t processors) {
  return mapped(passes(op, way, processors), [](const counts::Pass &p) { return made(p); }).release();
}
PyObject *counted_trips(const counts::Operator &op, int way, int64_t threads) {
  return mapped(trips(op, way, threads), [](const host::Trip &t) { return made(t); }).release();
}
PyObject *counted_on_card(const counts::Operator &op, int way, card::Machine m) {
  if (PyErr_Occurred())
    return nullptr;
  return object(card::seconds(passes(op, way, int64_t(m.processors), m.resources), m) +
                (way == 0 ? 0 : card::GENERATED));
}
PyObject *counted_cached(const counts::Operator &op, card::Machine m) {
  if (PyErr_Occurred())
    return nullptr;
  return object(counts::lines(op, int64_t(m.processors), m.resources).size() == 1);
}
PyObject *counted_on_host(const counts::Operator &op, int way, host::Processor m,
                          host::Reached reached) {
  return PyErr_Occurred() ? nullptr : object(host::seconds(trips(op, way, m.threads), m, reached));
}
PyObject *counted_volumes(const counts::Operator &op) {
  return object(counts::callback_volumes(op));
}
PyObject *counted_host_volumes(const counts::Operator &op, int64_t coils, int64_t threads) {
  return object(counts::host_volumes(op, coils, threads));
}

// --- stencils in one launch ---------------------------------------------------------

namespace walks = mrlang::walks;

/// (offsets of all terms, periodic axes, repeated ends, transposed, bytes of a place's own
/// coefficients, inputs, outputs); false: a step that cannot share a launch
bool stencil_step(const walks::Extents &grid, PyObject *o, walks::Step &step) {
  const Tuple f = From<Tuple>::get(o);
  if (PyErr_Occurred())
    return false;
  const auto offsets = f.at<walks::Extents>(0);
  const auto periodic = f.at<std::vector<bool>>(1), clamp = f.at<std::vector<bool>>(2);
  step.sited = f.at<double>(4), step.inputs = f.at<int64_t>(5), step.outputs = f.at<int64_t>(6);
  return !PyErr_Occurred() && walks::reads(grid, offsets, periodic, clamp, f.at<bool>(3), step);
}
PyObject *stencil_alone(walks::Extents grid, PyObject *given, double bytes, card::Machine m) {
  walks::Step step;
  stencil_step(grid, given, step);
  return PyErr_Occurred() ? nullptr : object(walks::alone(grid, step, bytes, m));
}
PyObject *stencil_walk(walks::Extents grid, Tuple given, double bytes, card::Machine m,
                       walks::Extents tile) {
  std::vector<walks::Step> steps(PyErr_Occurred() ? 0 : given.size());
  for (size_t k = 0; k < steps.size(); ++k)
    if (!stencil_step(grid, PyTuple_GetItem(given.items, Py_ssize_t(k)), steps[k]))
      return PyErr_Occurred() ? nullptr : none();
  if (PyErr_Occurred())
    return nullptr;
  const walks::Walk w = walks::best(grid, steps, bytes, m, tile);
  if (w.tile.empty())
    return none();
  return tuple(w.seconds, w.threads, w.shared, w.evaluated, w.tile).release();
}

PyObject *card_seconds(std::vector<counts::Pass> passes, card::Machine m, bool generated) {
  return PyErr_Occurred() ? nullptr
                          : object(card::seconds(passes, m) + (generated ? card::GENERATED : 0));
}
PyObject *indexed_lines_pays(int64_t nz, int64_t ny, int64_t nx, int64_t coils, int64_t count,
                             int64_t tail, int64_t reached, bool back, card::Machine m) {
  return PyErr_Occurred() ? nullptr
                          : object(mrlang::indexed::pays(nz, ny, nx, coils, count, tail, reached, back, m));
}
/// The transfer of `length` floats at `to` that a matrix over the `n` samples of a line, at
/// `from` as pairs of floats, has between centred transforms; false where that is no
/// convolution.
bool readout_convolution(int64_t from, int64_t n, int64_t length, int64_t to) {
  using namespace mrlang::readout_toeplitz;
  const auto matrix = reinterpret_cast<const std::complex<float> *>(uintptr_t(from));
  const auto out = reinterpret_cast<float *>(uintptr_t(to));
  const auto read = [=](Index i, Index j) { return Complex(matrix[i * Index(n) + j]); };
  return n > 1 && length > 1 &&
         prepare_bounded(Index(n), Index(length), read, out, unlimited) == Result::accepted;
}
PyObject *host_seconds(std::vector<host::Trip> trips, host::Processor m, host::Reached reached) {
  return PyErr_Occurred() ? nullptr : object(host::seconds(trips, m, reached));
}
PyObject *host_rate(host::Processor m, double far, int64_t busy) {
  return PyErr_Occurred() ? nullptr : object(m.rate(far, busy));
}

PyMethodDef counted_methods[] = {
    python<counted_passes>("passes", "passes(way, processors): a card's"),
    python<counted_trips>("trips", "trips(way, threads): a processor's"),
    python<counted_on_card>("on_card", "on_card(way, machine): seconds"),
    python<counted_cached>("cached", "cached(machine): a single pass in cache"),
    python<counted_on_host>("on_host", "on_host(way, processor, reached): seconds"),
    python<counted_host_volumes>("host_volumes", "host_volumes(coils, threads): bytes a "
                                 "processor's line kernel holds"),
    python<counted_volumes>("volumes", "volumes(): bytes the library's transform holds with "
                                       "everything inside it"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot counted_slots[] = {
    {Py_tp_doc, const_cast<char *>("A product whose passes over memory can be counted.")},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<counts::Operator>)},
    {Py_tp_methods, counted_methods},
    {0, nullptr}};

PyType_Spec counted_spec = {"mrlang_call.Counted", sizeof(Holder<counts::Operator>), 0,
                            Py_TPFLAGS_DEFAULT, counted_slots};

// --- schedules ----------------------------------------------------------------------

namespace schedules = mrlang::schedules;

PyObject *gridded_on_card(card::Machine m, int64_t coils, int64_t rank,
                          mrlang::cost::Shape spatial, int64_t samples, double tolerance,
                          double upsampling) {
  if (PyErr_Occurred())
    return nullptr;
  const schedules::Samples of{coils, rank, spatial, samples, tolerance, upsampling};
  return tuple(schedules::gridded(of, m), of.held()).release();
}
PyObject *gridded_on_host(host::Processor m, host::Reached reached, int64_t coils, int64_t rank,
                          mrlang::cost::Shape spatial, mrlang::cost::Shape longer,
                          int64_t samples, double tolerance, double upsampling) {
  if (PyErr_Occurred())
    return nullptr;
  const schedules::Samples of{coils, rank, spatial, samples, tolerance, upsampling};
  return object(schedules::gridded(of, m, reached) <=
                schedules::SLOWER * schedules::convolved(of, longer, m, reached));
}

PyObject *schedules_found(card::Machine m, int64_t coils, int64_t rank,
                          mrlang::cost::Shape spatial, mrlang::cost::Shape longer,
                          std::vector<bool> whole, int64_t storage, bool real, int has,
                          std::vector<int> fast, std::vector<int> slots, double kept) {
  if (PyErr_Occurred())
    return nullptr;
  const auto all = schedules::found({coils, rank, spatial, longer, whole, storage, real, has, fast,
                                     slots, kept},
                                    m);
  return mapped(all, [](const schedules::Schedule &s) {
           return tuple(int(s.way), s.seconds, s.held, s.splits, s.slots);
         }).release();
}

/// The place of the one the rule takes, from each one's columns, and whether it has more
/// than one unit on the card only while a solver has that for itself.
std::pair<int64_t, bool> schedules_best(std::vector<int> way, std::vector<double> seconds,
                       std::vector<int64_t> held, std::vector<int> splits,
                       std::vector<int> slots, double budget, int64_t rank,
                       mrlang::cost::Shape image) {
  std::vector<schedules::Schedule> of;
  for (std::size_t i = 0; i < way.size(); ++i)
    of.push_back({schedules::Way(way[i]), seconds.at(i), held.at(i), splits.at(i), slots.at(i)});
  const int64_t taken = schedules::best(of, budget, schedules::beside(rank, image));
  return {taken, schedules::lent(of[taken], budget)};
}

// --- passes of a network ------------------------------------------------------------

namespace patches = mrlang::patches;

template <> struct From<patches::Change> {
  static patches::Change get(PyObject *o) { return patches::Change(From<int>::get(o)); }
};
template <> struct From<patches::Way> { // the fields of _denoiser._Way, in order
  static patches::Way get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {t.at<int64_t>(0), t.at<bool>(1), t.at<bool>(2)};
  }
};
template <> struct From<patches::Load> { // the fields of _denoiser._Load, in order
  static patches::Load get(PyObject *o) {
    const Tuple t = From<Tuple>::get(o);
    if (PyErr_Occurred())
      return {};
    return {t.at<int64_t>(0), t.at<int64_t>(1), t.at<int64_t>(2), t.at<bool>(3),
            t.at<int64_t>(4), t.at<int64_t>(5), t.at<int64_t>(6), t.at<double>(7)};
  }
};

PyObject *searched(const patches::Search &s) {
  auto way = [](const patches::Way &w) { return tuple(w.batch, w.graph, w.last); };
  return tuple(mapped(s.left, [](patches::Change c) { return int(c); }), way(s.now),
               way(s.best), s.rate)
      .release();
}

PyObject *patches_judged(std::vector<patches::Change> left, patches::Way now, patches::Way best,
                        double known, double rate, patches::Load load) {
  if (PyErr_Occurred())
    return nullptr;
  return searched(patches::judged({std::move(left), now, best, known}, rate, load));
}

PyObject *training_graphs(int64_t bytes, int64_t iterations, bool solves, bool denoiser,
                          bool card, bool frames, PyObject *budget, bool preview,
                          int64_t count, int64_t width) {
  if (PyErr_Occurred())
    return nullptr;
  if (preview && !mrlang::budget::consider_whole(solves, denoiser, card, frames))
    return none();
  const bool automatic = !PyLong_Check(budget);
  Ref available = automatic ? Ref(PyObject_CallNoArgs(budget)) : Ref::borrowed(budget);
  if (!available)
    return nullptr;
  const auto room = From<int64_t>::get(available.get());
  if (PyErr_Occurred())
    return nullptr;
  const auto p = mrlang::budget::training(bytes, iterations, solves, denoiser, card, frames,
                                          room, automatic, count, width);
  return tuple(p.held, p.keep, p.whole, p.allowance).release();
}

PyObject *patches_resumed(patches::Way best, double known, int64_t tried, patches::Load load) {
  if (PyErr_Occurred())
    return nullptr;
  return searched(patches::resumed({{}, best, best, known}, tried, load));
}

} // namespace

#endif
