// The loop of an operator that runs in slabs (src/mrlang/_stream.py plans them): what
// stays on the host is copied to the card a slab ahead, on a stream of its own, each
// slab's kernels run, and what they make is added up or goes to its place.
//
// From bartorch: `struct slab_walk` (src/csrc/ops/sense.c), whose walk takes the slabs
// in alternate directions and finds the slab it ended with still on the card,
// `struct bartorch_stage` (src/csrc/abi/cuda.c), whose streams and events these are, and
// `slot_ready` and `slot_read` (src/csrc/substitute/nufft_finufft.c), here `Between`.
// Included by call.cpp, whose `Plan` runs a slab that has run before.

#ifndef MRLANG_PYTHON_WALK_H
#define MRLANG_PYTHON_WALK_H

namespace {

/// The driver's functions, found by Python (nothing here is linked to CUDA), so that a
/// test can give others.  Streams and events are pointers.  Without a card: a copy.
struct Driver {
  using Event = void *;
  using Stream = void *;
  int (*create)(Event *, unsigned) = [](Event *, unsigned) { return 0; };
  int (*destroy)(Event) = [](Event) { return 0; };
  int (*record)(Event, Stream) = [](Event, Stream) { return 0; };
  // A stream for an event.
  int (*wait)(Stream, Event, unsigned) = [](Stream, Event, unsigned) { return 0; };
  int (*wait_here)(Event) = [](Event) { return 0; };
  int (*finish)(Stream) = [](Stream) { return 0; };
  int (*up)(uint64_t to, const void *from, size_t, Stream) =
      [](uint64_t to, const void *from, size_t bytes, Stream) {
        std::memcpy(reinterpret_cast<void *>(to), from, bytes);
        return 0;
      };
  int (*down)(void *to, uint64_t from, size_t, Stream) =
      [](void *to, uint64_t from, size_t bytes, Stream) {
        std::memcpy(to, reinterpret_cast<const void *>(from), bytes);
        return 0;
      };
};

/// What a library of line kernels can do inside its next kernel (cuda/lines/support.cu):
/// wait for an event just before the first pass that reads the weights, record one behind
/// the last, and have a stream wait for that; 1 if there was one.
struct Between {
  void (*wait)(void *event);
  void (*mark)();
  int (*marked)(void *stream);
};

struct Walk {
  static constexpr int BACK = 2; // slabs of an answer on their way to the host at once

  int64_t slabs, slab, count;
  bool sliced; // each slab reads its own part of the input
  int buffers;
  Driver driver;
  std::vector<Between> between = {};
  Driver::Stream copies = nullptr, main = nullptr; // no stream for copies: on `main`
  Driver::Event ready[2] = {}, released[2] = {}, back[BACK] = {}, before = nullptr;
  int64_t holds[2] = {-1, -1}, mark = -1; // which slab of which weights a buffer has
  bool used[2] = {}, reverse = false;
  bool inside = true; // whether kernels that add have waited inside, as they were told

  ~Walk() {
    for (Driver::Event e : {ready[0], ready[1], released[0], released[1], back[0], back[1], before})
      if (e)
        driver.destroy(e);
  }

  static bool good(int code) {
    if (code)
      PyErr_Format(PyExc_RuntimeError, "CUDA error %d while an operator ran in slabs", code);
    return !code;
  }
  /// Everything the driver may wait in, without the interpreter's lock.
  template <class F> static bool freely(F f) {
    int code;
    Py_BEGIN_ALLOW_THREADS;
    code = f();
    Py_END_ALLOW_THREADS;
    return good(code);
  }
  bool note(Driver::Event &e, Driver::Stream on) {
    return (e || good(driver.create(&e, 2))) && good(driver.record(e, on)); // 2: no timing
  }

  /// A tensor's place in memory, and what an entry of its first axis takes there; or
  /// `as_is` false where the entries are not plainly behind one another.
  struct Array {
    PyObject *tensor = nullptr;
    int64_t at = 0, entry = 0;
    bool as_is = false;

    bool read(PyObject *t) {
      tensor = t;
      int yes = asks(t, names.is_contiguous);
      for (PyObject *lazy : {names.is_conj, names.is_neg})
        if (yes > 0)
          yes = asks(t, lazy) == 0;
      if (yes < 0 || PyErr_Occurred())
        return false;
      as_is = yes;
      bool failed;
      at = address(t, failed);
      if (failed)
        return false;
      Ref size(PyObject_GetAttr(t, names.nbytes));
      Ref shape(size ? PyObject_GetAttr(t, names.shape) : nullptr);
      Ref first(shape ? PySequence_GetItem(shape.get(), 0) : nullptr);
      const int64_t n = first ? PyLong_AsLongLong(first.get()) : 0;
      entry = n > 0 ? PyLong_AsLongLong(size.get()) / n : 0;
      return !PyErr_Occurred();
    }
    /// The entries `a` to `a + n`, as a tensor.
    Ref part(int64_t a, int64_t n) const {
      Ref zero(PyLong_FromLong(0)), from(PyLong_FromLongLong(a)), size(PyLong_FromLongLong(n));
      return Ref(zero && from && size
                     ? PyObject_CallMethodObjArgs(tensor, names.narrow, zero.get(), from.get(),
                                                  size.get(), nullptr)
                     : nullptr);
    }
  };

  /// `t` with its elements one behind the other, as they are read.
  static Ref plainly(Ref t) {
    for (PyObject *how : {names.resolve_conj, names.resolve_neg, names.contiguous})
      if (t)
        t = Ref(PyObject_CallMethodObjArgs(t.get(), how, nullptr));
    return t;
  }

  /// One application.
  struct Turn {
    Walk &w;
    std::vector<Array> from;         // on the host: weights, then the input if it is there
    std::vector<Array> to[2];        // their places on the card, for each buffer
    bool input;                      // whether the input is among them
    std::vector<Ref> kept = {};      // copies made on the host, until they are across
    bool waits[2] = {false, false};  // whether something is on its way to a buffer

    int64_t first(int64_t k) const { return k * w.slab; }
    int64_t size(int64_t k) const { return std::min(w.slab, w.count - first(k)); }

    /// Slab `k` on its way to the card.  Its weights may be there already.
    bool stage(int64_t k) {
      const int b = int(k % w.buffers);
      const bool here = w.holds[b] == k;
      waits[b] = false;
      if (from.empty() || (here && !input))
        return true;
      const Driver::Stream on = w.copies ? w.copies : w.main;
      if (w.copies && w.used[b] && !good(w.driver.wait(on, w.released[b], 0)))
        return false; // the slab that read this buffer is done first
      w.holds[b] = -1;
      for (std::size_t i = here ? from.size() - 1 : 0; i < from.size(); ++i) {
        const Array &f = from[i], &t = to[b][i];
        int64_t at = f.at + first(k) * f.entry;
        if (!f.as_is) {
          Ref plain = plainly(f.part(first(k), size(k)));
          bool failed = !plain;
          at = plain ? address(plain.get(), failed) : 0;
          if (failed)
            return false;
          kept.push_back(std::move(plain));
        }
        if (!freely([&] {
              return w.driver.up(uint64_t(t.at), reinterpret_cast<const void *>(at),
                                 size_t(size(k) * t.entry), on);
            }))
          return false;
      }
      w.holds[b] = k;
      waits[b] = w.copies;
      return !waits[b] || w.note(w.ready[b], on);
    }

    /// Slab `k` of `launches` added to `out` by a line kernel that waits for the slab
    /// between two of its passes, and says when it has read it for the last time: the
    /// slab crosses under the passes before, and the next one, if there is one for its
    /// buffer (`next`), under those after.  Null without an exception: not by such a
    /// kernel, and `out` is as it was.
    Ref within(int64_t k, PyObject *x, PyObject *out, PyObject *launches, bool next) {
      const int b = int(k % w.buffers);
      PyObject *known = PyList_GetItem(launches, k);
      if (!known || known == Py_None || Py_TYPE(known) != launch_type)
        return Ref();
      const Plan &plan = From<Plan &>::get(known);
      if (!plan.one_that_adds())
        return Ref();
      for (const Between &l : w.between) {
        if (waits[b])
          l.wait(w.ready[b]);
        if (next)
          l.mark();
      }
      Ref y(plan.run(x, out, false, true));
      const bool added = y.get() == out;
      bool marked = false;
      for (const Between &l : w.between) // clears what a kernel that did not run was told
        marked |= l.marked(added && next ? w.copies : w.main) == 1;
      if (!added) {
        w.inside = false;
        return Ref();
      }
      waits[b] = false;
      w.used[b] = !marked;
      return marked || w.note(w.released[b], w.main) ? std::move(y) : Ref();
    }

    /// The answer of slab `k` for `x`, into `out` or added to it if that can be; else
    /// an array of its own.
    Ref answer(int64_t k, PyObject *x, PyObject *out, bool add, PyObject *launches,
               PyObject *slab, bool plain) const {
      PyObject *known = plain ? PyList_GetItem(launches, k) : Py_None;
      if (!known)
        return Ref();
      if (known != Py_None && Py_TYPE(known) == launch_type)
        return Ref(From<Plan &>::get(known).run(x, out, false, add));
      Ref number(PyLong_FromLongLong(k));
      PyObject *there = out ? out : Py_None, *adds = add ? Py_True : Py_False;
      if (!number)
        return Ref();
      return Ref(PyObject_CallFunctionObjArgs(slab, number.get(), x, there, adds, nullptr));
    }
  };

  /// `out`: where each slab has its place, or null for a sum.  `sum`: what the sum is
  /// added to, or null; `into`: where it is made if there is none, or null.
  Ref run(PyObject *x, PyObject *out, PyObject *sum, PyObject *into, bool host, Turn &turn,
          PyObject *launches, PyObject *slab) {
    Array given, answer;
    if ((sliced && !turn.input && !given.read(x)) || (out && !answer.read(out)))
      return Ref();
    int plain = turn.input ? 1 : asks(x, names.is_contiguous); // as `Plan::run` reads it
    if (plain < 0)
      return Ref();
    // Whatever is queued on the main stream comes first.  New staging buffers may be
    // memory that queued work has not finished with: without this the copies were
    // overwritten (about 1 application in 5,000 on an RTX 4060, 19 in 20 when forced).
    if (copies && !(note(before, main) && good(driver.wait(copies, before, 0))))
      return Ref();
    const bool back_and_forth = slabs > 1 && !turn.from.empty();
    const bool down = std::exchange(reverse, back_and_forth && !reverse);
    const auto at = [&](int64_t t) { return down ? slabs - 1 - t : t; };
    Ref acc = Ref::borrowed(sum);
    Ref leaving[BACK];
    int adds = sum ? asks(sum, names.is_contiguous) : 0;
    int64_t left = 0; // slabs of the answer sent to the host
    if (adds < 0 || (buffers == 2 && !turn.stage(at(0))))
      return Ref();
    for (int64_t t = 0; t < slabs; ++t) {
      const int64_t k = at(t), first = turn.first(k), size = turn.size(k);
      const int b = int(k % buffers);
      // One buffer is filled once the slab before is done with it; of two, the other
      // while this slab is computed.
      if (buffers == 1 ? !turn.stage(k) : t + 1 < slabs && !turn.stage(at(t + 1)))
        return Ref();
      Ref in = turn.input ? turn.to[b].back().part(0, size)
               : sliced   ? given.part(first, size)
                          : Ref::borrowed(x);
      Ref place = out && !host ? answer.part(first, size) : Ref();
      if (!in || PyErr_Occurred())
        return Ref();
      PyObject *there = out ? place.get() : acc ? (adds ? acc.get() : nullptr) : into;
      const bool add = !out && acc && adds;
      Ref y = add && plain && copies && inside && !between.empty()
                  ? turn.within(k, in.get(), there, launches, t + buffers < slabs)
                  : Ref();
      if (!y) {
        if (PyErr_Occurred() || (turn.waits[b] && !good(driver.wait(main, ready[b], 0))))
          return Ref();
        y = turn.answer(k, in.get(), there, add, launches, slab, plain);
        if (!y || (copies && !note(released[b], main)))
          return Ref();
        used[b] = true;
      }
      if (out && host) {
        y = plainly(std::move(y));
        bool failed = !y;
        const int64_t made = y ? address(y.get(), failed) : 0;
        const int s = int(left % BACK);
        if (failed || (left >= BACK && !freely([&] { return driver.wait_here(back[s]); })))
          return Ref();
        const int64_t to = answer.at + first * answer.entry;
        if (!freely([&] {
              return driver.down(reinterpret_cast<void *>(to), uint64_t(made),
                                 size_t(size * answer.entry), main);
            }) ||
            !note(back[s], main))
          return Ref();
        leaving[s] = std::move(y);
        ++left;
      } else if (out || (acc && y.get() != acc.get())) {
        bool failed, other = false;
        const int64_t made = address(y.get(), failed);
        const int64_t wanted = failed ? 0 : address(out ? place.get() : acc.get(), other);
        if (failed || other)
          return Ref();
        if (made != wanted) {
          PyObject *how = out ? names.copy_ : names.add_;
          Ref done(PyObject_CallMethodObjArgs(out ? place.get() : acc.get(), how, y.get(), nullptr));
          if (!done)
            return Ref();
        }
      } else if (!acc) {
        acc = std::move(y);
        if ((adds = asks(acc.get(), names.is_contiguous)) < 0)
          return Ref();
      }
    }
    if (!finished(!turn.from.empty(), left))
      return Ref();
    return out ? Ref::borrowed(out) : std::move(acc);
  }

  /// Nothing reads (`up`) or writes (`down`) the host's memory any more.
  bool finished(bool up, bool down) {
    const bool first = up && copies, then = down || (up && !copies);
    return !(first || then) || freely([&] {
      const int code = first ? driver.finish(copies) : 0;
      const int other = then ? driver.finish(main) : 0;
      return code ? code : other;
    });
  }
};

/// run(x, out, sum, into, host, given, places, launches, slab, mark, main), see `Walk`:
/// `given` the arrays on the host, with `x` last if it is one; `places` a tuple of their
/// staging arrays for each buffer; `launches` a list of what runs a slab that has run
/// before, or None; `slab(k, x, out, add)` runs any; `mark` a number that changes with
/// the weights; `main` the stream of the kernels.
PyObject *walk_run(Walk &w, PyObject *x, PyObject *out, PyObject *sum, PyObject *into, bool host,
                   Tuple given, Tuple places, PyObject *launches, PyObject *slab, int64_t mark,
                   Address main) {
  if (PyErr_Occurred())
    return nullptr;
  Walk::Turn turn{w, {}, {}, given.size() && PyTuple_GetItem(given.items, given.size() - 1) == x};
  if (PyErr_Occurred())
    return nullptr;
  const auto read = [](Tuple all, std::vector<Walk::Array> &v) {
    for (Py_ssize_t i = 0; i < all.size(); ++i)
      if (v.emplace_back(); !v.back().read(PyTuple_GetItem(all.items, i)))
        return false;
    return true;
  };
  if (!read(given, turn.from))
    return nullptr;
  for (int b = 0; b < w.buffers && !turn.from.empty(); ++b) {
    const auto of = places.at<Tuple>(b);
    if (PyErr_Occurred() || !read(of, turn.to[b]))
      return nullptr;
    if (turn.to[b].size() != turn.from.size()) {
      PyErr_SetString(PyExc_ValueError, "an array on the host without a place on the card");
      return nullptr;
    }
  }
  w.main = main.at;
  if (w.mark != mark)
    w.holds[0] = w.holds[1] = -1;
  w.mark = mark;
  const auto some = [](PyObject *o) { return o == Py_None ? nullptr : o; };
  Ref y = w.run(x, some(out), some(sum), some(into), host, turn, launches, slab);
  if (!y) { // what is under way ends before its arrays go
    PyObject *type, *value, *trace;
    PyErr_Fetch(&type, &value, &trace);
    w.holds[0] = w.holds[1] = -1;
    if (!w.finished(true, true))
      PyErr_Clear();
    PyErr_Restore(type, value, trace);
  }
  return y.release();
}

/// Walk(slabs, slab, count, sliced, buffers, copies, driver, between): `copies` is the
/// stream for copies, or None for that of the kernels; `driver` the functions of `Driver`
/// in order, or nothing without a card; `between` those of `Between`, one library behind
/// the other.
PyObject *walk_make(PyObject *of, int64_t slabs, int64_t slab, int64_t count, bool sliced,
                    int64_t buffers, PyObject *copies, Tuple driver, Tuple between) {
  if (PyErr_Occurred())
    return nullptr;
  if (buffers < 1 || buffers > 2 || (buffers == 2 && copies == Py_None) || between.size() % 3 ||
      (driver.size() ? driver.size() != 8 : copies != Py_None)) {
    PyErr_SetString(PyExc_ValueError, "two buffers take a stream for copies, that the "
                                      "driver's eight functions, and a library three");
    return nullptr;
  }
  Walk *w = new Walk{slabs, slab, count, sliced, int(buffers), {}};
  Ref self = holder(reinterpret_cast<PyTypeObject *>(of), w); // which frees it
  if (!self)
    return nullptr;
  if (copies != Py_None)
    w->copies = From<Address>::get(copies).at;
  const auto take = [](Tuple from, Py_ssize_t &i, auto &f) {
    f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(from.at<Address>(i++).at);
  };
  Py_ssize_t i = 0;
  if (driver.size()) {
    Driver &d = w->driver;
    take(driver, i, d.create), take(driver, i, d.destroy), take(driver, i, d.record);
    take(driver, i, d.wait), take(driver, i, d.wait_here), take(driver, i, d.finish);
    take(driver, i, d.up), take(driver, i, d.down);
  }
  for (i = 0; i < between.size() && !PyErr_Occurred();) {
    Between l;
    take(between, i, l.wait), take(between, i, l.mark), take(between, i, l.marked);
    w->between.push_back(l);
  }
  return PyErr_Occurred() ? nullptr : self.release();
}

PyMethodDef walk_methods[] = {
    python<walk_run>("run", "run(x, out, sum, into, host, given, places, launches, slab, mark, "
                            "main): one application"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot walk_slots[] = {
    {Py_tp_doc, const_cast<char *>("An operator's way through its slabs, and what of it lasts.")},
    {Py_tp_new, reinterpret_cast<void *>(made<walk_make>)},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Walk>)},
    {Py_tp_methods, walk_methods},
    {0, nullptr}};

PyType_Spec walk_spec = {"mrlang_call.Walk", sizeof(Holder<Walk>), 0, Py_TPFLAGS_DEFAULT,
                         walk_slots};

} // namespace

#endif
