// Calls from Python into compiled kernels, without ctypes.
//
// ctypes turns every argument of every call into an object of its own, and a
// kernel takes a memref (two pointers, an offset, sizes and strides) per
// array: some thirty objects.  But once an operator is planned only the
// addresses of the input and the output change.  A `Launch` therefore holds
// the packed arguments of a plan's kernels, and its methods take PyTorch
// tensors through METH_FASTCALL, as pypulseqpp's per-block calls do
// (src/cpp/bindings/module.cpp there).  How a function's arguments are read is
// generated from its signature.
//
// PyTorch is reached through its Python objects: linking to it would tie the
// build to one version of it.

#include "arguments.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>

#include "list.h"
#include "planner.h"
#include "../common/indexed_lines.h"
#include "../common/lines.h"

#ifdef _WIN32
#define MRLANG_EXPORT extern "C" __declspec(dllexport)
#else
#define MRLANG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

bool probe_flag(PyObject *probe) {
  if (PyErr_Occurred())
    return false;
  Ref value(PyObject_CallNoArgs(probe));
  return value && PyObject_IsTrue(value.get()) > 0;
}

PyObject *whole_maps(int64_t coils, int64_t one, int64_t slab, int64_t cap,
                     PyObject *available, PyObject *device) {
  if (PyErr_Occurred())
    return nullptr;
  const bool whole = mrlang::budget::whole_maps(coils, one, slab, cap, [&]() -> int64_t {
    Ref room(PyObject_CallFunctionObjArgs(available, device, nullptr));
    return room ? From<int64_t>::get(room.get()) : 0;
  });
  return PyErr_Occurred() ? nullptr : object(whole);
}

PyObject *bind_family(bool enabled, PyObject *flat, bool plain, bool card, PyObject *several,
                      PyObject *frames) {
  if (PyErr_Occurred())
    return nullptr;
  Ref places = Ref::borrowed(flat), items(none());
  const bool first = arrange::frames_first(enabled, flat != Py_None, plain, card, [&] {
    places = Ref(PyObject_CallNoArgs(several));
    return places.get() != Py_None;
  });
  if (first && places)
    items = Ref(PyObject_CallNoArgs(frames));
  if (!places || !items)
    return nullptr;
  return tuple(std::move(places), std::move(items)).release();
}

PyObject *direct_parts(bool frames, int64_t width, bool nested, bool card, bool admm,
                       PyObject *flat) {
  const bool direct = arrange::direct_parts(frames, width, nested, card, admm,
                                            [&] { return probe_flag(flat); });
  return PyErr_Occurred() ? nullptr : object(direct);
}

PyObject *bind_frames(arrange::Shape image, std::vector<int> seen, std::vector<int> axes,
                      int64_t count, bool card, int64_t asked, bool sure, double vectors,
                      PyObject *plain, PyObject *summed, PyObject *probe, PyObject *bind) {
  if (PyErr_Occurred())
    return nullptr;
  Ref candidate, result;
  const bool accepted = arrange::select_frames(
      image, seen, axes, count, card, asked, sure, vectors, [&] { return probe_flag(plain); },
      [&] { return probe_flag(summed); },
      [&](const auto &order, bool certain) {
        if (PyErr_Occurred())
          return true;
        Ref perm(object(order)), flag(object(certain));
        if (perm && flag)
          candidate = Ref(PyObject_CallFunctionObjArgs(probe, perm.get(), flag.get(), nullptr));
        return candidate.get() != Py_None;
      },
      [&](bool general, double most) {
        if (PyErr_Occurred())
          return true; // do not run fallback after an exception
        Ref size(object(most));
        if (size)
          result = Ref(PyObject_CallFunctionObjArgs(bind, general ? candidate.get() : Py_None,
                                                    size.get(), nullptr));
        return result.get() != Py_None;
      });
  if (PyErr_Occurred())
    return nullptr;
  return accepted ? result.release() : none();
}

/// What is asked of tensors, by name; made once.
struct Names {
  PyObject *is_contiguous, *is_conj, *is_neg, *get_device, *requires_grad, *dtype, *shape, *stride,
      *level, *plain, *fused, *nbytes, *narrow, *contiguous, *resolve_conj, *resolve_neg, *copy_,
      *add_, *version;
} names;

/// Objects of PyTorch, handed over by `setup`.
struct Torch {
  PyObject *tensor = nullptr;       // torch.Tensor
  PyObject *empty = nullptr;        // torch.empty
  PyObject *grad_enabled = nullptr; // torch.is_grad_enabled
  PyObject *transforms = nullptr;   // the innermost torch.func transform, or None
  PyObject *forward = nullptr;      // torch.autograd.forward_ad: its level
  PyObject *counts = nullptr;       // _runtime.LINE_CALLS, a dict
  const int64_t *ends = nullptr;    // _runtime._ENDS_AT: what the next line kernel does
                                    // beside the product, an address, or 0
} torch;

/// Whether `object.name()` is true; negative for an error.
int asks(PyObject *object, PyObject *name) {
  Ref said(PyObject_CallMethodObjArgs(object, name, nullptr));
  return said ? PyObject_IsTrue(said.get()) : -1;
}

// --- kernels ------------------------------------------------------------------------

constexpr int MAX_ARGS = 192; // gradients of the derivatives of pools take 181

template <std::size_t> using Word = int64_t;

/// Line kernels answer with a number (`answers`), other kernels with nothing.
template <std::size_t... I>
int call(void *fn, const int64_t *a, bool answers, std::index_sequence<I...>) {
  if (answers)
    return reinterpret_cast<int (*)(Word<I>...)>(fn)(a[I]...);
  reinterpret_cast<void (*)(Word<I>...)>(fn)(a[I]...);
  return 0;
}

template <std::size_t N> int callN(void *fn, const int64_t *a, bool answers) {
  return call(fn, a, answers, std::make_index_sequence<N>{});
}

using Caller = int (*)(void *, const int64_t *, bool);

template <std::size_t... N> Caller caller(std::size_t count, std::index_sequence<N...>) {
  static const Caller table[] = {callN<N>...};
  return table[count];
}

/// PyTorch's stream on a card.
struct Stream {
  Ref current; // the one now: a tuple that begins with 0 for PyTorch's own
  Ref other;   // where that is not its own: the address of the stream

  /// Its address, null for PyTorch's own.  False: an exception.
  bool now(void *&address) const {
    address = nullptr;
    Ref said(PyObject_CallNoArgs(current.get()));
    PyObject *number = said ? PyTuple_GetItem(said.get(), 0) : nullptr;
    const int64_t which = number ? PyLong_AsLongLong(number) : 0;
    if (which && !PyErr_Occurred()) {
      Ref found(PyObject_CallNoArgs(other.get()));
      address = found ? PyLong_AsVoidPtr(found.get()) : nullptr;
    }
    return !PyErr_Occurred();
  }
};

/// A line kernel of a card in the libraries that have it (runtime/common/lines.h).
struct CardLines {
  const mrlang_lines_call::Lines *at;
  int64_t *adds; // whether its form can add to what is there: 0 until one said so
  bool asked;    // whether it answers what it can write over
  Stream stream;
  Ref owner;               // of what the pointers point at
  mutable int over = -1;   // whether it can have its input's array for its output

  enum { KEEP = 6, HEARD = 7, SPEND = 8, IN_PLACE = 1 };

  void tell(int what, int value) const {
    for (int64_t i = 0; i < at->count; ++i)
      at->ways[i].tune(what, value);
  }
  bool heard() const {
    bool yes = false;
    for (int64_t i = 0; i < at->count; ++i)
      yes |= at->ways[i].tune(HEARD, 0) > 0;
    return yes;
  }

  /// 0, -1 where it does not take the product and nothing stands in for it (`add`: into
  /// what is there), positive where it failed; -2 for an exception.
  int operator()(const int64_t *args, int count, bool add) const {
    void *on;
    if (!stream.now(on))
      return -2;
    void *ends = torch.ends ? reinterpret_cast<void *>(*torch.ends) : nullptr;
    const bool learns = !add && !*adds;
    const int64_t plain = at->ran[1];
    const bool before = learns && heard();
    int answer;
    // The driver is called, and what gives memory back or hears the news is Python.
    {
      Unlocked unlocked;
      if (add) {
        tell(KEEP, 1);
        tell(SPEND, 0);
      }
      answer = mrlang_lines_call::run(*at, args, count, on, ends, !add);
      if (add)
        tell(KEEP, 0);
    }
    if (learns) {
      const bool can = heard();
      if (can && at->ran[1] == plain)
        *adds = 1;
      if (before || can) // for whoever asks next
        tell(HEARD, 1);
    }
    return PyErr_Occurred() ? -2 : answer;
  }
};

/// One kernel: a function of pointers and 64-bit integers.
struct Stage {
  void *fn;
  Caller how;
  std::vector<int64_t> args; // the first memref is the input's
  std::size_t output;        // where the output's memref starts
  Ref shape;                 // of the output
  void *plain;               // null, or this one runs what `fn` answers 1 or 4 to
  bool line;                 // `fn` is a line kernel of the CPU, which answers
  int (*tune)(int, int);     // null, or the settings of a line kernel's library
                             // (mrlang_lines_tune), whose kernels say what they can
  bool same = false;         // what goes in has the shape of what comes out
  bool in_place = false;     // the input's array can be the output's
  bool adds = false;         // the answer can be added to what is there
  std::unique_ptr<CardLines> card = nullptr; // or null: then this runs, not `fn`

  /// `card` from `in` to `out`; as it answers.
  int on_card(int64_t in, int64_t out, bool add) const {
    int64_t a[mrlang_lines_call::MAX_ARGS];
    std::copy(args.begin(), args.end(), a);
    a[0] = a[1] = in;
    a[output] = a[output + 1] = out;
    return (*card)(a, int(args.size()), add);
  }

  /// Whether `card` can write its answer to where it reads `in`.
  bool over(int64_t in) const {
    if (card->over < 0) {
      int64_t a[mrlang_lines_call::MAX_ARGS];
      std::copy(args.begin(), args.end(), a);
      a[0] = a[1] = in;
      card->over =
          card->asked && mrlang_lines_call::able(*card->at, a, int(args.size())) & IN_PLACE;
    }
    return card->over;
  }

  int call(void *with, int64_t in, int64_t out, bool answers) const {
    int64_t a[MAX_ARGS]; // a copy, as other threads may be in here
    std::copy(args.begin(), args.end(), a);
    a[0] = a[1] = in;
    a[output] = a[output + 1] = out;
    return how(with, a, answers);
  }

  /// 0, or the answer of a line kernel.  `spent`: nobody needs the input again.
  int operator()(int64_t in, int64_t out, bool spent) const {
    if (tune)
      tune(SPEND, spent);
    const int answer = call(fn, in, out, line);
    if (tune)
      tune(SPEND, 0);
    if (plain && (answer == 1 || answer == 4))
      call(plain, in, out, false);
    return answer;
  }

  /// The line kernel alone, into the array it reads (`add` false) or added to
  /// what `out` holds.
  int alone(int64_t in, int64_t out, bool spent, bool add) const {
    tune(SPEND, spent);
    tune(KEEP, add);
    const int answer = call(fn, in, out, true);
    tune(KEEP, 0);
    tune(SPEND, 0);
    return answer;
  }

  /// What the kernel says of itself, given these sizes (`Able`, lines.cuh).
  void ask(bool same) {
    if (!tune)
      return;
    tune(ASK, 1);
    const int said = call(fn, 0, 0, true);
    tune(ASK, 0);
    const auto can = [said](int what) { return (said & ABLE) && (said & what); };
    in_place = same && can(IN_PLACE);
    adds = can(ADDS);
  }

  enum { KEEP = 6, SPEND = 8, ASK = 9 };           // settings
  enum { ABLE = 16, IN_PLACE = 1, ADDS = 2 }; // answers
};

/// Passes put together for a product (src/mrlang/_composed.py): one kernel, and no plain
/// function of its arrays.  On a card it is told the stream, and asks for idle memory.
struct Passes {
  int (*start)(const void *, const void *, void *, int) = nullptr; // mrlang_lines_any_run
  const void *at = nullptr;                                        // the passes
  void (*stream)(void *) = nullptr;                                // a card's, or null
  void (*ends)(const void *) = nullptr;
  Ref owner; // of `at`
  Stream now;
  Ref room; // gives back what is held idle on the card

  enum { NO_ROOM = 2 };

  bool to_stream() const {
    void *address;
    if (!now.now(address))
      return false;
    stream(address);
    return true;
  }

  /// `counted`: whether it is one more product in _runtime.LINE_CALLS, where on a card
  /// only those with a request of a solver are.  Negative for an exception.
  int operator()(int64_t from, int64_t to, bool add, bool &counted) const {
    if (stream && !to_stream())
      return -1;
    const void *asked = stream && torch.ends ? reinterpret_cast<const void *>(*torch.ends) : nullptr;
    counted = !stream || asked;
    for (bool again = false;; again = true) {
      if (asked)
        ends(asked);
      int answer;
      {
        Unlocked unlocked;
        answer = start(at, reinterpret_cast<const void *>(from), reinterpret_cast<void *>(to), add);
      }
      if (answer != NO_ROOM || again || !stream)
        return answer;
      if (Ref given(PyObject_CallNoArgs(room.get())); !given)
        return -1;
    }
  }
};

struct Plan {
  std::vector<Stage> stages;
  std::unique_ptr<Passes> passes; // or null: then the one stage only says the shapes
  Ref shape, dtype, options; // of the input; and what torch.empty is given
  long device = -1;          // the card's number, or -1
  void (*clear)() = nullptr; // a card's error state
  const char *(*error)() = nullptr;
  Ref current; // torch.cuda.current_device
  Ref borrow;  // CUDA launch addresses, including calls via Ready::attempt

  /// One more product of a line kernel, or of the kernel that stands in for it
  /// (_runtime.LINE_CALLS); an error for any other answer.
  static bool count(int answer, bool instead) {
    const bool other = instead && (answer == 1 || answer == 4);
    if (answer && !other) {
      PyErr_Format(PyExc_RuntimeError, "mrlang line kernel failed with code %d", answer);
      return false;
    }
    PyObject *name = other ? names.plain : names.fused;
    Ref was(PyObject_GetItem(torch.counts, name));
    const long n = was ? PyLong_AsLong(was.get()) : -1;
    Ref now(n < 0 ? nullptr : PyLong_FromLong(n + 1));
    return now && PyObject_SetItem(torch.counts, name, now.get()) == 0;
  }

  /// Whether it is one line kernel of a card, which has said that it can add.
  bool one_that_adds() const {
    return stages.size() == 1 && !passes && stages[0].card && *stages[0].card->adds;
  }

  /// Every kernel in turn.  `out` is where the last one writes, or null.
  /// Kernels run on PyTorch's own stream, in order, so an intermediate array
  /// can go back to PyTorch as soon as the kernel that reads it is launched.
  ///
  /// An array nobody needs again is written over where a kernel can do that: what
  /// a kernel before made, and `x` itself with `spend`.  With `add` the answer is
  /// added to `out` if the last kernel can; what comes back is another array if
  /// it cannot.
  PyObject *run(PyObject *x, PyObject *out, bool spend, bool add) const {
    if (!borrow)
      return submit(x, out, spend, add);
    Ref finish(PyObject_CallFunctionObjArgs(borrow.get(), x, out ? out : Py_None, nullptr));
    if (!finish)
      return nullptr;
    if (finish.get() == Py_None)
      return submit(x, out, spend, add);

    // A side stream may need to wait for work already queued even on failure.
    auto unwind = [&] {
      PyObject *type, *value, *trace;
      PyErr_Fetch(&type, &value, &trace);
      Ref done(PyObject_CallFunctionObjArgs(finish.get(), Py_None, nullptr));
      if (!done)
        PyErr_Clear();
      PyErr_Restore(type, value, trace);
    };
    Ref result;
    try {
      result = Ref(submit(x, out, spend, add));
    } catch (const std::bad_alloc &) {
      PyErr_NoMemory();
    } catch (const std::exception &e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
      PyErr_SetString(PyExc_RuntimeError, "generated kernel failed");
    }
    if (!result) {
      unwind();
      return nullptr;
    }
    Ref done(PyObject_CallFunctionObjArgs(finish.get(), result.get(), nullptr));
    return done ? result.release() : nullptr;
  }

  PyObject *submit(PyObject *x, PyObject *out, bool spend, bool add) const {
    Ref at = Ref::borrowed(x);
    bool failed;
    int64_t from = address(x, failed);
    if (failed)
      return nullptr;
    if (passes)
      return together(from, out, add);
    if (clear)
      clear();
    for (const Stage &s : stages) {
      const bool last = &s == &stages.back(), spent = spend || &s != &stages.front();
      if (s.card) {
        if (!lined(s, at, from, last ? out : nullptr, spent, add))
          return nullptr;
        continue;
      }
      const bool adds = last && out && add && s.adds;
      PyObject *there = last && !(add && !adds) ? out : nullptr; // where it is wanted
      if (adds || (!there && spent && s.in_place)) {
        const int64_t to = adds ? address(there, failed) : from;
        if (failed)
          return nullptr;
        int answer;
        {
          Unlocked unlocked;
          answer = s.alone(from, to, spent, adds);
        }
        if (!count(answer, false)) // it has said that it takes the product
          return nullptr;
        if (adds)
          at = Ref::borrowed(there);
        from = to;
        continue;
      }
      Ref y = there ? Ref::borrowed(there) : blank(s);
      const int64_t to = y ? address(y.get(), failed) : 0;
      if (!y || failed)
        return nullptr;
      int answer;
      {
        Unlocked unlocked;
        answer = s(from, to, spent);
      }
      if (s.line && !count(answer, s.plain != nullptr))
        return nullptr;
      at = std::move(y);
      from = to;
    }
    if (error) {
      const char *said = error();
      if (said && *said) {
        PyErr_Format(PyExc_RuntimeError, "mrlang CUDA kernel failed: %s", said);
        return nullptr;
      }
    }
    return at.release();
  }

  /// A line kernel of a card on the array `at`, which lies at `from`: both are its
  /// answer's afterwards.  `out`: where that is wanted, or null.
  bool lined(const Stage &s, Ref &at, int64_t &from, PyObject *out, bool spent, bool add) const {
    const auto well = [](int answer) {
      if (answer > 0)
        PyErr_Format(PyExc_RuntimeError, "mrlang line kernel failed with code %d", answer);
      return answer <= 0 && answer != -2;
    };
    bool failed = false;
    if (out && add) {
      const int64_t to = *s.card->adds ? address(out, failed) : 0;
      if (failed)
        return false;
      const int answer = to ? s.on_card(from, to, true) : -1;
      if (!well(answer))
        return false;
      if (answer == 0) {
        at = Ref::borrowed(out);
        from = to;
        return true;
      }
      out = nullptr; // another array comes back
    }
    int64_t to = from;
    if (!out && spent && s.same && s.over(from))
      return well(s.on_card(from, to, false));
    Ref y = out ? Ref::borrowed(out) : blank(s);
    to = y ? address(y.get(), failed) : 0;
    if (!y || failed || !well(s.on_card(from, to, false)))
      return false;
    at = std::move(y);
    from = to;
    return true;
  }

  PyObject *together(int64_t from, PyObject *out, bool add) const {
    Ref y = out ? Ref::borrowed(out) : blank(stages.back());
    bool failed = false, counted;
    const int64_t to = y ? address(y.get(), failed) : 0;
    if (!y || failed)
      return nullptr;
    const int answer = (*passes)(from, to, out && add, counted);
    if (answer < 0 && PyErr_Occurred())
      return nullptr;
    if (answer)
      return PyErr_Format(PyExc_RuntimeError, "the passes of a product did not run (%d)", answer);
    return counted && !count(0, false) ? nullptr : y.release();
  }

  /// A new array for what a kernel makes.
  Ref blank(const Stage &s) const {
    Ref args(PyTuple_Pack(1, s.shape.get()));
    return Ref(args ? PyObject_Call(torch.empty, args.get(), options.get()) : nullptr);
  }

  /// Whether `x` is what the kernels read, as it is, and nothing is to be
  /// recorded about it: 1, 0, or negative for an error.
  int plain(PyObject *x) const {
    if (reinterpret_cast<PyObject *>(Py_TYPE(x)) != torch.tensor)
      return 0;
    Ref inside(PyObject_CallNoArgs(torch.transforms)); // first: they answer for `x`
    if (!inside)
      return -1;
    if (inside.get() != Py_None)
      return 0;
    Ref kind(PyObject_GetAttr(x, names.dtype));
    if (!kind)
      return -1;
    if (kind.get() != dtype.get())
      return 0;
    Ref where(PyObject_CallMethodObjArgs(x, names.get_device, nullptr));
    const long place = where ? PyLong_AsLong(where.get()) : -2;
    if (PyErr_Occurred())
      return -1;
    if (place != device)
      return 0;
    Ref size(PyObject_GetAttr(x, names.shape));
    int yes = size ? PyObject_RichCompareBool(size.get(), shape.get(), Py_EQ) : -1;
    if (yes <= 0)
      return yes;
    if ((yes = asks(x, names.is_contiguous)) <= 0)
      return yes;
    for (PyObject *name : {names.is_conj, names.is_neg})
      if ((yes = asks(x, name)) != 0)
        return yes < 0 ? yes : 0;
    Ref wants(PyObject_GetAttr(x, names.requires_grad));
    if (!wants)
      return -1;
    if (wants.get() == Py_True) {
      Ref on(PyObject_CallNoArgs(torch.grad_enabled));
      if (!on)
        return -1;
      if (on.get() == Py_True)
        return 0;
    }
    Ref level(PyObject_GetAttr(torch.forward, names.level));
    const long depth = level ? PyLong_AsLong(level.get()) : 0;
    if (PyErr_Occurred())
      return -1;
    if (depth >= 0)
      return 0;
    if (current) { // kernels go to the current card
      Ref now(PyObject_CallNoArgs(current.get()));
      const long card = now ? PyLong_AsLong(now.get()) : -1;
      if (PyErr_Occurred())
        return -1;
      if (card != device)
        return 0;
    }
    return 1;
  }
};

/// The C functions Python may call by address, each a line here.  Behind an
/// array's `Address` Python may give the tensor itself.
PyMethodDef library[] = {
    // mrlang_cpu_adam and mrlang_cuda_adam (runtime/solvers.h): x, m, v, g, w,
    // n, wide, beta1, beta2, step, eps, t, and the threads, or scalars and stream
    foreign<void(Address, Address, Address, Address, Address, int64_t, int, double, double, double,
                 double, int64_t, int)>("cpu_adam"),
    foreign<void(Address, Address, Address, Address, Address, int64_t, int, double, double, double,
                 double, int64_t, Address, Address)>("cuda_adam"),
};

/// The function called `name` in the list above, at `at`.
PyObject *function(PyObject *name, PyObject *at) {
  for (PyMethodDef &f : library)
    if (PyUnicode_CompareWithASCIIString(name, f.ml_name) == 0)
      return PyCFunction_NewEx(&f, at, nullptr);
  PyErr_SetObject(PyExc_KeyError, name);
  return nullptr;
}

// --- a kernel called once -----------------------------------------------------------

/// The words of a call as they are written, at most MAX_ARGS.
struct Words {
  int64_t a[MAX_ARGS];
  int count = 0;

  bool add(int64_t word) {
    if (count == MAX_ARGS) {
      PyErr_Format(PyExc_ValueError, "a kernel of more than %d arguments", MAX_ARGS);
      return false;
    }
    a[count++] = word;
    return true;
  }
  /// The numbers of a tuple.
  bool add(const Ref &numbers) {
    if (!numbers)
      return false;
    const Tuple all{numbers.get()};
    const Py_ssize_t size = all.size(); // negative, with an exception, if not a tuple
    for (Py_ssize_t i = 0; i < size; ++i)
      if (!add(all.at<int64_t>(i)) || PyErr_Occurred())
        return false;
    return size >= 0;
  }
  /// An integer, or a tensor's memref: its address twice, 0, shape and strides.
  bool add(PyObject *item) {
    if (PyLong_Check(item))
      return add(From<int64_t>::get(item)) && !PyErr_Occurred();
    bool failed;
    const int64_t at = address(item, failed);
    return !failed && add(at) && add(at) && add(int64_t(0)) &&
           add(Ref(PyObject_GetAttr(item, names.shape))) &&
           add(Ref(PyObject_CallMethodObjArgs(item, names.stride, nullptr)));
  }
};

/// kernel(function, clear, error, ...): a compiled kernel with these tensors
/// and integers; the second and third are a card's error state, or 0.
PyObject *kernel(PyObject *, PyObject *const *args, Py_ssize_t count) {
  if (count < 3) {
    PyErr_SetString(PyExc_TypeError, "takes a function and a card's error state");
    return nullptr;
  }
  void *at[3];
  for (int i = 0; i < 3; ++i) {
    at[i] = PyLong_AsVoidPtr(args[i]);
    if (PyErr_Occurred())
      return nullptr;
  }
  Words words;
  for (Py_ssize_t i = 3; i < count; ++i)
    if (!words.add(args[i]))
      return nullptr;
  const Caller how = caller(std::size_t(words.count), std::make_index_sequence<MAX_ARGS + 1>{});
  try {
    Unlocked unlocked;
    if (at[1])
      reinterpret_cast<void (*)()>(at[1])();
    how(at[0], words.a, false);
  } catch (const std::bad_alloc &) {
    return PyErr_NoMemory();
  } catch (const std::exception &e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  } catch (...) {
    return PyErr_Format(PyExc_RuntimeError, "generated kernel failed");
  }
  const char *said = at[2] ? reinterpret_cast<const char *(*)()>(at[2])() : nullptr;
  if (said && *said) {
    PyErr_Format(PyExc_RuntimeError, "mrlang CUDA kernel failed: %s", said);
    return nullptr;
  }
  return none();
}

// --- the type -----------------------------------------------------------------------

PyObject *run(const Plan &plan, PyObject *x, PyObject *out, bool spend, bool add) {
  if (PyErr_Occurred())
    return nullptr;
  return plan.run(x, out == Py_None ? nullptr : out, spend, add);
}

PyObject *borrow(Plan &plan, PyObject *before) {
  if (plan.borrow)
    return PyErr_Format(PyExc_RuntimeError, "CUDA launch already bound");
  plan.borrow = Ref::borrowed(before);
  return none();
}

PyObject *attempt(const Plan &plan, PyObject *x) {
  const int yes = plan.plain(x);
  if (yes < 0)
    return nullptr;
  if (!yes)
    return none();
  return plan.run(x, nullptr, false, false);
}

/// Whether `attempt` would run the kernels.
PyObject *takes(const Plan &plan, PyObject *x) {
  const int yes = plan.plain(x);
  return yes < 0 ? nullptr : PyBool_FromLong(yes);
}

/// (the address of a `Lines`, that of its `adds`, whether it says what it can write over,
/// PyTorch's stream now, the address of another, what holds the first two)
std::unique_ptr<CardLines> card_lines(Tuple item, Py_ssize_t count) {
  auto made = std::make_unique<CardLines>();
  if (!PyErr_Occurred())
    made->at = static_cast<const mrlang_lines_call::Lines *>(item.at<Address>(0).at);
  if (!PyErr_Occurred())
    made->adds = static_cast<int64_t *>(item.at<Address>(1).at);
  if (!PyErr_Occurred())
    made->asked = item.at<bool>(2);
  const auto object = [&](Py_ssize_t i) {
    PyObject *o = PyErr_Occurred() ? nullptr : PyTuple_GetItem(item.items, i);
    return Ref::borrowed(o);
  };
  made->stream = {object(3), object(4)};
  made->owner = object(5);
  if (!PyErr_Occurred() && count > mrlang_lines_call::MAX_ARGS)
    PyErr_Format(PyExc_ValueError, "a line kernel of %zd arguments", count);
  return PyErr_Occurred() ? nullptr : std::move(made);
}

/// (function, arguments, where the output's begin, the output's shape, the
/// function that stands in for a line kernel or 0, whether it is one, the settings of
/// the line kernel's library or 0, and for a line kernel of a card what `CardLines` is
/// made of, or None)
bool add_stage(Plan &plan, Tuple item) {
  void *fn = item.at<Address>(0).at;
  if (PyErr_Occurred())
    return false;
  const auto words = item.at<Tuple>(1);
  if (PyErr_Occurred())
    return false;
  const auto output = item.at<int64_t>(2);
  if (PyErr_Occurred())
    return false;
  const auto shape = item.at<Tuple>(3);
  if (PyErr_Occurred())
    return false;
  void *plain = item.at<Address>(4).at;
  if (PyErr_Occurred())
    return false;
  const bool line = item.at<bool>(5);
  void *tune = item.at<Address>(6).at;
  if (PyErr_Occurred())
    return false;
  const Py_ssize_t count = words.size();
  if (count > MAX_ARGS || output < 2 || output + 2 > count) {
    PyErr_Format(PyExc_ValueError, "a kernel of %zd arguments, the output's from %zd on", count,
                 Py_ssize_t(output));
    return false;
  }
  Stage s{fn,
          caller(std::size_t(count), std::make_index_sequence<MAX_ARGS + 1>{}),
          {},
          std::size_t(output),
          Ref::borrowed(shape.items),
          plain,
          line,
          reinterpret_cast<int (*)(int, int)>(tune)};
  for (Py_ssize_t i = 0; i < count; ++i) {
    s.args.push_back(words.at<int64_t>(i));
    if (PyErr_Occurred())
      return false;
  }
  PyObject *before = plan.stages.empty() ? plan.shape.get() : plan.stages.back().shape.get();
  const int same = PyObject_RichCompareBool(before, s.shape.get(), Py_EQ);
  if (same < 0)
    return false;
  s.same = same > 0;
  s.ask(s.same);
  PyObject *card = item.size() > 7 ? PyTuple_GetItem(item.items, 7) : Py_None;
  if (!card)
    return false;
  if (card != Py_None && !(s.card = card_lines(From<Tuple>::get(card), count)))
    return false;
  plan.stages.push_back(std::move(s));
  return true;
}

/// (mrlang_lines_any_run, the passes, who owns them), and for a card
/// (mrlang_lines_stream, mrlang_lines_ends, its stream now, the address of another
/// stream, what gives idle memory back)
bool add_passes(Plan &plan, Tuple item) {
  if (PyErr_Occurred())
    return false;
  auto p = std::make_unique<Passes>();
  p->start = reinterpret_cast<decltype(p->start)>(item.at<Address>(0).at);
  if (PyErr_Occurred())
    return false;
  p->at = item.at<Address>(1).at;
  if (PyErr_Occurred())
    return false;
  const auto object = [&](Py_ssize_t i) {
    PyObject *o = PyErr_Occurred() ? nullptr : PyTuple_GetItem(item.items, i);
    return Ref::borrowed(o);
  };
  p->owner = object(2);
  if (item.size() > 3) {
    p->stream = reinterpret_cast<void (*)(void *)>(item.at<Address>(3).at);
    if (PyErr_Occurred())
      return false;
    p->ends = reinterpret_cast<void (*)(const void *)>(item.at<Address>(4).at);
    p->now = {object(5), object(6)};
    p->room = object(7);
  }
  if (PyErr_Occurred())
    return false;
  plan.passes = std::move(p);
  return true;
}

PyObject *make(PyObject *of, Tuple stages, Tuple shape, PyObject *dtype, int device,
               PyObject *options, Address clear, Address error, PyObject *current,
               PyObject *passes) {
  if (PyErr_Occurred())
    return nullptr;
  if (!torch.empty) {
    PyErr_SetString(PyExc_RuntimeError, "setup has not been called");
    return nullptr;
  }
  auto *type = reinterpret_cast<PyTypeObject *>(of);
  Plan *plan = new Plan;
  Ref self = holder(type, plan); // which frees it
  if (!self)
    return nullptr;
  plan->shape = Ref::borrowed(shape.items);
  plan->dtype = Ref::borrowed(dtype);
  plan->options = Ref::borrowed(options);
  plan->device = device;
  plan->clear = reinterpret_cast<void (*)()>(clear.at);
  plan->error = reinterpret_cast<const char *(*)()>(error.at);
  if (current != Py_None)
    plan->current = Ref::borrowed(current);
  for (Py_ssize_t i = 0; i < stages.size(); ++i) {
    const auto item = stages.at<Tuple>(i);
    if (PyErr_Occurred() || !add_stage(*plan, item))
      return nullptr;
  }
  if (plan->stages.empty()) {
    PyErr_SetString(PyExc_ValueError, "a plan without kernels");
    return nullptr;
  }
  if (passes != Py_None && !add_passes(*plan, From<Tuple>::get(passes)))
    return nullptr;
  return self.release();
}

/// A type's `tp_new` from a function whose first parameter is the type.
template <auto F> PyObject *made(PyTypeObject *type, PyObject *args, PyObject *) {
  std::vector<PyObject *> given{reinterpret_cast<PyObject *>(type)};
  for (Py_ssize_t i = 0; i < PyTuple_Size(args); ++i)
    given.push_back(PyTuple_GetItem(args, i));
  return Method<F>::fast(nullptr, given.data(), Py_ssize_t(given.size()));
}

PyTypeObject *launch_type; // set when the module is made

PyMethodDef launch_methods[] = {
    python<borrow>("borrow", "borrow(before): protect the addresses before every submission"),
    python<run>("run", "run(x, out, spend, add): the kernels on x, contiguous and of the planned "
                       "kind, which may be written over with spend; into out unless None, added "
                       "to it with add, or another array comes back"),
    python<attempt>("attempt", "attempt(x): the same with every condition checked; None if one is "
                               "not met"),
    python<takes>("takes", "takes(x): whether every condition of attempt is met"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot launch_slots[] = {
    {Py_tp_doc, const_cast<char *>("The kernels of one plan with their arguments packed.")},
    {Py_tp_new, reinterpret_cast<void *>(made<make>)},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Plan>)},
    {Py_tp_methods, launch_methods},
    {0, nullptr}};

PyType_Spec launch_spec = {"mrlang_call.Launch", sizeof(Holder<Plan>), 0, Py_TPFLAGS_DEFAULT,
                           launch_slots};

// --- an operator that has run before -------------------------------------------------

/// What is asked before each short run of an operator beside what `attempt` asks of its
/// input: whether something was written into the weights, and whether the memory settings
/// still let it run whole.
struct Ready {
  Ref launch;
  std::vector<std::pair<Ref, int64_t>> counts; // tensors and their `_version` when planned
  Ref whole;                                   // for how many seconds it runs whole with these
                                               // settings, or None; null: always
  Ref solve;                                   // the solve this thread is in, or None
  Ref has, get, key;                           // PyTorch's settings of this thread
  Ref standard;                                // the settings where it has none under `key`
  Ref approved;                                // those that `whole` last said yes to
  double until = 0;                            // when that ends

  static double clock() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  /// 1, 0, or negative for an error.
  int stands() {
    for (const auto &[counter, then] : counts) {
      Ref now(PyObject_GetAttr(counter.get(), names.version));
      const int64_t n = now ? PyLong_AsLongLong(now.get()) : -1;
      if (PyErr_Occurred())
        return -1;
      if (n != then)
        return 0;
    }
    if (!whole)
      return 1;
    Ref known(PyObject_CallFunctionObjArgs(has.get(), key.get(), nullptr));
    const int own = known ? PyObject_IsTrue(known.get()) : -1;
    if (own < 0)
      return -1;
    Ref now = own ? Ref(PyObject_CallFunctionObjArgs(get.get(), key.get(), nullptr))
                  : Ref::borrowed(standard.get());
    if (!now)
      return -1;
    Ref inside(PyObject_CallNoArgs(solve.get())); // which has memory of its own
    if (!inside)
      return -1;
    const bool alone = inside.get() == Py_None;
    const double at = clock();
    if (alone && now.get() == approved.get() && at < until)
      return 1;
    Ref said(PyObject_CallNoArgs(whole.get()));
    if (!said || said.get() == Py_None)
      return said ? 0 : -1;
    const double seconds = PyFloat_AsDouble(said.get());
    if (PyErr_Occurred())
      return -1;
    if (alone) { // the settings are never changed, only replaced
      approved = std::move(now);
      until = at + seconds;
    }
    return 1;
  }
};

PyObject *ready_attempt(Ready &ready, PyObject *x) {
  const int yes = ready.stands();
  if (yes < 0)
    return nullptr;
  return yes ? attempt(*reinterpret_cast<Holder<Plan> *>(ready.launch.get())->held, x) : none();
}

/// (a Launch, ((counter, version), ...), whole or None, solve, has, get, key, standard)
PyObject *ready_make(PyObject *of, PyObject *launch, Tuple counts, PyObject *whole, PyObject *solve,
                     PyObject *has, PyObject *get, PyObject *key, PyObject *standard) {
  if (PyErr_Occurred())
    return nullptr;
  if (Py_TYPE(launch) != launch_type) {
    PyErr_SetString(PyExc_TypeError, "a Launch is wanted");
    return nullptr;
  }
  auto ready = std::make_unique<Ready>();
  ready->launch = Ref::borrowed(launch);
  for (Py_ssize_t i = 0; i < counts.size(); ++i) {
    const auto pair = counts.at<Tuple>(i);
    PyObject *counter = PyErr_Occurred() ? nullptr : PyTuple_GetItem(pair.items, 0);
    const int64_t then = counter ? pair.at<int64_t>(1) : 0;
    if (PyErr_Occurred())
      return nullptr;
    ready->counts.emplace_back(Ref::borrowed(counter), then);
  }
  if (whole != Py_None)
    ready->whole = Ref::borrowed(whole);
  ready->solve = Ref::borrowed(solve);
  ready->has = Ref::borrowed(has);
  ready->get = Ref::borrowed(get);
  ready->key = Ref::borrowed(key);
  ready->standard = Ref::borrowed(standard);
  return holder(reinterpret_cast<PyTypeObject *>(of), ready.release()).release();
}

PyMethodDef ready_methods[] = {
    python<ready_attempt>("attempt", "attempt(x): that of the Launch, or None where something "
                                     "was written into the weights or the settings forbid it"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot ready_slots[] = {
    {Py_tp_doc, const_cast<char *>("An operator that has run before, with what lets it run again.")},
    {Py_tp_new, reinterpret_cast<void *>(made<ready_make>)},
    {Py_tp_dealloc, reinterpret_cast<void *>(dealloc<Ready>)},
    {Py_tp_methods, ready_methods},
    {0, nullptr}};

PyType_Spec ready_spec = {"mrlang_call.Ready", sizeof(Holder<Ready>), 0, Py_TPFLAGS_DEFAULT,
                          ready_slots};

} // namespace

#include "choice.h"
#include "walk.h"

namespace {

int64_t core_cache() { return mrlang::core_cache(); }

PyObject *setup(PyObject *tensor, PyObject *empty, PyObject *grad_enabled, PyObject *transforms,
                PyObject *forward, PyObject *counts, Address ends) {
  if (PyErr_Occurred())
    return nullptr;
  torch.ends = static_cast<const int64_t *>(ends.at);
  const std::pair<PyObject **, PyObject *> all[] = {{&torch.tensor, tensor},
                                                    {&torch.empty, empty},
                                                    {&torch.grad_enabled, grad_enabled},
                                                    {&torch.transforms, transforms},
                                                    {&torch.forward, forward},
                                                    {&torch.counts, counts}};
  for (const auto &[to, given] : all)
    Ref old(std::exchange(*to, Ref::borrowed(given).release()));
  return none();
}

PyMethodDef functions[] = {
    python<setup>("setup", "setup(Tensor, empty, is_grad_enabled, transform, forward_ad, counts, "
                           "the address of _ENDS_AT)"),
    python<function>("function", "function(name, address): a function of a loaded library"),
    {"kernel", method(kernel), METH_FASTCALL,
     "kernel(address, clear, error, ...): a compiled kernel with these tensors and integers"},
    // the choice of a least-squares solver (runtime/common/choice.h)
    python<choice_sizes>("solver_sizes", "solver_sizes(image, data, both): bytes of the vectors "
                                         "of lsmr, lsqr and cg"),
    python<choice_iterative>("solver_iterative", "solver_iterative(problem): method, reason"),
    python<choice_admit>("solver_admit", "solver_admit(problem): why lsmr, lsqr, cg and direct "
                                         "are not eligible, and the choice of structure"),
    python<choice_pick>("solver_pick", "solver_pick(times, baseline): index, reason"),
    python<choice_tune>("solver_tune", "solver_tune(problem, check, adaptive, rounds, samples, "
                                       "solve, memory, clock): see runtime/common/choice.h"),
    // several stencils in one launch (runtime/common/walks.h)
    python<stencil_alone>("stencil_alone", "stencil_alone(grid, step, bytes, machine): seconds"),
    python<stencil_walk>("stencil_walk", "stencil_walk(grid, steps, bytes, machine, tile): seconds, "
                                         "threads, shared bytes, places worked out and tile of "
                                         "the best launch, or None"),
    // the planner's arithmetic (runtime/common/cost.h)
    answers<mrlang::cost::between>("between", "between(spatial, lengths, host): bytes"),
    answers<mrlang::cost::shared>("shared", "shared(spatial, rank, real, storage, host, lengths): "
                                            "bytes"),
    answers<mrlang::cost::streamed>("streamed", "streamed(spatial, rank, real, storage, unit, "
                                                "slots): bytes"),
    answers<mrlang::pieces::cuts>("cuts", "cuts(between, kernels): where a product is cut into "
                                          "pieces that have a kernel"),
    answers<mrlang::pieces::waists>("waists", "waists(between, ends): where a product is cut "
                                    "so that no more than its ends lies in between"),
    answers<mrlang::pieces::stages>("stages", "stages(between, mixes): where a matrix over images "
                                    "at an end of a product ends as a stage of its own"),
    answers<mrlang::cost::accepted>("accepted", "accepted(held, reference, budget)"),
    answers<mrlang::cost::columned>("columned", "columned(coils, image, card): whether a few places of the "
                                                "readout go through all coils"),
    answers<mrlang::cost::made_inside>("made_inside",
                                       "made_inside(coils, image): whether maps of k-space "
                                       "kernels are made in the kernel of a regular pattern"),
    answers<mrlang::cost::large>("large", "large(bytes): whether a function is kept as bfloat16 "
                                          "and may stay on the host"),
    answers<mrlang::cost::narrow>("narrow", "narrow(places, rank)"),
    answers<mrlang::cost::slots>("slots", "slots(unit, budget)"),
    answers<mrlang::cost::folds>("folds", "folds(spatial, lengths, whole, up, samples, budget)"),
    answers<mrlang::cost::divided>("divided", "divided(spatial, rank, real, item, count, maps, "
                                              "budget, lean): axes"),
    answers<mrlang::cost::model_apart>("model_apart", "model_apart(points, budget)"),
    answers<mrlang::cost::series_apart>("series_apart", "series_apart(card, points)"),
    answers<mrlang::cost::sets_apart>("sets_apart", "sets_apart(points, budget)"),
    answers<mrlang::cost::segments_stacked>("segments_stacked", "segments_stacked(segments, "
                                                                "samples, voxels, axes, budget, card, "
                                                                "chains, one)"),
    answers<mrlang::cost::segments_in_cache>("segments_in_cache", "segments_in_cache(segments, "
                                                                  "points, budget, card)"),
    answers<mrlang::arrange::item_orders>("item_orders", "Candidate permutations for items"),
    answers<mrlang::arrange::active_ramps>("active_ramps", "Active affine Fourier ramps in order"),
    python<volume_order>("volume_order", "volume_order(rank, axes, automatic, probe): first "
                                        "independent plane order and binding"),
    answers<mrlang::arrange::volume_orders>("volume_orders", "volume_orders(rank, axes, automatic): "
                                                            "candidate plane permutations"),
    python<solver_copy_layout>("solver_copy", "solver_copy(kind, input, output, args, adjoint, "
                                              "threads): packed solver descriptor or None"),
    python<bind_family>("bind_family", "Bind a summed layout and decide when to try frames"),
    answers<arrange::place_moves>("place_moves", "Checked per-place changes to memref arguments"),
    answers<arrange::block_offsets>("block_offsets", "Dense block partition offsets"),
    answers<arrange::split_cycles>("split_cycles", "In-place return of ADMM split components"),
    answers<arrange::square_view>("square_view", "Aligned tiled copy layout, or empty"),
    answers<arrange::transform_stages>("transform_stages", "Views for separable line passes"),
    answers<arrange::unit_axes>("unit_axes", "Unit axes removable across all product edges"),
    python<bind_frames>("bind_frames", "Select and bind an independent axis or original frames"),
    python<direct_parts>("direct_parts", "Whether a solver should run directly over the parts"),
    python<place_candidates>("place_candidates", "Order legal layouts under the solve budget"),
    answers<mrlang::arrange::queued_product>("queued_product", "Seconds for all staggered slabs"),
    python<bind_places>("bind_places", "bind_places(products, priors, terms, solve, asked, order, "
                                       "bind): select the first legal bindable layout"),
    python<arrange_places>("places", "places(products, priors, terms, solve, asked, order): which of "
                                     "the products, and so many places at a time; 0 for all"),
    python<arrange_apart>("apart_on_card", "apart_on_card(product, solve, whole, few, size, maps, "
                                           "terms, memory, turns): whether a card solves for so many "
                                           "places at a time, by the seconds of a product"),
    python<arrange_ordered>("ordered", "ordered(product, solve, order): whether a solve on a "
                                       "processor has its axes in the order of the product"),
    answers<mrlang::arrange::open>("may_part", "may_part(applications, asked): whether a solve "
                                               "may go a few places at a time at all"),
    python<plan_frames>("plan_frames", "plan_frames(image, axes, shape, stride, at, coupled, "
                                     "reads, whole, brought, solve, asked): frame program"),
    python<recurrence>("recurrence", "recurrence(steps, initial, step, last): final carry"),
    answers<mrlang::list::Step::seriesLayout>("series_layout", "Working set for a series"),
    answers<mrlang::list::Step::carries>("block_carries", "Momentum of a shifted block"),
    python<walk_blocks>("walk_blocks", "Run a shifted block wavefront and return live peaks"),
    python<block_passes>("block_passes", "Group iterations under a place budget"),
    python<visit_parts>("visit_parts", "visit_parts(count, width, copies, reuse, run): "
                                       "execute run(first, committed, image) for each slab"),
    python<separate_frames>("separate_frames", "separate_frames(image, shape, stride, at): "
                                             "original axes and frame view for a solver"),
    python<frame_layout>("frame_layout", "frame_layout(shape, stride, at, size): axes of the "
                                         "frames and their strides before and after the carry"),
    python<arrange_items>("items", "items(count, each, whole, brought, solve, asked): so many "
                                   "frames, phases or contrasts at a time; 0 for all"),
    python<arrange_crowded>("crowded", "crowded(points, solve): whether the vectors of a solve "
                                       "of so many points are more than its budget holds"),
    python<arrange_fits>("fits", "fits(product, solve, asked, order): so many places of a fit "
                                 "of a signal model at a time; 0 for all"),
    python<arrange_turned>("turned_on_card", "turned_on_card(applications, copy, points, spare, "
                                             "copies, lend, asked): the maps as they lie, 1 with "
                                             "a copy of them, 2 turned where they lie"),
    answers<mrlang::cost::line>("line", "line(n, library): nanoseconds a point"),
    answers<mrlang::cost::line_length>("line_length", "Preferred padded transform length"),
    answers<mrlang::cost::line_grid>("line_grid", "One supported convolution grid or none"),
    answers<mrlang::cost::line_callbacks>("line_callbacks", "Whether to compare cuFFT callbacks"),
    answers<mrlang::cost::longer_grid>("longer_grid", "Whether a padded line kernel wins"),
    answers<mrlang::cost::zero_filled>("zero_filled", "zero_filled(n, library): a length"),
    answers<mrlang::cost::by_sets>("by_sets", "by_sets(spatial, whole, library): nanoseconds"),
    answers<mrlang::cost::by_lines>("by_lines", "by_lines(spatial, lengths, library): "
                                                "nanoseconds"),
    python<uncertainty_plan>("uncertainty_plan", "cost of pullbacks and streamed moments"),
    answers<mrlang::budget::probe_width>("probe_width", "bounded concurrent probe directions"),
    answers<mrlang::budget::draw_parts>("draw_parts", "indexed sources under one draw budget"),
    python<whole_maps>("whole_maps", "Whether to keep all expanded coil maps for a product"),
    answers<mrlang::budget::allowed>("allowed", "allowed(free, own, headroom, asked or -1): bytes"),
    answers<mrlang::budget::retain>("retain", "retain(room, workspace, bytes, inspect, work, "
                                            "hits, attempts): keep a reusable artifact"),
    answers<mrlang::budget::waiting>("waiting", "waiting(vectors, parts, one, room, need): how "
                                                "many of a solver's arrays wait on the host"),
    answers<mrlang::budget::kept>("kept", "kept(memory, calls, later, patches, cost, inside, "
                                          "image, weights): patches that stay recorded"),
    answers<patches::room>("room", "room(held, highest): bytes a network takes for speed alone"),
    answers<patches::small>("small", "small(each, batch): whether a graph may stay"),
    answers<patches::recording>("recording", "recording(each, batch, patches): whether it pays"),
    answers<patches::parked>("parked", "parked(size, seconds): whether a network leaves the card"),
    answers<patches::together>("together", "together(asked, found, limit, each, budget): patches"),
    answers<patches::recorded>("recorded", "recorded(asked, limit, first, more, room, budget): "
                                          "patches of a pass with its gradient"),
    answers<patches::planes>("planes", "planes(area, budget or -1, images, waiting, widths, card): "
                                       "planes that go through a network together"),
    python<patches_judged>("judged", "judged(left, now, best, known, rate, load): the same four "
                                    "after a way of running patches was timed"),
    python<training_graphs>("training_graphs", "training_graphs(bytes, iterations, solves, "
                            "denoiser, card, frames, budget, preview, count, width): "
                            "held bytes, keep, whole, per-part allowance"),
    python<patches_resumed>("resumed", "resumed(best, known, tried, load): the same four when a "
                                       "call begins after that has ended"),
    answers<mrlang::slabs::fold_volumes>("fold_volumes", "fold_volumes(planes, innermost, "
                                                         "threads): bytes"),
    answers<mrlang::slabs::fold_sums>("fold_sums", "fold_sums(lines, readout, coils, threads): bytes"),
    python<scheduled_cut>("scheduled_cut", "scheduled_cut(factors, loop): bind a slab loop"),
    python<cut>("cut", "cut(factors): the part of a product that goes slab by slab, or None"),
    python<counted_new>("counted", "counted(factors): a product, to count what it does to memory"),
    python<schedules_found>("schedules", "schedules(machine, coils, rank, spatial, long, whole, "
                                         "storage, real, has, fast, slots, kept): "
                                         "(way, seconds, bytes, splits, slots) of each"),
    python<gridded_on_card>("gridded_on_card", "gridded_on_card(machine, coils, rank, spatial, "
                                               "samples, tolerance, upsampling): (seconds, "
                                               "bytes)"),
    python<gridded_on_host>("gridded_on_host", "gridded_on_host(processor, reached, coils, rank, "
                                               "spatial, long, samples, tolerance, upsampling): "
                                               "whether that is faster than the convolution"),
    answers<schedules::crossed>("crossed", "crossed(work, unit, units, slots, crossing): seconds"),
    answers<schedules_best>("best_schedule", "best_schedule(ways, seconds, bytes, splits, slots, "
                                             "budget, rank, image): which"),
    python<machines_known>("machines", "machines(): cards by name with their raw speeds, what "
                                       "operators reach of a card's, and of a processor's"),
    python<machines_scaled>("scaled", "scaled(machine, reached): what operators do in a second"),
    python<machines_shipped>("shipped", "shipped(threads, library, wide): the processor taken "
                                        "where none may be measured"),
    answers<machines::near>("near", "near(seconds, runs): the ways worth a trial"),
    answers<machines::taken>("taken", "taken(seconds, held): the way that runs"),
    python<card_seconds>("card_seconds", "card_seconds(passes, machine, generated)"),
    python<host_seconds>("host_seconds", "host_seconds(trips, processor, reached)"),
    python<host_rate>("host_rate", "host_rate(processor, far, busy): bytes a second"),
    answers<core_cache>("core_cache", "core_cache(): the bytes a core keeps to itself"),
    answers<host::coils_at_once>("coils_at_once", "coils_at_once(each, coils, threads, whole, "
                                                  "target)"),
    answers<host::groups>("groups", "groups(coils, some): how many calls take how many"),
    answers<mrlang::indexed::sparse_enough>("sparse_lines", "Check the acquired line density"),
    answers<mrlang::indexed::phase_rank>("phase_rank", "Select trailing phase axes for a list"),
    answers<mrlang::indexed::readout_edges>("readout_edges", "Find neighbours through row views"),
    answers<mrlang::indexed::admit>("indexed_lines_admit", "indexed_lines_admit: whether the "
                                                                     "acquired-line schedule saves memory"),
    python<indexed_lines_pays>("indexed_lines_pays", "indexed_lines_pays(phase encodes, sampling, "
                                                     "machine): whether it is faster on a card"),
    answers<mrlang::indexed::canonicalize>("indexed_lines_table", "indexed_lines_table: canonicalize "
                                                                 "sampled phase indices and weights"),
    answers<readout_convolution>("readout_convolution", "readout_convolution(matrix, n, length, out): "
                                                        "whether a readout's step is a convolution"),
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef definition = {PyModuleDef_HEAD_INIT,
                          "mrlang_call",
                          nullptr,
                          -1,
                          functions,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr};

} // namespace

MRLANG_EXPORT PyObject *PyInit_mrlang_call(void) {
  const std::pair<PyObject **, const char *> all[] = {
      {&data_ptr, "data_ptr"},           {&names.is_contiguous, "is_contiguous"},
      {&names.is_conj, "is_conj"},       {&names.is_neg, "is_neg"},
      {&names.get_device, "get_device"}, {&names.requires_grad, "requires_grad"},
      {&names.dtype, "dtype"},           {&names.shape, "shape"},
      {&names.stride, "stride"},         {&names.level, "_current_level"},
      {&names.plain, "plain"},           {&names.fused, "fused"},
      {&names.nbytes, "nbytes"},         {&names.narrow, "narrow"},
      {&names.contiguous, "contiguous"}, {&names.resolve_conj, "resolve_conj"},
      {&names.resolve_neg, "resolve_neg"}, {&names.copy_, "copy_"},
      {&names.add_, "add_"},             {&names.version, "_version"}};
  for (const auto &[to, name] : all)
    if (!(*to = PyUnicode_InternFromString(name)))
      return nullptr;
  Ref module(PyModule_Create(&definition));
  if (!module)
    return nullptr;
  const std::pair<const char *, PyType_Spec *> types[] = {
      {"Launch", &launch_spec},
      {"Ready", &ready_spec},
      {"Walk", &walk_spec},
      {"Step", &step_spec},
      {"Compiled", &compiled_spec},
      {"Cut", &cut_spec},
      {"Counted", &counted_spec}};
  for (const auto &[name, spec] : types) {
    PyObject *type = PyType_FromSpec(spec);
    if (!type || PyModule_AddObject(module.get(), name, type) < 0) {
      Py_XDECREF(type);
      return nullptr;
    }
    if (spec == &launch_spec)
      launch_type = reinterpret_cast<PyTypeObject *>(type);
    if (spec == &compiled_spec)
      compiled_type = reinterpret_cast<PyTypeObject *>(type);
    if (spec == &cut_spec)
      cut_type = reinterpret_cast<PyTypeObject *>(type);
    if (spec == &counted_spec)
      counted_type = reinterpret_cast<PyTypeObject *>(type);
  }
  return module.release();
}
