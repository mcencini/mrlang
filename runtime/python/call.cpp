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
// Only the stable ABI of CPython 3.10 is used (METH_FASTCALL is in it from
// there on), so one build serves every later version.  PyTorch is reached
// through its Python objects: linking to it would tie the build to one
// version of it.

#define Py_LIMITED_API 0x030A0000
#include <Python.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#define MRLANG_EXPORT extern "C" __declspec(dllexport)
#else
#define MRLANG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// --- references ---------------------------------------------------------------------

/// An owned reference.
class Ref {
  PyObject *p = nullptr;

public:
  Ref() = default;
  explicit Ref(PyObject *owned) : p(owned) {}
  static Ref borrowed(PyObject *q) {
    Py_XINCREF(q);
    return Ref(q);
  }
  Ref(Ref &&o) noexcept : p(std::exchange(o.p, nullptr)) {}
  Ref &operator=(Ref &&o) noexcept {
    std::swap(p, o.p);
    return *this;
  }
  Ref(const Ref &) = delete;
  ~Ref() { Py_XDECREF(p); }
  explicit operator bool() const { return p != nullptr; }
  PyObject *get() const { return p; }
  PyObject *release() { return std::exchange(p, nullptr); }
};

/// What is asked of tensors, by name; made once.
struct Names {
  PyObject *data_ptr, *is_contiguous, *is_conj, *is_neg, *get_device, *requires_grad, *dtype,
      *shape, *stride, *level, *plain, *fused;
} names;

/// Objects of PyTorch, handed over by `setup`.
struct Torch {
  PyObject *tensor = nullptr;       // torch.Tensor
  PyObject *empty = nullptr;        // torch.empty
  PyObject *grad_enabled = nullptr; // torch.is_grad_enabled
  PyObject *transforms = nullptr;   // the innermost torch.func transform, or None
  PyObject *forward = nullptr;      // torch.autograd.forward_ad: its level
  PyObject *counts = nullptr;       // _runtime.LINE_CALLS, a dict
} torch;

/// A new reference to None.  Py_RETURN_NONE does not count one with the headers
/// of Python 3.12, where None is never freed; in 3.10 and 3.11 it would be.
PyObject *none() { return Ref::borrowed(Py_None).release(); }

/// Whether `object.name()` is true; negative for an error.
int asks(PyObject *object, PyObject *name) {
  Ref said(PyObject_CallMethodObjArgs(object, name, nullptr));
  return said ? PyObject_IsTrue(said.get()) : -1;
}

/// The address of a tensor's data, or null with an exception set.
int64_t address(PyObject *tensor, bool &failed) {
  Ref at(PyObject_CallMethodObjArgs(tensor, names.data_ptr, nullptr));
  const int64_t p = at ? PyLong_AsLongLong(at.get()) : -1;
  failed = p == -1 && PyErr_Occurred();
  return p;
}

// --- kernels ------------------------------------------------------------------------

constexpr int MAX_ARGS = 160;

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

/// One kernel: a function of pointers and 64-bit integers.
struct Stage {
  void *fn;
  Caller how;
  std::vector<int64_t> args; // the first memref is the input's
  std::size_t output;        // where the output's memref starts
  Ref shape;                 // of the output
  void *plain;               // null, or `fn` is a line kernel of the CPU and
                             // this one runs what it answers 1 or 4 to

  /// 0, or the answer of a line kernel.
  int operator()(int64_t in, int64_t out) const {
    int64_t a[MAX_ARGS]; // a copy, as other threads may be in here
    std::copy(args.begin(), args.end(), a);
    a[0] = a[1] = in;
    a[output] = a[output + 1] = out;
    const int answer = how(fn, a, plain != nullptr);
    if (answer == 1 || answer == 4)
      how(plain, a, false);
    return answer;
  }
};

struct Plan {
  std::vector<Stage> stages;
  Ref shape, dtype, options; // of the input; and what torch.empty is given
  long device = -1;          // the card's number, or -1
  void (*clear)() = nullptr; // a card's error state
  const char *(*error)() = nullptr;
  Ref current; // torch.cuda.current_device

  /// One more product of a line kernel, or of the kernel that stands in for it
  /// (_runtime.LINE_CALLS); an error for any other answer.
  static bool count(int answer) {
    const bool other = answer == 1 || answer == 4;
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

  /// Every kernel in turn.  `out` is where the last one writes, or null.
  /// Kernels run on PyTorch's own stream, in order, so an intermediate array
  /// can go back to PyTorch as soon as the kernel that reads it is launched.
  PyObject *run(PyObject *x, PyObject *out) const {
    Ref at = Ref::borrowed(x);
    bool failed;
    int64_t from = address(x, failed);
    if (failed)
      return nullptr;
    if (clear)
      clear();
    for (const Stage &s : stages) {
      Ref y;
      if (out && &s == &stages.back()) {
        y = Ref::borrowed(out);
      } else {
        Ref args(PyTuple_Pack(1, s.shape.get()));
        if (args)
          y = Ref(PyObject_Call(torch.empty, args.get(), options.get()));
      }
      const int64_t to = y ? address(y.get(), failed) : 0;
      if (!y || failed)
        return nullptr;
      int answer;
      Py_BEGIN_ALLOW_THREADS;
      answer = s(from, to);
      Py_END_ALLOW_THREADS;
      if (s.plain && !count(answer))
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

  /// Whether `x` is what the kernels read, as it is, and nothing is to be
  /// recorded about it: 1, 0, or negative for an error.
  int plain(PyObject *x) const {
    if (reinterpret_cast<PyObject *>(Py_TYPE(x)) != torch.tensor)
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
    Ref inside(PyObject_CallNoArgs(torch.transforms));
    if (!inside)
      return -1;
    if (inside.get() != Py_None)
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

// --- arguments from signatures ------------------------------------------------------

/// The address of an array: a tensor's data, an integer, or null for None.
struct Address {
  void *at;
};

/// From a Python object to an argument, by the argument's type.  A failure
/// leaves an exception.
template <class T> struct From;
template <> struct From<PyObject *> {
  static PyObject *get(PyObject *o) { return o; }
};
template <> struct From<double> {
  static double get(PyObject *o) { return PyFloat_AsDouble(o); }
};
template <> struct From<int64_t> {
  static int64_t get(PyObject *o) { return PyLong_AsLongLong(o); }
};
template <> struct From<int> {
  static int get(PyObject *o) {
    const long v = PyLong_AsLong(o);
    if (v != int(v))
      PyErr_SetString(PyExc_OverflowError, "an argument does not fit 32 bits");
    return int(v);
  }
};
template <> struct From<Address> {
  static Address get(PyObject *o) {
    if (o == Py_None)
      return {nullptr};
    if (PyLong_Check(o))
      return {PyLong_AsVoidPtr(o)};
    bool failed;
    return {reinterpret_cast<void *>(address(o, failed))};
  }
};
/// A tuple, borrowed.
struct Tuple {
  PyObject *items;
  Py_ssize_t size() const { return PyTuple_Size(items); }
  template <class T> T at(Py_ssize_t i) const {
    PyObject *o = PyTuple_GetItem(items, i);
    return o ? From<T>::get(o) : T{};
  }
};
template <> struct From<Tuple> {
  static Tuple get(PyObject *o) {
    if (!PyTuple_Check(o))
      PyErr_SetString(PyExc_TypeError, "a tuple is wanted");
    return {o};
  }
};
template <> struct From<const Plan &> {
  static const Plan &get(PyObject *o);
};

/// What a C function's parameter is on the C side.
template <class T> struct Passed {
  using type = T;
};
template <> struct Passed<Address> {
  using type = void *;
};
template <class T> T pass(T v) { return v; }
inline void *pass(Address v) { return v.at; }

inline bool counted(Py_ssize_t count, std::size_t wanted) {
  if (count == Py_ssize_t(wanted))
    return true;
  PyErr_Format(PyExc_TypeError, "takes %zu arguments, not %zd", wanted, count);
  return false;
}

using Fast = PyObject *(*)(PyObject *, PyObject *const *, Py_ssize_t);

/// A function of this file as Python calls it: its parameters are read off its
/// signature.  One whose first is a `Plan` is a method of `Launch`.
template <auto F> struct Method;
template <class... A, PyObject *(*F)(A...)> struct Method<F> {
  static constexpr bool bound =
      std::is_same_v<std::tuple_element_t<0, std::tuple<A...>>, const Plan &>;

  template <std::size_t... I>
  static PyObject *call(PyObject *self, PyObject *const *args, std::index_sequence<I...>) {
    return F(From<A>::get(!bound ? args[I] : I == 0 ? self : args[I - 1])...);
  }
  static PyObject *fast(PyObject *self, PyObject *const *args, Py_ssize_t count) {
    return counted(count, sizeof...(A) - bound) ? call(self, args, std::index_sequence_for<A...>{})
                                                : nullptr;
  }
};

/// A function of a library that is loaded later, whose address is the `self` of
/// the Python function.  It runs without the interpreter lock.
template <class Signature> struct Foreign;
template <class... A> struct Foreign<void(A...)> {
  template <std::size_t... I>
  static PyObject *call(void *f, PyObject *const *args, std::index_sequence<I...>) {
    // In braces, so in order; what follows a failure is not read.
    const std::tuple<A...> v{(PyErr_Occurred() ? A{} : From<A>::get(args[I]))...};
    if (PyErr_Occurred())
      return nullptr;
    Py_BEGIN_ALLOW_THREADS;
    reinterpret_cast<void (*)(typename Passed<A>::type...)>(f)(pass(std::get<I>(v))...);
    Py_END_ALLOW_THREADS;
    return none();
  }
  static PyObject *fast(PyObject *self, PyObject *const *args, Py_ssize_t count) {
    return counted(count, sizeof...(A))
               ? call(PyLong_AsVoidPtr(self), args, std::index_sequence_for<A...>{})
               : nullptr;
  }
};

PyCFunction method(Fast f) { return reinterpret_cast<PyCFunction>(reinterpret_cast<void *>(f)); }

template <auto F> PyMethodDef python(const char *name, const char *doc) {
  return {name, method(Method<F>::fast), METH_FASTCALL, doc};
}
template <class Signature> PyMethodDef foreign(const char *name) {
  return {name, method(Foreign<Signature>::fast), METH_FASTCALL, nullptr};
}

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
  const Caller how =
      caller(std::size_t(words.count), std::make_index_sequence<MAX_ARGS + 1>{});
  Py_BEGIN_ALLOW_THREADS;
  if (at[1])
    reinterpret_cast<void (*)()>(at[1])();
  how(at[0], words.a, false);
  Py_END_ALLOW_THREADS;
  const char *said = at[2] ? reinterpret_cast<const char *(*)()>(at[2])() : nullptr;
  if (said && *said) {
    PyErr_Format(PyExc_RuntimeError, "mrlang CUDA kernel failed: %s", said);
    return nullptr;
  }
  return none();
}

// --- the type -----------------------------------------------------------------------

struct Launch {
  PyObject_HEAD Plan *plan;
};

const Plan &From<const Plan &>::get(PyObject *o) { return *reinterpret_cast<Launch *>(o)->plan; }

PyObject *run(const Plan &plan, PyObject *x, PyObject *out) {
  return plan.run(x, out == Py_None ? nullptr : out);
}

PyObject *attempt(const Plan &plan, PyObject *x) {
  const int yes = plan.plain(x);
  if (yes < 0)
    return nullptr;
  if (!yes)
    return none();
  return plan.run(x, nullptr);
}

/// (function, arguments, where the output's begin, the output's shape, the
/// function that stands in for a line kernel or 0)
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
          plain};
  for (Py_ssize_t i = 0; i < count; ++i) {
    s.args.push_back(words.at<int64_t>(i));
    if (PyErr_Occurred())
      return false;
  }
  plan.stages.push_back(std::move(s));
  return true;
}

PyObject *make(PyObject *of, Tuple stages, Tuple shape, PyObject *dtype, int device,
               PyObject *options, Address clear, Address error, PyObject *current) {
  if (PyErr_Occurred())
    return nullptr;
  if (!torch.empty) {
    PyErr_SetString(PyExc_RuntimeError, "setup has not been called");
    return nullptr;
  }
  auto *type = reinterpret_cast<PyTypeObject *>(of);
  Ref self(reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc))(type, 0));
  if (!self)
    return nullptr;
  Plan *plan = reinterpret_cast<Launch *>(self.get())->plan = new Plan; // freed with it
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
  return self.release();
}

PyObject *launch_new(PyTypeObject *type, PyObject *args, PyObject *) {
  try {
    std::vector<PyObject *> given{reinterpret_cast<PyObject *>(type)};
    for (Py_ssize_t i = 0; i < PyTuple_Size(args); ++i)
      given.push_back(PyTuple_GetItem(args, i));
    return Method<make>::fast(nullptr, given.data(), Py_ssize_t(given.size()));
  } catch (const std::bad_alloc &) {
    return PyErr_NoMemory();
  }
}

void launch_dealloc(PyObject *self) {
  PyTypeObject *type = Py_TYPE(self);
  delete reinterpret_cast<Launch *>(self)->plan;
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}

PyMethodDef launch_methods[] = {
    python<run>("run", "run(x, out): the kernels on x, contiguous and of the planned kind; into "
                       "out unless None"),
    python<attempt>("attempt", "attempt(x): the same with every condition checked; None if one is "
                               "not met"),
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot launch_slots[] = {
    {Py_tp_doc, const_cast<char *>("The kernels of one plan with their arguments packed.")},
    {Py_tp_new, reinterpret_cast<void *>(launch_new)},
    {Py_tp_dealloc, reinterpret_cast<void *>(launch_dealloc)},
    {Py_tp_methods, launch_methods},
    {0, nullptr}};

PyType_Spec launch_spec = {"mrlang_call.Launch", sizeof(Launch), 0, Py_TPFLAGS_DEFAULT,
                           launch_slots};

PyObject *setup(PyObject *tensor, PyObject *empty, PyObject *grad_enabled, PyObject *transforms,
                PyObject *forward, PyObject *counts) {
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
    python<setup>("setup", "setup(Tensor, empty, is_grad_enabled, transform, forward_ad, counts)"),
    python<function>("function", "function(name, address): a function of a loaded library"),
    {"kernel", method(kernel), METH_FASTCALL,
     "kernel(address, clear, error, ...): a compiled kernel with these tensors and integers"},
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
      {&names.data_ptr, "data_ptr"},     {&names.is_contiguous, "is_contiguous"},
      {&names.is_conj, "is_conj"},       {&names.is_neg, "is_neg"},
      {&names.get_device, "get_device"}, {&names.requires_grad, "requires_grad"},
      {&names.dtype, "dtype"},           {&names.shape, "shape"},
      {&names.stride, "stride"},         {&names.level, "_current_level"},
      {&names.plain, "plain"},           {&names.fused, "fused"}};
  for (const auto &[to, name] : all)
    if (!(*to = PyUnicode_InternFromString(name)))
      return nullptr;
  Ref module(PyModule_Create(&definition));
  if (!module)
    return nullptr;
  PyObject *type = PyType_FromSpec(&launch_spec);
  if (!type || PyModule_AddObject(module.get(), "Launch", type) < 0) {
    Py_XDECREF(type);
    return nullptr;
  }
  return module.release();
}
