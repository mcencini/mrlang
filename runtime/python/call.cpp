// Calls from Python into compiled kernels, without ctypes.
//
// ctypes turns every argument of every call into an object of its own, and a
// kernel takes a memref (two pointers, an offset, sizes and strides) per
// array: some thirty objects.  But once an operator is planned only the
// addresses of the input and the output change.  A `Launch` therefore holds
// the packed arguments of a plan's kernels, and its methods take PyTorch
// tensors through METH_FASTCALL, as pypulseqpp's per-block calls do
// (src/cpp/bindings/module.cpp there).
//
// Only the stable ABI of CPython 3.10 is used (METH_FASTCALL is in it from
// there on), so one build serves every later version.  PyTorch is reached
// through its Python objects: linking to it would tie the build to one
// version of it.

#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030A0000
#include <Python.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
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
      *shape, *level;
} names;

/// Objects of PyTorch, handed over by `setup`.
struct Torch {
  PyObject *tensor = nullptr;       // torch.Tensor
  PyObject *empty = nullptr;        // torch.empty
  PyObject *grad_enabled = nullptr; // torch.is_grad_enabled
  PyObject *transforms = nullptr;   // the innermost torch.func transform, or None
  PyObject *forward = nullptr;      // torch.autograd.forward_ad: its level
} torch;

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

template <std::size_t... I> void call(void *fn, const int64_t *a, std::index_sequence<I...>) {
  reinterpret_cast<void (*)(Word<I>...)>(fn)(a[I]...);
}

template <std::size_t N> void callN(void *fn, const int64_t *a) {
  call(fn, a, std::make_index_sequence<N>{});
}

using Caller = void (*)(void *, const int64_t *);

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

  void operator()(int64_t in, int64_t out) const {
    int64_t a[MAX_ARGS]; // a copy, as other threads may be in here
    std::copy(args.begin(), args.end(), a);
    a[0] = a[1] = in;
    a[output] = a[output + 1] = out;
    how(fn, a);
  }
};

struct Plan {
  std::vector<Stage> stages;
  Ref shape, dtype, options; // of the input; and what torch.empty is given
  long device = -1;          // the card's number, or -1
  void (*clear)() = nullptr; // a card's error state
  const char *(*error)() = nullptr;
  Ref current; // torch.cuda.current_device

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
      Py_BEGIN_ALLOW_THREADS;
      s(from, to);
      Py_END_ALLOW_THREADS;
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

// --- the type -----------------------------------------------------------------------

struct Launch {
  PyObject_HEAD
  Plan *plan;
};

const Plan &plan_of(PyObject *self) { return *reinterpret_cast<Launch *>(self)->plan; }

PyObject *launch_run(PyObject *self, PyObject *const *args, Py_ssize_t count) {
  if (count != 2) {
    PyErr_SetString(PyExc_TypeError, "run(x, out) takes two arguments");
    return nullptr;
  }
  return plan_of(self).run(args[0], args[1] == Py_None ? nullptr : args[1]);
}

PyObject *launch_attempt(PyObject *self, PyObject *const *args, Py_ssize_t count) {
  if (count != 1) {
    PyErr_SetString(PyExc_TypeError, "attempt(x) takes one argument");
    return nullptr;
  }
  const Plan &plan = plan_of(self);
  const int yes = plan.plain(args[0]);
  if (yes < 0)
    return nullptr;
  if (!yes)
    Py_RETURN_NONE;
  return plan.run(args[0], nullptr);
}

/// Pointers come as integers, zero for none.
void *pointer(PyObject *number) { return PyLong_AsVoidPtr(number); }

bool add_stage(Plan &plan, PyObject *item) {
  PyObject *fn, *words, *shape;
  Py_ssize_t output;
  if (!PyArg_ParseTuple(item, "OO!nO!", &fn, &PyTuple_Type, &words, &output, &PyTuple_Type, &shape))
    return false;
  const Py_ssize_t count = PyTuple_Size(words);
  if (count > MAX_ARGS || output < 2 || output + 2 > count) {
    PyErr_Format(PyExc_ValueError, "a kernel of %zd arguments, the output's from %zd on", count,
                 output);
    return false;
  }
  Stage s{pointer(fn), caller(std::size_t(count), std::make_index_sequence<MAX_ARGS + 1>{}),
          {}, std::size_t(output), Ref::borrowed(shape)};
  for (Py_ssize_t i = 0; i < count; ++i)
    s.args.push_back(PyLong_AsLongLong(PyTuple_GetItem(words, i)));
  if (PyErr_Occurred())
    return false;
  plan.stages.push_back(std::move(s));
  return true;
}

PyObject *launch_new(PyTypeObject *type, PyObject *args, PyObject *) {
  PyObject *stages, *shape, *dtype, *options, *clear, *error, *current;
  long device;
  if (!PyArg_ParseTuple(args, "O!O!OlO!OOO", &PyTuple_Type, &stages, &PyTuple_Type, &shape, &dtype,
                        &device, &PyDict_Type, &options, &clear, &error, &current))
    return nullptr;
  if (!torch.empty) {
    PyErr_SetString(PyExc_RuntimeError, "setup has not been called");
    return nullptr;
  }
  try {
    auto *plan = new Plan;
    Ref self(reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc))(type, 0));
    if (!self) {
      delete plan;
      return nullptr;
    }
    reinterpret_cast<Launch *>(self.get())->plan = plan; // freed with it from here on
    plan->shape = Ref::borrowed(shape);
    plan->dtype = Ref::borrowed(dtype);
    plan->options = Ref::borrowed(options);
    plan->device = device;
    plan->clear = reinterpret_cast<void (*)()>(pointer(clear));
    plan->error = reinterpret_cast<const char *(*)()>(pointer(error));
    if (current != Py_None)
      plan->current = Ref::borrowed(current);
    if (PyErr_Occurred())
      return nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_Size(stages); ++i)
      if (!add_stage(*plan, PyTuple_GetItem(stages, i)))
        return nullptr;
    if (plan->stages.empty()) {
      PyErr_SetString(PyExc_ValueError, "a plan without kernels");
      return nullptr;
    }
    return self.release();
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

using Fast = PyObject *(*)(PyObject *, PyObject *const *, Py_ssize_t);
PyCFunction method(Fast f) { return reinterpret_cast<PyCFunction>(reinterpret_cast<void *>(f)); }

PyMethodDef launch_methods[] = {
    {"run", method(launch_run), METH_FASTCALL,
     "run(x, out): the kernels on x, contiguous and of the planned kind; into out unless None"},
    {"attempt", method(launch_attempt), METH_FASTCALL,
     "attempt(x): the same with every condition checked; None if one is not met"},
    {nullptr, nullptr, 0, nullptr}};

PyType_Slot launch_slots[] = {
    {Py_tp_doc, const_cast<char *>("The kernels of one plan with their arguments packed.")},
    {Py_tp_new, reinterpret_cast<void *>(launch_new)},
    {Py_tp_dealloc, reinterpret_cast<void *>(launch_dealloc)},
    {Py_tp_methods, launch_methods},
    {0, nullptr}};

PyType_Spec launch_spec = {"mrlang_call.Launch", sizeof(Launch), 0, Py_TPFLAGS_DEFAULT,
                           launch_slots};

PyObject *setup(PyObject *, PyObject *const *args, Py_ssize_t count) {
  PyObject **to[] = {&torch.tensor, &torch.empty, &torch.grad_enabled, &torch.transforms,
                     &torch.forward};
  if (count != 5) {
    PyErr_SetString(PyExc_TypeError, "setup takes five objects of PyTorch");
    return nullptr;
  }
  for (int i = 0; i < 5; ++i) {
    Ref old(*to[i]);
    Py_INCREF(args[i]);
    *to[i] = args[i];
  }
  Py_RETURN_NONE;
}

PyMethodDef functions[] = {{"setup", method(setup), METH_FASTCALL,
                            "setup(Tensor, empty, is_grad_enabled, transform, forward_ad)"},
                           {nullptr, nullptr, 0, nullptr}};

PyModuleDef definition = {PyModuleDef_HEAD_INIT, "mrlang_call", nullptr, -1, functions,
                          nullptr, nullptr, nullptr, nullptr};

} // namespace

MRLANG_EXPORT PyObject *PyInit_mrlang_call(void) {
  const std::pair<PyObject **, const char *> all[] = {
      {&names.data_ptr, "data_ptr"},     {&names.is_contiguous, "is_contiguous"},
      {&names.is_conj, "is_conj"},       {&names.is_neg, "is_neg"},
      {&names.get_device, "get_device"}, {&names.requires_grad, "requires_grad"},
      {&names.dtype, "dtype"},           {&names.shape, "shape"},
      {&names.level, "_current_level"}};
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
