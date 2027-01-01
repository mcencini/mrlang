// How the functions of the `call` library read what Python gives them: from their
// signatures.  Only the stable ABI of CPython 3.10 is used (METH_FASTCALL is in it
// from there on), so one build serves every later version.  A function of it that
// is new here goes into python3.def as well.

#ifndef MRLANG_PYTHON_ARGUMENTS_H
#define MRLANG_PYTHON_ARGUMENTS_H

#define Py_LIMITED_API 0x030A0000
#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

/// Native code may throw (e.g. allocating host workspace). Restore the GIL
/// before unwinding Python references or calling the stream cleanup.
struct Unlocked {
  PyThreadState *state = PyEval_SaveThread();
  ~Unlocked() { PyEval_RestoreThread(state); }
};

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

/// A new reference to None.  Py_RETURN_NONE does not count one with the headers
/// of Python 3.12, where None is never freed; in 3.10 and 3.11 it would be.
PyObject *none() { return Ref::borrowed(Py_None).release(); }

/// The name of the method, made once.
PyObject *data_ptr;

/// The address of a tensor's data, or null with an exception set.
int64_t address(PyObject *tensor, bool &failed) {
  Ref at(PyObject_CallMethodObjArgs(tensor, data_ptr, nullptr));
  const int64_t p = at ? PyLong_AsLongLong(at.get()) : -1;
  failed = p == -1 && PyErr_Occurred();
  return p;
}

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
template <class T> struct From<std::vector<T>> { // a tuple
  static std::vector<T> get(PyObject *o) {
    const Tuple all = From<Tuple>::get(o);
    std::vector<T> v;
    for (Py_ssize_t i = 0; !PyErr_Occurred() && i < all.size(); ++i)
      v.push_back(all.at<T>(i));
    return v;
  }
};
template <> struct From<bool> {
  static bool get(PyObject *o) { return PyObject_IsTrue(o) > 0; }
};
template <> struct From<char> {
  static char get(PyObject *o) { return From<bool>::get(o); }
};

/// What a Python object of ours holds.  `From<T &>` of a method's first parameter
/// takes it from there.
template <class T> struct Holder {
  PyObject_HEAD T *held;
};
template <class T> struct From<T &> {
  static T &get(PyObject *o) {
    return *reinterpret_cast<Holder<std::remove_const_t<T>> *>(o)->held;
  }
};
template <class T> void dealloc(PyObject *self) {
  PyTypeObject *type = Py_TYPE(self);
  delete reinterpret_cast<Holder<T> *>(self)->held;
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}
/// A new object of `type` that owns `held`.
template <class T> Ref holder(PyTypeObject *type, T *held) {
  Ref self(reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc))(type, 0));
  if (self)
    reinterpret_cast<Holder<T> *>(self.get())->held = held;
  else
    delete held;
  return self;
}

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
/// signature.  One whose first is a reference is a method of the type that holds it.
template <auto F> struct Method;
template <class... A, PyObject *(*F)(A...)> struct Method<F> {
  // (the last `int` is for one without parameters)
  static constexpr bool bound = std::is_reference_v<std::tuple_element_t<0, std::tuple<A..., int>>>;

  template <std::size_t... I>
  static PyObject *call(PyObject *self, PyObject *const *args, std::index_sequence<I...>) {
    return F(From<A>::get(!bound ? args[I] : I == 0 ? self : args[I - 1])...);
  }
  static PyObject *fast(PyObject *self, PyObject *const *args, Py_ssize_t count) {
    if (!counted(count, sizeof...(A) - bound))
      return nullptr;
    try {
      return call(self, args, std::index_sequence_for<A...>{});
    } catch (const std::bad_alloc &) {
      return PyErr_NoMemory();
    } catch (const std::exception &e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
      return nullptr;
    } catch (...) {
      return PyErr_Format(PyExc_RuntimeError, "native call failed");
    }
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
    try {
      Unlocked unlocked;
      reinterpret_cast<void (*)(typename Passed<A>::type...)>(f)(pass(std::get<I>(v))...);
    } catch (const std::bad_alloc &) {
      return PyErr_NoMemory();
    } catch (const std::exception &e) {
      return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
    } catch (...) {
      return PyErr_Format(PyExc_RuntimeError, "foreign call failed");
    }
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

} // namespace

#endif
