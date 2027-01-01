// Descriptor shared by the call extension and both solver backends.
#ifndef MRLANG_COMMON_COPY_H
#define MRLANG_COMMON_COPY_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mrlang_solvers {

/// The input and output are distinct contiguous solver buffers. Describe
/// both views in destination order. _native._Copy reads this layout.
struct SolverCopy {
  int64_t shape[4], from[4], into[4], shift[4];
  int64_t read, write, clear, threads;
};
static_assert(sizeof(SolverCopy) == 20 * sizeof(int64_t));

} // namespace mrlang_solvers

namespace mrlang::copies {

enum class Form { Permute, Extract, Wrap, Constant };
using Shape = std::vector<int64_t>;

/// The descriptor works for complex float and double. Bound byte offsets
/// for both and leave room for the additions in tiled copies and rolls.
inline int64_t strides(const Shape &shape, Shape &stride) {
  constexpr int64_t limit = std::numeric_limits<int64_t>::max() / (2 * sizeof(double));
  int64_t n = 1;
  stride.resize(shape.size());
  for (std::size_t i = shape.size(); i-- > 0;) {
    if (shape[i] <= 0 || shape[i] > limit / n)
      return 0;
    stride[i] = n;
    n *= shape[i];
  }
  return n;
}

/// Compile a move between dense solver slots. The adjoint of a permutation
/// already supplies the inverse order. An extraction transposes a rectangular
/// source view into a zero-filled destination. A shift may have no live span.
inline bool compile(mrlang_solvers::SolverCopy &q, Form form, const Shape &input,
                    const Shape &output, const Shape &args, bool adjoint, int64_t threads) {
  const std::size_t rank = input.size();
  if (output.size() != rank || threads <= 0 || threads > std::numeric_limits<int>::max())
    return false;
  Shape from, into, shape = output;
  const int64_t in = strides(input, from), out = strides(output, into);
  if (!in || !out)
    return false;
  q = {};
  q.threads = threads;
  int64_t shift = 0;
  std::size_t axis = rank;
  if (form == Form::Permute) {
    if (adjoint || args.size() != rank)
      return false;
    Shape order(rank);
    for (std::size_t i = 0; i < rank; ++i) {
      const auto a = args[i];
      if (a < 0 || std::size_t(a) >= rank || input[a] != output[i] || !from[a])
        return false;
      order[i] = from[a];
      from[a] = 0; // a second reference to the same axis is invalid
    }
    from.swap(order);
  } else if (form == Form::Extract) {
    if (args.size() != rank)
      return false;
    const auto &full = adjoint ? output : input;
    const auto &stride = adjoint ? into : from;
    if (adjoint) {
      shape = input;
      q.clear = out;
    }
    for (std::size_t i = 0; i < rank; ++i) {
      if (args[i] < 0 || args[i] > full[i] - shape[i])
        return false;
      (adjoint ? q.write : q.read) += args[i] * stride[i];
    }
  } else {
    if (input != output || args.size() != 2 || args[0] < 0 || std::size_t(args[0]) >= rank)
      return false;
    axis = args[0];
    const int64_t n = shape[axis], delta = args[1];
    if (form == Form::Wrap) {
      shift = delta % n;
      if (adjoint)
        shift = -shift;
      if (shift < 0)
        shift += n;
    } else if (form == Form::Constant) {
      if (delta < -n || delta > n)
        return false;
      const int64_t width = delta < 0 ? -delta : delta;
      if (width)
        q.clear = out;
      if (width == n)
        return true; // shape[0] == 0 selects a zero-only step
      shape[axis] -= width;
      if ((delta < 0) != adjoint)
        q.read = width * from[axis];
      else
        q.write = width * into[axis];
    } else {
      return false;
    }
  }

  // Pack from the innermost axis out. A wrap is a break on both sides.
  // Joining across a cropped dimension is legal only if *both* views
  // are dense there. No padded stride can be used to address an entry.
  std::size_t j = 4;
  for (std::size_t i = rank; i-- > 0;) {
    if (shape[i] == 1)
      continue;
    const int64_t turn = i == axis ? shift : 0;
    if (j < 4 && !turn && !q.shift[j] && from[i] == q.shape[j] * q.from[j] &&
        into[i] == q.shape[j] * q.into[j]) {
      q.shape[j] *= shape[i];
      continue;
    }
    if (!j)
      return false;
    --j;
    q.shape[j] = shape[i];
    q.from[j] = from[i];
    q.into[j] = into[i];
    q.shift[j] = turn;
  }
  while (j)
    q.shape[--j] = 1;
  return !shift || (q.from[3] == 1 && q.into[3] == 1);
}

} // namespace mrlang::copies

#endif
