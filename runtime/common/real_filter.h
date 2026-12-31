// Lower real and complex Fourier axes to sweeps of the packed image.
// The innermost axis holds DC and Nyquist together. A backend can keep a
// row or a whole plane local. Fuse adjacent inverse/weight/forward sweeps
// up to that boundary, never through an axis needing another work group.
#pragma once

namespace mrlang {
enum class Sweep { Local, Enter, Forward, Spectral, Inverse, Cross, Leave };

struct RealSweep {
  Sweep kind;
  int index; // spectral function, or image weight at a boundary
  int axis;  // counted from the packed end
};

template <class Emit>
inline void real_sweeps(int axes, int functions, int local, Emit emit) {
  if (axes <= local) {
    for (int i = 0; i < functions; ++i)
      emit(RealSweep{Sweep::Local, i, axes - 1});
    return;
  }
  emit(RealSweep{Sweep::Enter, 0, 0});
  for (int i = 0; i < functions; ++i) {
    for (int a = local; a < axes - 1; ++a)
      emit(RealSweep{Sweep::Forward, i, a});
    emit(RealSweep{Sweep::Spectral, i, axes - 1});
    for (int a = axes - 2; a >= local; --a)
      emit(RealSweep{Sweep::Inverse, i, a});
    emit(RealSweep{i + 1 == functions ? Sweep::Leave : Sweep::Cross, i + 1, 0});
  }
}
} // namespace mrlang

namespace mrlang {
// Lower an execution-order list. Each transform changes the domain. Even
// slots live on the image, odd slots on the spectrum. Identity Fourier
// pairs do not consume a filter slot. An image between two filters must
// stay real, so leave a complex weight there to the complex backend.
enum class RealFactor : int { Weight, ComplexWeight, Transform, Adjoint };

inline int bind_real(const RealFactor *terms, int count, int *slots,
                     int capacity) {
  int slot = 0;
  bool spectral = false, function = false;
  for (int i = 0; i < count; ++i) {
    slots[i] = -1;
    switch (terms[i]) {
    case RealFactor::Transform:
      if (spectral)
        return 0;
      spectral = true;
      function = false;
      break;
    case RealFactor::Adjoint:
      if (!spectral)
        return 0;
      spectral = false;
      if (function)
        slot += 2;
      break;
    case RealFactor::ComplexWeight:
      if (!spectral)
        return 0;
      [[fallthrough]];
    case RealFactor::Weight:
      if (spectral && slot / 2 >= capacity)
        return 0;
      function = spectral;
      slots[i] = slot + int(spectral);
      break;
    default:
      return 0;
    }
  }
  return spectral ? 0 : slot / 2;
}
} // namespace mrlang
