// Host-only A40 replay for the eight-coil table in planes.h.
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include "common/machines.h"
#include "common/score.h"
#include "cuda/lines/fits.h"

using namespace mrlang;

// The 3D plan from test_score._alike: C^H F^H M F C, last two axes.
// Only addresses and strides enter the score. No kernel reads these buffers.
static void replay(int64_t items, int64_t n) {
  const int64_t points = items * n * n;
  std::unique_ptr<char[]> maps(new char[8 * 8 * points]), mask(new char[8 * points]);
  using F = compose::Factor;
  F c{}, fft{}, m{};
  for (auto *f : {&c, &fft, &m}) {
    f->in_rank = f->out_rank = 4;
    f->in[0] = f->out[0] = 8;
    f->in[1] = f->out[1] = items;
    f->in[2] = f->out[2] = f->in[3] = f->out[3] = n;
    f->strides[1] = n * n;
    f->strides[2] = n;
    f->strides[3] = 1;
  }
  c.kind = m.kind = F::WEIGHTS;
  c.in_rank = 3;
  c.in[0] = items;
  c.in[1] = c.in[2] = n;
  c.data = maps.get();
  c.strides[0] = points;
  m.data = mask.get();
  fft.kind = F::TRANSFORM;
  fft.flags = F::CENTRED;
  fft.axes[2] = fft.axes[3] = 1;
  F factors[] = {c, fft, m, fft, c};
  factors[3].adjoint = factors[4].adjoint = 1;

  const auto machine = machines::scaled(machines::CARDS.at(0).raw, machines::CARD_REACHED);
  const score::Room room{machine.processors, 1024, [](int64_t length, int axis) -> int64_t {
    return axis == 2 ? mrlang_lines::row_tile_of(length) : mrlang_lines::tile_of(length);
  }};
  const auto p = compose::detail::planned(factors, 5, {}, 3);
  const auto planes = compose::planes(p);
  if (!p.good || p.axes != 3 || p.parts.size() != 8 || planes.size() != 1 || planes.front().row != 2)
    throw std::runtime_error("missing whole coil plane plan");
  const auto s = score::slices(p, planes.front());
  if (s.items != size_t(items) || s.P0 != size_t(n) || s.P1 != size_t(n))
    throw std::runtime_error("unexpected plane dimensions");
  const auto rule = planes::best(s, size_t(room.processors), [&](size_t bytes) {
    return std::min(int(counts::SHARED / (bytes + room.reserved)), planes::TOGETHER);
  });
  const auto groups = compose::groups(
      p, std::clamp<int64_t>(planes::LAUNCH / std::max<int64_t>(1, p.work), 1, 1 << 15));
  std::cout << std::setprecision(17) << items << " " << n << " " << rule.T0 << " "
            << 1000 * card::seconds(score::launches(p, groups, room), machine);
  for (auto cols : planes::COLUMNS) {
    const auto counts = score::in_planes(p, planes, room, cols);
    if (counts)
      std::cout << " " << cols << " " << 1000 * card::seconds(*counts, machine)
                << " " << counts->at(0).calls;
  }
  std::cout << "\n";
}

int main() {
  if (std::string(machines::CARDS.at(0).name) != "NVIDIA A40")
    return 1;
  int64_t items, n;
  while (std::cin >> items >> n) {
    if (items < 1 || items > 512 || n < 1 || n > 512)
      return 1;
    replay(items, n);
  }
}
