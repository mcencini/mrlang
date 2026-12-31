// Verify the barriers and per-lane memory of the actual Last::total
// implementation using the host test block. No device code is launched.
#include "lanes_on_host.h"
#include "cuda/lines/lines.cuh"

#include <iostream>
#include <numeric>
#include <stdexcept>

static void check(unsigned n) {
  // Before the reduction, each thread reads the next lane's tile slot.
  // The first meeting must precede all overwrites of these slots.
  std::vector<double> room(n), expected(n);
  std::iota(room.begin(), room.end(), 1.);
  for (unsigned i = 0; i < n; ++i)
    expected[i] = room[(i + 1) % n];

  // The first half is paired with the last half. An odd middle entry
  // is carried unchanged. Compare inactive slots as well as the sum.
  for (unsigned live = n; live > 1; live -= live / 2)
    for (unsigned i = 0; i < live / 2; ++i)
      expected[i] += expected[live - live / 2 + i];

  mrlang_lines::cplx input{};
  double parts[2] = {5., 7.};
  mrlang_lines::Last last{};
  last.p = &input;
  last.parts = parts;
  last.count = 2;
  const auto before = meeting.rounds;
  lanes(n, [&](unsigned i, unsigned threads) {
    last.total(room[(i + 1) % n], room.data(), 3, i, threads);
  });
  const auto rounds = meeting.rounds - before;
  if (room != expected || parts[0] != 5. || parts[1] != 7. + n * (n + 1.) / 2.)
    throw std::runtime_error("incorrect block reduction or shared slot");

  std::cout << "example : complete " << n << " " << rounds << " := by decide\n";
  if (rounds)
    std::cout << "example : ¬ complete " << n << " " << rounds - 1 << " := by decide\n";
}

int main() {
  std::cout << "import MriVerification.PassSync\nopen MriVerification.PassSync\n";
  for (unsigned n : {1u, 2u, 3u, 5u, 7u, 16u, 31u, 32u, 33u, 64u, 127u, 128u, 256u})
    check(n);
  std::cerr << "Checked " << meeting.rounds << " block barriers\n";
}
