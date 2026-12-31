// Logical touch schema, before slot assignment. Never execute these synthetic
// field combinations as equations. The visitor must not depend on op semantics.
#include "runtime/common/list.h"
#include <iostream>

using namespace mrlang::list;
int main() {
  int count = 0;
  for (int kind = RUN; kind <= SQUARE; ++kind)
    for (int first = 0; first <= TERMS; ++first)
      for (int second = 0; second <= TERMS; ++second)
        for (int mask = 0; mask < 2048; ++mask) {
          Node n;
          n.kind = kind;
          n.when = -(mask % 8);
          n.learned = 50;
          n.shrunk = 51;
          n.what = 52;
          // Repeated reads must not turn into a single visit: passes count uses.
          for (int k = 0; k < first; ++k)
            n.source.push_back({{}, k});
          for (int k = 0; k < second; ++k)
            n.second.push_back({{}, k});
          int *fields[] = {&n.point, &n.start, &n.e, &n.b, &n.factors, &n.beside,
                           &n.out, &n.dual, &n.room[0], &n.room[1], &n.room[2]};
          for (int i = 0; i < 11; ++i)
            if (mask & (1 << i))
              *fields[i] = TERMS + i;
          int used[TERMS + 11]{};
          auto visit = [&](int v, int mode) {
            if (v < 0 || v >= TERMS + 11 || (v >= TERMS + 6) != mode)
              throw std::logic_error("wrong logical role");
            ++used[v];
          };
          n.reads([&](int v) { visit(v, 0); });
          n.writes([&](int v) { visit(v, 1); });
          for (int v = 0; v < TERMS + 11; ++v) {
            int want = v < TERMS ? (v < first) + (v < second) : (mask >> (v - TERMS)) & 1;
            if (used[v] != want)
              throw std::logic_error("incomplete touch extraction");
          }
          ++count;
        }
  std::cout << count << '\n';
}
