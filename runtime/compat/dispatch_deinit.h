// Included ahead of a module built for a foreign OpenMP (tools/build_modules.py).
// Newer compilers end a dynamically scheduled loop with a call that older
// OpenMP runtimes, PyTorch's among them, do not have; it has nothing to do.
#pragma once
#include <stdint.h>

extern "C" void __kmpc_dispatch_deinit(void *, int32_t) {}
