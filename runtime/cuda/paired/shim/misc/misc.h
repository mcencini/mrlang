#pragma once
#include <inttypes.h>
#include <stdlib.h>
static inline void* xmalloc(size_t n) { void* p = malloc(n); if (!p) abort(); return p; }
static inline void xfree(const void* p) { free((void*)p); }
