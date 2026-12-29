#pragma once
#include <stdlib.h>
// Our own repeatable allocator (platform.c): the system one randomises addresses, which decides whether an object lands where another one used to be.
void *sim_alloc(size_t n);
void sim_free(void *p);
#define MALLOC_CAP_SPIRAM 0
#define MALLOC_CAP_INTERNAL 0
#define MALLOC_CAP_8BIT 0
#define heap_caps_malloc(n, c) sim_alloc(n)
#define heap_caps_calloc(k, n, c) sim_alloc((k) * (n))
#define heap_caps_free(p) sim_free(p)
#define heap_caps_get_largest_free_block(c) ((size_t)64 << 20)
#define heap_caps_get_free_size(c) ((size_t)64 << 20)
// No separate level arena: the engine then falls back to the general allocator.
typedef void *multi_heap_handle_t;
#define multi_heap_register(b, n) ((void *)0)
#define multi_heap_malloc(h, n) sim_alloc(n)
#define multi_heap_free(h, p) sim_free(p)
