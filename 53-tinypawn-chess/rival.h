// Our own small look-ahead engine (not part of TinyPawn), for a same-chip comparison.
#pragma once
#include "chess_pos.h"
#ifdef __cplusplus
extern "C" {
#endif
move_t rival_search(const pos_t *p, long max_nodes, uint32_t (*now)(void), uint32_t ms, int *depth, long *nodes);
#ifdef __cplusplus
}
#endif
