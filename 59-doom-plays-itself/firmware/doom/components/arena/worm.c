// The worm: C. elegans' wiring map from episode 55, 448 cells, with our own guess about which links mean stop. Never trained.
// It feels, it doesn't see. The brain says "back up" or "go forward"; the body rules below are ours:
//   touched = a monster or fireball within reach, a hit, or its nose on a wall. After backing up it turns, as real worms do.
#include <string.h>
#include "arena.h"
#include "tanh_table.h"
#include "worm_wiring.h"

#define REACH 80
#define STEPS 14                 // brain steps per decision: about 120 a second, as in episode 55
#define MAP 2                    // the version with our stop links
#define COUNT(a) ((int)(sizeof(a) / sizeof(a[0])))
static float x[NC], in[NC], weight_scale;
static int touch, turn_left, was_backing, turn_way;

static void start(int seed)
{
    memset(x, 0, sizeof x);
    weight_scale = 0.9f * (1.0f / RATE[MAP]);
    touch = turn_left = was_backing = 0, turn_way = seed & 1 ? 2 : -2;
}

static void see(const facts_t *f)
{
    touch = 0;
    if (arena_numb) return;
    if (f->n && f->see[0].dist < REACH) touch = f->see[0].angle > -16384 && f->see[0].angle < 16384 ? 1 : 2;
    else if (f->hurt) touch = f->hurt_angle > -16384 && f->hurt_angle < 16384 ? 1 : 2;
    else if (f->blocked) touch = 1;
}

static float mean(const uint16_t *s, int n)
{
    float q = 0;
    for (int i = 0; i < n; i++) q += x[s[i]];
    return q * (n == 6 ? 1.0f / 6 : 1.0f / 4);
}

static void think(action_t *a)
{
    const uint16_t *poke = touch == 1 ? S_FRONT : S_TAIL;
    int pokes = touch == 1 ? COUNT(S_FRONT) : touch == 2 ? COUNT(S_TAIL) : 0;
    for (int k = 0; k < STEPS; k++) {
        memset(in, 0, sizeof in);
        for (int i = 0; i < NC; i++)
            if (CLS[i] < 2 && x[i] > 0) {
                float v = x[i] * weight_scale;
                for (int e = OFF[i]; e < OFF[i + 1]; e++) in[TGT[e]] += (float)WT[MAP][e] * v;
            }
        for (int i = 0; i < pokes; i++) in[poke[i]] += 1.0f;
        for (int i = 0; i < NC; i++) x[i] += 0.2f * (same_tanh(in[i]) - x[i]);
    }
    float activity = 0, want = mean(S_BACK, COUNT(S_BACK)) - mean(S_FWD, COUNT(S_FWD));      // plus = back up
    int cells = 0;
    for (int i = 0; i < NC; i++) if (CLS[i] < 2) activity += x[i] < 0 ? -x[i] : x[i], cells++;
    int backing = activity > 5e-4f * cells && want * cells > 0.01f * activity;
    if (was_backing && !backing) turn_left = 5, turn_way = -turn_way;
    was_backing = backing;
    a->fire = 1, a->side = 0;                                                                // no trigger finger: the game holds it down
    a->forward = backing ? -1 : 1, a->turn = 0;
    if (!backing && turn_left) turn_left--, a->turn = turn_way;
}
const player_ai_t player_worm = {"Worm", start, see, think};
