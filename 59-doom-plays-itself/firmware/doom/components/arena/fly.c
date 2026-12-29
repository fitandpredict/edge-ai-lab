// The fly: 319 eye and escape cells from episode 28's map of a real fruit fly. Never trained.
// Its eyes only report "something is getting bigger on my left / right". The body rules are ours: jump and turn away from it, otherwise walk, and turn at walls.
#include <string.h>
#include "arena.h"
#include "fly_wiring.h"
#include "tanh_table.h"

#define FAR 512
#define NEAR 64
#define STEPS 4                  // brain steps per decision
static float x[FLY_CELLS], next[FLY_CELLS], loom[2];
static int last[2], bumped, way;

static void start(int seed)
{
    memset(x, 0, sizeof x);
    last[0] = last[1] = FAR, loom[0] = loom[1] = 0, bumped = 0, way = seed & 1 ? 2 : -2;
}

static void see(const facts_t *f)
{
    int d[2] = {FAR, FAR};
    for (int i = 0; i < f->n; i++) {
        int s = f->see[i].angle < 0;                                   // 0 = left, 1 = right
        if (f->see[i].visible && f->see[i].dist < d[s]) d[s] = f->see[i].dist;
    }
    for (int s = 0; s < 2; s++) {
        int near = d[s] < NEAR ? NEAR : d[s];
        loom[s] = d[s] < last[s] - 4 ? (float)(FAR - near) * (1.0f / (FAR - NEAR)) : 0;     // only while it gets nearer
        last[s] = d[s];
    }
    bumped = f->blocked;
    if (arena_numb) loom[0] = loom[1] = 0;
}

static float escape(const uint16_t *c) { return (x[c[0]] + x[c[1]] + x[c[2]] + x[c[3]]) * 0.25f; }

static void think(action_t *a)
{
    for (int k = 0; k < STEPS; k++) {
        for (int i = 0; i < FLY_CELLS; i++) {
            float sum = 0;
            for (int e = fly_row[i]; e < fly_row[i + 1]; e++) sum += (float)fly_count[e] * x[fly_from[e]];
            next[i] = sum * fly_scale[i];
        }
        for (unsigned i = 0; i < sizeof fly_eye_left / 2; i++) next[fly_eye_left[i]] += FLY_DRIVE * loom[0];
        for (unsigned i = 0; i < sizeof fly_eye_right / 2; i++) next[fly_eye_right[i]] += FLY_DRIVE * loom[1];
        for (int i = 0; i < FLY_CELLS; i++) x[i] = 0.5f * x[i] + 0.5f * same_tanh(next[i]);
    }
    float l = escape(fly_escape_left), r = escape(fly_escape_right);
    a->fire = 1, a->forward = 1, a->side = 0, a->turn = 0;             // no trigger finger: the game holds it down
    if (l > FLY_JUMPS || r > FLY_JUMPS) {
        a->side = l > r ? 1 : -1;                                      // +1 is a step to the right
        a->turn = way = l > r ? -2 : 2;                                // and take off in a new direction
    } else if (bumped) a->turn = way;
}
const player_ai_t player_fly = {"Fly", start, see, think};
