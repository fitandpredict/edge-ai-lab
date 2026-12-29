// The Insider: a small trained net that reads the game's memory. It knows where every monster and fireball is, even behind its back.
#include <string.h>
#include "tables.h"
#include "arena.h"
#include "insider_net.h"
#include "tanh_table.h"

static float in[INSIDER_IN], hidden[INSIDER_HIDDEN];
action_t insider_last;                           // what was pressed last; the trainer for Eyes fills in Eyes' own buttons
const float *insider_weights = insider_net;      // the trainer on the Mac points this at its own numbers

static float sine(int angle16) { return finesine[(angle16 & 0xffff) >> 3] * (1.0f / 65536); }

static void start(int seed) { memset(&insider_last, 0, sizeof insider_last); }

static void see(const facts_t *f)
{
    float *p = in;
    for (int i = 0; i < ARENA_SEES; i++) {
        if (i >= f->n) {
            for (int k = 0; k < 6; k++) *p++ = 0;
            continue;
        }
        int d = f->see[i].dist > 768 ? 768 : f->see[i].dist, a = f->see[i].angle;
        *p++ = 1, *p++ = (768 - d) * (1.0f / 768), *p++ = sine(a), *p++ = sine(a + 16384);
        *p++ = f->see[i].visible, *p++ = f->see[i].fireball;
    }
    *p++ = (f->x - 3008) * (1.0f / 320), *p++ = (f->y + 4340) * (1.0f / 200), *p++ = sine(f->angle), *p++ = sine(f->angle + 16384);
    *p++ = f->health * 0.01f, *p++ = f->blocked, *p++ = f->hurt > 0;
    *p++ = f->hurt > 0 ? sine(f->hurt_angle) : 0, *p++ = f->hurt > 0 ? sine(f->hurt_angle + 16384) : 0;
    *p++ = insider_last.turn * 0.5f, *p++ = insider_last.forward, *p++ = insider_last.side, *p++ = insider_last.fire, *p++ = 1;
}

static int best(const float *v, int n)
{
    int k = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[k]) k = i;
    return k;
}

static void think(action_t *a)
{
    const float *w = insider_weights;
    float out[INSIDER_OUT];
    for (int h = 0; h < INSIDER_HIDDEN; h++) {
        float s = 0;
        for (int i = 0; i < INSIDER_IN; i++) s += *w++ * in[i];
        hidden[h] = same_tanh(s);
    }
    for (int o = 0; o < INSIDER_OUT; o++) {
        float s = *w++;
        for (int h = 0; h < INSIDER_HIDDEN; h++) s += *w++ * hidden[h];
        out[o] = s;
    }
    a->turn = best(out, 5) - 2, a->forward = best(out + 5, 3) - 1, a->side = best(out + 8, 3) - 1, a->fire = best(out + 11, 2);
    insider_last = *a;
}
const player_ai_t player_insider = {"Insider", start, see, think};
