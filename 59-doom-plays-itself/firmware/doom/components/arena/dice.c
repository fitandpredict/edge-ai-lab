// Dice: a new random set of buttons for every decision. The score everyone else has to beat.
#include "arena.h"

static uint32_t state;
static uint32_t roll(void) { state ^= state << 13, state ^= state >> 17, state ^= state << 5; return state >> 8; }
static void start(int seed) { state = 0x9E3779B9u * (uint32_t)(seed + 1) | 1; for (int i = 0; i < 8; i++) roll(); }
static void see(const facts_t *f) {}
static void think(action_t *a)
{
    a->turn = (int)(roll() % 5) - 2;
    a->forward = (int)(roll() % 3) - 1;
    a->side = (int)(roll() % 3) - 1;
    a->fire = roll() % 2;
}
const player_ai_t player_dice = {"Dice", start, see, think};
