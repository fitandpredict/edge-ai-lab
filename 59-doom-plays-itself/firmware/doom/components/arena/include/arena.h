#pragma once
// One room, one pistol, imps that keep coming. The same file runs on the board and on the Mac.
#include <stddef.h>
#include <stdint.h>

typedef struct { int8_t turn, forward, side, fire; } action_t;     // turn -2..2 (left is positive), forward and side -1..1

typedef struct {
    int seed, tics, health, kills, shots, hits, alive, over;       // over: 1 = dead, 2 = time is up
    unsigned trace;                                                // fingerprint of everything that moved, to compare board and Mac
} round_t;

#define ARENA_SEES 5
typedef struct { int x, y, angle, health, hurt, hurt_angle, blocked, n; struct { int x, y, dist, angle, visible, fireball; } see[ARENA_SEES]; } facts_t;   // game memory, for the Insider and the animals

// see() runs inside the game and copies what it needs. think() may run on the other core: it must not touch the game.
typedef struct { const char *name; void (*start)(int seed); void (*see)(const facts_t *f); void (*think)(action_t *a); } player_ai_t;

#define ARENA_TICS_PER_DECISION 4      // everyone gets the same 8.75 decisions a second
#define ARENA_REACTION 3               // the answer to a look lands 3 tics (86 ms) later, for everyone, on the board and on the Mac
#define ARENA_LIMIT (35 * 120)

extern round_t arena;
extern int arena_room;                                     // 0 as built, 1 lights out, 2 new wallpaper, 3 the two grilles boarded up; 4 practice only: another look every round
extern int arena_numb;                                     // 1 = the brain feels nothing: only the body rules are left (a control)
extern action_t arena_action;
void arena_start(int seed, const player_ai_t *player);     // player NULL: whoever calls sets arena_action
void arena_facts(facts_t *f);
void arena_before_tic(void);                               // hook this to G_BeforeTic
extern void (*arena_think)(void (*think)(action_t *), action_t *answer);   // the board sets these two to use core 1; empty = think right away
extern void (*arena_wait)(void);
extern const player_ai_t player_dice, player_worm, player_fly, player_insider, player_eyes;
void eyes_prepare(void *(*slow)(size_t bytes), void *(*fast)(size_t bytes));       // once, before the first round
