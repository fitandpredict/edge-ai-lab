// The game as a library for Python: start a round, press buttons, look at the dots, read the score.
#include <stdio.h>
#include <string.h>
#include "doomdef.h"
#include "doomstat.h"
#include "d_main.h"
#include "d_net.h"
#include "g_game.h"
#include "i_system.h"
#include "i_video.h"
#include "m_argv.h"
#include "v_video.h"
#include "z_zone.h"
#include "arena.h"
#include "picture.h"
#include <stdlib.h>

extern const char *doomek_wads[2];
extern int doomek_clock;
void D_Display(void);
extern gamestate_t wipegamestate;

static void tic(void)
{
    memset(&netcmds[consoleplayer][gametic % BACKUPTICS], 0, sizeof(ticcmd_t));
    G_Ticker();
    gametic++, maketic = gametic, doomek_clock++;
}

void game_open(const char *doom_wad, const char *extra_wad)
{
    static const char *a[] = {"doom", "-nosound", "-nomusic"};
    myargc = 3, myargv = a;
    doomek_wads[0] = doom_wad, doomek_wads[1] = extra_wad;
    Z_Init();
    I_PreInitGraphics();
    D_DoomMain();
    G_BeforeTic = arena_before_tic;
    eyes_prepare(malloc, malloc);
}

static int own_player;      // Dice and the animals press their own buttons; whatever Python passes is ignored then

void game_start(int seed, int who)      // 0: Python presses the buttons, 1 Dice, 2 worm, 3 fly, 4 Insider, 5 Eyes
{
    static const player_ai_t *all[] = {NULL, &player_dice, &player_worm, &player_fly, &player_insider, &player_eyes};
    own_player = who;
    arena_start(seed, all[who]);
    while (!arena.tics) tic();
}

int game_step(int turn, int forward, int side, int fire, int tics)
{
    if (!own_player) arena_action = (action_t){turn, forward, side, fire};
    for (int i = 0; i < tics && !arena.over; i++) tic();
    return arena.over;
}

// Plays some rounds with these weights and returns the mean of seconds alive + bonus x (kills + 0.15 x hits). For the trainer.
extern const float *insider_weights;
float game_try(const float *weights, int first_seed, int rounds, float bonus)
{
    float sum = 0;
    insider_weights = weights;
    for (int i = 0; i < rounds; i++) {
        game_start(first_seed + i, 4);
        while (!arena.over) tic();
        sum += arena.tics / 35.0f + bonus * (arena.kills + 0.15f * arena.hits);
    }
    return sum / rounds;
}

void game_after(void) { tic(); }                  // keeps the world moving after the round, for pictures
const round_t *game_score(void) { return &arena; }
void game_facts(facts_t *f) { arena_facts(f); }
// no melting-screen effect here: it waits for a real clock
const uint8_t *game_draw(void) { wipegamestate = gamestate; D_Display(); return picture_pages[0]; }
const uint8_t *game_colours(void) { return screens[0].data; }

// --- One of many games in the same program, for training Eyes. vec.c loads a copy of this library per game. ---
#include <stdlib.h>
#include "look.h"
typedef struct {
    uint8_t *dots, *grey;             // 8x128 bytes of dots, 64x128 greys (before dithering)
    int8_t *teach;                    // what the Insider would press right now
    int32_t *facts;                   // facts_t, for the labels only
    float *reward;
    uint8_t *done;
    int32_t *final;                   // tics, kills, hits, seed of the round that just ended
    int grey_wanted, teach_wanted;
    float alive, kill, hit, hurt;     // the reward for each
} seat_t;
static seat_t seat;
static action_t *remote_answer;
static int remote_seed, remote_step, before[3];
extern action_t insider_last;

static void remote_start(int seed) { player_insider.start(seed); }
static void remote_think(action_t *a) { remote_answer = a; }
static void remote_see(const facts_t *f)
{
    look_now();
    if (seat.grey_wanted) {
        picture_finish(&look_picture);            // leaves the greys after exposure in .grey
        for (int i = 0; i < 64 * 128; i++) {
            int v = look_picture.grey[0][i] >> 4;
            seat.grey[i] = v > 255 ? 255 : v;
        }
    } else picture_finish(&look_picture);
    memcpy(seat.dots, look_picture.pages, 1024);
    memcpy(seat.facts, f, sizeof *f);
    if (seat.teach_wanted) {
        action_t t = insider_last;
        if (remote_answer) insider_last = *remote_answer;
        player_insider.see(f);
        player_insider.think(&t);
        seat.teach[0] = t.turn, seat.teach[1] = t.forward, seat.teach[2] = t.side, seat.teach[3] = t.fire;
    }
}
static const player_ai_t player_remote = {"Eyes", remote_start, remote_see, remote_think};

static void remote_round(void)
{
    remote_answer = NULL;
    arena_start(remote_seed, &player_remote);
    while (!arena.tics) tic();
    before[0] = 100, before[1] = before[2] = 0;
}

void env_open(const char *a, const char *b, const seat_t *s, int first_seed, int seed_step, const float *insider)
{
    game_open(a, b);
    if (insider) insider_weights = insider;
    if (getenv("ARENA_ROOM")) arena_room = atoi(getenv("ARENA_ROOM"));
    seat = *s, remote_seed = first_seed, remote_step = seed_step;
    remote_round();
}

void env_seat(const seat_t *s) { seat = *s; }
void env_reseed(int first_seed, int seed_step) { remote_seed = first_seed, remote_step = seed_step; remote_round(); }

void env_step(const int8_t *act)
{
    *remote_answer = (action_t){act[0], act[1], act[2], act[3]};
    int t0 = arena.tics;
    for (int i = 0; i < ARENA_TICS_PER_DECISION && !arena.over; i++) tic();
    *seat.reward = seat.alive * (arena.tics - t0) / 35 + seat.kill * (arena.kills - before[1]) + seat.hit * (arena.hits - before[2]) -
                   seat.hurt * (before[0] - (arena.health < 0 ? 0 : arena.health)) / 100;
    before[0] = arena.health, before[1] = arena.kills, before[2] = arena.hits;
    *seat.done = arena.over;
    if (arena.over) {
        seat.final[0] = arena.tics, seat.final[1] = arena.kills, seat.final[2] = arena.hits, seat.final[3] = arena.seed;
        remote_seed += remote_step;
        remote_round();
    }
}
