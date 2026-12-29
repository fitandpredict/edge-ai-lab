// Doom on core 0. After six seconds of title screen the players take turns in the arena: Dice, worm, fly,
// Insider and Eyes on round 1, then all of them on round 2, and so on. Typing p2078 and Enter over USB jumps to player 2 (worm), round 78; p12078 plays it in changed room 1. Their brains run on core 1.
// Build with -DRISK_CHECK=1 to get the speed test instead (stand-in nets on core 1 beside the game's own demos).
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#undef false
#undef true
#include "doomstat.h"
#include "g_game.h"
#include "i_system.h"
#include "arena.h"
#include "oled.h"
#include "standin.h"

void I_ReserveScreen(void);
int doom_main(int argc, char const *const *argv);

#if !RISK_CHECK
static TaskHandle_t brain, game;
static void (*volatile job)(action_t *);
static action_t *volatile job_answer;
static int pending;                             // a brain was asked and nobody has picked up the answer yet
static volatile int busy, thoughts, think_us, think_max;
static int late, wait_us;                       // how often the game had to wait for a brain, and for how long in all

static void brain_task(void *arg)
{
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        int64_t t = esp_timer_get_time();
        job(job_answer);
        int us = esp_timer_get_time() - t;
        thoughts++, think_us += us;
        if (us > think_max) think_max = us;
        busy = 0;
        xTaskNotifyGive(game);
    }
}

static void start_thinking(void (*think)(action_t *), action_t *answer)
{
    job = think, job_answer = answer, busy = pending = 1;
    xTaskNotifyGive(brain);
}

static void wait_for_answer(void)
{
    int64_t t = esp_timer_get_time();
    if (busy) late++;
    pending = 0;
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    wait_us += esp_timer_get_time() - t;
}

static void *big_memory(size_t n) { return heap_caps_aligned_calloc(16, 1, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }
static void *fast_memory(size_t n)
{
    void *p = heap_caps_aligned_calloc(16, 1, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    printf("EYES scratch %u bytes, fast memory left %u (largest %u)\n", (unsigned)n, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    configASSERT(p);
    return p;
}

static void referee(ticcmd_t *unused)          // called about 35 times a second, also on the title screen
{
    static const player_ai_t *const players_in_turn[] = {&player_dice, &player_worm, &player_fly, &player_insider, &player_eyes};
    static int turn, wait = 35 * 6, next_room;
    static const player_ai_t *player;
    if (oled_pick) {                           // a picked round starts after one second, then the turns go on from there
        int who = oled_pick / 1000 % 10, round = oled_pick % 1000, room = oled_pick / 10000;
        oled_pick = 0;
        if (who >= 1 && who <= 5 && round && room <= 3) turn = (round - 1) * 5 + who - 1, wait = 35, next_room = room;
    }
    if (wait > 0) {
        if (!--wait) {
            if (pending) wait_for_answer();    // the last round ended while a brain was still thinking
            player = players_in_turn[turn % 5];
            arena_room = next_room;                                     // stays until another one is picked
            thoughts = think_us = think_max = late = wait_us = 0;
            arena_start(1 + turn++ / 5, player);
        }
        return;
    }
    if (arena.over) {
        printf("ROUND %s seed %d room %d tics %d kills %d shots %d hits %d health %d over %d trace %08x\n", player->name, arena.seed, arena_room, arena.tics,
               arena.kills, arena.shots, arena.hits, arena.health, arena.over, arena.trace);
        printf("BRAIN %s thoughts %d mean %d us max %d us, game waited %d times, %d us in all\n", player->name, thoughts,
               thoughts ? think_us / thoughts : 0, think_max, late, wait_us);
        wait = 35 * 3;                         // let the player lie there for three seconds
        return;
    }
    snprintf(oled_label, sizeof oled_label, "%s %s%d  %d.%dS  KILLS %d", player->name, (const char *[]){"R", "DARK ", "PAPER ", "BOARDS "}[arena_room], arena.seed, arena.tics / 35, arena.tics % 35 * 10 / 35, arena.kills);
}
#endif

static void doom_task(void *arg)
{
    static char const *argv[] = {"doom", "-nomusic", "-uncapped"};
#if !RISK_CHECK
    G_BotTiccmd = referee;
    G_BeforeTic = arena_before_tic;
    game = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(brain_task, "brain", 4096, NULL, 3, &brain, 1);
    arena_think = start_thinking, arena_wait = wait_for_answer;
#endif
    doom_main(sizeof argv / sizeof argv[0], argv);
}

void app_main(void)
{
    oled_init();
    I_ReserveScreen();
#if RISK_CHECK
    standin_prepare();
#else
    eyes_prepare(big_memory, fast_memory);
#endif
    BaseType_t ok = xTaskCreatePinnedToCore(doom_task, "doom", 22480, NULL, 5, NULL, 0);
    configASSERT(ok == pdPASS);
}
