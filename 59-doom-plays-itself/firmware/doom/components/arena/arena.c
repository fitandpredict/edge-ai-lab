// The test room: the last room of E1M1, the first level of Doom. Its two doors are switched off, everything in it is taken out,
// and imps keep coming from four spots, faster and faster. The map in the game file is not changed.
#include <stdlib.h>
#include <string.h>
#include "doomstat.h"
#include "g_game.h"
#include "info.h"
#include "m_random.h"
#include "p_map.h"
#include "p_maputl.h"
#include "p_mobj.h"
#include "p_tick.h"
#include "r_data.h"
#include "r_main.h"
#include "r_state.h"
#include "s_sound.h"
#include "tables.h"
#include "arena.h"

#define START_X 3008
#define START_Y -4450
#define MOST_ALIVE 5
#define CORPSE_TICS (35 * 2)
static const short spots[4][2] = {{2740, -4190}, {3276, -4190}, {2740, -4490}, {3276, -4490}};    // left, right, left near, right near

round_t arena;
int arena_numb, arena_room;
action_t arena_action;
void (*arena_think)(void (*think)(action_t *), action_t *answer);
void (*arena_wait)(void);
static action_t answer;
static int last_health, last_x, last_y;
static const player_ai_t *player;
static int pending_seed, starting, active, next_spawn, spawned;
static uint32_t dice_state;
static struct { mobj_t *mo; int health, dead_at; } imps[24];

static uint32_t roll(void) { dice_state ^= dice_state << 13, dice_state ^= dice_state >> 17, dice_state ^= dice_state << 5; return dice_state >> 8; }

void arena_start(int seed, const player_ai_t *p)
{
    pending_seed = seed, player = p, starting = 1, active = 0;
    memset(&arena, 0, sizeof arena);
    memset(&arena_action, 0, sizeof arena_action);
    G_DeferedInitNew(sk_medium, 1, 1);
}

// The three changed rooms, decided before anyone played in them. 1 and 2 only change what you see. 3 also stops bullets.
static void paper(int wall, int floor, int ceiling)
{
    for (int i = 0; i < numsectors; i++) sectors[i].floorpic = floor, sectors[i].ceilingpic = ceiling;
    for (int i = 0; i < numlines; i++)
        if (!lines[i].backsector) sides[lines[i].sidenum[0]].midtexture = wall;
        else for (int k = 0; k < 2; k++) {                              // the grilles stay
            side_t *s = &sides[lines[i].sidenum[k]];
            if (s->toptexture) s->toptexture = wall;
            if (s->bottomtexture) s->bottomtexture = wall;
        }
}

// Practice for Eyes: a third of the rounds as built, the rest with random light, half of those with random wallpaper too.
// Never the wallpaper of room 2 or anything near the light of room 1, so both stay new to it.
static void shuffle_room(void)
{
    static const char *const walls[] = {"BROWN1", "BROWN96", "GRAY7", "STARG3", "TEKWALL4", "BRNSMAL1", "COMPTALL", "STONE2", "METAL1", "BROWNHUG", "BROWNGRN"};
    static const char *const flats[] = {"FLOOR5_1", "FLOOR5_2", "FLOOR6_2", "FLAT5_5", "FLAT20", "FLAT23", "CEIL3_5"};
    uint32_t r = (uint32_t)pending_seed * 2654435761u;
    r ^= r >> 15, r *= 2246822519u, r ^= r >> 13, r *= 3266489917u, r ^= r >> 16;
    if (r % 3 == 0) return;
    int light = 48 + (r >> 4) % 176;                                    // 48 to 79 and 112 to 255
    if (light >= 80) light += 32;
    for (int i = 0; i < numsectors; i++) sectors[i].lightlevel = light;
    if (r >> 12 & 1) paper(R_TextureNumForName(walls[(r >> 13) % 11]), R_FlatNumForName(flats[(r >> 17) % 7]), R_FlatNumForName(flats[(r >> 21) % 7]));
}

static void change_room(void)
{
    if (arena_room == 4) shuffle_room();
    if (arena_room == 1) for (int i = 0; i < numsectors; i++) sectors[i].lightlevel = 96;
    if (arena_room == 2) paper(R_TextureNumForName("STARTAN3"), R_FlatNumForName("FLOOR4_8"), R_FlatNumForName("CEIL5_2"));
    if (arena_room == 3) {
        int board = R_TextureNumForName("BROWNGRN");
        for (int i = 0; i < numlines; i++) {
            int x = lines[i].v1->x >> FRACBITS, y = lines[i].v1->y >> FRACBITS;
            if (!lines[i].backsector || lines[i].v2->x != lines[i].v1->x || (x != 2888 && x != 3128) || y < -4352 || y > -4160) continue;
            for (int k = 0; k < numsegs; k++) if (segs[k].linedef == &lines[i]) segs[k].backsector = NULL;
            for (int k = 0; k < 2; k++) sides[lines[i].sidenum[k]].midtexture = board;
            lines[i].backsector = NULL, lines[i].flags &= ~ML_TWOSIDED, lines[i].flags |= ML_BLOCKING;
        }
    }
}

static void prepare_room(void)
{
    mobj_t *me = players[consoleplayer].mo;
    // empty the level: monsters, items, blinking lights
    for (thinker_t *t = thinkercap.next, *n; t != &thinkercap; t = n) {
        n = t->next;
        if (t->function == P_MobjThinker) {
            if ((mobj_t *)t != me) P_RemoveMobj((mobj_t *)t);
        } else if (t->function) P_RemoveThinker(t);
    }
    for (int i = 0; i < numlines; i++) {
        lines[i].special = 0;                                           // no doors, lifts or triggers
        // Close the two side rooms, for the player and the imps: anyone who walked in there was hard to reach and lived for a minute.
        int x1 = lines[i].v1->x >> FRACBITS, x2 = lines[i].v2->x >> FRACBITS, y1 = lines[i].v1->y >> FRACBITS, y2 = lines[i].v2->y >> FRACBITS;
        if (x1 > 2690 && x1 < 3310 && x2 > 2690 && x2 < 3310 && y1 == y2 && ((y1 > -4170 && y1 < -4140) || (y1 > -4550 && y1 < -4530)) && lines[i].backsector)
            lines[i].flags |= ML_BLOCKING;
    }
    for (int i = 0; i < numsectors; i++) {
        sectors[i].special = 0;
        if (sectors[i].lightlevel < 208) sectors[i].lightlevel = 208;   // bright enough to read on 128x64 dots
    }
    change_room();
    P_UnsetThingPosition(me);
    me->x = START_X << FRACBITS, me->y = START_Y << FRACBITS;
    P_SetThingPosition(me);
    me->floorz = me->z = me->subsector->sector->floorheight, me->ceilingz = me->subsector->sector->ceilingheight;
    me->angle = ANG90, me->momx = me->momy = me->momz = 0;
    players[consoleplayer].viewz = me->z + VIEWHEIGHT;
    // same seed, same round, however long the game has been running
    rngseed = pending_seed * 7919 + 17;
    M_ClearRandom();
    basetic = gametic;
    dice_state = 0x9E3779B9u * (uint32_t)(pending_seed + 1) ^ 0x5bd1e995u;
    if (!dice_state) dice_state = 1;
    for (int i = 0; i < 8; i++) roll();
    memset(imps, 0, sizeof imps);
    arena.seed = pending_seed, arena.trace = 2166136261u;
    next_spawn = 35, spawned = 0;
    last_health = players[consoleplayer].health, last_x = me->x, last_y = me->y;
    memset(&answer, 0, sizeof answer);
}

static void spawn(void)
{
    mobj_t *me = players[consoleplayer].mo;
    int slot = -1;
    for (int i = 0; i < 24 && slot < 0; i++) if (!imps[i].mo) slot = i;
    if (slot < 0) return;
    int first = spawned ? (int)(roll() % 4) : 0;                        // the first one always walks in from the left
    for (int k = 0; k < 4; k++) {
        const short *s = spots[(first + k) & 3];
        fixed_t x = s[0] << FRACBITS, y = s[1] << FRACBITS;
        if (P_AproxDistance(me->x - x, me->y - y) < 200 * FRACUNIT) continue;
        mobj_t *m = P_SpawnMobj(x, y, ONFLOORZ, MT_TROOP);
        if (!P_CheckPosition(m, x, y)) {
            P_RemoveMobj(m);
            continue;
        }
        m->angle = R_PointToAngle2(x, y, me->x, me->y);
        P_SetTarget(&m->target, me);
        P_SetMobjState(m, mobjinfo[MT_TROOP].seestate);
        P_SetTarget(&imps[slot].mo, m);
        imps[slot].health = m->health, imps[slot].dead_at = 0;
        spawned++;
        return;
    }
}

static void mix(unsigned v) { arena.trace = (arena.trace ^ v) * 16777619u; }

static void keep_score(void)
{
    player_t *p = &players[consoleplayer];
    arena.health = p->health, arena.alive = 0;
    if (p->ammo[am_clip] < 50) arena.shots += 50 - p->ammo[am_clip];
    p->ammo[am_clip] = 50;
    mix(p->mo->x), mix(p->mo->y), mix(p->mo->angle), mix(p->health);
    for (int i = 0; i < 24; i++) {
        mobj_t *m = imps[i].mo;
        if (!m) continue;
        mix(m->x), mix(m->y), mix(m->health);
        if (m->health < imps[i].health && !imps[i].dead_at) arena.hits++;
        imps[i].health = m->health;
        if (m->health > 0) arena.alive++;
        else if (!imps[i].dead_at) arena.kills++, imps[i].dead_at = arena.tics + 1;
        else if (arena.tics - imps[i].dead_at > CORPSE_TICS) {
            P_SetTarget(&imps[i].mo, NULL);
            P_RemoveMobj(m);
        }
    }
}

void arena_facts(facts_t *f)
{
    mobj_t *me = players[consoleplayer].mo;
    memset(f, 0, sizeof *f);
    if (!me) return;
    f->x = me->x >> FRACBITS, f->y = me->y >> FRACBITS, f->angle = me->angle >> 16, f->health = players[consoleplayer].health;
    f->hurt = last_health - f->health;
    mobj_t *by = players[consoleplayer].attacker;
    if (f->hurt > 0 && by) f->hurt_angle = (short)((R_PointToAngle2(me->x, me->y, by->x, by->y) - me->angle) >> 16);
    f->blocked = arena_action.forward && P_AproxDistance(me->x - last_x, me->y - last_y) < 6 * FRACUNIT;       // pushed, but went nowhere
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function != P_MobjThinker || !((m->type == MT_TROOP && m->health > 0) || (m->type == MT_TROOPSHOT && m->flags & MF_MISSILE))) continue;
        int d = P_AproxDistance(m->x - me->x, m->y - me->y) >> FRACBITS, k = f->n < ARENA_SEES ? f->n++ : ARENA_SEES;
        while (k > 0 && f->see[k - 1].dist > d) {                       // nearest first
            if (k < ARENA_SEES) f->see[k] = f->see[k - 1];
            k--;
        }
        if (k == ARENA_SEES) continue;
        f->see[k].x = m->x >> FRACBITS, f->see[k].y = m->y >> FRACBITS, f->see[k].dist = d;
        f->see[k].angle = (short)((R_PointToAngle2(me->x, me->y, m->x, m->y) - me->angle) >> 16);   // 0 = straight ahead, left is positive
        f->see[k].visible = P_CheckSight(me, m), f->see[k].fireball = m->type == MT_TROOPSHOT;
    }
}

void arena_before_tic(void)
{
    player_t *p = &players[consoleplayer];
    if (starting) {
        if (!p->mo || leveltime) return;       // the level is not there yet
        starting = 0, active = 1;
        prepare_room();
        if (player) player->start(pending_seed);
    }
    if (!active) return;
    ticcmd_t *c = &p->cmd;
    memset(c, 0, sizeof *c);
    if (arena.over) return;
    if (arena.tics) keep_score();
    if (p->playerstate == PST_DEAD || p->health <= 0) arena.over = 1;
    else if (arena.tics >= ARENA_LIMIT) arena.over = 2;
    if (arena.over) return;
    if (arena.tics >= next_spawn && arena.alive < MOST_ALIVE) {
        P_MapStart();
        spawn();
        P_MapEnd();
        int gap = 35 * 6 - spawned * 12;       // 6 s apart at first, down to 2 s
        next_spawn = arena.tics + (gap < 70 ? 70 : gap);
    }
    int beat = arena.tics % ARENA_TICS_PER_DECISION;
    if (player && beat == 0) {
        facts_t f;
        arena_facts(&f);
        last_health = p->health, last_x = p->mo->x, last_y = p->mo->y;
        player->see(&f);
        if (arena_think) arena_think(player->think, &answer);
        else player->think(&answer);
    } else if (player && beat == ARENA_REACTION) {
        if (arena_wait) arena_wait();
        arena_action = answer;
    }
    static const short turns[5] = {-1280, -320, 0, 320, 1280};
    const action_t *a = &arena_action;
    c->angleturn = turns[(a->turn < -2 ? -2 : a->turn > 2 ? 2 : a->turn) + 2];
    c->forwardmove = 50 * a->forward, c->sidemove = 40 * a->side;
    if (a->fire) c->buttons |= BT_ATTACK;
    arena.tics++;
}
