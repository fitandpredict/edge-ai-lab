// Mac platform layer, from Viteckpl/Doomek's PC simulator (GPL-2.0-or-later): replaces components/prboom-esp32-compat. No picture, sound or clock; WADs are kept in memory.
#include "config.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "doomdef.h"
#include "doomstat.h"
#include "doomtype.h"
#include "d_net.h"
#include "protocol.h"
#include "i_network.h"
#include "r_draw.h"
#include "st_stuff.h"
#include "i_sound.h"
#include "i_system.h"
#include "i_video.h"
#include "lprintf.h"
#include "m_argv.h"
#include "r_fps.h"
#include "v_video.h"
#include "i_main.h"
#include "w_wad.h"
#include "picture.h"
#include <ctype.h>

const char *doomek_wads[2] = {"wad/doom1.wad", "wad/prboom-plus.wad"};
static const char *mode_names[2] = {"doom2.wad", "prboom-plus.wad"};
static struct { byte *d; int n; } file[2];
static struct { int which, level; } fd[8];
int doomek_clock;

int64_t esp_timer_get_time(void) { return (int64_t)clock() * 1000000 / CLOCKS_PER_SEC; }

int I_Open(const char *wad, int flags)
{
    for (int i = 0; i < 2; i++) {
        if (strcasecmp(wad, mode_names[i])) continue;
        if (!file[i].d) {
            FILE *f = fopen(doomek_wads[i], "rb");
            if (!f) {
                fprintf(stderr, "missing file %s\n", doomek_wads[i]);
                exit(2);
            }
            fseek(f, 0, SEEK_END);
            file[i].n = ftell(f);
            rewind(f);
            file[i].d = malloc(file[i].n);
            fread(file[i].d, 1, file[i].n, f);
            fclose(f);
        }
        for (int k = 0; k < 8; k++)
            if (!fd[k].which) {
                fd[k].which = i + 1;
                fd[k].level = 0;
                return k;
            }
    }
    return -1;
}

int I_Lseek(int f, off_t o, int from) { return fd[f].level = from == SEEK_SET ? o : fd[f].level + o; }
int I_Filelength(int f) { return file[fd[f].which - 1].n; }
void I_Close(int f) { fd[f].which = 0; }
void *I_Mmap(void *a, size_t n, int p, int fl, int f, off_t o) { return file[fd[f].which - 1].d + o; }
int I_Munmap(void *a, size_t n) { return 0; }
void I_Read(int f, void *b, size_t n)
{
    memcpy(b, file[fd[f].which - 1].d + fd[f].level, n);
    fd[f].level += n;
}
const char *I_DoomExeDir(void) { return ""; }
char *I_FindFile(const char *n, const char *e)
{
    char *s = malloc(strlen(n) + strlen(e) + 1);
    sprintf(s, "%s%s", n, e);
    for (int i = 0; i < 2; i++)
        if (!strcasecmp(s, mode_names[i])) return s;
    free(s);
    return NULL;
}
void I_SetAffinityMask(void) {}
void I_uSleep(unsigned long u) {}
int realtime = 0;
static int note_timer(void) { return doomek_clock; }
int (*I_GetTime)(void) = note_timer;
int I_GetTime_RealTime(void) { return doomek_clock; }
const int displaytime = 0;
fixed_t I_GetTimeFrac(void) { return FRACUNIT; }
void I_GetTime_SaveMS(void) {}
unsigned long I_GetRandomTimeSeed(void) { return 4; }
const char *I_GetVersionString(char *b, size_t n) { return strcpy(b, "doomek-pc"); }
const char *I_SigString(char *b, size_t n, int s) { return b; }

int realtic_clock_rate = 100;
unsigned int endoom_mode;
void I_Init(void) { R_InitInterpolation(); }
void I_SafeExit(int rc)
{
    fflush(stdout);
    if (rc) abort();
    exit(rc);
}

// --- video: just enough for the engine to start ---
int use_fullscreen, use_doublebuffer, usejoystick, joyleft, joyright, joyup, joydown;
static byte *screen0_buf;
void I_StartTic(void) {}
void I_StartFrame(void) {}
void I_ShutdownGraphics(void) {}
void I_UpdateNoBlit(void) {}
int I_StartDisplay(void) { return true; }
void I_EndDisplay(void) {}
void I_SetFrameSwapAllowed(int a) {}
int I_FrameBufferSwaps(void) { return 0; }
void I_FinishUpdate(void)
{
    picture_shrink(&picture_oled, screens[0].data);
    picture_finish(&picture_oled);
}
void I_SetPalette(int pal)
{
    int lump = W_GetNumForName("PLAYPAL");
    const byte *c = (const byte *)W_CacheLumpNum(lump) + pal * 3 * 256;
    for (int i = 0; i < 256; i++, c += 3) oled_brightness[i] = (299 * c[0] + 587 * c[1] + 114 * c[2] + 500) / 1000;
    W_UnlockLumpNum(lump);
}
void I_PreInitGraphics(void) { screen0_buf = calloc(SCREENWIDTH, SCREENHEIGHT); }
void I_SetRes(void)
{
    for (int i = 0; i < 5; i++) {
        if (i == 3) continue;
        screens[i].width = SCREENWIDTH;
        screens[i].height = i == 4 ? ST_SCALED_HEIGHT + 1 : SCREENHEIGHT;
        screens[i].byte_pitch = SCREENPITCH;
        screens[i].short_pitch = SCREENPITCH / V_GetModePixelDepth(VID_MODE16);
        screens[i].int_pitch = SCREENPITCH / V_GetModePixelDepth(VID_MODE32);
    }
    screens[0].not_on_heap = true;
    screens[0].data = screen0_buf;
}
void I_UpdateVideoMode(void)
{
    V_InitMode(VID_MODE8);
    V_DestroyUnusedTrueColorPalettes();
    V_FreeScreens();
    I_SetRes();
    V_AllocScreens();
    R_InitBuffer(SCREENWIDTH, SCREENHEIGHT);
}
void I_InitGraphics(void)
{
    static int one_go;
    if (!one_go++) I_UpdateVideoMode();
}

// --- sound ---
int snd_card, mus_card, snd_samplerate;
void I_SetChannels(void) {}
int I_GetSfxLumpNum(sfxinfo_t *s) { return 0; }
void I_UpdateSoundParams(int h, int v, int s, int p) {}
int I_StartSound(int id, int c, int v, int s, int p, int pr) { return 0; }
void I_StopSound(int h) {}
int I_SoundIsPlaying(int h) { return 0; }
int I_AnySoundStillPlaying(void) { return 0; }
void I_InitSound(void) {}
void I_ShutdownSound(void) {}
void I_InitMusic(void) {}
void I_ShutdownMusic(void) {}
void I_UpdateMusic(void) {}
void I_PlaySong(int h, int l) {}
void I_PauseSong(int h) {}
void I_ResumeSong(int h) {}
void I_StopSong(int h) {}
void I_UnRegisterSong(int h) {}
int I_RegisterSong(const void *d, size_t n) { return 0; }
int I_RegisterMusic(const char *f, musicinfo_t *s) { return 1; }
void I_SetMusicVolume(int v) {}

// --- repeatable memory: blocks of 2^n and 1.5 * 2^n bytes, freed ones go back on the stack of their size ---

static _Alignas(16) char pool[160 << 20];
static size_t used;
static struct picture_free { struct picture_free *continues; } *free_list[64];

void *sim_alloc(size_t n)
{
    size_t r = 32;
    int k = 0;
    while (r < n + 16) r = k++ % 2 ? r / 3 * 4 : r / 2 * 3;
    char *p = (char *)free_list[k];
    if (p) free_list[k] = free_list[k]->continues;
    else {
        if (used + r > sizeof pool) printf("SIMULATOR OUT OF MEMORY\n"), exit(4);
        p = pool + used, used += r;
    }
    *(int *)p = k;
    memset(p + 16, 0, n);
    return p + 16;
}

void sim_free(void *p)
{
    if (!p) return;
    char *q = (char *)p - 16;
    int k = *(int *)q;
    ((struct picture_free *)q)->continues = free_list[k], free_list[k] = (struct picture_free *)q;
}

char *strlwr(char *s) { for (char *p = s; *p; p++) *p = tolower((unsigned char)*p); return s; }
