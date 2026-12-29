// What Eyes gets to see: the game drawn at the exact moment of the look, turned into 128x64 dots by the OLED's own picture code.
// The OLED itself runs at its own pace, so its frames can't be used: two machines would never catch the same one.
#include <stdlib.h>
#include "doomstat.h"
#include "r_main.h"
#include "r_fps.h"
#include "v_video.h"
#include "w_wad.h"
#include "look.h"

extern boolean setsizeneeded;
void R_ExecuteSetViewSize(void);
static uint8_t brightness[256];
picture_t look_picture = {.brightness = brightness, .follow = 256, .black = 7834, .white = 78336 + 52224};

void look_prepare(void *(*take)(size_t bytes))
{
    look_picture.grey = take(64 * 128 * 2), look_picture.sharp = take(66 * 132 * 2), look_picture.pages = take(8 * 128);
}

void look_now(void)
{
    static int ready;
    if (!ready) {
        int lump = W_GetNumForName("PLAYPAL");
        const byte *c = (const byte *)W_CacheLumpNum(lump);              // the normal colours: no red flash when hurt
        for (int i = 0; i < 256; i++, c += 3) brightness[i] = (299 * c[0] + 587 * c[1] + 114 * c[2] + 500) / 1000;
        W_UnlockLumpNum(lump);
        ready = 1;
    }
    if (setsizeneeded) R_ExecuteSetViewSize();                            // the very first look comes before the game has drawn anything
    int smooth = movement_smooth;
    movement_smooth = 0;                                                  // this very tic, not something between two
    R_RenderPlayerView(&players[consoleplayer]);
    movement_smooth = smooth;
    picture_shrink(&look_picture, screens[0].data);
}
