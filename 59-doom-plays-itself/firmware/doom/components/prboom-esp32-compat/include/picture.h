#pragma once
#include <stdint.h>
typedef struct {
    const uint8_t *brightness;            // palette index -> brightness 0..255
    int16_t (*grey)[128];                 // 64 rows
    int16_t (*sharp)[132];                // 66 rows: spare room for Atkinson errors past the edge
    uint8_t (*pages)[128];                // the finished dots, 8 rows to a byte, top bit lowest
    int follow, black, white;             // how fast the exposure follows the picture (256 = at once), and where it is now
} picture_t;
extern picture_t picture_oled;            // what the OLED shows
extern uint8_t oled_brightness[256];
extern uint8_t picture_pages[8][128];
extern int picture_bayer, picture_cut_dark;
void picture_shrink(picture_t *me, const unsigned char *frame);   // step 1: 320x170 colours to 128x64 greys
void picture_finish(picture_t *me);                               // step 2: greys to dots
