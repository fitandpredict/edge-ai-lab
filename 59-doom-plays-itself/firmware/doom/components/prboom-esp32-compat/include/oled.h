#ifndef OLED_H
#define OLED_H
// 1.3" SH1106 OLED, 128x64, on I2C: a 320x170 Doom frame (palette indices) -> 1 bit.
#include <stdint.h>
typedef unsigned char byte;

extern uint8_t oled_brightness[256];   // palette index -> brightness 0..255

byte *oled_submit(byte *screen, int swap);
void oled_init(void);
extern volatile int oled_pick;                  // typed over USB as p, player digit, three-digit round, Enter; 0 = nothing
extern char oled_label[40];              // capitals and digits, drawn over the top of the picture; the players never see it
#endif
