#pragma once
#include <stddef.h>
#include "picture.h"
extern picture_t look_picture;
void look_prepare(void *(*take)(size_t bytes));    // once, before the first round
void look_now(void);                               // inside the game: draw and shrink. picture_finish(&look_picture) may then run on the other core
