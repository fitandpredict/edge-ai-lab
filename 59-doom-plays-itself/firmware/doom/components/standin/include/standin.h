#pragma once
#include <stdint.h>
// Risk check: a vision net with random weights and a real net's cost, run flat out on core 1 beside Doom.
#define STANDIN_MODES 6
extern volatile int standin_mode;          // what is asked for; 0 = off
extern volatile int standin_running;       // what is really running now
extern volatile unsigned standin_runs, standin_us;   // finished runs and their total time
void standin_prepare(void);                // reserves memory, checks the maths, times every net alone, then waits
