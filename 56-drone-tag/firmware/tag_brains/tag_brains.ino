// Both tag players' brains on one ESP32-S3. The Mac runs the physics and asks for both moves every 10 ms of flight.
//   Mac -> Chip   AA 55 + 2 x 34 float32 (what the chaser sees, what the runner sees)
//   Chip -> Mac   55 AA + 2 x 4 float32 motor powers + 2 x uint32 microseconds of thinking
//   'I' -> one JSON line: size, free RAM
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include "esp_dsp.h"
#include "brains.h"

static float A[64] __attribute__((aligned(16))), B[64] __attribute__((aligned(16)));

static uint32_t think(const Brain& n, const float* obs, float* act) {
  int64_t t0 = esp_timer_get_time();
  float *x = A, *y = B;
  for (int i = 0; i < DIMS[0]; i++) x[i] = fminf(fmaxf((obs[i] - n.m[i]) * n.r[i], -8.0f), 8.0f);
  for (int l = 0; l < 3; l++) {
    for (int o = 0; o < DIMS[l + 1]; o++) {
      float acc;
      dsps_dotprod_f32(n.W[l] + o * DIMS[l], x, &acc, DIMS[l]);
      acc += n.b[l][o];
      y[o] = l < 2 ? acc / (1.0f + expf(-acc)) : tanhf(acc);
    }
    float* t = x; x = y; y = t;
  }
  memcpy(act, x, 16);
  return (uint32_t)(esp_timer_get_time() - t0);
}

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(921600);
  for (Brain& n : BRAINS)
    for (int l = 0; l < 3; l++) {  // weights into fast internal RAM
      size_t s = (size_t)DIMS[l] * DIMS[l + 1] * 4;
      float* p = (float*)heap_caps_aligned_alloc(16, s, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      if (p) { memcpy(p, n.W[l], s); n.W[l] = p; }
    }
}

void loop() {
  if (!Serial.available()) return;
  int c = Serial.read();
  if (c == 'I') {
    Serial.printf("{\"numbers_both\":%d,\"kib\":%.0f,\"free_internal\":%u}\n", PARAMS_BOTH, PARAMS_BOTH * 4 / 1024.0,
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  } else if (c == 0xAA) {
    uint32_t t = millis();
    while (!Serial.available() && millis() - t < 50) {}
    if (Serial.read() != 0x55) return;
    static float obs[68];
    if (Serial.readBytes((uint8_t*)obs, sizeof obs) != sizeof obs) return;
    float act[8]; uint32_t us[2];
    for (int k = 0; k < 2; k++) us[k] = think(BRAINS[k], obs + 34 * k, act + 4 * k);
    uint8_t out[42] = {0x55, 0xAA};
    memcpy(out + 2, act, 32); memcpy(out + 34, us, 8);
    Serial.write(out, sizeof out);
  }
}
