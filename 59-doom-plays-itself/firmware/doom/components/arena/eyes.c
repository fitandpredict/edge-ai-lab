// Eyes: sees the dots of the OLED and nothing else. A small vision net (whole numbers, ESP-NN) turns every look into 48 numbers;
// those of the last eight looks and its own last eight presses decide the next press. Trained by mac/train_eyes.py.
#include <string.h>
#include "arena.h"
#include "esp_nn.h"
#include "eyes_net.h"
#include "look.h"
#include "tanh_table.h"

#define LOOKS 8
#define PRESS 13
#define NOTE (EYES_SMALL + PRESS)
static int8_t *in, *a, *b;
static void *scratch;
static float notes[LOOKS][NOTE];
static action_t pressed;
static int first_look;

typedef enum { DEPTH, POINT } kind_t;

// One layer. scratch_only: just say how much scratch it needs.
static int layer(kind_t kind, const eyes_layer_t *l, const int8_t *from, int w, int h, int8_t *to, int scratch_only)
{
    int k = kind == DEPTH ? 3 : 1, stride = kind == DEPTH ? 2 : 1;
    data_dims_t id = {w, h, l->from, 1}, od = {w / stride, h / stride, l->to, 1}, fd = {k, k, kind == DEPTH ? l->to : l->from, 1};
    quant_data_t q = {.shift = (int32_t *)l->shift, .mult = (int32_t *)l->mult};
    if (kind == DEPTH) {
        dw_conv_params_t p = {.in_offset = 128, .out_offset = -128, .ch_mult = l->to / l->from, .stride = {2, 2}, .padding = {0, 0}, .dilation = {1, 1}, .activation = {-128, 127}};
        if (scratch_only) return esp_nn_get_depthwise_conv_scratch_size(&id, &fd, &od, &p);
        esp_nn_set_depthwise_conv_scratch_buf(scratch);
        esp_nn_depthwise_conv_s8(&id, from, &fd, l->weights, l->bias, &od, to, &p, &q);
    } else {
        conv_params_t p = {.in_offset = 128, .out_offset = -128, .stride = {1, 1}, .padding = {0, 0}, .dilation = {1, 1}, .activation = {-128, 127}};
        if (scratch_only) return esp_nn_get_conv_scratch_size(&id, &fd, &od, &p);
        esp_nn_set_conv_scratch_buf(scratch);
        esp_nn_conv_s8(&id, from, &fd, l->weights, l->bias, &od, to, &p, &q);
    }
    return 0;
}

static int eye(int scratch_only)
{
    int w = 128, h = 64, most = layer(DEPTH, &eyes_layers[0], in, w, h, a, scratch_only);
    for (int i = 0; i < 3; i++) {
        w /= 2, h /= 2;
        int n = layer(DEPTH, &eyes_layers[1 + 2 * i], a, w, h, b, scratch_only);
        if (n > most) most = n;
        n = layer(POINT, &eyes_layers[2 + 2 * i], b, w / 2, h / 2, a, scratch_only);
        if (n > most) most = n;
    }
    int n = layer(POINT, &eyes_layers[7], a, 8, 4, b, scratch_only);
    return n > most ? n : most;
}

// slow: big memory (PSRAM on the board), fast: memory inside the chip
void eyes_prepare(void *(*slow)(size_t bytes), void *(*fast)(size_t bytes))
{
    look_prepare(slow);
    scratch = fast(eye(1) + 32);
    in = slow(128 * 64 + 16), a = slow(64 * 32 * EYES_WIDTH + 16), b = slow(32 * 16 * 2 * EYES_WIDTH + 16);
}

static void start(int seed) { memset(notes, 0, sizeof notes), first_look = 1; }

static void see(const facts_t *f)                  // f is ignored: the picture is all it gets
{
    pressed = arena_action;
    look_now();
}

static int best(const float *v, int n)
{
    int k = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[k]) k = i;
    return k;
}

static void think(action_t *act)
{
    picture_finish(&look_picture);
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 128; x++) in[y * 128 + x] = look_picture.pages[y >> 3][x] >> (y & 7) & 1 ? 127 : -128;
    eye(0);
    memmove(notes[0], notes[1], sizeof notes - sizeof notes[0]);
    float *n = notes[LOOKS - 1];
    for (int i = 0; i < EYES_SMALL; i++) {
        const float *w = eyes_small + i * (EYES_FEATURES + 1);
        float s = w[EYES_FEATURES];
        for (int j = 0; j < EYES_FEATURES; j++) s += w[j] * (float)(b[j] + 128);
        n[i] = same_tanh(s);
    }
    for (int i = 0; i < PRESS; i++) n[EYES_SMALL + i] = 0;
    if (!first_look) n[EYES_SMALL + pressed.turn + 2] = n[EYES_SMALL + 5 + pressed.forward + 1] = n[EYES_SMALL + 8 + pressed.side + 1] = n[EYES_SMALL + 11 + pressed.fire] = 1;
    first_look = 0;
    float mind[EYES_MIND], out[PRESS];
    for (int i = 0; i < EYES_MIND; i++) {
        const float *w = eyes_mind + i * (LOOKS * NOTE + 1);
        float s = w[LOOKS * NOTE];
        for (int j = 0; j < LOOKS * NOTE; j++) s += w[j] * notes[0][j];
        mind[i] = same_tanh(s);
    }
    for (int i = 0; i < PRESS; i++) {
        const float *w = eyes_press + i * (EYES_MIND + 1);
        float s = w[EYES_MIND];
        for (int j = 0; j < EYES_MIND; j++) s += w[j] * mind[j];
        out[i] = s;
    }
    act->turn = best(out, 5) - 2, act->forward = best(out + 5, 3) - 1, act->side = best(out + 8, 3) - 1, act->fire = best(out + 11, 2);
}
const player_ai_t player_eyes = {"Eyes", start, see, think};
