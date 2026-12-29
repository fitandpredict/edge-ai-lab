// The net: 128x64 picture in, 6 buttons out. One 3x3 layer, three depthwise + 1x1 pairs, one full layer. Every step halves the
// picture and doubles the channels. "Width" is the number of channels in the first layer.
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_nn.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "standin.h"

#define MAXC (48 * 8)
#define IN_BYTES (128 * 64)
static const struct { int width, internal; const char *name; } nets[STANDIN_MODES] = {
    {0, 0, "off"}, {8, 1, "w8 internal"}, {16, 1, "w16 internal"}, {16, 0, "w16 PSRAM"}, {32, 0, "w32 PSRAM"}, {48, 0, "w48 PSRAM"}};

volatile int standin_mode, standin_running;
volatile unsigned standin_runs, standin_us;
static const int8_t *flash_weights;
static int8_t *in_i, *a_i, *b_i, *in_p, *a_p, *b_p, *check;
static int32_t *bias, *mult, *shift;
static void *scratch;
static int scratch_need, mismatches;
static uint32_t macs;
static SemaphoreHandle_t prepared;

typedef enum { CONV, DEPTH } kind_t;
static int widest_inside, layer_us[9], layer_n, plain_first;

static void layer(kind_t kind, const int8_t **w, const int8_t *in, int iw, int ih, int ic, int8_t *out, int oc, int k, int stride, int measure)
{
    data_dims_t id = {iw, ih, ic, 1}, od = {iw / stride, ih / stride, oc, 1}, fd = {k, k, kind == CONV ? ic : oc, 1};
    quant_data_t q = {.shift = shift, .mult = mult};
    int bytes = od.width * od.height * oc, count = k * k * (kind == CONV ? ic * oc : oc), need;
    int pad = stride == 1 ? k / 2 : 0;
    int64_t t = esp_timer_get_time();
    if (kind == CONV) {
        conv_params_t p = {.in_offset = 128, .out_offset = 0, .stride = {stride, stride}, .padding = {pad, pad}, .dilation = {1, 1}, .activation = {-128, 127}};
        need = esp_nn_get_conv_scratch_size(&id, &fd, &od, &p);
        if (measure == 1) goto sizes;
        esp_nn_set_conv_scratch_buf(scratch);
        esp_nn_conv_s8(&id, in, &fd, *w, bias, &od, out, &p, &q);
        if (measure == 3) layer_us[layer_n++] = esp_timer_get_time() - t;
        if (measure == 2) esp_nn_conv_s8_ansi(&id, in, &fd, *w, bias, &od, check, &p, &q);
    } else {
        dw_conv_params_t p = {.in_offset = 128, .out_offset = 0, .ch_mult = oc / ic, .stride = {stride, stride}, .padding = {pad, pad}, .dilation = {1, 1}, .activation = {-128, 127}};
        need = esp_nn_get_depthwise_conv_scratch_size(&id, &fd, &od, &p);
        if (measure == 1) goto sizes;
        esp_nn_set_depthwise_conv_scratch_buf(scratch);
        esp_nn_depthwise_conv_s8(&id, in, &fd, *w, bias, &od, out, &p, &q);
        if (measure == 3) layer_us[layer_n++] = esp_timer_get_time() - t;
        if (measure == 2) esp_nn_depthwise_conv_s8_ansi(&id, in, &fd, *w, bias, &od, check, &p, &q);
    }
    if (measure == 2 && memcmp(out, check, bytes)) mismatches++;
    *w += (count + 15) & ~15;
    return;
sizes:
    if (need > scratch_need) scratch_need = need;
    macs += od.width * od.height * count ;
    *w += (count + 15) & ~15;
}

// measure: 0 = just run, 1 = only add up scratch and multiplications, 2 = run and compare with the plain C version
static int run(int m, int measure)
{
    int W = nets[m].width, in_ram = nets[m].internal;
    int8_t *in = in_ram ? in_i : in_p, *a = in_ram ? a_i : a_p, *b = in_ram ? b_i : b_p, out[8];
    const int8_t *w = flash_weights;
    // one input channel, so a depthwise layer with W outputs per input is the same sum as a normal 3x3 layer
    layer_n = 0;
    layer(plain_first ? CONV : DEPTH, &w, in, 128, 64, 1, a, W, 3, 2, measure);
    int c = W, iw = 64, ih = 32;
    for (int i = 0; i < 3; i++) {
        layer(DEPTH, &w, a, iw, ih, c, b, c, 3, 2, measure);
        iw /= 2, ih /= 2;
        layer(CONV, &w, b, iw, ih, c, a, 2 * c, 1, 1, measure);
        c *= 2;
    }
    int n = iw * ih * c;
    if (measure == 1) macs += n * 6, w += (n * 6 + 15) & ~15;
    else esp_nn_fully_connected_s8(a, 128, n, w, 0, bias, out, 6, 0, -9, 1 << 30, -128, 127), w += (n * 6 + 15) & ~15;
    return w - flash_weights;
}

static void task(void *arg)
{
    for (int m = 1; m < STANDIN_MODES; m++) {
        if (nets[m].internal && nets[m].width > widest_inside) continue;
        macs = 0;
        int size = run(m, 1);
        mismatches = 0;
        run(m, 2);
        int64_t t = esp_timer_get_time();
        for (int i = 0; i < 10; i++) run(m, 0);
        t = esp_timer_get_time() - t;
        printf("STANDIN alone: mode %d, %s, %u multiplications, %d weights, %d us, layers that differ from plain C: %d\n",
               m, nets[m].name, (unsigned)macs, size, (int)(t / 10), mismatches);
        for (plain_first = 1; plain_first >= 0; plain_first--) {
            run(m, 3);
            printf("STANDIN layers (%s first layer), us:", plain_first ? "normal" : "depthwise");
            for (int i = 0; i < layer_n; i++) printf(" %d", layer_us[i]);
            printf("\n");
        }
        plain_first = 0;
        vTaskDelay(2);
    }
    heap_caps_free(check);
    printf("STANDIN internal after: %u free, largest %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    xSemaphoreGive(prepared);
    for (;;) {
        int m = standin_mode;
        if (nets[m].internal && nets[m].width > widest_inside) m = 0;
        standin_running = m;
        if (!m) {
            vTaskDelay(1);
            continue;
        }
        int64_t t = esp_timer_get_time();
        run(m, 0);
        standin_us += esp_timer_get_time() - t;
        standin_runs++;
    }
}

static int8_t *take(int bytes, int caps)
{
    int8_t *p = heap_caps_aligned_alloc(16, bytes, caps | MALLOC_CAP_8BIT);
    configASSERT(p);
    return p;
}

void standin_prepare(void)
{
    const esp_partition_t *part = esp_partition_find_first(66, 8, NULL);
    configASSERT(part);
    esp_partition_mmap_handle_t h;
    ESP_ERROR_CHECK(esp_partition_mmap(part, 0, 512 * 1024, ESP_PARTITION_MMAP_DATA, (const void **)&flash_weights, &h));
    printf("STANDIN internal before: %u free, largest %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    // biggest piece first; the rest of the fast memory is in fragments
    for (int m = 1; m < STANDIN_MODES; m++) run(m, 1);
    scratch = take(scratch_need + 16, MALLOC_CAP_INTERNAL);
    in_i = take(IN_BYTES, MALLOC_CAP_INTERNAL), b_i = take(512 * 16, MALLOC_CAP_INTERNAL);
    if (heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) >= 2048 * 16 + 64) a_i = take(2048 * 16, MALLOC_CAP_INTERNAL), widest_inside = 16;
    else a_i = take(2048 * 8, MALLOC_CAP_INTERNAL), widest_inside = 8;
    printf("STANDIN scratch %d bytes; widest net that fits in fast memory: w%d\n", scratch_need, widest_inside);
    in_p = take(IN_BYTES, MALLOC_CAP_SPIRAM), a_p = take(2048 * 48, MALLOC_CAP_SPIRAM), b_p = take(512 * 48, MALLOC_CAP_SPIRAM);
    check = take(2048 * 48, MALLOC_CAP_SPIRAM);
    bias = (int32_t *)take(MAXC * 4, MALLOC_CAP_INTERNAL), mult = (int32_t *)take(MAXC * 4, MALLOC_CAP_INTERNAL), shift = (int32_t *)take(MAXC * 4, MALLOC_CAP_INTERNAL);
    for (int i = 0; i < MAXC; i++) bias[i] = i * 7 - 900, mult[i] = 1500000000 + i * 1000, shift[i] = -8;
    for (int i = 0; i < IN_BYTES; i++) in_i[i] = in_p[i] = (i * 2654435761u) >> 24;
    prepared = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(task, "standin", 8192, NULL, 3, NULL, 1);     // below the screen task, so the picture always goes first
    xSemaphoreTake(prepared, portMAX_DELAY);
}
