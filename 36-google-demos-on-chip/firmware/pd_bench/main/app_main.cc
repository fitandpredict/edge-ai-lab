// Episode 36: Google's TFLite Micro person_detection model (the 2019 96x96 int8 classifier, as shipped in
// espressif/esp-tflite-micro) on Chip's live OV3660 camera, every stage timed, so it can be raced against
// episode 33's espdet_pico person detector on the same board and the same 60 test frames.
//
// Serial protocol (USB-Serial/JTAG, /dev/cu.usbmodem1101), read by tools/feed_pd.py and tools/pd_view.py:
//   text  PD ... one line per frame:
//         PD frame=N src=camera|inject view=google|crop arena=internal|psram nn=0|1
//            capture_ms= prep_ms= invoke_ms= person= no_person= conv_ms= dc_ms= pool_ms= fc_ms=
//   bin   "\n@@PGM 96 96 <frame>\n" + 9216 bytes: the exact 96x96 greyscale picture the model saw (preview on)
// Keys from the laptop:
//   'p' preview on/off
//   'v' camera view: google = the sample's own setting (sensor scales to 96x96)
//                    crop   = 320x240, centre 240x240 square, averaged down to 96x96 by Chip
//   'a' tensor arena in internal SRAM <-> PSRAM (the sample prefers PSRAM; Espressif's 54 ms table says internal)
//   'i' inject mode on/off: the camera is switched off; the laptop sends 'J' + 4-byte little-endian length +
//       a JPEG, Chip decodes it, makes the same 96x96 picture (centre square) and prints the same PD line.
// ESP-NN on/off is a build option (CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN): build/ = on, build_ref/ = off.
#include <cstdio>
#include <cstring>
#include <new>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "img_converters.h"
#include "sdkconfig.h"

#include "model_settings.h"
#include "person_detect_model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

static const char *TAG = "pd_bench";

// per-kernel timers kept by the esp_nn kernel wrappers (they exist with ESP-NN on or off)
extern long long conv_total_time, dc_total_time, pooling_total_time, fc_total_time;

#if CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN
static const int kNN = 1;
#else
static const int kNN = 0;
#endif

// Same arena size the sample uses (100 KB + 60 KB esp-nn scratch)
constexpr int kArena = 100 * 1024 + 60 * 1024;

struct Net {
    uint8_t *arena = nullptr;
    tflite::MicroInterpreter *interp = nullptr;
    const char *where = "";
};
static Net g_net[2];  // 0 = internal SRAM, 1 = PSRAM

static tflite::MicroMutableOpResolver<5> *resolver()
{
    static tflite::MicroMutableOpResolver<5> r;
    static bool done = false;
    if (!done) {
        r.AddAveragePool2D();
        r.AddConv2D();
        r.AddDepthwiseConv2D();
        r.AddReshape();
        r.AddSoftmax();
        done = true;
    }
    return &r;
}

static bool make_net(Net &n, uint32_t caps, const char *where)
{
    n.where = where;
    n.arena = (uint8_t *)heap_caps_malloc(kArena, caps | MALLOC_CAP_8BIT);
    if (!n.arena) {
        printf("ARENA %s alloc failed (%d B)\n", where, kArena);
        return false;
    }
    static const tflite::Model *model = tflite::GetModel(g_person_detect_model_data);
    void *mem = heap_caps_malloc(sizeof(tflite::MicroInterpreter), MALLOC_CAP_INTERNAL);
    n.interp = new (mem) tflite::MicroInterpreter(model, *resolver(), n.arena, kArena);
    if (n.interp->AllocateTensors() != kTfLiteOk) {
        printf("ARENA %s AllocateTensors failed\n", where);
        return false;
    }
    printf("ARENA %s ok used=%u of %d\n", where, (unsigned)n.interp->arena_used_bytes(), kArena);
    return true;
}

// ---------------------------------------------------------------- camera (ESP32-S3-EYE layout, as in ep 33)
static bool g_google_view = true;

static void start_camera()
{
    camera_config_t c = {};
    c.pin_pwdn = -1;
    c.pin_reset = -1;
    c.pin_xclk = 15;
    c.pin_sccb_sda = 4;
    c.pin_sccb_scl = 5;
    c.pin_d7 = 16;
    c.pin_d6 = 17;
    c.pin_d5 = 18;
    c.pin_d4 = 12;
    c.pin_d3 = 10;
    c.pin_d2 = 8;
    c.pin_d1 = 9;
    c.pin_d0 = 11;
    c.pin_vsync = 6;
    c.pin_href = 7;
    c.pin_pclk = 13;
    c.xclk_freq_hz = 20000000;
    c.ledc_timer = LEDC_TIMER_0;
    c.ledc_channel = LEDC_CHANNEL_0;
    c.pixel_format = PIXFORMAT_GRAYSCALE;  // the model is greyscale, like the sample
    c.frame_size = g_google_view ? FRAMESIZE_96X96 : FRAMESIZE_QVGA;
    c.jpeg_quality = 12;
    c.fb_count = 2;
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.grab_mode = CAMERA_GRAB_LATEST;
    esp_err_t e = esp_camera_init(&c);
    if (e != ESP_OK) {
        printf("CAMERA init failed 0x%x\n", e);
        return;
    }
    sensor_t *s = esp_camera_sensor_get();
    printf("CAMERA pid=0x%x view=%s\n", s->id.PID, g_google_view ? "google" : "crop");
    if (s->id.PID == OV3660_PID) {  // episode 03/33 colour fix; harmless in greyscale, kept for parity
        s->set_brightness(s, 1);
        s->set_saturation(s, -2);
    }
}

// Centre square of a w x h greyscale picture, box-averaged down to 96x96, written as int8 (pixel ^ 0x80,
// the sample's own uint8 -> int8 conversion).
static void to_input(const uint8_t *g, int w, int h, int8_t *out, uint8_t *view)
{
    int side = w < h ? w : h, x0 = (w - side) / 2, y0 = (h - side) / 2;
    for (int oy = 0; oy < kNumRows; oy++) {
        int ya = y0 + oy * side / kNumRows, yb = y0 + (oy + 1) * side / kNumRows;
        for (int ox = 0; ox < kNumCols; ox++) {
            int xa = x0 + ox * side / kNumCols, xb = x0 + (ox + 1) * side / kNumCols;
            uint32_t sum = 0, n = 0;
            for (int y = ya; y < yb; y++)
                for (int x = xa; x < xb; x++, n++) sum += g[y * w + x];
            uint8_t v = n ? sum / n : 0;
            view[oy * kNumCols + ox] = v;
            out[oy * kNumCols + ox] = (int8_t)(v ^ 0x80);
        }
    }
}

// ---------------------------------------------------------------- serial helpers (same as ep 33)
static bool read_exact(uint8_t *p, size_t n, int timeout_ms)
{
    while (n) {
        int r = usb_serial_jtag_read_bytes(p, n > 4096 ? 4096 : n, pdMS_TO_TICKS(timeout_ms));
        if (r <= 0) return false;
        p += r;
        n -= r;
    }
    return true;
}

static void write_bin(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    while (n) {
        int w = usb_serial_jtag_write_bytes(b, n > 512 ? 512 : n, pdMS_TO_TICKS(200));
        if (w <= 0) continue;
        b += w;
        n -= w;
    }
}

// ---------------------------------------------------------------- main loop
static void bench_loop(void *)
{
    int arena = 0;  // start on internal SRAM, as Espressif's published table did
    if (!g_net[0].interp) arena = 1;
    bool preview = true, inject = false;
    uint8_t *jbuf = (uint8_t *)heap_caps_malloc(512 * 1024, MALLOC_CAP_SPIRAM);
    uint8_t *rgb = (uint8_t *)heap_caps_malloc(1280 * 960 * 3, MALLOC_CAP_SPIRAM);
    uint8_t *grey = (uint8_t *)heap_caps_malloc(1280 * 960, MALLOC_CAP_SPIRAM);
    static uint8_t view[kMaxImageSize];

    for (uint32_t frame = 0;; frame++) {
        uint8_t key;
        bool got_jpeg = false;
        uint32_t jlen = 0;
        while (!got_jpeg && usb_serial_jtag_read_bytes(&key, 1, inject ? pdMS_TO_TICKS(50) : 0) == 1) {
            if (key == 'J' && inject) {
                if (read_exact((uint8_t *)&jlen, 4, 1000) && jlen > 0 && jlen <= 512 * 1024 &&
                    read_exact(jbuf, jlen, 2000))
                    got_jpeg = true;
                else
                    printf("INJECT error len=%lu\n", (unsigned long)jlen);
                continue;
            }
            if (key == 'p') {
                preview = !preview;
                printf("PREVIEW %s\n", preview ? "on" : "off");
            } else if (key == 'a') {
                int want = 1 - arena;
                if (g_net[want].interp) arena = want;
                printf("ARENA now=%s\n", g_net[arena].where);
            } else if (key == 'v' && !inject) {
                esp_camera_deinit();
                g_google_view = !g_google_view;
                start_camera();
            } else if (key == 'i') {
                inject = !inject;
                if (inject)
                    esp_camera_deinit();  // an idle camera DMA-writes into PSRAM (ep 33 finding)
                else
                    start_camera();
                printf("INJECT %s camera=%s\n", inject ? "on" : "off", inject ? "off" : "on");
            }
        }

        tflite::MicroInterpreter *ip = g_net[arena].interp;
        TfLiteTensor *input = ip->input(0);
        int64_t t0 = esp_timer_get_time(), t1, t2;
        const char *src;
        camera_fb_t *fb = nullptr;

        if (inject) {
            if (!got_jpeg) {
                vTaskDelay(1);
                frame--;
                continue;
            }
            src = "inject";
            int w = 0, h = 0;
            // JPEG header gives the size; fmt2rgb888 decodes into our buffer
            if (!fmt2rgb888(jbuf, jlen, PIXFORMAT_JPEG, rgb)) {
                printf("INJECT error decode\n");
                continue;
            }
            // read width/height from the SOF0 marker
            for (uint32_t k = 2; k + 8 < jlen; k++)
                if (jbuf[k] == 0xFF && (jbuf[k + 1] == 0xC0 || jbuf[k + 1] == 0xC2)) {
                    h = jbuf[k + 5] << 8 | jbuf[k + 6];
                    w = jbuf[k + 7] << 8 | jbuf[k + 8];
                    break;
                }
            if (w <= 0 || h <= 0 || w * h > 1280 * 960) {
                printf("INJECT error size %dx%d\n", w, h);
                continue;
            }
            for (int k = 0; k < w * h; k++) {  // BT.601 luma, what a greyscale sensor gives
                const uint8_t *p = rgb + 3 * k;  // fmt2rgb888 writes B,G,R
                grey[k] = (uint8_t)((29 * p[0] + 150 * p[1] + 77 * p[2]) >> 8);
            }
            t1 = esp_timer_get_time();
            to_input(grey, w, h, input->data.int8, view);
        } else {
            src = "camera";
            fb = esp_camera_fb_get();
            t1 = esp_timer_get_time();
            if (!fb) {
                ESP_LOGW(TAG, "no frame");
                vTaskDelay(pdMS_TO_TICKS(50));
                continue;
            }
            to_input(fb->buf, fb->width, fb->height, input->data.int8, view);
        }
        t2 = esp_timer_get_time();

        conv_total_time = dc_total_time = pooling_total_time = fc_total_time = 0;
        if (ip->Invoke() != kTfLiteOk) printf("INVOKE failed\n");
        int64_t t3 = esp_timer_get_time();

        TfLiteTensor *out = ip->output(0);
        float person = (out->data.int8[kPersonIndex] - out->params.zero_point) * out->params.scale;
        float no_person = (out->data.int8[kNotAPersonIndex] - out->params.zero_point) * out->params.scale;
        printf("PD frame=%lu src=%s view=%s arena=%s nn=%d capture_ms=%.1f prep_ms=%.1f invoke_ms=%.2f "
               "person=%.3f no_person=%.3f conv_ms=%.2f dc_ms=%.2f pool_ms=%.2f fc_ms=%.2f\n",
               (unsigned long)frame, src, inject ? "crop" : (g_google_view ? "google" : "crop"), g_net[arena].where,
               kNN, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t3 - t2) / 1000.0, person, no_person,
               conv_total_time / 1000.0, dc_total_time / 1000.0, pooling_total_time / 1000.0,
               fc_total_time / 1000.0);
        fflush(stdout);
        if (fb) esp_camera_fb_return(fb);

        if (preview && !inject) {
            char hdr[40];
            int n = snprintf(hdr, sizeof(hdr), "\n@@PGM 96 96 %lu\n", (unsigned long)frame);
            write_bin(hdr, n);
            write_bin(view, sizeof(view));
        }
        vTaskDelay(inject ? pdMS_TO_TICKS(10) : 1);
    }
}

extern "C" void app_main(void)
{
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 16 * 1024;
    cfg.tx_buffer_size = 16 * 1024;
    usb_serial_jtag_driver_install(&cfg);
    usb_serial_jtag_vfs_use_driver();
    setvbuf(stdin, nullptr, _IONBF, 0);

    printf("BOOT pd_bench nn=%d model_bytes=%d input=%dx%dx%d\n", kNN, g_person_detect_model_data_len, kNumCols,
           kNumRows, kNumChannels);
    make_net(g_net[0], MALLOC_CAP_INTERNAL, "internal");
    make_net(g_net[1], MALLOC_CAP_SPIRAM, "psram");
    printf("HEAP internal_free=%u psram_free=%u\n", heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    start_camera();
    xTaskCreatePinnedToCore(bench_loop, "bench", 16 * 1024, nullptr, 5, nullptr, 1);
}
