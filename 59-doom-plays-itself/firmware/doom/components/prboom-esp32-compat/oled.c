// The display: 1.3" SH1106 OLED, 128x64, I2C (SDA 8, SCL 9). Based on Viteckpl/Doomek's SPI version; the picture maths is theirs.
// Box average, automatic exposure, sharpening, then Atkinson or Bayer dithering, all in integers (4096 = white).
// Core 0 shrinks the frame (so one 320x170 buffer is enough), core 1 does the rest. USB commands: a = Atkinson, b = Bayer,
// c = near-black cut on/off, d = mute, f = recording, z = dump the screen.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "driver/i2c_master.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_attr.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_system.h"
#include "oled.h"
#include "picture.h"
#include "standin.h"

#define PIN_SDA 8
#define PIN_SCL 9
#define I2C_HZ 400000      // the SH1106 is rated for 400 kHz: about 25 ms for a whole picture
#define COLUMN0 2          // the SH1106 has 132 columns, 128 are visible
#define W 128

extern int gametic;

volatile int oled_pick;
static i2c_master_dev_handle_t screen_dev;
static int screen_errors;
static SemaphoreHandle_t frame_ready, picture_free;
static int dump;
static volatile int shrink_us;
static volatile int work_us, work_max, work_n;    // core 0: game step + drawing, from handing in one picture to being ready with the next

// First byte: 0x00 = commands follow, 0x40 = picture follows.
static void oled_send(int control, const uint8_t *data, int count)
{
    uint8_t buf[W + 1];
    buf[0] = control;
    memcpy(buf + 1, data, count);
    if (i2c_master_transmit(screen_dev, buf, count + 1, 100) != ESP_OK) screen_errors++;
}

char oled_label[40];

// The label goes on a copy, so picture_pages stays exactly what a player sees.
static void draw_label(uint8_t *row)
{
    static const uint16_t letters[36] = {31599, 11415, 29671, 29647, 23497, 31183, 31215, 29266, 31727, 31695, 31725, 27566, 31015, 27502, 31143, 31140, 31087, 23533, 29847, 4719, 23469, 18727, 24557, 27501, 31599, 31716, 31609, 31661, 31183, 29842, 23407, 23402, 23549, 23213, 23186, 29351};   // 0-9, A-Z: 3x5 dots
    int x = 1;
    memset(row, 0, W);
    for (const char *p = oled_label; *p && x < W - 3; p++) {
        int c = *p >= 'a' ? *p - 32 : *p, k = c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'Z' ? c - 'A' + 10 : -1;
        if (c == '.') {
            row[x] = 1 << 5, x += 2;
            continue;
        }
        for (int i = 0; i < 3 && k >= 0; i++)
            for (int j = 0; j < 5; j++)
                if (letters[k] >> (14 - 3 * j - i) & 1) row[x + i] |= 2 << j;
        x += k >= 0 ? 4 : 2;
    }
}

static void to_display(void)
{
    uint8_t top[W];
    if (oled_label[0]) draw_label(top);
    for (int s = 0; s < 8; s++) {
        const uint8_t r[3] = {0xB0 | s, COLUMN0 & 15, 0x10 | COLUMN0 >> 4};
        oled_send(0x00, r, 3);
        oled_send(0x40, !s && oled_label[0] ? top : picture_pages[s], W);
    }
}

// --- recording: every tic goes out over USB as "#F tic time_ms note_no notes picture checksum" (notes in hex, picture in base64) ---
static int recording;
static unsigned record_note;
int buzzer_tape(unsigned *since, uint8_t *w, int max);

static void record_frame(void)
{
    static const char Z[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    static int last_tic = -1;
    static char w[1600];
    uint8_t notes[64];
    if (gametic == last_tic) return;
    last_tic = gametic;
    unsigned since = record_note;
    int count = buzzer_tape(&record_note, notes, 32), n;
    if (record_note - count != since) since = record_note - count;
    n = sprintf(w, "#F %d %u %u ", last_tic, (unsigned)(esp_timer_get_time() / 1000), since);
    for (int i = 0; i < 2 * count; i++) n += sprintf(w + n, "%02x", notes[i]);
    w[n++] = ' ';
    const uint8_t *p = picture_pages[0];
    for (int i = 0; i < 1023; i += 3) {
        int v = p[i] << 16 | p[i + 1] << 8 | p[i + 2];
        w[n++] = Z[v >> 18], w[n++] = Z[v >> 12 & 63], w[n++] = Z[v >> 6 & 63], w[n++] = Z[v & 63];
    }
    w[n++] = Z[p[1023] >> 2], w[n++] = Z[(p[1023] & 3) << 4], w[n++] = '=', w[n++] = '=';
    unsigned checksum = 0;
    for (int i = 0; i < n; i++) checksum = checksum * 31 + (uint8_t)w[i];
    n += sprintf(w + n, " %08x\n", checksum);
    fwrite(w, 1, n, stdout);
    fflush(stdout);
}

static void commands(void)
{
    uint8_t key = 0;
    int c = usb_serial_jtag_read_bytes(&key, 1, 0) == 1 ? key : -1;
    static int typing = -1;                    // "p2078" and Enter: player 2, round 78; "p12078": the same in room 1
    if (c == 'p') typing = 0;
    else if (typing >= 0 && c >= '0' && c <= '9') typing = typing * 10 + c - '0';
    else if (typing >= 0 && c >= 0) oled_pick = typing, typing = -1;
    if (typing >= 0) c = -1;
    if (c == 'a' || c == 'b') {
        picture_bayer = c == 'b';
        printf("DOOM picture: %s\n", picture_bayer ? "Bayer" : "Atkinson");
    }
    if (c == 'c') {
        picture_cut_dark = !picture_cut_dark;
        printf("DOOM cut dark: %d\n", picture_cut_dark);
    }
    if (c == 'd') {
        extern int buzzer_muted;
        buzzer_muted = !buzzer_muted;
        printf("DOOM buzzer: %s\n", buzzer_muted ? "muted" : "on");
    }
    if (c == 'f') {
        recording = !recording;
        printf("DOOM recording: %d\n", recording);
    }
    if (c >= '0' && c < '0' + STANDIN_MODES) standin_mode = c - '0';
    if (c == 'r') esp_restart();
    if (c == 'z') dump = 1;
    if (dump) {
        dump = 0;
        printf("DOOM dump\n");
        for (int s = 0; s < 8; s++) {
            for (int i = 0; i < W; i++) printf("%02x", picture_pages[s][i]);
            printf("\n");
        }
    }
}

static int frames_all;

static void display_task(void *arg)
{
    int frames = 0, tic0 = 0;
    int64_t t0 = esp_timer_get_time(), calc_us = 0, send_us = 0;
    for (;;) {
        if (xSemaphoreTake(frame_ready, pdMS_TO_TICKS(200)) == pdTRUE) {
            int64_t a = esp_timer_get_time();
            picture_finish(&picture_oled);
            xSemaphoreGive(picture_free);      // `picture` may now be overwritten by the next frame
            int64_t b = esp_timer_get_time();
            to_display();
            calc_us += b - a;
            send_us += esp_timer_get_time() - b;
            if (recording) record_frame();
            frames++, frames_all++;
        }
        int64_t t = esp_timer_get_time() - t0;
        if (t >= 5000000) {
            printf("DOOM %d.%d fps, tics %d.%d/s, shrink %d us, picture %d us, screen %d us (errors %d), free: internal %u KB (largest %u), PSRAM %u KB\n",
                   (int)(frames * 1000000LL / t), (int)(frames * 10000000LL / t % 10),
                   (int)((gametic - tic0) * 1000000LL / t), (int)((gametic - tic0) * 10000000LL / t % 10),
                   shrink_us, frames ? (int)(calc_us / frames) : 0, frames ? (int)(send_us / frames) : 0, screen_errors,
                   (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) >> 10),
                   (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) >> 10),
                   (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) >> 10));
            t0 += t;
            frames = 0;
            calc_us = send_us = 0;
            tic0 = gametic;
        }
        // risk check: one line for every 35 tics, so runs can be compared at the same moment of the demo
        static int block = -1, n0, u0, w0, wn0, f0, dirty;
        static int64_t b0;
        if (gametic / 35 != block) {
            int64_t now = esp_timer_get_time();
            int runs = standin_runs - n0, wn = work_n - wn0;
            if (block >= 0 && !recording)
                printf("BLOCK %d mode %d ms %d frames %d work %d max %d runs %d each %d%s\n", block, standin_running, (int)((now - b0) / 1000),
                       frames_all - f0, wn ? (work_us - w0) / wn : 0, work_max, runs, runs ? (int)(standin_us - u0) / runs : 0, dirty ? " mixed" : "");
            block = gametic / 35, b0 = now, n0 = standin_runs, u0 = standin_us, w0 = work_us, wn0 = work_n, f0 = frames_all;
            work_max = 0, dirty = standin_running != standin_mode;
        }
        if (standin_running != standin_mode) dirty = 1;
        commands();
    }
}

byte *oled_submit(byte *screen, int swap)
{
    static int64_t handed_in;
    if (handed_in) {
        int w = esp_timer_get_time() - handed_in;
        work_us += w, work_n++;
        if (w > work_max) work_max = w;
    }
    ESP_ERROR_CHECK(xSemaphoreTake(picture_free, pdMS_TO_TICKS(2000)) == pdTRUE ? ESP_OK : ESP_ERR_TIMEOUT);
    int64_t t = esp_timer_get_time();
    picture_shrink(&picture_oled, screen);
    shrink_us = esp_timer_get_time() - t;
    xSemaphoreGive(frame_ready);
    handed_in = esp_timer_get_time();
    return screen;      // the buffer stays the same, there is no swap
}

void oled_init(void)
{
    usb_serial_jtag_driver_config_t u = {.tx_buffer_size = 8192, .rx_buffer_size = 256};
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&u));
    usb_serial_jtag_vfs_use_driver();
    i2c_master_bus_config_t b = {.i2c_port = I2C_NUM_0, .sda_io_num = PIN_SDA, .scl_io_num = PIN_SCL,
                                 .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
                                 .flags.enable_internal_pullup = true};
    i2c_master_bus_handle_t bus;
    ESP_ERROR_CHECK(i2c_new_master_bus(&b, &bus));
    vTaskDelay(pdMS_TO_TICKS(100));
    int address = i2c_master_probe(bus, 0x3C, 100) == ESP_OK ? 0x3C : 0x3D;
    i2c_device_config_t d = {.dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = address, .scl_speed_hz = I2C_HZ};
    ESP_ERROR_CHECK(i2c_master_bus_add_device(bus, &d, &screen_dev));
    printf("DOOM screen at 0x%02X, %d kHz\n", address, I2C_HZ / 1000);
    static const uint8_t R[] = {0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0xAD, 0x8B, 0xA1, 0xC8, 0xDA, 0x12,
                                0x81, 0x80, 0xD9, 0x22, 0xDB, 0x35, 0xA4, 0xA6};
    oled_send(0x00, R, sizeof R);
    to_display();
    oled_send(0x00, (const uint8_t[]){0xAF}, 1);

    frame_ready = xSemaphoreCreateBinary();
    picture_free = xSemaphoreCreateBinary();
    assert(frame_ready && picture_free);
    xSemaphoreGive(picture_free);
    xTaskCreatePinnedToCore(display_task, "oled", 6000, NULL, 6, NULL, 1);
}
