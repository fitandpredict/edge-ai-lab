// Doom sound effects on a passive buzzer: plays the original DP* lumps (the 1993 PC speaker versions, 140 notes a second,
// one voice). Replaces i_sound.c of the port. There is no music (-nomusic).
#include "config.h"
#include <stdio.h>
#include <math.h>
#include "doomtype.h"
#include "sounds.h"
#include "s_sound.h"
#include "i_sound.h"
#include "w_wad.h"
#include "driver/ledc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "oled.h"

#define PIN_BUZZER 2

int snd_card = 1, mus_card = 0, snd_samplerate = 11025;
int buzzer_muted;                         // 1 = muted (command d)

static portMUX_TYPE blocked = portMUX_INITIALIZER_UNLOCKED;
static const uint8_t *notes;                 // what is playing now
static int count, at_field, loudness, cur_channel = -1, cur_priority;
static uint16_t note_hz[128];

// --- recording: note and loudness every 1/140 s, oled.c adds them to the frames ---
#define TAPE 256
static uint8_t tape[TAPE][2];
static volatile unsigned tape_n;           // notes recorded since power-up

int buzzer_tape(unsigned *since, uint8_t *w, int max)    // copies new notes starting at *since; returns how many
{
    int n = 0;
    unsigned k = tape_n;
    if (k - *since > TAPE - 8) *since = k;       // too old, already overwritten
    for (; *since != k && n < max; (*since)++, n++) w[2 * n] = tape[*since % TAPE][0], w[2 * n + 1] = tape[*since % TAPE][1];
    return n;
}

static void silence(void)
{
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 0);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
}

static void note_tick(void *a)                   // 140 times a second
{
    static int last_note, last_loud;
    portENTER_CRITICAL(&blocked);
    int n = cur_channel >= 0 ? notes[at_field] & 127 : 0, g = loudness;
    if (cur_channel >= 0 && ++at_field >= count) cur_channel = -1;
    portEXIT_CRITICAL(&blocked);
    tape[tape_n % TAPE][0] = n, tape[tape_n % TAPE][1] = g, tape_n++;
    if (buzzer_muted) n = 0;
    if (n == last_note && (!n || g == last_loud)) return;
    if (!n) silence();
    else {
        if (n != last_note) ledc_set_freq(LEDC_LOW_SPEED_MODE, LEDC_TIMER_0, note_hz[n]);
        ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 8 + 504 * g * g / (127 * 127));     // quieter sound = narrower pulse
        ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
    }
    last_note = n, last_loud = g;
}

void I_InitSound(void)
{
    for (int i = 1; i < 128; i++) note_hz[i] = 175.0f * powf(2, (i - 1) / 24.0f) + 0.5f;
    ledc_timer_config_t t = {.speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = LEDC_TIMER_10_BIT,
                             .timer_num = LEDC_TIMER_0, .freq_hz = 1000, .clk_cfg = LEDC_AUTO_CLK};
    ESP_ERROR_CHECK(ledc_timer_config(&t));
    ledc_channel_config_t c = {.gpio_num = PIN_BUZZER, .speed_mode = LEDC_LOW_SPEED_MODE, .channel = LEDC_CHANNEL_0,
                               .timer_sel = LEDC_TIMER_0, .duty = 0};
    ESP_ERROR_CHECK(ledc_channel_config(&c));
    static esp_timer_handle_t note_timer;
    esp_timer_create_args_t z = {.callback = note_tick, .name = "buzzer", .skip_unhandled_events = true};
    ESP_ERROR_CHECK(esp_timer_create(&z, &note_timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(note_timer, 1000000 / 140));
    printf("DOOM buzzer: DP* sounds on GPIO%d\n", PIN_BUZZER);
}

int I_GetSfxLumpNum(sfxinfo_t *sfx)
{
    char lump_name[9];
    if (sfx->link) sfx = sfx->link;
    snprintf(lump_name, sizeof lump_name, "dp%.6s", sfx->name);
    return W_CheckNumForName(lump_name);
}

int I_StartSound(int id, int k, int vol, int sep, int pitch, int priority)
{
    int l = S_sfx[id].lumpnum;
    if (l < 0 || W_LumpLength(l) < 5) return -1;
    const uint8_t *d = W_CacheLumpNum(l);   // the WAD is mapped from flash, so the address never changes
    int n = d[2] | d[3] << 8, p = S_sfx[id].priority;
    if (d[0] || d[1] || n < 1 || n > W_LumpLength(l) - 4) return -1;
    vol = vol < 0 ? 0 : vol > 127 ? 127 : vol;
    portENTER_CRITICAL(&blocked);
    // one voice: a more important (lower number) or louder sound interrupts; after 1/7 s so does any sound that is not much quieter
    int allowed = cur_channel < 0 || p < cur_priority || (p == cur_priority && vol >= loudness) || (at_field > 20 && vol * 2 >= loudness);
    if (allowed) notes = d + 4, count = n, at_field = 0, loudness = vol, cur_channel = k, cur_priority = p;
    portEXIT_CRITICAL(&blocked);
    return k;
}

void I_UpdateSoundParams(int k, int vol, int sep, int pitch)
{
    portENTER_CRITICAL(&blocked);
    if (k == cur_channel && k >= 0) loudness = vol < 0 ? 0 : vol > 127 ? 127 : vol;
    portEXIT_CRITICAL(&blocked);
}

void I_StopSound(int k)
{
    portENTER_CRITICAL(&blocked);
    if (k == cur_channel) cur_channel = -1;
    portEXIT_CRITICAL(&blocked);
}

int I_SoundIsPlaying(int k) { return k >= 0 && k == cur_channel; }
int I_AnySoundStillPlaying(void) { return cur_channel >= 0; }
void I_ShutdownSound(void) { cur_channel = -1; }
void I_SetChannels(void) {}
void I_InitMusic(void) {}
void I_ShutdownMusic(void) {}
void I_UpdateMusic(void) {}
void I_PlaySong(int h, int w) {}
void I_PauseSong(int h) {}
void I_ResumeSong(int h) {}
void I_StopSong(int h) {}
void I_UnRegisterSong(int h) {}
int I_RegisterSong(const void *d, size_t n) { return 0; }
int I_RegisterMusic(const char *f, musicinfo_t *m) { return 1; }
void I_SetMusicVolume(int v) {}
