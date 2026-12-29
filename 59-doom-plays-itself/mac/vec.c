// Many games in one program: every game is its own copy of libdoom.dylib, so their globals don't mix. Steps run on all cores.
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { uint8_t *dots, *grey; int8_t *teach; int32_t *facts; float *reward; uint8_t *done; int32_t *final; int grey_wanted, teach_wanted; float alive, kill, hit, hurt; } seat_t;
#define MOST 256
static void (*step[MOST])(const int8_t *), (*sit[MOST])(const seat_t *), (*reseed[MOST])(int, int);
static int n;

static seat_t place(const seat_t *all, int i)
{
    seat_t s = *all;
    s.dots += 1024 * i, s.grey += 8192 * i, s.teach += 4 * i, s.facts += 38 * i, s.reward += i, s.done += i, s.final += 4 * i;
    return s;
}

int vec_open(int count, const char *folder, const char *wad1, const char *wad2, const seat_t *all, int first_seed, const float *insider)
{
    __block int bad = 0;
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        char path[1024];
        snprintf(path, sizeof path, "%s/doom%d.dylib", folder, (int)i);
        void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "%s\n", dlerror());
            bad = 1;
            return;
        }
        void (*open)(const char *, const char *, const seat_t *, int, int, const float *) = dlsym(h, "env_open");
        step[i] = dlsym(h, "env_step"), sit[i] = dlsym(h, "env_seat"), reseed[i] = dlsym(h, "env_reseed");
        seat_t s = place(all, i);
        open(wad1, wad2, &s, first_seed + (int)i, count, insider);
    });
    return n = bad ? -1 : count;
}
void vec_step(const int8_t *act) { dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { step[i](act + 4 * i); }); }
void vec_seat(const seat_t *all) { for (int i = 0; i < n; i++) { seat_t s = place(all, i); sit[i](&s); } }
void vec_reseed(int first) { dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { reseed[i](first + (int)i, n); }); }
