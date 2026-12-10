#include "optipng.h"
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t monotonic_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int invalid_stream;

static void quiet(const char *fmt, ...) {
    char message[1501];
    va_list args;
    va_start(args, fmt);
    vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);
    if (strstr(message, "invalid distance too far back") ||
        strstr(message, "incorrect data check")) invalid_stream = 1;
}
static void control(int code) { (void)code; }
static void progress(unsigned long current, unsigned long total) { (void)current; (void)total; }
static void panic_handler(const char *msg) { fprintf(stderr, "%s\n", msg); abort(); }

const char *encoder_version(const char *encoder) {
    (void)encoder;
    return BENCH_OPTIPNG_VERSION;
}

long long encode_optipng(const char *preset, const char *source, const char *dest) {
    struct opng_options options = {0};
    struct opng_ui ui = {quiet, control, progress, panic_handler};
    options.optim_level = atoi(preset);
    options.out_name = dest;
    options.fix = options.force = options.clobber = 1;
    options.interlace = 0;
    invalid_stream = 0;
    if (opng_initialize(&options, &ui)) return -1;
    uint64_t start = monotonic_ns();
    int status = opng_optimize(source);
    uint64_t duration = monotonic_ns() - start;
    int finalized = opng_finalize();
    if (invalid_stream) return -3;
    if (finalized || status) return -1;
    return (long long)duration;
}
