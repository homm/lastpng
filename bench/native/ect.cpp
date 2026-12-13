#include "main.h"
#include <chrono>
#include <cstring>

static thread_local int input_error;

bool ect_recoverable(const char* message) {
    if (std::strcmp(message, "IDAT: invalid distance too far back") == 0 ||
        std::strcmp(message, "IDAT: incorrect data check") == 0) {
        input_error = -3;
    } else if (std::strcmp(message, "hIST: out of place") == 0) {
        input_error = -4;
    } else {
        return false;
    }
    return true;
}

extern "C" __attribute__((visibility("default"))) const char* encoder_version(const char*) {
    return "0.9.6 git " ECT_COMMIT;
}

// Follow OptimizePNG for -strip, forcing only the first encode of the private copy.
extern "C" __attribute__((visibility("default"))) long long encode_ect(const char* preset, const char* path) try {
    unsigned mode = std::atoi(preset);
    input_error = -1;
    auto start = std::chrono::steady_clock::now();
    if (mode == 9 && Zopflipng(true, path, false, 3, 0, 0, 1) < 0) return -1;
    int filter = Optipng(mode, path, false, mode > 1);
    if (filter < 0) return input_error;
    if (mode == 1) {
        if (Optipng(0, path, false, 0) < 0) return -1;
    } else if (Zopflipng(true, path, false, mode, filter, 0, 1) < 0) {
        return -1;
    }
    auto dt = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
} catch (const std::exception&) {
    return -1;
}
