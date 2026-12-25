#pragma once

// One step of a wait that may last from microseconds to milliseconds (a poll for the next graph or phase, not a
// barrier). Where the CPU has WAITPKG (Intel since Alder Lake) the core sleeps lightly for about half a microsecond:
// waiting threads then leave their power to the threads and the GPU that work. Elsewhere it is one pause.
// Returns how many pauses the step took the time of, for loops that count them.

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__) || defined(_MSC_VER))
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>

#define GGML_IDLE_WAIT_TSC 1500
#define GGML_IDLE_WAIT_PAUSES 12

static inline int ggml_cpu_has_waitpkg(void) {
    static volatile int known = 0; // 1: no, 2: yes
    int k = known;
    if (!k) {
#if defined(_MSC_VER)
        int r[4] = { 0, 0, 0, 0 };
        __cpuid(r, 0);
        if (r[0] >= 7) { __cpuidex(r, 7, 0); } else { r[2] = 0; }
        k = (r[2] >> 5) & 1 ? 2 : 1;
#else
        unsigned a = 0, b = 0, c = 0, d = 0;
        k = __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1) ? 2 : 1;
#endif
        known = k;
    }
    return k == 2;
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
static inline void ggml_cpu_tpause(void) {
    _tpause(0, __rdtsc() + GGML_IDLE_WAIT_TSC);
}

static inline int ggml_cpu_idle_wait(void) {
    if (ggml_cpu_has_waitpkg()) { ggml_cpu_tpause(); return GGML_IDLE_WAIT_PAUSES; }
    _mm_pause();
    return 1;
}
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
static inline int ggml_cpu_idle_wait(void) { __asm__ volatile("yield" ::: "memory"); return 1; }
#elif defined(__riscv) && (defined(__clang__) || defined(__GNUC__))
static inline int ggml_cpu_idle_wait(void) { __asm__ volatile(".4byte 0x100000F"); return 1; } // pause
#else
static inline int ggml_cpu_idle_wait(void) { return 1; }
#endif
