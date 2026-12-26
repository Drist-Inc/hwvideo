#include "tc_internal.h"

#include <atomic>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {

std::atomic<int> g_detected{-1};
std::atomic<int> g_override{TC_SIMD_AUTO};

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#endif
}

static void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#if defined(_MSC_VER)
    int tmp[4];
    __cpuidex(tmp, (int)leaf, (int)subleaf);
    for (int i = 0; i < 4; ++i)
        regs[i] = (uint32_t)tmp[i];
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}
#endif

static tc_simd_level_t detect_impl() {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t r0[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, r0);
    const uint32_t max_leaf = r0[0];

    tc_simd_level_t best = TC_SIMD_SSE2; /* x86_64 baseline guarantees SSE2 */
    if (max_leaf >= 1) {
        uint32_t r1[4] = {0, 0, 0, 0};
        query_cpuid(1, 0, r1);
        const bool osxsave = (r1[2] & (1u << 27)) != 0;
        const bool avx     = (r1[2] & (1u << 28)) != 0;
        if (osxsave && avx && max_leaf >= 7) {
            const uint64_t xcr0 = read_xcr0();
            const bool os_avx    = (xcr0 & 0x6u) == 0x6u;
            const bool os_avx512 = (xcr0 & 0xE6u) == 0xE6u;

            uint32_t r7[4] = {0, 0, 0, 0};
            query_cpuid(7, 0, r7);
            const bool avx2    = (r7[1] & (1u << 5)) != 0;
            const bool avx512f = (r7[1] & (1u << 16)) != 0;
            const bool avx512bw= (r7[1] & (1u << 30)) != 0;
            const bool avx512vl= (r7[1] & (1u << 31)) != 0;

            if (os_avx && avx2) {
                best = TC_SIMD_AVX2;
                if (os_avx512 && avx512f && avx512bw && avx512vl)
                    best = TC_SIMD_AVX512;
            }
        }
    }
    return best;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return TC_SIMD_NEON;
#else
    return TC_SIMD_SCALAR;
#endif
}

static const tc_kernels_t kScalarKernels = {
    tc_tile_diff_scalar,
    tc_diff_row_tiles_scalar,
    tc_bgra_to_ycocgr_scalar,
    tc_ycocgr_to_bgra_scalar,
    tc_row_hash_scalar
};

#if defined(__x86_64__) || defined(_M_X64)
static const tc_kernels_t kSse2Kernels = {
    tc_tile_diff_sse2,
    tc_diff_row_tiles_sse2,
    tc_bgra_to_ycocgr_sse2,
    tc_ycocgr_to_bgra_sse2,
    tc_row_hash_scalar
};

static const tc_kernels_t kAvx2Kernels = {
    tc_tile_diff_avx2,
    tc_diff_row_tiles_avx2,
    tc_bgra_to_ycocgr_avx2,
    tc_ycocgr_to_bgra_avx2,
    tc_row_hash_scalar
};

static const tc_kernels_t kAvx512Kernels = {
    tc_tile_diff_avx512,
    tc_diff_row_tiles_avx512,
    tc_bgra_to_ycocgr_avx512,
    tc_ycocgr_to_bgra_avx512,
    tc_row_hash_scalar
};
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static const tc_kernels_t kNeonKernels = {
    tc_tile_diff_neon,
    tc_diff_row_tiles_neon,
    tc_bgra_to_ycocgr_neon,
    tc_ycocgr_to_bgra_neon,
    tc_row_hash_scalar
};
#endif

} // namespace

extern "C" {

tc_simd_level_t tc_detect_simd(void) {
    int v = g_detected.load(std::memory_order_acquire);
    if (v < 0) {
        const int d = (int)detect_impl();
        g_detected.store(d, std::memory_order_release);
        return (tc_simd_level_t)d;
    }
    return (tc_simd_level_t)v;
}

void tc_set_simd_override(tc_simd_level_t level) {
    g_override.store((int)level, std::memory_order_release);
}

tc_simd_level_t tc_active_simd(void) {
    const int ov = g_override.load(std::memory_order_acquire);
    if (ov != TC_SIMD_AUTO) {
        const int hw = (int)tc_detect_simd();
        /* Never allow selecting an ISA higher than what hardware actually supports */
        if (ov == TC_SIMD_SCALAR)
            return TC_SIMD_SCALAR;
#if defined(__x86_64__) || defined(_M_X64)
        if (ov == TC_SIMD_SSE2 && hw >= TC_SIMD_SSE2)
            return TC_SIMD_SSE2;
        if (ov == TC_SIMD_AVX2 && hw >= TC_SIMD_AVX2)
            return TC_SIMD_AVX2;
        if (ov == TC_SIMD_AVX512 && hw >= TC_SIMD_AVX512)
            return TC_SIMD_AVX512;
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (ov == TC_SIMD_NEON)
            return TC_SIMD_NEON;
#endif
        return (tc_simd_level_t)hw;
    }
    return tc_detect_simd();
}

const char* tc_simd_name(tc_simd_level_t level) {
    switch (level) {
        case TC_SIMD_SCALAR: return "scalar";
        case TC_SIMD_SSE2:   return "sse2";
        case TC_SIMD_AVX2:   return "avx2";
        case TC_SIMD_AVX512: return "avx512";
        case TC_SIMD_NEON:   return "neon";
        default:             return "auto";
    }
}

const tc_kernels_t* tc_get_kernels(void) {
    switch (tc_active_simd()) {
#if defined(__x86_64__) || defined(_M_X64)
        case TC_SIMD_AVX512: return &kAvx512Kernels;
        case TC_SIMD_AVX2:   return &kAvx2Kernels;
        case TC_SIMD_SSE2:   return &kSse2Kernels;
#elif defined(__aarch64__) || defined(_M_ARM64)
        case TC_SIMD_NEON:   return &kNeonKernels;
#endif
        case TC_SIMD_SCALAR:
        default:             return &kScalarKernels;
    }
}

int tc_kernel_tile_diff(const uint8_t* a, uint32_t stride_a,
                        const uint8_t* b, uint32_t stride_b,
                        uint32_t w, uint32_t h) {
    return tc_get_kernels()->tile_diff(a, stride_a, b, stride_b, w, h);
}

void tc_kernel_diff_row_tiles(const uint8_t* a, const uint8_t* b,
                              uint32_t width, uint8_t* dirty_row) {
    tc_get_kernels()->diff_row_tiles(a, b, width, dirty_row);
}

void tc_kernel_bgra_to_ycocgr(const uint8_t* bgra, uint32_t stride,
                              uint32_t w, uint32_t h,
                              uint8_t* y_out, int16_t* co_out, int16_t* cg_out,
                              uint8_t* a_out, int* all_opaque_out) {
    tc_get_kernels()->bgra_to_ycocgr(bgra, stride, w, h, y_out, co_out, cg_out, a_out, all_opaque_out);
}

void tc_kernel_ycocgr_to_bgra(const uint8_t* y_in, const int16_t* co_in,
                              const int16_t* cg_in, const uint8_t* a_in,
                              int all_opaque, uint32_t w, uint32_t h,
                              uint8_t* bgra_out, uint32_t stride) {
    tc_get_kernels()->ycocgr_to_bgra(y_in, co_in, cg_in, a_in, all_opaque, w, h, bgra_out, stride);
}

uint64_t tc_kernel_row_hash(const uint8_t* row, uint32_t nbytes) {
    return tc_get_kernels()->row_hash(row, nbytes);
}

} /* extern "C" */
