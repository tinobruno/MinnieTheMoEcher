#pragma once

// ============================================================================
// Universal Hybrid CPU MoE Expert Compute Engine (AVX2 + F16C + FMA)
// ============================================================================
// Computes L1-VRAM-missed MoE experts (e.g. L2.5 Unpinned RAM and overflow
// L2 Pinned RAM misses) in-place on the CPU in parallel with GPU L1-Hit
// execution and PCIe DMA on copy_stream (True Split-Bus Parallelism).
//
// Supports all GGML & GSQ quantization types used across MinnieTheMoEcher models:
//   - Q2_0 (42), IQ1_M (29), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22),
//     IQ3_XXS (18), IQ3_S (21), IQ4_NL (20), IQ4_XS (23)
//   - Q4_K (12), Q5_K (13), Q6_K (14), Q4_0 (2), Q4_1 (3), Q5_0 (6),
//     Q5_1 (7), Q8_0 (8)
//   - BF16 (30), F16 (1), F32 (0)
// ============================================================================

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#else
// Non-x86 (e.g. Apple Silicon arm64): translate the AVX2 / F16C intrinsics used
// below to NEON via SIMDe (header-only, vendored in third_party/simde).
#define SIMDE_ENABLE_NATIVE_ALIASES
#include "../../third_party/simde/x86/avx2.h"
#include "../../third_party/simde/x86/f16c.h"
#include "../../third_party/simde/x86/fma.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif
#endif
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <memory>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define MOECHER_CPU_NOINLINE __declspec(noinline)
#define MOECHER_AVX512_TARGET
#define MOECHER_AVXVNNI_TARGET
#define MOECHER_ENABLE_AVXVNNI_DISPATCH 0
#else
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#define MOECHER_CPU_NOINLINE __attribute__((noinline))
#if (defined(__x86_64__) || defined(__i386__)) && !defined(__CUDACC__)
#define MOECHER_AVX512_TARGET  __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
#define MOECHER_AVXVNNI_TARGET __attribute__((target("avx2,avxvnni,fma,f16c")))
#define MOECHER_ENABLE_AVXVNNI_DISPATCH 1
#else
#define MOECHER_AVX512_TARGET
#define MOECHER_AVXVNNI_TARGET
#define MOECHER_ENABLE_AVXVNNI_DISPATCH 0
#endif
#endif

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

#if !defined(_MSC_VER) && !defined(__forceinline)
#define __forceinline inline __attribute__((always_inline))
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
#define MOECHER_ENABLE_AVX512_VNNI 1
#else
#define MOECHER_ENABLE_AVX512_VNNI 0
#endif

namespace moecher {
namespace cpu_moe {

// Pull in GGML block structs and host-side lookup tables (iq2xxs_grid, iq2xs_grid,
// iq2s_grid, iq3xxs_grid, iq3s_grid, iq1s_grid, ksigns64, kvalues_iq4nl) in an
// isolated namespace so there are never symbol collisions with CUDA translation units.
namespace ggml_host {
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../cuda/ggml-common.h"
#undef GGML_COMMON_DECL_CPP
#undef GGML_COMMON_IMPL_CPP
#undef GGML_COMMON_DECL
#undef GGML_COMMON_IMPL
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
} // namespace ggml_host

using ggml_host::block_q8_1;
using ggml_host::block_q2_0;
using ggml_host::block_q4_0;
using ggml_host::block_q4_1;
using ggml_host::block_q5_0;
using ggml_host::block_q5_1;
using ggml_host::block_q8_0;
using ggml_host::block_q2_K;
using ggml_host::block_q3_K;
using ggml_host::block_q4_K;
using ggml_host::block_q5_K;
using ggml_host::block_q6_K;
using ggml_host::block_iq1_m;
using ggml_host::block_iq2_xxs;
using ggml_host::block_iq2_xs;
using ggml_host::block_iq2_s;
using ggml_host::block_iq3_xxs;
using ggml_host::block_iq3_s;
using ggml_host::block_iq4_nl;
using ggml_host::block_iq4_xs;
using ggml_host::ksigns64;
using ggml_host::iq2xxs_grid;
using ggml_host::iq2xs_grid;
using ggml_host::iq2s_grid;
using ggml_host::iq3xxs_grid;
using ggml_host::iq3s_grid;
using ggml_host::iq1s_grid;
using ggml_host::kvalues_iq4nl;

// ============================================================================
// Fast Hardware FP16 / BF16 & AVX2 Integer Dot-Product Primitives
// ============================================================================

static __forceinline float cpu_fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fp;
    std::memcpy(&fp, &h, sizeof(fp));
    return (float)fp;
#else
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#endif
}

static __forceinline uint16_t cpu_fp32_to_fp16(float f) {
#if defined(__aarch64__)
    __fp16 fp = (__fp16)f;
    uint16_t h;
    std::memcpy(&h, &fp, sizeof(h));
    return h;
#else
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
#endif
}

static __forceinline float cpu_bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static __forceinline float hsum256_ps_moe(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static __forceinline int hsum_epi32_128(__m128i x) {
    const __m128i s64 = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}

static __forceinline int hsum_epi32_256(__m256i x) {
    return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
}

// 32-element unsigned uint8 (0..127) * signed int8 -> 8 x int32 lanes
static __forceinline __m256i avx2_dot32_vec_u8_s8(__m256i w_u8, __m256i q_s8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_u8, q_s8);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t a0, a1, b0, b1;
    std::memcpy(&a0, (const char*)&w_u8 +  0, 16);
    std::memcpy(&a1, (const char*)&w_u8 + 16, 16);
    std::memcpy(&b0, (const char*)&q_s8 +  0, 16);
    std::memcpy(&b1, (const char*)&q_s8 + 16, 16);
    int32x4_t r0 = vdotq_s32(vdupq_n_s32(0), a0, b0);
    int32x4_t r1 = vdotq_s32(vdupq_n_s32(0), a1, b1);
    __m256i out;
    std::memcpy((char*)&out +  0, &r0, 16);
    std::memcpy((char*)&out + 16, &r1, 16);
    return out;
#else
    const __m256i prod16 = _mm256_maddubs_epi16(w_u8, q_s8);
    return _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
}

// 32-element signed int8 * signed int8 -> 8 x int32 lanes
static __forceinline __m256i avx2_dot32_vec_s8_s8(__m256i a_s8, __m256i b_s8) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t a0, a1, b0, b1;
    std::memcpy(&a0, (const char*)&a_s8 +  0, 16);
    std::memcpy(&a1, (const char*)&a_s8 + 16, 16);
    std::memcpy(&b0, (const char*)&b_s8 +  0, 16);
    std::memcpy(&b1, (const char*)&b_s8 + 16, 16);
    int32x4_t r0 = vdotq_s32(vdupq_n_s32(0), a0, b0);
    int32x4_t r1 = vdotq_s32(vdupq_n_s32(0), a1, b1);
    __m256i out;
    std::memcpy((char*)&out +  0, &r0, 16);
    std::memcpy((char*)&out + 16, &r1, 16);
    return out;
#else
    const __m256i abs_a    = _mm256_abs_epi8(a_s8);
    const __m256i signed_b = _mm256_sign_epi8(b_s8, a_s8);
    return avx2_dot32_vec_u8_s8(abs_a, signed_b);
#endif
}

// 32-element unsigned uint8 * signed int8 -> int32 dot product
static __forceinline int avx2_dot32_u8_s8(__m256i w_u8, __m256i q_s8) {
    return hsum_epi32_256(avx2_dot32_vec_u8_s8(w_u8, q_s8));
}

// Dual 16-element unsigned uint8 * signed int8 -> (sumi0, sumi1) dot product
static __forceinline void avx2_dot16x2_u8_s8(__m256i w_u8, __m256i q_s8, int* sumi0, int* sumi1) {
    const __m256i prod32 = avx2_dot32_vec_u8_s8(w_u8, q_s8);
    *sumi0 = hsum_epi32_128(_mm256_castsi256_si128(prod32));
    *sumi1 = hsum_epi32_128(_mm256_extracti128_si256(prod32, 1));
}

// 32-element signed int8 * signed int8 -> int32 dot product (for a, b in [-127, +127])
static __forceinline int avx2_dot32_s8_s8(__m256i a_s8, __m256i b_s8) {
    return hsum_epi32_256(avx2_dot32_vec_s8_s8(a_s8, b_s8));
}

// Dual 16-element signed int8 * signed int8 -> (sumi0, sumi1) dot product
static __forceinline void avx2_dot16x2_s8_s8(__m256i a_s8, __m256i b_s8, int* sumi0, int* sumi1) {
    const __m256i prod32 = avx2_dot32_vec_s8_s8(a_s8, b_s8);
    *sumi0 = hsum_epi32_128(_mm256_castsi256_si128(prod32));
    *sumi1 = hsum_epi32_128(_mm256_extracti128_si256(prod32, 1));
}

// Sum of all 32 signed int8 elements in q_s8
static __forceinline int avx2_sum32_s8(__m256i q_s8) {
    return avx2_dot32_u8_s8(_mm256_set1_epi8(1), q_s8);
}

// Unpack 32 sign bits (4 bytes) into 32 signed bytes (+1 if bit==0, -1 if bit==1)
static __forceinline __m256i unpack_signs32_to_pm1(uint32_t s32) {
    const __m256i v = _mm256_set1_epi32((int)s32);
    const __m256i shuf = _mm256_set_epi64x(
        0x0303030303030303ULL,
        0x0202020202020202ULL,
        0x0101010101010101ULL,
        0x0000000000000000ULL);
    const __m256i rep  = _mm256_shuffle_epi8(v, shuf);
    const __m256i mask = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i neg  = _mm256_cmpeq_epi8(_mm256_and_si256(rep, mask), mask);
    return _mm256_or_si256(neg, _mm256_set1_epi8(1));
}

// ============================================================================
// Per-Row AVX2 Quantized Dot-Product Kernels (Matching qwen4_kernels.cu)
// ============================================================================

// TY = 42: Q2_0 (64 weights per block_q2_0)
static __forceinline float row_dot_q2_0_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 64;
    const block_q2_0* bq2 = (const block_q2_0*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        const block_q8_1* bq8 = x + kbx * 2;
        for (int iqs = 0; iqs < 2; ++iqs) {
            const __m256i v  = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(bq2[kbx].qs + iqs * 8)));
            const __m256i v0 = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
            const __m256i v1 = _mm256_or_si256(_mm256_slli_epi32(v, 6), _mm256_slli_epi32(v, 18));
            const __m256i u8 = _mm256_or_si256(
                _mm256_and_si256(v0, _mm256_set1_epi32(0x00030003)),
                _mm256_and_si256(v1, _mm256_set1_epi32(0x03000300)));
            const __m256i w_s8 = _mm256_sub_epi8(u8, _mm256_set1_epi8(1));
            const __m256i q_s8 = _mm256_loadu_si256((const __m256i*)bq8[iqs].qs);
            const int sumi = avx2_dot32_s8_s8(w_s8, q_s8);
            const float d8 = cpu_fp16_to_fp32(bq8[iqs].data.data.d);
            sumf += d2 * d8 * (float)sumi;
        }
    }
    return sumf;
}

// TY = 16: IQ2_XXS (256 weights per block_iq2_xxs)
static __forceinline float row_dot_iq2_xxs_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const uint8_t* aux8 = (const uint8_t*)(bq2[kbx].qs + 4 * b);
            uint32_t aux32;
            std::memcpy(&aux32, bq2[kbx].qs + 4 * b + 2, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2xxs_grid[aux8[3]],
                (long long)iq2xxs_grid[aux8[2]],
                (long long)iq2xxs_grid[aux8[1]],
                (long long)iq2xxs_grid[aux8[0]]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[(aux32 >> 21) & 0x7F],
                    (long long)ksigns64[(aux32 >> 14) & 0x7F],
                    (long long)ksigns64[(aux32 >>  7) & 0x7F],
                    (long long)ksigns64[(aux32 >>  0) & 0x7F]),
                _mm256_set1_epi8(1));
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi = avx2_dot32_u8_s8(grid_u8, _mm256_sign_epi8(q8, signs));
            const int ls = (int)((aux32 >> 27) | 1u);
            sumi = sumi * ls / 8;
            sumf += (d2 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 17: IQ2_XS (256 weights per block_iq2_xs)
static __forceinline float row_dot_iq2_xs_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const uint16_t* q2 = bq2[kbx].qs + 4 * b;
            const int ls0 = bq2[kbx].scales[b] & 0x0F;
            const int ls1 = bq2[kbx].scales[b] >> 4;
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2xs_grid[q2[3] & 0x1FF],
                (long long)iq2xs_grid[q2[2] & 0x1FF],
                (long long)iq2xs_grid[q2[1] & 0x1FF],
                (long long)iq2xs_grid[q2[0] & 0x1FF]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[q2[3] >> 9],
                    (long long)ksigns64[q2[2] >> 9],
                    (long long)ksigns64[q2[1] >> 9],
                    (long long)ksigns64[q2[0] >> 9]),
                _mm256_set1_epi8(1));
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi0 = 0, sumi1 = 0;
            avx2_dot16x2_u8_s8(grid_u8, _mm256_sign_epi8(q8, signs), &sumi0, &sumi1);
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            sumf += (d2 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 22: IQ2_S (256 weights per block_iq2_s)
static __forceinline float row_dot_iq2_s_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq2_s* bq2 = (const block_iq2_s*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const uint8_t* qs = bq2[kbx].qs + 4 * b;
            const int qh = bq2[kbx].qh[b];
            uint32_t signs32;
            std::memcpy(&signs32, bq2[kbx].qs + 32 + 4 * b, sizeof(uint32_t));
            const int ls0 = bq2[kbx].scales[b] & 0x0F;
            const int ls1 = bq2[kbx].scales[b] >> 4;
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2s_grid[qs[3] | ((qh << 2) & 0x300)],
                (long long)iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                (long long)iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                (long long)iq2s_grid[qs[0] | ((qh << 8) & 0x300)]);
            const __m256i signs = unpack_signs32_to_pm1(signs32);
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi0 = 0, sumi1 = 0;
            avx2_dot16x2_u8_s8(grid_u8, _mm256_sign_epi8(q8, signs), &sumi0, &sumi1);
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            sumf += (d2 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 18: IQ3_XXS (256 weights per block_iq3_xxs)
static __forceinline float row_dot_iq3_xxs_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const uint8_t* q3 = bq3[kbx].qs + 8 * b;
            uint32_t aux32;
            std::memcpy(&aux32, bq3[kbx].qs + 64 + 4 * b, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi32(
                (int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
                (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
                (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[(aux32 >> 21) & 0x7F],
                    (long long)ksigns64[(aux32 >> 14) & 0x7F],
                    (long long)ksigns64[(aux32 >>  7) & 0x7F],
                    (long long)ksigns64[(aux32 >>  0) & 0x7F]),
                _mm256_set1_epi8(1));
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi = avx2_dot32_u8_s8(grid_u8, _mm256_sign_epi8(q8, signs));
            const int ls = (int)(aux32 >> 28);
            sumi = (ls * sumi + sumi / 2) / 2;
            sumf += (d3 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 21: IQ3_S (256 weights per block_iq3_s)
static __forceinline float row_dot_iq3_s_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq3_s* bq3 = (const block_iq3_s*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const uint8_t* qs = bq3[kbx].qs + 8 * b;
            const int qh = bq3[kbx].qh[b];
            uint32_t signs32;
            std::memcpy(&signs32, bq3[kbx].signs + 4 * b, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi32(
                (int)iq3s_grid[qs[7] | ((qh << 1) & 0x100)],
                (int)iq3s_grid[qs[6] | ((qh << 2) & 0x100)],
                (int)iq3s_grid[qs[5] | ((qh << 3) & 0x100)],
                (int)iq3s_grid[qs[4] | ((qh << 4) & 0x100)],
                (int)iq3s_grid[qs[3] | ((qh << 5) & 0x100)],
                (int)iq3s_grid[qs[2] | ((qh << 6) & 0x100)],
                (int)iq3s_grid[qs[1] | ((qh << 7) & 0x100)],
                (int)iq3s_grid[qs[0] | ((qh << 8) & 0x100)]);
            const __m256i signs = unpack_signs32_to_pm1(signs32);
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi = avx2_dot32_u8_s8(grid_u8, _mm256_sign_epi8(q8, signs));
            sumi *= 1 + 2 * ((bq3[kbx].scales[b / 2] >> ((b & 1) * 4)) & 0x0F);
            sumf += (d3 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 29: IQ1_M (256 weights per block_iq1_m)
static __forceinline float row_dot_iq1_m_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq1_m* bq1 = (const block_iq1_m*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint16_t* sc = (const uint16_t*)bq1[kbx].scales;
        const uint16_t u16_scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const float d_super = cpu_fp16_to_fp32(u16_scale);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int iqs = 0; iqs < 8; ++iqs) {
            const uint8_t* qs = bq1[kbx].qs + 4 * iqs;
            const uint8_t qh0 = bq1[kbx].qh[2 * iqs + 0];
            const uint8_t qh1 = bq1[kbx].qh[2 * iqs + 1];
            const int qhl0 = (qh0 >> 0) & 0x0F;
            const int qhl1 = (qh0 >> 4) & 0x0F;
            const int qhl2 = (qh1 >> 0) & 0x0F;
            const int qhl3 = (qh1 >> 4) & 0x0F;
            const __m256i g_s8 = _mm256_set_epi64x(
                (long long)iq1s_grid[qs[3] | ((qhl3 & 0x07) << 8)],
                (long long)iq1s_grid[qs[2] | ((qhl2 & 0x07) << 8)],
                (long long)iq1s_grid[qs[1] | ((qhl1 & 0x07) << 8)],
                (long long)iq1s_grid[qs[0] | ((qhl0 & 0x07) << 8)]);
            const __m256i delta_pm1 = _mm256_set_epi64x(
                (qhl3 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl2 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl1 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl0 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL);
            const __m256i w8 = _mm256_add_epi8(_mm256_sign_epi8(_mm256_set1_epi8(8), g_s8), delta_pm1);
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)bq8[iqs].qs);
            int dot0 = 0, dot1 = 0;
            avx2_dot16x2_s8_s8(w8, q8, &dot0, &dot1);
            const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
            const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
            const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
            const float d = d_super * cpu_fp16_to_fp32(bq8[iqs].data.data.d);
            sumf += d * (0.125f * (float)(dot0 * sc0 + dot1 * sc1));
        }
    }
    return sumf;
}

static __forceinline void cpu_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*)scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
    aux[0] = (uint16_t)(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = (uint16_t)(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// TY = 12: Q4_K (256 weights per block_q4_K)
static __forceinline float row_dot_q4_K_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_q4_K* bq4 = (const block_q4_K*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].data.data.d);
        const float m4 = cpu_fp16_to_fp32(bq4[kbx].data.data.dmin);
        const block_q8_1* bq8 = x + kbx * 8;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int bq8_offset = 2 * j;
            uint16_t aux[2];
            cpu_k_scale_min(bq4[kbx].scales, bq8_offset, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* m  = sc + 2;
            const __m256i qs32  = _mm256_loadu_si256((const __m256i*)(bq4[kbx].qs + 32 * j));
            const __m256i w0_u8 = _mm256_and_si256(qs32, _mm256_set1_epi8(0x0F));
            const __m256i w1_u8 = _mm256_and_si256(_mm256_srli_epi16(qs32, 4), _mm256_set1_epi8(0x0F));

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)bq8[bq8_offset + 0].qs);
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)bq8[bq8_offset + 1].qs);
            const float d8_0 = cpu_fp16_to_fp32(bq8[bq8_offset + 0].data.data.d);
            const float s8_0 = cpu_fp16_to_fp32(bq8[bq8_offset + 0].data.data.s);
            const float d8_1 = cpu_fp16_to_fp32(bq8[bq8_offset + 1].data.data.d);
            const float s8_1 = cpu_fp16_to_fp32(bq8[bq8_offset + 1].data.data.s);

            const int dot1_0 = avx2_dot32_u8_s8(w0_u8, q8_0);
            sumf_d += d8_0 * (float)(dot1_0 * sc[0]);
            sumf_m += s8_0 * (float)m[0];

            const int dot1_1 = avx2_dot32_u8_s8(w1_u8, q8_1);
            sumf_d += d8_1 * (float)(dot1_1 * sc[1]);
            sumf_m += s8_1 * (float)m[1];
        }
        sumf += d4 * sumf_d - m4 * sumf_m;
    }
    return sumf;
}

// TY = 13: Q5_K (256 weights per block_q5_K)
static __forceinline float row_dot_q5_K_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_q5_K* bq5 = (const block_q5_K*)row;
    float sumf = 0.0f;
    const __m256i qh_LoadedMask0 = _mm256_set1_epi8(0x01);
    (void)qh_LoadedMask0;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d5 = cpu_fp16_to_fp32(bq5[kbx].data.data.d);
        const float m5 = cpu_fp16_to_fp32(bq5[kbx].data.data.dmin);
        const block_q8_1* bq8 = x + kbx * 8;
        const __m256i qh32 = _mm256_loadu_si256((const __m256i*)bq5[kbx].qh);
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int bq8_offset = 2 * j;
            uint16_t aux[2];
            cpu_k_scale_min(bq5[kbx].scales, bq8_offset, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* m  = sc + 2;
            const __m256i qs32  = _mm256_loadu_si256((const __m256i*)(bq5[kbx].qs + 32 * j));
            const __m256i h0    = _mm256_and_si256(_mm256_slli_epi16(_mm256_srl_epi16(qh32, _mm_cvtsi32_si128(bq8_offset + 0)), 4), _mm256_set1_epi8(0x10));
            const __m256i h1    = _mm256_and_si256(_mm256_slli_epi16(_mm256_srl_epi16(qh32, _mm_cvtsi32_si128(bq8_offset + 1)), 4), _mm256_set1_epi8(0x10));
            const __m256i w0_u8 = _mm256_or_si256(_mm256_and_si256(qs32, _mm256_set1_epi8(0x0F)), h0);
            const __m256i w1_u8 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qs32, 4), _mm256_set1_epi8(0x0F)), h1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)bq8[bq8_offset + 0].qs);
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)bq8[bq8_offset + 1].qs);
            const float d8_0 = cpu_fp16_to_fp32(bq8[bq8_offset + 0].data.data.d);
            const float s8_0 = cpu_fp16_to_fp32(bq8[bq8_offset + 0].data.data.s);
            const float d8_1 = cpu_fp16_to_fp32(bq8[bq8_offset + 1].data.data.d);
            const float s8_1 = cpu_fp16_to_fp32(bq8[bq8_offset + 1].data.data.s);

            sumf_d += d8_0 * (float)(avx2_dot32_u8_s8(w0_u8, q8_0) * sc[0]);
            sumf_m += s8_0 * (float)m[0];
            sumf_d += d8_1 * (float)(avx2_dot32_u8_s8(w1_u8, q8_1) * sc[1]);
            sumf_m += s8_1 * (float)m[1];
        }
        sumf += d5 * sumf_d - m5 * sumf_m;
    }
    return sumf;
}

// TY = 14: Q6_K (256 weights per block_q6_K)
static __forceinline float row_dot_q6_K_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_q6_K* bq6 = (const block_q6_K*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d6 = cpu_fp16_to_fp32(bq6[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        float block_sum = 0.0f;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = bq6[kbx].ql + 64 * half_idx;
            const uint8_t* qh = bq6[kbx].qh + 32 * half_idx;
            const int8_t*  sc = bq6[kbx].scales + 8 * half_idx;
            const block_q8_1* q8_half = bq8 + 4 * half_idx;
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256((const __m256i*)qh);

            const __m256i w0 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(ql0, _mm256_set1_epi8(0x0F)),
                                _mm256_slli_epi16(_mm256_and_si256(qh0, _mm256_set1_epi8(0x03)), 4)),
                _mm256_set1_epi8(32));
            const __m256i w1 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(ql1, _mm256_set1_epi8(0x0F)),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), _mm256_set1_epi8(0x03)), 4)),
                _mm256_set1_epi8(32));
            const __m256i w2 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), _mm256_set1_epi8(0x0F)),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), _mm256_set1_epi8(0x03)), 4)),
                _mm256_set1_epi8(32));
            const __m256i w3 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), _mm256_set1_epi8(0x0F)),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), _mm256_set1_epi8(0x03)), 4)),
                _mm256_set1_epi8(32));

            const __m256i ws[4] = {w0, w1, w2, w3};
            for (int b = 0; b < 4; ++b) {
                int s0 = 0, s1 = 0;
                const __m256i q8 = _mm256_loadu_si256((const __m256i*)q8_half[b].qs);
                avx2_dot16x2_s8_s8(ws[b], q8, &s0, &s1);
                const float d8 = cpu_fp16_to_fp32(q8_half[b].data.data.d);
                block_sum += d8 * (float)(s0 * sc[2 * b + 0] + s1 * sc[2 * b + 1]);
            }
        }
        sumf += d6 * block_sum;
    }
    return sumf;
}

// TY = 20: IQ4_NL (32 weights per block_iq4_nl)
static __forceinline float row_dot_iq4_nl_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const block_iq4_nl* bq4 = (const block_iq4_nl*)row;
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    __m256 accf = _mm256_setzero_ps();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[kbx].qs);
        const __m128i lo   = _mm_shuffle_epi8(lut128, _mm_and_si128(qs16, _mm_set1_epi8(0x0F)));
        const __m128i hi   = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs16, 4), _mm_set1_epi8(0x0F)));
        const __m256i w_s8 = _mm256_set_m128i(hi, lo);
        const __m256i q8   = _mm256_loadu_si256((const __m256i*)x[kbx].qs);
        const __m256i p32  = avx2_dot32_vec_s8_s8(w_s8, q8);
        const float   sc   = cpu_fp16_to_fp32(bq4[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
    }
    return hsum256_ps_moe(accf);
}

// TY = 23: IQ4_XS (256 weights per block_iq4_xs)
static __forceinline float row_dot_iq4_xs_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_iq4_xs* bq4 = (const block_iq4_xs*)row;
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        for (int b = 0; b < 8; ++b) {
            const int iqs = 4 * b;
            const __m128i qs16 = _mm_loadu_si128((const __m128i*)(bq4[kbx].qs + 16 * b));
            const __m128i lo   = _mm_shuffle_epi8(lut128, _mm_and_si128(qs16, _mm_set1_epi8(0x0F)));
            const __m128i hi   = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs16, 4), _mm_set1_epi8(0x0F)));
            const __m256i w_s8 = _mm256_set_m128i(hi, lo);
            const __m256i q8   = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
            int sumi = avx2_dot32_s8_s8(w_s8, q8);
            const int ls = ((bq4[kbx].scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4[kbx].scales_h >> (iqs / 2)) & 0x03) << 4);
            sumi *= ls - 32;
            sumf += (d4 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
        }
    }
    return sumf;
}

// TY = 2: Q4_0 (32 weights per block_q4_0)
static __forceinline float row_dot_q4_0_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const block_q4_0* bq4 = (const block_q4_0*)row;
    __m256 accf = _mm256_setzero_ps();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[kbx].qs);
        const __m128i lo   = _mm_sub_epi8(_mm_and_si128(qs16, _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
        const __m128i hi   = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs16, 4), _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
        const __m256i w_s8 = _mm256_set_m128i(hi, lo);
        const __m256i q8   = _mm256_loadu_si256((const __m256i*)x[kbx].qs);
        const __m256i p32  = avx2_dot32_vec_s8_s8(w_s8, q8);
        const float   sc   = cpu_fp16_to_fp32(bq4[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
    }
    return hsum256_ps_moe(accf);
}

// TY = 8: Q8_0 (32 weights per block_q8_0)
static __forceinline float row_dot_q8_0_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const block_q8_0* bq8 = (const block_q8_0*)row;
    __m256 accf = _mm256_setzero_ps();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const __m256i w_s8 = _mm256_loadu_si256((const __m256i*)bq8[kbx].qs);
        const __m256i q_s8 = _mm256_loadu_si256((const __m256i*)x[kbx].qs);
        const __m256i p32  = avx2_dot32_vec_s8_s8(w_s8, q_s8);
        const float   sc   = cpu_fp16_to_fp32(bq8[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
    }
    return hsum256_ps_moe(accf);
}

// TY = 1: F16 (IEEE 754 FP16 weights)
static __forceinline float row_dot_f16_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const uint16_t* w16 = (const uint16_t*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d8 = cpu_fp16_to_fp32(x[kbx].data.data.d);
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < 4; ++g) {
            const __m128i h8 = _mm_loadu_si128((const __m128i*)(w16 + kbx * 32 + g * 8));
            const __m256  wf = _mm256_cvtph_ps(h8);
            const __m128i q8 = _mm_loadl_epi64((const __m128i*)(x[kbx].qs + g * 8));
            const __m256  qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            acc = _mm256_fmadd_ps(wf, qf, acc);
        }
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        sumf += d8 * _mm_cvtss_f32(s4);
    }
    return sumf;
}

// TY = 30: BF16 (BFloat16 weights)
static __forceinline float row_dot_bf16_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const uint16_t* w16 = (const uint16_t*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d8 = cpu_fp16_to_fp32(x[kbx].data.data.d);
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < 4; ++g) {
            const __m128i bf8 = _mm_loadu_si128((const __m128i*)(w16 + kbx * 32 + g * 8));
            const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16);
            const __m256  wf  = _mm256_castsi256_ps(u32);
            const __m128i q8  = _mm_loadl_epi64((const __m128i*)(x[kbx].qs + g * 8));
            const __m256  qf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            acc = _mm256_fmadd_ps(wf, qf, acc);
        }
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        sumf += d8 * _mm_cvtss_f32(s4);
    }
    return sumf;
}

// TY = 0: F32 (Float32 weights)
static __forceinline float row_dot_f32_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 32;
    const float* wf = (const float*)row;
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d8 = cpu_fp16_to_fp32(x[kbx].data.data.d);
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < 4; ++g) {
            const __m256 w8 = _mm256_loadu_ps(wf + kbx * 32 + g * 8);
            const __m128i q8 = _mm_loadl_epi64((const __m128i*)(x[kbx].qs + g * 8));
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            acc = _mm256_fmadd_ps(w8, qf, acc);
        }
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        sumf += d8 * _mm_cvtss_f32(s4);
    }
    return sumf;
}

// TY = 10: Q2_K (256 weights per block_q2_K)
static __forceinline float row_dot_q2_K_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_q2_K* bq2 = (const block_q2_K*)row;
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones8  = _mm256_set1_epi8(1);
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].data.data.d);
        const float m2 = cpu_fp16_to_fp32(bq2[kbx].data.data.dmin);
        const block_q8_1* bq8 = x + kbx * 8;
        float sumf_d = 0.0f, sumf_m = 0.0f;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            __m256i q_cur = _mm256_loadu_si256((const __m256i*)(bq2[kbx].qs + 32 * half_idx));
            const uint8_t* sc = bq2[kbx].scales + 8 * half_idx;
            for (int l = 0; l < 4; ++l) {
                const block_q8_1& xblk = bq8[half_idx * 4 + l];
                const float d8 = cpu_fp16_to_fp32(xblk.data.data.d);
                const uint8_t sc0 = sc[2 * l + 0];
                const uint8_t sc1 = sc[2 * l + 1];
                const __m256i qv = _mm256_and_si256(q_cur, mask03);
                q_cur = _mm256_srli_epi16(q_cur, 2);
                const __m256i q8 = _mm256_loadu_si256((const __m256i*)xblk.qs);
                int dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
                avx2_dot16x2_u8_s8(qv,    q8, &dot0, &dot1);
                avx2_dot16x2_u8_s8(ones8, q8, &sum0, &sum1);
                sumf_d += d8 * (float)(dot0 * (sc0 & 0x0F) + dot1 * (sc1 & 0x0F));
                sumf_m += d8 * (float)(sum0 * (sc0 >> 4)   + sum1 * (sc1 >> 4));
            }
        }
        sumf += d2 * sumf_d - m2 * sumf_m;
    }
    return sumf;
}

// TY = 11: Q3_K (256 weights per block_q3_K)
static __forceinline float row_dot_q3_K_avx2(const uint8_t* row, const block_q8_1* x, int n_cols) {
    const int nb = n_cols / 256;
    const block_q3_K* bq3 = (const block_q3_K*)row;
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i four8  = _mm256_set1_epi8(4);
    const __m256i zero   = _mm256_setzero_si256();
    float sumf = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        const block_q8_1* bq8 = x + kbx * 8;
        uint32_t aux[4];
        std::memcpy(aux, bq3[kbx].scales, 12);
        uint32_t tmp = aux[2];
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        const __m256i hm32   = _mm256_loadu_si256((const __m256i*)bq3[kbx].hmask);

        float block_sum = 0.0f;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            __m256i q_cur = _mm256_loadu_si256((const __m256i*)(bq3[kbx].qs + 32 * half_idx));
            for (int l = 0; l < 4; ++l) {
                const block_q8_1& xblk = bq8[half_idx * 4 + l];
                const float d8 = cpu_fp16_to_fp32(xblk.data.data.d);
                const int is0 = 8 * half_idx + 2 * l + 0;
                const int is1 = 8 * half_idx + 2 * l + 1;
                const __m256i mbit_v = _mm256_set1_epi8((char)(1u << (4 * half_idx + l)));
                const __m256i lo2    = _mm256_and_si256(q_cur, mask03);
                q_cur = _mm256_srli_epi16(q_cur, 2);
                const __m256i sub4   = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm32, mbit_v), zero), four8);
                const __m256i qv_s8  = _mm256_sub_epi8(lo2, sub4);
                const __m256i q8     = _mm256_loadu_si256((const __m256i*)xblk.qs);
                int dot0 = 0, dot1 = 0;
                avx2_dot16x2_s8_s8(qv_s8, q8, &dot0, &dot1);
                block_sum += d8 * (float)(dot0 * ((int)scales[is0] - 32) + dot1 * ((int)scales[is1] - 32));
            }
        }
        sumf += d3 * block_sum;
    }
    return sumf;
}

// Dispatch any GGML/GSQ type row dot product against block_q8_1 input vector
static __forceinline float cpu_mmvq_row_dot(int32_t ggml_type, const uint8_t* row, const block_q8_1* x, int n_cols) {
    switch (ggml_type) {
        case 42: return row_dot_q2_0_avx2(row, x, n_cols);
        case 29: return row_dot_iq1_m_avx2(row, x, n_cols);
        case 16: return row_dot_iq2_xxs_avx2(row, x, n_cols);
        case 17: return row_dot_iq2_xs_avx2(row, x, n_cols);
        case 22: return row_dot_iq2_s_avx2(row, x, n_cols);
        case 18: return row_dot_iq3_xxs_avx2(row, x, n_cols);
        case 21: return row_dot_iq3_s_avx2(row, x, n_cols);
        case 20: return row_dot_iq4_nl_avx2(row, x, n_cols);
        case 23: return row_dot_iq4_xs_avx2(row, x, n_cols);
        case 10: return row_dot_q2_K_avx2(row, x, n_cols);
        case 11: return row_dot_q3_K_avx2(row, x, n_cols);
        case 12: return row_dot_q4_K_avx2(row, x, n_cols);
        case 13: return row_dot_q5_K_avx2(row, x, n_cols);
        case 14: return row_dot_q6_K_avx2(row, x, n_cols);
        case 2:  return row_dot_q4_0_avx2(row, x, n_cols);
        case 8:  return row_dot_q8_0_avx2(row, x, n_cols);
        case 1:  return row_dot_f16_avx2(row, x, n_cols);
        case 30: return row_dot_bf16_avx2(row, x, n_cols);
        case 0:  return row_dot_f32_avx2(row, x, n_cols);
        default: return 0.0f;
    }
}

// ============================================================================
// Pre-Packed 256-bit Q8_1 Block, View & Arena (for Multi-Token AVX2 & AVX-VNNI)
// Interleaved 96-byte block keeps (q32, bias128, d) in one pointer/prefetch stream
// per token (only 4 GP pointer registers total for N_TOKS=4, zero stack spills!).
// ============================================================================
struct alignas(32) CpuPackedQ8Blk {
    __m256i q32;
    __m256i bias128;
    float   d;
    float   pad[7];
};

using CpuPackedQ8View = const CpuPackedQ8Blk*;

struct CpuPackedQ8Arena {
    std::vector<uint8_t>         raw_storage;
    CpuPackedQ8Blk*              blk_base = nullptr;
    std::vector<CpuPackedQ8View> views;

    void prepare(int M, int n_blocks) {
        const size_t tot    = (size_t)M * (size_t)n_blocks;
        const size_t needed = tot * sizeof(CpuPackedQ8Blk) + 64;
        if (raw_storage.size() < needed) {
            raw_storage.resize(needed);
        }
        const uintptr_t p = (reinterpret_cast<uintptr_t>(raw_storage.data()) + 63u) & ~uintptr_t(63u);
        blk_base = reinterpret_cast<CpuPackedQ8Blk*>(p);
        views.resize((size_t)M);
        for (int m = 0; m < M; ++m) {
            views[m] = blk_base + (size_t)m * (size_t)n_blocks;
        }
    }
};

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

// 1. Multi-token 1x4 / 1x2 / 1x1 AVX2 (and SIMDe) tiled MMVQ suite
#define MMVQ_TILE_SUFFIX  _avx2
#define MMVQ_TILE_TARGET
#define MMVQ_TILE_IS_VNNI 0
#include "cpu_mmvq_tiled.inl"
#undef MMVQ_TILE_IS_VNNI
#undef MMVQ_TILE_TARGET
#undef MMVQ_TILE_SUFFIX

#if MOECHER_ENABLE_AVXVNNI_DISPATCH
// 2. Multi-token 1x4 / 1x2 / 1x1 256-bit AVX-VNNI ({vex} vpdpbusd) tiled MMVQ suite
#define MMVQ_TILE_SUFFIX  _avxvnni
#define MMVQ_TILE_TARGET  MOECHER_AVXVNNI_TARGET
#define MMVQ_TILE_IS_VNNI 1
#include "cpu_mmvq_tiled.inl"
#undef MMVQ_TILE_IS_VNNI
#undef MMVQ_TILE_TARGET
#undef MMVQ_TILE_SUFFIX
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#if MOECHER_ENABLE_AVXVNNI_DISPATCH
// ============================================================================
// Runtime 256-bit AVX-VNNI ({vex} vpdpbusd) Single-Token Dispatch for Portable Binaries
// Accelerates Intel 12th/13th/14th Gen (e.g. i9-13950HX) & Core Ultra CPUs
// even when compiled with -DPORTABLE_RELEASE=ON (-mavx2 -mfma -mf16c).
// ============================================================================
MOECHER_AVXVNNI_TARGET static __forceinline __m256i vnni256_vec_u8_s8(__m256i w_u8, __m256i q_s8) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_u8, q_s8);
}
MOECHER_AVXVNNI_TARGET static __forceinline __m256i vnni256_vec_s8_s8(__m256i a_s8, __m256i b_s8) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(a_s8), _mm256_sign_epi8(b_s8, a_s8));
}
MOECHER_AVXVNNI_TARGET static __forceinline int vnni256_dot32_u8_s8(__m256i w_u8, __m256i q_s8) {
    return hsum_epi32_256(vnni256_vec_u8_s8(w_u8, q_s8));
}
MOECHER_AVXVNNI_TARGET static __forceinline void vnni256_dot16x2_u8_s8(__m256i w_u8, __m256i q_s8, int* s0, int* s1) {
    const __m256i p = vnni256_vec_u8_s8(w_u8, q_s8);
    *s0 = hsum_epi32_128(_mm256_castsi256_si128(p));
    *s1 = hsum_epi32_128(_mm256_extracti128_si256(p, 1));
}
MOECHER_AVXVNNI_TARGET static __forceinline void vnni256_dot16x2_s8_s8(__m256i a_s8, __m256i b_s8, int* s0, int* s1) {
    const __m256i p = vnni256_vec_s8_s8(a_s8, b_s8);
    *s0 = hsum_epi32_128(_mm256_castsi256_si128(p));
    *s1 = hsum_epi32_128(_mm256_extracti128_si256(p, 1));
}

MOECHER_AVXVNNI_TARGET static inline float cpu_mmvq_row_dot_avxvnni(int32_t ggml_type, const uint8_t* row, const block_q8_1* x, int n_cols) {
    switch (ggml_type) {
        case 2: { // Q4_0
            const int nb = n_cols / 32;
            const block_q4_0* bq4 = (const block_q4_0*)row;
            __m256 accf = _mm256_setzero_ps();
            for (int kbx = 0; kbx < nb; ++kbx) {
                const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[kbx].qs);
                const __m128i lo   = _mm_sub_epi8(_mm_and_si128(qs16, _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
                const __m128i hi   = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs16, 4), _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
                const __m256i p32  = vnni256_vec_s8_s8(_mm256_set_m128i(hi, lo), _mm256_loadu_si256((const __m256i*)x[kbx].qs));
                const float   sc   = cpu_fp16_to_fp32(bq4[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
                accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
            }
            return hsum256_ps_moe(accf);
        }
        case 8: { // Q8_0
            const int nb = n_cols / 32;
            const block_q8_0* bq8 = (const block_q8_0*)row;
            __m256 accf = _mm256_setzero_ps();
            for (int kbx = 0; kbx < nb; ++kbx) {
                const __m256i p32 = vnni256_vec_s8_s8(_mm256_loadu_si256((const __m256i*)bq8[kbx].qs),
                                                      _mm256_loadu_si256((const __m256i*)x[kbx].qs));
                const float sc = cpu_fp16_to_fp32(bq8[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
                accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
            }
            return hsum256_ps_moe(accf);
        }
        case 20: { // IQ4_NL
            const int nb = n_cols / 32;
            const block_iq4_nl* bq4 = (const block_iq4_nl*)row;
            const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
            __m256 accf = _mm256_setzero_ps();
            for (int kbx = 0; kbx < nb; ++kbx) {
                const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[kbx].qs);
                const __m128i lo   = _mm_shuffle_epi8(lut128, _mm_and_si128(qs16, _mm_set1_epi8(0x0F)));
                const __m128i hi   = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs16, 4), _mm_set1_epi8(0x0F)));
                const __m256i p32  = vnni256_vec_s8_s8(_mm256_set_m128i(hi, lo), _mm256_loadu_si256((const __m256i*)x[kbx].qs));
                const float   sc   = cpu_fp16_to_fp32(bq4[kbx].d) * cpu_fp16_to_fp32(x[kbx].data.data.d);
                accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), accf);
            }
            return hsum256_ps_moe(accf);
        }
        case 12: { // Q4_K
            const int nb = n_cols / 256;
            const block_q4_K* bq4 = (const block_q4_K*)row;
            float sumf = 0.0f;
            for (int kbx = 0; kbx < nb; ++kbx) {
                const float d4 = cpu_fp16_to_fp32(bq4[kbx].data.data.d);
                const float m4 = cpu_fp16_to_fp32(bq4[kbx].data.data.dmin);
                const block_q8_1* bq8 = x + kbx * 8;
                float sumf_d = 0.0f, sumf_m = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int bo = 2 * j;
                    uint16_t aux[2];
                    cpu_k_scale_min(bq4[kbx].scales, bo, aux);
                    const uint8_t* sc = (const uint8_t*)aux;
                    const uint8_t* mn = sc + 2;
                    const __m256i qs32 = _mm256_loadu_si256((const __m256i*)(bq4[kbx].qs + 32 * j));
                    const __m256i w0 = _mm256_and_si256(qs32, _mm256_set1_epi8(0x0F));
                    const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qs32, 4), _mm256_set1_epi8(0x0F));
                    sumf_d += cpu_fp16_to_fp32(bq8[bo + 0].data.data.d) * (float)(vnni256_dot32_u8_s8(w0, _mm256_loadu_si256((const __m256i*)bq8[bo + 0].qs)) * sc[0]);
                    sumf_m += cpu_fp16_to_fp32(bq8[bo + 0].data.data.s) * (float)mn[0];
                    sumf_d += cpu_fp16_to_fp32(bq8[bo + 1].data.data.d) * (float)(vnni256_dot32_u8_s8(w1, _mm256_loadu_si256((const __m256i*)bq8[bo + 1].qs)) * sc[1]);
                    sumf_m += cpu_fp16_to_fp32(bq8[bo + 1].data.data.s) * (float)mn[1];
                }
                sumf += d4 * sumf_d - m4 * sumf_m;
            }
            return sumf;
        }
        case 14: { // Q6_K
            const int nb = n_cols / 256;
            const block_q6_K* bq6 = (const block_q6_K*)row;
            float sumf = 0.0f;
            for (int kbx = 0; kbx < nb; ++kbx) {
                const float d6 = cpu_fp16_to_fp32(bq6[kbx].d);
                const block_q8_1* bq8 = x + kbx * 8;
                float block_sum = 0.0f;
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint8_t* ql = bq6[kbx].ql + 64 * half_idx;
                    const uint8_t* qh = bq6[kbx].qh + 32 * half_idx;
                    const int8_t*  sc = bq6[kbx].scales + 8 * half_idx;
                    const block_q8_1* q8_half = bq8 + 4 * half_idx;
                    const __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
                    const __m256i qh0 = _mm256_loadu_si256((const __m256i*)qh);
                    const __m256i ws[4] = {
                        _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, _mm256_set1_epi8(0x0F)), _mm256_slli_epi16(_mm256_and_si256(qh0, _mm256_set1_epi8(0x03)), 4)), _mm256_set1_epi8(32)),
                        _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, _mm256_set1_epi8(0x0F)), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), _mm256_set1_epi8(0x03)), 4)), _mm256_set1_epi8(32)),
                        _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), _mm256_set1_epi8(0x0F)), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), _mm256_set1_epi8(0x03)), 4)), _mm256_set1_epi8(32)),
                        _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), _mm256_set1_epi8(0x0F)), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), _mm256_set1_epi8(0x03)), 4)), _mm256_set1_epi8(32))
                    };
                    for (int b = 0; b < 4; ++b) {
                        int s0 = 0, s1 = 0;
                        vnni256_dot16x2_s8_s8(ws[b], _mm256_loadu_si256((const __m256i*)q8_half[b].qs), &s0, &s1);
                        block_sum += cpu_fp16_to_fp32(q8_half[b].data.data.d) * (float)(s0 * sc[2 * b + 0] + s1 * sc[2 * b + 1]);
                    }
                }
                sumf += d6 * block_sum;
            }
            return sumf;
        }
        case 17: { // IQ2_XS
            const int nb = n_cols / 256;
            const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
            float sumf = 0.0f;
            for (int kbx = 0; kbx < nb; ++kbx) {
                const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
                const block_q8_1* bq8 = x + kbx * 8;
                for (int b = 0; b < 8; ++b) {
                    const uint16_t* q2 = bq2[kbx].qs + 4 * b;
                    const int ls0 = bq2[kbx].scales[b] & 0x0F;
                    const int ls1 = bq2[kbx].scales[b] >> 4;
                    const __m256i grid_u8 = _mm256_set_epi64x((long long)iq2xs_grid[q2[3] & 0x1FF], (long long)iq2xs_grid[q2[2] & 0x1FF],
                                                              (long long)iq2xs_grid[q2[1] & 0x1FF], (long long)iq2xs_grid[q2[0] & 0x1FF]);
                    const __m256i signs = _mm256_or_si256(_mm256_set_epi64x((long long)ksigns64[q2[3] >> 9], (long long)ksigns64[q2[2] >> 9],
                                                                            (long long)ksigns64[q2[1] >> 9], (long long)ksigns64[q2[0] >> 9]), _mm256_set1_epi8(1));
                    int s0 = 0, s1 = 0;
                    vnni256_dot16x2_u8_s8(grid_u8, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)bq8[b].qs), signs), &s0, &s1);
                    const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
                    sumf += (d2 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
                }
            }
            return sumf;
        }
        case 18: { // IQ3_XXS
            const int nb = n_cols / 256;
            const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
            float sumf = 0.0f;
            for (int kbx = 0; kbx < nb; ++kbx) {
                const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
                const block_q8_1* bq8 = x + kbx * 8;
                for (int b = 0; b < 8; ++b) {
                    const uint8_t* q3 = bq3[kbx].qs + 8 * b;
                    uint32_t aux32;
                    std::memcpy(&aux32, bq3[kbx].qs + 64 + 4 * b, sizeof(uint32_t));
                    const __m256i grid_u8 = _mm256_set_epi32((int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]], (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                                                             (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]], (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                    const __m256i signs = _mm256_or_si256(_mm256_set_epi64x((long long)ksigns64[(aux32 >> 21) & 0x7F], (long long)ksigns64[(aux32 >> 14) & 0x7F],
                                                                            (long long)ksigns64[(aux32 >>  7) & 0x7F], (long long)ksigns64[(aux32 >>  0) & 0x7F]), _mm256_set1_epi8(1));
                    int sumi = vnni256_dot32_u8_s8(grid_u8, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)bq8[b].qs), signs));
                    const int ls = (int)(aux32 >> 28);
                    sumi = (ls * sumi + sumi / 2) / 2;
                    sumf += (d3 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
                }
            }
            return sumf;
        }
        case 16: { // IQ2_XXS
            const int nb = n_cols / 256;
            const block_iq2_xxs* bq2 = (const block_iq2_xxs*)row;
            float sumf = 0.0f;
            for (int kbx = 0; kbx < nb; ++kbx) {
                const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
                const block_q8_1* bq8 = x + kbx * 8;
                for (int b = 0; b < 8; ++b) {
                    const uint8_t* aux8 = (const uint8_t*)(bq2[kbx].qs + 4 * b);
                    uint32_t aux32;
                    std::memcpy(&aux32, bq2[kbx].qs + 4 * b + 2, sizeof(uint32_t));
                    const __m256i grid_u8 = _mm256_set_epi64x((long long)iq2xxs_grid[aux8[3]], (long long)iq2xxs_grid[aux8[2]],
                                                              (long long)iq2xxs_grid[aux8[1]], (long long)iq2xxs_grid[aux8[0]]);
                    const __m256i signs = _mm256_or_si256(_mm256_set_epi64x((long long)ksigns64[(aux32 >> 21) & 0x7F], (long long)ksigns64[(aux32 >> 14) & 0x7F],
                                                                            (long long)ksigns64[(aux32 >>  7) & 0x7F], (long long)ksigns64[(aux32 >>  0) & 0x7F]), _mm256_set1_epi8(1));
                    int sumi = vnni256_dot32_u8_s8(grid_u8, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)bq8[b].qs), signs));
                    sumi = sumi * (int)((aux32 >> 27) | 1u) / 8;
                    sumf += (d2 * cpu_fp16_to_fp32(bq8[b].data.data.d)) * (float)sumi;
                }
            }
            return sumf;
        }
        default:
            return cpu_mmvq_row_dot(ggml_type, row, x, n_cols);
    }
}
#endif // MOECHER_ENABLE_AVXVNNI_DISPATCH

// Fused SwiGLU + Q8_1 quantization for one 32-element block (matching swiglu_and_q8_1_kernel in qwen4_kernels.cu)
static __forceinline void cpu_swiglu_and_q8_1_block32(
    const float* __restrict__ gate32,
    const float* __restrict__ up32,
    block_q8_1* __restrict__ out_blk)
{
    alignas(32) float xi[32];
    __m256 vmax = _mm256_setzero_ps();
    __m256 vsum = _mm256_setzero_ps();
    const __m256 vone    = _mm256_set1_ps(1.0f);
    const __m256 vln2inv = _mm256_set1_ps(1.4426950408889634f);
    const __m256 vln2hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 vln2lo  = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 vc2     = _mm256_set1_ps(0.50000095f);
    const __m256 vc3     = _mm256_set1_ps(0.16666655f);
    const __m256 vc4     = _mm256_set1_ps(0.04166505f);
    const __m256 vc5     = _mm256_set1_ps(0.00833345f);
    const __m256 vclamp_lo = _mm256_set1_ps(-87.3f);
    const __m256 vclamp_hi = _mm256_set1_ps( 87.3f);
    const __m256 vmax_f16  = _mm256_set1_ps( 65504.0f);
    const __m256 vmin_f16  = _mm256_set1_ps(-65504.0f);
    const __m256 vsign_msk = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (int i = 0; i < 32; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate32 + i);
        const __m256 u = _mm256_loadu_ps(up32   + i);
        // Fast minimax exp(-g) accurate to < 2 ULP across [-87.3, +87.3]
        const __m256 x  = _mm256_min_ps(vclamp_hi, _mm256_max_ps(vclamp_lo, _mm256_sub_ps(_mm256_setzero_ps(), g)));
        const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, vln2inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r  = _mm256_fnmadd_ps(kf, vln2lo, _mm256_fnmadd_ps(kf, vln2hi, x));
        __m256 p = _mm256_fmadd_ps(vc5, r, vc4);
        p = _mm256_fmadd_ps(p, r, vc3);
        p = _mm256_fmadd_ps(p, r, vc2);
        p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, vone));
        const __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
        const __m256 exp_neg_g = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
        __m256 h = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(vone, exp_neg_g)), u);
        // Zero NaNs, then clamp to FP16 finite range
        const __m256 finite_msk = _mm256_cmp_ps(h, h, _CMP_ORD_Q);
        h = _mm256_and_ps(h, finite_msk);
        h = _mm256_min_ps(vmax_f16, _mm256_max_ps(vmin_f16, h));
        _mm256_store_ps(xi + i, h);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(h, vsign_msk));
        vsum = _mm256_add_ps(vsum, h);
    }

    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);

    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    const float sum = _mm_cvtss_f32(s4);

    if (amax == 0.0f) {
        std::memset(out_blk->qs, 0, 32);
        out_blk->data.data.d = 0;
        out_blk->data.data.s = 0;
        return;
    }

    const float d = amax * (1.0f / 127.0f);
    const __m256 vinv_d = _mm256_set1_ps(127.0f / amax);
    for (int i = 0; i < 32; i += 16) {
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(xi + i + 0), vinv_d));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(xi + i + 8), vinv_d));
        const __m256i p16 = _mm256_packs_epi32(i0, i1);
        const __m256i p16_ord = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
        const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16_ord), _mm256_extracti128_si256(p16_ord, 1));
        _mm_storeu_si128((__m128i*)(out_blk->qs + i), p8);
    }
    out_blk->data.data.d = cpu_fp32_to_fp16(d);
    out_blk->data.data.s = cpu_fp32_to_fp16(sum);
}

static inline bool detect_cpu_avx_vnni() {
#if defined(_MSC_VER) && defined(_M_X64)
    int info[4] = {0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    if (!(info[2] & (1 << 27)) || !(info[2] & (1 << 12)) || !(info[2] & (1 << 29))) return false;
    if ((_xgetbv(0) & 0x06ULL) != 0x06ULL) return false;
    __cpuidex(info, 7, 0);
    if (info[0] < 1) return false;
    __cpuidex(info, 7, 1);
    return (info[0] & (1 << 4)) != 0;
#elif defined(__x86_64__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, nullptr) || __get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, eax, ebx, ecx, edx);
    if (!(ecx & (1u << 27)) || !(ecx & (1u << 12)) || !(ecx & (1u << 29))) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x06u) != 0x06u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if (eax < 1u) return false;
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
    return (eax & (1u << 4)) != 0;
#else
    return false;
#endif
}

#if MOECHER_ENABLE_AVX512_VNNI
// ============================================================================
// Zen 5 / AVX-512 VNNI (512-bit vpdpbusd) Fast Row-Dot Kernels
// Eliminates all inner-loop horizontal reductions (accumulates 16 FP32 lanes
// across the entire 640 / 2560 row and reduces once at the end).
// ============================================================================

static inline bool detect_cpu_avx512_vnni() {
#if defined(_MSC_VER)
    int info[4] = {0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool fma     = (info[2] & (1 << 12)) != 0;
    const bool f16c    = (info[2] & (1 << 29)) != 0;
    if (!osxsave || !fma || !f16c) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    // Require XMM (bit 1), YMM (bit 2), and AVX-512 opmask/ZMM state (bits 5,6,7 = 0xE0)
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(info, 7, 0);
    const bool avx512f    = (info[1] & (1 << 16)) != 0;
    const bool avx512bw   = (info[1] & (1 << 30)) != 0;
    const bool avx512vl   = (info[1] & (1u << 31)) != 0;
    const bool avx512vnni = (info[2] & (1 << 11)) != 0;
    return avx512f && avx512bw && avx512vl && avx512vnni;
#elif defined(__x86_64__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, nullptr) || __get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, eax, ebx, ecx, edx);
    if (!(ecx & (1u << 27)) || !(ecx & (1u << 12)) || !(ecx & (1u << 29))) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return ((ebx & (1u << 16)) != 0) && ((ebx & (1u << 30)) != 0) &&
           ((ebx & (1u << 31)) != 0) && ((ecx & (1u << 11)) != 0);
#else
    return false;
#endif
}

struct KSignsMaskTable {
    uint8_t m[128];
    KSignsMaskTable() {
        for (int i = 0; i < 128; ++i) {
            const uint64_t s64 = ksigns64[i];
            uint8_t bits = 0;
            for (int b = 0; b < 8; ++b) {
                if ((s64 >> (8 * b)) & 0x80ULL) bits |= (uint8_t)(1u << b);
            }
            m[i] = bits;
        }
    }
};

static inline const uint8_t* get_ksigns_mask8() {
    static const KSignsMaskTable tbl;
    return tbl.m;
}

// Pre-unpacked activation cache for 32-row Stage-1 / Stage-2 tiles (fits in Zen 5 48 KB L1D!)
struct alignas(64) Avx512PackedQ8 {
    __m512i q64[256];      // Pairs of 32-byte block_q8_1::qs -> 64 bytes per __m512i (up to 16384 cols)
    __m512i bias128[256];  // _mm512_dpbusd_epi32(0, 0x80, q64[p])
    __m512i bias1[256];    // _mm512_dpbusd_epi32(0, 0x01, q64[p])
    float   d[512];        // FP32 scale per 32-element block
};

MOECHER_AVX512_TARGET static inline void avx512_pack_q8_vec(
    const block_q8_1* __restrict__ x,
    int n_cols,
    Avx512PackedQ8& out)
{
    const int n_pairs = n_cols / 64;
    const __m512i zero  = _mm512_setzero_si512();
    const __m512i c128  = _mm512_set1_epi8((char)0x80);
    const __m512i c1    = _mm512_set1_epi8(1);
    for (int p = 0; p < n_pairs; ++p) {
        const __m256i q0 = _mm256_loadu_si256((const __m256i*)x[2 * p + 0].qs);
        const __m256i q1 = _mm256_loadu_si256((const __m256i*)x[2 * p + 1].qs);
        const __m512i qp = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        out.q64[p]     = qp;
        out.bias128[p] = _mm512_dpbusd_epi32(zero, c128, qp);
        out.bias1[p]   = _mm512_dpbusd_epi32(zero, c1,   qp);
        out.d[2 * p + 0] = cpu_fp16_to_fp32(x[2 * p + 0].data.data.d);
        out.d[2 * p + 1] = cpu_fp16_to_fp32(x[2 * p + 1].data.data.d);
    }
}

MOECHER_AVX512_TARGET static __forceinline __m512 avx512_scale_quad(const __m512i idx_quad, float s00, float s01, float s10, float s11) {
    const __m128 v4 = _mm_set_ps(s11, s10, s01, s00);
    return _mm512_permutexvar_ps(idx_quad, _mm512_castps128_ps512(v4));
}

MOECHER_AVX512_TARGET static __forceinline __m512 avx512_scale_pair(float s0, float s1) {
    return _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16)0xFF00u, _mm_set_ss(s1));
}

// TY = 20: IQ4_NL (39/48 Down layers!) — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq4_nl_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int n_pairs = n_cols / 64;
    const block_iq4_nl* bq4 = (const block_iq4_nl*)row;
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i*)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int p = 0; p < n_pairs; ++p) {
        const float dw0 = cpu_fp16_to_fp32(bq4[2 * p + 0].d);
        const float dw1 = cpu_fp16_to_fp32(bq4[2 * p + 1].d);
        const __m128i qs0 = _mm_loadu_si128((const __m128i*)bq4[2 * p + 0].qs);
        const __m128i qs1 = _mm_loadu_si128((const __m128i*)bq4[2 * p + 1].qs);
        const __m256i q0_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs0), _mm_srli_epi16(qs0, 4), 1);
        const __m256i q1_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs1), _mm_srli_epi16(qs1, 4), 1);
        const __m512i nib   = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q0_32), q1_32, 1), mask0f);
        const __m512i w_u8  = _mm512_shuffle_epi8(lut512, nib);

        for (int t = 0; t < N_TOKS; ++t) {
            const __m512i dot = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, w_u8, px[t]->q64[p]), px[t]->bias128[p]);
            const __m512  sc  = avx512_scale_pair(dw0 * px[t]->d[2 * p + 0], dw1 * px[t]->d[2 * p + 1]);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sc, acc[t]);
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 42: Q2_0 (9/48 Down layers!) — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_q2_0_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 64;
    const block_q2_0* bq2 = (const block_q2_0*)row;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m03  = _mm512_set1_epi32(0x00030003);
    const __m512i m30  = _mm512_set1_epi32(0x03000300);

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        const __m512i v  = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)bq2[kbx].qs));
        const __m512i v0 = _mm512_or_si512(v, _mm512_slli_epi32(v, 12));
        const __m512i v1 = _mm512_or_si512(_mm512_slli_epi32(v, 6), _mm512_slli_epi32(v, 18));
        const __m512i u8 = _mm512_or_si512(_mm512_and_si512(v0, m03), _mm512_and_si512(v1, m30));

        for (int t = 0; t < N_TOKS; ++t) {
            const __m512i dot = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, u8, px[t]->q64[kbx]), px[t]->bias1[kbx]);
            const __m512  sc  = avx512_scale_pair(d2 * px[t]->d[2 * kbx + 0], d2 * px[t]->d[2 * kbx + 1]);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sc, acc[t]);
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 22: IQ2_S (20/48 Gate/Up layers!) — 64 weights per vpdpbusd + __mmask64 sign negation
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq2_s_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq2_s* bq2 = (const block_iq2_s*)row;
    const __m512i zero     = _mm512_setzero_si512();
    const __m512i idx_quad = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = 0.125f * cpu_fp16_to_fp32(bq2[kbx].d);
        for (int b = 0; b < 8; b += 2) {
            const int p = kbx * 4 + (b >> 1);
            const uint8_t* qs0 = bq2[kbx].qs + 4 * (b + 0);
            const uint8_t* qs1 = bq2[kbx].qs + 4 * (b + 1);
            const int qh0 = bq2[kbx].qh[b + 0];
            const int qh1 = bq2[kbx].qh[b + 1];
            const __m256i g0 = _mm256_set_epi64x(
                (long long)iq2s_grid[qs0[3] | ((qh0 << 2) & 0x300)],
                (long long)iq2s_grid[qs0[2] | ((qh0 << 4) & 0x300)],
                (long long)iq2s_grid[qs0[1] | ((qh0 << 6) & 0x300)],
                (long long)iq2s_grid[qs0[0] | ((qh0 << 8) & 0x300)]);
            const __m256i g1 = _mm256_set_epi64x(
                (long long)iq2s_grid[qs1[3] | ((qh1 << 2) & 0x300)],
                (long long)iq2s_grid[qs1[2] | ((qh1 << 4) & 0x300)],
                (long long)iq2s_grid[qs1[1] | ((qh1 << 6) & 0x300)],
                (long long)iq2s_grid[qs1[0] | ((qh1 << 8) & 0x300)]);
            const __m512i grid512 = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);

            uint64_t signs64;
            std::memcpy(&signs64, bq2[kbx].qs + 32 + 4 * b, sizeof(uint64_t));
            const __mmask64 smask = _cvtu64_mask64(signs64);

            const float sc00 = d2 * (float)(2 * (bq2[kbx].scales[b + 0] & 0x0F) + 1);
            const float sc01 = d2 * (float)(2 * (bq2[kbx].scales[b + 0] >> 4)   + 1);
            const float sc10 = d2 * (float)(2 * (bq2[kbx].scales[b + 1] & 0x0F) + 1);
            const float sc11 = d2 * (float)(2 * (bq2[kbx].scales[b + 1] >> 4)   + 1);

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i qv   = px[t]->q64[p];
                const __m512i qsgn = _mm512_mask_sub_epi8(qv, smask, zero, qv);
                const __m512i dot  = _mm512_dpbusd_epi32(zero, grid512, qsgn);
                const float d8_0 = px[t]->d[2 * p + 0];
                const float d8_1 = px[t]->d[2 * p + 1];
                const __m512 sv  = avx512_scale_quad(idx_quad, sc00 * d8_0, sc01 * d8_0, sc10 * d8_1, sc11 * d8_1);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 18: IQ3_XXS (17/48 Gate/Up layers!) — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq3_xxs_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
    const uint8_t* km8 = get_ksigns_mask8();
    const __m512i zero = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = 0.25f * cpu_fp16_to_fp32(bq3[kbx].d);
        for (int b = 0; b < 8; b += 2) {
            const int p = kbx * 4 + (b >> 1);
            const uint8_t* q3 = bq3[kbx].qs + 8 * b;
            uint32_t aux0, aux1;
            std::memcpy(&aux0, bq3[kbx].qs + 64 + 4 * (b + 0), sizeof(uint32_t));
            std::memcpy(&aux1, bq3[kbx].qs + 64 + 4 * (b + 1), sizeof(uint32_t));

            const __m512i grid512 = _mm512_set_epi32(
                (int)iq3xxs_grid[q3[15]], (int)iq3xxs_grid[q3[14]], (int)iq3xxs_grid[q3[13]], (int)iq3xxs_grid[q3[12]],
                (int)iq3xxs_grid[q3[11]], (int)iq3xxs_grid[q3[10]], (int)iq3xxs_grid[q3[9]],  (int)iq3xxs_grid[q3[8]],
                (int)iq3xxs_grid[q3[7]],  (int)iq3xxs_grid[q3[6]],  (int)iq3xxs_grid[q3[5]],  (int)iq3xxs_grid[q3[4]],
                (int)iq3xxs_grid[q3[3]],  (int)iq3xxs_grid[q3[2]],  (int)iq3xxs_grid[q3[1]],  (int)iq3xxs_grid[q3[0]]);

            const uint64_t s_lo = (uint64_t)km8[(aux0 >>  0) & 0x7F]
                                | ((uint64_t)km8[(aux0 >>  7) & 0x7F] << 8)
                                | ((uint64_t)km8[(aux0 >> 14) & 0x7F] << 16)
                                | ((uint64_t)km8[(aux0 >> 21) & 0x7F] << 24);
            const uint64_t s_hi = (uint64_t)km8[(aux1 >>  0) & 0x7F]
                                | ((uint64_t)km8[(aux1 >>  7) & 0x7F] << 8)
                                | ((uint64_t)km8[(aux1 >> 14) & 0x7F] << 16)
                                | ((uint64_t)km8[(aux1 >> 21) & 0x7F] << 24);
            const __mmask64 smask = _cvtu64_mask64(s_lo | (s_hi << 32));

            const float sc0 = d3 * (float)(2 * (int)(aux0 >> 28) + 1);
            const float sc1 = d3 * (float)(2 * (int)(aux1 >> 28) + 1);

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i qv   = px[t]->q64[p];
                const __m512i qsgn = _mm512_mask_sub_epi8(qv, smask, zero, qv);
                const __m512i dot  = _mm512_dpbusd_epi32(zero, grid512, qsgn);
                const __m512  sv   = avx512_scale_pair(sc0 * px[t]->d[2 * p + 0], sc1 * px[t]->d[2 * p + 1]);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 21: IQ3_S (10/48 Gate/Up layers!) — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq3_s_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq3_s* bq3 = (const block_iq3_s*)row;
    const __m512i zero = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        for (int b = 0; b < 8; b += 2) {
            const int p = kbx * 4 + (b >> 1);
            const uint8_t* qs0 = bq3[kbx].qs + 8 * (b + 0);
            const uint8_t* qs1 = bq3[kbx].qs + 8 * (b + 1);
            const int qh0 = bq3[kbx].qh[b + 0];
            const int qh1 = bq3[kbx].qh[b + 1];
            const __m512i grid512 = _mm512_set_epi32(
                (int)iq3s_grid[qs1[7] | ((qh1 << 1) & 0x100)], (int)iq3s_grid[qs1[6] | ((qh1 << 2) & 0x100)],
                (int)iq3s_grid[qs1[5] | ((qh1 << 3) & 0x100)], (int)iq3s_grid[qs1[4] | ((qh1 << 4) & 0x100)],
                (int)iq3s_grid[qs1[3] | ((qh1 << 5) & 0x100)], (int)iq3s_grid[qs1[2] | ((qh1 << 6) & 0x100)],
                (int)iq3s_grid[qs1[1] | ((qh1 << 7) & 0x100)], (int)iq3s_grid[qs1[0] | ((qh1 << 8) & 0x100)],
                (int)iq3s_grid[qs0[7] | ((qh0 << 1) & 0x100)], (int)iq3s_grid[qs0[6] | ((qh0 << 2) & 0x100)],
                (int)iq3s_grid[qs0[5] | ((qh0 << 3) & 0x100)], (int)iq3s_grid[qs0[4] | ((qh0 << 4) & 0x100)],
                (int)iq3s_grid[qs0[3] | ((qh0 << 5) & 0x100)], (int)iq3s_grid[qs0[2] | ((qh0 << 6) & 0x100)],
                (int)iq3s_grid[qs0[1] | ((qh0 << 7) & 0x100)], (int)iq3s_grid[qs0[0] | ((qh0 << 8) & 0x100)]);

            uint64_t signs64;
            std::memcpy(&signs64, bq3[kbx].signs + 4 * b, sizeof(uint64_t));
            const __mmask64 smask = _cvtu64_mask64(signs64);

            const uint8_t sc_byte = bq3[kbx].scales[b >> 1];
            const float sc0 = d3 * (float)(1 + 2 * (sc_byte & 0x0F));
            const float sc1 = d3 * (float)(1 + 2 * (sc_byte >> 4));

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i qv   = px[t]->q64[p];
                const __m512i qsgn = _mm512_mask_sub_epi8(qv, smask, zero, qv);
                const __m512i dot  = _mm512_dpbusd_epi32(zero, grid512, qsgn);
                const __m512  sv   = avx512_scale_pair(sc0 * px[t]->d[2 * p + 0], sc1 * px[t]->d[2 * p + 1]);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 23: IQ4_XS (Gate/Up + Dense) — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq4_xs_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq4_xs* bq4 = (const block_iq4_xs*)row;
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i*)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].d);
        for (int b = 0; b < 8; b += 2) {
            const int p    = kbx * 4 + (b >> 1);
            const int iqs0 = 4 * (b + 0);
            const int iqs1 = 4 * (b + 1);
            const int ls0  = ((bq4[kbx].scales_l[iqs0 / 8] >> (iqs0 & 0x04)) & 0x0F) | (((bq4[kbx].scales_h >> (iqs0 / 2)) & 0x03) << 4);
            const int ls1  = ((bq4[kbx].scales_l[iqs1 / 8] >> (iqs1 & 0x04)) & 0x0F) | (((bq4[kbx].scales_h >> (iqs1 / 2)) & 0x03) << 4);
            const float sc0 = d4 * (float)(ls0 - 32);
            const float sc1 = d4 * (float)(ls1 - 32);

            const __m128i qs0 = _mm_loadu_si128((const __m128i*)(bq4[kbx].qs + 16 * (b + 0)));
            const __m128i qs1 = _mm_loadu_si128((const __m128i*)(bq4[kbx].qs + 16 * (b + 1)));
            const __m256i q0_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs0), _mm_srli_epi16(qs0, 4), 1);
            const __m256i q1_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs1), _mm_srli_epi16(qs1, 4), 1);
            const __m512i nib   = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q0_32), q1_32, 1), mask0f);
            const __m512i w_u8  = _mm512_shuffle_epi8(lut512, nib);

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i dot = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, w_u8, px[t]->q64[p]), px[t]->bias128[p]);
                const __m512  sv  = avx512_scale_pair(sc0 * px[t]->d[2 * p + 0], sc1 * px[t]->d[2 * p + 1]);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 29: IQ1_M — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq1_m_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq1_m* bq1 = (const block_iq1_m*)row;
    const __m512i zero     = _mm512_setzero_si512();
    const __m512i idx_quad = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint16_t* sc = (const uint16_t*)bq1[kbx].scales;
        const uint16_t u16_scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const float d_super = 0.125f * cpu_fp16_to_fp32(u16_scale);

        for (int iqs = 0; iqs < 8; iqs += 2) {
            const int p = kbx * 4 + (iqs >> 1);
            __m256i w256[2];
            for (int s = 0; s < 2; ++s) {
                const int ii = iqs + s;
                const uint8_t* qs = bq1[kbx].qs + 4 * ii;
                const uint8_t qh0 = bq1[kbx].qh[2 * ii + 0];
                const uint8_t qh1 = bq1[kbx].qh[2 * ii + 1];
                const int qhl0 = (qh0 >> 0) & 0x0F;
                const int qhl1 = (qh0 >> 4) & 0x0F;
                const int qhl2 = (qh1 >> 0) & 0x0F;
                const int qhl3 = (qh1 >> 4) & 0x0F;
                const __m256i g_s8 = _mm256_set_epi64x(
                    (long long)iq1s_grid[qs[3] | ((qhl3 & 0x07) << 8)],
                    (long long)iq1s_grid[qs[2] | ((qhl2 & 0x07) << 8)],
                    (long long)iq1s_grid[qs[1] | ((qhl1 & 0x07) << 8)],
                    (long long)iq1s_grid[qs[0] | ((qhl0 & 0x07) << 8)]);
                const __m256i delta_pm1 = _mm256_set_epi64x(
                    (qhl3 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                    (qhl2 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                    (qhl1 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                    (qhl0 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL);
                w256[s] = _mm256_add_epi8(_mm256_sign_epi8(_mm256_set1_epi8(8), g_s8), delta_pm1);
            }
            const __m512i w64   = _mm512_inserti64x4(_mm512_castsi256_si512(w256[0]), w256[1], 1);
            const __m512i w_abs = _mm512_abs_epi8(w64);
            const __mmask64 neg = _mm512_movepi8_mask(w64);

            const uint16_t sc_word = sc[iqs >> 1];
            const float sc00 = d_super * (float)(2 * ((sc_word >> 0) & 0x07) + 1);
            const float sc01 = d_super * (float)(2 * ((sc_word >> 3) & 0x07) + 1);
            const float sc10 = d_super * (float)(2 * ((sc_word >> 6) & 0x07) + 1);
            const float sc11 = d_super * (float)(2 * ((sc_word >> 9) & 0x07) + 1);

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i qv   = px[t]->q64[p];
                const __m512i qsgn = _mm512_mask_sub_epi8(qv, neg, zero, qv);
                const __m512i dot  = _mm512_dpbusd_epi32(zero, w_abs, qsgn);
                const float d8_0 = px[t]->d[2 * p + 0];
                const float d8_1 = px[t]->d[2 * p + 1];
                const __m512 sv  = avx512_scale_quad(idx_quad, sc00 * d8_0, sc01 * d8_0, sc10 * d8_1, sc11 * d8_1);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 8: Q8_0 — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_q8_0_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int n_pairs = n_cols / 64;
    const block_q8_0* bq8 = (const block_q8_0*)row;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i x80  = _mm512_set1_epi8((char)0x80);

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int p = 0; p < n_pairs; ++p) {
        const float dw0 = cpu_fp16_to_fp32(bq8[2 * p + 0].d);
        const float dw1 = cpu_fp16_to_fp32(bq8[2 * p + 1].d);
        const __m256i w0 = _mm256_loadu_si256((const __m256i*)bq8[2 * p + 0].qs);
        const __m256i w1 = _mm256_loadu_si256((const __m256i*)bq8[2 * p + 1].qs);
        const __m512i w_u8 = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), x80);

        for (int t = 0; t < N_TOKS; ++t) {
            const __m512i dot = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, w_u8, px[t]->q64[p]), px[t]->bias128[p]);
            const __m512  sv  = avx512_scale_pair(dw0 * px[t]->d[2 * p + 0], dw1 * px[t]->d[2 * p + 1]);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 2: Q4_0 — 64 weights per vpdpbusd (used by 248K MTP Draft LM Head!)
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_q4_0_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int n_pairs = n_cols / 64;
    const block_q4_0* bq4 = (const block_q4_0*)row;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int p = 0; p < n_pairs; ++p) {
        const float dw0 = cpu_fp16_to_fp32(bq4[2 * p + 0].d);
        const float dw1 = cpu_fp16_to_fp32(bq4[2 * p + 1].d);
        const __m128i qs0 = _mm_loadu_si128((const __m128i*)bq4[2 * p + 0].qs);
        const __m128i qs1 = _mm_loadu_si128((const __m128i*)bq4[2 * p + 1].qs);
        const __m256i q0_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs0), _mm_srli_epi16(qs0, 4), 1);
        const __m256i q1_32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs1), _mm_srli_epi16(qs1, 4), 1);
        const __m512i nib   = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q0_32), q1_32, 1), mask0f);

        for (int t = 0; t < N_TOKS; ++t) {
            const __m512i dot = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, nib, px[t]->q64[p]), _mm512_slli_epi32(px[t]->bias1[p], 3));
            const __m512  sc  = avx512_scale_pair(dw0 * px[t]->d[2 * p + 0], dw1 * px[t]->d[2 * p + 1]);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sc, acc[t]);
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 17: IQ2_XS — 64 weights per vpdpbusd + __mmask64 sign negation (used by Qwen4 16g_fast experts!)
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_iq2_xs_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
    const uint8_t* km8     = get_ksigns_mask8();
    const __m512i zero     = _mm512_setzero_si512();
    const __m512i idx_quad = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = 0.125f * cpu_fp16_to_fp32(bq2[kbx].d);
        for (int b = 0; b < 8; b += 2) {
            const int p = kbx * 4 + (b >> 1);
            const uint16_t* q2_0 = bq2[kbx].qs + 4 * (b + 0);
            const uint16_t* q2_1 = bq2[kbx].qs + 4 * (b + 1);
            const __m256i g0 = _mm256_set_epi64x(
                (long long)iq2xs_grid[q2_0[3] & 0x1FF],
                (long long)iq2xs_grid[q2_0[2] & 0x1FF],
                (long long)iq2xs_grid[q2_0[1] & 0x1FF],
                (long long)iq2xs_grid[q2_0[0] & 0x1FF]);
            const __m256i g1 = _mm256_set_epi64x(
                (long long)iq2xs_grid[q2_1[3] & 0x1FF],
                (long long)iq2xs_grid[q2_1[2] & 0x1FF],
                (long long)iq2xs_grid[q2_1[1] & 0x1FF],
                (long long)iq2xs_grid[q2_1[0] & 0x1FF]);
            const __m512i grid512 = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);

            const uint64_t s_lo = (uint64_t)km8[q2_0[0] >> 9]
                                | ((uint64_t)km8[q2_0[1] >> 9] << 8)
                                | ((uint64_t)km8[q2_0[2] >> 9] << 16)
                                | ((uint64_t)km8[q2_0[3] >> 9] << 24);
            const uint64_t s_hi = (uint64_t)km8[q2_1[0] >> 9]
                                | ((uint64_t)km8[q2_1[1] >> 9] << 8)
                                | ((uint64_t)km8[q2_1[2] >> 9] << 16)
                                | ((uint64_t)km8[q2_1[3] >> 9] << 24);
            const __mmask64 smask = _cvtu64_mask64(s_lo | (s_hi << 32));

            const float sc00 = d2 * (float)(2 * (bq2[kbx].scales[b + 0] & 0x0F) + 1);
            const float sc01 = d2 * (float)(2 * (bq2[kbx].scales[b + 0] >> 4)   + 1);
            const float sc10 = d2 * (float)(2 * (bq2[kbx].scales[b + 1] & 0x0F) + 1);
            const float sc11 = d2 * (float)(2 * (bq2[kbx].scales[b + 1] >> 4)   + 1);

            for (int t = 0; t < N_TOKS; ++t) {
                const __m512i qv   = px[t]->q64[p];
                const __m512i qsgn = _mm512_mask_sub_epi8(qv, smask, zero, qv);
                const __m512i dot  = _mm512_dpbusd_epi32(zero, grid512, qsgn);
                const float d8_0 = px[t]->d[2 * p + 0];
                const float d8_1 = px[t]->d[2 * p + 1];
                const __m512 sv  = avx512_scale_quad(idx_quad, sc00 * d8_0, sc01 * d8_0, sc10 * d8_1, sc11 * d8_1);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), sv, acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

// TY = 12: Q4_K — 64 weights per vpdpbusd
template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void row_dot_q4_K_avx512(
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q4_K* bq4 = (const block_q4_K*)row;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();

    __m512 acc[N_TOKS];
    for (int t = 0; t < N_TOKS; ++t) acc[t] = _mm512_setzero_ps();

    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].data.data.d);
        const float m4 = cpu_fp16_to_fp32(bq4[kbx].data.data.dmin);
        for (int j = 0; j < 4; ++j) {
            const int p = kbx * 4 + j;
            uint16_t aux[2];
            cpu_k_scale_min(bq4[kbx].scales, 2 * j, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            const __m256i qs32  = _mm256_loadu_si256((const __m256i*)(bq4[kbx].qs + 32 * j));
            const __m256i w0_u8 = _mm256_and_si256(qs32, mask0f);
            const __m256i w1_u8 = _mm256_and_si256(_mm256_srli_epi16(qs32, 4), mask0f);
            const __m512i w64   = _mm512_inserti64x4(_mm512_castsi256_si512(w0_u8), w1_u8, 1);

            const float sd0 = d4 * (float)sc[0], sd1 = d4 * (float)sc[1];
            const float sm0 = -m4 * (float)mn[0], sm1 = -m4 * (float)mn[1];
            for (int t = 0; t < N_TOKS; ++t) {
                const float d8_0 = px[t]->d[2 * p + 0];
                const float d8_1 = px[t]->d[2 * p + 1];
                const __m512i dot = _mm512_dpbusd_epi32(zero, w64, px[t]->q64[p]);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), avx512_scale_pair(sd0 * d8_0, sd1 * d8_1), acc[t]);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(px[t]->bias1[p]), avx512_scale_pair(sm0 * d8_0, sm1 * d8_1), acc[t]);
            }
        }
    }
    for (int t = 0; t < N_TOKS; ++t) out_dots[t] = _mm512_reduce_add_ps(acc[t]);
}

template <int N_TOKS, typename PackedT>
MOECHER_AVX512_TARGET static __forceinline void cpu_mmvq_row_dot_avx512(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    const block_q8_1* const* __restrict__ raw_x,
    int n_cols,
    float* __restrict__ out_dots)
{
    switch (ggml_type) {
        case 2:  row_dot_q4_0_avx512<N_TOKS>  (row, px, n_cols, out_dots); return;
        case 12: row_dot_q4_K_avx512<N_TOKS>  (row, px, n_cols, out_dots); return;
        case 17: row_dot_iq2_xs_avx512<N_TOKS>(row, px, n_cols, out_dots); return;
        case 20: row_dot_iq4_nl_avx512<N_TOKS>(row, px, n_cols, out_dots); return;
        case 42: row_dot_q2_0_avx512<N_TOKS>  (row, px, n_cols, out_dots); return;
        case 22: row_dot_iq2_s_avx512<N_TOKS> (row, px, n_cols, out_dots); return;
        case 18: row_dot_iq3_xxs_avx512<N_TOKS>(row, px, n_cols, out_dots); return;
        case 21: row_dot_iq3_s_avx512<N_TOKS> (row, px, n_cols, out_dots); return;
        case 23: row_dot_iq4_xs_avx512<N_TOKS>(row, px, n_cols, out_dots); return;
        case 29: row_dot_iq1_m_avx512<N_TOKS> (row, px, n_cols, out_dots); return;
        case 8:  row_dot_q8_0_avx512<N_TOKS>  (row, px, n_cols, out_dots); return;
        default:
            for (int t = 0; t < N_TOKS; ++t) {
                out_dots[t] = cpu_mmvq_row_dot(ggml_type, row, raw_x[t], n_cols);
            }
            return;
    }
}

template <typename PackedT>
MOECHER_AVX512_TARGET static inline void cpu_mmvq_row_dot_multi_avx512(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const PackedT* const* __restrict__ px,
    const block_q8_1* const* __restrict__ raw_x,
    int n_cols,
    int n_toks,
    float* __restrict__ out_dots)
{
    switch (n_toks) {
        case 1: cpu_mmvq_row_dot_avx512<1>(ggml_type, row, px, raw_x, n_cols, out_dots); break;
        case 2: cpu_mmvq_row_dot_avx512<2>(ggml_type, row, px, raw_x, n_cols, out_dots); break;
        case 3: cpu_mmvq_row_dot_avx512<3>(ggml_type, row, px, raw_x, n_cols, out_dots); break;
        case 4: cpu_mmvq_row_dot_avx512<4>(ggml_type, row, px, raw_x, n_cols, out_dots); break;
        default: {
            for (int base = 0; base < n_toks; base += 4) {
                const int sub = std::min(4, n_toks - base);
                cpu_mmvq_row_dot_multi_avx512(ggml_type, row, px + base, raw_x + base, n_cols, sub, out_dots + base);
            }
            break;
        }
    }
}
#endif // MOECHER_ENABLE_AVX512_VNNI

// ============================================================================
// Persistent Low-Latency Hybrid CPU MoE Expert Thread Pool
// ============================================================================
// - Uses an active-window spin barrier (~0.1 us wakeup during generation) that
//   automatically parks on a condition_variable after ~15 ms of idle time (0% CPU
//   usage when idle or when --no-cpu-experts is set).
// - Supports both:
//   1) Asynchronous 2-stage MoE expert evaluation (launch_experts_async + assist_and_wait)
//   2) Parallel unpinned memory gather (parallel_memcpy) when CPU compute is disabled.

struct CpuExpertTaskDesc {
    const uint8_t* gate_ptr = nullptr;
    const uint8_t* up_ptr   = nullptr;
    const uint8_t* down_ptr = nullptr;
    float          weight   = 0.0f;
    int32_t        tok_idx  = 0;
    int32_t        n_toks   = 1;
    int32_t        multi_tok[8] = {0};
    float          multi_w[8]   = {0.0f};
};

struct CpuMemcpyTaskDesc {
    const uint8_t* src    = nullptr;
    uint8_t*       dst    = nullptr;
    size_t         nbytes = 0;
};

class CpuMoEExpertPool {
public:
    static constexpr int MAX_VERIFY_CPU_EXPERTS = 48;
    static constexpr int MAX_CPU_EXPERTS        = 288;
    static constexpr int MAX_PACKED_TOKS        = 2064;
    static constexpr int MAX_INTER_DIM          = 16384;

    static CpuMoEExpertPool& instance() {
        static CpuMoEExpertPool pool;
        return pool;
    }

    int num_threads() const { return n_threads_; }
    bool has_avx512_vnni() const { return has_avx512_vnni_; }
    bool has_avx_vnni() const { return has_avx_vnni_; }

    // Synchronous parallel evaluation of `n_experts` routed experts across caller + worker threads.
    // Uses lock-free work-unit completion counters (`s1_done`, `s2_done`) so an OS-preempted worker
    // thread can never stall Stage 1 -> Stage 2 transition or completion.
    void compute_experts_sync(
        int n_experts,
        const CpuExpertTaskDesc* tasks,
        int32_t gate_type, size_t gate_row_bytes,
        int32_t up_type,   size_t up_row_bytes,
        int32_t down_type, size_t down_row_bytes,
        const void* h_x_q8_1,
        float* h_out_f32,
        int hidden_dim,
        int inter_dim,
        int batch_m = 1)
    {
        if (n_experts <= 0) return;
        const int clamped_exp = std::min(n_experts, MAX_CPU_EXPERTS);
        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        JobSlot& slot = slots_[next_ep & (RING_SLOTS - 1)];

        slot.mode           = Mode::COMPUTE_EXPERTS;
        slot.n_experts      = clamped_exp;
        slot.batch_m        = std::max(1, batch_m);
        slot.tasks_ptr      = tasks;
        if (clamped_exp <= MAX_VERIFY_CPU_EXPERTS) {
            for (int e = 0; e < clamped_exp; ++e) {
                slot.tasks_inline[e] = tasks[e];
            }
            slot.tasks_ptr = slot.tasks_inline;
        }
        slot.gate_type      = gate_type;
        slot.gate_row_bytes = gate_row_bytes;
        slot.up_type        = up_type;
        slot.up_row_bytes   = up_row_bytes;
        slot.down_type      = down_type;
        slot.down_row_bytes = down_row_bytes;
        slot.x_q8_1         = (const block_q8_1*)h_x_q8_1;
        slot.out_f32        = h_out_f32;
        slot.hidden_dim     = hidden_dim;
        slot.inter_dim      = inter_dim;
        slot.inter_blocks   = inter_dim / 32;
        slot.s1_total       = clamped_exp * slot.inter_blocks;
        slot.s2_total       = (hidden_dim + 31) / 32; // 32-row chunks (80 chunks for 2560)

        slot.s1_next.store(0, std::memory_order_relaxed);
        slot.s1_done.store(0, std::memory_order_relaxed);
        slot.s2_next.store(0, std::memory_order_relaxed);
        slot.s2_done.store(0, std::memory_order_relaxed);
        for (int e = 0; e < clamped_exp; ++e) {
            slot.s1_exp_rem[e].store(slot.inter_blocks, std::memory_order_relaxed);
        }

        const size_t x_tok_blks = (size_t)(hidden_dim / 32);
        if (slot.batch_m <= 8) {
            slot.n_pack_toks = 0;
#if MOECHER_ENABLE_AVX512_VNNI
            if (has_avx512_vnni_) {
                for (int m = 0; m < slot.batch_m; ++m) {
                    avx512_pack_q8_vec(slot.x_q8_1 + (size_t)m * x_tok_blks, hidden_dim, packed_x_[m]);
                }
            } else
#endif
            if (hidden_dim <= 16384) {
                for (int m = 0; m < slot.batch_m; ++m) {
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
                    if (has_avx_vnni_) {
                        pack_q8_vec_avxvnni(slot.x_q8_1 + (size_t)m * x_tok_blks, hidden_dim, packed256_x_[m].blks);
                    } else
#endif
                    {
                        pack_q8_vec_avx2(slot.x_q8_1 + (size_t)m * x_tok_blks, hidden_dim, packed256_x_[m].blks);
                    }
                }
            }
        } else {
            const int map_cap = std::min(slot.batch_m, MAX_PACKED_TOKS);
            std::memset(prefill_tok_to_px_.data(), -1, (size_t)map_cap * sizeof(int16_t));
            int n_pt = 0;
            for (int e = 0; e < clamped_exp; ++e) {
                const auto& tk = slot.tasks_ptr[e];
                const int nt = std::clamp((int)tk.n_toks, 1, 8);
                for (int c = 0; c < nt; ++c) {
                    const int tidx = std::clamp((int)((tk.n_toks > 1) ? tk.multi_tok[c] : tk.tok_idx), 0, slot.batch_m - 1);
                    int px_i = -1;
                    if (tidx < map_cap) {
                        px_i = (int)prefill_tok_to_px_[tidx];
                    } else {
                        for (int q = 0; q < n_pt; ++q) {
                            if (prefill_pack_tok_ids_[q] == tidx) { px_i = q; break; }
                        }
                    }
                    if (px_i < 0 && n_pt < MAX_PACKED_TOKS) {
                        px_i = n_pt++;
                        prefill_pack_tok_ids_[px_i] = tidx;
                        if (tidx < map_cap) prefill_tok_to_px_[tidx] = (int16_t)px_i;
                    }
                    prefill_task_px_idx_[(size_t)e * 8 + c] = (uint16_t)std::max(0, px_i);
                }
            }
            slot.n_pack_toks = n_pt;
            slot.s0_next.store(0, std::memory_order_relaxed);
            slot.s0_done.store(0, std::memory_order_relaxed);
        }

        dispatch_epoch(slot, next_ep);
        run_expert_stages(slot, 0);
        while (slot.s2_done.load(std::memory_order_acquire) < slot.s2_total) {
            _mm_pause();
        }
    }

    // Parallel memcpy gather striped in 8 slices (~256 KB each) per expert blob across worker threads.
    void parallel_memcpy(const CpuMemcpyTaskDesc* tasks, int count) {
        if (count <= 0) return;
        constexpr int SLICES_PER_TASK = 8;
        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        JobSlot& slot = slots_[next_ep & (RING_SLOTS - 1)];

        slot.mode          = Mode::MEMCPY_GATHER;
        slot.memcpy_tasks  = tasks;
        slot.memcpy_count  = count;
        slot.memcpy_chunks = count * SLICES_PER_TASK;
        slot.s1_next.store(0, std::memory_order_relaxed);
        slot.s2_done.store(0, std::memory_order_relaxed);

        dispatch_epoch(slot, next_ep);
        run_memcpy_stage(slot, next_ep);
        while (slot.s2_done.load(std::memory_order_acquire) < slot.memcpy_chunks) {
            _mm_pause();
        }
    }

    void parallel_for(int total_units, void (*fn)(int, void*), void* ctx) {
        if (total_units <= 0) return;
        if (total_units == 1) {
            fn(0, ctx);
            return;
        }
        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        JobSlot& slot = slots_[next_ep & (RING_SLOTS - 1)];

        slot.mode          = Mode::CUSTOM_FOR;
        slot.custom_fn     = fn;
        slot.custom_ctx    = ctx;
        slot.memcpy_chunks = total_units;
        slot.s1_next.store(0, std::memory_order_relaxed);
        slot.s2_done.store(0, std::memory_order_relaxed);

        dispatch_epoch(slot, next_ep);
        run_custom_for_stage(slot, next_ep);
        while (slot.s2_done.load(std::memory_order_acquire) < total_units) {
            _mm_pause();
        }
    }

private:
    static constexpr int RING_SLOTS = 64;

    enum class Mode : int {
        COMPUTE_EXPERTS = 0,
        MEMCPY_GATHER   = 1,
        CUSTOM_FOR      = 2
    };

    struct alignas(64) JobSlot {
        std::atomic<uint64_t>    slot_epoch{0};
        std::atomic<int>         s0_next{0};
        std::atomic<int>         s0_done{0};
        std::atomic<int>         s1_next{0};
        std::atomic<int>         s1_done{0};
        std::atomic<int>         s2_next{0};
        std::atomic<int>         s2_done{0};
        std::atomic<int>         s1_exp_rem[MAX_CPU_EXPERTS];
        Mode                     mode           = Mode::COMPUTE_EXPERTS;
        int                      n_experts      = 0;
        int                      batch_m        = 1;
        int                      n_pack_toks    = 0;
        const CpuExpertTaskDesc* tasks_ptr      = nullptr;
        CpuExpertTaskDesc        tasks_inline[MAX_VERIFY_CPU_EXPERTS];
        int32_t                  gate_type      = 0;
        size_t                   gate_row_bytes = 0;
        int32_t                  up_type        = 0;
        size_t                   up_row_bytes   = 0;
        int32_t                  down_type      = 0;
        size_t                   down_row_bytes = 0;
        const block_q8_1*        x_q8_1         = nullptr;
        float*                   out_f32        = nullptr;
        int                      hidden_dim     = 0;
        int                      inter_dim      = 0;
        int                      inter_blocks   = 0;
        int                      s1_total       = 0;
        int                      s2_total       = 0;
        const CpuMemcpyTaskDesc* memcpy_tasks   = nullptr;
        int                      memcpy_count   = 0;
        int                      memcpy_chunks  = 0;
        void                   (*custom_fn)(int, void*) = nullptr;
        void*                    custom_ctx     = nullptr;
    };

    static void configure_high_perf_thread(int ideal_lp = -1) {
#if defined(_WIN32)
        (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        if (ideal_lp >= 0) {
            (void)SetThreadIdealProcessor(GetCurrentThread(), (DWORD)ideal_lp);
        }
        struct ThreadPowerThrottlingState {
            ULONG Version;
            ULONG ControlMask;
            ULONG StateMask;
        };
        ThreadPowerThrottlingState pts{1u, 0x1u /* EXECUTION_SPEED */, 0u /* Disable EcoQoS / unpark */};
        using SetThreadInformation_t = BOOL(WINAPI*)(HANDLE, int, PVOID, DWORD);
        if (HMODULE hK32 = GetModuleHandleA("kernel32.dll")) {
            if (auto fnSetInfo = reinterpret_cast<SetThreadInformation_t>(GetProcAddress(hK32, "SetThreadInformation"))) {
                (void)fnSetInfo(GetCurrentThread(), 4 /* ThreadPowerThrottling */, &pts, sizeof(pts));
            }
        }
#else
        (void)ideal_lp;
#endif
    }

    CpuMoEExpertPool() {
        prefill_inter_q8_1_     = std::make_unique<block_q8_1[]>((size_t)MAX_CPU_EXPERTS * (MAX_INTER_DIM / 32));
        prefill_packed256_inter_= std::make_unique<CpuPacked256Inter[]>((size_t)MAX_CPU_EXPERTS * 8);
        prefill_px256_          = std::make_unique<CpuPacked256Hidden[]>(MAX_PACKED_TOKS);
        prefill_pack_tok_ids_.resize(MAX_PACKED_TOKS, 0);
        prefill_task_px_idx_.resize((size_t)MAX_CPU_EXPERTS * 8, 0);
        prefill_tok_to_px_.resize(MAX_PACKED_TOKS, -1);
        has_avx_vnni_ = detect_cpu_avx_vnni();
#if MOECHER_ENABLE_AVX512_VNNI
        has_avx512_vnni_ = detect_cpu_avx512_vnni();
        prefill_packed_inter_ = std::make_unique<Avx512PackedInter[]>((size_t)MAX_CPU_EXPERTS * 8);
        prefill_px_ = std::make_unique<Avx512PackedHidden[]>(MAX_PACKED_TOKS);
#endif
        const int hw = (int)std::thread::hardware_concurrency();
        configure_high_perf_thread(hw >= 32 ? 0 : -1);
#if defined(USE_CPU)
        // Pure-CPU backend: scale across high-performance cores (e.g. 14-24 threads on laptop/desktop i9), overridable via MOECHER_CPU_THREADS=1..32.
        int def_threads = std::clamp(hw >= 24 ? 16 : (hw >= 16 ? 12 : std::max(2, hw)), 2, 24);
#else
        // Default to 15 threads on >= 32-thread SMT desktop CPUs (14 workers on Cores 1..14 + caller on Core 0, leaving Core 15 for WDDM/SDMA);
        // overridable via MOECHER_CPU_THREADS=1..32.
        int def_threads = std::clamp(hw >= 32 ? 15 : (hw >= 16 ? 10 : std::max(2, hw / 2)), 2, 16);
#endif
        if (const char* env_ct = std::getenv("MOECHER_CPU_THREADS"); env_ct && env_ct[0] != '\0') {
            def_threads = std::clamp(std::atoi(env_ct), 1, 32);
        }
        n_threads_ = def_threads;
        const int n_workers = std::max(0, n_threads_ - 1);
        workers_.resize(n_workers);
        for (int t = 0; t < n_workers; ++t) {
            const int worker_slot = std::min(t + 1, 31);
            const int ideal_lp    = (hw >= 32 && t < 15) ? (2 * (t + 1)) : -1;
            workers_[t] = std::thread([this, worker_slot, ideal_lp]() {
                configure_high_perf_thread(ideal_lp);
                worker_loop(worker_slot);
            });
        }
    }

    ~CpuMoEExpertPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            cv_.notify_all();
        }
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void dispatch_epoch(JobSlot& slot, uint64_t next_ep) {
        slot.slot_epoch.store(next_ep, std::memory_order_release);
        epoch_.store(next_ep, std::memory_order_release);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            cv_.notify_all();
        }
    }

#if MOECHER_ENABLE_AVX512_VNNI
    struct alignas(64) Avx512PackedHidden {
        __m512i q64[64];     // up to 4096 hidden_dim (12.8 KB per token -> fits in L3 3D V-Cache!)
        __m512i bias128[64];
        __m512i bias1[64];
        float   d[128];
    };

    struct alignas(64) Avx512PackedInter {
        __m512i q64[32];     // up to 2048 inter_dim (10 pairs = 640 B for Qwen4 inter_dim=640!)
        __m512i bias128[32];
        __m512i bias1[32];
        float   d[64];
    };

    template <typename PackedHiddenT>
    MOECHER_AVX512_TARGET static __forceinline void avx512_pack_hidden_vec(
        const block_q8_1* __restrict__ x,
        int n_cols,
        PackedHiddenT& out)
    {
        const int n_pairs = n_cols / 64;
        const __m512i zero  = _mm512_setzero_si512();
        const __m512i c128  = _mm512_set1_epi8((char)0x80);
        const __m512i c1    = _mm512_set1_epi8(1);
        for (int p = 0; p < n_pairs; ++p) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*)x[2 * p + 0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*)x[2 * p + 1].qs);
            const __m512i qp = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            out.q64[p]       = qp;
            out.bias128[p]   = _mm512_dpbusd_epi32(zero, c128, qp);
            out.bias1[p]     = _mm512_dpbusd_epi32(zero, c1,   qp);
            out.d[2 * p + 0] = cpu_fp16_to_fp32(x[2 * p + 0].data.data.d);
            out.d[2 * p + 1] = cpu_fp16_to_fp32(x[2 * p + 1].data.data.d);
        }
    }

    MOECHER_AVX512_TARGET static __forceinline void avx512_pack_inter_vec(
        const block_q8_1* __restrict__ x,
        int n_cols,
        Avx512PackedQ8& out_view)
    {
        avx512_pack_q8_vec(x, n_cols, out_view);
    }

    MOECHER_CPU_NOINLINE MOECHER_AVX512_TARGET void run_expert_stages_avx512(JobSlot& slot, int tid_slot) {
        const int n_exp          = slot.n_experts;
        const int batch_m        = slot.batch_m;
        const int n_inter_blocks = slot.inter_blocks;
        const int s1_total       = slot.s1_total;
        const int32_t g_type     = slot.gate_type;
        const size_t  g_rb       = slot.gate_row_bytes;
        const int32_t u_type     = slot.up_type;
        const size_t  u_rb       = slot.up_row_bytes;
        const block_q8_1* x_q8   = slot.x_q8_1;
        const int hidden_dim     = slot.hidden_dim;
        const int inter_dim      = slot.inter_dim;
        const size_t x_tok_blks  = (size_t)(hidden_dim / 32);
        const bool use_prepacked_inter = (inter_dim <= 2048);
        const int n_pack_toks    = slot.n_pack_toks;
        const CpuExpertTaskDesc* tasks_arr = slot.tasks_ptr;
        const bool use_compact_prefill_px = (n_pack_toks > 0 && hidden_dim <= 4096);
        block_q8_1* inter_buf = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? inter_q8_1_inline_ : prefill_inter_q8_1_.get();
        Avx512PackedInter* pi_buf = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? &packed_inter_inline_[0][0] : prefill_packed_inter_.get();

        if (use_compact_prefill_px) {
            while (true) {
                const int p = slot.s0_next.fetch_add(1, std::memory_order_relaxed);
                if (p >= n_pack_toks) break;
                avx512_pack_hidden_vec(x_q8 + (size_t)prefill_pack_tok_ids_[p] * x_tok_blks, hidden_dim, prefill_px_[p]);
                slot.s0_done.fetch_add(1, std::memory_order_release);
            }
            while (slot.s0_done.load(std::memory_order_acquire) < n_pack_toks) {
                _mm_pause();
            }
        }

        // Stage 1: Fused Gate + Up + SwiGLU + Q8_1 Quantization (inline packed_x_[8] for decode/verify, compact L3-resident prefill_px_ for prefill!)
        while (true) {
            const int u = slot.s1_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= s1_total) break;
            const int e  = u / n_inter_blocks;
            const int ib = u % n_inter_blocks;
            const int r0 = ib * 32;
            const auto& task       = tasks_arr[e];
            const uint8_t* g_base  = task.gate_ptr + (size_t)r0 * g_rb;
            const uint8_t* u_base  = task.up_ptr   + (size_t)r0 * u_rb;
            const int nt           = std::clamp((int)task.n_toks, 1, 8);

            alignas(32) float gate32[8][32];
            alignas(32) float up32[8][32];
            if (batch_m <= 8) {
                const block_q8_1*     raw_x[8];
                const Avx512PackedQ8* px_ptrs[8];
                for (int c = 0; c < nt; ++c) {
                    const int tidx = std::clamp((int)((task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx), 0, 7);
                    raw_x[c]   = x_q8 + (size_t)tidx * x_tok_blks;
                    px_ptrs[c] = &packed_x_[tidx];
                }
                if (nt == 1) {
                    for (int i = 0; i < 32; ++i) {
                        if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_avx512<1>(g_type, g_base + (size_t)i * g_rb, px_ptrs, raw_x, hidden_dim, &gate32[0][i]);
                    }
                    for (int i = 0; i < 32; ++i) {
                        if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_avx512<1>(u_type, u_base + (size_t)i * u_rb, px_ptrs, raw_x, hidden_dim, &up32[0][i]);
                    }
                } else {
                    float gd[8], ud[8];
                    for (int i = 0; i < 32; ++i) {
                        if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avx512(g_type, g_base + (size_t)i * g_rb, px_ptrs, raw_x, hidden_dim, nt, gd);
                        for (int c = 0; c < nt; ++c) gate32[c][i] = gd[c];
                    }
                    for (int i = 0; i < 32; ++i) {
                        if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avx512(u_type, u_base + (size_t)i * u_rb, px_ptrs, raw_x, hidden_dim, nt, ud);
                        for (int c = 0; c < nt; ++c) up32[c][i] = ud[c];
                    }
                }
            } else {
                const block_q8_1*         raw_x[8];
                const Avx512PackedHidden* ph_ptrs[8];
                Avx512PackedQ8*           fb_x = thread_px_[tid_slot & 31];
                const Avx512PackedQ8*     fb_ptrs[8];
                for (int c = 0; c < nt; ++c) {
                    const int tidx = std::clamp((int)((task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx), 0, batch_m - 1);
                    raw_x[c] = x_q8 + (size_t)tidx * x_tok_blks;
                    if (use_compact_prefill_px) {
                        ph_ptrs[c] = &prefill_px_[prefill_task_px_idx_[(size_t)e * 8 + c]];
                    } else {
                        avx512_pack_q8_vec(raw_x[c], hidden_dim, fb_x[c]);
                        fb_ptrs[c] = &fb_x[c];
                    }
                }
                if (use_compact_prefill_px) {
                    if (nt == 1) {
                        for (int i = 0; i < 32; ++i) {
                            if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                            cpu_mmvq_row_dot_avx512<1>(g_type, g_base + (size_t)i * g_rb, ph_ptrs, raw_x, hidden_dim, &gate32[0][i]);
                        }
                        for (int i = 0; i < 32; ++i) {
                            if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                            cpu_mmvq_row_dot_avx512<1>(u_type, u_base + (size_t)i * u_rb, ph_ptrs, raw_x, hidden_dim, &up32[0][i]);
                        }
                    } else {
                        float gd[8], ud[8];
                        for (int i = 0; i < 32; ++i) {
                            if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                            cpu_mmvq_row_dot_multi_avx512(g_type, g_base + (size_t)i * g_rb, ph_ptrs, raw_x, hidden_dim, nt, gd);
                            for (int c = 0; c < nt; ++c) gate32[c][i] = gd[c];
                        }
                        for (int i = 0; i < 32; ++i) {
                            if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                            cpu_mmvq_row_dot_multi_avx512(u_type, u_base + (size_t)i * u_rb, ph_ptrs, raw_x, hidden_dim, nt, ud);
                            for (int c = 0; c < nt; ++c) up32[c][i] = ud[c];
                        }
                    }
                } else {
                    float gd[8], ud[8];
                    for (int i = 0; i < 32; ++i) {
                        cpu_mmvq_row_dot_multi_avx512(g_type, g_base + (size_t)i * g_rb, fb_ptrs, raw_x, hidden_dim, nt, gd);
                        for (int c = 0; c < nt; ++c) gate32[c][i] = gd[c];
                    }
                    for (int i = 0; i < 32; ++i) {
                        cpu_mmvq_row_dot_multi_avx512(u_type, u_base + (size_t)i * u_rb, fb_ptrs, raw_x, hidden_dim, nt, ud);
                        for (int c = 0; c < nt; ++c) up32[c][i] = ud[c];
                    }
                }
            }
            for (int c = 0; c < nt; ++c) {
                block_q8_1* dst_blk = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks + ib];
                cpu_swiglu_and_q8_1_block32(gate32[c], up32[c], dst_blk);
            }
            if (use_prepacked_inter && slot.s1_exp_rem[e].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                const int n_pairs  = inter_dim / 64;
                const __m512i zero = _mm512_setzero_si512();
                const __m512i c128 = _mm512_set1_epi8((char)0x80);
                const __m512i c1   = _mm512_set1_epi8(1);
                for (int c = 0; c < nt; ++c) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                    auto& pi = pi_buf[e * 8 + c];
                    for (int p = 0; p < n_pairs; ++p) {
                        const __m256i q0 = _mm256_loadu_si256((const __m256i*)iq8[2 * p + 0].qs);
                        const __m256i q1 = _mm256_loadu_si256((const __m256i*)iq8[2 * p + 1].qs);
                        const __m512i qp = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                        pi.q64[p]        = qp;
                        pi.bias128[p]    = _mm512_dpbusd_epi32(zero, c128, qp);
                        pi.bias1[p]      = _mm512_dpbusd_epi32(zero, c1,   qp);
                        pi.d[2 * p + 0]  = cpu_fp16_to_fp32(iq8[2 * p + 0].data.data.d);
                        pi.d[2 * p + 1]  = cpu_fp16_to_fp32(iq8[2 * p + 1].data.data.d);
                    }
                }
            }
            slot.s1_done.fetch_add(1, std::memory_order_release);
        }

        while (slot.s1_done.load(std::memory_order_acquire) < s1_total) {
            _mm_pause();
        }

        // Stage 2: Down Projection + Weighted Accumulation (zero-copy pointer array to packed_inter_, 0 extra barriers!)
        const int s2_total   = slot.s2_total;
        const int32_t d_type = slot.down_type;
        const size_t  d_rb   = slot.down_row_bytes;
        float* out_f32       = slot.out_f32;
        Avx512PackedQ8* fallback_px = thread_px_[tid_slot & 31];

        if (batch_m <= 1) {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc32[32] = {0.0f};
                for (int e = 0; e < n_exp; ++e) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32)];
                    const block_q8_1* raw_iq[1] = {iq8};
                    const uint8_t* d_base = slot.tasks_ptr[e].down_ptr + (size_t)r_start * d_rb;
                    const float wt = slot.tasks_ptr[e].weight;
                    if (use_prepacked_inter) {
                        const Avx512PackedInter* pi_ptrs[1] = {&pi_buf[e * 8]};
                        for (int i = 0; i < n_rows; ++i) {
                            if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                            float dv = 0.0f;
                            cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, pi_ptrs, raw_iq, inter_dim, &dv);
                            acc32[i] += wt * dv;
                        }
                    } else {
                        avx512_pack_q8_vec(iq8, inter_dim, fallback_px[0]);
                        const Avx512PackedQ8* fb_ptrs[1] = {&fallback_px[0]};
                        for (int i = 0; i < n_rows; ++i) {
                            float dv = 0.0f;
                            cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, fb_ptrs, raw_iq, inter_dim, &dv);
                            acc32[i] += wt * dv;
                        }
                    }
                }
                std::memcpy(out_f32 + r_start, acc32, (size_t)n_rows * sizeof(float));
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else if (batch_m <= 16) {
            const int m_lim = batch_m;
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc_m[16][32] = {{0.0f}};

                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = tasks_arr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    const Avx512PackedInter* pi_ptrs[8];
                    const Avx512PackedQ8*    fb_ptrs[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_ptrs[c] = &pi_buf[e * 8 + c];
                        } else {
                            avx512_pack_q8_vec(raw_iq[c], inter_dim, fallback_px[c]);
                            fb_ptrs[c] = &fallback_px[c];
                        }
                    }
                    if (nt == 1) {
                        const int tm = (task.n_toks > 1) ? task.multi_tok[0] : task.tok_idx;
                        const float wt = (task.n_toks > 1) ? task.multi_w[0] : task.weight;
                        if ((unsigned)tm < (unsigned)m_lim) {
                            if (use_prepacked_inter) {
                                for (int i = 0; i < n_rows; ++i) {
                                    if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                                    float dv = 0.0f;
                                    cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, pi_ptrs, raw_iq, inter_dim, &dv);
                                    acc_m[tm][i] += wt * dv;
                                }
                            } else {
                                for (int i = 0; i < n_rows; ++i) {
                                    float dv = 0.0f;
                                    cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, fb_ptrs, raw_iq, inter_dim, &dv);
                                    acc_m[tm][i] += wt * dv;
                                }
                            }
                        }
                    } else {
                        float dv[8];
                        for (int i = 0; i < n_rows; ++i) {
                            if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                            if (use_prepacked_inter) {
                                cpu_mmvq_row_dot_multi_avx512(d_type, d_base + (size_t)i * d_rb, pi_ptrs, raw_iq, inter_dim, nt, dv);
                            } else {
                                cpu_mmvq_row_dot_multi_avx512(d_type, d_base + (size_t)i * d_rb, fb_ptrs, raw_iq, inter_dim, nt, dv);
                            }
                            for (int c = 0; c < nt; ++c) {
                                const int tm = task.multi_tok[c];
                                if ((unsigned)tm < (unsigned)m_lim) {
                                    acc_m[tm][i] += task.multi_w[c] * dv[c];
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < m_lim; ++m) {
                    std::memcpy(out_f32 + (size_t)m * hidden_dim + r_start, acc_m[m], (size_t)n_rows * sizeof(float));
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                for (int m = 0; m < batch_m; ++m) {
                    std::memset(out_f32 + (size_t)m * hidden_dim + r_start, 0, (size_t)n_rows * sizeof(float));
                }

                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = tasks_arr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    const Avx512PackedInter* pi_ptrs[8];
                    const Avx512PackedQ8*    fb_ptrs[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_ptrs[c] = &pi_buf[e * 8 + c];
                        } else {
                            avx512_pack_q8_vec(raw_iq[c], inter_dim, fallback_px[c]);
                            fb_ptrs[c] = &fallback_px[c];
                        }
                    }
                    if (nt == 1) {
                        const int tm = (task.n_toks > 1) ? task.multi_tok[0] : task.tok_idx;
                        const float wt = (task.n_toks > 1) ? task.multi_w[0] : task.weight;
                        if ((unsigned)tm < (unsigned)batch_m) {
                            float* dst = out_f32 + (size_t)tm * hidden_dim + r_start;
                            if (use_prepacked_inter) {
                                for (int i = 0; i < n_rows; ++i) {
                                    if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                                    float dv = 0.0f;
                                    cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, pi_ptrs, raw_iq, inter_dim, &dv);
                                    dst[i] += wt * dv;
                                }
                            } else {
                                for (int i = 0; i < n_rows; ++i) {
                                    float dv = 0.0f;
                                    cpu_mmvq_row_dot_avx512<1>(d_type, d_base + (size_t)i * d_rb, fb_ptrs, raw_iq, inter_dim, &dv);
                                    dst[i] += wt * dv;
                                }
                            }
                        }
                    } else {
                        float dv[8];
                        for (int i = 0; i < n_rows; ++i) {
                            if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                            if (use_prepacked_inter) {
                                cpu_mmvq_row_dot_multi_avx512(d_type, d_base + (size_t)i * d_rb, pi_ptrs, raw_iq, inter_dim, nt, dv);
                            } else {
                                cpu_mmvq_row_dot_multi_avx512(d_type, d_base + (size_t)i * d_rb, fb_ptrs, raw_iq, inter_dim, nt, dv);
                            }
                            for (int c = 0; c < nt; ++c) {
                                const int tm = task.multi_tok[c];
                                if ((unsigned)tm < (unsigned)batch_m) {
                                    out_f32[(size_t)tm * hidden_dim + r_start + i] += task.multi_w[c] * dv[c];
                                }
                            }
                        }
                    }
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        }
    }
#endif

    struct alignas(32) CpuPacked256Q8 {
        CpuPackedQ8Blk blks[512]; // up to 16384 cols
        CpuPackedQ8View view() const { return blks; }
    };

    struct alignas(32) CpuPacked256Hidden {
        CpuPackedQ8Blk blks[128]; // up to 4096 hidden_dim
        CpuPackedQ8View view() const { return blks; }
    };

    struct alignas(32) CpuPacked256Inter {
        CpuPackedQ8Blk blks[64];  // up to 2048 inter_dim
        CpuPackedQ8View view() const { return blks; }
    };

    MOECHER_CPU_NOINLINE void run_expert_stages_avx2(JobSlot& slot, int tid_slot) {
        const int n_exp          = slot.n_experts;
        const int batch_m        = slot.batch_m;
        const int n_inter_blocks = slot.inter_blocks;
        const int s1_total       = slot.s1_total;
        const int32_t g_type     = slot.gate_type;
        const size_t  g_rb       = slot.gate_row_bytes;
        const int32_t u_type     = slot.up_type;
        const size_t  u_rb       = slot.up_row_bytes;
        const block_q8_1* x_q8   = slot.x_q8_1;
        const int hidden_dim     = slot.hidden_dim;
        const int inter_dim      = slot.inter_dim;
        const size_t x_tok_blks  = (size_t)(hidden_dim / 32);
        const bool use_prepacked_inter = (inter_dim <= 2048);
        const int n_pack_toks    = slot.n_pack_toks;
        const bool use_compact_prefill_px = (n_pack_toks > 0 && hidden_dim <= 4096);
        block_q8_1* inter_buf    = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? inter_q8_1_inline_ : prefill_inter_q8_1_.get();
        CpuPacked256Inter* pi_buf = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? &packed256_inter_inline_[0][0] : prefill_packed256_inter_.get();

        if (use_compact_prefill_px) {
            while (true) {
                const int p = slot.s0_next.fetch_add(1, std::memory_order_relaxed);
                if (p >= n_pack_toks) break;
                pack_q8_vec_avx2(x_q8 + (size_t)prefill_pack_tok_ids_[p] * x_tok_blks, hidden_dim, prefill_px256_[p].blks);
                slot.s0_done.fetch_add(1, std::memory_order_release);
            }
            while (slot.s0_done.load(std::memory_order_acquire) < n_pack_toks) {
                _mm_pause();
            }
        }

        while (true) {
            const int u = slot.s1_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= s1_total) break;
            const int e  = u / n_inter_blocks;
            const int ib = u % n_inter_blocks;
            const int r0 = ib * 32;
            const auto& task      = slot.tasks_ptr[e];
            const uint8_t* g_base = task.gate_ptr + (size_t)r0 * g_rb;
            const uint8_t* u_base = task.up_ptr   + (size_t)r0 * u_rb;
            const int nt          = std::clamp((int)task.n_toks, 1, 8);

            const block_q8_1* raw_x[8];
            CpuPackedQ8View   px_views[8];
            CpuPacked256Q8*   fb_x = thread_px256_[tid_slot & 31];
            for (int c = 0; c < nt; ++c) {
                const int tidx = std::clamp((int)((task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx), 0, batch_m - 1);
                raw_x[c] = x_q8 + (size_t)tidx * x_tok_blks;
                if (batch_m <= 8 && hidden_dim <= 16384) {
                    px_views[c] = packed256_x_[tidx].view();
                } else if (use_compact_prefill_px) {
                    px_views[c] = prefill_px256_[prefill_task_px_idx_[(size_t)e * 8 + c]].view();
                } else {
                    pack_q8_vec_avx2(raw_x[c], hidden_dim, fb_x[c].blks);
                    px_views[c] = fb_x[c].view();
                }
            }

            alignas(32) float gate32[8][32];
            alignas(32) float up32[8][32];
            float gd[8], ud[8];
            for (int i = 0; i < 32; ++i) {
                if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                cpu_mmvq_row_dot_multi_avx2(g_type, g_base + (size_t)i * g_rb, px_views, raw_x, hidden_dim, nt, gd);
                for (int c = 0; c < nt; ++c) gate32[c][i] = gd[c];
            }
            for (int i = 0; i < 32; ++i) {
                if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                cpu_mmvq_row_dot_multi_avx2(u_type, u_base + (size_t)i * u_rb, px_views, raw_x, hidden_dim, nt, ud);
                for (int c = 0; c < nt; ++c) up32[c][i] = ud[c];
            }
            for (int c = 0; c < nt; ++c) {
                cpu_swiglu_and_q8_1_block32(gate32[c], up32[c], &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks + ib]);
            }
            if (use_prepacked_inter && slot.s1_exp_rem[e].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int c = 0; c < nt; ++c) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                    pack_q8_vec_avx2(iq8, inter_dim, pi_buf[e * 8 + c].blks);
                }
            }
            slot.s1_done.fetch_add(1, std::memory_order_release);
        }

        while (slot.s1_done.load(std::memory_order_acquire) < s1_total) {
            _mm_pause();
        }

        const int s2_total   = slot.s2_total;
        const int32_t d_type = slot.down_type;
        const size_t  d_rb   = slot.down_row_bytes;
        float* out_f32       = slot.out_f32;
        CpuPacked256Q8* fb_iq = thread_px256_[tid_slot & 31];

        if (batch_m <= 1) {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc32[32] = {0.0f};
                for (int e = 0; e < n_exp; ++e) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32)];
                    const block_q8_1* raw_iq[1] = {iq8};
                    CpuPackedQ8View pi_views[1];
                    if (use_prepacked_inter) {
                        pi_views[0] = pi_buf[e * 8].view();
                    } else {
                        pack_q8_vec_avx2(iq8, inter_dim, fb_iq[0].blks);
                        pi_views[0] = fb_iq[0].view();
                    }
                    const uint8_t* d_base = slot.tasks_ptr[e].down_ptr + (size_t)r_start * d_rb;
                    const float wt = slot.tasks_ptr[e].weight;
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        float dv = 0.0f;
                        cpu_mmvq_row_dot_tile_avx2<1>(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, &dv);
                        acc32[i] += wt * dv;
                    }
                }
                std::memcpy(out_f32 + r_start, acc32, (size_t)n_rows * sizeof(float));
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else if (batch_m <= 16) {
            const int m_lim = batch_m;
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc_m[16][32] = {{0.0f}};
                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = slot.tasks_ptr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    CpuPackedQ8View   pi_views[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_views[c] = pi_buf[e * 8 + c].view();
                        } else {
                            pack_q8_vec_avx2(raw_iq[c], inter_dim, fb_iq[c].blks);
                            pi_views[c] = fb_iq[c].view();
                        }
                    }
                    float dv[8];
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avx2(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, nt, dv);
                        for (int c = 0; c < nt; ++c) {
                            const int tm = (task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx;
                            const float wt = (task.n_toks > 1) ? task.multi_w[c] : task.weight;
                            if ((unsigned)tm < (unsigned)m_lim) acc_m[tm][i] += wt * dv[c];
                        }
                    }
                }
                for (int m = 0; m < m_lim; ++m) {
                    std::memcpy(out_f32 + (size_t)m * hidden_dim + r_start, acc_m[m], (size_t)n_rows * sizeof(float));
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                for (int m = 0; m < batch_m; ++m) {
                    std::memset(out_f32 + (size_t)m * hidden_dim + r_start, 0, (size_t)n_rows * sizeof(float));
                }
                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = slot.tasks_ptr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    CpuPackedQ8View   pi_views[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_views[c] = pi_buf[e * 8 + c].view();
                        } else {
                            pack_q8_vec_avx2(raw_iq[c], inter_dim, fb_iq[c].blks);
                            pi_views[c] = fb_iq[c].view();
                        }
                    }
                    float dv[8];
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avx2(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, nt, dv);
                        for (int c = 0; c < nt; ++c) {
                            const int tm = (task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx;
                            const float wt = (task.n_toks > 1) ? task.multi_w[c] : task.weight;
                            if ((unsigned)tm < (unsigned)batch_m) {
                                out_f32[(size_t)tm * hidden_dim + r_start + i] += wt * dv[c];
                            }
                        }
                    }
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        }
    }

#if MOECHER_ENABLE_AVXVNNI_DISPATCH
    MOECHER_CPU_NOINLINE MOECHER_AVXVNNI_TARGET void run_expert_stages_avxvnni(JobSlot& slot, int tid_slot) {
        const int n_exp          = slot.n_experts;
        const int batch_m        = slot.batch_m;
        const int n_inter_blocks = slot.inter_blocks;
        const int s1_total       = slot.s1_total;
        const int32_t g_type     = slot.gate_type;
        const size_t  g_rb       = slot.gate_row_bytes;
        const int32_t u_type     = slot.up_type;
        const size_t  u_rb       = slot.up_row_bytes;
        const block_q8_1* x_q8   = slot.x_q8_1;
        const int hidden_dim     = slot.hidden_dim;
        const int inter_dim      = slot.inter_dim;
        const size_t x_tok_blks  = (size_t)(hidden_dim / 32);
        const bool use_prepacked_inter = (inter_dim <= 2048);
        const int n_pack_toks    = slot.n_pack_toks;
        const bool use_compact_prefill_px = (n_pack_toks > 0 && hidden_dim <= 4096);
        block_q8_1* inter_buf    = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? inter_q8_1_inline_ : prefill_inter_q8_1_.get();
        CpuPacked256Inter* pi_buf = (n_exp <= MAX_VERIFY_CPU_EXPERTS) ? &packed256_inter_inline_[0][0] : prefill_packed256_inter_.get();

        if (use_compact_prefill_px) {
            while (true) {
                const int p = slot.s0_next.fetch_add(1, std::memory_order_relaxed);
                if (p >= n_pack_toks) break;
                pack_q8_vec_avxvnni(x_q8 + (size_t)prefill_pack_tok_ids_[p] * x_tok_blks, hidden_dim, prefill_px256_[p].blks);
                slot.s0_done.fetch_add(1, std::memory_order_release);
            }
            while (slot.s0_done.load(std::memory_order_acquire) < n_pack_toks) {
                _mm_pause();
            }
        }

        while (true) {
            const int u = slot.s1_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= s1_total) break;
            const int e  = u / n_inter_blocks;
            const int ib = u % n_inter_blocks;
            const int r0 = ib * 32;
            const auto& task      = slot.tasks_ptr[e];
            const uint8_t* g_base = task.gate_ptr + (size_t)r0 * g_rb;
            const uint8_t* u_base = task.up_ptr   + (size_t)r0 * u_rb;
            const int nt          = std::clamp((int)task.n_toks, 1, 8);

            const block_q8_1* raw_x[8];
            CpuPackedQ8View   px_views[8];
            CpuPacked256Q8*   fb_x = thread_px256_[tid_slot & 31];
            for (int c = 0; c < nt; ++c) {
                const int tidx = std::clamp((int)((task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx), 0, batch_m - 1);
                raw_x[c] = x_q8 + (size_t)tidx * x_tok_blks;
                if (batch_m <= 8 && hidden_dim <= 16384) {
                    px_views[c] = packed256_x_[tidx].view();
                } else if (use_compact_prefill_px) {
                    px_views[c] = prefill_px256_[prefill_task_px_idx_[(size_t)e * 8 + c]].view();
                } else {
                    pack_q8_vec_avxvnni(raw_x[c], hidden_dim, fb_x[c].blks);
                    px_views[c] = fb_x[c].view();
                }
            }

            alignas(32) float gate32[8][32];
            alignas(32) float up32[8][32];
            float gd[8], ud[8];
            for (int i = 0; i < 32; ++i) {
                if (i + 2 < 32) _mm_prefetch((const char*)(g_base + (size_t)(i + 2) * g_rb), _MM_HINT_T0);
                cpu_mmvq_row_dot_multi_avxvnni(g_type, g_base + (size_t)i * g_rb, px_views, raw_x, hidden_dim, nt, gd);
                for (int c = 0; c < nt; ++c) gate32[c][i] = gd[c];
            }
            for (int i = 0; i < 32; ++i) {
                if (i + 2 < 32) _mm_prefetch((const char*)(u_base + (size_t)(i + 2) * u_rb), _MM_HINT_T0);
                cpu_mmvq_row_dot_multi_avxvnni(u_type, u_base + (size_t)i * u_rb, px_views, raw_x, hidden_dim, nt, ud);
                for (int c = 0; c < nt; ++c) up32[c][i] = ud[c];
            }
            for (int c = 0; c < nt; ++c) {
                cpu_swiglu_and_q8_1_block32(gate32[c], up32[c], &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks + ib]);
            }
            if (use_prepacked_inter && slot.s1_exp_rem[e].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int c = 0; c < nt; ++c) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                    pack_q8_vec_avxvnni(iq8, inter_dim, pi_buf[e * 8 + c].blks);
                }
            }
            slot.s1_done.fetch_add(1, std::memory_order_release);
        }

        while (slot.s1_done.load(std::memory_order_acquire) < s1_total) {
            _mm_pause();
        }

        const int s2_total   = slot.s2_total;
        const int32_t d_type = slot.down_type;
        const size_t  d_rb   = slot.down_row_bytes;
        float* out_f32       = slot.out_f32;
        CpuPacked256Q8* fb_iq = thread_px256_[tid_slot & 31];

        if (batch_m <= 1) {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc32[32] = {0.0f};
                for (int e = 0; e < n_exp; ++e) {
                    const block_q8_1* iq8 = &inter_buf[e * (MAX_INTER_DIM / 32)];
                    const block_q8_1* raw_iq[1] = {iq8};
                    CpuPackedQ8View pi_views[1];
                    if (use_prepacked_inter) {
                        pi_views[0] = pi_buf[e * 8].view();
                    } else {
                        pack_q8_vec_avxvnni(iq8, inter_dim, fb_iq[0].blks);
                        pi_views[0] = fb_iq[0].view();
                    }
                    const uint8_t* d_base = slot.tasks_ptr[e].down_ptr + (size_t)r_start * d_rb;
                    const float wt = slot.tasks_ptr[e].weight;
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        float dv = 0.0f;
                        cpu_mmvq_row_dot_tile_avxvnni<1>(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, &dv);
                        acc32[i] += wt * dv;
                    }
                }
                std::memcpy(out_f32 + r_start, acc32, (size_t)n_rows * sizeof(float));
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else if (batch_m <= 16) {
            const int m_lim = batch_m;
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                alignas(32) float acc_m[16][32] = {{0.0f}};
                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = slot.tasks_ptr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    CpuPackedQ8View   pi_views[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_views[c] = pi_buf[e * 8 + c].view();
                        } else {
                            pack_q8_vec_avxvnni(raw_iq[c], inter_dim, fb_iq[c].blks);
                            pi_views[c] = fb_iq[c].view();
                        }
                    }
                    float dv[8];
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avxvnni(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, nt, dv);
                        for (int c = 0; c < nt; ++c) {
                            const int tm = (task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx;
                            const float wt = (task.n_toks > 1) ? task.multi_w[c] : task.weight;
                            if ((unsigned)tm < (unsigned)m_lim) acc_m[tm][i] += wt * dv[c];
                        }
                    }
                }
                for (int m = 0; m < m_lim; ++m) {
                    std::memcpy(out_f32 + (size_t)m * hidden_dim + r_start, acc_m[m], (size_t)n_rows * sizeof(float));
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        } else {
            while (true) {
                const int c_blk = slot.s2_next.fetch_add(1, std::memory_order_relaxed);
                if (c_blk >= s2_total) break;
                const int r_start = c_blk * 32;
                const int n_rows  = std::min(32, hidden_dim - r_start);
                for (int m = 0; m < batch_m; ++m) {
                    std::memset(out_f32 + (size_t)m * hidden_dim + r_start, 0, (size_t)n_rows * sizeof(float));
                }
                for (int e = 0; e < n_exp; ++e) {
                    const auto& task = slot.tasks_ptr[e];
                    const int nt = std::clamp((int)task.n_toks, 1, 8);
                    const uint8_t* d_base = task.down_ptr + (size_t)r_start * d_rb;
                    const block_q8_1* raw_iq[8];
                    CpuPackedQ8View   pi_views[8];
                    for (int c = 0; c < nt; ++c) {
                        raw_iq[c] = &inter_buf[e * (MAX_INTER_DIM / 32) + c * n_inter_blocks];
                        if (use_prepacked_inter) {
                            pi_views[c] = pi_buf[e * 8 + c].view();
                        } else {
                            pack_q8_vec_avxvnni(raw_iq[c], inter_dim, fb_iq[c].blks);
                            pi_views[c] = fb_iq[c].view();
                        }
                    }
                    float dv[8];
                    for (int i = 0; i < n_rows; ++i) {
                        if (i + 2 < n_rows) _mm_prefetch((const char*)(d_base + (size_t)(i + 2) * d_rb), _MM_HINT_T0);
                        cpu_mmvq_row_dot_multi_avxvnni(d_type, d_base + (size_t)i * d_rb, pi_views, raw_iq, inter_dim, nt, dv);
                        for (int c = 0; c < nt; ++c) {
                            const int tm = (task.n_toks > 1) ? task.multi_tok[c] : task.tok_idx;
                            const float wt = (task.n_toks > 1) ? task.multi_w[c] : task.weight;
                            if ((unsigned)tm < (unsigned)batch_m) {
                                out_f32[(size_t)tm * hidden_dim + r_start + i] += wt * dv[c];
                            }
                        }
                    }
                }
                slot.s2_done.fetch_add(1, std::memory_order_release);
            }
        }
    }
#endif

    void run_expert_stages(JobSlot& slot, int tid_slot) {
#if MOECHER_ENABLE_AVX512_VNNI
        if (has_avx512_vnni_) {
            run_expert_stages_avx512(slot, tid_slot);
            return;
        }
#endif
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
        if (has_avx_vnni_) {
            run_expert_stages_avxvnni(slot, tid_slot);
            return;
        }
#endif
        run_expert_stages_avx2(slot, tid_slot);
    }

    void run_memcpy_stage(JobSlot& slot, uint64_t expected_ep) {
        if (slot.slot_epoch.load(std::memory_order_acquire) != expected_ep) return;
        constexpr int SLICES_PER_TASK = 8;
        const int total_units = slot.memcpy_chunks;
        while (slot.s1_next.load(std::memory_order_relaxed) < total_units) {
            if (slot.slot_epoch.load(std::memory_order_acquire) != expected_ep) break;
            const int u = slot.s1_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= total_units) break;
            const int tidx  = u / SLICES_PER_TASK;
            const int slice = u % SLICES_PER_TASK;
            const auto& task = slot.memcpy_tasks[tidx];
            const size_t chunk_sz = ((task.nbytes + SLICES_PER_TASK - 1) / SLICES_PER_TASK + 63) & ~size_t(63);
            const size_t offset   = (size_t)slice * chunk_sz;
            if (offset < task.nbytes) {
                const size_t len = std::min(chunk_sz, task.nbytes - offset);
                std::memcpy(task.dst + offset, task.src + offset, len);
            }
            slot.s2_done.fetch_add(1, std::memory_order_release);
        }
    }

    void run_custom_for_stage(JobSlot& slot, uint64_t expected_ep) {
        if (slot.slot_epoch.load(std::memory_order_acquire) != expected_ep) return;
        const int total_units = slot.memcpy_chunks;
        auto fn = slot.custom_fn;
        void* ctx = slot.custom_ctx;
        while (slot.s1_next.load(std::memory_order_relaxed) < total_units) {
            if (slot.slot_epoch.load(std::memory_order_acquire) != expected_ep) break;
            const int u = slot.s1_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= total_units) break;
            fn(u, ctx);
            slot.s2_done.fetch_add(1, std::memory_order_release);
        }
    }

    void worker_loop(int tid_slot) {
        uint64_t last_ep = 0;
        uint32_t spin = 0;
        auto spin_start = std::chrono::steady_clock::now();
        while (!stop_.load(std::memory_order_relaxed)) {
            uint64_t ep = epoch_.load(std::memory_order_acquire);
            if (ep == last_ep) {
                _mm_pause();
                if ((++spin & 8191u) == 0u) {
                    const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - spin_start).count();
                    if (idle_ms >= 100) {
                        // Idle for >= 100 ms (past DFlash2 draft + inter-step gaps): park on condition variable (0% idle CPU)
                        sleeping_workers_.fetch_add(1, std::memory_order_release);
                        {
                            std::unique_lock<std::mutex> lk(cv_mtx_);
                            cv_.wait(lk, [&]() {
                                return stop_.load(std::memory_order_relaxed) ||
                                       epoch_.load(std::memory_order_acquire) != last_ep;
                            });
                        }
                        sleeping_workers_.fetch_sub(1, std::memory_order_release);
                        spin = 0;
                        spin_start = std::chrono::steady_clock::now();
                    }
                }
                continue;
            }
            spin = 0;
            spin_start = std::chrono::steady_clock::now();
            last_ep = ep;
            if (stop_.load(std::memory_order_relaxed)) break;

            JobSlot& slot = slots_[ep & (RING_SLOTS - 1)];
            if (slot.slot_epoch.load(std::memory_order_acquire) != ep) continue;
            if (slot.mode == Mode::COMPUTE_EXPERTS) {
                run_expert_stages(slot, tid_slot);
            } else if (slot.mode == Mode::MEMCPY_GATHER) {
                run_memcpy_stage(slot, ep);
            } else {
                run_custom_for_stage(slot, ep);
            }
        }
    }

    int n_threads_ = 1;
    bool has_avx512_vnni_ = false;
    bool has_avx_vnni_    = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int>      sleeping_workers_{0};
    std::mutex                        cv_mtx_;
    std::condition_variable           cv_;

    JobSlot                  slots_[RING_SLOTS];
    alignas(64) CpuPacked256Q8              packed256_x_[8];
    alignas(64) block_q8_1                  inter_q8_1_inline_[MAX_VERIFY_CPU_EXPERTS * (MAX_INTER_DIM / 32)];
    alignas(64) CpuPacked256Inter           packed256_inter_inline_[MAX_VERIFY_CPU_EXPERTS][8];
    alignas(64) CpuPacked256Q8              thread_px256_[32][8];
    std::unique_ptr<block_q8_1[]>           prefill_inter_q8_1_;
    std::unique_ptr<CpuPacked256Inter[]>    prefill_packed256_inter_;
    std::unique_ptr<CpuPacked256Hidden[]>   prefill_px256_;
    std::vector<int32_t>                    prefill_pack_tok_ids_;
    std::vector<uint16_t>                   prefill_task_px_idx_;
    std::vector<int16_t>                    prefill_tok_to_px_;
#if MOECHER_ENABLE_AVX512_VNNI
    alignas(64) Avx512PackedQ8              packed_x_[8];
    alignas(64) Avx512PackedInter           packed_inter_inline_[MAX_VERIFY_CPU_EXPERTS][8];
    alignas(64) Avx512PackedQ8              thread_px_[32][8];
    std::unique_ptr<Avx512PackedInter[]>    prefill_packed_inter_;
    std::unique_ptr<Avx512PackedHidden[]>   prefill_px_;
#endif
};

} // namespace cpu_moe
} // namespace moecher
