// cpu_backend.cpp — Standalone x86_64 AVX2/AVX-512 (and SIMDe) Pure-CPU Runtime, BLAS & Kernel Suite

#include "cpu_backend.h"
#include "cpu_moe_experts.hpp"
#include "igpu/x86_igpu.hpp"
#include "activations.cuh"
#include "vision_kernels.cuh"
#include "qwen4_kernels.cuh"
#include "qwen4_family_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#include <malloc.h>
#endif

namespace moecher_cpu {

using moecher::cpu_moe::CpuMoEExpertPool;
using moecher::cpu_moe::CpuExpertTaskDesc;
using moecher::cpu_moe::block_q8_1;
using moecher::cpu_moe::cpu_fp16_to_fp32;
using moecher::cpu_moe::cpu_fp32_to_fp16;
using moecher::cpu_moe::cpu_bf16_to_fp32;
using moecher::cpu_moe::cpu_mmvq_row_dot;
using moecher::cpu_moe::cpu_swiglu_and_q8_1_block32;
using moecher::cpu_moe::cpu_k_scale_min;

static std::atomic<size_t> g_allocated_bytes{0};

// ── Parallel Lambda Runner on Persistent CpuMoEExpertPool ─────────────────────

template <typename Fn>
static inline void cpu_parallel_for_chunks(int total_items, int chunk_size, Fn&& fn) {
    if (total_items <= 0) return;
    const int step = std::max(1, chunk_size);
    const int n_units = (total_items + step - 1) / step;
    if (n_units <= 1) {
        fn(0, total_items);
        return;
    }
    using FnVal = typename std::remove_reference<Fn>::type;
    struct Ctx {
        int total;
        int step;
        const FnVal* fn_ptr;
    } ctx{total_items, step, &fn};

    auto tramp = [](int unit, void* raw) {
        const Ctx* c = static_cast<const Ctx*>(raw);
        const int b = unit * c->step;
        const int e = std::min(c->total, b + c->step);
        if (b < e) (*c->fn_ptr)(b, e);
    };
    CpuMoEExpertPool::instance().parallel_for(n_units, tramp, &ctx);
}

// ── Fast Format Conversions & SIMD Dot Primitives ─────────────────────────────

static __forceinline float bf16_to_f32(__nv_bfloat16 b) {
    return b.to_float();
}

static __forceinline float u16_bf16_to_f32(uint16_t raw) {
    uint32_t u = ((uint32_t)raw) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static __forceinline uint16_t f32_to_u16_bf16(float f) {
    return __nv_bfloat16::from_float(f).__x;
}

static __forceinline __nv_bfloat16 f32_to_bf16(float f) {
    return __nv_bfloat16::from_float(f);
}

static __forceinline uint16_t read_u16_unaligned(const void* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static __forceinline uint32_t read_u32_unaligned(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static __forceinline float e8m0_to_f32(uint8_t val) {
    uint32_t u = ((uint32_t)val) << 23;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static __forceinline uint8_t f32_to_e8m0(float max_abs) {
    if (!(max_abs > 0.0f)) return 0;
    // MXFP4 max representable magnitude is 6.0
    float target = max_abs / 6.0f;
    uint32_t u;
    std::memcpy(&u, &target, sizeof(u));
    int exp = (int)((u >> 23) & 0xFFu);
    if ((u & 0x7FFFFFu) != 0 && exp < 254) exp += 1; // ceil power-of-two scale
    return (uint8_t)std::clamp(exp, 0, 254);
}

static __forceinline float fp8_e4m3_to_f32(uint8_t val) {
    uint32_t exp_mant = (uint32_t)(val & 0x7Fu);
    if (exp_mant == 0) return 0.0f;
    if (exp_mant < 8) {
        float f = (float)exp_mant * (1.0f / 512.0f);
        return (val & 0x80u) ? -f : f;
    }
    uint32_t sign = (uint32_t)(val & 0x80u) << 24;
    uint32_t body = (exp_mant << 20) + 0x3C000000u;
    uint32_t bits = sign | body;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static __forceinline uint8_t f32_to_fp8_e4m3(float val) {
    uint32_t u;
    std::memcpy(&u, &val, sizeof(u));
    uint32_t sign = (u >> 24) & 0x80u;
    u &= 0x7FFFFFFFu;
    if (u == 0) return (uint8_t)sign;
    u += (1u << 19);
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = (u >> 20) & 0x7u;
    if (exp >= 15) return (uint8_t)(sign | 0x7Eu);
    if (exp <= 0) {
        if (exp < -3) return (uint8_t)sign;
        mant = ((u & 0x007FFFFFu) | 0x00800000u) >> (21 - exp);
        return (uint8_t)(sign | mant);
    }
    return (uint8_t)(sign | ((uint32_t)exp << 3) | mant);
}

static constexpr float kFp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static __forceinline float fp4_e2m1_to_f32(uint8_t nib) {
    return kFp4Lut[nib & 0x0Fu];
}

static __forceinline uint8_t f32_to_fp4_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 0x08u : 0x00u;
    float a = std::fabs(v);
    uint8_t mag = 0;
    if      (a < 0.25f) mag = 0;
    else if (a < 0.75f) mag = 1;
    else if (a < 1.25f) mag = 2;
    else if (a < 1.75f) mag = 3;
    else if (a < 2.50f) mag = 4;
    else if (a < 3.50f) mag = 5;
    else if (a < 5.00f) mag = 6;
    else                mag = 7;
    return (uint8_t)(sign | mag);
}

static __forceinline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static __forceinline void bf16_to_f32_vec_avx2(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i bf8 = _mm_loadu_si128((const __m128i*)(src + i));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
    }
    for (; i < n; ++i) dst[i] = u16_bf16_to_f32(src[i]);
}

static __forceinline void f32_to_bf16_vec(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = f32_to_u16_bf16(src[i]);
}

static __forceinline float dot_f32_avx2(const float* __restrict__ a, const float* __restrict__ b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static __forceinline float dot_bf16_f32_avx2(const uint16_t* __restrict__ w_bf16, const float* __restrict__ x_f32, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i b0 = _mm_loadu_si128((const __m128i*)(w_bf16 + i + 0));
        __m128i b1 = _mm_loadu_si128((const __m128i*)(w_bf16 + i + 8));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_f32 + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_f32 + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    float s = hsum256_ps(acc0);
    for (; i < n; ++i) s += u16_bf16_to_f32(w_bf16[i]) * x_f32[i];
    return s;
}

// 1x4 / 1x2 / 1x1 Multi-Token Register-Tiled FP32, BF16, and FP16 Row-Dot Kernels
static inline void dot_f32_multi_avx2(
    const float* __restrict__ w,
    const float* __restrict__ x_base,
    size_t x_stride,
    int n,
    int n_toks,
    float* __restrict__ out_dots)
{
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        const float* x0 = x_base + (size_t)(t + 0) * x_stride;
        const float* x1 = x_base + (size_t)(t + 1) * x_stride;
        const float* x2 = x_base + (size_t)(t + 2) * x_stride;
        const float* x3 = x_base + (size_t)(t + 3) * x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 w0 = _mm256_loadu_ps(w + i + 0);
            const __m256 w1 = _mm256_loadu_ps(w + i + 8);
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + i + 0), a0));
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + i + 0), a1));
            a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + i + 0), a2));
            a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + i + 0), a3));
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < n; ++i) {
            const float wi = w[i];
            s0 += wi * x0[i]; s1 += wi * x1[i]; s2 += wi * x2[i]; s3 += wi * x3[i];
        }
        out_dots[t + 0] = s0; out_dots[t + 1] = s1; out_dots[t + 2] = s2; out_dots[t + 3] = s3;
    }
    for (; t < n_toks; ++t) {
        out_dots[t] = dot_f32_avx2(w, x_base + (size_t)t * x_stride, n);
    }
}

static inline void dot_bf16_f32_multi_avx2(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_base,
    size_t x_stride,
    int n,
    int n_toks,
    float* __restrict__ out_dots)
{
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        const float* x0 = x_base + (size_t)(t + 0) * x_stride;
        const float* x1 = x_base + (size_t)(t + 1) * x_stride;
        const float* x2 = x_base + (size_t)(t + 2) * x_stride;
        const float* x3 = x_base + (size_t)(t + 3) * x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w_bf16 + i + 0))), 16));
            const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w_bf16 + i + 8))), 16));
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + i + 0), a0));
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + i + 0), a1));
            a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + i + 0), a2));
            a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + i + 0), a3));
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < n; ++i) {
            const float wi = u16_bf16_to_f32(w_bf16[i]);
            s0 += wi * x0[i]; s1 += wi * x1[i]; s2 += wi * x2[i]; s3 += wi * x3[i];
        }
        out_dots[t + 0] = s0; out_dots[t + 1] = s1; out_dots[t + 2] = s2; out_dots[t + 3] = s3;
    }
    for (; t < n_toks; ++t) {
        out_dots[t] = dot_bf16_f32_avx2(w_bf16, x_base + (size_t)t * x_stride, n);
    }
}

static inline void dot_f16_f32_multi_avx2(
    const uint16_t* __restrict__ w_f16,
    const float* __restrict__ x_base,
    size_t x_stride,
    int n,
    int n_toks,
    float* __restrict__ out_dots)
{
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        const float* x0 = x_base + (size_t)(t + 0) * x_stride;
        const float* x1 = x_base + (size_t)(t + 1) * x_stride;
        const float* x2 = x_base + (size_t)(t + 2) * x_stride;
        const float* x3 = x_base + (size_t)(t + 3) * x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w_f16 + i + 0)));
            const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w_f16 + i + 8)));
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + i + 0), a0));
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + i + 0), a1));
            a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + i + 0), a2));
            a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + i + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + i + 0), a3));
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < n; ++i) {
            const float wi = cpu_fp16_to_fp32(w_f16[i]);
            s0 += wi * x0[i]; s1 += wi * x1[i]; s2 += wi * x2[i]; s3 += wi * x3[i];
        }
        out_dots[t + 0] = s0; out_dots[t + 1] = s1; out_dots[t + 2] = s2; out_dots[t + 3] = s3;
    }
    for (; t < n_toks; ++t) {
        const float* xt = x_base + (size_t)t * x_stride;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w_f16 + i))), _mm256_loadu_ps(xt + i), acc);
        }
        float s = hsum256_ps(acc);
        for (; i < n; ++i) s += cpu_fp16_to_fp32(w_f16[i]) * xt[i];
        out_dots[t] = s;
    }
}

static __forceinline float dot_bf16_bf16_avx2(const uint16_t* __restrict__ a_bf16, const uint16_t* __restrict__ b_bf16, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a_bf16 + i + 0))), 16));
        __m256 b0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b_bf16 + i + 0))), 16));
        __m256 a1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a_bf16 + i + 8))), 16));
        __m256 b1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b_bf16 + i + 8))), 16));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    float s = hsum256_ps(acc0);
    for (; i < n; ++i) s += u16_bf16_to_f32(a_bf16[i]) * u16_bf16_to_f32(b_bf16[i]);
    return s;
}

// Fast AVX2 FP4 E2M1 16-weight (8-byte) dot product using exact 2*E2M1 int8 PSHUFB LUT
static __forceinline float dot_fp4_16_f32_avx2(const uint8_t* __restrict__ w8, const float* __restrict__ x16) {
    alignas(16) static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m128i lut = _mm_load_si128((const __m128i*)kLut2x);
    const __m128i raw = _mm_loadl_epi64((const __m128i*)w8); // 8 bytes = 16 nibbles
    const __m128i lo_nib = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    // Interleave even (lo_nib) and odd (hi_nib) weights into [w0, w1, ..., w15]
    const __m128i nib16 = _mm_unpacklo_epi8(lo_nib, hi_nib);
    const __m128i w_s8  = _mm_shuffle_epi8(lut, nib16);
    const __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_s8));
    const __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_s8, 8)));
    __m256 acc = _mm256_mul_ps(wf0, _mm256_loadu_ps(x16 + 0));
    acc = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x16 + 8), acc);
    return 0.5f * hsum256_ps(acc);
}

// ── AVX2 FP32 / BF16 -> block_q8_1 Quantizers ────────────────────────────────

static inline void quantize_f32_to_q8_1_row(const float* __restrict__ x, block_q8_1* __restrict__ y, int K) {
    const int nb = K / 32;
    const __m256 vsign_msk = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax_f16  = _mm256_set1_ps( 65504.0f);
    const __m256 vmin_f16  = _mm256_set1_ps(-65504.0f);

    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        __m256 vmax = _mm256_setzero_ps();
        __m256 vsum = _mm256_setzero_ps();
        __m256 v[4];
        for (int g = 0; g < 4; ++g) {
            __m256 h = _mm256_loadu_ps(xb + g * 8);
            const __m256 finite_msk = _mm256_cmp_ps(h, h, _CMP_ORD_Q);
            h = _mm256_and_ps(h, finite_msk);
            h = _mm256_min_ps(vmax_f16, _mm256_max_ps(vmin_f16, h));
            v[g] = h;
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(h, vsign_msk));
            vsum = _mm256_add_ps(vsum, h);
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const float sum  = hsum256_ps(vsum);

        if (amax == 0.0f) {
            std::memset(y[b].qs, 0, 32);
            y[b].data.data.d = 0;
            y[b].data.data.s = 0;
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const __m256 vinv_d = _mm256_set1_ps(127.0f / amax);
        for (int g = 0; g < 4; g += 2) {
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v[g + 0], vinv_d));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v[g + 1], vinv_d));
            const __m256i p16 = _mm256_packs_epi32(i0, i1);
            const __m256i p16_ord = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
            const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16_ord), _mm256_extracti128_si256(p16_ord, 1));
            _mm_storeu_si128((__m128i*)(y[b].qs + g * 8), p8);
        }
        y[b].data.data.d = cpu_fp32_to_fp16(d);
        y[b].data.data.s = cpu_fp32_to_fp16(sum);
    }
}

static inline void quantize_bf16_to_q8_1_row(const uint16_t* __restrict__ x_bf16, block_q8_1* __restrict__ y, int K) {
    alignas(32) float tmp[32];
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        bf16_to_f32_vec_avx2(x_bf16 + b * 32, tmp, 32);
        quantize_f32_to_q8_1_row(tmp, y + b, 32);
    }
}

// ── Universal GGML Row Sizing & Element Dequantization ────────────────────────

static inline size_t ggml_row_bytes_cpu(int32_t ggml_type, int64_t n_cols) {
    switch (ggml_type) {
        case 0:  return (size_t)n_cols * 4;              // F32
        case 1:  return (size_t)n_cols * 2;              // F16
        case 2:  return (size_t)(n_cols / 32) * 18;      // Q4_0
        case 3:  return (size_t)(n_cols / 32) * 20;      // Q4_1
        case 6:  return (size_t)(n_cols / 32) * 22;      // Q5_0
        case 7:  return (size_t)(n_cols / 32) * 24;      // Q5_1
        case 8:  return (size_t)(n_cols / 32) * 34;      // Q8_0
        case 10: return (size_t)(n_cols / 256) * 84;     // Q2_K
        case 11: return (size_t)(n_cols / 256) * 110;    // Q3_K
        case 12: return (size_t)(n_cols / 256) * 144;    // Q4_K
        case 13: return (size_t)(n_cols / 256) * 176;    // Q5_K
        case 14: return (size_t)(n_cols / 256) * 210;    // Q6_K
        case 16: return (size_t)(n_cols / 256) * 66;     // IQ2_XXS
        case 17: return (size_t)(n_cols / 256) * 74;     // IQ2_XS
        case 18: return (size_t)(n_cols / 256) * 98;     // IQ3_XXS
        case 19: return (size_t)(n_cols / 256) * 50;     // IQ1_S
        case 20: return (size_t)(n_cols / 32) * 18;      // IQ4_NL
        case 21: return (size_t)(n_cols / 256) * 110;    // IQ3_S
        case 22: return (size_t)(n_cols / 256) * 82;     // IQ2_S
        case 23: return (size_t)(n_cols / 256) * 136;    // IQ4_XS
        case 29: return (size_t)(n_cols / 256) * 56;     // IQ1_M
        case 30: return (size_t)n_cols * 2;              // BF16
        case 40: return (size_t)(n_cols / 128) * 18;     // Q1_0
        case 42: return (size_t)(n_cols / 64) * 18;      // Q2_0
        default: return 0;
    }
}

// Extra row dot helpers for Q4_1 (3), Q5_0 (6), Q5_1 (7), IQ1_S (19), Q1_0 (40)
static inline float dequant_ggml_elem_cpu(int32_t ty, const uint8_t* row, int col) {
    using namespace moecher::cpu_moe::ggml_host;
    switch (ty) {
        case 0: {
            float v;
            std::memcpy(&v, row + (size_t)col * 4, 4);
            return v;
        }
        case 1:  return cpu_fp16_to_fp32(read_u16_unaligned(row + (size_t)col * 2));
        case 30: return u16_bf16_to_f32(read_u16_unaligned(row + (size_t)col * 2));
        case 2: { // Q4_0
            const uint8_t* blk = row + (size_t)(col / 32) * 18;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            int j = col & 31;
            uint8_t q = blk[2 + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            return d * (float)(nib - 8);
        }
        case 3: { // Q4_1
            const uint8_t* blk = row + (size_t)(col / 32) * 20;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            float m = cpu_fp16_to_fp32(read_u16_unaligned(blk + 2));
            int j = col & 31;
            uint8_t q = blk[4 + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            return d * (float)nib + m;
        }
        case 6: { // Q5_0
            const uint8_t* blk = row + (size_t)(col / 32) * 22;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            uint32_t qh = read_u32_unaligned(blk + 2);
            int j = col & 31;
            uint8_t q = blk[6 + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            int hb = (int)((qh >> j) & 1u) << 4;
            return d * (float)((nib | hb) - 16);
        }
        case 7: { // Q5_1
            const uint8_t* blk = row + (size_t)(col / 32) * 24;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            float m = cpu_fp16_to_fp32(read_u16_unaligned(blk + 2));
            uint32_t qh = read_u32_unaligned(blk + 4);
            int j = col & 31;
            uint8_t q = blk[8 + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            int hb = (int)((qh >> j) & 1u) << 4;
            return d * (float)(nib | hb) + m;
        }
        case 8: { // Q8_0
            const uint8_t* blk = row + (size_t)(col / 32) * 34;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            int8_t q = (int8_t)blk[2 + (col & 31)];
            return d * (float)q;
        }
        case 20: { // IQ4_NL
            const uint8_t* blk = row + (size_t)(col / 32) * 18;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            int j = col & 31;
            uint8_t q = blk[2 + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            return d * (float)kvalues_iq4nl[nib];
        }
        case 10: { // Q2_K
            const uint8_t* blk = row + (size_t)(col / 256) * 84;
            int idx = col & 255;
            int group = idx >> 4;
            int l = idx & 15;
            int q_base = ((group >> 3) << 5) + ((group & 1) << 4);
            int shift = ((group >> 1) & 3) << 1;
            uint8_t q = (blk[16 + q_base + l] >> shift) & 0x03u;
            uint8_t sc = blk[group];
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk + 80));
            float dmin = cpu_fp16_to_fp32(read_u16_unaligned(blk + 82));
            return d * (float)(sc & 0x0Fu) * (float)q - dmin * (float)(sc >> 4);
        }
        case 11: { // Q3_K
            const block_q3_K* bq3 = (const block_q3_K*)(row + (size_t)(col / 256) * 110);
            float d = cpu_fp16_to_fp32(bq3->d);
            uint32_t aux[4];
            std::memcpy(aux, bq3->scales, 12);
            uint32_t tmp = aux[2];
            const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
            aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
            const int8_t* sc = (const int8_t*)aux;
            int idx = col & 255;
            int half_idx = idx >> 7;
            int rem = idx & 127;
            int l = rem >> 5;
            int pos = rem & 31;
            int is = 8 * half_idx + 2 * l + (pos >> 4);
            int shift = 2 * l;
            uint8_t mbit = (uint8_t)(1u << (4 * half_idx + l));
            int qv = ((bq3->qs[32 * half_idx + pos] >> shift) & 3) - ((bq3->hmask[pos] & mbit) ? 0 : 4);
            return d * (float)((int)sc[is] - 32) * (float)qv;
        }
        case 12: { // Q4_K
            const block_q4_K* bq4 = (const block_q4_K*)(row + (size_t)(col / 256) * 144);
            float d = cpu_fp16_to_fp32(bq4->data.data.d);
            float m = cpu_fp16_to_fp32(bq4->data.data.dmin);
            int idx = col & 255;
            int j = idx >> 6; // 0..3 (64 weights each)
            int sub = (idx >> 5) & 1; // 0 or 1
            int l = idx & 31;
            uint16_t aux[2];
            cpu_k_scale_min(bq4->scales, 2 * j, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            uint8_t qbyte = bq4->qs[32 * j + l];
            int qv = sub ? (qbyte >> 4) : (qbyte & 0x0F);
            return d * (float)sc[sub] * (float)qv - m * (float)mn[sub];
        }
        case 13: { // Q5_K
            const block_q5_K* bq5 = (const block_q5_K*)(row + (size_t)(col / 256) * 176);
            float d = cpu_fp16_to_fp32(bq5->data.data.d);
            float m = cpu_fp16_to_fp32(bq5->data.data.dmin);
            int idx = col & 255;
            int j = idx >> 6;
            int sub = (idx >> 5) & 1;
            int l = idx & 31;
            uint16_t aux[2];
            cpu_k_scale_min(bq5->scales, 2 * j, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            uint8_t qbyte = bq5->qs[32 * j + l];
            int qv = (sub ? (qbyte >> 4) : (qbyte & 0x0F)) | (((bq5->qh[l] >> (2 * j + sub)) & 1) << 4);
            return d * (float)sc[sub] * (float)qv - m * (float)mn[sub];
        }
        case 14: { // Q6_K
            const block_q6_K* bq6 = (const block_q6_K*)(row + (size_t)(col / 256) * 210);
            float d = cpu_fp16_to_fp32(bq6->d);
            int idx = col & 255;
            int half_idx = idx >> 7;
            int rem = idx & 127;
            int b = rem >> 5; // 0..3
            int l = rem & 31;
            const uint8_t* ql = bq6->ql + 64 * half_idx;
            const uint8_t* qh = bq6->qh + 32 * half_idx;
            const int8_t*  sc = bq6->scales + 8 * half_idx;
            uint8_t ql_b = ql[(b & 1) * 32 + l];
            int lo4 = (b >= 2) ? (ql_b >> 4) : (ql_b & 0x0F);
            int hi2 = (qh[l] >> (2 * b)) & 0x03;
            int qv = (lo4 | (hi2 << 4)) - 32;
            return d * (float)sc[2 * b + (l >> 4)] * (float)qv;
        }
        case 16: { // IQ2_XXS
            const moecher::cpu_moe::ggml_host::block_iq2_xxs* bq2 = (const moecher::cpu_moe::ggml_host::block_iq2_xxs*)(row + (size_t)(col / 256) * 66);
            float d = cpu_fp16_to_fp32(bq2->d);
            int idx = col & 255;
            int b = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 3;
            int j = lane & 7;
            const uint8_t* aux8 = (const uint8_t*)(bq2->qs + 4 * b);
            uint32_t aux32 = read_u32_unaligned(bq2->qs + 4 * b + 2);
            uint64_t gv = iq2xxs_grid[aux8[l]];
            uint64_t sv = ksigns64[(aux32 >> (7 * l)) & 0x7Fu];
            float sgn = ((sv >> (8 * j)) & 0x80ULL) ? -1.0f : 1.0f;
            float ls = (float)((aux32 >> 27) | 1u) * 0.125f;
            return d * ls * (float)((gv >> (8 * j)) & 0xFFULL) * sgn;
        }
        case 17: { // IQ2_XS
            const block_iq2_xs* bq2 = (const block_iq2_xs*)(row + (size_t)(col / 256) * 74);
            float d = cpu_fp16_to_fp32(bq2->d);
            int idx = col & 255;
            int b = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 3;
            int j = lane & 7;
            uint16_t q2 = bq2->qs[4 * b + l];
            int ls = (lane < 16) ? (bq2->scales[b] & 0x0F) : (bq2->scales[b] >> 4);
            uint64_t gv = iq2xs_grid[q2 & 0x1FFu];
            uint64_t sv = ksigns64[q2 >> 9];
            float sgn = ((sv >> (8 * j)) & 0x80ULL) ? -1.0f : 1.0f;
            return d * (0.25f * ((float)ls + 0.5f)) * (float)((gv >> (8 * j)) & 0xFFULL) * sgn;
        }
        case 22: { // IQ2_S
            const block_iq2_s* bq2 = (const block_iq2_s*)(row + (size_t)(col / 256) * 82);
            float d = cpu_fp16_to_fp32(bq2->d);
            int idx = col & 255;
            int b = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 3;
            int j = lane & 7;
            int qh = bq2->qh[b];
            uint16_t g_idx = (uint16_t)bq2->qs[4 * b + l] | (uint16_t)((qh << (8 - 2 * l)) & 0x300);
            uint32_t signs32 = read_u32_unaligned(bq2->qs + 32 + 4 * b);
            int ls = (lane < 16) ? (bq2->scales[b] & 0x0F) : (bq2->scales[b] >> 4);
            uint64_t gv = iq2s_grid[g_idx];
            float sgn = ((signs32 >> lane) & 1u) ? -1.0f : 1.0f;
            return d * (0.25f * ((float)ls + 0.5f)) * (float)((gv >> (8 * j)) & 0xFFULL) * sgn;
        }
        case 18: { // IQ3_XXS
            const block_iq3_xxs* bq3 = (const block_iq3_xxs*)(row + (size_t)(col / 256) * 98);
            float d = cpu_fp16_to_fp32(bq3->d);
            int idx = col & 255;
            int b = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 2; // 0..7
            int j = lane & 3;
            uint32_t aux32 = read_u32_unaligned(bq3->qs + 64 + 4 * b);
            uint32_t gv = iq3xxs_grid[bq3->qs[8 * b + l]];
            uint64_t sv = ksigns64[(aux32 >> (7 * (lane >> 3))) & 0x7Fu];
            float sgn = ((sv >> (8 * (lane & 7))) & 0x80ULL) ? -1.0f : 1.0f;
            float ls = 0.5f * ((float)(aux32 >> 28) + 0.5f);
            return d * ls * (float)((gv >> (8 * j)) & 0xFFu) * sgn;
        }
        case 21: { // IQ3_S
            const block_iq3_s* bq3 = (const block_iq3_s*)(row + (size_t)(col / 256) * 110);
            float d = cpu_fp16_to_fp32(bq3->d);
            int idx = col & 255;
            int b = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 2;
            int j = lane & 3;
            int qh = bq3->qh[b];
            uint16_t g_idx = (uint16_t)bq3->qs[8 * b + l] | (uint16_t)((qh << (8 - l)) & 0x100);
            uint32_t signs32 = read_u32_unaligned(bq3->signs + 4 * b);
            uint32_t gv = iq3s_grid[g_idx];
            float sgn = ((signs32 >> lane) & 1u) ? -1.0f : 1.0f;
            float ls = (float)(1 + 2 * ((bq3->scales[b / 2] >> ((b & 1) * 4)) & 0x0F));
            return d * ls * (float)((gv >> (8 * j)) & 0xFFu) * sgn;
        }
        case 23: { // IQ4_XS
            const block_iq4_xs* bq4 = (const block_iq4_xs*)(row + (size_t)(col / 256) * 136);
            float d = cpu_fp16_to_fp32(bq4->d);
            int idx = col & 255;
            int b = idx >> 5;
            int j = idx & 31;
            int iqs = 4 * b;
            int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
            uint8_t q = bq4->qs[16 * b + (j & 15)];
            int nib = (j < 16) ? (q & 0x0F) : (q >> 4);
            return d * (float)(ls - 32) * (float)kvalues_iq4nl[nib];
        }
        case 29: { // IQ1_M
            const block_iq1_m* bq1 = (const block_iq1_m*)(row + (size_t)(col / 256) * 56);
            const uint16_t* sc = (const uint16_t*)bq1->scales;
            uint16_t u16_s = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
            float d = cpu_fp16_to_fp32(u16_s);
            int idx = col & 255;
            int iqs = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 3;
            int j = lane & 7;
            uint8_t qh_byte = bq1->qh[2 * iqs + (l >> 1)];
            int qhl = (qh_byte >> ((l & 1) * 4)) & 0x0F;
            uint64_t gv = iq1s_grid[bq1->qs[4 * iqs + l] | ((qhl & 0x07) << 8)];
            int8_t g_elem = (int8_t)((gv >> (8 * j)) & 0xFFULL);
            float delta = (qhl & 0x08) ? -0.125f : 0.125f;
            int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
            int sub_sc = 2 * ((tmp >> (3 * (lane >> 4))) & 0x07) + 1;
            return d * (float)sub_sc * ((float)g_elem + delta);
        }
        case 19: { // IQ1_S
            const uint8_t* blk = row + (size_t)(col / 256) * 50;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            const uint8_t* qs = blk + 2;
            const uint16_t* qh = (const uint16_t*)(blk + 34);
            int idx = col & 255;
            int iqs = idx >> 5;
            int lane = idx & 31;
            int l = lane >> 3;
            int j = lane & 7;
            uint16_t h16 = read_u16_unaligned(&qh[iqs]);
            uint64_t gv = iq1s_grid[qs[4 * iqs + l] | (((h16 >> (3 * l)) & 0x07) << 8)];
            int8_t g_elem = (int8_t)((gv >> (8 * j)) & 0xFFULL);
            float delta = (h16 & 0x8000u) ? -0.125f : 0.125f;
            float ls = (float)(2 * ((h16 >> 12) & 0x07) + 1);
            return d * ls * ((float)g_elem + delta);
        }
        case 40: { // Q1_0 (128 weights = 2B fp16 d + 16B bitmask)
            const uint8_t* blk = row + (size_t)(col / 128) * 18;
            float d = cpu_fp16_to_fp32(read_u16_unaligned(blk));
            int idx = col & 127;
            uint8_t byte_v = blk[2 + (idx >> 3)];
            return ((byte_v >> (idx & 7)) & 1u) ? d : -d;
        }
        case 42: { // Q2_0 (64 weights = 2B fp16 d + 16B 2-bit)
            const block_q2_0* bq2 = (const block_q2_0*)(row + (size_t)(col / 64) * 18);
            float d = cpu_fp16_to_fp32(bq2->d);
            int idx = col & 63;
            int iqs = idx >> 5;
            int rem = idx & 31;
            uint8_t q = bq2->qs[iqs * 8 + (rem & 7)];
            int v = ((q >> (2 * (rem >> 3))) & 0x03) - 1;
            return d * (float)v;
        }
        default:
            return 0.0f;
    }
}

static inline void dequant_ggml_row_to_f32_cpu(int32_t ty, const uint8_t* row, float* dst, int n_cols) {
    if (ty == 0) {
        std::memcpy(dst, row, (size_t)n_cols * sizeof(float));
        return;
    }
    if (ty == 30) {
        bf16_to_f32_vec_avx2((const uint16_t*)row, dst, n_cols);
        return;
    }
    if (ty == 1) {
        const uint16_t* h = (const uint16_t*)row;
        int i = 0;
        for (; i + 8 <= n_cols; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(h + i))));
        }
        for (; i < n_cols; ++i) dst[i] = cpu_fp16_to_fp32(h[i]);
        return;
    }
    for (int c = 0; c < n_cols; ++c) {
        dst[c] = dequant_ggml_elem_cpu(ty, row, c);
    }
}

static inline float cpu_mmvq_row_dot_any(int32_t ty, const uint8_t* row, const block_q8_1* x_q8, const float* x_f32, int K) {
    switch (ty) {
        case 42: case 29: case 16: case 17: case 22: case 18: case 21:
        case 20: case 23: case 10: case 11: case 12: case 13: case 14:
        case 2:  case 8:  case 1:  case 30: case 0:
            if (x_q8 && (K % 32) == 0) {
                const bool need_256 = (ty == 10 || ty == 11 || ty == 12 || ty == 13 || ty == 14 ||
                                       ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 23 || ty == 29);
                const bool need_64  = (ty == 42);
                if ((!need_256 || (K % 256) == 0) && (!need_64 || (K % 64) == 0)) {
                    if (ty == 0 && x_f32)  return dot_f32_avx2((const float*)row, x_f32, K);
                    if (ty == 30 && x_f32) return dot_bf16_f32_avx2((const uint16_t*)row, x_f32, K);
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
                    if (CpuMoEExpertPool::instance().has_avx_vnni()) {
                        return moecher::cpu_moe::cpu_mmvq_row_dot_avxvnni(ty, row, x_q8, K);
                    }
#endif
                    return cpu_mmvq_row_dot(ty, row, x_q8, K);
                }
            }
            break;
        default:
            break;
    }
    // Fallback exact element-wise dot product for uncommon types (Q4_1, Q5_0, Q5_1, IQ1_S, Q1_0) or unaligned K
    float s = 0.0f;
    if (x_f32) {
        for (int c = 0; c < K; ++c) s += dequant_ggml_elem_cpu(ty, row, c) * x_f32[c];
    } else if (x_q8) {
        for (int b = 0; b < K / 32; ++b) {
            float d8 = cpu_fp16_to_fp32(x_q8[b].data.data.d);
            for (int j = 0; j < 32; ++j) {
                s += dequant_ggml_elem_cpu(ty, row, b * 32 + j) * (d8 * (float)x_q8[b].qs[j]);
            }
        }
    }
    return s;
}

// Multithreaded M x N x K Quantized Projection (Y[m, N] = X[m, K] * W[N, K]^T)
// Uses AVX-512 VNNI when detected at runtime, or AVX2 + FMA + F16C across CpuMoEExpertPool threads!
static inline void cpu_project_ggml_batchM(
    int32_t w_type,
    const void* W,
    const float* X_f32,          // optional [M, K] FP32
    const block_q8_1* X_q8_in,   // optional [M, K/32] Q8_1
    float* Y,                    // [M, N] FP32
    int N,
    int K,
    int M,
    bool accum = false,
    float alpha = 1.0f)
{
    if (N <= 0 || K <= 0 || M <= 0 || !W || !Y) return;
    const size_t rb = ggml_row_bytes_cpu(w_type, K);
    if (rb == 0) return;

    auto& igpu = moecher::x86_igpu::X86IntegratedGpu::instance();
    int n_igpu = igpu.plan_split_rows(w_type, M, N, K);

    // Fast Path A: Dense F32 / BF16 / F16 weights with 1x4 register-tiled FMA + L2 M-blocking (+ optional async iGPU split)
    if (X_f32 && (w_type == 0 || w_type == 30 || w_type == 1)) {
        std::unique_lock<std::mutex> igpu_lk;
        if (n_igpu > 0) {
            if (!igpu.submit_project_rows_async(igpu_lk, w_type, W, 0, n_igpu, rb, X_f32, nullptr, M, K)) {
                n_igpu = 0;
            }
        }
        const int N_cpu = N - n_igpu;
        if (N_cpu > 0) {
            const int grain = (N_cpu >= 4096) ? 64 : ((N_cpu >= 256) ? 16 : 4);
            cpu_parallel_for_chunks(N_cpu, grain, [&](int rel0, int rel1) {
                const int r0 = n_igpu + rel0;
                const int r1 = n_igpu + rel1;
                float dots[32];
                for (int m_blk = 0; m_blk < M; m_blk += 32) {
                    const int sub_m = std::min(32, M - m_blk);
                    const float* x_sub = X_f32 + (size_t)m_blk * K;
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t* w_row = (const uint8_t*)W + (size_t)r * rb;
                        if (r + 2 < r1) _mm_prefetch((const char*)(w_row + 2 * rb), _MM_HINT_T0);
                        if (w_type == 0)       dot_f32_multi_avx2((const float*)w_row, x_sub, (size_t)K, K, sub_m, dots);
                        else if (w_type == 30) dot_bf16_f32_multi_avx2((const uint16_t*)w_row, x_sub, (size_t)K, K, sub_m, dots);
                        else                   dot_f16_f32_multi_avx2((const uint16_t*)w_row, x_sub, (size_t)K, K, sub_m, dots);
                        for (int m = 0; m < sub_m; ++m) {
                            const float v = dots[m] * alpha;
                            if (accum) Y[(size_t)(m_blk + m) * N + r] += v;
                            else       Y[(size_t)(m_blk + m) * N + r]  = v;
                        }
                    }
                }
            });
        }
        if (n_igpu > 0) {
            igpu.wait_and_commit_rows(igpu_lk, Y, 0, n_igpu, N, M, accum, alpha);
        }
        return;
    }

    const int x_blks = K / 32;
    std::vector<block_q8_1> local_q8;
    const block_q8_1* X_q8 = X_q8_in;
    if (!X_q8 && X_f32 && w_type != 0 && w_type != 30 && (K % 32) == 0) {
        local_q8.resize((size_t)M * (size_t)x_blks);
        cpu_parallel_for_chunks(M, 8, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                quantize_f32_to_q8_1_row(X_f32 + (size_t)m * K, local_q8.data() + (size_t)m * x_blks, K);
            }
        });
        X_q8 = local_q8.data();
    }

    // Launch iGPU slice [0 .. n_igpu) immediately so EU hardware runs in parallel with CPU Q8 VNNI packing & [n_igpu .. N) rows
    std::unique_lock<std::mutex> igpu_lk;
    if (n_igpu > 0) {
        if (!X_q8 || !igpu.submit_project_rows_async(igpu_lk, w_type, W, 0, n_igpu, rb, X_f32, X_q8, M, K)) {
            n_igpu = 0;
        }
    }
    const int N_cpu = N - n_igpu;
    if (N_cpu <= 0) {
        if (n_igpu > 0) {
            igpu.wait_and_commit_rows(igpu_lk, Y, 0, n_igpu, N, M, accum, alpha);
        }
        return;
    }

    bool cpu_done = false;
#if MOECHER_ENABLE_AVX512_VNNI
    const bool need_256_avx512 = (w_type == 12 || w_type == 17 || w_type == 18 || w_type == 21 ||
                                  w_type == 22 || w_type == 23 || w_type == 29);
    const bool can_avx512 = CpuMoEExpertPool::instance().has_avx512_vnni() &&
                            X_q8 != nullptr && (K % 64) == 0 && (!need_256_avx512 || (K % 256) == 0) && K <= 16384 &&
                            (w_type == 2  || w_type == 8  || w_type == 12 || w_type == 17 ||
                             w_type == 18 || w_type == 20 || w_type == 21 || w_type == 22 ||
                             w_type == 23 || w_type == 29 || w_type == 42);
    if (can_avx512) {
        using moecher::cpu_moe::Avx512PackedQ8;
        std::vector<Avx512PackedQ8> packed((size_t)M);
        cpu_parallel_for_chunks(M, 4, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                moecher::cpu_moe::avx512_pack_q8_vec(X_q8 + (size_t)m * x_blks, K, packed[m]);
            }
        });
        std::vector<const Avx512PackedQ8*> px_ptrs((size_t)M);
        std::vector<const block_q8_1*> rx_ptrs((size_t)M);
        for (int m = 0; m < M; ++m) {
            px_ptrs[m] = &packed[m];
            rx_ptrs[m] = X_q8 + (size_t)m * x_blks;
        }
        const int grain = (N_cpu >= 4096) ? 64 : ((N_cpu >= 512) ? 16 : 8);
        cpu_parallel_for_chunks(N_cpu, grain, [&](int rel0, int rel1) {
            const int r0 = n_igpu + rel0;
            const int r1 = n_igpu + rel1;
            float dots[32];
            for (int m_blk = 0; m_blk < M; m_blk += 32) {
                const int sub_m = std::min(32, M - m_blk);
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* w_row = (const uint8_t*)W + (size_t)r * rb;
                    if (r + 2 < r1) _mm_prefetch((const char*)(w_row + 2 * rb), _MM_HINT_T0);
                    moecher::cpu_moe::cpu_mmvq_row_dot_multi_avx512(
                        w_type, w_row, px_ptrs.data() + m_blk, rx_ptrs.data() + m_blk, K, sub_m, dots);
                    for (int m = 0; m < sub_m; ++m) {
                        const float v = dots[m] * alpha;
                        if (accum) Y[(size_t)(m_blk + m) * N + r] += v;
                        else       Y[(size_t)(m_blk + m) * N + r]  = v;
                    }
                }
            }
        });
        cpu_done = true;
    }
#endif

    // Fast Path C: 256-bit AVX-VNNI ({vex} vpdpbusd) & AVX2 1x4/1x2/1x1 Multi-Token Tiled Path
    // Covers all 16 quantized GGML/GSQ formats with pre-packed Q8_1 activations + L2 32-token M-blocking!
    const bool need_256_q = (w_type == 10 || w_type == 11 || w_type == 12 || w_type == 13 || w_type == 14 ||
                             w_type == 16 || w_type == 17 || w_type == 18 || w_type == 21 || w_type == 22 ||
                             w_type == 23 || w_type == 29);
    const bool need_64_q  = (w_type == 42);
    const bool can_tiled_256 = !cpu_done && (X_q8 != nullptr) && ((K % 32) == 0) &&
                               (!need_256_q || (K % 256) == 0) && (!need_64_q || (K % 64) == 0) &&
                               (w_type == 2  || w_type == 8  || w_type == 10 || w_type == 11 ||
                                w_type == 12 || w_type == 13 || w_type == 14 || w_type == 16 ||
                                w_type == 17 || w_type == 18 || w_type == 20 || w_type == 21 ||
                                w_type == 22 || w_type == 23 || w_type == 29 || w_type == 42);
    if (can_tiled_256) {
        moecher::cpu_moe::CpuPackedQ8Arena arena;
        arena.prepare(M, x_blks);
        const bool use_vnni = CpuMoEExpertPool::instance().has_avx_vnni();
        cpu_parallel_for_chunks(M, 4, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const size_t off = (size_t)m * (size_t)x_blks;
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
                if (use_vnni) {
                    moecher::cpu_moe::pack_q8_vec_avxvnni(X_q8 + off, K, arena.blk_base + off);
                } else
#endif
                {
                    moecher::cpu_moe::pack_q8_vec_avx2(X_q8 + off, K, arena.blk_base + off);
                }
            }
        });

        std::vector<const block_q8_1*> rx_ptrs((size_t)M);
        for (int m = 0; m < M; ++m) rx_ptrs[m] = X_q8 + (size_t)m * x_blks;

        const int grain = (N_cpu >= 16384) ? 128 : ((N_cpu >= 2048) ? 32 : ((N_cpu >= 256) ? 16 : 8));
        cpu_parallel_for_chunks(N_cpu, grain, [&](int rel0, int rel1) {
            const int r0 = n_igpu + rel0;
            const int r1 = n_igpu + rel1;
            float dots[32];
            for (int m_blk = 0; m_blk < M; m_blk += 32) {
                const int sub_m = std::min(32, M - m_blk);
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* w_row = (const uint8_t*)W + (size_t)r * rb;
                    if (r + 2 < r1) _mm_prefetch((const char*)(w_row + 2 * rb), _MM_HINT_T0);
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
                    if (use_vnni) {
                        moecher::cpu_moe::cpu_mmvq_row_dot_multi_avxvnni(
                            w_type, w_row, arena.views.data() + m_blk, rx_ptrs.data() + m_blk, K, sub_m, dots);
                    } else
#endif
                    {
                        moecher::cpu_moe::cpu_mmvq_row_dot_multi_avx2(
                            w_type, w_row, arena.views.data() + m_blk, rx_ptrs.data() + m_blk, K, sub_m, dots);
                    }
                    for (int m = 0; m < sub_m; ++m) {
                        const float v = dots[m] * alpha;
                        if (accum) Y[(size_t)(m_blk + m) * N + r] += v;
                        else       Y[(size_t)(m_blk + m) * N + r]  = v;
                    }
                }
            }
        });
        cpu_done = true;
    }

    // Fallback path for uncommon formats (Q4_1, Q5_0, Q5_1, IQ1_S, Q1_0) or unaligned K
    if (!cpu_done) {
        const int grain = (N_cpu >= 16384) ? 128 : ((N_cpu >= 2048) ? 32 : ((N_cpu >= 256) ? 16 : 8));
        cpu_parallel_for_chunks(N_cpu, grain, [&](int rel0, int rel1) {
            const int r0 = n_igpu + rel0;
            const int r1 = n_igpu + rel1;
            for (int r = r0; r < r1; ++r) {
                const uint8_t* w_row = (const uint8_t*)W + (size_t)r * rb;
                for (int m = 0; m < M; ++m) {
                    const block_q8_1* xm_q8 = X_q8 ? (X_q8 + (size_t)m * x_blks) : nullptr;
                    const float*      xm_f  = X_f32 ? (X_f32 + (size_t)m * K) : nullptr;
                    float v = cpu_mmvq_row_dot_any(w_type, w_row, xm_q8, xm_f, K) * alpha;
                    if (accum) Y[(size_t)m * N + r] += v;
                    else       Y[(size_t)m * N + r]  = v;
                }
            }
        });
    }

    if (n_igpu > 0) {
        igpu.wait_and_commit_rows(igpu_lk, Y, 0, n_igpu, N, M, accum, alpha);
    }
}

} // namespace moecher_cpu

// ════════════════════════════════════════════════════════════════════════════════
//  Pure-CPU Runtime & cuBLAS C-API Implementation
// ════════════════════════════════════════════════════════════════════════════════

extern "C" {

void cpu_init() {
    (void)moecher::cpu_moe::CpuMoEExpertPool::instance();
    (void)moecher::x86_igpu::X86IntegratedGpu::instance().init();
}

void* cpu_malloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    // Use 4096-byte OS page alignment for buffers >= 64 KB so Intel UHD OpenCL CL_MEM_USE_HOST_PTR maps zero-copy
    const size_t align = (bytes >= 65536) ? 4096 : 64;
    const size_t body  = (align == 4096) ? ((bytes + 4095) & ~size_t(4095)) : bytes;
    const size_t total = align + body;
    void* raw = nullptr;
#if defined(_WIN32)
    raw = _aligned_malloc(total, align);
#else
    if (posix_memalign(&raw, align, total) != 0) raw = nullptr;
#endif
    if (!raw) return nullptr;
    uint8_t* user_ptr = static_cast<uint8_t*>(raw) + align;
    size_t* hdr = reinterpret_cast<size_t*>(user_ptr - 2 * sizeof(size_t));
    hdr[0] = bytes;
    hdr[1] = align;
    moecher_cpu::g_allocated_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return user_ptr;
}

void cpu_free(void* ptr) {
    if (!ptr) return;
    uint8_t* user_ptr = static_cast<uint8_t*>(ptr);
    const size_t* hdr = reinterpret_cast<const size_t*>(user_ptr - 2 * sizeof(size_t));
    const size_t bytes = hdr[0];
    const size_t align = hdr[1];
    uint8_t* raw = user_ptr - align;
    auto& igpu = moecher::x86_igpu::X86IntegratedGpu::instance();
    if (igpu.is_active()) {
        const size_t body = (align == 4096) ? ((bytes + 4095) & ~size_t(4095)) : bytes;
        igpu.notify_host_free(raw, align + body);
    }
    moecher_cpu::g_allocated_bytes.fetch_sub(bytes, std::memory_order_relaxed);
#if defined(_WIN32)
    _aligned_free(raw);
#else
    std::free(raw);
#endif
}

void cpu_memcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    (void)kind;
    if (dst && src && bytes > 0 && dst != src) {
        std::memcpy(dst, src, bytes);
    }
}

void cpu_memset(void* ptr, int value, size_t bytes) {
    if (ptr && bytes > 0) {
        std::memset(ptr, value, bytes);
    }
}

uint64_t cpu_now_ns() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

void cpu_get_mem_info(size_t* free_bytes, size_t* total_bytes) {
    size_t total = 16ULL * 1024 * 1024 * 1024;
    size_t avail = 12ULL * 1024 * 1024 * 1024;

#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    if (f.is_open()) {
        std::string key, unit;
        size_t val = 0;
        size_t mem_total_kb = 0, mem_avail_kb = 0, mem_free_kb = 0, cached_kb = 0;
        while (f >> key >> val) {
            std::getline(f, unit);
            if (key == "MemTotal:")      mem_total_kb = val;
            else if (key == "MemAvailable:") mem_avail_kb = val;
            else if (key == "MemFree:")  mem_free_kb  = val;
            else if (key == "Cached:")   cached_kb    = val;
        }
        if (mem_total_kb > 0) total = mem_total_kb * 1024ULL;
        if (mem_avail_kb > 0) avail = mem_avail_kb * 1024ULL;
        else if (mem_free_kb + cached_kb > 0) avail = (mem_free_kb + cached_kb) * 1024ULL;
    } else {
        long pages = sysconf(_SC_PHYS_PAGES);
        long psize = sysconf(_SC_PAGESIZE);
        if (pages > 0 && psize > 0) {
            total = (size_t)pages * (size_t)psize;
            size_t live = moecher_cpu::g_allocated_bytes.load(std::memory_order_relaxed);
            size_t cap = (size_t)((double)total * 0.88);
            avail = (cap > live) ? (cap - live) : 0;
        }
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
        total = (size_t)memsize;
    }
    size_t live = moecher_cpu::g_allocated_bytes.load(std::memory_order_relaxed);
    size_t cap  = (size_t)((double)total * 0.82);
    avail = (cap > live) ? (cap - live) : 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total = (size_t)ms.ullTotalPhys;
        avail = (size_t)ms.ullAvailPhys;
    }
#endif

    if (total_bytes) *total_bytes = total;
    if (free_bytes)  *free_bytes  = avail;
}

void cpu_get_device_properties(cudaDeviceProp* prop, int device) {
    (void)device;
    if (!prop) return;
    std::memset(prop, 0, sizeof(*prop));

    std::string brand = "x86_64 AVX2 CPU";
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0x80000000u, nullptr) >= 0x80000004u) {
        char buf[49];
        std::memset(buf, 0, sizeof(buf));
        unsigned int* p = reinterpret_cast<unsigned int*>(buf);
        __cpuid(0x80000002u, p[0], p[1], p[2], p[3]);
        __cpuid(0x80000003u, p[4], p[5], p[6], p[7]);
        __cpuid(0x80000004u, p[8], p[9], p[10], p[11]);
        std::string s(buf);
        size_t first = s.find_first_not_of(' ');
        if (first != std::string::npos) brand = s.substr(first);
    }
    (void)eax; (void)ebx; (void)ecx; (void)edx;
#elif defined(_MSC_VER) && defined(_M_X64)
    int info[4] = {0};
    __cpuid(info, 0x80000000);
    if ((unsigned int)info[0] >= 0x80000004u) {
        char buf[49] = {0};
        __cpuid((int*)(buf +  0), 0x80000002);
        __cpuid((int*)(buf + 16), 0x80000003);
        __cpuid((int*)(buf + 32), 0x80000004);
        std::string s(buf);
        size_t first = s.find_first_not_of(' ');
        if (first != std::string::npos) brand = s.substr(first);
    }
#elif defined(__APPLE__)
    char buf[128] = {0};
    size_t blen = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &blen, nullptr, 0) == 0 && buf[0]) {
        brand = std::string(buf) + " (Pure CPU SIMDe)";
    } else {
        brand = "Apple Silicon Pure-CPU (SIMDe AVX2)";
    }
#endif

    auto& pool = moecher::cpu_moe::CpuMoEExpertPool::instance();
#if defined(__x86_64__) || defined(_M_X64)
    if (pool.has_avx512_vnni())    brand += " [AVX-512 VNNI]";
    else if (pool.has_avx_vnni())  brand += " [AVX-VNNI]";
    else                           brand += " [AVX2+FMA]";
#endif
    std::string igpu_badge = moecher::x86_igpu::X86IntegratedGpu::instance().short_badge();
    std::snprintf(prop->name, sizeof(prop->name), "%s (%dT)%s", brand.c_str(), pool.num_threads(), igpu_badge.c_str());

    size_t free_b = 0, total_b = 0;
    cpu_get_mem_info(&free_b, &total_b);
    prop->totalGlobalMem    = total_b;
    prop->sharedMemPerBlock = 49152;
    prop->warpSize          = 32;
    prop->maxThreadsPerBlock = 1024;
    prop->major             = 8;
    prop->minor             = 0;
    prop->multiProcessorCount = pool.num_threads();
    prop->integrated        = 1;
    prop->canMapHostMemory  = 1;
}

struct CpuCublasHandle {
    cudaStream_t stream = nullptr;
};

cublasStatus_t cpu_cublas_create(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = (cublasHandle_t)(new CpuCublasHandle());
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cpu_cublas_destroy(cublasHandle_t handle) {
    if (handle && (uintptr_t)handle > 0x10) {
        delete (CpuCublasHandle*)handle;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cpu_cublas_set_stream(cublasHandle_t handle, cudaStream_t stream) {
    if (handle && (uintptr_t)handle > 0x10) {
        ((CpuCublasHandle*)handle)->stream = stream;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static inline float cpu_read_gemm_elem(const void* M, cudaDataType_t t, size_t idx) {
    if (t == CUDA_R_32F)  return ((const float*)M)[idx];
    if (t == CUDA_R_16BF) return moecher_cpu::u16_bf16_to_f32(((const uint16_t*)M)[idx]);
    if (t == CUDA_R_16F)  return moecher::cpu_moe::cpu_fp16_to_fp32(((const uint16_t*)M)[idx]);
    return moecher_cpu::fp8_e4m3_to_f32(((const uint8_t*)M)[idx]);
}

static inline void cpu_write_gemm_elem(void* M, cudaDataType_t t, size_t idx, float v) {
    if (t == CUDA_R_32F)       ((float*)M)[idx]    = v;
    else if (t == CUDA_R_16BF) ((uint16_t*)M)[idx] = moecher_cpu::f32_to_u16_bf16(v);
    else if (t == CUDA_R_16F)  ((uint16_t*)M)[idx] = moecher::cpu_moe::cpu_fp32_to_fp16(v);
    else                       ((uint8_t*)M)[idx]  = moecher_cpu::f32_to_fp8_e4m3(v);
}

cublasStatus_t cpu_gemm_ex(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda,
    const void* B, cudaDataType_t Btype, int ldb,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo)
{
    (void)handle; (void)computeType; (void)algo;
    if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
    const float alpha_f = alpha ? *(const float*)alpha : 1.0f;
    const float beta_f  = beta  ? *(const float*)beta  : 0.0f;

    // Fast Path 1: CUBLAS_OP_T x CUBLAS_OP_N (standard LLM & ViT dense row-major matmul: op(A)[i, p] = A[p + i*lda], op(B)[p, j] = B[p + j*ldb])
    if (transa != CUBLAS_OP_N && transb == CUBLAS_OP_N &&
        (Atype == CUDA_R_16BF || Atype == CUDA_R_32F) &&
        (Btype == CUDA_R_16BF || Btype == CUDA_R_32F))
    {
        // Pre-unpack B [k, n] to contiguous FP32 [n, k] so every row i of A does pure AVX2 FMA against B!
        std::vector<float> B_f((size_t)n * (size_t)k);
        for (int j = 0; j < n; ++j) {
            float* dst = B_f.data() + (size_t)j * k;
            if (Btype == CUDA_R_32F) {
                std::memcpy(dst, (const float*)B + (size_t)j * ldb, (size_t)k * sizeof(float));
            } else {
                moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)B + (size_t)j * ldb, dst, k);
            }
        }

        auto& igpu = moecher::x86_igpu::X86IntegratedGpu::instance();
        const int32_t w_type = (Atype == CUDA_R_32F) ? 0 : 30;
        const size_t a_row_bytes = (size_t)lda * ((Atype == CUDA_R_32F) ? sizeof(float) : sizeof(uint16_t));
        int m_igpu = (lda >= k) ? igpu.plan_split_rows(w_type, /*M=*/n, /*N=*/m, /*K=*/k) : 0;
        std::unique_lock<std::mutex> igpu_lk;
        if (m_igpu > 0) {
            if (!igpu.submit_project_rows_async(igpu_lk, w_type, A, 0, m_igpu, a_row_bytes, B_f.data(), nullptr, /*M=*/n, /*K=*/k)) {
                m_igpu = 0;
            }
        }

        const int m_cpu = m - m_igpu;
        if (m_cpu > 0) {
            const int grain = (m_cpu >= 2048) ? 32 : ((m_cpu >= 256) ? 16 : 8);
            const bool par = ((int64_t)m_cpu * n * k >= 65536);
            auto worker = [&](int rel0, int rel1) {
                const int i0 = m_igpu + rel0;
                const int i1 = m_igpu + rel1;
                float dots[32];
                for (int j_blk = 0; j_blk < n; j_blk += 32) {
                    const int sub_n = std::min(32, n - j_blk);
                    const float* b_sub = B_f.data() + (size_t)j_blk * k;
                    for (int i = i0; i < i1; ++i) {
                        if (Atype == CUDA_R_32F) {
                            moecher_cpu::dot_f32_multi_avx2((const float*)A + (size_t)i * lda, b_sub, (size_t)k, k, sub_n, dots);
                        } else {
                            moecher_cpu::dot_bf16_f32_multi_avx2((const uint16_t*)A + (size_t)i * lda, b_sub, (size_t)k, k, sub_n, dots);
                        }
                        for (int jj = 0; jj < sub_n; ++jj) {
                            const size_t c_idx = (size_t)i + (size_t)(j_blk + jj) * ldc;
                            float res = alpha_f * dots[jj];
                            if (beta_f != 0.0f) res += beta_f * cpu_read_gemm_elem(C, Ctype, c_idx);
                            cpu_write_gemm_elem(C, Ctype, c_idx, res);
                        }
                    }
                }
            };
            if (par) moecher_cpu::cpu_parallel_for_chunks(m_cpu, grain, worker);
            else     worker(0, m_cpu);
        }

        if (m_igpu > 0) {
            if (Ctype == CUDA_R_32F && (beta_f == 0.0f || beta_f == 1.0f)) {
                igpu.wait_and_commit_rows(igpu_lk, static_cast<float*>(C), 0, m_igpu, ldc, /*M=*/n, /*accum=*/(beta_f == 1.0f), alpha_f);
            } else {
                std::vector<float> C_igpu((size_t)n * (size_t)m_igpu);
                igpu.wait_and_commit_rows(igpu_lk, C_igpu.data(), 0, m_igpu, m_igpu, /*M=*/n, /*accum=*/false, 1.0f);
                for (int j = 0; j < n; ++j) {
                    const float* src_j = C_igpu.data() + (size_t)j * m_igpu;
                    for (int i = 0; i < m_igpu; ++i) {
                        const size_t c_idx = (size_t)i + (size_t)j * ldc;
                        float res = alpha_f * src_j[i];
                        if (beta_f != 0.0f) res += beta_f * cpu_read_gemm_elem(C, Ctype, c_idx);
                        cpu_write_gemm_elem(C, Ctype, c_idx, res);
                    }
                }
            }
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    // General Path for all (OP_N / OP_T) and (F32 / BF16 / F16 / FP8): pack op(A) -> [m, k] and op(B)^T -> [n, k] in FP32
    std::vector<float> A_pack((size_t)m * (size_t)k);
    std::vector<float> B_pack((size_t)n * (size_t)k);

    if (transa != CUBLAS_OP_N) {
        for (int i = 0; i < m; ++i) {
            for (int p = 0; p < k; ++p) {
                A_pack[(size_t)i * k + p] = cpu_read_gemm_elem(A, Atype, (size_t)p + (size_t)i * lda);
            }
        }
    } else {
        for (int p = 0; p < k; ++p) {
            for (int i = 0; i < m; ++i) {
                A_pack[(size_t)i * k + p] = cpu_read_gemm_elem(A, Atype, (size_t)i + (size_t)p * lda);
            }
        }
    }

    if (transb == CUBLAS_OP_N) {
        for (int j = 0; j < n; ++j) {
            for (int p = 0; p < k; ++p) {
                B_pack[(size_t)j * k + p] = cpu_read_gemm_elem(B, Btype, (size_t)p + (size_t)j * ldb);
            }
        }
    } else {
        for (int p = 0; p < k; ++p) {
            for (int j = 0; j < n; ++j) {
                B_pack[(size_t)j * k + p] = cpu_read_gemm_elem(B, Btype, (size_t)j + (size_t)p * ldb);
            }
        }
    }

    const bool par = ((int64_t)m * n * k >= 65536);
    auto worker = [&](int i0, int i1) {
        float dots[32];
        for (int j_blk = 0; j_blk < n; j_blk += 32) {
            const int sub_n = std::min(32, n - j_blk);
            const float* b_sub = B_pack.data() + (size_t)j_blk * k;
            for (int i = i0; i < i1; ++i) {
                const float* ai = A_pack.data() + (size_t)i * k;
                moecher_cpu::dot_f32_multi_avx2(ai, b_sub, (size_t)k, k, sub_n, dots);
                for (int jj = 0; jj < sub_n; ++jj) {
                    const size_t c_idx = (size_t)i + (size_t)(j_blk + jj) * ldc;
                    float res = alpha_f * dots[jj];
                    if (beta_f != 0.0f) res += beta_f * cpu_read_gemm_elem(C, Ctype, c_idx);
                    cpu_write_gemm_elem(C, Ctype, c_idx, res);
                }
            }
        }
    };
    if (par) moecher_cpu::cpu_parallel_for_chunks(m, 16, worker);
    else     worker(0, m);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cpu_gemm_strided_batched_ex(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo)
{
    if (batchCount <= 0 || m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
    const size_t elA = (Atype == CUDA_R_32F) ? 4 : ((Atype == CUDA_R_8F_E4M3) ? 1 : 2);
    const size_t elB = (Btype == CUDA_R_32F) ? 4 : ((Btype == CUDA_R_8F_E4M3) ? 1 : 2);
    const size_t elC = (Ctype == CUDA_R_32F) ? 4 : ((Ctype == CUDA_R_8F_E4M3) ? 1 : 2);

    if (batchCount >= 4 && (int64_t)m * n * k < 262144) {
        // Parallelize across batches (e.g. multi-head ViT attention Q*K^T and Score*V!)
        moecher_cpu::cpu_parallel_for_chunks(batchCount, 1, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                const void* ptrA = (const char*)A + b * strideA * (long long)elA;
                const void* ptrB = (const char*)B + b * strideB * (long long)elB;
                void* ptrC       = (char*)C + b * strideC * (long long)elC;
                (void)cpu_gemm_ex(handle, transa, transb, m, n, k, alpha, ptrA, Atype, lda, ptrB, Btype, ldb, beta, ptrC, Ctype, ldc, computeType, algo);
            }
        });
        return CUBLAS_STATUS_SUCCESS;
    }

    for (int b = 0; b < batchCount; ++b) {
        const void* ptrA = (const char*)A + b * strideA * (long long)elA;
        const void* ptrB = (const char*)B + b * strideB * (long long)elB;
        void* ptrC       = (char*)C + b * strideC * (long long)elC;
        cublasStatus_t st = cpu_gemm_ex(handle, transa, transb, m, n, k, alpha, ptrA, Atype, lda, ptrB, Btype, ldb, beta, ptrC, Ctype, ldc, computeType, algo);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

} // extern "C"

#include "cpu_blas_quant.inl"
#include "cpu_models.inl"
#include "cpu_qwen4_exp.inl"
#include "cpu_qf4.inl"

