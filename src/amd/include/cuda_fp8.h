#ifndef MOECHER_AMD_CUDA_FP8_H
#define MOECHER_AMD_CUDA_FP8_H

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstring>

enum __nv_fp8_interpretation_t : int {
    __NV_E4M3 = 0,
    __NV_E5M2 = 1
};

enum __nv_saturation_t : int {
    __NV_NOSAT = 0,
    __NV_SATFINITE = 1
};

typedef uint8_t  __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
typedef uint32_t __nv_fp8x4_storage_t;

static inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float f, __nv_saturation_t, __nv_fp8_interpretation_t) {
    if (std::isnan(f)) return 0x7fu;
    uint32_t sign = std::signbit(f) ? 0x80u : 0x00u;
    float af = std::fabs(f);
    if (af >= 448.0f) return static_cast<uint8_t>(sign | 0x7eu);
    if (af < (1.0f / 512.0f)) return static_cast<uint8_t>(sign);
    if (af < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::nearbyintf(af * 512.0f));
        if (m > 7) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | (m & 7));
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &af, sizeof(bits));
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = (bits >> 20) & 7u;
    uint32_t round_bit = (bits >> 19) & 1u;
    uint32_t sticky = (bits & 0x7ffffu) != 0 ? 1u : 0u;
    if (round_bit && (sticky || (mant & 1u))) {
        mant++;
        if (mant == 8u) { mant = 0; exp++; }
    }
    if (exp > 15 || (exp == 15 && mant >= 7u)) return static_cast<uint8_t>(sign | 0x7eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | mant);
}

static inline float moecher_amd_fp8_e4m3_to_float(uint8_t v) {
    uint32_t s = static_cast<uint32_t>(v & 0x80u) << 24;
    uint32_t e = (v >> 3) & 0x0fu;
    uint32_t m = v & 0x07u;
    if (e == 0) {
        float val = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -val : val;
    }
    if (e == 15 && m == 7) return NAN;
    uint32_t fbits = s | ((e - 7 + 127) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &fbits, sizeof(f));
    return f;
}

struct __nv_fp8_e4m3 {
    uint8_t __x;
    __nv_fp8_e4m3() = default;
    explicit __nv_fp8_e4m3(float f) : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
    explicit operator float() const { return moecher_amd_fp8_e4m3_to_float(__x); }
    explicit operator uint8_t() const { return __x; }
};

static inline __nv_fp8_storage_t __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw b, __nv_saturation_t sat, __nv_fp8_interpretation_t interp) {
    return __nv_cvt_float_to_fp8(__nv_bfloat16(b).to_float(), sat, interp);
}

static inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t v, __nv_fp8_interpretation_t) {
    half h(moecher_amd_fp8_e4m3_to_float(v));
    return __half_raw{h.__x};
}

#endif // MOECHER_AMD_CUDA_FP8_H

