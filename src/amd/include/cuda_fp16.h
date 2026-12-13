#ifndef MOECHER_AMD_CUDA_FP16_H
#define MOECHER_AMD_CUDA_FP16_H

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

struct __half_raw {
    uint16_t x;
};

struct alignas(2) __half {
    uint16_t __x;
    __half() = default;
    constexpr __half(__half_raw r) : __x(r.x) {}
    constexpr __half(uint16_t raw, bool) : __x(raw) {}

    __half(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t sign = (u >> 16) & 0x8000u;
        uint32_t abs_u = u & 0x7fffffffu;
        if (abs_u > 0x7f800000u) {
            __x = (uint16_t)(sign | 0x7e00u); // NaN
        } else if (abs_u >= 0x477fe000u) {
            __x = (uint16_t)(sign | 0x7c00u); // Inf / overflow
        } else if (abs_u < 0x33000000u) {
            __x = (uint16_t)sign;
        } else if (abs_u < 0x38800000u) {
            // Subnormal FP16
            uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
            int shift = 113 - (int)(abs_u >> 23);
            uint32_t sub = (mant + ((1u << (shift + 12)) - 1u + ((mant >> (shift + 13)) & 1u))) >> (shift + 13);
            __x = (uint16_t)(sign | sub);
        } else {
            uint32_t round_bias = 0x00000fffu + ((abs_u >> 13) & 1u);
            uint32_t rounded = abs_u + round_bias - 0x38000000u;
            __x = (uint16_t)(sign | (rounded >> 13));
        }
    }

    operator float() const {
        uint32_t sign = ((uint32_t)(__x & 0x8000u)) << 16;
        uint32_t exp = (__x >> 10) & 0x1fu;
        uint32_t mant = __x & 0x03ffu;
        uint32_t res = 0;
        if (exp == 0) {
            if (mant == 0) {
                res = sign;
            } else {
                exp = 113;
                while ((mant & 0x0400u) == 0) {
                    mant <<= 1;
                    exp--;
                }
                mant &= 0x03ffu;
                res = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            res = sign | 0x7f800000u | (mant << 13);
        } else {
            res = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &res, sizeof(f));
        return f;
    }
};

typedef __half half;

struct alignas(4) __half2 {
    __half x;
    __half y;
};
typedef __half2 half2;

static inline half2 make_half2(half a, half b) { return {a, b}; }
static inline half __float2half(float f) { return half(f); }
static inline half __float2half_rn(float f) { return half(f); }
static inline float __half2float(half h) { return static_cast<float>(h); }
static inline half2 __float2half2_rn(float f) { return {half(f), half(f)}; }
static inline half2 __floats2half2_rn(float a, float b) { return {half(a), half(b)}; }
static inline float2 __half22float2(half2 h) { return {static_cast<float>(h.x), static_cast<float>(h.y)}; }
static inline float __low2float(half2 h) { return static_cast<float>(h.x); }
static inline float __high2float(half2 h) { return static_cast<float>(h.y); }
static inline half __low2half(half2 h) { return h.x; }
static inline half __high2half(half2 h) { return h.y; }
static inline half __ushort_as_half(unsigned short u) { return half(__half_raw{u}); }
static inline unsigned short __half_as_ushort(half h) { return h.__x; }
static inline half __hadd(half a, half b) { return half(static_cast<float>(a) + static_cast<float>(b)); }
static inline half __hmul(half a, half b) { return half(static_cast<float>(a) * static_cast<float>(b)); }
static inline half2 __hadd2(half2 a, half2 b) { return {__hadd(a.x, b.x), __hadd(a.y, b.y)}; }
static inline half2 __hmul2(half2 a, half2 b) { return {__hmul(a.x, b.x), __hmul(a.y, b.y)}; }
static inline half2 __hfma2(half2 a, half2 b, half2 c) {
    return {half(static_cast<float>(a.x) * static_cast<float>(b.x) + static_cast<float>(c.x)),
            half(static_cast<float>(a.y) * static_cast<float>(b.y) + static_cast<float>(c.y))};
}

#endif // MOECHER_AMD_CUDA_FP16_H

