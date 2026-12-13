#ifndef MOECHER_AMD_CUDA_BF16_H
#define MOECHER_AMD_CUDA_BF16_H

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

struct __nv_bfloat16_raw {
    uint16_t x;
};

struct alignas(2) __nv_bfloat16 {
    uint16_t __x;
    __nv_bfloat16() = default;
    constexpr __nv_bfloat16(__nv_bfloat16_raw r) : __x(r.x) {}
    constexpr __nv_bfloat16(uint16_t raw, bool) : __x(raw) {}

    __nv_bfloat16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            __x = 0x7fc0u;
        } else {
            uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
            __x = static_cast<uint16_t>((u + rounding_bias) >> 16);
        }
    }

    static inline __nv_bfloat16 from_float(float f) { return __nv_bfloat16(f); }
    inline float to_float() const {
        uint32_t u = static_cast<uint32_t>(__x) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    operator float() const { return to_float(); }
    bool operator==(const __nv_bfloat16& o) const { return __x == o.__x; }
    bool operator!=(const __nv_bfloat16& o) const { return __x != o.__x; }
};

struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
    __nv_bfloat162() = default;
    constexpr __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
};

static inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
static inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
static inline float __bfloat162float(__nv_bfloat16 b) { return b.to_float(); }
static inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__nv_bfloat16(a), __nv_bfloat16(b)}; }
static inline __nv_bfloat162 __float2bfloat162_rn(float a) { return {__nv_bfloat16(a), __nv_bfloat16(a)}; }
static inline float2 __bfloat1622float2(__nv_bfloat162 a) { return {a.x.to_float(), a.y.to_float()}; }
static inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { return __nv_bfloat16(__nv_bfloat16_raw{u}); }
static inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.__x; }
static inline __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(a.to_float() + b.to_float()); }
static inline __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(a.to_float() * b.to_float()); }
static inline __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hadd(a.x, b.x), __hadd(a.y, b.y)}; }
static inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hmul(a.x, b.x), __hmul(a.y, b.y)}; }
static inline __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
    return {__nv_bfloat16(a.x.to_float() * b.x.to_float() + c.x.to_float()),
            __nv_bfloat16(a.y.to_float() * b.y.to_float() + c.y.to_float())};
}

#endif // MOECHER_AMD_CUDA_BF16_H

