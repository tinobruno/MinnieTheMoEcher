#pragma once
// Embedded HIP device compatibility headers fed into AMD Comgr virtual include VFS.
// Allows compiling unmodified CUDA .cu / .cuh / .inl kernel suites into native RDNA/CDNA HSACO binaries.

#include <string>

namespace moecher_amd {

// Split into <16 KB chunks to satisfy MSVC C2026 single-string-literal size limit (16,380 bytes).
static const char* kHipDevCudaRuntimeH_Part1 = R"HIPHDR(#ifndef AMD_CUDA_RUNTIME_H
#define AMD_CUDA_RUNTIME_H

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) alignas(n)
#define __launch_bounds__(...) __attribute__((amdgpu_flat_work_group_size(1, 1024)))
#define CUDART_INF_F (__builtin_huge_valf())
#define CUDART_NAN_F (__builtin_nanf(""))

typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long intptr_t;
typedef unsigned long long uintptr_t;
typedef decltype(sizeof(0)) size_t;

#ifndef INT_MAX
#define INT_MAX 2147483647
#define INT_MIN (-2147483647 - 1)
#define UINT_MAX 0xffffffffU
#define FLT_MAX 3.402823466e+38F
#define FLT_MIN 1.175494351e-38F
#define INFINITY (__builtin_huge_valf())
#define NAN (__builtin_nanf(""))
#endif

struct dim3 {
    unsigned int x, y, z;
    __host__ __device__ constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};
struct alignas(4) char4 { signed char x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
struct alignas(4) short2 { short x, y; };
struct alignas(4) ushort2 { unsigned short x, y; };
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(16) ulonglong2 { unsigned long long x, y; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };

static __host__ __device__ __forceinline__ float2 make_float2(float x, float y) { return {x, y}; }
static __host__ __device__ __forceinline__ float3 make_float3(float x, float y, float z) { return {x, y, z}; }
static __host__ __device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static __host__ __device__ __forceinline__ int2 make_int2(int x, int y) { return {x, y}; }
static __host__ __device__ __forceinline__ int3 make_int3(int x, int y, int z) { return {x, y, z}; }
static __host__ __device__ __forceinline__ int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
static __host__ __device__ __forceinline__ uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
static __host__ __device__ __forceinline__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
static __host__ __device__ __forceinline__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }

extern "C" __device__ __attribute__((const)) size_t __ockl_get_local_id(uint32_t);
extern "C" __device__ __attribute__((const)) size_t __ockl_get_group_id(uint32_t);
extern "C" __device__ __attribute__((const)) size_t __ockl_get_local_size(uint32_t);
extern "C" __device__ __attribute__((const)) size_t __ockl_get_num_groups(uint32_t);

struct __hip_threadIdx_t {
    __device__ __forceinline__ unsigned int __gx() const { return (unsigned int)__ockl_get_local_id(0); }
    __device__ __forceinline__ unsigned int __gy() const { return (unsigned int)__ockl_get_local_id(1); }
    __device__ __forceinline__ unsigned int __gz() const { return (unsigned int)__ockl_get_local_id(2); }
    __declspec(property(get=__gx)) unsigned int x;
    __declspec(property(get=__gy)) unsigned int y;
    __declspec(property(get=__gz)) unsigned int z;
};
struct __hip_blockIdx_t {
    __device__ __forceinline__ unsigned int __gx() const { return (unsigned int)__ockl_get_group_id(0); }
    __device__ __forceinline__ unsigned int __gy() const { return (unsigned int)__ockl_get_group_id(1); }
    __device__ __forceinline__ unsigned int __gz() const { return (unsigned int)__ockl_get_group_id(2); }
    __declspec(property(get=__gx)) unsigned int x;
    __declspec(property(get=__gy)) unsigned int y;
    __declspec(property(get=__gz)) unsigned int z;
};
struct __hip_blockDim_t {
    __device__ __forceinline__ unsigned int __gx() const { return (unsigned int)__ockl_get_local_size(0); }
    __device__ __forceinline__ unsigned int __gy() const { return (unsigned int)__ockl_get_local_size(1); }
    __device__ __forceinline__ unsigned int __gz() const { return (unsigned int)__ockl_get_local_size(2); }
    __declspec(property(get=__gx)) unsigned int x;
    __declspec(property(get=__gy)) unsigned int y;
    __declspec(property(get=__gz)) unsigned int z;
};
struct __hip_gridDim_t {
    __device__ __forceinline__ unsigned int __gx() const { return (unsigned int)__ockl_get_num_groups(0); }
    __device__ __forceinline__ unsigned int __gy() const { return (unsigned int)__ockl_get_num_groups(1); }
    __device__ __forceinline__ unsigned int __gz() const { return (unsigned int)__ockl_get_num_groups(2); }
    __declspec(property(get=__gx)) unsigned int x;
    __declspec(property(get=__gy)) unsigned int y;
    __declspec(property(get=__gz)) unsigned int z;
};
extern const __device__ __hip_threadIdx_t threadIdx;
extern const __device__ __hip_blockIdx_t  blockIdx;
extern const __device__ __hip_blockDim_t  blockDim;
extern const __device__ __hip_gridDim_t   gridDim;

static constexpr int warpSize = 32;
static __device__ __forceinline__ void __syncthreads() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
static __device__ __forceinline__ int __syncthreads_or(int cond) {
    __shared__ int s_or_flag;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) s_or_flag = 0;
    __syncthreads();
    if (cond) __atomic_store_n(&s_or_flag, 1, __ATOMIC_RELAXED);
    __syncthreads();
    int r = s_or_flag;
    __syncthreads();
    return r;
}
static __device__ __forceinline__ void __syncwarp(unsigned int mask = 0xffffffffu) {
    (void)mask;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
    __builtin_amdgcn_wave_barrier();
}
static __device__ __forceinline__ void __threadfence() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent"); }
static __device__ __forceinline__ void __threadfence_block() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); }
static __device__ __forceinline__ void __threadfence_system() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, ""); }

template <typename T> static __device__ __forceinline__ T __ldg(const T* p) { return *p; }
template <typename T> static __device__ __forceinline__ T __ldcg(const T* p) { return *p; }
template <typename T> static __device__ __forceinline__ T __ldca(const T* p) { return *p; }
template <typename T> static __device__ __forceinline__ T __ldcs(const T* p) { return *p; }

static __device__ __forceinline__ int __dp4a(int srcA, int srcB, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sudot4(true, srcA, true, srcB, c, false);
#else
    const signed char* a = (const signed char*)&srcA;
    const signed char* b = (const signed char*)&srcB;
    return c + (int)a[0]*b[0] + (int)a[1]*b[1] + (int)a[2]*b[2] + (int)a[3]*b[3];
#endif
}

static __device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int x = a ^ b;
    unsigned int m = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u;
    return (m >> 7) * 0xffu;
}
static __device__ __forceinline__ unsigned int __vcmpeq4(unsigned int a, unsigned int b) { return ~__vcmpne4(a, b); }
static __device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
    r |= ((a - b) & 0x000000ffu);
    r |= (((a & 0x0000ff00u) - (b & 0x0000ff00u)) & 0x0000ff00u);
    r |= (((a & 0x00ff0000u) - (b & 0x00ff0000u)) & 0x00ff0000u);
    r |= (((a & 0xff000000u) - (b & 0xff000000u)) & 0xff000000u);
    return r;
}
static __device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
    r |= ((a + b) & 0x000000ffu);
    r |= (((a & 0x0000ff00u) + (b & 0x0000ff00u)) & 0x0000ff00u);
    r |= (((a & 0x00ff0000u) + (b & 0x00ff0000u)) & 0x00ff0000u);
    r |= (((a & 0xff000000u) + (b & 0xff000000u)) & 0xff000000u);
    return r;
}
static __device__ __forceinline__ unsigned int __vsubss4(unsigned int a, unsigned int b) {
    const signed char* pa = (const signed char*)&a;
    const signed char* pb = (const signed char*)&b;
    unsigned char out[4];
    for (int i = 0; i < 4; ++i) {
        int d = (int)pa[i] - (int)pb[i];
        if (d > 127) d = 127;
        if (d < -128) d = -128;
        out[i] = (unsigned char)(signed char)d;
    }
    return __builtin_bit_cast(unsigned int, out);
}
static __device__ __forceinline__ unsigned int __vabsdiffs4(unsigned int a, unsigned int b) {
    const signed char* pa = (const signed char*)&a;
    const signed char* pb = (const signed char*)&b;
    unsigned char out[4];
    for (int i = 0; i < 4; ++i) {
        int d = (int)pa[i] - (int)pb[i];
        out[i] = (unsigned char)(d < 0 ? -d : d);
    }
    return __builtin_bit_cast(unsigned int, out);
}

template <typename T> __host__ __device__ __forceinline__ T min(T a, T b) { return b < a ? b : a; }
template <typename T> __host__ __device__ __forceinline__ T max(T a, T b) { return a < b ? b : a; }

typedef void* cudaStream_t;
typedef void* cudaEvent_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
struct cudaFuncAttributes { size_t sharedSizeBytes; };
struct cudaDeviceProp { char name[256]; size_t sharedMemPerBlock; size_t sharedMemPerBlockOptin; int major; int minor; int multiProcessorCount; };

extern "C" __host__ __device__ cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
extern "C" __host__ __device__ cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0);
extern "C" __host__ __device__ cudaError_t cudaMemset(void* devPtr, int value, size_t count);
extern "C" __host__ __device__ cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = 0);
extern "C" __host__ __device__ cudaError_t cudaMalloc(void** devPtr, size_t size);
template <class T> __host__ __device__ cudaError_t cudaMalloc(T** devPtr, size_t size) { return cudaMalloc((void**)devPtr, size); }
extern "C" __host__ __device__ cudaError_t cudaMallocHost(void** ptr, size_t size);
template <class T> __host__ __device__ cudaError_t cudaMallocHost(T** ptr, size_t size) { return cudaMallocHost((void**)ptr, size); }
extern "C" __host__ __device__ cudaError_t cudaFree(void* devPtr);
extern "C" __host__ __device__ cudaError_t cudaFreeHost(void* ptr);
extern "C" __host__ __device__ cudaError_t cudaGetDevice(int* dev);
extern "C" __host__ __device__ cudaError_t cudaSetDevice(int dev);
extern "C" __host__ __device__ cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev);
extern "C" __host__ __device__ cudaError_t cudaStreamSynchronize(cudaStream_t s);
extern "C" __host__ __device__ cudaError_t cudaDeviceSynchronize();
extern "C" __host__ __device__ cudaError_t cudaGetLastError();
extern "C" __host__ __device__ const char* cudaGetErrorString(cudaError_t err);
template <class T> __host__ __device__ cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T* entry) { (void)attr; (void)entry; return cudaSuccess; }
template <class T> __host__ __device__ cudaError_t cudaFuncSetAttribute(T* entry, cudaFuncAttribute attr, int value) { (void)entry; (void)attr; (void)value; return cudaSuccess; }
extern "C" __host__ __device__ int hipConfigureCall(dim3 grid_d, dim3 block_d, size_t shared_m = 0, cudaStream_t str = 0);
extern "C" __host__ __device__ int __hipPushCallConfiguration(dim3 grid_d, dim3 block_d, size_t shared_m = 0, cudaStream_t str = 0);
extern "C" __host__ __device__ int printf(const char*, ...);
)HIPHDR";

static const char* kHipDevCudaRuntimeH_Part2 = R"HIPHDR(
extern "C" __device__ float __ocml_exp_f32(float);
extern "C" __device__ float __ocml_exp2_f32(float);
extern "C" __device__ float __ocml_log_f32(float);
extern "C" __device__ float __ocml_log2_f32(float);
extern "C" __device__ float __ocml_log1p_f32(float);
extern "C" __device__ float __ocml_sqrt_f32(float);
extern "C" __device__ float __ocml_rsqrt_f32(float);
extern "C" __device__ float __ocml_tanh_f32(float);
extern "C" __device__ float __ocml_erf_f32(float);
extern "C" __device__ float __ocml_sin_f32(float);
extern "C" __device__ float __ocml_cos_f32(float);
extern "C" __device__ float __ocml_pow_f32(float, float);
extern "C" __device__ float __ocml_floor_f32(float);
extern "C" __device__ float __ocml_ceil_f32(float);
extern "C" __device__ float __ocml_rint_f32(float);
extern "C" __device__ float __ocml_round_f32(float);
extern "C" __device__ float __ocml_ldexp_f32(float, int);
extern "C" __device__ double __ocml_sqrt_f64(double);
extern "C" __device__ double __ocml_exp_f64(double);
extern "C" __device__ double __ocml_pow_f64(double, double);
extern "C" __device__ double __ocml_sin_f64(double);
extern "C" __device__ double __ocml_cos_f64(double);

static __host__ __device__ __forceinline__ float expf(float x) {
#ifdef __HIP_DEVICE_COMPILE__
    return __ocml_exp_f32(x);
#else
    return __builtin_expf(x);
#endif
}
static __host__ __device__ __forceinline__ float __expf(float x) { return expf(x); }
static __host__ __device__ __forceinline__ float exp2f(float x) { return __ocml_exp2_f32(x); }
static __host__ __device__ __forceinline__ float logf(float x) { return __ocml_log_f32(x); }
static __host__ __device__ __forceinline__ float __logf(float x) { return __ocml_log_f32(x); }
static __host__ __device__ __forceinline__ float log2f(float x) { return __ocml_log2_f32(x); }
static __host__ __device__ __forceinline__ float log1pf(float x) { return __ocml_log1p_f32(x); }
static __host__ __device__ __forceinline__ float sqrtf(float x) { return __ocml_sqrt_f32(x); }
static __host__ __device__ __forceinline__ float rsqrtf(float x) { return __ocml_rsqrt_f32(x); }
static __host__ __device__ __forceinline__ float __frsqrt_rn(float x) { return __ocml_rsqrt_f32(x); }
static __host__ __device__ __forceinline__ float tanhf(float x) { return __ocml_tanh_f32(x); }
static __host__ __device__ __forceinline__ float erff(float x) { return __ocml_erf_f32(x); }
static __host__ __device__ __forceinline__ float sinf(float x) { return __ocml_sin_f32(x); }
static __host__ __device__ __forceinline__ float __sinf(float x) { return __ocml_sin_f32(x); }
static __host__ __device__ __forceinline__ float cosf(float x) { return __ocml_cos_f32(x); }
static __host__ __device__ __forceinline__ float __cosf(float x) { return __ocml_cos_f32(x); }
static __host__ __device__ __forceinline__ void __sincosf(float x, float* s, float* c) { *s = __ocml_sin_f32(x); *c = __ocml_cos_f32(x); }
static __host__ __device__ __forceinline__ void sincosf(float x, float* s, float* c) { *s = __ocml_sin_f32(x); *c = __ocml_cos_f32(x); }
static __host__ __device__ __forceinline__ float powf(float x, float y) { return __ocml_pow_f32(x, y); }
static __host__ __device__ __forceinline__ float fabsf(float x) { return __builtin_fabsf(x); }
static __host__ __device__ __forceinline__ double fabs(double x) { return __builtin_fabs(x); }
static __host__ __device__ __forceinline__ float floorf(float x) { return __ocml_floor_f32(x); }
static __host__ __device__ __forceinline__ float ceilf(float x) { return __ocml_ceil_f32(x); }
static __host__ __device__ __forceinline__ float rintf(float x) { return __ocml_rint_f32(x); }
static __host__ __device__ __forceinline__ float roundf(float x) { return __ocml_round_f32(x); }
static __host__ __device__ __forceinline__ float fmaxf(float x, float y) { return __builtin_fmaxf(x, y); }
static __host__ __device__ __forceinline__ float fminf(float x, float y) { return __builtin_fminf(x, y); }
static __host__ __device__ __forceinline__ float fmaf(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
static __host__ __device__ __forceinline__ float __fmaf_rn(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
static __host__ __device__ __forceinline__ float __fmul_rn(float x, float y) { return x * y; }
static __host__ __device__ __forceinline__ float __fadd_rn(float x, float y) { return x + y; }
static __host__ __device__ __forceinline__ float ldexpf(float x, int e) { return __ocml_ldexp_f32(x, e); }
static __host__ __device__ __forceinline__ float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
static __host__ __device__ __forceinline__ float __fdividef(float x, float y) { return x / y; }
static __host__ __device__ __forceinline__ int __float2int_rn(float x) { return (int)__builtin_rintf(x); }
static __host__ __device__ __forceinline__ int __float2int_rz(float x) { return (int)x; }
static __host__ __device__ __forceinline__ unsigned int __float2uint_rn(float x) { return (unsigned int)__builtin_rintf(x); }
static __host__ __device__ __forceinline__ bool isnan(float x) { return __builtin_isnan(x); }
static __host__ __device__ __forceinline__ bool isinf(float x) { return __builtin_isinf(x); }
static __host__ __device__ __forceinline__ bool isfinite(float x) { return __builtin_isfinite(x); }

static __device__ __forceinline__ int __float_as_int(float x) { return __builtin_bit_cast(int, x); }
static __device__ __forceinline__ float __int_as_float(int x) { return __builtin_bit_cast(float, x); }
static __device__ __forceinline__ unsigned int __float_as_uint(float x) { return __builtin_bit_cast(unsigned int, x); }
static __device__ __forceinline__ float __uint_as_float(unsigned int x) { return __builtin_bit_cast(float, x); }
static __device__ __forceinline__ int __ffs(int x) { return __builtin_ffs(x); }
static __device__ __forceinline__ int __popc(unsigned int x) { return __builtin_popcount(x); }
static __device__ __forceinline__ int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static __device__ __forceinline__ int __clz(int x) { return x ? __builtin_clz((unsigned int)x) : 32; }
static __device__ __forceinline__ unsigned int __brev(unsigned int x) { return __builtin_bitreverse32(x); }
static __device__ __forceinline__ unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    unsigned int amd_s = ((s & 0x7000u) << 12) | ((s & 0x0700u) << 8) | ((s & 0x0070u) << 4) | (s & 0x0007u);
    return __builtin_amdgcn_perm(y, x, amd_s);
}

static __device__ __forceinline__ int __moecher_lane_id() {
#if __AMDGCN_WAVEFRONT_SIZE == 64
    return (int)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
#else
    return (int)__builtin_amdgcn_mbcnt_lo(~0u, 0u);
#endif
}

template <typename T>
static __device__ __forceinline__ T __shfl_down_sync(unsigned int, T var, int delta, int width = 32) {
    int wl = __moecher_lane_id();
    int sub = wl & (width - 1);
    int src = (sub + delta < width) ? ((wl & ~(width - 1)) | (sub + delta)) : wl;
    if constexpr (sizeof(T) == 8) {
        uint64_t u = __builtin_bit_cast(uint64_t, var);
        uint32_t lo = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u & 0xffffffffu));
        uint32_t hi = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u >> 32));
        uint64_t res = ((uint64_t)hi << 32) | lo;
        return __builtin_bit_cast(T, res);
    } else {
        int v = 0;
        __builtin_memcpy(&v, &var, sizeof(T));
        int r = __builtin_amdgcn_ds_bpermute(src << 2, v);
        T out;
        __builtin_memcpy(&out, &r, sizeof(T));
        return out;
    }
}
template <typename T>
static __device__ __forceinline__ T __shfl_xor_sync(unsigned int, T var, int laneMask, int width = 32) {
    (void)width;
    if constexpr (sizeof(T) == 8) {
        int wl = __moecher_lane_id();
        int src = wl ^ laneMask;
        uint64_t u = __builtin_bit_cast(uint64_t, var);
        uint32_t lo = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u & 0xffffffffu));
        uint32_t hi = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u >> 32));
        uint64_t res = ((uint64_t)hi << 32) | lo;
        return __builtin_bit_cast(T, res);
    } else {
        int v = 0;
        __builtin_memcpy(&v, &var, sizeof(T));
        int r;
        if (__builtin_constant_p(laneMask) && laneMask == 1) {
            r = __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, true);
        } else if (__builtin_constant_p(laneMask) && laneMask == 2) {
            r = __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, true);
        } else {
            int wl = __moecher_lane_id();
            r = __builtin_amdgcn_ds_bpermute((wl ^ laneMask) << 2, v);
        }
        T out;
        __builtin_memcpy(&out, &r, sizeof(T));
        return out;
    }
}
template <typename T>
static __device__ __forceinline__ T __shfl_sync(unsigned int, T var, int srcLane, int width = 32) {
    int wl = __moecher_lane_id();
    int src = (wl & ~(width - 1)) | (srcLane & (width - 1));
    if constexpr (sizeof(T) == 8) {
        uint64_t u = __builtin_bit_cast(uint64_t, var);
        uint32_t lo = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u & 0xffffffffu));
        uint32_t hi = __builtin_amdgcn_ds_bpermute(src << 2, (int)(u >> 32));
        uint64_t res = ((uint64_t)hi << 32) | lo;
        return __builtin_bit_cast(T, res);
    } else {
        int v = 0;
        __builtin_memcpy(&v, &var, sizeof(T));
        int r = __builtin_amdgcn_ds_bpermute(src << 2, v);
        T out;
        __builtin_memcpy(&out, &r, sizeof(T));
        return out;
    }
}
template <typename T> static __device__ __forceinline__ T __shfl_down(T var, int delta, int width = 32) { return __shfl_down_sync(0xffffffffu, var, delta, width); }
template <typename T> static __device__ __forceinline__ T __shfl_xor(T var, int mask, int width = 32) { return __shfl_xor_sync(0xffffffffu, var, mask, width); }
template <typename T> static __device__ __forceinline__ T __shfl(T var, int src, int width = 32) { return __shfl_sync(0xffffffffu, var, src, width); }

static __device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int pred) {
#if __AMDGCN_WAVEFRONT_SIZE == 64
    return ((unsigned int)__builtin_amdgcn_ballot_w64(pred != 0)) & mask;
#else
    return __builtin_amdgcn_ballot_w32(pred != 0) & mask;
#endif
}
static __device__ __forceinline__ unsigned int __activemask() { return __ballot_sync(0xffffffffu, 1); }
static __device__ __forceinline__ int __any_sync(unsigned int mask, int pred) { return (__ballot_sync(mask, pred) != 0) ? 1 : 0; }
static __device__ __forceinline__ int __all_sync(unsigned int mask, int pred) { return (__ballot_sync(mask, pred) == mask) ? 1 : 0; }

static __device__ __forceinline__ int atomicAdd(int* addr, int val) { return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ int atomicSub(int* addr, int val) { return __atomic_fetch_sub(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned int atomicSub(unsigned int* addr, unsigned int val) { return __atomic_fetch_sub(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned int atomicAdd(unsigned int* addr, unsigned int val) { return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned long long atomicAdd(unsigned long long* addr, unsigned long long val) { return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ float atomicAdd(float* addr, float val) { return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ int atomicMax(int* addr, int val) { return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned int atomicMax(unsigned int* addr, unsigned int val) { return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ int atomicMin(int* addr, int val) { return __atomic_fetch_min(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned int atomicCAS(unsigned int* addr, unsigned int cmp, unsigned int val) {
    __atomic_compare_exchange_n(addr, &cmp, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return cmp;
}
static __device__ __forceinline__ int atomicCAS(int* addr, int cmp, int val) {
    __atomic_compare_exchange_n(addr, &cmp, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return cmp;
}
static __device__ __forceinline__ int atomicExch(int* addr, int val) { return __atomic_exchange_n(addr, val, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned int atomicExch(unsigned int* addr, unsigned int val) { return __atomic_exchange_n(addr, val, __ATOMIC_RELAXED); }

#endif
)HIPHDR";

inline const std::string kHipDevCudaRuntimeH_Storage =
    std::string(kHipDevCudaRuntimeH_Part1) + kHipDevCudaRuntimeH_Part2;
inline const char* kHipDevCudaRuntimeH = kHipDevCudaRuntimeH_Storage.c_str();

static const char* kHipDevCudaFp16H = R"HIPHDR(#ifndef AMD_CUDA_FP16_H
#define AMD_CUDA_FP16_H
#include <cuda_runtime.h>
struct __half_raw { uint16_t x; };
struct alignas(2) __half {
    uint16_t __x;
    __host__ __device__ __half() = default;
    __host__ __device__ constexpr __half(__half_raw r) : __x(r.x) {}
    __host__ __device__ __half(_Float16 h) { __x = __builtin_bit_cast(uint16_t, h); }
    __host__ __device__ __half(float f) { _Float16 h = (_Float16)f; __x = __builtin_bit_cast(uint16_t, h); }
    __host__ __device__ operator float() const { _Float16 h = __builtin_bit_cast(_Float16, __x); return (float)h; }
};
typedef __half half;
struct alignas(4) __half2 { __half x, y; };
typedef __half2 half2;
static __host__ __device__ __forceinline__ half2 make_half2(half a, half b) { return {a, b}; }
static __host__ __device__ __forceinline__ half __ushort_as_half(unsigned short u) { return half{__half_raw{u}}; }
static __host__ __device__ __forceinline__ unsigned short __half_as_ushort(half h) { return h.__x; }
static __host__ __device__ __forceinline__ half __float2half(float f) { return half(f); }
static __host__ __device__ __forceinline__ half __float2half_rn(float f) { return half(f); }
static __host__ __device__ __forceinline__ float __half2float(half h) { return (float)h; }
static __host__ __device__ __forceinline__ half2 __float2half2_rn(float f) { return {half(f), half(f)}; }
static __host__ __device__ __forceinline__ half2 __floats2half2_rn(float a, float b) { return {half(a), half(b)}; }
static __host__ __device__ __forceinline__ float2 __half22float2(half2 h) { return {(float)h.x, (float)h.y}; }
static __host__ __device__ __forceinline__ float __low2float(half2 h) { return (float)h.x; }
static __host__ __device__ __forceinline__ float __high2float(half2 h) { return (float)h.y; }
static __host__ __device__ __forceinline__ half __low2half(half2 h) { return h.x; }
static __host__ __device__ __forceinline__ half __high2half(half2 h) { return h.y; }
static __host__ __device__ __forceinline__ half __hmul(half a, half b) { return half((float)a * (float)b); }
static __host__ __device__ __forceinline__ half __hadd(half a, half b) { return half((float)a + (float)b); }
static __host__ __device__ __forceinline__ half2 __hmul2(half2 a, half2 b) { return {half((float)a.x * (float)b.x), half((float)a.y * (float)b.y)}; }
static __host__ __device__ __forceinline__ half2 __hadd2(half2 a, half2 b) { return {half((float)a.x + (float)b.x), half((float)a.y + (float)b.y)}; }
static __host__ __device__ __forceinline__ half2 __hfma2(half2 a, half2 b, half2 c) { return {half((float)a.x * (float)b.x + (float)c.x), half((float)a.y * (float)b.y + (float)c.y)}; }
#endif
)HIPHDR";

static const char* kHipDevCudaBf16H = R"HIPHDR(#ifndef AMD_CUDA_BF16_H
#define AMD_CUDA_BF16_H
#include <cuda_runtime.h>
struct __nv_bfloat16_raw { uint16_t x; };
struct alignas(2) __nv_bfloat16 {
    uint16_t __x;
    __host__ __device__ __nv_bfloat16() = default;
    __host__ __device__ constexpr __nv_bfloat16(__nv_bfloat16_raw r) : __x(r.x) {}
    __host__ __device__ __nv_bfloat16(float f) {
        uint32_t u = __builtin_bit_cast(uint32_t, f);
        if ((u & 0x7fffffffU) > 0x7f800000U) __x = 0x7fc0U;
        else __x = (uint16_t)((u + (0x7fffU + ((u >> 16) & 1U))) >> 16);
    }
    __host__ __device__ operator float() const {
        uint32_t u = ((uint32_t)__x) << 16;
        return __builtin_bit_cast(float, u);
    }
};
struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x, y;
    __host__ __device__ __nv_bfloat162() = default;
    __host__ __device__ __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
};
static __host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
static __host__ __device__ __forceinline__ __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { return __nv_bfloat16{__nv_bfloat16_raw{u}}; }
static __host__ __device__ __forceinline__ unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.__x; }
static __host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
static __host__ __device__ __forceinline__ float __bfloat162float(__nv_bfloat16 b) { return (float)b; }
static __host__ __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__nv_bfloat16(a), __nv_bfloat16(b)}; }
static __host__ __device__ __forceinline__ __nv_bfloat162 __float2bfloat162_rn(float a) { return {__nv_bfloat16(a), __nv_bfloat16(a)}; }
static __host__ __device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 a) { return {(float)a.x, (float)a.y}; }
static __host__ __device__ __forceinline__ __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16((float)a + (float)b); }
static __host__ __device__ __forceinline__ __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16((float)a * (float)b); }
static __host__ __device__ __forceinline__ __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__nv_bfloat16((float)a.x + (float)b.x), __nv_bfloat16((float)a.y + (float)b.y)}; }
static __host__ __device__ __forceinline__ __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__nv_bfloat16((float)a.x * (float)b.x), __nv_bfloat16((float)a.y * (float)b.y)}; }
static __host__ __device__ __forceinline__ __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) { return {__nv_bfloat16((float)a.x * (float)b.x + (float)c.x), __nv_bfloat16((float)a.y * (float)b.y + (float)c.y)}; }
static __device__ __forceinline__ __nv_bfloat16 atomicAdd(__nv_bfloat16* address, __nv_bfloat16 val) {
    uintptr_t aligned = (uintptr_t)address & ~(uintptr_t)3;
    uint32_t* base = (uint32_t*)aligned;
    bool high = ((uintptr_t)address & 2) != 0;
    uint32_t old = __atomic_load_n(base, __ATOMIC_RELAXED), assumed;
    do {
        assumed = old;
        uint16_t cur_bits = high ? (uint16_t)(assumed >> 16) : (uint16_t)(assumed & 0xffffu);
        __nv_bfloat16 cur{__nv_bfloat16_raw{cur_bits}};
        __nv_bfloat16 nxt((float)cur + (float)val);
        uint32_t next_word = high ? ((assumed & 0xffffu) | ((uint32_t)nxt.__x << 16)) : ((assumed & 0xffff0000u) | nxt.__x);
        old = atomicCAS(base, assumed, next_word);
    } while (assumed != old);
    uint16_t res_bits = high ? (uint16_t)(old >> 16) : (uint16_t)(old & 0xffffu);
    return __nv_bfloat16{__nv_bfloat16_raw{res_bits}};
}
static __device__ __forceinline__ __nv_bfloat162 atomicAdd(__nv_bfloat162* address, __nv_bfloat162 val) {
    uint32_t* base = (uint32_t*)address;
    uint32_t old = __atomic_load_n(base, __ATOMIC_RELAXED), assumed;
    do {
        assumed = old;
        __nv_bfloat16 c0{__nv_bfloat16_raw{(uint16_t)(assumed & 0xffffu)}};
        __nv_bfloat16 c1{__nv_bfloat16_raw{(uint16_t)(assumed >> 16)}};
        __nv_bfloat16 n0((float)c0 + (float)val.x);
        __nv_bfloat16 n1((float)c1 + (float)val.y);
        uint32_t next_word = (uint32_t)n0.__x | ((uint32_t)n1.__x << 16);
        old = atomicCAS(base, assumed, next_word);
    } while (assumed != old);
    return __nv_bfloat162{__nv_bfloat16{__nv_bfloat16_raw{(uint16_t)(old & 0xffffu)}}, __nv_bfloat16{__nv_bfloat16_raw{(uint16_t)(old >> 16)}}};
}
#endif
)HIPHDR";

static const char* kHipDevCudaFp8H = R"HIPHDR(#ifndef AMD_CUDA_FP8_H
#define AMD_CUDA_FP8_H
#include <cuda_fp16.h>
#include <cuda_bf16.h>
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
typedef uint8_t __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
typedef uint32_t __nv_fp8x4_storage_t;
struct __nv_fp8_e4m3 {
    uint8_t __x;
    __host__ __device__ __nv_fp8_e4m3() = default;
    __host__ __device__ explicit __nv_fp8_e4m3(float f);
    __host__ __device__ explicit operator float() const;
    __host__ __device__ explicit operator uint8_t() const { return __x; }
};
static __host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float f, __nv_saturation_t, __nv_fp8_interpretation_t) {
    if (__builtin_isnan(f)) return 0x7fu;
    uint32_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    float af = __builtin_fabsf(f);
    if (af >= 448.0f) return (uint8_t)(sign | 0x7eu);
    if (af < (1.0f / 512.0f)) return (uint8_t)sign;
    if (af < (1.0f / 64.0f)) {
        int m = (int)__builtin_rintf(af * 512.0f);
        if (m > 7) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (m & 7));
    }
    uint32_t bits = __builtin_bit_cast(uint32_t, af);
    int exp = ((int)((bits >> 23) & 0xffu)) - 127 + 7;
    uint32_t mant = (bits >> 20) & 7u;
    uint32_t round_bit = (bits >> 19) & 1u;
    uint32_t sticky = (bits & 0x7ffffu) != 0 ? 1u : 0u;
    if (round_bit && (sticky || (mant & 1u))) {
        mant++;
        if (mant == 8u) { mant = 0; exp++; }
    }
    if (exp > 15 || (exp == 15 && mant >= 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | mant);
}
static __host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw b, __nv_saturation_t sat, __nv_fp8_interpretation_t interp) {
    uint32_t u = ((uint32_t)b.x) << 16;
    return __nv_cvt_float_to_fp8(__builtin_bit_cast(float, u), sat, interp);
}
static __host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t v, __nv_fp8_interpretation_t);
inline __host__ __device__ __nv_fp8_e4m3::__nv_fp8_e4m3(float f) { __x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3); }
inline __host__ __device__ __nv_fp8_e4m3::operator float() const {
    uint32_t s = (__x & 0x80u) << 24;
    uint32_t e = (__x >> 3) & 0x0fu;
    uint32_t m = __x & 0x07u;
    if (e == 0) {
        float val = (float)m * (1.0f / 512.0f);
        return s ? -val : val;
    }
    if (e == 15 && m == 7) return __builtin_nanf("");
    uint32_t fbits = s | ((e - 7 + 127) << 23) | (m << 20);
    return __builtin_bit_cast(float, fbits);
}
#endif
)HIPHDR";

static const char* kHipDevCublasStubH = R"HIPHDR(#ifndef AMD_CUBLAS_STUB_H
#define AMD_CUBLAS_STUB_H
#include <cuda_runtime.h>
typedef void* cublasHandle_t;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_16F = 2, CUDA_R_16BF = 14, CUDA_R_8F_E4M3 = 28 };
enum cublasComputeType_t { CUBLAS_COMPUTE_16F = 64, CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
extern "C" __host__ __device__ cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t);
extern "C" __host__ __device__ cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
extern "C" __host__ __device__ cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
extern "C" __host__ __device__ cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType_t, int, long long, const void*, cudaDataType_t, int, long long, const void*, void*, cudaDataType_t, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t);
#endif
)HIPHDR";

static const char* kHipDevStdH = R"HIPHDR(#ifndef AMD_STD_HDR_H
#define AMD_STD_HDR_H
#include <cuda_runtime.h>
#define assert(x) ((void)0)
struct FILE;
extern FILE* stderr;
extern FILE* stdout;
extern "C" __host__ __device__ int fprintf(FILE*, const char*, ...);
extern "C" __host__ __device__ int fflush(FILE*);
extern "C" __host__ __device__ void abort();
extern "C" __host__ __device__ void exit(int);
extern "C" __host__ __device__ void* memcpy(void*, const void*, size_t);
extern "C" __host__ __device__ void* memset(void*, int, size_t);
extern "C" __host__ __device__ void* malloc(size_t);
extern "C" __host__ __device__ void free(void*);
namespace std {
    using ::size_t; using ::int8_t; using ::int16_t; using ::int32_t; using ::int64_t;
    using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t;
    using ::FILE; using ::printf; using ::fprintf; using ::fflush; using ::memcpy; using ::memset; using ::abort; using ::exit;
    template<class T> __host__ __device__ constexpr const T& min(const T& a, const T& b){return b<a?b:a;}
    template<class T> __host__ __device__ constexpr const T& max(const T& a, const T& b){return a<b?b:a;}
    template<class T> __host__ __device__ constexpr const T& clamp(const T& v, const T& lo, const T& hi){return v<lo?lo:(hi<v?hi:v);}
    template<class It, class Cmp> __host__ void make_heap(It, It, Cmp){}
    template<class It, class Cmp> __host__ void pop_heap(It, It, Cmp){}
    template<class It, class Cmp> __host__ void push_heap(It, It, Cmp){}
    template<class It, class Cmp> __host__ void sort(It, It, Cmp){}
    template<class It> __host__ void sort(It, It){}
    template<class T> __host__ __device__ void swap(T& a, T& b){ T t=a; a=b; b=t; }
    template<class A, class B> struct is_same { static constexpr bool value = false; };
    template<class A> struct is_same<A, A> { static constexpr bool value = true; };
    template<class A, class B> inline constexpr bool is_same_v = is_same<A, B>::value;
    template<bool B, class T, class F> struct conditional { using type = T; };
    template<class T, class F> struct conditional<false, T, F> { using type = F; };
    template<bool B, class T, class F> using conditional_t = typename conditional<B, T, F>::type;
    using ::fabs; using ::fabsf; using ::sqrtf; using ::expf; using ::logf; using ::sinf; using ::cosf; using ::powf; using ::tanhf; using ::floorf; using ::ceilf; using ::isnan; using ::isinf;
}
#endif
)HIPHDR";

static const char* kHipDevVectorH = R"HIPHDR(#ifndef AMD_VECTOR_HDR_H
#define AMD_VECTOR_HDR_H
#include <cuda_runtime.h>
namespace std {
    template<class T> struct vector {
        T* d = nullptr; size_t s = 0;
        vector() = default;
        vector(size_t n) : s(n) {}
        vector(size_t n, const T&) : s(n) {}
        size_t size() const { return s; }
        T* data() { return d; }
        const T* data() const { return d; }
        T* begin() { return d; }
        T* end() { return d + s; }
        const T* begin() const { return d; }
        const T* end() const { return d + s; }
        T& front() { return d[0]; }
        const T& front() const { return d[0]; }
        T& back() { return d[s - 1]; }
        const T& back() const { return d[s - 1]; }
        T& operator[](size_t i) { return d[i]; }
        const T& operator[](size_t i) const { return d[i]; }
        void resize(size_t) {}
        void reserve(size_t) {}
        void push_back(const T&) {}
        void pop_back() {}
        void clear() { s = 0; }
        bool empty() const { return s == 0; }
    };
}
#endif
)HIPHDR";

} // namespace moecher_amd

