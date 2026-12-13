#include "qwen4_family_kernels.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace moecher {
namespace qwen4 {

namespace {

static cublasHandle_t g_qf4_cublas[2]        = {nullptr, nullptr};
static uint16_t*      g_qf4_bf16_ws[2]       = {nullptr, nullptr};
static size_t         g_qf4_bf16_ws_bytes[2] = {0, 0};

enum Qf4GgmlType : int32_t {
    QF4_TYPE_F32     = 0,
    QF4_TYPE_F16     = 1,
    QF4_TYPE_Q4_0    = 2,
    QF4_TYPE_Q4_1    = 3,
    QF4_TYPE_Q5_0    = 6,
    QF4_TYPE_Q5_1    = 7,
    QF4_TYPE_Q8_0    = 8,
    QF4_TYPE_Q2_K    = 10,
    QF4_TYPE_Q3_K    = 11,
    QF4_TYPE_Q4_K    = 12,
    QF4_TYPE_Q5_K    = 13,
    QF4_TYPE_Q6_K    = 14,
    QF4_TYPE_IQ2_XXS = 16,
    QF4_TYPE_IQ2_XS  = 17,
    QF4_TYPE_IQ3_XXS = 18,
    QF4_TYPE_IQ1_S   = 19,
    QF4_TYPE_IQ4_NL  = 20,
    QF4_TYPE_IQ3_S   = 21,
    QF4_TYPE_IQ2_S   = 22,
    QF4_TYPE_IQ4_XS  = 23,
    QF4_TYPE_IQ1_M   = 29,
    QF4_TYPE_BF16    = 30,
    QF4_TYPE_Q1_0    = 40,
    QF4_TYPE_Q2_0    = 42,
};

// ============================================================================
// Device Numeric & Reduction Primitives
// ============================================================================

__device__ __forceinline__ float qf4_bf16_to_fp32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t qf4_fp32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((u + (0x7FFFu + ((u >> 16) & 1u))) >> 16);
}

__device__ __forceinline__ float qf4_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
    }
    return v;
}

template <int LANES>
__device__ __forceinline__ float qf4_subwarp_sum(float v) {
    #pragma unroll
    for (int mask = LANES >> 1; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask, LANES);
    }
    return v;
}

__device__ __forceinline__ void qf4_copy_q8_1_smem(
    block_q8_1* __restrict__ dst,
    const block_q8_1* __restrict__ src,
    int n_q8_blocks,
    int tid,
    int block_threads = 256)
{
    const int n_u32 = n_q8_blocks * (int)(sizeof(block_q8_1) / sizeof(uint32_t)); // 9 u32 per block_q8_1
    uint32_t* d32 = (uint32_t*)dst;
    const uint32_t* s32 = (const uint32_t*)src;
    for (int i = tid; i < n_u32; i += block_threads) {
        d32[i] = s32[i];
    }
}

template <int NWARPS>
__device__ __forceinline__ float qf4_block_sum(float v, float* smem) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = qf4_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < NWARPS) ? smem[lane] : 0.0f;
        v = qf4_warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float qf4_finite_q8(float xi) {
    if (!isfinite(xi)) return 0.0f;
    if (xi >  65504.0f) return  65504.0f;
    if (xi < -65504.0f) return -65504.0f;
    return xi;
}

__device__ __forceinline__ int qf4_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = (const int8_t*)&a;
    const int8_t* pb = (const int8_t*)&b;
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
#endif
}

__device__ __forceinline__ int qf4_get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    return (int)x16[2 * i32 + 0] | ((int)x16[2 * i32 + 1] << 16);
}

__device__ __forceinline__ int qf4_get_int_b4(const void* x, int i32) {
    return ((const int*)x)[i32];
}

__device__ __forceinline__ uint32_t qf4_unpack_ksigns(uint8_t v) {
    const uint32_t p = __popc(v) & 1u;
    const uint32_t s = v ^ (p << 7);
    return s * 0x01010101u;
}

__device__ __forceinline__ int qf4_get_u8(int v, int b) {
    return ((uint32_t)v >> (8 * b)) & 0xFFu;
}

__device__ __forceinline__ int qf4_get_u8_2(int2 v, int b) {
    return ((uint32_t)((b < 4) ? v.x : v.y) >> (8 * (b & 3))) & 0xFFu;
}

__device__ __forceinline__ int qf4_get_u16_2(int2 v, int h) {
    return ((uint32_t)((h < 2) ? v.x : v.y) >> (16 * (h & 1))) & 0xFFFFu;
}

__device__ __forceinline__ int qf4_iq4nl_lut(int nib) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const uint32_t w = (nib < 8) ? ((nib < 4) ? t0 : t1) : ((nib < 12) ? t2 : t3);
    return (int)(int8_t)(w >> ((nib & 3) * 8));
}

__device__ __forceinline__ int2 qf4_table16_pair(int q4) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const uint32_t q4u = (uint32_t)q4;
    const uint32_t sel = (0x32103210u | ((q4u & 0x88888888u) >> 1));
    const uint32_t low0  = __byte_perm(t0, t1, q4u);
    const uint32_t high0 = __byte_perm(t2, t3, q4u);
    const uint32_t tmp0  = __byte_perm(low0, high0, sel);
    const uint32_t q4h   = q4u >> 16;
    const uint32_t low1  = __byte_perm(t0, t1, q4h);
    const uint32_t high1 = __byte_perm(t2, t3, q4h);
    const uint32_t tmp1  = __byte_perm(low1, high1, sel >> 16);
    return make_int2(__byte_perm(tmp0, tmp1, 0x6420), __byte_perm(tmp0, tmp1, 0x7531));
}

__device__ __forceinline__ uint32_t qf4_k_scale_min_u32(const uint8_t* scales8, int is) {
    const uint16_t* scales = (const uint16_t*)scales8;
    uint16_t aux0, aux1;
    if (is < 4) {
        aux0 = scales[is / 2 + 0] & 0x3F3Fu;
        aux1 = scales[is / 2 + 2] & 0x3F3Fu;
    } else {
        aux0 = ((scales[is / 2 + 2] >> 0) & 0x0F0Fu) | ((scales[is / 2 - 2] & 0xC0C0u) >> 2);
        aux1 = ((scales[is / 2 + 2] >> 4) & 0x0F0Fu) | ((scales[is / 2 - 0] & 0xC0C0u) >> 2);
    }
    return (uint32_t)aux0 | ((uint32_t)aux1 << 16);
}

// 3D Interleaved M-RoPE NeoX Half-Rotation (matches Qwen4MoeTextRotaryEmbedding.recomposition_frequencies)
__device__ __forceinline__ void qf4_mrope_neox_elem(
    float* s_vec,
    int d_idx,
    int n_rot,
    int pos_t,
    int pos_h,
    int pos_w,
    int sec_h,
    int sec_w,
    float theta)
{
    const int half_rot = n_rot >> 1;
    if (d_idx >= half_rot) return;
    const int rem = d_idx % 3;
    int pos = pos_t;
    if (rem == 1 && d_idx < sec_h * 3) pos = pos_h;
    else if (rem == 2 && d_idx < sec_w * 3) pos = pos_w;

    const float freq = (float)pos * powf(theta, -2.0f * (float)d_idx / (float)n_rot);
    float s, c;
    sincosf(freq, &s, &c);
    const float v0 = s_vec[d_idx];
    const float v1 = s_vec[d_idx + half_rot];
    s_vec[d_idx]            = v0 * c - v1 * s;
    s_vec[d_idx + half_rot] = v0 * s + v1 * c;
}

// ============================================================================
// Activation Quantization: FP32 -> block_q8_1
// ============================================================================

__global__ void qf4_quantize_q8_1_kernel(
    const float* __restrict__ x,
    block_q8_1* __restrict__ y,
    int n_blocks)
{
    const int ib = blockIdx.x * blockDim.y + threadIdx.y;
    if (ib >= n_blocks) return;
    const int lane = threadIdx.x;
    const float xi = qf4_finite_q8(x[ib * 32 + lane]);
    float amax = fabsf(xi);
    float sum  = xi;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
    }
    const float d = amax * (1.0f / 127.0f);
    y[ib].qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
    if (lane == 0) {
        y[ib].ds = make_half2(__float2half(d), __float2half(sum));
    }
}

// ============================================================================
// Universal Warp Row Dot Product (Supports ALL GGML / Minnie Quantization Types)
// ============================================================================

template <int LANES>
__device__ __forceinline__ float qf4_subwarp_row_dot_partial(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const block_q8_1* __restrict__ x,
    int n_cols,
    int lane)
{
    float acc = 0.0f;
    switch (ggml_type) {
        case QF4_TYPE_Q8_0: {
            const int nb = n_cols >> 5;
            const block_q8_0* bq = (const block_q8_0*)row;
            for (int kbx = lane; kbx < nb; kbx += LANES) {
                const int* u4 = (const int*)x[kbx].qs;
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sumi = qf4_dp4a(qf4_get_int_b2(bq[kbx].qs, j), u4[j], sumi);
                acc += (__half2float(bq[kbx].d) * __low2float(x[kbx].ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_Q4_0: {
            const int nb = n_cols >> 5;
            const block_q4_0* bq = (const block_q4_0*)row;
            for (int kbx = lane; kbx < nb; kbx += LANES) {
                const int* u4 = (const int*)x[kbx].qs;
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int v = qf4_get_int_b2(bq[kbx].qs, j);
                    const int q0 = __vsubss4(v & 0x0F0F0F0F, 0x08080808);
                    const int q1 = __vsubss4((v >> 4) & 0x0F0F0F0F, 0x08080808);
                    sumi = qf4_dp4a(q0, u4[j + 0], sumi);
                    sumi = qf4_dp4a(q1, u4[j + 4], sumi);
                }
                acc += (__half2float(bq[kbx].d) * __low2float(x[kbx].ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_IQ4_NL: {
            const int nb = n_cols >> 5;
            const block_iq4_nl* bq = (const block_iq4_nl*)row;
            for (int kbx = lane; kbx < nb; kbx += LANES) {
                const int* u4 = (const int*)x[kbx].qs;
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int2 v = qf4_table16_pair(qf4_get_int_b2(bq[kbx].qs, j));
                    sumi = qf4_dp4a(v.x, u4[j + 0], sumi);
                    sumi = qf4_dp4a(v.y, u4[j + 4], sumi);
                }
                acc += (__half2float(bq[kbx].d) * __low2float(x[kbx].ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_Q4_K: {
            const int n_sub = (n_cols >> 8) * 4;
            const block_q4_K* bq4 = (const block_q4_K*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 2;
                const int j   = idx & 3;
                const int bq8_off = 2 * j;
                const uint32_t scm = qf4_k_scale_min_u32(bq4[kbx].scales, bq8_off);
                const float2 dm = __half22float2(bq4[kbx].dm);
                const block_q8_1* bq8 = x + kbx * 8 + bq8_off;
                const float d8_0 = __low2float(bq8[0].ds);
                const float d8_1 = __low2float(bq8[1].ds);
                const float s8_0 = __high2float(bq8[0].ds);
                const float s8_1 = __high2float(bq8[1].ds);

                int dot0 = 0, dot1 = 0;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int qv = qf4_get_int_b4(bq4[kbx].qs, j * 8 + l);
                    dot0 = qf4_dp4a(qv & 0x0F0F0F0F, qf4_get_int_b4(bq8[0].qs, l), dot0);
                    dot1 = qf4_dp4a((qv >> 4) & 0x0F0F0F0F, qf4_get_int_b4(bq8[1].qs, l), dot1);
                }
                const float sc0 = (float)qf4_get_u8((int)scm, 0);
                const float sc1 = (float)qf4_get_u8((int)scm, 1);
                const float m0  = (float)qf4_get_u8((int)scm, 2);
                const float m1  = (float)qf4_get_u8((int)scm, 3);
                acc += dm.x * (d8_0 * sc0 * (float)dot0 + d8_1 * sc1 * (float)dot1)
                     - dm.y * (m0 * s8_0 + m1 * s8_1);
            }
            break;
        }
        case QF4_TYPE_Q5_K: {
            const int n_sub = (n_cols >> 8) * 4;
            const block_q5_K* bq5 = (const block_q5_K*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 2;
                const int j   = idx & 3;
                const int bq8_off = 2 * j;
                const uint32_t scm = qf4_k_scale_min_u32(bq5[kbx].scales, bq8_off);
                const float2 dm = __half22float2(bq5[kbx].dm);
                const block_q8_1* bq8 = x + kbx * 8 + bq8_off;
                const float d8_0 = __low2float(bq8[0].ds);
                const float d8_1 = __low2float(bq8[1].ds);
                const float s8_0 = __high2float(bq8[0].ds);
                const float s8_1 = __high2float(bq8[1].ds);

                int dot0 = 0, dot1 = 0;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int ql = qf4_get_int_b4(bq5[kbx].qs, j * 8 + l);
                    const int qh = qf4_get_int_b4(bq5[kbx].qh, l);
                    const int v0 = (ql & 0x0F0F0F0F) | (((qh >> bq8_off) << 4) & 0x10101010);
                    const int v1 = ((ql >> 4) & 0x0F0F0F0F) | (((qh >> (bq8_off + 1)) << 4) & 0x10101010);
                    dot0 = qf4_dp4a(v0, qf4_get_int_b4(bq8[0].qs, l), dot0);
                    dot1 = qf4_dp4a(v1, qf4_get_int_b4(bq8[1].qs, l), dot1);
                }
                const float sc0 = (float)qf4_get_u8((int)scm, 0);
                const float sc1 = (float)qf4_get_u8((int)scm, 1);
                const float m0  = (float)qf4_get_u8((int)scm, 2);
                const float m1  = (float)qf4_get_u8((int)scm, 3);
                acc += dm.x * (d8_0 * sc0 * (float)dot0 + d8_1 * sc1 * (float)dot1)
                     - dm.y * (m0 * s8_0 + m1 * s8_1);
            }
            break;
        }
        case QF4_TYPE_Q6_K: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_q6_K* bq6 = (const block_q6_K*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int b   = idx & 7;
                const int half128 = b >> 2;
                const int q_group = b & 3;
                const uint8_t* ql = bq6[kbx].ql + half128 * 64 + (q_group & 1) * 32;
                const uint8_t* qh = bq6[kbx].qh + half128 * 32;
                const int8_t*  sc = bq6[kbx].scales + half128 * 8 + q_group * 2;
                const block_q8_1& bq8 = x[kbx * 8 + b];
                int dot0 = 0, dot1 = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int ql0 = qf4_get_int_b2(ql, l) >> ((q_group >= 2) ? 4 : 0);
                    const int qh0 = qf4_get_int_b2(qh, l) >> (2 * q_group);
                    const int w0  = __vsubss4((ql0 & 0x0F0F0F0F) | ((qh0 & 0x03030303) << 4), 0x20202020);
                    dot0 = qf4_dp4a(w0, qf4_get_int_b4(bq8.qs, l), dot0);

                    const int ql1 = qf4_get_int_b2(ql, 4 + l) >> ((q_group >= 2) ? 4 : 0);
                    const int qh1 = qf4_get_int_b2(qh, 4 + l) >> (2 * q_group);
                    const int w1  = __vsubss4((ql1 & 0x0F0F0F0F) | ((qh1 & 0x03030303) << 4), 0x20202020);
                    dot1 = qf4_dp4a(w1, qf4_get_int_b4(bq8.qs, 4 + l), dot1);
                }
                acc += __half2float(bq6[kbx].d) * __low2float(bq8.ds) * (float)(dot0 * sc[0] + dot1 * sc[1]);
            }
            break;
        }
        case QF4_TYPE_Q3_K: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_q3_K* bq3 = (const block_q3_K*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int b   = idx & 7;
                const int half128 = b >> 2;
                const int l_grp   = b & 3;
                const uint8_t* sbytes = bq3[kbx].scales;
                const uint32_t a0_raw = (uint32_t)sbytes[0] | ((uint32_t)sbytes[1] << 8) | ((uint32_t)sbytes[2] << 16) | ((uint32_t)sbytes[3] << 24);
                const uint32_t a1_raw = (uint32_t)sbytes[4] | ((uint32_t)sbytes[5] << 8) | ((uint32_t)sbytes[6] << 16) | ((uint32_t)sbytes[7] << 24);
                const uint32_t tmp    = (uint32_t)sbytes[8] | ((uint32_t)sbytes[9] << 8) | ((uint32_t)sbytes[10] << 16) | ((uint32_t)sbytes[11] << 24);
                uint32_t w_aux = 0;
                const int b_pair = b >> 1;
                if (b_pair == 0)      w_aux = (a0_raw & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
                else if (b_pair == 1) w_aux = (a1_raw & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
                else if (b_pair == 2) w_aux = ((a0_raw >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
                else                  w_aux = ((a1_raw >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);

                const uint8_t* q = bq3[kbx].qs + 32 * half128;
                const uint8_t* hm = bq3[kbx].hmask;
                const block_q8_1& bq8 = x[kbx * 8 + b];
                const int shift = 2 * l_grp;
                const int mbit  = b;
                int dot0 = 0, dot1 = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int ql0 = (qf4_get_int_b2(q, l) >> shift) & 0x03030303;
                    const int hm0 = (((qf4_get_int_b2(hm, l) >> mbit) & 0x01010101) ^ 0x01010101) << 2;
                    dot0 = qf4_dp4a(__vsubss4(ql0, hm0), qf4_get_int_b4(bq8.qs, l), dot0);

                    const int ql1 = (qf4_get_int_b2(q, 4 + l) >> shift) & 0x03030303;
                    const int hm1 = (((qf4_get_int_b2(hm, 4 + l) >> mbit) & 0x01010101) ^ 0x01010101) << 2;
                    dot1 = qf4_dp4a(__vsubss4(ql1, hm1), qf4_get_int_b4(bq8.qs, 4 + l), dot1);
                }
                const int sc_shift = (b & 1) * 16;
                const int sc0 = (int)((w_aux >> sc_shift) & 0xFFu) - 32;
                const int sc1 = (int)((w_aux >> (sc_shift + 8)) & 0xFFu) - 32;
                acc += __half2float(bq3[kbx].d) * __low2float(bq8.ds) * (float)(dot0 * sc0 + dot1 * sc1);
            }
            break;
        }
        case QF4_TYPE_Q2_K: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_q2_K* bq2 = (const block_q2_K*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int b   = idx & 7;
                const int half128 = b >> 2;
                const int l_grp   = b & 3;
                const uint8_t* q  = bq2[kbx].qs + 32 * half128;
                const uint8_t sc0 = bq2[kbx].scales[2 * b + 0];
                const uint8_t sc1 = bq2[kbx].scales[2 * b + 1];
                const block_q8_1& bq8 = x[kbx * 8 + b];
                const int shift = 2 * l_grp;
                int dot0 = 0, sum0 = 0, dot1 = 0, sum1 = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int u0 = qf4_get_int_b4(bq8.qs, l);
                    const int u1 = qf4_get_int_b4(bq8.qs, 4 + l);
                    dot0 = qf4_dp4a((qf4_get_int_b2(q, l) >> shift) & 0x03030303, u0, dot0);
                    sum0 = qf4_dp4a(0x01010101, u0, sum0);
                    dot1 = qf4_dp4a((qf4_get_int_b2(q, 4 + l) >> shift) & 0x03030303, u1, dot1);
                    sum1 = qf4_dp4a(0x01010101, u1, sum1);
                }
                const float2 dm = __half22float2(bq2[kbx].dm);
                const float d8  = __low2float(bq8.ds);
                acc += d8 * (dm.x * (float)(dot0 * (sc0 & 0x0F) + dot1 * (sc1 & 0x0F))
                           - dm.y * (float)(sum0 * (sc0 >> 4)   + sum1 * (sc1 >> 4)));
            }
            break;
        }
        case QF4_TYPE_IQ2_XXS: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq2_xxs* bq2 = (const block_iq2_xxs*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int q2 = qf4_get_int_b2(bq2[kbx].qs, iqs);
                const uint32_t aux32 = qf4_get_int_b2(bq2[kbx].qs, iqs + 1);
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi = 0;
                #pragma unroll
                for (int k0 = 0; k0 < 8; k0 += 2) {
                    const uint2 grid_pos = __ldg(((const uint2*)iq2xxs_grid) + qf4_get_u8(q2, k0 / 2));
                    const uint32_t signs = qf4_unpack_ksigns(aux32 >> (7 * k0 / 2));
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    sumi = qf4_dp4a(__vsub4(grid_pos.x ^ s0, s0), qf4_get_int_b4(bq8.qs, k0 + 0), sumi);
                    sumi = qf4_dp4a(__vsub4(grid_pos.y ^ s1, s1), qf4_get_int_b4(bq8.qs, k0 + 1), sumi);
                }
                const int ls = (aux32 >> 27) | 1;
                sumi = sumi * ls / 8;
                acc += (__half2float(bq2[kbx].d) * __low2float(bq8.ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_IQ2_XS: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int2 q2p = make_int2(qf4_get_int_b2(bq2[kbx].qs, iqs), qf4_get_int_b2(bq2[kbx].qs, iqs + 1));
                const int ls0 = bq2[kbx].scales[sub] & 0x0F;
                const int ls1 = bq2[kbx].scales[sub] >> 4;
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int q2_val = qf4_get_u16_2(q2p, l0 / 2);
                    const uint2 gp = __ldg(((const uint2*)iq2xs_grid) + (q2_val & 0x1FF));
                    const uint32_t signs = qf4_unpack_ksigns(q2_val >> 9);
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    const int g0 = __vsub4(gp.x ^ s0, s0);
                    const int g1 = __vsub4(gp.y ^ s1, s1);
                    if (l0 < 4) {
                        sumi0 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi0);
                        sumi0 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi0);
                    } else {
                        sumi1 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi1);
                        sumi1 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi1);
                    }
                }
                const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                acc += (__half2float(bq2[kbx].d) * __low2float(bq8.ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_IQ2_S: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq2_s* bq2 = (const block_iq2_s*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int qs_p = qf4_get_int_b2(bq2[kbx].qs, sub);
                const int qh = bq2[kbx].qh[sub];
                const int sp32 = qf4_get_int_b2(bq2[kbx].qs, 8 + sub);
                const int sc0 = 2 * (bq2[kbx].scales[sub] & 0x0F) + 1;
                const int sc1 = 2 * (bq2[kbx].scales[sub] >> 4) + 1;
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int qs_b = qf4_get_u8(qs_p, l0 / 2);
                    const int sp_b = qf4_get_u8(sp32, l0 / 2);
                    const uint2 gp = __ldg((const uint2*)(iq2s_grid + (qs_b | ((qh << (8 - l0)) & 0x300))));
                    const int s0 = __vcmpne4(((sp_b & 0x03) << 7) | ((sp_b & 0x0C) << 21), 0);
                    const int s1 = __vcmpne4(((sp_b & 0x30) << 3) | ((sp_b & 0xC0) << 17), 0);
                    const int g0 = __vsub4((int)gp.x ^ s0, s0);
                    const int g1 = __vsub4((int)gp.y ^ s1, s1);
                    if (l0 < 4) {
                        sumi0 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi0);
                        sumi0 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi0);
                    } else {
                        sumi1 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi1);
                        sumi1 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi1);
                    }
                }
                acc += 0.125f * __half2float(bq2[kbx].d) * __low2float(bq8.ds) * (float)(sumi0 * sc0 + sumi1 * sc1);
            }
            break;
        }
        case QF4_TYPE_IQ3_XXS: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int2 q3p = make_int2(qf4_get_int_b2(bq3[kbx].qs, iqs), qf4_get_int_b2(bq3[kbx].qs, iqs + 1));
                const uint32_t aux32 = qf4_get_int_b2(bq3[kbx].qs, 16 + sub);
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int2 gp = make_int2(
                        __ldg(iq3xxs_grid + qf4_get_u8_2(q3p, l0 + 0)),
                        __ldg(iq3xxs_grid + qf4_get_u8_2(q3p, l0 + 1)));
                    const uint32_t signs = qf4_unpack_ksigns(aux32 >> (7 * l0 / 2));
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    sumi = qf4_dp4a(__vsub4(gp.x ^ s0, s0), qf4_get_int_b4(bq8.qs, l0 + 0), sumi);
                    sumi = qf4_dp4a(__vsub4(gp.y ^ s1, s1), qf4_get_int_b4(bq8.qs, l0 + 1), sumi);
                }
                const int ls = aux32 >> 28;
                acc += 0.25f * __half2float(bq3[kbx].d) * __low2float(bq8.ds) * (float)(2 * ls + 1) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_IQ3_S: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq3_s* bq3 = (const block_iq3_s*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int2 qsp = make_int2(qf4_get_int_b2(bq3[kbx].qs, iqs), qf4_get_int_b2(bq3[kbx].qs, iqs + 1));
                const int qh = bq3[kbx].qh[sub];
                const int sp32 = qf4_get_int_b2(bq3[kbx].signs, sub);
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int sp_b = qf4_get_u8(sp32, l0 / 2);
                    const int2 gp = make_int2(
                        __ldg(iq3s_grid + (qf4_get_u8_2(qsp, l0 + 0) | ((qh << (8 - l0)) & 0x100))),
                        __ldg(iq3s_grid + (qf4_get_u8_2(qsp, l0 + 1) | ((qh << (7 - l0)) & 0x100))));
                    const int s0 = __vcmpne4(((sp_b & 0x03) << 7) | ((sp_b & 0x0C) << 21), 0);
                    const int s1 = __vcmpne4(((sp_b & 0x30) << 3) | ((sp_b & 0xC0) << 17), 0);
                    sumi = qf4_dp4a(__vsub4(gp.x ^ s0, s0), qf4_get_int_b4(bq8.qs, l0 + 0), sumi);
                    sumi = qf4_dp4a(__vsub4(gp.y ^ s1, s1), qf4_get_int_b4(bq8.qs, l0 + 1), sumi);
                }
                sumi *= 1 + 2 * ((bq3[kbx].scales[iqs >> 2] >> ((iqs << 1) & 0x04)) & 0x0F);
                acc += (__half2float(bq3[kbx].d) * __low2float(bq8.ds)) * (float)sumi;
            }
            break;
        }
        case QF4_TYPE_IQ4_XS: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq4_xs* bq4 = (const block_iq4_xs*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 4 * sub;
                const block_q8_1& bq8 = x[kbx * 8 + sub];
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int2 v = qf4_table16_pair(qf4_get_int_b4(bq4[kbx].qs, iqs + j));
                    sumi = qf4_dp4a(v.x, qf4_get_int_b4(bq8.qs, j + 0), sumi);
                    sumi = qf4_dp4a(v.y, qf4_get_int_b4(bq8.qs, j + 4), sumi);
                }
                const int ls = ((bq4[kbx].scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4[kbx].scales_h >> (iqs / 2)) & 0x03) << 4);
                acc += (__half2float(bq4[kbx].d) * __low2float(bq8.ds)) * (float)(sumi * (ls - 32));
            }
            break;
        }
        case QF4_TYPE_IQ1_M: {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq1_m* bq1 = (const block_iq1_m*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int iqs = idx & 7;
                const int qs_p = qf4_get_int_b4(bq1[kbx].qs, iqs);
                const block_q8_1& bq8 = x[kbx * 8 + iqs];
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int qhl = bq1[kbx].qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
                    const int grid = __ldg(iq1s_grid_gpu + (qf4_get_u8(qs_p, l0 / 2) | ((qhl & 0x07) << 8)));
                    const int offset = (qhl & 0x08) ? 0x09090909 : 0x07070707;
                    const int g0 = __vsub4((grid << 3) & 0x78787878, offset);
                    const int g1 = __vsub4((grid >> 1) & 0x78787878, offset);
                    if (l0 < 4) {
                        sumi0 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi0);
                        sumi0 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi0);
                    } else {
                        sumi1 = qf4_dp4a(g0, qf4_get_int_b4(bq8.qs, l0 + 0), sumi1);
                        sumi1 = qf4_dp4a(g1, qf4_get_int_b4(bq8.qs, l0 + 1), sumi1);
                    }
                }
                const uint16_t* sc = (const uint16_t*)bq1[kbx].scales;
                iq1m_scale_t scale;
                scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
                const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
                const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
                const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
                acc += 0.125f * __half2float(scale.f16) * __low2float(bq8.ds) * (float)(sumi0 * sc0 + sumi1 * sc1);
            }
            break;
        }
        case QF4_TYPE_Q2_0: {
            const int n_sub = (n_cols >> 6) * 2;
            const block_q2_0* bq2 = (const block_q2_0*)row;
            for (int idx = lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 1;
                const int iqs = idx & 1;
                const int16_t* qs = (const int16_t*)bq2[kbx].qs + iqs * 4;
                const block_q8_1& bq8 = x[kbx * 2 + iqs];
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q = qs[j];
                    const int qe = __byte_perm(0x020100FFu, 0x020100FFu, q >> 0);
                    const int qo = __byte_perm(0x020100FFu, 0x020100FFu, q >> 2);
                    sumi = qf4_dp4a(qf4_get_int_b4(bq8.qs, j * 2 + 0), __byte_perm(qe, qo, 0x5140), sumi);
                    sumi = qf4_dp4a(qf4_get_int_b4(bq8.qs, j * 2 + 1), __byte_perm(qe, qo, 0x7362), sumi);
                }
                acc += (__half2float(bq2[kbx].d) * __low2float(bq8.ds)) * (float)sumi;
            }
            break;
        }
        default:
            break;
    }
    return acc;
}

template <int LANES>
__device__ __forceinline__ float qf4_subwarp_row_dot_q8_1(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const block_q8_1* __restrict__ x,
    int n_cols,
    int sub_lane)
{
    return qf4_subwarp_sum<LANES>(qf4_subwarp_row_dot_partial<LANES>(ggml_type, row, x, n_cols, sub_lane));
}

__device__ __forceinline__ float qf4_warp_row_dot_q8_1(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const block_q8_1* __restrict__ x,
    int n_cols,
    int lane)
{
    return qf4_subwarp_row_dot_q8_1<32>(ggml_type, row, x, n_cols, lane);
}

// Single-element scalar dequantizer (used for embedding rows, PLE rows, and BF16 conversion)
__device__ __forceinline__ float qf4_dequant_elem(int32_t ggml_type, const uint8_t* row_ptr, int col) {
    switch (ggml_type) {
        case QF4_TYPE_F32:  return ((const float*)row_ptr)[col];
        case QF4_TYPE_F16:  return __half2float(((const half*)row_ptr)[col]);
        case QF4_TYPE_BF16: return qf4_bf16_to_fp32(((const uint16_t*)row_ptr)[col]);
        case QF4_TYPE_Q8_0: {
            const block_q8_0* bq = (const block_q8_0*)row_ptr + (col >> 5);
            return __half2float(bq->d) * (float)bq->qs[col & 31];
        }
        case QF4_TYPE_Q4_0: {
            const block_q4_0* bq = (const block_q4_0*)row_ptr + (col >> 5);
            const int in_b = col & 31;
            const uint8_t qbyte = bq->qs[in_b & 15];
            const int nib = (in_b >= 16) ? (qbyte >> 4) : (qbyte & 0x0F);
            return __half2float(bq->d) * (float)(nib - 8);
        }
        case QF4_TYPE_IQ4_NL: {
            const block_iq4_nl* bq = (const block_iq4_nl*)row_ptr + (col >> 5);
            const int in_b = col & 31;
            const uint8_t qbyte = bq->qs[in_b & 15];
            const int nib = (in_b >= 16) ? (qbyte >> 4) : (qbyte & 0x0F);
            return __half2float(bq->d) * (float)qf4_iq4nl_lut(nib);
        }
        case QF4_TYPE_Q4_K: {
            const block_q4_K* bq = (const block_q4_K*)row_ptr + (col >> 8);
            const int in_b = col & 255;
            const int grp = in_b >> 6;
            const int in_64 = in_b & 63;
            const int hi = in_64 >> 5;
            const int l = in_64 & 31;
            const uint32_t scm = qf4_k_scale_min_u32(bq->scales, grp * 2 + hi);
            const float2 dm = __half22float2(bq->dm);
            const uint8_t qb = bq->qs[grp * 32 + l];
            const int nib = hi ? (qb >> 4) : (qb & 0x0F);
            return dm.x * (float)qf4_get_u8((int)scm, hi) * (float)nib - dm.y * (float)qf4_get_u8((int)scm, hi + 2);
        }
        case QF4_TYPE_Q6_K: {
            const block_q6_K* bq = (const block_q6_K*)row_ptr + (col >> 8);
            const int in_b = col & 255;
            const int half128 = in_b >> 7;
            const int in_128 = in_b & 127;
            const int qg = in_128 >> 5;
            const int l = in_128 & 31;
            const int is = l >> 4;
            const uint8_t ql_b = bq->ql[half128 * 64 + (qg & 1) * 32 + l];
            const uint8_t low4 = (qg >= 2) ? (ql_b >> 4) : (ql_b & 0x0F);
            const uint8_t high2 = (bq->qh[half128 * 32 + l] >> (2 * qg)) & 3;
            const int q6 = (int)(low4 | (high2 << 4)) - 32;
            return __half2float(bq->d) * (float)bq->scales[half128 * 8 + is + qg * 2] * (float)q6;
        }
        case QF4_TYPE_IQ2_XS: {
            const block_iq2_xs* bq = (const block_iq2_xs*)row_ptr + (col >> 8);
            const int in_b = col & 255;
            const int g8   = in_b >> 3;
            const int in_8 = in_b & 7;
            const int sub  = g8 >> 2;
            const int ls   = ((g8 & 2) == 0) ? (bq->scales[sub] & 0x0F) : (bq->scales[sub] >> 4);
            const uint16_t q2 = bq->qs[g8];
            const uint64_t grid_u = __ldg(iq2xs_grid + (q2 & 0x1FFu));
            const int mag = (int)((grid_u >> (8 * in_8)) & 0xFFu);
            const uint8_t sv = (uint8_t)((q2 >> 9) & 0x7Fu);
            const uint8_t signs8 = (uint8_t)(sv ^ ((__popc(sv) & 1u) << 7));
            const float val = ((signs8 >> in_8) & 1u) ? -(float)mag : (float)mag;
            return __half2float(bq->d) * (0.125f * (float)(2 * ls + 1)) * val;
        }
        case QF4_TYPE_IQ3_XXS: {
            const block_iq3_xxs* bq = (const block_iq3_xxs*)row_ptr + (col >> 8);
            const int in_b = col & 255;
            const int sub  = in_b >> 5;
            const int in32 = in_b & 31;
            const int g8   = in32 >> 3;
            const int in_8 = in32 & 7;
            const uint8_t g_idx = bq->qs[sub * 8 + g8 * 2 + (in_8 >> 2)];
            const uint32_t grid4 = __ldg(iq3xxs_grid + g_idx);
            const int mag = (int)((grid4 >> (8 * (in_8 & 3))) & 0xFFu);
            const uint32_t aux32 = (uint32_t)qf4_get_int_b2(bq->qs, 16 + sub);
            const uint8_t sv = (uint8_t)((aux32 >> (7 * g8)) & 0x7Fu);
            const uint8_t signs8 = (uint8_t)(sv ^ ((__popc(sv) & 1u) << 7));
            const int ls = (int)(aux32 >> 28);
            const float val = ((signs8 >> in_8) & 1u) ? -(float)mag : (float)mag;
            return 0.25f * __half2float(bq->d) * (float)(2 * ls + 1) * val;
        }
        default:
            return 0.0f;
    }
}

__global__ void qf4_dequant_q8_0_to_bf16_vec_kernel(
    const block_q8_0* __restrict__ w_q8,
    uint2* __restrict__ w_bf16_vec4,
    size_t total_blocks)
{
    const size_t tid     = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t blk_idx = tid >> 3;
    const int    sub     = (int)(tid & 7);
    if (blk_idx >= total_blocks) return;

    const block_q8_0& bq = w_q8[blk_idx];
    const float d = __half2float(bq.d);
    const int q4  = qf4_get_int_b2(bq.qs, sub);
    const int8_t* qb = (const int8_t*)&q4;
    const uint32_t b0 = qf4_fp32_to_bf16(d * (float)qb[0]);
    const uint32_t b1 = qf4_fp32_to_bf16(d * (float)qb[1]);
    const uint32_t b2 = qf4_fp32_to_bf16(d * (float)qb[2]);
    const uint32_t b3 = qf4_fp32_to_bf16(d * (float)qb[3]);
    w_bf16_vec4[(blk_idx << 3) + (size_t)sub] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

__global__ void qf4_dequant_to_bf16_kernel(
    int32_t ggml_type,
    const uint8_t* __restrict__ w_raw,
    size_t row_bytes,
    uint16_t* __restrict__ w_bf16,
    int n_rows,
    int n_cols)
{
    const size_t total = (size_t)n_rows * n_cols;
    const size_t idx   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / (size_t)n_cols);
    const int col = (int)(idx - (size_t)row * n_cols);
    const float v = qf4_dequant_elem(ggml_type, w_raw + (size_t)row * row_bytes, col);
    w_bf16[idx] = qf4_fp32_to_bf16(v);
}

__global__ void qf4_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = qf4_fp32_to_bf16(src[idx]);
}

// ============================================================================
// Matrix-Vector & Batched Matrix-Matrix Kernels
// ============================================================================

// Shared-memory 2-row x multi-token Q8_0 GEMV/GEMM (`M = 1..MAX_M`, `n_cols <= 4096`):
// Reads each Q8_0 weight block ONCE across all M tokens, and reuses `s_x` across 2 rows in registers!
template <int LANES, int MAX_M>
__global__ void __launch_bounds__(256) qf4_q8_0_multiM_2row_kernel(
    const uint8_t* __restrict__ W,
    size_t row_bytes,
    const block_q8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int M,
    int n_rows,
    int n_cols)
{
    __shared__ block_q8_1 s_x[MAX_M * 128];
    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int n_blocks = n_cols >> 5;
    qf4_copy_q8_1_smem(s_x, x_q8, M * n_blocks, tid, 256);
    __syncthreads();

    const int sub_id   = tid / LANES;
    const int sub_lane = tid % LANES;
    const int row0     = (blockIdx.x * (256 / LANES) + sub_id) * 2;
    const int row1     = row0 + 1;

    const block_q8_0* b0 = (row0 < n_rows) ? (const block_q8_0*)(W + (size_t)row0 * row_bytes) : nullptr;
    const block_q8_0* b1 = (row1 < n_rows) ? (const block_q8_0*)(W + (size_t)row1 * row_bytes) : nullptr;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (b0 != nullptr || b1 != nullptr) {
        for (int ib = sub_lane; ib < n_blocks; ib += LANES) {
            int   w0[8], w1[8];
            float d0 = 0.0f, d1 = 0.0f;
            if (b0 != nullptr) {
                d0 = __half2float(b0[ib].d);
                #pragma unroll
                for (int j = 0; j < 8; ++j) w0[j] = qf4_get_int_b2(b0[ib].qs, j);
            }
            if (b1 != nullptr) {
                d1 = __half2float(b1[ib].d);
                #pragma unroll
                for (int j = 0; j < 8; ++j) w1[j] = qf4_get_int_b2(b1[ib].qs, j);
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const block_q8_1& sx = s_x[m * n_blocks + ib];
                    const int* u4 = (const int*)sx.qs;
                    const float dx = __low2float(sx.ds);
                    if (b0 != nullptr) {
                        int s0 = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) s0 = qf4_dp4a(w0[j], u4[j], s0);
                        acc0[m] += (d0 * dx) * (float)s0;
                    }
                    if (b1 != nullptr) {
                        int s1 = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) s1 = qf4_dp4a(w1[j], u4[j], s1);
                        acc1[m] += (d1 * dx) * (float)s1;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum0 = qf4_subwarp_sum<LANES>(acc0[m]);
            const float sum1 = qf4_subwarp_sum<LANES>(acc1[m]);
            if (sub_lane == 0) {
                if (row0 < n_rows) y[(size_t)m * n_rows + row0] = sum0;
                if (row1 < n_rows) y[(size_t)m * n_rows + row1] = sum1;
            }
        }
    }
}

template <int LANES, int MAX_M>
__global__ void __launch_bounds__(256) qf4_mmvq_multiM_smem_kernel(
    int32_t ggml_type,
    const uint8_t* __restrict__ W,
    size_t row_bytes,
    const block_q8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int M,
    int n_rows,
    int n_cols)
{
    __shared__ block_q8_1 s_x[MAX_M * 128];
    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int n_blocks = n_cols >> 5;
    qf4_copy_q8_1_smem(s_x, x_q8, M * n_blocks, tid, 256);
    __syncthreads();

    const int sub_id   = tid / LANES;
    const int sub_lane = tid % LANES;
    const int row      = blockIdx.x * (256 / LANES) + sub_id;
    const uint8_t* w_row = (row < n_rows) ? (W + (size_t)row * row_bytes) : nullptr;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float partial = (w_row != nullptr)
                ? qf4_subwarp_row_dot_partial<LANES>(ggml_type, w_row, s_x + m * n_blocks, n_cols, sub_lane)
                : 0.0f;
            const float sum = qf4_subwarp_sum<LANES>(partial);
            if (sub_lane == 0 && row < n_rows) {
                y[(size_t)m * n_rows + row] = sum;
            }
        }
    }
}

__global__ void __launch_bounds__(256) qf4_mmvq_batchM_kernel(
    int32_t ggml_type,
    const uint8_t* __restrict__ W,
    size_t row_bytes,
    const block_q8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int M,
    int n_rows,
    int n_cols)
{
    const int row  = blockIdx.x * 8 + threadIdx.y;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_rows || m >= M) return;

    const uint8_t* w_row = W + (size_t)row * row_bytes;
    const block_q8_1* xm = x_q8 + (size_t)m * (n_cols >> 5);
    const float sum = qf4_warp_row_dot_q8_1(ggml_type, w_row, xm, n_cols, lane);
    if (lane == 0) {
        y[(size_t)m * n_rows + row] = sum;
    }
}

__global__ void __launch_bounds__(256) qf4_fp_gemv_batchM_kernel(
    int32_t ggml_type,
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int n_rows,
    int n_cols)
{
    const int row  = blockIdx.x * 8 + threadIdx.y;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_rows || m >= M) return;

    const float* xm = x + (size_t)m * n_cols;
    float acc = 0.0f;
    if (ggml_type == QF4_TYPE_BF16) {
        const uint16_t* wr = (const uint16_t*)W + (size_t)row * n_cols;
        if ((n_cols & 7) == 0 && ((((uintptr_t)wr | (uintptr_t)xm) & 15) == 0)) {
            const uint4* w4 = (const uint4*)wr;
            const float4* x4 = (const float4*)xm;
            for (int j = lane; j < (n_cols >> 3); j += 32) {
                const uint4 u = w4[j];
                const float4 a0 = x4[j * 2 + 0];
                const float4 a1 = x4[j * 2 + 1];
                acc += __uint_as_float(u.x << 16)         * a0.x
                     + __uint_as_float(u.x & 0xFFFF0000u) * a0.y
                     + __uint_as_float(u.y << 16)         * a0.z
                     + __uint_as_float(u.y & 0xFFFF0000u) * a0.w
                     + __uint_as_float(u.z << 16)         * a1.x
                     + __uint_as_float(u.z & 0xFFFF0000u) * a1.y
                     + __uint_as_float(u.w << 16)         * a1.z
                     + __uint_as_float(u.w & 0xFFFF0000u) * a1.w;
            }
        } else {
            for (int j = lane; j < n_cols; j += 32) acc += qf4_bf16_to_fp32(wr[j]) * xm[j];
        }
    } else if (ggml_type == QF4_TYPE_F16) {
        const half* wr = (const half*)W + (size_t)row * n_cols;
        for (int j = lane; j < n_cols; j += 32) acc += __half2float(wr[j]) * xm[j];
    } else {
        const float* wr = (const float*)W + (size_t)row * n_cols;
        for (int j = lane; j < n_cols; j += 32) acc += wr[j] * xm[j];
    }
    acc = qf4_warp_sum(acc);
    if (lane == 0) y[(size_t)m * n_rows + row] = acc;
}

// Single-pass BF16 weight x FP32 multi-token activation kernel (`2 <= M <= 7`):
// Reads `W_bf16` ONCE across all M tokens while preserving full FP32 precision of `x` (identical to M=1)!
template <int MAX_M>
__global__ void __launch_bounds__(256) qf4_bf16_multiM_fp32_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int n_rows,
    int n_cols)
{
    const int row  = blockIdx.x * 8 + threadIdx.y;
    const int lane = threadIdx.x;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (row < n_rows) {
        const uint16_t* wr = W + (size_t)row * n_cols;
        if ((n_cols & 7) == 0 && (((uintptr_t)wr | (uintptr_t)x) & 15) == 0) {
            const uint4* w4 = (const uint4*)wr;
            for (int j = lane; j < (n_cols >> 3); j += 32) {
                const uint4 u = w4[j];
                const float w0 = __uint_as_float(u.x << 16);
                const float w1 = __uint_as_float(u.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(u.y << 16);
                const float w3 = __uint_as_float(u.y & 0xFFFF0000u);
                const float w4v = __uint_as_float(u.z << 16);
                const float w5 = __uint_as_float(u.z & 0xFFFF0000u);
                const float w6 = __uint_as_float(u.w << 16);
                const float w7 = __uint_as_float(u.w & 0xFFFF0000u);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4* xm4 = (const float4*)(x + (size_t)m * n_cols);
                        const float4 a0 = xm4[j * 2 + 0];
                        const float4 a1 = xm4[j * 2 + 1];
                        acc[m] += w0 * a0.x + w1 * a0.y + w2 * a0.z + w3 * a0.w
                                + w4v * a1.x + w5 * a1.y + w6 * a1.z + w7 * a1.w;
                    }
                }
            }
        } else {
            for (int j = lane; j < n_cols; j += 32) {
                const float wv = qf4_bf16_to_fp32(wr[j]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) acc[m] += wv * x[(size_t)m * n_cols + j];
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = qf4_warp_sum(acc[m]);
            if (lane == 0 && row < n_rows) y[(size_t)m * n_rows + row] = sum;
        }
    }
}

static void qf4_cublas_bf16_gemm(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    int dev = 0;
    cudaGetDevice(&dev);
    dev = (dev >= 0 && dev < 2) ? dev : 0;
    if (M >= 32 && g_qf4_cublas[dev] != nullptr && g_qf4_bf16_ws[dev] != nullptr &&
        g_qf4_bf16_ws_bytes[dev] >= (size_t)M * n_cols * sizeof(uint16_t)) {
        uint16_t* x_bf16 = g_qf4_bf16_ws[dev];
        const size_t total = (size_t)M * n_cols;
        qf4_f32_to_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16, total);
        cublasSetStream(g_qf4_cublas[dev], stream);
        const float alpha = 1.0f, beta = 0.0f;
        // Column-major C[n_rows, M] = W^T[n_rows, n_cols] * X[n_cols, M]
        cublasGemmEx(
            g_qf4_cublas[dev],
            CUBLAS_OP_T, CUBLAS_OP_N,
            n_rows, M, n_cols,
            &alpha,
            W_bf16, CUDA_R_16BF, n_cols,
            x_bf16, CUDA_R_16BF, n_cols,
            &beta,
            y_f32, CUDA_R_32F, n_rows,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (M == 2) {
        qf4_bf16_multiM_fp32_kernel<2><<<(n_rows + 7) / 8, dim3(32, 8), 0, stream>>>(
            W_bf16, x_f32, y_f32, 2, n_rows, n_cols);
        return;
    }
    if (M >= 3) {
        for (int m0 = 0; m0 < M; m0 += 7) {
            const int mc = (M - m0 < 7) ? (M - m0) : 7;
            qf4_bf16_multiM_fp32_kernel<7><<<(n_rows + 7) / 8, dim3(32, 8), 0, stream>>>(
                W_bf16, x_f32 + (size_t)m0 * n_cols, y_f32 + (size_t)m0 * n_rows, mc, n_rows, n_cols);
        }
        return;
    }
    dim3 grid((n_rows + 7) / 8, M);
    dim3 block(32, 8);
    qf4_fp_gemv_batchM_kernel<<<grid, block, 0, stream>>>(
        QF4_TYPE_BF16, (const uint8_t*)W_bf16, x_f32, y_f32, M, n_rows, n_cols);
}

// ============================================================================
// 1. Embedding Lookup + Visual Override + 4-Stream HC Broadcast
// ============================================================================

__global__ void qf4_embed_to_hc_batchM_kernel(
    int32_t embd_type,
    const uint8_t* __restrict__ staged_rows,
    size_t row_bytes,
    const int32_t* __restrict__ row_indices,
    const uint16_t* __restrict__ visual_bf16,
    int vis_rel_start,
    int vis_count,
    float* __restrict__ d_R,
    int M,
    int hidden_size,
    int hc_count)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = blockIdx.y;
    if (col >= hidden_size || m >= M) return;

    float v = 0.0f;
    if (visual_bf16 != nullptr && vis_count > 0 && m >= vis_rel_start && m < vis_rel_start + vis_count) {
        v = qf4_bf16_to_fp32(visual_bf16[(size_t)(m - vis_rel_start) * hidden_size + col]);
    } else {
        const int ridx = (row_indices != nullptr) ? row_indices[m] : m;
        v = qf4_dequant_elem(embd_type, staged_rows + (size_t)ridx * row_bytes, col);
    }

    float* rm = d_R + (size_t)m * (hc_count * hidden_size);
    for (int s = 0; s < hc_count; ++s) {
        rm[s * hidden_size + col] = v;
    }
}

// ============================================================================
// 2. 4-Stream Hyper-Connection Read & Write (Qwen4MoeTextGatedResidual)
// ============================================================================

__global__ void __launch_bounds__(256) qf4_hc_stream_rmsnorm_kernel(
    const float* __restrict__ R,
    const float* __restrict__ norm_w,
    float* __restrict__ normed,
    int hidden_size,
    int hc_count,
    float eps)
{
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const size_t base = ((size_t)m * hc_count + s) * hidden_size;
    const float* ws   = norm_w + (size_t)s * hidden_size;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        const float v = R[base + j];
        ss += v * v;
    }
    const float rstd = rsqrtf(qf4_block_sum<8>(ss, smem) / (float)hidden_size + eps);
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        normed[base + j] = R[base + j] * rstd * ws[j];
    }
}

__global__ void qf4_hc_silu_div_kernel(float* __restrict__ h, int n, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = h[i] * inv_hc;
        h[i] = x / (1.0f + expf(-x));
    }
}

__global__ void qf4_hc_inject_act_kernel(float* __restrict__ gates, int n, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = gates[i] * inv_hc;
        gates[i] = 2.0f / (1.0f + expf(-x));
    }
}

__global__ void __launch_bounds__(128) qf4_hc_up_gate_mean_q8_kernel(
    const float* __restrict__ up_raw,
    const float* __restrict__ normed,
    float* __restrict__ x_out,
    block_q8_1* __restrict__ x_q8_out,
    int hidden_size,
    int hc_count)
{
    const int bx   = blockIdx.x * 4 + threadIdx.y; // 32-col block index
    const int lane = threadIdx.x;
    const int col  = bx * 32 + lane;
    const int m    = blockIdx.y;
    if (col >= hidden_size) return;

    const size_t base = (size_t)m * (hc_count * hidden_size);
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const float a = up_raw[base + s * hidden_size + col];
        const float g = 1.0f / (1.0f + expf(-a));
        acc += g * normed[base + s * hidden_size + col];
    }
    const float val = acc * (1.0f / (float)hc_count);
    x_out[(size_t)m * hidden_size + col] = val;

    if (x_q8_out != nullptr) {
        const float xi = qf4_finite_q8(val);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = x_q8_out + (size_t)m * (hidden_size >> 5) + bx;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

__global__ void qf4_hc_write_batchM_kernel(
    float* __restrict__ R,
    const float* __restrict__ sub_out,
    const float* __restrict__ d_cpu_moe_out,
    const float* __restrict__ gates,
    int hidden_size,
    int hc_count,
    int M)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = blockIdx.y;
    if (col >= hidden_size || m >= M) return;

    float sub = sub_out[(size_t)m * hidden_size + col];
    if (d_cpu_moe_out != nullptr) {
        sub += d_cpu_moe_out[(size_t)m * hidden_size + col];
    }
    const float* gm = gates + (size_t)m * hc_count;
    float* rm       = R     + (size_t)m * (hc_count * hidden_size);
    for (int s = 0; s < hc_count; ++s) {
        rm[s * hidden_size + col] += gm[s] * sub;
    }
}

// ============================================================================
// 3. Layer-1 PLE N-Gram Gated Dilated Conv Block (Qwen4MoeTextPLELayer)
// ============================================================================

__global__ void qf4_ple_dequant_batchM_kernel(
    int32_t ple_type,
    const uint8_t* __restrict__ staged_rows,
    size_t head_row_bytes,
    int n_heads,
    int head_dim,
    float* __restrict__ dst_f32,
    block_q8_1* __restrict__ dst_q8,
    int M)
{
    const int ple_dim = n_heads * head_dim;
    const int b32     = blockIdx.x; // 32-element block in [0, ple_dim/32)
    const int m       = blockIdx.y;
    const int lane    = threadIdx.x;
    const int col     = b32 * 32 + lane;
    if (col >= ple_dim || m >= M) return;

    const int h      = col / head_dim;
    const int in_h   = col - h * head_dim;
    const uint8_t* r = staged_rows + ((size_t)m * n_heads + h) * head_row_bytes;
    const float val  = qf4_dequant_elem(ple_type, r, in_h);
    dst_f32[(size_t)m * ple_dim + col] = val;

    if (dst_q8 != nullptr) {
        const float xi = qf4_finite_q8(val);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = dst_q8 + (size_t)m * (ple_dim >> 5) + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

__global__ void __launch_bounds__(256) qf4_ple_gate_kernel(
    const float* __restrict__ R,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ norm_k,
    const float* __restrict__ norm_q,
    const float* __restrict__ norm_c,
    float* __restrict__ gated_out,
    float* __restrict__ normd_out,
    int hidden_size,
    int hc_count,
    float eps)
{
    __shared__ float smem[8];
    const int s = blockIdx.x; // 0..hc_count-1
    const int m = blockIdx.y; // 0..M-1
    const int hc_total = hc_count * hidden_size;
    const size_t s_off = (size_t)s * hidden_size;
    const size_t t_off = (size_t)m * hc_total + s_off;
    const float* val_m = val + (size_t)m * hidden_size;

    float sk = 0.0f, sq = 0.0f;
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        const float kv = key[t_off + j];
        const float qv = R[t_off + j];
        sk += kv * kv;
        sq += qv * qv;
    }
    const float rk = rsqrtf(qf4_block_sum<8>(sk, smem) / (float)hidden_size + eps);
    const float rq = rsqrtf(qf4_block_sum<8>(sq, smem) / (float)hidden_size + eps);

    float dot = 0.0f;
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        const float kn = key[t_off + j] * rk * norm_k[s_off + j];
        const float qn = R[t_off + j]   * rq * norm_q[s_off + j];
        dot += kn * qn;
    }
    const float g_raw = qf4_block_sum<8>(dot, smem) * rsqrtf((float)hidden_size);
    const float sgn   = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    const float gate  = 1.0f / (1.0f + expf(-sgn * sqrtf(fmaxf(fabsf(g_raw), 1e-6f))));

    float sg = 0.0f;
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        const float gv = val_m[j] * gate;
        gated_out[t_off + j] = gv;
        sg += gv * gv;
    }
    const float rg = rsqrtf(qf4_block_sum<8>(sg, smem) / (float)hidden_size + eps);
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        normd_out[t_off + j] = gated_out[t_off + j] * rg * norm_c[s_off + j];
    }
}

__global__ void qf4_ple_conv_update_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normd,
    const void* __restrict__ conv_w,
    int32_t conv_type,
    float* __restrict__ hist,
    int hc_total,
    int M,
    float* __restrict__ hist_after_m0_out,
    float* __restrict__ hist_after_m1_out)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_total) return;

    float w0, w1, w2, w3;
    if (conv_type == QF4_TYPE_F16) {
        const half* wh = (const half*)conv_w + (size_t)ch * 4;
        w0 = __half2float(wh[0]); w1 = __half2float(wh[1]); w2 = __half2float(wh[2]); w3 = __half2float(wh[3]);
    } else if (conv_type == QF4_TYPE_BF16) {
        const uint16_t* wb = (const uint16_t*)conv_w + (size_t)ch * 4;
        w0 = qf4_bf16_to_fp32(wb[0]); w1 = qf4_bf16_to_fp32(wb[1]); w2 = qf4_bf16_to_fp32(wb[2]); w3 = qf4_bf16_to_fp32(wb[3]);
    } else {
        const float* wf = (const float*)conv_w + (size_t)ch * 4;
        w0 = wf[0]; w1 = wf[1]; w2 = wf[2]; w3 = wf[3];
    }

    float pad[10];
    #pragma unroll
    for (int i = 0; i < 9; ++i) pad[i] = hist[(size_t)i * hc_total + ch];

    for (int m = 0; m < M; ++m) {
        const size_t off = (size_t)m * hc_total + ch;
        pad[9] = normd[off];
        const float s = w0 * pad[0] + w1 * pad[3] + w2 * pad[6] + w3 * pad[9];
        const float silu_s = s / (1.0f + expf(-s));
        R[off] += gated[off] + silu_s;
        #pragma unroll
        for (int i = 0; i < 9; ++i) pad[i] = pad[i + 1];
        if (m == 0 && hist_after_m0_out != nullptr) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) hist_after_m0_out[(size_t)i * hc_total + ch] = pad[i];
        } else if (m == 1 && hist_after_m1_out != nullptr) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) hist_after_m1_out[(size_t)i * hc_total + ch] = pad[i];
        }
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) hist[(size_t)i * hc_total + ch] = pad[i];
}

// ============================================================================
// 4. Gated DeltaNet Linear Attention (Qwen4MoeTextGatedDeltaNet)
// ============================================================================
// Official head grouping (modeling_qwen4_moe.py L280-282):
//   `query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)`
//   => qk_h = h / (gdn_v_heads / gdn_k_heads)
// ============================================================================

__global__ void __launch_bounds__(128) qf4_gdn_conv_silu_l2norm_batchM_kernel(
    float* __restrict__ conv_state,
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ qkv_out,
    int n_k_heads,
    int head_dim,
    int qkv_dim,
    int M,
    float eps,
    float* __restrict__ conv_after_m0_out,
    float* __restrict__ conv_after_m1_out)
{
    __shared__ float smem[4];
    const int blk = blockIdx.x; // 0 .. qkv_dim / head_dim - 1
    const int d   = threadIdx.x;
    if (d >= head_dim) return;
    const int c   = blk * head_dim + d;
    if (c >= qkv_dim) return;

    float s0 = conv_state[0 * qkv_dim + c];
    float s1 = conv_state[1 * qkv_dim + c];
    float s2 = conv_state[2 * qkv_dim + c];
    const float4 w = ((const float4*)conv_w)[c];
    const bool is_qk = (blk < 2 * n_k_heads);
    const float q_scale = (blk < n_k_heads) ? rsqrtf((float)head_dim) : 1.0f;

    for (int m = 0; m < M; ++m) {
        const size_t off = (size_t)m * qkv_dim + c;
        const float s3 = qkv_in[off];
        const float v  = s0 * w.x + s1 * w.y + s2 * w.z + s3 * w.w;
        float act = v / (1.0f + expf(-v));
        if (is_qk) {
            const float ss = qf4_block_sum<4>(act * act, smem);
            act = act * rsqrtf(ss + eps) * q_scale;
        }
        qkv_out[off] = act;
        s0 = s1; s1 = s2; s2 = s3;
        if (m == 0 && conv_after_m0_out != nullptr) {
            conv_after_m0_out[0 * qkv_dim + c] = s0;
            conv_after_m0_out[1 * qkv_dim + c] = s1;
            conv_after_m0_out[2 * qkv_dim + c] = s2;
        } else if (m == 1 && conv_after_m1_out != nullptr) {
            conv_after_m1_out[0 * qkv_dim + c] = s0;
            conv_after_m1_out[1 * qkv_dim + c] = s1;
            conv_after_m1_out[2 * qkv_dim + c] = s2;
        }
    }

    conv_state[0 * qkv_dim + c] = s0;
    conv_state[1 * qkv_dim + c] = s1;
    conv_state[2 * qkv_dim + c] = s2;
}

__global__ void qf4_gdn_gate_beta_act_kernel(
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int n_v_heads,
    int M)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_v_heads) return;
    const int h = idx % n_v_heads;
    const float x_dt = a_raw[idx] + dt_bias[h];
    const float sp   = (x_dt > 20.0f) ? x_dt : logf(1.0f + expf(x_dt));
    g_out[idx]       = ssm_a[h] * sp;
    beta_out[idx]    = 1.0f / (1.0f + expf(-b_raw[idx]));
}

// Register-resident 128x128 GDN recurrence + Head RMSNormGated + Q8_1 quantization
// Launch: <<<gdn_v_heads, dim3(128, 4)>>> (512 threads; supports head_dim == 128 fast path & general fallback)
__global__ void __launch_bounds__(512, 1) qf4_gdn_recurrence_norm_q8_kernel(
    float* __restrict__ ssm_state,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ z_in,
    float* __restrict__ gated_out,
    block_q8_1* __restrict__ q8_out,
    int n_k_heads,
    int n_v_heads,
    int qkv_dim,
    int qk_dim,
    int v_dim,
    int M,
    float eps,
    bool sigmoid_gate,
    float* __restrict__ ssm_after_m0_out,
    float* __restrict__ ssm_after_m1_out)
{
    __shared__ float q_sh[128];
    __shared__ float k_sh[128];
    __shared__ float s_red_kv[4][128];
    __shared__ float s_red_qv[4][128];
    __shared__ float smem_norm[4];
    __shared__ float s_kq[4];

    const int h         = blockIdx.x;  // 0..n_v_heads-1
    const int j         = threadIdx.x; // 0..127
    const int rg        = threadIdx.y; // 0..3
    const int group_rep = n_v_heads / n_k_heads;
    const int qk_h      = h / group_rep; // Official repeat_interleave grouping!
    const int i_base    = rg * 32;

    float* S = ssm_state + (size_t)h * (128 * 128);
    float s_reg[32];
    #pragma unroll
    for (int u = 0; u < 32; ++u) {
        s_reg[u] = S[(i_base + u) * 128 + j];
    }
    const float norm_w_j = (rg == 0) ? ssm_norm[j] : 0.0f;

    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_conv + (size_t)m * qkv_dim;
        if (rg == 0) {
            const float qv = qkv_m[qk_h * 128 + j];
            const float kv = qkv_m[qk_dim + qk_h * 128 + j];
            q_sh[j] = qv;
            k_sh[j] = kv;
            const float kq_w = qf4_warp_sum(qv * kv);
            if ((j & 31) == 0) s_kq[j >> 5] = kq_w;
        }
        __syncthreads();

        const float kq_dot = s_kq[0] + s_kq[1] + s_kq[2] + s_kq[3];
        const float decay  = expf(g_in[(size_t)m * n_v_heads + h]);
        const float beta   = beta_in[(size_t)m * n_v_heads + h];
        const float v_j    = qkv_m[2 * qk_dim + h * 128 + j];

        float kv_part = 0.0f, qv_part = 0.0f;
        #pragma unroll
        for (int u = 0; u < 32; ++u) {
            const float sd = s_reg[u] * decay;
            s_reg[u] = sd;
            kv_part += sd * k_sh[i_base + u];
            qv_part += sd * q_sh[i_base + u];
        }
        s_red_kv[rg][j] = kv_part;
        s_red_qv[rg][j] = qv_part;
        __syncthreads();

        const float kv_j    = s_red_kv[0][j] + s_red_kv[1][j] + s_red_kv[2][j] + s_red_kv[3][j];
        const float qv_j    = s_red_qv[0][j] + s_red_qv[1][j] + s_red_qv[2][j] + s_red_qv[3][j];
        const float delta_j = (v_j - kv_j) * beta;
        const float out_j   = qv_j + delta_j * kq_dot;

        #pragma unroll
        for (int u = 0; u < 32; ++u) {
            s_reg[u] += k_sh[i_base + u] * delta_j;
        }
        if (m == 0 && ssm_after_m0_out != nullptr) {
            float* S0 = ssm_after_m0_out + (size_t)h * (128 * 128);
            #pragma unroll
            for (int u = 0; u < 32; ++u) {
                S0[(i_base + u) * 128 + j] = s_reg[u];
            }
        } else if (m == 1 && ssm_after_m1_out != nullptr) {
            float* S1 = ssm_after_m1_out + (size_t)h * (128 * 128);
            #pragma unroll
            for (int u = 0; u < 32; ++u) {
                S1[(i_base + u) * 128 + j] = s_reg[u];
            }
        }

        if (rg == 0) {
            const float wss = qf4_warp_sum(out_j * out_j);
            if ((j & 31) == 0) smem_norm[j >> 5] = wss;
        }
        __syncthreads();

        if (rg == 0) {
            const float rstd = rsqrtf((smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3]) * (1.0f / 128.0f) + eps);
            const size_t idx = (size_t)m * v_dim + h * 128 + j;
            const float normed = out_j * rstd * norm_w_j;
            const float zv = z_in[idx];
            const float gv = sigmoid_gate
                ? (normed / (1.0f + expf(-zv)))
                : (normed * (zv / (1.0f + expf(-zv))));
            gated_out[idx] = gv;

            if (q8_out != nullptr) {
                const int lane = j & 31;
                const float xi = qf4_finite_q8(gv);
                float amax = fabsf(xi);
                float sum  = xi;
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
                }
                const float d = amax * (1.0f / 127.0f);
                block_q8_1* blk = q8_out + (size_t)m * (v_dim >> 5) + h * 4 + (j >> 5);
                blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
                if (lane == 0) {
                    blk->ds = make_half2(__float2half(d), __float2half(sum));
                }
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < 32; ++u) {
        S[(i_base + u) * 128 + j] = s_reg[u];
    }
}

// General fallback GDN recurrence when head_dim != 128 (e.g. unit-test micro configs)
__global__ void qf4_gdn_recurrence_general_kernel(
    float* __restrict__ ssm_state,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ z_in,
    float* __restrict__ gated_out,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int M,
    float eps,
    bool sigmoid_gate,
    float* __restrict__ ssm_after_m0_out,
    float* __restrict__ ssm_after_m1_out)
{
    const int h   = blockIdx.x;
    const int j   = threadIdx.x;
    if (h >= n_v_heads || j >= head_dim) return;
    __shared__ float smem[8];

    const int qk_dim = n_k_heads * head_dim;
    const int v_dim  = n_v_heads * head_dim;
    const int qkv_dim = 2 * qk_dim + v_dim;
    const int qk_h   = h / (n_v_heads / n_k_heads);
    float* S         = ssm_state + (size_t)h * (head_dim * head_dim);

    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_conv + (size_t)m * qkv_dim;
        const float* q_ptr = qkv_m + qk_h * head_dim;
        const float* k_ptr = qkv_m + qk_dim + qk_h * head_dim;
        const float decay  = expf(g_in[(size_t)m * n_v_heads + h]);
        const float beta   = beta_in[(size_t)m * n_v_heads + h];
        const float v_j    = qkv_m[2 * qk_dim + h * head_dim + j];

        float kv_mem = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            const float sd = S[i * head_dim + j] * decay;
            S[i * head_dim + j] = sd;
            kv_mem += sd * k_ptr[i];
        }
        const float delta_j = (v_j - kv_mem) * beta;
        float out_j = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            const float s_new = S[i * head_dim + j] + k_ptr[i] * delta_j;
            S[i * head_dim + j] = s_new;
            out_j += s_new * q_ptr[i];
        }
        if (m == 0 && ssm_after_m0_out != nullptr) {
            float* S0 = ssm_after_m0_out + (size_t)h * (head_dim * head_dim);
            for (int i = 0; i < head_dim; ++i) {
                S0[i * head_dim + j] = S[i * head_dim + j];
            }
        } else if (m == 1 && ssm_after_m1_out != nullptr) {
            float* S1 = ssm_after_m1_out + (size_t)h * (head_dim * head_dim);
            for (int i = 0; i < head_dim; ++i) {
                S1[i * head_dim + j] = S[i * head_dim + j];
            }
        }
        __syncthreads();

        // Compute head RMS across threads 0..head_dim-1
        float ss = out_j * out_j;
        ss = qf4_warp_sum(ss);
        if ((j & 31) == 0) smem[j >> 5] = ss;
        __syncthreads();
        float total_ss = 0.0f;
        const int n_warps = (head_dim + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) total_ss += smem[w];
        const float rstd = rsqrtf(total_ss / (float)head_dim + eps);
        const size_t idx = (size_t)m * v_dim + h * head_dim + j;
        const float normed = out_j * rstd * ssm_norm[j];
        const float zv = z_in[idx];
        gated_out[idx] = sigmoid_gate
            ? (normed / (1.0f + expf(-zv)))
            : (normed * (zv / (1.0f + expf(-zv))));
        __syncthreads();
    }
}

// ============================================================================
// 5. Query-Sparse Attention (QSA) + 3D Interleaved M-RoPE + Sparse Indexer
// ============================================================================

__global__ void __launch_bounds__(256) qf4_qsa_prep_qkv_idx_kernel(
    const float* __restrict__ q_gate,
    const float* __restrict__ q_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ idx_pooled,
    float* __restrict__ idx_tail,
    float* __restrict__ idx_q,
    const float* __restrict__ idx_q_norm,
    int pos_start,
    const int32_t* __restrict__ mrope_pos,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float rope_theta,
    int sec_h,
    int sec_w,
    int idx_q_heads,
    int idx_head_dim,
    int idx_block_size,
    float eps)
{
    __shared__ float smem[8];
    __shared__ float s_vec[256];

    const int bx = blockIdx.x;
    const int m  = blockIdx.y;
    const int d  = threadIdx.x;
    const int pos = pos_start + m;

    int pos_t = pos, pos_h = pos, pos_w = pos;
    if (mrope_pos != nullptr) {
        pos_t = mrope_pos[m * 3 + 0];
        pos_h = mrope_pos[m * 3 + 1];
        pos_w = mrope_pos[m * 3 + 2];
    }

    if (bx < n_q_heads) {
        if (d >= head_dim) return;
        const int h = bx;
        const size_t h_idx = (size_t)m * n_q_heads + h;
        const float* src = q_gate + h_idx * (2 * head_dim);
        float* qh = q_out    + h_idx * head_dim;
        float* gh = gate_out + h_idx * head_dim;

        const float v = src[d];
        gh[d] = src[head_dim + d];

        float wss = qf4_warp_sum(v * v);
        if ((d & 31) == 0) smem[d >> 5] = wss;
        __syncthreads();
        float tot_ss = 0.0f;
        for (int w = 0; w < ((head_dim + 31) >> 5); ++w) tot_ss += smem[w];
        s_vec[d] = v * rsqrtf(tot_ss / (float)head_dim + eps) * q_norm[d];
        __syncthreads();

        qf4_mrope_neox_elem(s_vec, d, rope_dim, pos_t, pos_h, pos_w, sec_h, sec_w, rope_theta);
        __syncthreads();
        qh[d] = s_vec[d];
    } else if (bx < n_q_heads + n_kv_heads) {
        if (d >= head_dim) return;
        const int kh_id = bx - n_q_heads;
        const size_t in_off = ((size_t)m * n_kv_heads + kh_id) * head_dim;
        uint16_t* kh = k_cache + (size_t)pos * (n_kv_heads * head_dim) + kh_id * head_dim;
        uint16_t* vh = v_cache + (size_t)pos * (n_kv_heads * head_dim) + kh_id * head_dim;

        const float kv = k_in[in_off + d];
        vh[d] = qf4_fp32_to_bf16(v_in[in_off + d]);

        float wss = qf4_warp_sum(kv * kv);
        if ((d & 31) == 0) smem[d >> 5] = wss;
        __syncthreads();
        float tot_ss = 0.0f;
        for (int w = 0; w < ((head_dim + 31) >> 5); ++w) tot_ss += smem[w];
        s_vec[d] = kv * rsqrtf(tot_ss / (float)head_dim + eps) * k_norm[d];
        __syncthreads();

        qf4_mrope_neox_elem(s_vec, d, rope_dim, pos_t, pos_h, pos_w, sec_h, sec_w, rope_theta);
        __syncthreads();
        kh[d] = qf4_fp32_to_bf16(s_vec[d]);
    } else if (bx < n_q_heads + n_kv_heads + idx_q_heads) {
        if (d >= idx_head_dim) return;
        const int ih = bx - (n_q_heads + n_kv_heads);
        float* qh = idx_q + ((size_t)m * idx_q_heads + ih) * idx_head_dim;
        const float v = qh[d];

        float wss = qf4_warp_sum(v * v);
        if ((d & 31) == 0) smem[d >> 5] = wss;
        __syncthreads();
        float tot_ss = 0.0f;
        for (int w = 0; w < ((idx_head_dim + 31) >> 5); ++w) tot_ss += smem[w];
        s_vec[d] = v * rsqrtf(tot_ss / (float)idx_head_dim + eps) * idx_q_norm[d];
        __syncthreads();

        qf4_mrope_neox_elem(s_vec, d, rope_dim, pos_t, pos_h, pos_w, sec_h, sec_w, rope_theta);
        __syncthreads();
        qh[d] = s_vec[d];
    }
}

// Sequential-safe Indexer K compression across M tokens (1 block of 256 threads):
// Stores raw K + group-start 3D M-RoPE coords in idx_tail (layout: [idx_block_size, idx_head_dim + 3] floats)
// and writes compressed, normed, group-start-RoPE-rotated keys to idx_pooled[b, idx_head_dim].
__global__ void __launch_bounds__(256) qf4_qsa_indexer_update_k_kernel(
    const float* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ idx_pooled,
    float* __restrict__ idx_tail,
    int pos_start,
    const int32_t* __restrict__ mrope_pos,
    int M,
    int idx_head_dim,
    int idx_block_size,
    int rope_dim,
    float rope_theta,
    int sec_h,
    int sec_w,
    float eps,
    float* __restrict__ idx_tail_after_m0_out,
    float* __restrict__ idx_tail_after_m1_out)
{
    __shared__ float smem[8];
    __shared__ float s_vec[256];
    const int d = threadIdx.x;
    const int tail_stride = idx_head_dim + 3;

    for (int m = 0; m < M; ++m) {
        const int pos  = pos_start + m;
        const int slot = pos % idx_block_size;
        int pos_t = pos, pos_h = pos, pos_w = pos;
        if (mrope_pos != nullptr) {
            pos_t = mrope_pos[m * 3 + 0];
            pos_h = mrope_pos[m * 3 + 1];
            pos_w = mrope_pos[m * 3 + 2];
        }

        if (d < idx_head_dim) {
            idx_tail[slot * tail_stride + d] = idx_k_raw[(size_t)m * idx_head_dim + d];
        }
        if (d == 0) {
            idx_tail[slot * tail_stride + idx_head_dim + 0] = (float)pos_t;
            idx_tail[slot * tail_stride + idx_head_dim + 1] = (float)pos_h;
            idx_tail[slot * tail_stride + idx_head_dim + 2] = (float)pos_w;
        }
        __syncthreads();
        if (m == 0 && idx_tail_after_m0_out != nullptr) {
            for (int i = d; i < idx_block_size * tail_stride; i += 256) {
                idx_tail_after_m0_out[i] = idx_tail[i];
            }
            __syncthreads();
        } else if (m == 1 && idx_tail_after_m1_out != nullptr) {
            for (int i = d; i < idx_block_size * tail_stride; i += 256) {
                idx_tail_after_m1_out[i] = idx_tail[i];
            }
            __syncthreads();
        }

        if (slot == idx_block_size - 1) {
            const int b = pos / idx_block_size;
            float mean_v = 0.0f;
            if (d < idx_head_dim) {
                float sum = 0.0f;
                for (int s = 0; s < idx_block_size; ++s) {
                    sum += idx_tail[s * tail_stride + d];
                }
                mean_v = sum * (1.0f / (float)idx_block_size);
            }
            float wss = qf4_warp_sum((d < idx_head_dim) ? (mean_v * mean_v) : 0.0f);
            if ((d & 31) == 0) smem[d >> 5] = wss;
            __syncthreads();

            if (d < idx_head_dim) {
                float tot_ss = 0.0f;
                for (int w = 0; w < ((idx_head_dim + 31) >> 5); ++w) tot_ss += smem[w];
                s_vec[d] = mean_v * rsqrtf(tot_ss / (float)idx_head_dim + eps) * idx_k_norm[d];
            }
            __syncthreads();

            // Group-start 3D M-RoPE coordinates (slot 0 of the completed group!)
            const int g_pt = (int)idx_tail[0 * tail_stride + idx_head_dim + 0];
            const int g_ph = (int)idx_tail[0 * tail_stride + idx_head_dim + 1];
            const int g_pw = (int)idx_tail[0 * tail_stride + idx_head_dim + 2];
            if (d < idx_head_dim) {
                qf4_mrope_neox_elem(s_vec, d, rope_dim, g_pt, g_ph, g_pw, sec_h, sec_w, rope_theta);
            }
            __syncthreads();

            if (d < idx_head_dim) {
                idx_pooled[(size_t)b * idx_head_dim + d] = s_vec[d];
            }
            __syncthreads();
        }
    }
}

// Score complete compressed blocks [0, full_blocks) for query token m
__global__ void __launch_bounds__(256) qf4_qsa_indexer_score_kernel(
    const float* __restrict__ idx_pooled,
    const float* __restrict__ q_idx_m,
    float* __restrict__ block_scores,
    int full_blocks,
    int idx_q_heads,
    int idx_head_dim)
{
    const int b    = blockIdx.x * 8 + threadIdx.y;
    const int lane = threadIdx.x;
    if (b >= full_blocks) return;

    const float* kb = idx_pooled + (size_t)b * idx_head_dim;
    float total = 0.0f;
    for (int h = 0; h < idx_q_heads; ++h) {
        const float* qh = q_idx_m + (size_t)h * idx_head_dim;
        float prod = 0.0f;
        for (int d = lane; d < idx_head_dim; d += 32) {
            prod += kb[d] * qh[d];
        }
        const float dot = qf4_warp_sum(prod);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) {
        block_scores[b] = total * rsqrtf((float)idx_head_dim);
    }
}

// Select top-(idx_topk / idx_block_size) complete blocks + tail tokens into sel_indices[m, max_sel], returning count in out_counts[m]
__global__ void __launch_bounds__(256) qf4_qsa_indexer_select_topk_kernel(
    const float* __restrict__ block_scores,
    int32_t* __restrict__ sel_indices,
    int32_t* __restrict__ out_count,
    int n_kv,
    int idx_block_size,
    int idx_topk)
{
    __shared__ float s_min[8];
    __shared__ float s_max[8];
    __shared__ int   s_cnt[2][8];
    __shared__ float s_lo, s_hi;
    __shared__ int   s_written;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int full_blocks  = n_kv / idx_block_size;
    const int tail_start   = full_blocks * idx_block_size;
    const int tail_valid   = n_kv - tail_start;
    const int group_budget = idx_topk / idx_block_size;

    if (tid == 0) {
        int w = 0;
        for (int t = 0; t < tail_valid; ++t) {
            sel_indices[w++] = tail_start + t;
        }
        s_written = w;
    }
    __syncthreads();

    if (full_blocks <= 0 || group_budget <= 0) {
        if (tid == 0) *out_count = s_written;
        return;
    }

    if (full_blocks <= group_budget) {
        for (int b = tid; b < full_blocks; b += 256) {
            const int dst = atomicAdd(&s_written, idx_block_size);
            for (int t = 0; t < idx_block_size; ++t) {
                sel_indices[dst + t] = b * idx_block_size + t;
            }
        }
        __syncthreads();
        if (tid == 0) *out_count = s_written;
        return;
    }

    float l_min = 1e30f, l_max = -1e30f;
    for (int b = tid; b < full_blocks; b += 256) {
        const float v = block_scores[b];
        l_min = fminf(l_min, v);
        l_max = fmaxf(l_max, v);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        l_min = fminf(l_min, __shfl_xor_sync(0xFFFFFFFFu, l_min, mask, 32));
        l_max = fmaxf(l_max, __shfl_xor_sync(0xFFFFFFFFu, l_max, mask, 32));
    }
    if (lane == 0) { s_min[warp] = l_min; s_max[warp] = l_max; }
    __syncthreads();

    if (warp == 0) {
        l_min = (lane < 8) ? s_min[lane] : 1e30f;
        l_max = (lane < 8) ? s_max[lane] : -1e30f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            l_min = fminf(l_min, __shfl_xor_sync(0xFFFFFFFFu, l_min, mask, 32));
            l_max = fmaxf(l_max, __shfl_xor_sync(0xFFFFFFFFu, l_max, mask, 32));
        }
        if (lane == 0) { s_lo = l_min; s_hi = l_max + 1e-5f; }
    }
    __syncthreads();

    float lo = s_lo, hi = s_hi;
    for (int iter = 0; iter < 20; ++iter) {
        const float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int b = tid; b < full_blocks; b += 256) {
            if (block_scores[b] >= mid) c++;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            c += __shfl_xor_sync(0xFFFFFFFFu, c, mask, 32);
        }
        if (lane == 0) s_cnt[iter & 1][warp] = c;
        __syncthreads();
        const int* sc = s_cnt[iter & 1];
        const int tot = sc[0] + sc[1] + sc[2] + sc[3] + sc[4] + sc[5] + sc[6] + sc[7];
        if (tot >= group_budget) lo = mid;
        else                     hi = mid;
    }

    const int max_total_tokens = tail_valid + group_budget * idx_block_size;
    for (int b = tid; b < full_blocks; b += 256) {
        if (block_scores[b] >= hi) {
            const int dst = atomicAdd(&s_written, idx_block_size);
            if (dst + idx_block_size <= max_total_tokens) {
                for (int t = 0; t < idx_block_size; ++t) {
                    sel_indices[dst + t] = b * idx_block_size + t;
                }
            }
        }
    }
    __syncthreads();

    if (s_written < max_total_tokens) {
        // Deterministic tie-break from lowest block index upward (matches stable sort / topk)
        if (tid == 0) {
            for (int b = 0; b < full_blocks && s_written < max_total_tokens; ++b) {
                const float v = block_scores[b];
                if (v >= lo && v < hi) {
                    for (int t = 0; t < idx_block_size; ++t) {
                        sel_indices[s_written++] = b * idx_block_size + t;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        *out_count = (s_written < max_total_tokens) ? s_written : max_total_tokens;
    }
}

// Online-Softmax Flash-Decoding Attention + Sigmoid Output Gate + Q8_1 Quantization
// Launch: grid = dim3(n_q_heads, M), block = dim3(32, 8) (8 warps cooperatively sweep KV positions!)
__global__ void __launch_bounds__(256) qf4_qsa_flash_attn_gate_q8_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ sel_indices,
    const int32_t* __restrict__ sel_counts,
    int max_sel_stride,
    int pos_start,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float* __restrict__ attn_gated_out,
    block_q8_1* __restrict__ q8_out)
{
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256]; // supports head_dim up to 256

    const int qh   = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    const int kv_group = n_q_heads / n_kv_heads;
    const int kv_h     = qh / kv_group;
    const float scale  = rsqrtf((float)head_dim);

    const size_t q_off = ((size_t)m * n_q_heads + qh) * head_dim;
    const float* q_vec = q_in + q_off;

    const bool is_sparse = (sel_indices != nullptr && sel_counts != nullptr && sel_counts[m] > 0);
    const int n_attend   = is_sparse ? sel_counts[m] : (pos_start + m + 1);
    const int32_t* sel_m = is_sparse ? (sel_indices + (size_t)m * max_sel_stride) : nullptr;

    float q_reg[8];
    float acc_reg[8];
    const int n_u = (head_dim + 31) >> 5;
    float m_w = -1e30f;
    float l_w = 0.0f;

    if (head_dim == 256) {
        const int d0 = lane * 8;
        const float4 qf0 = *((const float4*)(q_vec + d0));
        const float4 qf1 = *((const float4*)(q_vec + d0 + 4));
        q_reg[0] = qf0.x * scale; q_reg[1] = qf0.y * scale; q_reg[2] = qf0.z * scale; q_reg[3] = qf0.w * scale;
        q_reg[4] = qf1.x * scale; q_reg[5] = qf1.y * scale; q_reg[6] = qf1.z * scale; q_reg[7] = qf1.w * scale;
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc_reg[u] = 0.0f;

        for (int s = warp; s < n_attend; s += 8) {
            const int kv_pos = is_sparse ? sel_m[s] : s;
            const size_t kv_off = ((size_t)kv_pos * n_kv_heads + kv_h) * 256;
            const uint4 ku = __ldg(((const uint4*)(k_cache + kv_off)) + lane);

            const float dot = q_reg[0] * __uint_as_float(ku.x << 16) + q_reg[1] * __uint_as_float(ku.x & 0xFFFF0000u)
                            + q_reg[2] * __uint_as_float(ku.y << 16) + q_reg[3] * __uint_as_float(ku.y & 0xFFFF0000u)
                            + q_reg[4] * __uint_as_float(ku.z << 16) + q_reg[5] * __uint_as_float(ku.z & 0xFFFF0000u)
                            + q_reg[6] * __uint_as_float(ku.w << 16) + q_reg[7] * __uint_as_float(ku.w & 0xFFFF0000u);
            const float score = qf4_warp_sum(dot);

            if (score > m_w) {
                const float alpha = expf(m_w - score);
                m_w = score;
                l_w = l_w * alpha + 1.0f;
                const uint4 vu = __ldg(((const uint4*)(v_cache + kv_off)) + lane);
                acc_reg[0] = acc_reg[0] * alpha + __uint_as_float(vu.x << 16);
                acc_reg[1] = acc_reg[1] * alpha + __uint_as_float(vu.x & 0xFFFF0000u);
                acc_reg[2] = acc_reg[2] * alpha + __uint_as_float(vu.y << 16);
                acc_reg[3] = acc_reg[3] * alpha + __uint_as_float(vu.y & 0xFFFF0000u);
                acc_reg[4] = acc_reg[4] * alpha + __uint_as_float(vu.z << 16);
                acc_reg[5] = acc_reg[5] * alpha + __uint_as_float(vu.z & 0xFFFF0000u);
                acc_reg[6] = acc_reg[6] * alpha + __uint_as_float(vu.w << 16);
                acc_reg[7] = acc_reg[7] * alpha + __uint_as_float(vu.w & 0xFFFF0000u);
            } else if (score > m_w - 25.0f) {
                const float p = expf(score - m_w);
                l_w += p;
                const uint4 vu = __ldg(((const uint4*)(v_cache + kv_off)) + lane);
                acc_reg[0] += p * __uint_as_float(vu.x << 16);
                acc_reg[1] += p * __uint_as_float(vu.x & 0xFFFF0000u);
                acc_reg[2] += p * __uint_as_float(vu.y << 16);
                acc_reg[3] += p * __uint_as_float(vu.y & 0xFFFF0000u);
                acc_reg[4] += p * __uint_as_float(vu.z << 16);
                acc_reg[5] += p * __uint_as_float(vu.z & 0xFFFF0000u);
                acc_reg[6] += p * __uint_as_float(vu.w << 16);
                acc_reg[7] += p * __uint_as_float(vu.w & 0xFFFF0000u);
            }
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = u * 32 + lane;
            q_reg[u]   = (d < head_dim) ? (q_vec[d] * scale) : 0.0f;
            acc_reg[u] = 0.0f;
        }
        for (int s = warp; s < n_attend; s += 8) {
            const int kv_pos = is_sparse ? sel_m[s] : s;
            const size_t kv_off = ((size_t)kv_pos * n_kv_heads + kv_h) * head_dim;
            const uint16_t* kh = k_cache + kv_off;
            const uint16_t* vh = v_cache + kv_off;

            float dot = 0.0f;
            for (int u = 0; u < n_u; ++u) {
                const int d = u * 32 + lane;
                if (d < head_dim) dot += q_reg[u] * qf4_bf16_to_fp32(__ldg(kh + d));
            }
            const float score = qf4_warp_sum(dot);

            if (score > m_w) {
                const float alpha = expf(m_w - score);
                m_w = score;
                l_w = l_w * alpha + 1.0f;
                for (int u = 0; u < n_u; ++u) {
                    const int d = u * 32 + lane;
                    if (d < head_dim) acc_reg[u] = acc_reg[u] * alpha + qf4_bf16_to_fp32(__ldg(vh + d));
                }
            } else if (score > m_w - 25.0f) {
                const float p = expf(score - m_w);
                l_w += p;
                for (int u = 0; u < n_u; ++u) {
                    const int d = u * 32 + lane;
                    if (d < head_dim) acc_reg[u] += p * qf4_bf16_to_fp32(__ldg(vh + d));
                }
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);

    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) l_tot += s_l[w] * expf(s_m[w] - m_max);
    }
    const float w_scale = (l_w > 0.0f && l_tot > 0.0f) ? (expf(m_w - m_max) / l_tot) : 0.0f;

    if (head_dim == 256) {
        const int d0 = lane * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) s_acc[warp][d0 + u] = acc_reg[u] * w_scale;
    } else {
        for (int u = 0; u < n_u; ++u) {
            const int d = u * 32 + lane;
            if (d < head_dim) s_acc[warp][d] = acc_reg[u] * w_scale;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float out_d = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]
                    + s_acc[4][tid] + s_acc[5][tid] + s_acc[6][tid] + s_acc[7][tid];
        const float g = gate_in[q_off + tid];
        const float gated = out_d / (1.0f + expf(-g));
        attn_gated_out[q_off + tid] = gated;

        if (q8_out != nullptr) {
            const int q_lane = tid & 31;
            const float xi = qf4_finite_q8(gated);
            float amax = fabsf(xi);
            float sum  = xi;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
            }
            const float sc = amax * (1.0f / 127.0f);
            block_q8_1* blk = q8_out + ((size_t)m * n_q_heads + qh) * (head_dim >> 5) + (tid >> 5);
            blk->qs[q_lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / sc);
            if (q_lane == 0) {
                blk->ds = make_half2(__float2half(sc), __float2half(sum));
            }
        }
    }
}

// ============================================================================
// 6. MoE Top-K Router + Shared Expert + Tiered Routed Experts
// ============================================================================

__global__ void __launch_bounds__(256) qf4_router_softmax_topk_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ shexp_logit,
    int32_t* __restrict__ top_idx_out,
    float* __restrict__ top_w_out,
    float* __restrict__ shexp_gate_out,
    int n_experts,
    int top_k,
    bool norm_topk_prob,
    uint32_t* __restrict__ expert_counts_accum)
{
    __shared__ float s_probs[512]; // supports up to 512 routed experts
    __shared__ float smem[8];

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* logits = router_logits + (size_t)m * n_experts;

    float l_max = -1e30f;
    for (int e = tid; e < n_experts; e += 256) {
        l_max = fmaxf(l_max, logits[e]);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        l_max = fmaxf(l_max, __shfl_xor_sync(0xFFFFFFFFu, l_max, mask, 32));
    }
    if ((tid & 31) == 0) smem[tid >> 5] = l_max;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : -1e30f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32));
        if (tid == 0) smem[0] = v;
    }
    __syncthreads();
    const float max_v = smem[0];

    float l_sum = 0.0f;
    for (int e = tid; e < n_experts; e += 256) {
        const float p = expf(logits[e] - max_v);
        s_probs[e] = p;
        l_sum += p;
    }
    const float inv_sum = 1.0f / fmaxf(qf4_block_sum<8>(l_sum, smem), 1e-20f);
    for (int e = tid; e < n_experts; e += 256) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    if (tid == 0) {
        if (shexp_logit != nullptr && shexp_gate_out != nullptr) {
            shexp_gate_out[m] = 1.0f / (1.0f + expf(-shexp_logit[m]));
        }
        int32_t* out_i = top_idx_out + (size_t)m * top_k;
        float*   out_w = top_w_out   + (size_t)m * top_k;
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < n_experts; ++e) {
                if (s_probs[e] > best_p) {
                    best_p = s_probs[e];
                    best_e = e;
                }
            }
            out_i[k] = best_e;
            out_w[k] = best_p;
            w_sum += best_p;
            s_probs[best_e] = -1.0f;
            if (expert_counts_accum != nullptr) {
                atomicAdd(&expert_counts_accum[best_e], 1u);
            }
        }
        if (norm_topk_prob && w_sum > 0.0f) {
            const float inv_w = 1.0f / w_sum;
            for (int k = 0; k < top_k; ++k) out_w[k] *= inv_w;
        }
    }
}

template <int LANES>
__device__ __forceinline__ float qf4_any_subwarp_row_dot_partial(
    int32_t ggml_type,
    const uint8_t* row,
    const float* x_f32,
    const block_q8_1* x_q8,
    int n_cols,
    int sub_lane)
{
    if (ggml_type == QF4_TYPE_BF16) {
        const uint16_t* wr = (const uint16_t*)row;
        float acc = 0.0f;
        for (int j = sub_lane; j < n_cols; j += LANES) acc += qf4_bf16_to_fp32(wr[j]) * x_f32[j];
        return acc;
    } else if (ggml_type == QF4_TYPE_F16) {
        const half* wr = (const half*)row;
        float acc = 0.0f;
        for (int j = sub_lane; j < n_cols; j += LANES) acc += __half2float(wr[j]) * x_f32[j];
        return acc;
    } else if (ggml_type == QF4_TYPE_F32) {
        const float* wr = (const float*)row;
        float acc = 0.0f;
        for (int j = sub_lane; j < n_cols; j += LANES) acc += wr[j] * x_f32[j];
        return acc;
    }
    return qf4_subwarp_row_dot_partial<LANES>(ggml_type, row, x_q8, n_cols, sub_lane);
}

__device__ __forceinline__ float qf4_any_row_dot(
    int32_t ggml_type,
    const uint8_t* row,
    const float* x_f32,
    const block_q8_1* x_q8,
    int n_cols,
    int lane)
{
    return qf4_subwarp_sum<32>(qf4_any_subwarp_row_dot_partial<32>(ggml_type, row, x_f32, x_q8, n_cols, lane));
}

// Fused Gate + Up + SwiGLU + Q8_1 Quantization for (top_k routed L1 hits + 1 shared expert)
// Uses shared-memory `s_x` + `LANES = 16` (16 sub-warps x 2 rows = 32 rows -> 1 block_q8_1 per CTA!)
__global__ void __launch_bounds__(256) qf4_moe_gate_up_swiglu_q8_kernel(
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    const uint8_t* __restrict__ w_gate_shexp, int32_t gate_shexp_type, size_t gs_rb,
    const uint8_t* __restrict__ w_up_shexp, int32_t up_shexp_type, size_t us_rb,
    const uint8_t* __restrict__ base_vram_exp,
    const uint8_t* const* __restrict__ d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, size_t ge_rb,
    int32_t up_exp_type, size_t ue_rb,
    const int32_t* __restrict__ d_top_idx,
    int hidden_size,
    int moe_inter,
    int shared_inter,
    int top_k,
    block_q8_1* __restrict__ q8_interm_out,
    int interm_blocks_stride,
    float* __restrict__ swiglu_f32_out)
{
    __shared__ block_q8_1 s_x[80];
    __shared__ float s_act[32];
    const int b32  = blockIdx.x;
    const int slot = blockIdx.y; // 0..top_k-1 = routed, top_k = shared expert
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    const bool is_shared = (slot == top_k);
    const int inter_dim  = is_shared ? shared_inter : moe_inter;
    if (b32 * 32 >= inter_dim) return;

    const uint8_t* g_base = nullptr;
    const uint8_t* u_base = nullptr;
    int32_t g_type = gate_exp_type, u_type = up_exp_type;
    size_t  g_rb   = ge_rb,         u_rb   = ue_rb;

    if (is_shared) {
        g_base = w_gate_shexp; g_type = gate_shexp_type; g_rb = gs_rb;
        u_base = w_up_shexp;   u_type = up_shexp_type;   u_rb = us_rb;
    } else {
        const int eid = d_top_idx[slot];
        const uint8_t* blob = nullptr;
        if (base_vram_exp != nullptr) {
            blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        } else if (d_vram_exp_table != nullptr) {
            blob = d_vram_exp_table[eid];
        }
        if (blob == nullptr) return; // L1 miss (handled by CPU or DMA miss kernel)
        g_base = blob;
        u_base = blob + gate_exp_bytes;
        (void)up_exp_bytes;
    }

    const int hidden_blocks = hidden_size >> 5;
    const block_q8_1* x_q8_use = x_q8;
    if (x_q8 != nullptr && hidden_blocks <= 80) {
        qf4_copy_q8_1_smem(s_x, x_q8, hidden_blocks, tid, 256);
        __syncthreads();
        x_q8_use = s_x;
    }

    // 16 sub-warps (LANES = 16) compute 2 rows each = 32 rows!
    const int sub_id   = tid >> 4;
    const int sub_lane = tid & 15;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = b32 * 32 + sub_id * 2 + r;
        const bool valid = (row < inter_dim);
        const float gp = valid
            ? qf4_any_subwarp_row_dot_partial<16>(g_type, g_base + (size_t)row * g_rb, x_f32, x_q8_use, hidden_size, sub_lane)
            : 0.0f;
        const float up = valid
            ? qf4_any_subwarp_row_dot_partial<16>(u_type, u_base + (size_t)row * u_rb, x_f32, x_q8_use, hidden_size, sub_lane)
            : 0.0f;
        const float gv = qf4_subwarp_sum<16>(gp);
        const float uv = qf4_subwarp_sum<16>(up);
        if (sub_lane == 0) {
            const float sw = valid ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
            s_act[sub_id * 2 + r] = sw;
            if (valid && swiglu_f32_out != nullptr) {
                swiglu_f32_out[(size_t)slot * (interm_blocks_stride * 32) + row] = sw;
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float xi = qf4_finite_q8(s_act[lane]);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = q8_interm_out + (size_t)slot * interm_blocks_stride + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

// Down projection for (top_k routed L1 hits + 1 shared expert):
// Uses shared-memory `s_q8[32]` + `LANES = 8` -> 32 rows per 256-thread CTA (4x higher thread utilization on `moe_inter = 512`!)
__global__ void __launch_bounds__(256) qf4_moe_down_l1_shexp_kernel(
    const block_q8_1* __restrict__ q8_interm,
    const float* __restrict__ swiglu_f32,
    int interm_blocks_stride,
    const uint8_t* __restrict__ w_down_shexp, int32_t down_shexp_type, size_t ds_rb,
    const uint8_t* __restrict__ base_vram_exp,
    const uint8_t* const* __restrict__ d_vram_exp_table,
    size_t down_off_bytes, size_t expert_blob_bytes,
    int32_t down_exp_type, size_t de_rb,
    const int32_t* __restrict__ d_top_idx,
    int hidden_size,
    int moe_inter,
    int shared_inter,
    int top_k,
    float* __restrict__ d_down_all)
{
    __shared__ block_q8_1 s_q8[32];
    const int slot     = blockIdx.y;
    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int sub_id   = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 32 + sub_id;

    const bool is_shared = (slot == top_k);
    const int inter_dim  = is_shared ? shared_inter : moe_inter;
    const uint8_t* d_base = nullptr;
    int32_t d_type = down_exp_type;
    size_t  d_rb   = de_rb;

    if (is_shared) {
        d_base = w_down_shexp; d_type = down_shexp_type; d_rb = ds_rb;
    } else {
        const int eid = d_top_idx[slot];
        const uint8_t* blob = nullptr;
        if (base_vram_exp != nullptr) {
            blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        } else if (d_vram_exp_table != nullptr) {
            blob = d_vram_exp_table[eid];
        }
        if (blob == nullptr) {
            if (sub_lane == 0 && row < hidden_size) d_down_all[(size_t)slot * hidden_size + row] = 0.0f;
            return;
        }
        d_base = blob + down_off_bytes;
    }

    const block_q8_1* x_q8_g = q8_interm + (size_t)slot * interm_blocks_stride;
    const block_q8_1* x_q8   = x_q8_g;
    const int inter_blocks   = inter_dim >> 5;
    if (swiglu_f32 == nullptr && inter_blocks <= 32) {
        qf4_copy_q8_1_smem(s_q8, x_q8_g, inter_blocks, tid, 256);
        __syncthreads();
        x_q8 = s_q8;
    }

    const float* x_f32 = (swiglu_f32 != nullptr) ? (swiglu_f32 + (size_t)slot * (interm_blocks_stride * 32)) : nullptr;
    const float partial = (row < hidden_size)
        ? qf4_any_subwarp_row_dot_partial<8>(d_type, d_base + (size_t)row * d_rb, x_f32, x_q8, inter_dim, sub_lane)
        : 0.0f;
    const float sum = qf4_subwarp_sum<8>(partial);
    if (sub_lane == 0 && row < hidden_size) {
        d_down_all[(size_t)slot * hidden_size + row] = sum;
    }
}

// DMA-staged L1-missed routed experts execution (`LANES = 16` + `s_x[80]`)
__global__ void __launch_bounds__(256) qf4_moe_misses_gate_up_kernel(
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    const Qf4ActiveExpertPtrs* __restrict__ miss_ptrs,
    int32_t gate_type, size_t ge_rb,
    int32_t up_type, size_t ue_rb,
    int hidden_size,
    int moe_inter,
    block_q8_1* __restrict__ q8_interm_out,
    int interm_blocks_stride,
    float* __restrict__ swiglu_f32_out)
{
    __shared__ block_q8_1 s_x[80];
    __shared__ float s_act[32];
    const int b32  = blockIdx.x;
    const int gm   = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    if (b32 * 32 >= moe_inter) return;

    const int slot = miss_ptrs->slot[gm];
    const uint8_t* g_base = (const uint8_t*)miss_ptrs->gate[gm];
    const uint8_t* u_base = (const uint8_t*)miss_ptrs->up[gm];

    const int hidden_blocks = hidden_size >> 5;
    const block_q8_1* x_q8_use = x_q8;
    if (x_q8 != nullptr && hidden_blocks <= 80) {
        qf4_copy_q8_1_smem(s_x, x_q8, hidden_blocks, tid, 256);
        __syncthreads();
        x_q8_use = s_x;
    }

    const int sub_id   = tid >> 4;
    const int sub_lane = tid & 15;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = b32 * 32 + sub_id * 2 + r;
        const bool valid = (row < moe_inter);
        const float gp = valid
            ? qf4_any_subwarp_row_dot_partial<16>(gate_type, g_base + (size_t)row * ge_rb, x_f32, x_q8_use, hidden_size, sub_lane)
            : 0.0f;
        const float up = valid
            ? qf4_any_subwarp_row_dot_partial<16>(up_type, u_base + (size_t)row * ue_rb, x_f32, x_q8_use, hidden_size, sub_lane)
            : 0.0f;
        const float gv = qf4_subwarp_sum<16>(gp);
        const float uv = qf4_subwarp_sum<16>(up);
        if (sub_lane == 0) {
            const float sw = valid ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
            s_act[sub_id * 2 + r] = sw;
            if (valid && swiglu_f32_out != nullptr) {
                swiglu_f32_out[(size_t)slot * (interm_blocks_stride * 32) + row] = sw;
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float xi = qf4_finite_q8(s_act[lane]);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = q8_interm_out + (size_t)slot * interm_blocks_stride + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

// DMA-staged L1-missed routed experts down projection (`LANES = 8` + `s_q8[32]` -> 32 rows per CTA!)
__global__ void __launch_bounds__(256) qf4_moe_misses_down_kernel(
    const block_q8_1* __restrict__ q8_interm,
    const float* __restrict__ swiglu_f32,
    int interm_blocks_stride,
    const Qf4ActiveExpertPtrs* __restrict__ miss_ptrs,
    int32_t down_type, size_t de_rb,
    int hidden_size,
    int moe_inter,
    float* __restrict__ d_down_all)
{
    __shared__ block_q8_1 s_q8[32];
    const int gm       = blockIdx.y;
    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int sub_id   = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 32 + sub_id;

    const int slot = miss_ptrs->slot[gm];
    const uint8_t* d_base = (const uint8_t*)miss_ptrs->down[gm];
    const block_q8_1* x_q8_g = q8_interm + (size_t)slot * interm_blocks_stride;
    const block_q8_1* x_q8   = x_q8_g;
    const int inter_blocks   = moe_inter >> 5;
    if (swiglu_f32 == nullptr && inter_blocks <= 32) {
        qf4_copy_q8_1_smem(s_q8, x_q8_g, inter_blocks, tid, 256);
        __syncthreads();
        x_q8 = s_q8;
    }

    const float* x_f32 = (swiglu_f32 != nullptr) ? (swiglu_f32 + (size_t)slot * (interm_blocks_stride * 32)) : nullptr;
    const float partial = (row < hidden_size)
        ? qf4_any_subwarp_row_dot_partial<8>(down_type, d_base + (size_t)row * de_rb, x_f32, x_q8, moe_inter, sub_lane)
        : 0.0f;
    const float sum = qf4_subwarp_sum<8>(partial);
    if (sub_lane == 0 && row < hidden_size) {
        d_down_all[(size_t)slot * hidden_size + row] = sum;
    }
}

__global__ void qf4_moe_accum_hc_write_kernel(
    float* __restrict__ R,
    const float* __restrict__ d_down_all,
    const float* __restrict__ d_top_w,
    const float* __restrict__ d_shexp_gate,
    const float* __restrict__ d_hc_gates,
    const float* __restrict__ d_cpu_moe_out,
    int hidden_size,
    int hc_count,
    int top_k)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden_size) return;

    float y = d_down_all[(size_t)top_k * hidden_size + col] * d_shexp_gate[0];
    for (int k = 0; k < top_k; ++k) {
        y += d_down_all[(size_t)k * hidden_size + col] * d_top_w[k];
    }
    if (d_cpu_moe_out != nullptr) {
        y += d_cpu_moe_out[col];
    }

    for (int s = 0; s < hc_count; ++s) {
        R[(size_t)s * hidden_size + col] += d_hc_gates[s] * y;
    }
}

// ============================================================================
// 7. Native NextN MTP Input Fusion + Presence Penalty + Imatrix Collector
// ============================================================================

__global__ void __launch_bounds__(256) qf4_mtp_enorm_kernel(
    int32_t embd_type,
    const uint8_t* __restrict__ staged_embd_rows,
    size_t row_bytes,
    const float* __restrict__ pre_fc_norm_emb,
    float* __restrict__ e_norm_out,
    int hidden_size,
    float eps)
{
    __shared__ float smem[8];
    const int m = blockIdx.x;
    const uint8_t* r = staged_embd_rows + (size_t)m * row_bytes;
    float* dst = e_norm_out + (size_t)m * hidden_size;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        const float v = qf4_dequant_elem(embd_type, r, j);
        dst[j] = v;
        ss += v * v;
    }
    const float rstd = rsqrtf(qf4_block_sum<8>(ss, smem) / (float)hidden_size + eps);
    for (int j = threadIdx.x; j < hidden_size; j += 256) {
        dst[j] *= rstd * pre_fc_norm_emb[j];
    }
}

__global__ void qf4_mtp_add_eh_streams_kernel(
    const float* __restrict__ e_proj,
    const float* __restrict__ h_proj,
    float* __restrict__ R_mtp_out,
    int hidden_size,
    int hc_count,
    int M)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = blockIdx.y;
    if (col >= hidden_size || m >= M) return;

    const float ev = e_proj[(size_t)m * hidden_size + col];
    const size_t base = (size_t)m * (hc_count * hidden_size);
    for (int s = 0; s < hc_count; ++s) {
        R_mtp_out[base + (size_t)s * hidden_size + col] = ev + h_proj[base + (size_t)s * hidden_size + col];
    }
}

__global__ void qf4_apply_presence_penalty_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ unique_tokens,
    int n_unique,
    float presence_penalty)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_unique) {
        const int tok = unique_tokens[idx];
        if (tok >= 0) {
            logits[tok] -= presence_penalty;
        }
    }
}

__global__ void qf4_accumulate_imatrix_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ swiglu_interm_f32,
    int interm_stride,
    const int32_t* __restrict__ d_top_idx,
    float* __restrict__ d_gate_accum,
    float* __restrict__ d_down_accum,
    uint32_t* __restrict__ d_expert_counts,
    int hidden_size,
    int moe_inter,
    int top_k)
{
    const int k   = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= top_k) return;
    const int eid = d_top_idx[k];
    if (col == 0 && d_expert_counts != nullptr) {
        atomicAdd(&d_expert_counts[eid], 1u);
    }
    if (col < hidden_size && d_gate_accum != nullptr) {
        const float xv = x_f32[col];
        atomicAdd(&d_gate_accum[(size_t)eid * hidden_size + col], xv * xv);
    }
    if (col < moe_inter && d_down_accum != nullptr && swiglu_interm_f32 != nullptr) {
        const float iv = swiglu_interm_f32[(size_t)k * interm_stride + col];
        atomicAdd(&d_down_accum[(size_t)eid * moe_inter + col], iv * iv);
    }
}

} // anonymous namespace

// ============================================================================
// Host Entry Points (`moecher::qwen4::qf4_*`)
// ============================================================================

size_t qf4_ggml_row_bytes(int32_t ggml_type, int64_t n_cols) {
    switch (ggml_type) {
        case QF4_TYPE_F32:     return (size_t)n_cols * 4;
        case QF4_TYPE_F16:     return (size_t)n_cols * 2;
        case QF4_TYPE_BF16:    return (size_t)n_cols * 2;
        case QF4_TYPE_Q4_0:    return (size_t)(n_cols / 32) * sizeof(block_q4_0);
        case QF4_TYPE_Q4_1:    return (size_t)(n_cols / 32) * sizeof(block_q4_1);
        case QF4_TYPE_Q5_0:    return (size_t)(n_cols / 32) * sizeof(block_q5_0);
        case QF4_TYPE_Q5_1:    return (size_t)(n_cols / 32) * sizeof(block_q5_1);
        case QF4_TYPE_Q8_0:    return (size_t)(n_cols / 32) * sizeof(block_q8_0);
        case QF4_TYPE_Q2_K:    return (size_t)(n_cols / 256) * sizeof(block_q2_K);
        case QF4_TYPE_Q3_K:    return (size_t)(n_cols / 256) * sizeof(block_q3_K);
        case QF4_TYPE_Q4_K:    return (size_t)(n_cols / 256) * sizeof(block_q4_K);
        case QF4_TYPE_Q5_K:    return (size_t)(n_cols / 256) * sizeof(block_q5_K);
        case QF4_TYPE_Q6_K:    return (size_t)(n_cols / 256) * sizeof(block_q6_K);
        case QF4_TYPE_IQ2_XXS: return (size_t)(n_cols / 256) * sizeof(block_iq2_xxs);
        case QF4_TYPE_IQ2_XS:  return (size_t)(n_cols / 256) * sizeof(block_iq2_xs);
        case QF4_TYPE_IQ3_XXS: return (size_t)(n_cols / 256) * sizeof(block_iq3_xxs);
        case QF4_TYPE_IQ1_S:   return (size_t)(n_cols / 256) * 50;
        case QF4_TYPE_IQ4_NL:  return (size_t)(n_cols / 32) * sizeof(block_iq4_nl);
        case QF4_TYPE_IQ3_S:   return (size_t)(n_cols / 256) * sizeof(block_iq3_s);
        case QF4_TYPE_IQ2_S:   return (size_t)(n_cols / 256) * sizeof(block_iq2_s);
        case QF4_TYPE_IQ4_XS:  return (size_t)(n_cols / 256) * sizeof(block_iq4_xs);
        case QF4_TYPE_IQ1_M:   return (size_t)(n_cols / 256) * sizeof(block_iq1_m);
        case QF4_TYPE_Q1_0:    return (size_t)(n_cols / 128) * sizeof(block_q1_0);
        case QF4_TYPE_Q2_0:    return (size_t)(n_cols / 64) * sizeof(block_q2_0);
        default:               return 0;
    }
}

const char* qf4_ggml_type_name(int32_t ggml_type) {
    switch (ggml_type) {
        case QF4_TYPE_F32:     return "f32";
        case QF4_TYPE_F16:     return "f16";
        case QF4_TYPE_BF16:    return "bf16";
        case QF4_TYPE_Q4_0:    return "q4_0";
        case QF4_TYPE_Q8_0:    return "q8_0";
        case QF4_TYPE_Q2_K:    return "q2_k";
        case QF4_TYPE_Q3_K:    return "q3_k";
        case QF4_TYPE_Q4_K:    return "q4_k";
        case QF4_TYPE_Q5_K:    return "q5_k";
        case QF4_TYPE_Q6_K:    return "q6_k";
        case QF4_TYPE_IQ2_XXS: return "iq2_xxs";
        case QF4_TYPE_IQ2_XS:  return "iq2_xs";
        case QF4_TYPE_IQ2_S:   return "iq2_s";
        case QF4_TYPE_IQ3_XXS: return "iq3_xxs";
        case QF4_TYPE_IQ3_S:   return "iq3_s";
        case QF4_TYPE_IQ4_NL:  return "iq4_nl";
        case QF4_TYPE_IQ4_XS:  return "iq4_xs";
        case QF4_TYPE_IQ1_M:   return "iq1_m";
        case QF4_TYPE_Q2_0:    return "q2_0";
        default:               return "unknown";
    }
}

size_t qf4_q8_1_bytes(int64_t n_cols) {
    return (size_t)((n_cols + 31) / 32) * sizeof(block_q8_1);
}

void qf4_bind_workspace_cuda(int dev, void* cublas_handle, void* d_bf16_workspace, size_t workspace_bytes) {
    static bool s_warmed[2] = {false, false};
    if (dev >= 0 && dev < 2) {
        g_qf4_cublas[dev]        = (cublasHandle_t)cublas_handle;
        g_qf4_bf16_ws[dev]       = (uint16_t*)d_bf16_workspace;
        g_qf4_bf16_ws_bytes[dev] = workspace_bytes;
        if (!s_warmed[dev] && cublas_handle != nullptr && d_bf16_workspace != nullptr && workspace_bytes >= 65536) {
            s_warmed[dev] = true;
            cudaMemset(d_bf16_workspace, 0, 65536);
            uint16_t* w_a = (uint16_t*)d_bf16_workspace;
            uint16_t* w_b = w_a + 1024;
            float*    w_c = (float*)(w_b + 1024);
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(
                (cublasHandle_t)cublas_handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                32, 32, 32, &alpha,
                w_a, CUDA_R_16BF, 32,
                w_b, CUDA_R_16BF, 32, &beta,
                w_c, CUDA_R_32F, 32,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasSgemm(
                (cublasHandle_t)cublas_handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                32, 32, 32, &alpha,
                w_c, 32, w_c + 1024, 32, &beta, w_c + 2048, 32);
            cudaDeviceSynchronize();
        }
    }
}

void qf4_dequant_to_bf16_cuda(
    int32_t ggml_type,
    const void* W_raw,
    uint16_t* W_bf16_out,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    if (ggml_type == QF4_TYPE_BF16) {
        cudaMemcpyAsync(W_bf16_out, W_raw, (size_t)n_rows * n_cols * sizeof(uint16_t), cudaMemcpyDefault, stream);
        return;
    }
    if (ggml_type == QF4_TYPE_Q8_0 && (n_cols & 31) == 0) {
        const size_t total_blocks = (size_t)n_rows * (size_t)(n_cols >> 5);
        const size_t total_vec4   = total_blocks << 3;
        qf4_dequant_q8_0_to_bf16_vec_kernel<<<(unsigned int)((total_vec4 + 255) / 256), 256, 0, stream>>>(
            (const block_q8_0*)W_raw, (uint2*)W_bf16_out, total_blocks);
        return;
    }
    const size_t rb = qf4_ggml_row_bytes(ggml_type, n_cols);
    const size_t total = (size_t)n_rows * n_cols;
    qf4_dequant_to_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, stream>>>(
        ggml_type, (const uint8_t*)W_raw, rb, W_bf16_out, n_rows, n_cols);
}

void qf4_quantize_q8_0_to_q2_k_cuda(
    const void* W_q8_0,
    void* W_q2_k_out,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    (void)W_q8_0; (void)W_q2_k_out; (void)n_rows; (void)n_cols; (void)stream;
}

void qf4_quantize_q8_0_to_q4_0_cuda(
    const void* W_q8_0,
    void* W_q4_0_out,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    (void)W_q8_0; (void)W_q4_0_out; (void)n_rows; (void)n_cols; (void)stream;
}

void qf4_quantize_q8_1_cuda(const float* x, void* vx_q8_1, int total_elems, cudaStream_t stream) {
    const int n_blocks = total_elems / 32;
    if (n_blocks <= 0) return;
    dim3 block(32, 8);
    dim3 grid((n_blocks + 7) / 8);
    qf4_quantize_q8_1_kernel<<<grid, block, 0, stream>>>(x, (block_q8_1*)vx_q8_1, n_blocks);
}

void qf4_project_batchM_cuda(
    int32_t ggml_type,
    const void* W,
    const float* x_f32,
    const void* x_q8_1,
    float* y,
    int M,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    if (M <= 0 || n_rows <= 0 || n_cols <= 0) return;
    if (ggml_type == QF4_TYPE_BF16) {
        qf4_cublas_bf16_gemm((const uint16_t*)W, x_f32, y, M, n_rows, n_cols, stream);
        return;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    dev = (dev >= 0 && dev < 2) ? dev : 0;

    if (ggml_type == QF4_TYPE_F32 && M >= 8 && x_f32 != nullptr && g_qf4_cublas[dev] != nullptr) {
        cublasSetStream(g_qf4_cublas[dev], stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(
            g_qf4_cublas[dev],
            CUBLAS_OP_T, CUBLAS_OP_N,
            n_rows, M, n_cols,
            &alpha,
            (const float*)W, n_cols,
            x_f32, n_cols,
            &beta,
            y, n_rows);
        return;
    }
    if (ggml_type == QF4_TYPE_F16 || ggml_type == QF4_TYPE_F32) {
        dim3 grid((n_rows + 7) / 8, M);
        dim3 block(32, 8);
        qf4_fp_gemv_batchM_kernel<<<grid, block, 0, stream>>>(
            ggml_type, (const uint8_t*)W, x_f32, y, M, n_rows, n_cols);
        return;
    }

    // Blackwell Tensor Core BF16 GEMM path for compute-dominant batched prefill (`M >= 32`)!
    if (M >= 32 && x_f32 != nullptr && g_qf4_cublas[dev] != nullptr && g_qf4_bf16_ws[dev] != nullptr) {
        const size_t w_elems = (size_t)n_rows * (size_t)n_cols;
        const size_t x_elems = (size_t)M * (size_t)n_cols;
        if ((w_elems + x_elems) * sizeof(uint16_t) <= g_qf4_bf16_ws_bytes[dev]) {
            uint16_t* w_bf16 = g_qf4_bf16_ws[dev];
            uint16_t* x_bf16 = w_bf16 + w_elems;
            qf4_dequant_to_bf16_cuda(ggml_type, W, w_bf16, n_rows, n_cols, stream);
            qf4_f32_to_bf16_kernel<<<(unsigned int)((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16, x_elems);
            cublasSetStream(g_qf4_cublas[dev], stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(
                g_qf4_cublas[dev],
                CUBLAS_OP_T, CUBLAS_OP_N,
                n_rows, M, n_cols,
                &alpha,
                w_bf16, CUDA_R_16BF, n_cols,
                x_bf16, CUDA_R_16BF, n_cols,
                &beta,
                y, CUDA_R_32F, n_rows,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return;
        }
    }

    const size_t rb = qf4_ggml_row_bytes(ggml_type, n_cols);
    const int n_blocks = n_cols >> 5;

    // Fast shared-memory multi-row / multi-token path for Decode (`M = 1`), MTP Verify (`M = 2..7`), & Short Prefill (`M < 32`)!
    if (n_blocks <= 128 && x_q8_1 != nullptr) {
        if (ggml_type == QF4_TYPE_Q8_0) {
            if (M == 1) {
                if (n_cols <= 512) {
                    const int rows_per_cta = (256 / 8) * 2;
                    qf4_q8_0_multiM_2row_kernel<8, 1><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                } else if (n_cols <= 2048) {
                    const int rows_per_cta = (256 / 16) * 2;
                    qf4_q8_0_multiM_2row_kernel<16, 1><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                } else {
                    const int rows_per_cta = (256 / 32) * 2;
                    qf4_q8_0_multiM_2row_kernel<32, 1><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                }
                return;
            } else if (M == 2) {
                if (n_cols <= 512) {
                    const int rows_per_cta = (256 / 8) * 2;
                    qf4_q8_0_multiM_2row_kernel<8, 2><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                } else if (n_cols <= 2048) {
                    const int rows_per_cta = (256 / 16) * 2;
                    qf4_q8_0_multiM_2row_kernel<16, 2><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                } else {
                    const int rows_per_cta = (256 / 32) * 2;
                    qf4_q8_0_multiM_2row_kernel<32, 2><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                        (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                }
                return;
            } else {
                for (int m0 = 0; m0 < M; m0 += 7) {
                    const int mc = (M - m0 < 7) ? (M - m0) : 7;
                    const block_q8_1* xm = (const block_q8_1*)x_q8_1 + (size_t)m0 * n_blocks;
                    float* ym = y + (size_t)m0 * n_rows;
                    if (n_cols <= 512) {
                        const int rows_per_cta = (256 / 8) * 2;
                        qf4_q8_0_multiM_2row_kernel<8, 7><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                            (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    } else if (n_cols <= 2048) {
                        const int rows_per_cta = (256 / 16) * 2;
                        qf4_q8_0_multiM_2row_kernel<16, 7><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                            (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    } else {
                        const int rows_per_cta = (256 / 32) * 2;
                        qf4_q8_0_multiM_2row_kernel<32, 7><<<(n_rows + rows_per_cta - 1) / rows_per_cta, dim3(32, 8), 0, stream>>>(
                            (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    }
                }
                return;
            }
        } else {
            if (M == 1) {
                if (n_cols <= 512) {
                    qf4_mmvq_multiM_smem_kernel<8, 1><<<(n_rows + 31) / 32, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                } else if (n_cols <= 2048) {
                    qf4_mmvq_multiM_smem_kernel<16, 1><<<(n_rows + 15) / 16, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                } else {
                    qf4_mmvq_multiM_smem_kernel<32, 1><<<(n_rows + 7) / 8, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 1, n_rows, n_cols);
                }
                return;
            } else if (M == 2) {
                if (n_cols <= 512) {
                    qf4_mmvq_multiM_smem_kernel<8, 2><<<(n_rows + 31) / 32, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                } else if (n_cols <= 2048) {
                    qf4_mmvq_multiM_smem_kernel<16, 2><<<(n_rows + 15) / 16, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                } else {
                    qf4_mmvq_multiM_smem_kernel<32, 2><<<(n_rows + 7) / 8, dim3(32, 8), 0, stream>>>(
                        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, 2, n_rows, n_cols);
                }
                return;
            } else {
                for (int m0 = 0; m0 < M; m0 += 7) {
                    const int mc = (M - m0 < 7) ? (M - m0) : 7;
                    const block_q8_1* xm = (const block_q8_1*)x_q8_1 + (size_t)m0 * n_blocks;
                    float* ym = y + (size_t)m0 * n_rows;
                    if (n_cols <= 512) {
                        qf4_mmvq_multiM_smem_kernel<8, 7><<<(n_rows + 31) / 32, dim3(32, 8), 0, stream>>>(
                            ggml_type, (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    } else if (n_cols <= 2048) {
                        qf4_mmvq_multiM_smem_kernel<16, 7><<<(n_rows + 15) / 16, dim3(32, 8), 0, stream>>>(
                            ggml_type, (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    } else {
                        qf4_mmvq_multiM_smem_kernel<32, 7><<<(n_rows + 7) / 8, dim3(32, 8), 0, stream>>>(
                            ggml_type, (const uint8_t*)W, rb, xm, ym, mc, n_rows, n_cols);
                    }
                }
                return;
            }
        }
    }

    dim3 grid((n_rows + 7) / 8, M);
    dim3 block(32, 8);
    qf4_mmvq_batchM_kernel<<<grid, block, 0, stream>>>(
        ggml_type, (const uint8_t*)W, rb, (const block_q8_1*)x_q8_1, y, M, n_rows, n_cols);
}

void qf4_project_cuda(
    int32_t ggml_type,
    const void* W,
    const float* x_f32,
    const void* x_q8_1,
    float* y,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    qf4_project_batchM_cuda(ggml_type, W, x_f32, x_q8_1, y, 1, n_rows, n_cols, stream);
}

void qf4_embed_to_hc_batchM_cuda(
    int32_t embd_type,
    const void* d_staged_embd_rows,
    size_t row_bytes,
    const int32_t* d_row_indices,
    const uint16_t* d_visual_bf16,
    int vis_rel_start,
    int vis_count,
    float* d_R,
    int M,
    int hidden_size,
    int hc_count,
    cudaStream_t stream)
{
    if (M <= 0) return;
    dim3 grid((hidden_size + 255) / 256, M);
    qf4_embed_to_hc_batchM_kernel<<<grid, 256, 0, stream>>>(
        embd_type, (const uint8_t*)d_staged_embd_rows, row_bytes, d_row_indices,
        d_visual_bf16, vis_rel_start, vis_count, d_R, M, hidden_size, hc_count);
}

void qf4_hc_read_batchM_cuda(
    const Qf4Dims& d,
    const float* R,
    const float* norm_w_f32,
    const uint16_t* down_bf16,
    const uint16_t* up_bf16,
    const uint16_t* inject_bf16,
    float* x_out,
    void* x_q8_1_out,
    float* gates_out,
    float* scratch,
    int M,
    float eps,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    float* normed = scratch;                           // [M, hc_tot]
    float* h      = normed + (size_t)M * hc_tot;       // [M, hc_lowrank]
    float* up_raw = h      + (size_t)M * d.hc_lowrank; // [M, hc_tot]

    dim3 norm_grid(d.hc_count, M);
    qf4_hc_stream_rmsnorm_kernel<<<norm_grid, 256, 0, stream>>>(
        R, norm_w_f32, normed, d.hidden_size, d.hc_count, eps);

    qf4_cublas_bf16_gemm(down_bf16, normed, h, M, d.hc_lowrank, hc_tot, stream);
    const int n_h = M * d.hc_lowrank;
    qf4_hc_silu_div_kernel<<<(n_h + 255) / 256, 256, 0, stream>>>(h, n_h, 1.0f / (float)d.hc_count);

    if (inject_bf16 != nullptr && gates_out != nullptr) {
        qf4_cublas_bf16_gemm(inject_bf16, normed, gates_out, M, d.hc_count, hc_tot, stream);
        const int n_g = M * d.hc_count;
        qf4_hc_inject_act_kernel<<<(n_g + 255) / 256, 256, 0, stream>>>(gates_out, n_g, 1.0f / (float)d.hc_count);
    }

    qf4_cublas_bf16_gemm(up_bf16, h, up_raw, M, hc_tot, d.hc_lowrank, stream);

    dim3 up_grid((d.hidden_size + 127) / 128, M);
    dim3 up_block(32, 4);
    qf4_hc_up_gate_mean_q8_kernel<<<up_grid, up_block, 0, stream>>>(
        up_raw, normed, x_out, (block_q8_1*)x_q8_1_out, d.hidden_size, d.hc_count);
}

void qf4_hc_write_batchM_cuda(
    const Qf4Dims& d,
    float* R,
    const float* sub_out,
    const float* gates,
    int M,
    cudaStream_t stream,
    const float* d_cpu_moe_out)
{
    if (M <= 0) return;
    dim3 grid((d.hidden_size + 255) / 256, M);
    qf4_hc_write_batchM_kernel<<<grid, 256, 0, stream>>>(
        R, sub_out, d_cpu_moe_out, gates, d.hidden_size, d.hc_count, M);
}

void qf4_ple_dequant_batchM_cuda(
    int32_t ple_type,
    const void* d_staged_ple_rows,
    size_t head_row_bytes,
    int n_heads,
    int head_dim,
    float* dst_f32,
    void* dst_q8_1,
    int M,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const int ple_dim = n_heads * head_dim;
    dim3 grid(ple_dim / 32, M);
    qf4_ple_dequant_batchM_kernel<<<grid, 32, 0, stream>>>(
        ple_type, (const uint8_t*)d_staged_ple_rows, head_row_bytes,
        n_heads, head_dim, dst_f32, (block_q8_1*)dst_q8_1, M);
}

void qf4_ple_forward_batchM_cuda(
    const Qf4Dims& d,
    float* R,
    const float* ple_norm_q_f32,
    const float* ple_norm_k_f32,
    const float* ple_norm_c_f32,
    const void* ple_key_w, int32_t ple_key_type,
    const void* ple_val_w, int32_t ple_val_type,
    const void* ple_conv_w, int32_t ple_conv_type,
    const float* emb_flat_f32,
    const void* emb_flat_q8_1,
    float* conv_state,
    float* scratch,
    int M,
    float eps,
    cudaStream_t stream,
    float* conv_after_m0_out,
    float* conv_after_m1_out)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    float* key_buf   = scratch;                            // [M, hc_tot]
    float* val_buf   = key_buf   + (size_t)M * hc_tot;     // [M, hidden_size]
    float* gated_buf = val_buf   + (size_t)M * d.hidden_size; // [M, hc_tot]
    float* normd_buf = gated_buf + (size_t)M * hc_tot;     // [M, hc_tot]

    qf4_project_batchM_cuda(ple_key_type, ple_key_w, emb_flat_f32, emb_flat_q8_1, key_buf, M, hc_tot, d.ple_embed_dim, stream);
    qf4_project_batchM_cuda(ple_val_type, ple_val_w, emb_flat_f32, emb_flat_q8_1, val_buf, M, d.hidden_size, d.ple_embed_dim, stream);

    dim3 gate_grid(d.hc_count, M);
    qf4_ple_gate_kernel<<<gate_grid, 256, 0, stream>>>(
        R, key_buf, val_buf, ple_norm_k_f32, ple_norm_q_f32, ple_norm_c_f32,
        gated_buf, normd_buf, d.hidden_size, d.hc_count, eps);

    qf4_ple_conv_update_kernel<<<(hc_tot + 255) / 256, 256, 0, stream>>>(
        R, gated_buf, normd_buf, ple_conv_w, ple_conv_type, conv_state, hc_tot, M, conv_after_m0_out, conv_after_m1_out);
}

void qf4_gdn_forward_batchM_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_z, int32_t z_type,
    const uint16_t* w_a_bf16,
    const uint16_t* w_b_bf16,
    const float* w_conv_f32,
    const float* ssm_a_f32,
    const float* dt_bias_f32,
    const float* ssm_norm_f32,
    const void* w_out, int32_t out_type,
    float* conv_state,
    float* ssm_state,
    float* y_out,
    float* scratch,
    void* q8_scratch,
    int M,
    float eps,
    cudaStream_t stream,
    float* conv_after_m0_out,
    float* ssm_after_m0_out,
    float* conv_after_m1_out,
    float* ssm_after_m1_out)
{
    if (M <= 0) return;
    const int qk_dim  = d.gdn_qk_dim();
    const int v_dim   = d.gdn_v_dim();
    const int qkv_dim = d.gdn_qkv_dim();

    float* qkv_raw  = scratch;                               // [M, qkv_dim]
    float* qkv_conv = qkv_raw  + (size_t)M * qkv_dim;        // [M, qkv_dim]
    float* z_buf    = qkv_conv + (size_t)M * qkv_dim;        // [M, v_dim]
    float* gated    = z_buf    + (size_t)M * v_dim;          // [M, v_dim]
    float* a_raw    = gated    + (size_t)M * v_dim;          // [M, gdn_v_heads]
    float* b_raw    = a_raw    + (size_t)M * d.gdn_v_heads;  // [M, gdn_v_heads]
    float* g_act    = b_raw    + (size_t)M * d.gdn_v_heads;  // [M, gdn_v_heads]
    float* beta_act = g_act    + (size_t)M * d.gdn_v_heads;  // [M, gdn_v_heads]

    qf4_project_batchM_cuda(qkv_type, w_qkv, x_f32, x_q8_1, qkv_raw, M, qkv_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(z_type,   w_z,   x_f32, x_q8_1, z_buf,   M, v_dim,   d.hidden_size, stream);
    qf4_cublas_bf16_gemm(w_a_bf16, x_f32, a_raw, M, d.gdn_v_heads, d.hidden_size, stream);
    qf4_cublas_bf16_gemm(w_b_bf16, x_f32, b_raw, M, d.gdn_v_heads, d.hidden_size, stream);

    const int n_conv_blocks = qkv_dim / d.gdn_head_dim;
    qf4_gdn_conv_silu_l2norm_batchM_kernel<<<n_conv_blocks, d.gdn_head_dim, 0, stream>>>(
        conv_state, qkv_raw, w_conv_f32, qkv_conv, d.gdn_k_heads, d.gdn_head_dim, qkv_dim, M, eps, conv_after_m0_out, conv_after_m1_out);

    const int n_ab = M * d.gdn_v_heads;
    qf4_gdn_gate_beta_act_kernel<<<(n_ab + 255) / 256, 256, 0, stream>>>(
        a_raw, b_raw, ssm_a_f32, dt_bias_f32, g_act, beta_act, d.gdn_v_heads, M);

    const bool need_q8 = (out_type != QF4_TYPE_BF16 && out_type != QF4_TYPE_F16 && out_type != QF4_TYPE_F32);
    if (d.gdn_head_dim == 128) {
        dim3 rec_block(128, 4);
        qf4_gdn_recurrence_norm_q8_kernel<<<d.gdn_v_heads, rec_block, 0, stream>>>(
            ssm_state, qkv_conv, g_act, beta_act, ssm_norm_f32, z_buf, gated,
            need_q8 ? (block_q8_1*)q8_scratch : nullptr,
            d.gdn_k_heads, d.gdn_v_heads, qkv_dim, qk_dim, v_dim, M, eps, d.gdn_sigmoid_gate, ssm_after_m0_out, ssm_after_m1_out);
    } else {
        qf4_gdn_recurrence_general_kernel<<<d.gdn_v_heads, d.gdn_head_dim, 0, stream>>>(
            ssm_state, qkv_conv, g_act, beta_act, ssm_norm_f32, z_buf, gated,
            d.gdn_k_heads, d.gdn_v_heads, d.gdn_head_dim, M, eps, d.gdn_sigmoid_gate, ssm_after_m0_out, ssm_after_m1_out);
        if (need_q8) {
            qf4_quantize_q8_1_cuda(gated, q8_scratch, M * v_dim, stream);
        }
    }

    qf4_project_batchM_cuda(out_type, w_out, gated, q8_scratch, y_out, M, d.hidden_size, v_dim, stream);
}

void qf4_qsa_forward_batchM_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_q_bf16,
    const uint16_t* w_idx_k_bf16,
    const float* idx_q_norm_f32,
    const float* idx_k_norm_f32,
    uint16_t* k_cache,
    uint16_t* v_cache,
    float* idx_pooled,
    float* idx_tail,
    int pos_start,
    const int32_t* d_mrope_pos,
    int M,
    int max_seq_len,
    float* y_out,
    float* scratch,
    int32_t* d_sel_indices,
    void* q8_scratch,
    float eps,
    cudaStream_t stream,
    float* idx_tail_after_m0_out,
    float* idx_tail_after_m1_out)
{
    if (M <= 0) return;
    const int q_dim     = d.qsa_q_dim();
    const int kv_dim    = d.qsa_kv_dim();
    const int qgate_dim = 2 * q_dim;
    const int idx_q_dim = d.idx_q_heads * d.idx_head_dim;
    (void)max_seq_len;

    float* q_gate     = scratch;                                    // [M, 2*q_dim]
    float* q_rot      = q_gate     + (size_t)M * qgate_dim;         // [M, q_dim]
    float* gate_buf   = q_rot      + (size_t)M * q_dim;             // [M, q_dim]
    float* k_in       = gate_buf   + (size_t)M * q_dim;             // [M, kv_dim]
    float* v_in       = k_in       + (size_t)M * kv_dim;            // [M, kv_dim]
    float* attn_gated = v_in       + (size_t)M * kv_dim;            // [M, q_dim]
    float* idx_k_raw  = attn_gated + (size_t)M * q_dim;             // [M, idx_head_dim]
    float* idx_q_buf  = idx_k_raw  + (size_t)M * d.idx_head_dim;    // [M, idx_q_dim]
    float* blk_scores = idx_q_buf  + (size_t)M * idx_q_dim;         // [max_blocks]

    const int group_budget = d.idx_topk / d.idx_block_size;
    const bool any_sparse = (group_budget > 0) && (((pos_start + M) / d.idx_block_size) > group_budget);

    qf4_project_batchM_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, M, qgate_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(k_type, w_k, x_f32, x_q8_1, k_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_project_batchM_cuda(v_type, w_v, x_f32, x_q8_1, v_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_cublas_bf16_gemm(w_idx_k_bf16, x_f32, idx_k_raw, M, d.idx_head_dim, d.hidden_size, stream);
    if (any_sparse) {
        qf4_cublas_bf16_gemm(w_idx_q_bf16, x_f32, idx_q_buf, M, idx_q_dim, d.hidden_size, stream);
    }

    const int prep_blocks = d.qsa_q_heads + d.qsa_kv_heads + (any_sparse ? d.idx_q_heads : 0);
    qf4_qsa_prep_qkv_idx_kernel<<<dim3(prep_blocks, M), 256, 0, stream>>>(
        q_gate, q_norm_f32, q_rot, gate_buf,
        k_in, v_in, k_norm_f32, k_cache, v_cache,
        idx_k_raw, idx_k_norm_f32, idx_pooled, idx_tail,
        any_sparse ? idx_q_buf : nullptr, idx_q_norm_f32,
        pos_start, d_mrope_pos, M,
        d.qsa_q_heads, d.qsa_kv_heads, d.qsa_head_dim,
        d.rope_dim, d.rope_theta, d.mrope_sec_h, d.mrope_sec_w,
        d.idx_q_heads, d.idx_head_dim, d.idx_block_size, eps);

    qf4_qsa_indexer_update_k_kernel<<<1, 256, 0, stream>>>(
        idx_k_raw, idx_k_norm_f32, idx_pooled, idx_tail,
        pos_start, d_mrope_pos, M,
        d.idx_head_dim, d.idx_block_size,
        d.rope_dim, d.rope_theta, d.mrope_sec_h, d.mrope_sec_w, eps, idx_tail_after_m0_out, idx_tail_after_m1_out);

    const int max_sel_stride = d.idx_topk + d.idx_block_size;
    int32_t* sel_counts = nullptr;
    if (any_sparse && d_sel_indices != nullptr) {
        sel_counts = d_sel_indices + (size_t)M * max_sel_stride;
        for (int m = 0; m < M; ++m) {
            const int n_kv = pos_start + m + 1;
            const int full_b = n_kv / d.idx_block_size;
            if (full_b > group_budget) {
                qf4_qsa_indexer_score_kernel<<<(full_b + 7) / 8, dim3(32, 8), 0, stream>>>(
                    idx_pooled, idx_q_buf + (size_t)m * idx_q_dim, blk_scores,
                    full_b, d.idx_q_heads, d.idx_head_dim);
                qf4_qsa_indexer_select_topk_kernel<<<1, 256, 0, stream>>>(
                    blk_scores, d_sel_indices + (size_t)m * max_sel_stride,
                    sel_counts + m, n_kv, d.idx_block_size, d.idx_topk);
            } else {
                cudaMemsetAsync(sel_counts + m, 0, sizeof(int32_t), stream);
            }
        }
    }

    const bool need_q8 = (out_type != QF4_TYPE_BF16 && out_type != QF4_TYPE_F16 && out_type != QF4_TYPE_F32);
    qf4_qsa_flash_attn_gate_q8_kernel<<<dim3(d.qsa_q_heads, M), dim3(32, 8), 0, stream>>>(
        q_rot, gate_buf, k_cache, v_cache,
        any_sparse ? d_sel_indices : nullptr,
        any_sparse ? sel_counts : nullptr,
        max_sel_stride, pos_start,
        d.qsa_q_heads, d.qsa_kv_heads, d.qsa_head_dim,
        attn_gated, need_q8 ? (block_q8_1*)q8_scratch : nullptr);

    qf4_project_batchM_cuda(out_type, w_out, attn_gated, q8_scratch, y_out, M, d.hidden_size, q_dim, stream);
}

void qf4_router_topk_batchM_cuda(
    const Qf4Dims& d,
    const void* w_gate, int32_t gate_type,
    const void* w_shexp_gate, int32_t shexp_gate_type,
    const float* x_f32,
    float* scratch_logits,
    int32_t* d_top_idx,
    float* d_top_w,
    float* d_shexp_gate_out,
    int M,
    cudaStream_t stream,
    uint32_t* d_expert_counts_accum)
{
    if (M <= 0) return;
    float* r_logits = scratch_logits;
    float* s_logits = scratch_logits + (size_t)M * d.n_experts;

    qf4_project_batchM_cuda(gate_type, w_gate, x_f32, nullptr, r_logits, M, d.n_experts, d.hidden_size, stream);
    if (w_shexp_gate != nullptr) {
        qf4_project_batchM_cuda(shexp_gate_type, w_shexp_gate, x_f32, nullptr, s_logits, M, 1, d.hidden_size, stream);
    }

    qf4_router_softmax_topk_kernel<<<M, 256, 0, stream>>>(
        r_logits, (w_shexp_gate != nullptr) ? s_logits : nullptr,
        d_top_idx, d_top_w, d_shexp_gate_out,
        d.n_experts, d.top_k, d.norm_topk_prob, d_expert_counts_accum);
}

void qf4_moe_shexp_and_l1_decode_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint8_t* base_vram_exp,
    const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    const int32_t* d_top_idx,
    float* d_down_all,
    void* q8_interm_all,
    cudaStream_t stream,
    bool force_f32_interm)
{
    const int max_inter = (d.moe_inter > d.shared_inter) ? d.moe_inter : d.shared_inter;
    const int interm_blocks = (max_inter + 31) / 32;
    const bool need_f32_interm = force_f32_interm ||
        (down_shexp_type == QF4_TYPE_BF16 || down_shexp_type == QF4_TYPE_F16 || down_shexp_type == QF4_TYPE_F32 ||
         down_exp_type   == QF4_TYPE_BF16 || down_exp_type   == QF4_TYPE_F16 || down_exp_type   == QF4_TYPE_F32);

    block_q8_1* q8_ptr = (block_q8_1*)q8_interm_all;
    float* f32_interm  = need_f32_interm
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * sizeof(block_q8_1))
        : nullptr;

    qf4_moe_gate_up_swiglu_q8_kernel<<<dim3(interm_blocks, d.top_k + 1), dim3(32, 8), 0, stream>>>(
        x_f32, (const block_q8_1*)x_q8_1,
        (const uint8_t*)w_gate_shexp, gate_shexp_type, qf4_ggml_row_bytes(gate_shexp_type, d.hidden_size),
        (const uint8_t*)w_up_shexp,   up_shexp_type,   qf4_ggml_row_bytes(up_shexp_type,   d.hidden_size),
        base_vram_exp, d_vram_exp_table,
        gate_exp_bytes, up_exp_bytes, expert_blob_bytes,
        gate_exp_type, qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        d_top_idx, d.hidden_size, d.moe_inter, d.shared_inter, d.top_k,
        q8_ptr, interm_blocks, f32_interm);

    qf4_moe_down_l1_shexp_kernel<<<dim3((d.hidden_size + 31) / 32, d.top_k + 1), dim3(32, 8), 0, stream>>>(
        q8_ptr, f32_interm, interm_blocks,
        (const uint8_t*)w_down_shexp, down_shexp_type, qf4_ggml_row_bytes(down_shexp_type, d.shared_inter),
        base_vram_exp, d_vram_exp_table,
        gate_exp_bytes + up_exp_bytes, expert_blob_bytes,
        down_exp_type, qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d_top_idx, d.hidden_size, d.moe_inter, d.shared_inter, d.top_k, d_down_all);
}

void qf4_moe_misses_decode_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const Qf4ActiveExpertPtrs* d_miss_ptrs,
    int n_gpu_misses,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    float* d_down_all,
    void* q8_interm_all,
    cudaStream_t stream,
    bool force_f32_interm)
{
    if (n_gpu_misses <= 0) return;
    const int max_inter = (d.moe_inter > d.shared_inter) ? d.moe_inter : d.shared_inter;
    const int interm_blocks = (max_inter + 31) / 32;
    const bool need_f32_interm = force_f32_interm ||
        (down_exp_type == QF4_TYPE_BF16 || down_exp_type == QF4_TYPE_F16 || down_exp_type == QF4_TYPE_F32);

    block_q8_1* q8_ptr = (block_q8_1*)q8_interm_all;
    float* f32_interm  = need_f32_interm
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * sizeof(block_q8_1))
        : nullptr;

    qf4_moe_misses_gate_up_kernel<<<dim3((d.moe_inter + 31) / 32, n_gpu_misses), dim3(32, 8), 0, stream>>>(
        x_f32, (const block_q8_1*)x_q8_1, d_miss_ptrs,
        gate_exp_type, qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        d.hidden_size, d.moe_inter, q8_ptr, interm_blocks, f32_interm);

    qf4_moe_misses_down_kernel<<<dim3((d.hidden_size + 31) / 32, n_gpu_misses), dim3(32, 8), 0, stream>>>(
        q8_ptr, f32_interm, interm_blocks, d_miss_ptrs,
        down_exp_type, qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d.hidden_size, d.moe_inter, d_down_all);
}

void qf4_moe_accum_hc_write_decode_cuda(
    const Qf4Dims& d,
    float* R,
    const float* d_down_all,
    const float* d_top_w,
    const float* d_shexp_gate,
    const float* d_hc_gates,
    const float* d_cpu_moe_out,
    cudaStream_t stream)
{
    qf4_moe_accum_hc_write_kernel<<<(d.hidden_size + 255) / 256, 256, 0, stream>>>(
        R, d_down_all, d_top_w, d_shexp_gate, d_hc_gates, d_cpu_moe_out,
        d.hidden_size, d.hc_count, d.top_k);
}

__global__ void qf4_prefill_shexp_swiglu_kernel(
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    const float* __restrict__ shexp_gate,
    float* __restrict__ act_out,
    int shared_inter,
    int M)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * shared_inter) return;
    const int m  = idx / shared_inter;
    const float gv = g_in[idx];
    const float uv = u_in[idx];
    const float sg = (shexp_gate != nullptr) ? shexp_gate[m] : 1.0f;
    act_out[idx] = (gv / (1.0f + expf(-gv))) * uv * sg;
}

__global__ void __launch_bounds__(256) qf4_prefill_tasks_gate_up_kernel(
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    int hidden_blocks,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4PrefillTask* __restrict__ tasks,
    size_t gate_exp_bytes,
    int32_t gate_type, size_t ge_rb,
    int32_t up_type, size_t ue_rb,
    int hidden_size,
    int moe_inter,
    block_q8_1* __restrict__ q8_interm_out,
    int interm_blocks,
    float* __restrict__ f32_interm_out)
{
    __shared__ float s_act[32];
    const int b32  = blockIdx.x;
    const int t_id = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    if (b32 * 32 >= moe_inter) return;

    const Qf4PrefillTask tk = tasks[t_id];
    const uint8_t* blob = exp_blobs[tk.blob_idx];
    if (blob == nullptr) return;
    const uint8_t* g_base = blob;
    const uint8_t* u_base = blob + gate_exp_bytes;
    const float* x_m = x_f32 + (size_t)tk.tok_idx * hidden_size;
    const block_q8_1* x_q8_m = x_q8 + (size_t)tk.tok_idx * hidden_blocks;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = b32 * 32 + warp * 4 + r;
        if (row < moe_inter) {
            const float gv = qf4_any_row_dot(gate_type, g_base + (size_t)row * ge_rb, x_m, x_q8_m, hidden_size, lane);
            const float uv = qf4_any_row_dot(up_type,   u_base + (size_t)row * ue_rb, x_m, x_q8_m, hidden_size, lane);
            if (lane == 0) {
                const float sw = (gv / (1.0f + expf(-gv))) * uv * tk.weight;
                s_act[warp * 4 + r] = sw;
                if (f32_interm_out != nullptr) {
                    f32_interm_out[(size_t)t_id * (interm_blocks * 32) + row] = sw;
                }
            }
        } else if (lane == 0) {
            s_act[warp * 4 + r] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float xi = qf4_finite_q8(s_act[lane]);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = q8_interm_out + (size_t)t_id * interm_blocks + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

__global__ void __launch_bounds__(256) qf4_prefill_tasks_down_atomic_kernel(
    const block_q8_1* __restrict__ q8_interm,
    const float* __restrict__ f32_interm,
    int interm_blocks,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4PrefillTask* __restrict__ tasks,
    size_t down_offset_bytes,
    int32_t down_type, size_t de_rb,
    int hidden_size,
    int moe_inter,
    float* __restrict__ sub_out)
{
    const int row  = blockIdx.x * 8 + threadIdx.y;
    const int t_id = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= hidden_size) return;

    const Qf4PrefillTask tk = tasks[t_id];
    const uint8_t* blob = exp_blobs[tk.blob_idx];
    if (blob == nullptr) return;
    const uint8_t* d_base = blob + down_offset_bytes;
    const block_q8_1* xq = q8_interm + (size_t)t_id * interm_blocks;
    const float* xf = (f32_interm != nullptr) ? (f32_interm + (size_t)t_id * (interm_blocks * 32)) : nullptr;

    const float val = qf4_any_row_dot(down_type, d_base + (size_t)row * de_rb, xf, xq, moe_inter, lane);
    if (lane == 0) {
        atomicAdd(&sub_out[(size_t)tk.tok_idx * hidden_size + row], val);
    }
}

void qf4_moe_prefill_batchM_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate,
    const uint8_t* const* d_exp_blobs,
    const Qf4PrefillTask* d_tasks,
    int n_tasks,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    int32_t gate_exp_type,
    int32_t up_exp_type,
    int32_t down_exp_type,
    int M,
    float* sub_out,
    float* scratch,
    void* q8_interm_tasks,
    cudaStream_t stream)
{
    if (M <= 0) return;

    // 1. Shared Expert across M tokens -> writes initial sub_out[M, hidden_size]
    float* sh_g   = scratch;                                    // [M, shared_inter]
    float* sh_u   = sh_g + (size_t)M * d.shared_inter;          // [M, shared_inter]
    float* sh_act = sh_u + (size_t)M * d.shared_inter;          // [M, shared_inter]
    qf4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_f32, x_q8_1, sh_g, M, d.shared_inter, d.hidden_size, stream);
    qf4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_f32, x_q8_1, sh_u, M, d.shared_inter, d.hidden_size, stream);

    const int n_sh = M * d.shared_inter;
    qf4_prefill_shexp_swiglu_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
        sh_g, sh_u, d_shexp_gate, sh_act, d.shared_inter, M);

    const bool sh_need_q8 = (down_shexp_type != QF4_TYPE_BF16 && down_shexp_type != QF4_TYPE_F16 && down_shexp_type != QF4_TYPE_F32);
    if (sh_need_q8) {
        qf4_quantize_q8_1_cuda(sh_act, q8_interm_tasks, n_sh, stream);
    }
    qf4_project_batchM_cuda(down_shexp_type, w_down_shexp, sh_act, q8_interm_tasks, sub_out, M, d.hidden_size, d.shared_inter, stream);

    // 2. Routed Expert Tasks -> atomicAdd into sub_out[M, hidden_size]
    if (n_tasks <= 0) return;
    const int hidden_blocks = (d.hidden_size + 31) / 32;
    const int interm_blocks = (d.moe_inter + 31) / 32;
    const bool need_f32 = (down_exp_type == QF4_TYPE_BF16 || down_exp_type == QF4_TYPE_F16 || down_exp_type == QF4_TYPE_F32);

    block_q8_1* q8_ptr = (block_q8_1*)q8_interm_tasks;
    float* f32_ptr = need_f32
        ? (float*)((uint8_t*)q8_interm_tasks + (size_t)n_tasks * interm_blocks * sizeof(block_q8_1))
        : nullptr;

    qf4_prefill_tasks_gate_up_kernel<<<dim3(interm_blocks, n_tasks), dim3(32, 8), 0, stream>>>(
        x_f32, (const block_q8_1*)x_q8_1, hidden_blocks, d_exp_blobs, d_tasks,
        gate_exp_bytes,
        gate_exp_type, qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        d.hidden_size, d.moe_inter, q8_ptr, interm_blocks, f32_ptr);

    qf4_prefill_tasks_down_atomic_kernel<<<dim3((d.hidden_size + 7) / 8, n_tasks), dim3(32, 8), 0, stream>>>(
        q8_ptr, f32_ptr, interm_blocks, d_exp_blobs, d_tasks,
        gate_exp_bytes + up_exp_bytes,
        down_exp_type, qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d.hidden_size, d.moe_inter, sub_out);
}

__global__ void qf4_scale_rows_batchM_kernel(
    float* __restrict__ y,
    const float* __restrict__ row_scales,
    int hidden_size,
    int M)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * hidden_size) return;
    const int m = idx / hidden_size;
    y[idx] *= row_scales[m];
}

void qf4_moe_shexp_prefill_batchM_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate,
    int M,
    float* sub_out,
    float* scratch,
    void* q8_interm_scratch,
    cudaStream_t stream)
{
    if (M <= 0) return;
    float* sh_g   = scratch;                                    // [M, shared_inter]
    float* sh_u   = sh_g + (size_t)M * d.shared_inter;          // [M, shared_inter]
    float* sh_act = sh_u + (size_t)M * d.shared_inter;          // [M, shared_inter]
    qf4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_f32, x_q8_1, sh_g, M, d.shared_inter, d.hidden_size, stream);
    qf4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_f32, x_q8_1, sh_u, M, d.shared_inter, d.hidden_size, stream);

    const int n_sh = M * d.shared_inter;
    qf4_prefill_shexp_swiglu_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
        sh_g, sh_u, nullptr, sh_act, d.shared_inter, M);

    const bool sh_need_q8 = (down_shexp_type != QF4_TYPE_BF16 && down_shexp_type != QF4_TYPE_F16 && down_shexp_type != QF4_TYPE_F32);
    if (sh_need_q8) {
        qf4_quantize_q8_1_cuda(sh_act, q8_interm_scratch, n_sh, stream);
    }
    qf4_project_batchM_cuda(down_shexp_type, w_down_shexp, sh_act, q8_interm_scratch, sub_out, M, d.hidden_size, d.shared_inter, stream);
    if (d_shexp_gate != nullptr) {
        const int n_out = M * d.hidden_size;
        qf4_scale_rows_batchM_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(
            sub_out, d_shexp_gate, d.hidden_size, M);
    }
}

// Compile-time-typed, 100% register-unrolled (`STACK = 0`!) Multi-Token MoE Tile Dot Product (`cnt = 1..MAX_TM`):
// Unpacks each quantized weight block ONCE into registers and executes `dp4a` against shared-memory `s_x[0..cnt-1]`!
template <int QUANT_TYPE, int LANES, int X_STRIDE, int MAX_TM>
__device__ __forceinline__ void qf4_subwarp_tileM_dot_typed(
    const uint8_t* __restrict__ row,
    const block_q8_1* __restrict__ s_x_base,
    int n_cols,
    int sub_lane,
    int cnt,
    float (&out_vals)[MAX_TM])
{
    float acc[MAX_TM];
    #pragma unroll
    for (int c = 0; c < MAX_TM; ++c) acc[c] = 0.0f;

    if (row != nullptr) {
        if constexpr (QUANT_TYPE == QF4_TYPE_IQ3_XXS) {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
            for (int idx = sub_lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int2 q3p = make_int2(qf4_get_int_b2(bq3[kbx].qs, iqs), qf4_get_int_b2(bq3[kbx].qs, iqs + 1));
                const uint32_t aux32 = qf4_get_int_b2(bq3[kbx].qs, 16 + sub);
                int g[8];
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int2 gp = make_int2(
                        __ldg(iq3xxs_grid + qf4_get_u8_2(q3p, l0 + 0)),
                        __ldg(iq3xxs_grid + qf4_get_u8_2(q3p, l0 + 1)));
                    const uint32_t signs = qf4_unpack_ksigns(aux32 >> (7 * l0 / 2));
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    g[l0 + 0] = __vsub4(gp.x ^ s0, s0);
                    g[l0 + 1] = __vsub4(gp.y ^ s1, s1);
                }
                const float wd   = 0.25f * __half2float(bq3[kbx].d);
                const float ls_f = (float)(2 * (int)(aux32 >> 28) + 1);
                const int x_blk  = kbx * 8 + sub;
                #pragma unroll
                for (int c = 0; c < MAX_TM; ++c) {
                    if (c < cnt) {
                        const block_q8_1& bq8 = s_x_base[c * X_STRIDE + x_blk];
                        int sumi = 0;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) sumi = qf4_dp4a(g[l], qf4_get_int_b4(bq8.qs, l), sumi);
                        acc[c] += wd * __low2float(bq8.ds) * ls_f * (float)sumi;
                    }
                }
            }
        } else if constexpr (QUANT_TYPE == QF4_TYPE_IQ2_XS) {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
            for (int idx = sub_lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int2 q2p = make_int2(qf4_get_int_b2(bq2[kbx].qs, iqs), qf4_get_int_b2(bq2[kbx].qs, iqs + 1));
                const int ls0 = bq2[kbx].scales[sub] & 0x0F;
                const int ls1 = bq2[kbx].scales[sub] >> 4;
                int g[8];
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const int q2_val = qf4_get_u16_2(q2p, l0 / 2);
                    const uint2 gp = __ldg(((const uint2*)iq2xs_grid) + (q2_val & 0x1FF));
                    const uint32_t signs = qf4_unpack_ksigns(q2_val >> 9);
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    g[l0 + 0] = __vsub4(gp.x ^ s0, s0);
                    g[l0 + 1] = __vsub4(gp.y ^ s1, s1);
                }
                const float wd  = __half2float(bq2[kbx].d);
                const int x_blk = kbx * 8 + sub;
                #pragma unroll
                for (int c = 0; c < MAX_TM; ++c) {
                    if (c < cnt) {
                        const block_q8_1& bq8 = s_x_base[c * X_STRIDE + x_blk];
                        int sumi0 = 0, sumi1 = 0;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) sumi0 = qf4_dp4a(g[l],     qf4_get_int_b4(bq8.qs, l),     sumi0);
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) sumi1 = qf4_dp4a(g[l + 4], qf4_get_int_b4(bq8.qs, l + 4), sumi1);
                        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                        acc[c] += (wd * __low2float(bq8.ds)) * (float)sumi;
                    }
                }
            }
        } else if constexpr (QUANT_TYPE == QF4_TYPE_IQ2_XXS) {
            const int n_sub = (n_cols >> 8) * 8;
            const block_iq2_xxs* bq2 = (const block_iq2_xxs*)row;
            for (int idx = sub_lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 3;
                const int sub = idx & 7;
                const int iqs = 2 * sub;
                const int q2 = qf4_get_int_b2(bq2[kbx].qs, iqs);
                const uint32_t aux32 = qf4_get_int_b2(bq2[kbx].qs, iqs + 1);
                int g[8];
                #pragma unroll
                for (int k0 = 0; k0 < 8; k0 += 2) {
                    const uint2 grid_pos = __ldg(((const uint2*)iq2xxs_grid) + qf4_get_u8(q2, k0 / 2));
                    const uint32_t signs = qf4_unpack_ksigns(aux32 >> (7 * k0 / 2));
                    const int s0 = __vcmpne4(signs & 0x08040201u, 0);
                    const int s1 = __vcmpne4(signs & 0x80402010u, 0);
                    g[k0 + 0] = __vsub4(grid_pos.x ^ s0, s0);
                    g[k0 + 1] = __vsub4(grid_pos.y ^ s1, s1);
                }
                const int ls    = (aux32 >> 27) | 1;
                const float wd  = __half2float(bq2[kbx].d);
                const int x_blk = kbx * 8 + sub;
                #pragma unroll
                for (int c = 0; c < MAX_TM; ++c) {
                    if (c < cnt) {
                        const block_q8_1& bq8 = s_x_base[c * X_STRIDE + x_blk];
                        int sumi = 0;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) sumi = qf4_dp4a(g[l], qf4_get_int_b4(bq8.qs, l), sumi);
                        sumi = sumi * ls / 8;
                        acc[c] += (wd * __low2float(bq8.ds)) * (float)sumi;
                    }
                }
            }
        } else if constexpr (QUANT_TYPE == QF4_TYPE_Q4_K) {
            const int n_sub = (n_cols >> 8) * 4;
            const block_q4_K* bq4 = (const block_q4_K*)row;
            for (int idx = sub_lane; idx < n_sub; idx += LANES) {
                const int kbx = idx >> 2;
                const int j   = idx & 3;
                const int bq8_off = 2 * j;
                const uint32_t scm = qf4_k_scale_min_u32(bq4[kbx].scales, bq8_off);
                const float2 dm = __half22float2(bq4[kbx].dm);
                const float sc0 = (float)qf4_get_u8((int)scm, 0);
                const float sc1 = (float)qf4_get_u8((int)scm, 1);
                const float m0  = (float)qf4_get_u8((int)scm, 2);
                const float m1  = (float)qf4_get_u8((int)scm, 3);
                int qlo[8], qhi[8];
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int qv = qf4_get_int_b4(bq4[kbx].qs, j * 8 + l);
                    qlo[l] = qv & 0x0F0F0F0F;
                    qhi[l] = (qv >> 4) & 0x0F0F0F0F;
                }
                const int x_blk = kbx * 8 + bq8_off;
                #pragma unroll
                for (int c = 0; c < MAX_TM; ++c) {
                    if (c < cnt) {
                        const block_q8_1* bq8 = s_x_base + c * X_STRIDE + x_blk;
                        int dot0 = 0, dot1 = 0;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            dot0 = qf4_dp4a(qlo[l], qf4_get_int_b4(bq8[0].qs, l), dot0);
                            dot1 = qf4_dp4a(qhi[l], qf4_get_int_b4(bq8[1].qs, l), dot1);
                        }
                        acc[c] += dm.x * (__low2float(bq8[0].ds) * sc0 * (float)dot0 + __low2float(bq8[1].ds) * sc1 * (float)dot1)
                                - dm.y * (m0 * __high2float(bq8[0].ds) + m1 * __high2float(bq8[1].ds));
                    }
                }
            }
        } else if constexpr (QUANT_TYPE == QF4_TYPE_Q8_0) {
            const int nb = n_cols >> 5;
            const block_q8_0* bq = (const block_q8_0*)row;
            for (int kbx = sub_lane; kbx < nb; kbx += LANES) {
                int wq[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wq[j] = qf4_get_int_b2(bq[kbx].qs, j);
                const float wd = __half2float(bq[kbx].d);
                #pragma unroll
                for (int c = 0; c < MAX_TM; ++c) {
                    if (c < cnt) {
                        const block_q8_1& bq8 = s_x_base[c * X_STRIDE + kbx];
                        const int* u4 = (const int*)bq8.qs;
                        int sumi = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) sumi = qf4_dp4a(wq[j], u4[j], sumi);
                        acc[c] += (wd * __low2float(bq8.ds)) * (float)sumi;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < MAX_TM; ++c) {
        out_vals[c] = (c < cnt) ? qf4_subwarp_sum<LANES>(acc[c]) : 0.0f;
    }
}

template <int QUANT_TYPE, int MAX_TM>
__global__ void __launch_bounds__(256) qf4_moe_tiles_gate_up_typed_kernel(
    const block_q8_1* __restrict__ x_q8,
    int hidden_blocks,
    const uint8_t* __restrict__ base_vram_exp,
    size_t expert_blob_bytes,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4MoETileTask* __restrict__ tasks,
    const int32_t* __restrict__ d_n_tiles_opt,
    size_t gate_exp_bytes,
    size_t ge_rb,
    size_t ue_rb,
    int hidden_size,
    int moe_inter,
    block_q8_1* __restrict__ q8_interm_out,
    int interm_blocks,
    float* __restrict__ f32_interm_out)
{
    __shared__ block_q8_1 s_x[MAX_TM][64];
    __shared__ float s_act[MAX_TM][32];
    __shared__ Qf4MoETileTask s_tk;

    const int b32  = blockIdx.x;
    const int t_id = blockIdx.y;
    if (b32 * 32 >= moe_inter) return;
    if (d_n_tiles_opt != nullptr && t_id >= *d_n_tiles_opt) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    if (tid == 0) s_tk = tasks[t_id];
    __syncthreads();

    const int cnt = (s_tk.n_toks <= MAX_TM) ? s_tk.n_toks : MAX_TM;
    if (cnt <= 0) return;

    const uint8_t* blob = nullptr;
    if (s_tk.blob_idx >= 0) {
        blob = (exp_blobs != nullptr) ? exp_blobs[s_tk.blob_idx] : nullptr;
    } else {
        const int eid = -s_tk.blob_idx - 1;
        if (base_vram_exp != nullptr) blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        else if (exp_blobs != nullptr) blob = exp_blobs[eid];
    }
    if (blob == nullptr) return;

    for (int c = 0; c < cnt; ++c) {
        qf4_copy_q8_1_smem(s_x[c], x_q8 + (size_t)s_tk.tok_idx[c] * hidden_blocks, hidden_blocks, tid, 256);
    }
    __syncthreads();

    const uint8_t* g_base = blob;
    const uint8_t* u_base = blob + gate_exp_bytes;
    const int sub_id   = tid >> 4;
    const int sub_lane = tid & 15;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = b32 * 32 + sub_id * 2 + r;
        const bool valid = (row < moe_inter);
        const uint8_t* g_row = valid ? (g_base + (size_t)row * ge_rb) : nullptr;
        const uint8_t* u_row = valid ? (u_base + (size_t)row * ue_rb) : nullptr;

        float vals[MAX_TM];
        qf4_subwarp_tileM_dot_typed<QUANT_TYPE, 16, 64, MAX_TM>(g_row, &s_x[0][0], hidden_size, sub_lane, cnt, vals);
        if (sub_lane == 0) {
            #pragma unroll
            for (int c = 0; c < MAX_TM; ++c) {
                if (c < cnt) {
                    const float gv = vals[c];
                    s_act[c][sub_id * 2 + r] = valid ? (gv / (1.0f + expf(-gv))) : 0.0f;
                }
            }
        }
        qf4_subwarp_tileM_dot_typed<QUANT_TYPE, 16, 64, MAX_TM>(u_row, &s_x[0][0], hidden_size, sub_lane, cnt, vals);
        if (sub_lane == 0) {
            #pragma unroll
            for (int c = 0; c < MAX_TM; ++c) {
                if (c < cnt) {
                    const float sw = s_act[c][sub_id * 2 + r] * vals[c];
                    s_act[c][sub_id * 2 + r] = sw;
                    if (valid && f32_interm_out != nullptr) {
                        f32_interm_out[((size_t)t_id * QF4_MOE_TILE_M + c) * (interm_blocks * 32) + row] = sw;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int c = warp; c < cnt; c += 8) {
        const float xi = qf4_finite_q8(s_act[c][lane]);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = q8_interm_out + ((size_t)t_id * QF4_MOE_TILE_M + c) * interm_blocks + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

template <int QUANT_TYPE, int MAX_TM>
__global__ void __launch_bounds__(256) qf4_moe_tiles_down_typed_kernel(
    const block_q8_1* __restrict__ q8_interm,
    int interm_blocks,
    const uint8_t* __restrict__ base_vram_exp,
    size_t expert_blob_bytes,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4MoETileTask* __restrict__ tasks,
    const int32_t* __restrict__ d_n_tiles_opt,
    size_t down_offset_bytes,
    size_t de_rb,
    int hidden_size,
    int moe_inter,
    float* __restrict__ sub_out)
{
    __shared__ block_q8_1 s_q8[MAX_TM][32];
    __shared__ Qf4MoETileTask s_tk;

    const int t_id = blockIdx.y;
    if (d_n_tiles_opt != nullptr && t_id >= *d_n_tiles_opt) return;

    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int sub_id   = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 32 + sub_id;

    if (tid == 0) s_tk = tasks[t_id];
    __syncthreads();

    const int cnt = (s_tk.n_toks <= MAX_TM) ? s_tk.n_toks : MAX_TM;
    if (cnt <= 0) return;

    const uint8_t* blob = nullptr;
    if (s_tk.blob_idx >= 0) {
        blob = (exp_blobs != nullptr) ? exp_blobs[s_tk.blob_idx] : nullptr;
    } else {
        const int eid = -s_tk.blob_idx - 1;
        if (base_vram_exp != nullptr) blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        else if (exp_blobs != nullptr) blob = exp_blobs[eid];
    }
    if (blob == nullptr) return;

    const block_q8_1* tile_q8 = q8_interm + (size_t)t_id * QF4_MOE_TILE_M * interm_blocks;
    for (int c = 0; c < cnt; ++c) {
        qf4_copy_q8_1_smem(s_q8[c], tile_q8 + (size_t)c * interm_blocks, interm_blocks, tid, 256);
    }
    __syncthreads();

    const uint8_t* d_row = (row < hidden_size) ? (blob + down_offset_bytes + (size_t)row * de_rb) : nullptr;
    float vals[MAX_TM];
    qf4_subwarp_tileM_dot_typed<QUANT_TYPE, 8, 32, MAX_TM>(d_row, &s_q8[0][0], moe_inter, sub_lane, cnt, vals);
    if (sub_lane == 0 && d_row != nullptr) {
        #pragma unroll
        for (int c = 0; c < MAX_TM; ++c) {
            if (c < cnt) {
                atomicAdd(&sub_out[(size_t)s_tk.tok_idx[c] * hidden_size + row], vals[c] * s_tk.tok_w[c]);
            }
        }
    }
}

__global__ void __launch_bounds__(256) qf4_moe_tiles_gate_up_kernel(
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    int hidden_blocks,
    const uint8_t* __restrict__ base_vram_exp,
    size_t expert_blob_bytes,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4MoETileTask* __restrict__ tasks,
    const int32_t* __restrict__ d_n_tiles_opt,
    size_t gate_exp_bytes,
    int32_t gate_type, size_t ge_rb,
    int32_t up_type, size_t ue_rb,
    int hidden_size,
    int moe_inter,
    block_q8_1* __restrict__ q8_interm_out,
    int interm_blocks,
    float* __restrict__ f32_interm_out)
{
    __shared__ block_q8_1 s_x[QF4_MOE_TILE_M][68];
    __shared__ float s_act[QF4_MOE_TILE_M][32];
    __shared__ Qf4MoETileTask s_tk;

    const int b32  = blockIdx.x;
    const int t_id = blockIdx.y;
    if (b32 * 32 >= moe_inter) return;
    if (d_n_tiles_opt != nullptr && t_id >= *d_n_tiles_opt) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    if (tid == 0) s_tk = tasks[t_id];
    __syncthreads();

    const int cnt = s_tk.n_toks;
    if (cnt <= 0) return;

    const uint8_t* blob = nullptr;
    if (s_tk.blob_idx >= 0) {
        blob = (exp_blobs != nullptr) ? exp_blobs[s_tk.blob_idx] : nullptr;
    } else {
        const int eid = -s_tk.blob_idx - 1;
        if (base_vram_exp != nullptr) blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        else if (exp_blobs != nullptr) blob = exp_blobs[eid];
    }
    if (blob == nullptr) return;

    if (x_q8 != nullptr && hidden_blocks <= 68) {
        for (int c = 0; c < cnt; ++c) {
            qf4_copy_q8_1_smem(s_x[c], x_q8 + (size_t)s_tk.tok_idx[c] * hidden_blocks, hidden_blocks, tid, 256);
        }
        __syncthreads();
    }

    const uint8_t* g_base = blob;
    const uint8_t* u_base = blob + gate_exp_bytes;
    const int sub_id   = tid >> 4;
    const int sub_lane = tid & 15;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = b32 * 32 + sub_id * 2 + r;
        const bool valid = (row < moe_inter);
        const uint8_t* g_row = valid ? (g_base + (size_t)row * ge_rb) : nullptr;
        const uint8_t* u_row = valid ? (u_base + (size_t)row * ue_rb) : nullptr;
        for (int c = 0; c < cnt; ++c) {
            const int tok = s_tk.tok_idx[c];
            const float* xf = (x_f32 != nullptr) ? (x_f32 + (size_t)tok * hidden_size) : nullptr;
            const block_q8_1* xq = (x_q8 != nullptr && hidden_blocks <= 68)
                ? s_x[c]
                : (x_q8 + (size_t)tok * hidden_blocks);
            const float gp = valid ? qf4_any_subwarp_row_dot_partial<16>(gate_type, g_row, xf, xq, hidden_size, sub_lane) : 0.0f;
            const float up = valid ? qf4_any_subwarp_row_dot_partial<16>(up_type,   u_row, xf, xq, hidden_size, sub_lane) : 0.0f;
            const float gv = qf4_subwarp_sum<16>(gp);
            const float uv = qf4_subwarp_sum<16>(up);
            if (sub_lane == 0) {
                const float sw = valid ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
                s_act[c][sub_id * 2 + r] = sw;
                if (valid && f32_interm_out != nullptr) {
                    f32_interm_out[((size_t)t_id * QF4_MOE_TILE_M + c) * (interm_blocks * 32) + row] = sw;
                }
            }
        }
    }
    __syncthreads();

    for (int c = warp; c < cnt; c += 8) {
        const float xi = qf4_finite_q8(s_act[c][lane]);
        float amax = fabsf(xi);
        float sum  = xi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d = amax * (1.0f / 127.0f);
        block_q8_1* blk = q8_interm_out + ((size_t)t_id * QF4_MOE_TILE_M + c) * interm_blocks + b32;
        blk->qs[lane] = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
        if (lane == 0) {
            blk->ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

__global__ void __launch_bounds__(256) qf4_moe_tiles_down_atomic_kernel(
    const block_q8_1* __restrict__ q8_interm,
    const float* __restrict__ f32_interm,
    int interm_blocks,
    const uint8_t* __restrict__ base_vram_exp,
    size_t expert_blob_bytes,
    const uint8_t* const* __restrict__ exp_blobs,
    const Qf4MoETileTask* __restrict__ tasks,
    const int32_t* __restrict__ d_n_tiles_opt,
    size_t down_offset_bytes,
    int32_t down_type, size_t de_rb,
    int hidden_size,
    int moe_inter,
    float* __restrict__ sub_out)
{
    __shared__ block_q8_1 s_q8[QF4_MOE_TILE_M][32];
    __shared__ Qf4MoETileTask s_tk;

    const int t_id = blockIdx.y;
    if (d_n_tiles_opt != nullptr && t_id >= *d_n_tiles_opt) return;

    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int sub_id   = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 32 + sub_id;

    if (tid == 0) s_tk = tasks[t_id];
    __syncthreads();

    const int cnt = s_tk.n_toks;
    if (cnt <= 0) return;

    const uint8_t* blob = nullptr;
    if (s_tk.blob_idx >= 0) {
        blob = (exp_blobs != nullptr) ? exp_blobs[s_tk.blob_idx] : nullptr;
    } else {
        const int eid = -s_tk.blob_idx - 1;
        if (base_vram_exp != nullptr) blob = base_vram_exp + (size_t)eid * expert_blob_bytes;
        else if (exp_blobs != nullptr) blob = exp_blobs[eid];
    }
    if (blob == nullptr) return;

    if (f32_interm == nullptr && interm_blocks <= 32) {
        const block_q8_1* tile_q8 = q8_interm + (size_t)t_id * QF4_MOE_TILE_M * interm_blocks;
        for (int c = 0; c < cnt; ++c) {
            qf4_copy_q8_1_smem(s_q8[c], tile_q8 + (size_t)c * interm_blocks, interm_blocks, tid, 256);
        }
        __syncthreads();
    }

    const uint8_t* d_row = (row < hidden_size) ? (blob + down_offset_bytes + (size_t)row * de_rb) : nullptr;
    for (int c = 0; c < cnt; ++c) {
        const block_q8_1* xq = (f32_interm == nullptr && interm_blocks <= 32)
            ? s_q8[c]
            : (q8_interm + ((size_t)t_id * QF4_MOE_TILE_M + c) * interm_blocks);
        const float* xf = (f32_interm != nullptr)
            ? (f32_interm + ((size_t)t_id * QF4_MOE_TILE_M + c) * (interm_blocks * 32))
            : nullptr;
        const float partial = (d_row != nullptr)
            ? qf4_any_subwarp_row_dot_partial<8>(down_type, d_row, xf, xq, moe_inter, sub_lane)
            : 0.0f;
        const float val = qf4_subwarp_sum<8>(partial);
        if (sub_lane == 0 && d_row != nullptr) {
            atomicAdd(&sub_out[(size_t)s_tk.tok_idx[c] * hidden_size + row], val * s_tk.tok_w[c]);
        }
    }
}

void qf4_moe_grouped_tiles_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const uint8_t* base_vram_exp,
    size_t expert_blob_bytes,
    const uint8_t* const* d_exp_blobs,
    const Qf4MoETileTask* d_tile_tasks,
    int n_tile_tasks,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    int32_t gate_exp_type,
    int32_t up_exp_type,
    int32_t down_exp_type,
    float* sub_out,
    void* q8_interm_tiles,
    cudaStream_t stream,
    const int32_t* d_n_tiles_opt,
    bool small_tile_m)
{
    if (n_tile_tasks <= 0) return;
    const int hidden_blocks = (d.hidden_size + 31) / 32;
    const int interm_blocks = (d.moe_inter + 31) / 32;
    const bool need_f32 = (down_exp_type == QF4_TYPE_BF16 || down_exp_type == QF4_TYPE_F16 || down_exp_type == QF4_TYPE_F32);

    block_q8_1* q8_ptr = (block_q8_1*)q8_interm_tiles;
    float* f32_ptr = need_f32
        ? (float*)((uint8_t*)q8_interm_tiles + (size_t)n_tile_tasks * QF4_MOE_TILE_M * interm_blocks * sizeof(block_q8_1))
        : nullptr;

    const size_t ge_rb = qf4_ggml_row_bytes(gate_exp_type, d.hidden_size);
    const size_t ue_rb = qf4_ggml_row_bytes(up_exp_type,   d.hidden_size);
    const size_t de_rb = qf4_ggml_row_bytes(down_exp_type, d.moe_inter);
    const dim3 gu_grid(interm_blocks, n_tile_tasks);
    const dim3 dn_grid((d.hidden_size + 31) / 32, n_tile_tasks);
    const dim3 blk(32, 8);

    bool gu_dispatched = false;
    if (x_q8_1 != nullptr && hidden_blocks <= 64 && gate_exp_type == up_exp_type) {
        #define QF4_LAUNCH_GU(QT) \
            if (small_tile_m) { \
                qf4_moe_tiles_gate_up_typed_kernel<QT, 8><<<gu_grid, blk, 0, stream>>>( \
                    (const block_q8_1*)x_q8_1, hidden_blocks, base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt, \
                    gate_exp_bytes, ge_rb, ue_rb, d.hidden_size, d.moe_inter, q8_ptr, interm_blocks, f32_ptr); \
            } else { \
                qf4_moe_tiles_gate_up_typed_kernel<QT, QF4_MOE_TILE_M><<<gu_grid, blk, 0, stream>>>( \
                    (const block_q8_1*)x_q8_1, hidden_blocks, base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt, \
                    gate_exp_bytes, ge_rb, ue_rb, d.hidden_size, d.moe_inter, q8_ptr, interm_blocks, f32_ptr); \
            } \
            gu_dispatched = true;

        switch (gate_exp_type) {
            case QF4_TYPE_IQ3_XXS: QF4_LAUNCH_GU(QF4_TYPE_IQ3_XXS); break;
            case QF4_TYPE_IQ2_XS:  QF4_LAUNCH_GU(QF4_TYPE_IQ2_XS);  break;
            case QF4_TYPE_IQ2_XXS: QF4_LAUNCH_GU(QF4_TYPE_IQ2_XXS); break;
            case QF4_TYPE_Q4_K:    QF4_LAUNCH_GU(QF4_TYPE_Q4_K);    break;
            case QF4_TYPE_Q8_0:    QF4_LAUNCH_GU(QF4_TYPE_Q8_0);    break;
            default: break;
        }
        #undef QF4_LAUNCH_GU
    }
    if (!gu_dispatched) {
        qf4_moe_tiles_gate_up_kernel<<<gu_grid, blk, 0, stream>>>(
            x_f32, (const block_q8_1*)x_q8_1, hidden_blocks,
            base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt,
            gate_exp_bytes, gate_exp_type, ge_rb, up_exp_type, ue_rb,
            d.hidden_size, d.moe_inter, q8_ptr, interm_blocks, f32_ptr);
    }

    bool dn_dispatched = false;
    if (!need_f32 && interm_blocks <= 32) {
        const size_t dn_off = gate_exp_bytes + up_exp_bytes;
        #define QF4_LAUNCH_DN(QT) \
            if (small_tile_m) { \
                qf4_moe_tiles_down_typed_kernel<QT, 8><<<dn_grid, blk, 0, stream>>>( \
                    q8_ptr, interm_blocks, base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt, \
                    dn_off, de_rb, d.hidden_size, d.moe_inter, sub_out); \
            } else { \
                qf4_moe_tiles_down_typed_kernel<QT, QF4_MOE_TILE_M><<<dn_grid, blk, 0, stream>>>( \
                    q8_ptr, interm_blocks, base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt, \
                    dn_off, de_rb, d.hidden_size, d.moe_inter, sub_out); \
            } \
            dn_dispatched = true;

        switch (down_exp_type) {
            case QF4_TYPE_IQ3_XXS: QF4_LAUNCH_DN(QF4_TYPE_IQ3_XXS); break;
            case QF4_TYPE_IQ2_XS:  QF4_LAUNCH_DN(QF4_TYPE_IQ2_XS);  break;
            case QF4_TYPE_IQ2_XXS: QF4_LAUNCH_DN(QF4_TYPE_IQ2_XXS); break;
            case QF4_TYPE_Q4_K:    QF4_LAUNCH_DN(QF4_TYPE_Q4_K);    break;
            case QF4_TYPE_Q8_0:    QF4_LAUNCH_DN(QF4_TYPE_Q8_0);    break;
            default: break;
        }
        #undef QF4_LAUNCH_DN
    }
    if (!dn_dispatched) {
        qf4_moe_tiles_down_atomic_kernel<<<dn_grid, blk, 0, stream>>>(
            q8_ptr, f32_ptr, interm_blocks,
            base_vram_exp, expert_blob_bytes, d_exp_blobs, d_tile_tasks, d_n_tiles_opt,
            gate_exp_bytes + up_exp_bytes, down_exp_type, de_rb,
            d.hidden_size, d.moe_inter, sub_out);
    }
}

__global__ void qf4_build_vram_tiles_smallM_kernel(
    const int32_t* __restrict__ d_top_idx,
    const float* __restrict__ d_top_w,
    int M,
    int top_k,
    int n_experts,
    Qf4MoETileTask* __restrict__ out_tasks,
    int32_t* __restrict__ out_n_tiles)
{
    __shared__ int tile_eids[128];
    if (threadIdx.x != 0) return;
    int n_tiles = 0;
    const int total = M * top_k;
    for (int i = 0; i < total; ++i) {
        const int eid = d_top_idx[i];
        if (eid < 0 || eid >= n_experts) continue;
        const int tok = i / top_k;
        const float wt = d_top_w[i];
        int found = -1;
        for (int t = 0; t < n_tiles; ++t) {
            if (tile_eids[t] == eid && out_tasks[t].n_toks < QF4_MOE_TILE_M) {
                found = t;
                break;
            }
        }
        if (found < 0) {
            found = n_tiles++;
            tile_eids[found] = eid;
            out_tasks[found].blob_idx = -(eid + 1);
            out_tasks[found].n_toks   = 0;
        }
        const int c = out_tasks[found].n_toks++;
        out_tasks[found].tok_idx[c] = tok;
        out_tasks[found].tok_w[c]   = wt;
    }
    *out_n_tiles = n_tiles;
}

// Parallel GPU bucket-linked tile builder for `M = 9..512` (`total <= 8192`, `n_experts <= 512`):
// Eliminates 100% of CPU-GPU router syncs during All-VRAM batched prefill!
__global__ void __launch_bounds__(256) qf4_build_vram_tiles_batchM_kernel(
    const int32_t* __restrict__ d_top_idx,
    const float* __restrict__ d_top_w,
    int M,
    int top_k,
    int n_experts,
    Qf4MoETileTask* __restrict__ out_tasks,
    int32_t* __restrict__ out_n_tiles)
{
    __shared__ int s_head[512];
    __shared__ int s_next[8192];
    __shared__ int s_tile_base;

    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += 256) s_head[e] = -1;
    if (tid == 0) s_tile_base = 0;
    __syncthreads();

    const int total = M * top_k;
    for (int i = tid; i < total; i += 256) {
        const int eid = d_top_idx[i];
        if (eid >= 0 && eid < n_experts && i < 8192) {
            s_next[i] = atomicExch(&s_head[eid], i);
        }
    }
    __syncthreads();

    for (int eid = tid; eid < n_experts; eid += 256) {
        int cnt = 0;
        for (int cur = s_head[eid]; cur >= 0; cur = s_next[cur]) ++cnt;
        if (cnt <= 0) continue;

        const int n_t  = (cnt + QF4_MOE_TILE_M - 1) / QF4_MOE_TILE_M;
        const int base = atomicAdd(&s_tile_base, n_t);
        int cur = s_head[eid];
        for (int t = 0; t < n_t; ++t) {
            Qf4MoETileTask tk;
            tk.blob_idx = -(eid + 1);
            const int take = (cnt - t * QF4_MOE_TILE_M < QF4_MOE_TILE_M) ? (cnt - t * QF4_MOE_TILE_M) : QF4_MOE_TILE_M;
            tk.n_toks = take;
            for (int c = 0; c < take; ++c) {
                tk.tok_idx[c] = cur / top_k;
                tk.tok_w[c]   = d_top_w[cur];
                cur = s_next[cur];
            }
            out_tasks[base + t] = tk;
        }
    }
    __syncthreads();
    if (tid == 0) *out_n_tiles = s_tile_base;
}

void qf4_moe_all_vram_smallM_cuda(
    const Qf4Dims& d,
    float* R,
    const float* x_f32,
    const void* x_q8_1,
    const float* d_hc_gates,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate,
    const uint8_t* base_vram_exp,
    const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    const int32_t* d_top_idx,
    const float* d_top_w,
    int M,
    Qf4MoETileTask* d_tile_tasks,
    int32_t* d_n_tiles,
    float* sub_out,
    float* scratch,
    void* q8_interm_tiles,
    cudaStream_t stream)
{
    if (M <= 0) return;
    qf4_moe_shexp_prefill_batchM_cuda(
        d, x_f32, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
        d_shexp_gate, M, sub_out, scratch, q8_interm_tiles, stream);

    const int total = M * d.top_k;
    int max_tiles = total;
    if (M <= 8 && total <= 128) {
        qf4_build_vram_tiles_smallM_kernel<<<1, 32, 0, stream>>>(
            d_top_idx, d_top_w, M, d.top_k, d.n_experts, d_tile_tasks, d_n_tiles);
    } else {
        const int upper = (total + QF4_MOE_TILE_M - 1) / QF4_MOE_TILE_M + d.n_experts;
        max_tiles = (upper < total) ? upper : total;
        qf4_build_vram_tiles_batchM_kernel<<<1, 256, 0, stream>>>(
            d_top_idx, d_top_w, M, d.top_k, d.n_experts, d_tile_tasks, d_n_tiles);
    }

    qf4_moe_grouped_tiles_cuda(
        d, x_f32, x_q8_1,
        base_vram_exp, expert_blob_bytes,
        (base_vram_exp != nullptr) ? nullptr : d_vram_exp_table,
        d_tile_tasks, max_tiles,
        gate_exp_bytes, up_exp_bytes,
        gate_exp_type, up_exp_type, down_exp_type,
        sub_out, q8_interm_tiles, stream, d_n_tiles, /*small_tile_m=*/(M <= 8));

    qf4_hc_write_batchM_cuda(d, R, sub_out, d_hc_gates, M, stream);
}

void qf4_mtp_eh_proj_cuda(
    const Qf4Dims& d,
    const float* R_trunk,
    const float* pre_fc_norm_emb_f32,
    int32_t embd_type,
    const void* d_staged_embd_row,
    int M,
    const float* pre_fc_norm_hid_f32,
    const void* w_fc_emb, int32_t fc_emb_type,
    const void* w_fc_hid, int32_t fc_hid_type,
    float* R_mtp_out,
    float* scratch,
    void* q8_scratch,
    float eps,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    float* e_norm = scratch;                              // [M, hidden_size]
    float* h_norm = e_norm + (size_t)M * d.hidden_size;   // [M, hc_tot]
    float* e_proj = h_norm + (size_t)M * hc_tot;          // [M, hidden_size]
    float* h_proj = e_proj + (size_t)M * d.hidden_size;   // [M, hc_tot]

    const size_t emb_rb = qf4_ggml_row_bytes(embd_type, d.hidden_size);
    qf4_mtp_enorm_kernel<<<M, 256, 0, stream>>>(
        embd_type, (const uint8_t*)d_staged_embd_row, emb_rb, pre_fc_norm_emb_f32, e_norm, d.hidden_size, eps);

    qf4_hc_stream_rmsnorm_kernel<<<dim3(d.hc_count, M), 256, 0, stream>>>(
        R_trunk, pre_fc_norm_hid_f32, h_norm, d.hidden_size, d.hc_count, eps);

    const bool emb_q8 = (fc_emb_type != QF4_TYPE_BF16 && fc_emb_type != QF4_TYPE_F16 && fc_emb_type != QF4_TYPE_F32);
    if (emb_q8) qf4_quantize_q8_1_cuda(e_norm, q8_scratch, M * d.hidden_size, stream);
    qf4_project_batchM_cuda(fc_emb_type, w_fc_emb, e_norm, q8_scratch, e_proj, M, d.hidden_size, d.hidden_size, stream);

    const bool hid_q8 = (fc_hid_type != QF4_TYPE_BF16 && fc_hid_type != QF4_TYPE_F16 && fc_hid_type != QF4_TYPE_F32);
    if (hid_q8) qf4_quantize_q8_1_cuda(h_norm, q8_scratch, M * d.hc_count * d.hidden_size, stream);
    qf4_project_batchM_cuda(fc_hid_type, w_fc_hid, h_norm, q8_scratch, h_proj, M * d.hc_count, d.hidden_size, d.hidden_size, stream);

    qf4_mtp_add_eh_streams_kernel<<<dim3((d.hidden_size + 255) / 256, M), 256, 0, stream>>>(
        e_proj, h_proj, R_mtp_out, d.hidden_size, d.hc_count, M);
}

__global__ void qf4_mask_logits_kernel(
    float* __restrict__ logits,
    int vocab_size,
    int id0,
    int id1,
    int id2,
    int id3,
    int id4)
{
    if (threadIdx.x == 0) {
        if (id0 >= 0 && id0 < vocab_size) logits[id0] = -1e9f;
        if (id1 >= 0 && id1 < vocab_size) logits[id1] = -1e9f;
        if (id2 >= 0 && id2 < vocab_size) logits[id2] = -1e9f;
        if (id3 >= 0 && id3 < vocab_size) logits[id3] = -1e9f;
        if (id4 >= 0 && id4 < vocab_size) logits[id4] = -1e9f;
    }
}

void qf4_mask_logits_cuda(
    float* logits,
    int vocab_size,
    int id0,
    int id1,
    int id2,
    int id3,
    int id4,
    cudaStream_t stream)
{
    if (logits == nullptr || vocab_size <= 0) return;
    if (id0 < 0 && id1 < 0 && id2 < 0 && id3 < 0 && id4 < 0) return;
    qf4_mask_logits_kernel<<<1, 32, 0, stream>>>(logits, vocab_size, id0, id1, id2, id3, id4);
}

__global__ void __launch_bounds__(256) qf4_masked_argmax_stage1_kernel(
    const float* __restrict__ logits_batch,
    int vocab_size,
    int id0,
    int id1,
    int id2,
    int id3,
    int id4,
    float* __restrict__ block_maxes,
    int32_t* __restrict__ block_idxs,
    int n_blocks_per_row)
{
    __shared__ float s_val[8];
    __shared__ int   s_idx[8];

    const int blk = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = logits_batch + (size_t)m * vocab_size;
    float best_val = -1e38f;
    int   best_idx = 0;

    const int stride = n_blocks_per_row * 256;
    for (int i = blk * 256 + tid; i < vocab_size; i += stride) {
        float v = row[i];
        if (i == id0 || i == id1 || i == id2 || i == id3 || i == id4) v = -1e9f;
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, mask, 32);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, mask, 32);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = (lane < 8) ? s_val[lane] : -1e38f;
        best_idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, mask, 32);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, mask, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            block_maxes[m * n_blocks_per_row + blk] = best_val;
            block_idxs [m * n_blocks_per_row + blk] = best_idx;
        }
    }
}

__global__ void __launch_bounds__(128) qf4_masked_argmax_stage2_kernel(
    const float* __restrict__ block_maxes,
    const int32_t* __restrict__ block_idxs,
    int n_blocks_per_row,
    int32_t* __restrict__ out_ids)
{
    __shared__ float s_val[4];
    __shared__ int   s_idx[4];

    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_val = (tid < n_blocks_per_row) ? block_maxes[m * n_blocks_per_row + tid] : -1e38f;
    int   best_idx = (tid < n_blocks_per_row) ? block_idxs [m * n_blocks_per_row + tid] : 0;

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, mask, 32);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, mask, 32);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = (lane < 4) ? s_val[lane] : -1e38f;
        best_idx = (lane < 4) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 2; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, mask, 32);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, mask, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            out_ids[m] = best_idx;
        }
    }
}

void qf4_masked_argmax_batchM_cuda(
    const float* logits_batch,
    int vocab_size,
    int M,
    int id0,
    int id1,
    int id2,
    int id3,
    int id4,
    float* d_scratch,
    int32_t* d_out_ids,
    cudaStream_t stream)
{
    if (M <= 0 || vocab_size <= 0 || logits_batch == nullptr || d_scratch == nullptr || d_out_ids == nullptr) return;
    static constexpr int N_BLK = 128;
    float*   b_max = d_scratch;
    int32_t* b_idx = (int32_t*)(d_scratch + (size_t)M * N_BLK);
    qf4_masked_argmax_stage1_kernel<<<dim3(N_BLK, M), 256, 0, stream>>>(
        logits_batch, vocab_size, id0, id1, id2, id3, id4, b_max, b_idx, N_BLK);
    qf4_masked_argmax_stage2_kernel<<<M, 128, 0, stream>>>(
        b_max, b_idx, N_BLK, d_out_ids);
}

void qf4_apply_presence_penalty_cuda(
    float* logits,
    const int32_t* d_unique_tokens,
    int n_unique,
    float presence_penalty,
    cudaStream_t stream)
{
    if (n_unique <= 0 || presence_penalty == 0.0f) return;
    qf4_apply_presence_penalty_kernel<<<(n_unique + 255) / 256, 256, 0, stream>>>(
        logits, d_unique_tokens, n_unique, presence_penalty);
}

void qf4_accumulate_imatrix_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const float* swiglu_interm_f32,
    const int32_t* d_top_idx,
    float* d_gate_accum,
    float* d_down_accum,
    uint32_t* d_expert_counts,
    cudaStream_t stream)
{
    const int max_c = (d.hidden_size > d.moe_inter) ? d.hidden_size : d.moe_inter;
    const int max_inter = (d.moe_inter > d.shared_inter) ? d.moe_inter : d.shared_inter;
    const int interm_stride = ((max_inter + 31) / 32) * 32;
    qf4_accumulate_imatrix_kernel<<<dim3((max_c + 255) / 256, d.top_k), 256, 0, stream>>>(
        x_f32, swiglu_interm_f32, interm_stride, d_top_idx,
        d_gate_accum, d_down_accum, d_expert_counts,
        d.hidden_size, d.moe_inter, d.top_k);
}

} // namespace qwen4
} // namespace moecher
