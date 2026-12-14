#pragma once

// ============================================================================
// OpenCL C99 Compute Kernel Suite for Intel UHD Integrated Graphics (Xe-LP)
// ============================================================================
// Workgroup Geometry:
//   local_size  = [16, 4]  (16 K-reduction lanes = 1 Intel SIMD16 subgroup,
//                           4 output rows per workgroup = 64 work-items).
//   global_size = [16 * ceil(n_rows / 4), 4 * ceil(M / 4)]
//
// Each 16-lane row team unpacks each weight block ONCE in EU GRF registers and
// evaluates up to 4 prompt tokens simultaneously (`float4 acc`), reducing across
// the 16 lanes via hardware `intel_sub_group_shuffle_xor` when `cl_intel_subgroups`
// is available (Intel UHD / Iris Xe / Arc) or zero-bank-conflict `__local` memory
// on generic OpenCL 1.2+ drivers.
//
// Supported Formats:
//   - Dense:     F32 (0), F16 (1), BF16 (30)
//   - Quantized: Q4_0 (2), Q8_0 (8), Q4_K (12), Q6_K (14), IQ2_XS (17), IQ3_XXS (18)
// ============================================================================

namespace moecher {
namespace x86_igpu {

static const char* const kX86IgpuOpenClSourceChunks[] = {
R"CLC(
#ifdef MOECHER_INTEL_SUBGROUPS
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define IGPU_SUBGROUP_ATTR __attribute__((intel_reqd_sub_group_size(16)))
#else
#define IGPU_SUBGROUP_ATTR
#endif

#ifdef MOECHER_CL_DP4A
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

inline float cl_fp16_to_fp32(ushort h) {
    uint sign = (uint)(h & 0x8000u) << 16;
    uint exp  = (uint)(h >> 10) & 0x1Fu;
    uint mant = (uint)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return as_float(sign);
        float f = (float)mant * (1.0f / 16777216.0f);
        return (sign != 0u) ? -f : f;
    }
    if (exp == 31u) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    return as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float cl_bf16_to_fp32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline ushort rd_u16(__global const uchar* p) {
    return (ushort)p[0] | ((ushort)p[1] << 8);
}

inline uint rd_u32(__global const uchar* p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

// Signed int8x4 * signed int8x4 -> int32 dot product (uses hardware Xe-LP dp4a when enabled)
inline int dot4_s8_s8(uint w_pack, uint x_pack) {
#ifdef MOECHER_CL_DP4A
    return dot_acc_sat_4x8packed_ss_int(w_pack, x_pack, 0);
#else
    int s0 = (int)(char)(w_pack & 0xFFu)         * (int)(char)(x_pack & 0xFFu);
    int s1 = (int)(char)((w_pack >> 8) & 0xFFu)  * (int)(char)((x_pack >> 8) & 0xFFu);
    int s2 = (int)(char)((w_pack >> 16) & 0xFFu) * (int)(char)((x_pack >> 16) & 0xFFu);
    int s3 = (int)(char)(w_pack >> 24)           * (int)(char)(x_pack >> 24);
    return s0 + s1 + s2 + s3;
#endif
}

// Unsigned uint8x4 * signed int8x4 -> int32 dot product
inline int dot4_u8_s8(uint w_pack, uint x_pack) {
#ifdef MOECHER_CL_DP4A
    return dot_acc_sat_4x8packed_us_int(w_pack, x_pack, 0);
#else
    int s0 = (int)(w_pack & 0xFFu)         * (int)(char)(x_pack & 0xFFu);
    int s1 = (int)((w_pack >> 8) & 0xFFu)  * (int)(char)((x_pack >> 8) & 0xFFu);
    int s2 = (int)((w_pack >> 16) & 0xFFu) * (int)(char)((x_pack >> 16) & 0xFFu);
    int s3 = (int)(w_pack >> 24)           * (int)(char)(x_pack >> 24);
    return s0 + s1 + s2 + s3;
#endif
}

#ifdef MOECHER_INTEL_SUBGROUPS
inline float4 igpu_sg_xor_f4(float4 v, uint mask) {
    return (float4)(
        intel_sub_group_shuffle_xor(v.s0, mask),
        intel_sub_group_shuffle_xor(v.s1, mask),
        intel_sub_group_shuffle_xor(v.s2, mask),
        intel_sub_group_shuffle_xor(v.s3, mask));
}
#endif

inline float4 reduce16_f4(float4 val, int lane, int row_local, __local float4 lbuf[4][16]) {
#ifdef MOECHER_INTEL_SUBGROUPS
    (void)lane; (void)row_local; (void)lbuf;
    val += igpu_sg_xor_f4(val, 8u);
    val += igpu_sg_xor_f4(val, 4u);
    val += igpu_sg_xor_f4(val, 2u);
    val += igpu_sg_xor_f4(val, 1u);
    return val;
#else
    lbuf[row_local][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) lbuf[row_local][lane] += lbuf[row_local][lane + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) lbuf[row_local][lane] += lbuf[row_local][lane + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) lbuf[row_local][lane] += lbuf[row_local][lane + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 res = (float4)(0.0f);
    if (lane == 0) res = lbuf[row_local][0] + lbuf[row_local][1];
    barrier(CLK_LOCAL_MEM_FENCE);
    return res;
#endif
}

inline void store_tile_f4(
    __global float* Y,
    int n_rows,
    int M,
    int row_idx,
    int m_base,
    int lane,
    float4 sum4)
{
    if (lane == 0 && row_idx < n_rows) {
        if (m_base + 0 < M) Y[(ulong)(m_base + 0) * (ulong)n_rows + (ulong)row_idx] = sum4.s0;
        if (m_base + 1 < M) Y[(ulong)(m_base + 1) * (ulong)n_rows + (ulong)row_idx] = sum4.s1;
        if (m_base + 2 < M) Y[(ulong)(m_base + 2) * (ulong)n_rows + (ulong)row_idx] = sum4.s2;
        if (m_base + 3 < M) Y[(ulong)(m_base + 3) * (ulong)n_rows + (ulong)row_idx] = sum4.s3;
    }
}

// ----------------------------------------------------------------------------
// 1. Dense F32 (ggml_type = 0): W [n_rows, K] FP32 x X [M, K] FP32
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_f32(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const float* X,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const float* wr = (__global const float*)(W_raw + w_byte_offset + (ulong)row_idx * row_bytes);
        const int m1 = (m_base + 1 < M) ? (m_base + 1) : m_base;
        const int m2 = (m_base + 2 < M) ? (m_base + 2) : m_base;
        const int m3 = (m_base + 3 < M) ? (m_base + 3) : m_base;
        __global const float* x0 = X + (ulong)m_base * (ulong)K;
        __global const float* x1 = X + (ulong)m1     * (ulong)K;
        __global const float* x2 = X + (ulong)m2     * (ulong)K;
        __global const float* x3 = X + (ulong)m3     * (ulong)K;

        int c = lane * 4;
        for (; c + 3 < K; c += 64) {
            float4 wv = vload4(0, wr + c);
            acc.s0 += dot(wv, vload4(0, x0 + c));
            if (m_base + 1 < M) acc.s1 += dot(wv, vload4(0, x1 + c));
            if (m_base + 2 < M) acc.s2 += dot(wv, vload4(0, x2 + c));
            if (m_base + 3 < M) acc.s3 += dot(wv, vload4(0, x3 + c));
        }
        for (int r = (K & ~3) + lane; r < K; r += 16) {
            float wv = wr[r];
            acc.s0 += wv * x0[r];
            if (m_base + 1 < M) acc.s1 += wv * x1[r];
            if (m_base + 2 < M) acc.s2 += wv * x2[r];
            if (m_base + 3 < M) acc.s3 += wv * x3[r];
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}

// ----------------------------------------------------------------------------
// 2. Dense BF16 (ggml_type = 30): W [n_rows, K] BF16 x X [M, K] FP32
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_bf16(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const float* X,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const ushort* wr = (__global const ushort*)(W_raw + w_byte_offset + (ulong)row_idx * row_bytes);
        const int m1 = (m_base + 1 < M) ? (m_base + 1) : m_base;
        const int m2 = (m_base + 2 < M) ? (m_base + 2) : m_base;
        const int m3 = (m_base + 3 < M) ? (m_base + 3) : m_base;
        __global const float* x0 = X + (ulong)m_base * (ulong)K;
        __global const float* x1 = X + (ulong)m1     * (ulong)K;
        __global const float* x2 = X + (ulong)m2     * (ulong)K;
        __global const float* x3 = X + (ulong)m3     * (ulong)K;

        int c = lane * 4;
        for (; c + 3 < K; c += 64) {
            ushort4 wb = vload4(0, wr + c);
            float4 wv = (float4)(
                cl_bf16_to_fp32(wb.s0),
                cl_bf16_to_fp32(wb.s1),
                cl_bf16_to_fp32(wb.s2),
                cl_bf16_to_fp32(wb.s3));
            acc.s0 += dot(wv, vload4(0, x0 + c));
            if (m_base + 1 < M) acc.s1 += dot(wv, vload4(0, x1 + c));
            if (m_base + 2 < M) acc.s2 += dot(wv, vload4(0, x2 + c));
            if (m_base + 3 < M) acc.s3 += dot(wv, vload4(0, x3 + c));
        }
        for (int r = (K & ~3) + lane; r < K; r += 16) {
            float wv = cl_bf16_to_fp32(wr[r]);
            acc.s0 += wv * x0[r];
            if (m_base + 1 < M) acc.s1 += wv * x1[r];
            if (m_base + 2 < M) acc.s2 += wv * x2[r];
            if (m_base + 3 < M) acc.s3 += wv * x3[r];
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}
)CLC",
R"CLC(
// ----------------------------------------------------------------------------
// 3. Dense F16 (ggml_type = 1): W [n_rows, K] FP16 x X [M, K] FP32
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_f16(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const float* X,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const ushort* wr = (__global const ushort*)(W_raw + w_byte_offset + (ulong)row_idx * row_bytes);
        const int m1 = (m_base + 1 < M) ? (m_base + 1) : m_base;
        const int m2 = (m_base + 2 < M) ? (m_base + 2) : m_base;
        const int m3 = (m_base + 3 < M) ? (m_base + 3) : m_base;
        __global const float* x0 = X + (ulong)m_base * (ulong)K;
        __global const float* x1 = X + (ulong)m1     * (ulong)K;
        __global const float* x2 = X + (ulong)m2     * (ulong)K;
        __global const float* x3 = X + (ulong)m3     * (ulong)K;

        int c = lane * 4;
        for (; c + 3 < K; c += 64) {
            ushort4 wh = vload4(0, wr + c);
            float4 wv = (float4)(
                cl_fp16_to_fp32(wh.s0),
                cl_fp16_to_fp32(wh.s1),
                cl_fp16_to_fp32(wh.s2),
                cl_fp16_to_fp32(wh.s3));
            acc.s0 += dot(wv, vload4(0, x0 + c));
            if (m_base + 1 < M) acc.s1 += dot(wv, vload4(0, x1 + c));
            if (m_base + 2 < M) acc.s2 += dot(wv, vload4(0, x2 + c));
            if (m_base + 3 < M) acc.s3 += dot(wv, vload4(0, x3 + c));
        }
        for (int r = (K & ~3) + lane; r < K; r += 16) {
            float wv = cl_fp16_to_fp32(wr[r]);
            acc.s0 += wv * x0[r];
            if (m_base + 1 < M) acc.s1 += wv * x1[r];
            if (m_base + 2 < M) acc.s2 += wv * x2[r];
            if (m_base + 3 < M) acc.s3 += wv * x3[r];
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}

// ----------------------------------------------------------------------------
// 4. Q8_0 (ggml_type = 8): 34 B/block (2B fp16 d + 32x int8) x Q8_1 (9x uint32 = 36 B/block)
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_q8_0(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b = lane; b < nb32; b += 16) {
            __global const uchar* blk = wr + (ulong)b * 34ul;
            const float dw = cl_fp16_to_fp32(rd_u16(blk));
            uint w_u32[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                w_u32[u] = rd_u32(blk + 2 + u * 4);
            }
            const ulong xo = (ulong)b * 9ul;

            int s0 = 0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) s0 += dot4_s8_s8(w_u32[u], x0[xo + 1 + u]);
            acc.s0 += (dw * cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu))) * (float)s0;

            if (has1) {
                int s1 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s1 += dot4_s8_s8(w_u32[u], x1[xo + 1 + u]);
                acc.s1 += (dw * cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu))) * (float)s1;
            }
            if (has2) {
                int s2 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s2 += dot4_s8_s8(w_u32[u], x2[xo + 1 + u]);
                acc.s2 += (dw * cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu))) * (float)s2;
            }
            if (has3) {
                int s3 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s3 += dot4_s8_s8(w_u32[u], x3[xo + 1 + u]);
                acc.s3 += (dw * cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu))) * (float)s3;
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}

// ----------------------------------------------------------------------------
// 5. Q4_0 (ggml_type = 2): 18 B/block (2B fp16 d + 16B nibbles) x Q8_1
//    Note: q_signed = nib - 8 => dot(nib - 8, q8) = dot(nib, q8) * dw*d8 - 8 * dw * s8
//    (or exact packed signed bytes `(nib - 8)` via dot4_s8_s8 for 0-drift parity!)
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_q4_0(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b = lane; b < nb32; b += 16) {
            __global const uchar* blk = wr + (ulong)b * 18ul;
            const float dw = cl_fp16_to_fp32(rd_u16(blk));
            uint w_u32[8];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint raw4 = rd_u32(blk + 2 + u * 4);
                // Low nibbles -> weights 0..15, high nibbles -> weights 16..31, each minus 8 in signed int8
                uint lo = (raw4 & 0x0F0F0F0Fu);
                uint hi = ((raw4 >> 4) & 0x0F0F0F0Fu);
                // Pack (nibble - 8) safely byte-wise without borrow bleed across bytes: ((b ^ 0x08) - ...) -> exact byte pack
                uchar b0 = (uchar)((int)(lo & 0xFFu) - 8);
                uchar b1 = (uchar)((int)((lo >> 8) & 0xFFu) - 8);
                uchar b2 = (uchar)((int)((lo >> 16) & 0xFFu) - 8);
                uchar b3 = (uchar)((int)(lo >> 24) - 8);
                w_u32[u] = (uint)b0 | ((uint)b1 << 8) | ((uint)b2 << 16) | ((uint)b3 << 24);

                uchar h0 = (uchar)((int)(hi & 0xFFu) - 8);
                uchar h1 = (uchar)((int)((hi >> 8) & 0xFFu) - 8);
                uchar h2 = (uchar)((int)((hi >> 16) & 0xFFu) - 8);
                uchar h3 = (uchar)((int)(hi >> 24) - 8);
                w_u32[u + 4] = (uint)h0 | ((uint)h1 << 8) | ((uint)h2 << 16) | ((uint)h3 << 24);
            }
            const ulong xo = (ulong)b * 9ul;

            int s0 = 0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) s0 += dot4_s8_s8(w_u32[u], x0[xo + 1 + u]);
            acc.s0 += (dw * cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu))) * (float)s0;

            if (has1) {
                int s1 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s1 += dot4_s8_s8(w_u32[u], x1[xo + 1 + u]);
                acc.s1 += (dw * cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu))) * (float)s1;
            }
            if (has2) {
                int s2 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s2 += dot4_s8_s8(w_u32[u], x2[xo + 1 + u]);
                acc.s2 += (dw * cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu))) * (float)s2;
            }
            if (has3) {
                int s3 = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s3 += dot4_s8_s8(w_u32[u], x3[xo + 1 + u]);
                acc.s3 += (dw * cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu))) * (float)s3;
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}
)CLC",
R"CLC(
// ----------------------------------------------------------------------------
// 6. Q4_K (ggml_type = 12): 144 B per 256 weights (8 sub-blocks of 32 weights)
//    Bytes 0..1: fp16 d, Bytes 2..3: fp16 dmin, Bytes 4..15: scales[12], Bytes 16..143: qs[128]
// ----------------------------------------------------------------------------
inline void unpack_q4k_scale_min(__global const uchar* sc12, int sub_idx, int* out_sc, int* out_mn) {
    if (sub_idx < 4) {
        *out_sc = (int)(sc12[sub_idx] & 0x3Fu);
        *out_mn = (int)(sc12[sub_idx + 4] & 0x3Fu);
    } else {
        *out_sc = (int)((sc12[sub_idx + 4] & 0x0Fu) | ((sc12[sub_idx - 4] >> 6) << 4));
        *out_mn = (int)((sc12[sub_idx + 4] >> 4)    | ((sc12[sub_idx]     >> 6) << 4));
    }
}

IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_q4_k(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b32 = lane; b32 < nb32; b32 += 16) {
            const int kbx     = b32 >> 3;
            const int sub_idx = b32 & 7;
            const int j       = sub_idx >> 1;
            const int is_hi   = sub_idx & 1;

            __global const uchar* blk = wr + (ulong)kbx * 144ul;
            const float d4 = cl_fp16_to_fp32(rd_u16(blk + 0));
            const float m4 = cl_fp16_to_fp32(rd_u16(blk + 2));
            int sc = 0, mn = 0;
            unpack_q4k_scale_min(blk + 4, sub_idx, &sc, &mn);

            __global const uchar* qs = blk + 16 + j * 32;
            uint w_u32[8];
            const uint shift = (uint)(is_hi * 4);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                w_u32[u] = (rd_u32(qs + u * 4) >> shift) & 0x0F0F0F0Fu;
            }

            const float eff_d = d4 * (float)sc;
            const float eff_m = m4 * (float)mn;
            const ulong xo = (ulong)b32 * 9ul;

            {
                float d8 = cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu));
                int dp = 0, sq = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint xw = x0[xo + 1 + u];
                    dp += dot4_u8_s8(w_u32[u], xw);
                    sq += dot4_u8_s8(0x01010101u, xw);
                }
                acc.s0 += d8 * (eff_d * (float)dp - eff_m * (float)sq);
            }
            if (has1) {
                float d8 = cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu));
                int dp = 0, sq = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint xw = x1[xo + 1 + u];
                    dp += dot4_u8_s8(w_u32[u], xw);
                    sq += dot4_u8_s8(0x01010101u, xw);
                }
                acc.s1 += d8 * (eff_d * (float)dp - eff_m * (float)sq);
            }
            if (has2) {
                float d8 = cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu));
                int dp = 0, sq = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint xw = x2[xo + 1 + u];
                    dp += dot4_u8_s8(w_u32[u], xw);
                    sq += dot4_u8_s8(0x01010101u, xw);
                }
                acc.s2 += d8 * (eff_d * (float)dp - eff_m * (float)sq);
            }
            if (has3) {
                float d8 = cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu));
                int dp = 0, sq = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    uint xw = x3[xo + 1 + u];
                    dp += dot4_u8_s8(w_u32[u], xw);
                    sq += dot4_u8_s8(0x01010101u, xw);
                }
                acc.s3 += d8 * (eff_d * (float)dp - eff_m * (float)sq);
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}

// ----------------------------------------------------------------------------
// 7. Q6_K (ggml_type = 14): 210 B per 256 weights
//    Bytes 0..127: ql[128], Bytes 128..191: qh[64], Bytes 192..207: int8 scales[16], Bytes 208..209: fp16 d
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_q6_k(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b32 = lane; b32 < nb32; b32 += 16) {
            const int kbx      = b32 >> 3;
            const int sub_idx  = b32 & 7;
            const int half_idx = sub_idx >> 2;
            const int b        = sub_idx & 3;

            __global const uchar* blk = wr + (ulong)kbx * 210ul;
            const float d6 = cl_fp16_to_fp32(rd_u16(blk + 208));
            __global const uchar* ql = blk + 64 * half_idx + (b & 1) * 32;
            __global const uchar* qh = blk + 128 + 32 * half_idx;
            const int sc0 = (int)(char)blk[192 + 8 * half_idx + 2 * b + 0];
            const int sc1 = (int)(char)blk[192 + 8 * half_idx + 2 * b + 1];
            const int ql_shift = (b >= 2) ? 4 : 0;
            const int qh_shift = 2 * b;

            uint w_u32[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint packed = 0u;
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    int l = u * 4 + z;
                    int lo4 = ((int)ql[l] >> ql_shift) & 0x0F;
                    int hi2 = ((int)qh[l] >> qh_shift) & 0x03;
                    int qv  = (lo4 | (hi2 << 4)) - 32;
                    packed |= ((uint)(uchar)qv) << (z * 8);
                }
                w_u32[u] = packed;
            }

            const ulong xo = (ulong)b32 * 9ul;
            {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x0[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x0[xo + 5 + u]);
                acc.s0 += (d6 * cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu))) * (float)(dp0 * sc0 + dp1 * sc1);
            }
            if (has1) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x1[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x1[xo + 5 + u]);
                acc.s1 += (d6 * cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu))) * (float)(dp0 * sc0 + dp1 * sc1);
            }
            if (has2) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x2[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x2[xo + 5 + u]);
                acc.s2 += (d6 * cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu))) * (float)(dp0 * sc0 + dp1 * sc1);
            }
            if (has3) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x3[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x3[xo + 5 + u]);
                acc.s3 += (d6 * cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu))) * (float)(dp0 * sc0 + dp1 * sc1);
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}
)CLC",
R"CLC(
// ----------------------------------------------------------------------------
// 8. IQ2_XS (ggml_type = 17): 74 B per 256 weights (2B fp16 d + 64B qs + 8B scales)
//    Uses constant lookup tables: iq2xs_grid (512 x ulong) + ksigns64 (128 x ulong)
// ----------------------------------------------------------------------------
inline uint apply_iq_signs_4B(uint grid4, uint sign_mask4) {
    int g0 = (int)(grid4 & 0xFFu);        if (sign_mask4 & 0x00000080u) g0 = -g0;
    int g1 = (int)((grid4 >> 8) & 0xFFu); if (sign_mask4 & 0x00008000u) g1 = -g1;
    int g2 = (int)((grid4 >> 16)& 0xFFu); if (sign_mask4 & 0x00800000u) g2 = -g2;
    int g3 = (int)(grid4 >> 24);          if (sign_mask4 & 0x80000000u) g3 = -g3;
    return (uint)(uchar)g0 | ((uint)(uchar)g1 << 8) | ((uint)(uchar)g2 << 16) | ((uint)(uchar)g3 << 24);
}

IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_iq2_xs(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M,
    __global const ulong* iq2xs_grid,
    __global const ulong* ksigns64)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b32 = lane; b32 < nb32; b32 += 16) {
            const int kbx = b32 >> 3;
            const int b   = b32 & 7;
            __global const uchar* blk = wr + (ulong)kbx * 74ul;
            const float d2 = cl_fp16_to_fp32(rd_u16(blk));
            const uchar sc_byte = blk[66 + b];
            const float sc0 = 0.25f * ((float)(sc_byte & 0x0Fu) + 0.5f);
            const float sc1 = 0.25f * ((float)(sc_byte >> 4)    + 0.5f);

            uint w_u32[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                ushort q2 = rd_u16(blk + 2 + (4 * b + l) * 2);
                ulong gv  = iq2xs_grid[q2 & 0x1FFu];
                ulong sv  = ksigns64[q2 >> 9];
                w_u32[2 * l + 0] = apply_iq_signs_4B((uint)(gv & 0xFFFFFFFFul), (uint)(sv & 0xFFFFFFFFul));
                w_u32[2 * l + 1] = apply_iq_signs_4B((uint)(gv >> 32),          (uint)(sv >> 32));
            }

            const ulong xo = (ulong)b32 * 9ul;
            {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x0[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x0[xo + 5 + u]);
                acc.s0 += (d2 * cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu))) * ((float)dp0 * sc0 + (float)dp1 * sc1);
            }
            if (has1) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x1[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x1[xo + 5 + u]);
                acc.s1 += (d2 * cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu))) * ((float)dp0 * sc0 + (float)dp1 * sc1);
            }
            if (has2) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x2[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x2[xo + 5 + u]);
                acc.s2 += (d2 * cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu))) * ((float)dp0 * sc0 + (float)dp1 * sc1);
            }
            if (has3) {
                int dp0 = 0, dp1 = 0;
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp0 += dot4_s8_s8(w_u32[u],     x3[xo + 1 + u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dp1 += dot4_s8_s8(w_u32[u + 4], x3[xo + 5 + u]);
                acc.s3 += (d2 * cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu))) * ((float)dp0 * sc0 + (float)dp1 * sc1);
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}

// ----------------------------------------------------------------------------
// 9. IQ3_XXS (ggml_type = 18): 98 B per 256 weights (2B fp16 d + 64B grid idx + 32B aux32)
//    Uses constant lookup tables: iq3xxs_grid (256 x uint) + ksigns64 (128 x ulong)
// ----------------------------------------------------------------------------
IGPU_SUBGROUP_ATTR
__kernel void igpu_gemm_iq3_xxs(
    __global const uchar* W_raw,
    ulong w_byte_offset,
    ulong row_bytes,
    __global const uint* X_q8_u32,
    __global float* Y,
    int n_rows,
    int K,
    int M,
    __global const uint* iq3xxs_grid,
    __global const ulong* ksigns64)
{
    const int lane      = (int)get_local_id(0);
    const int row_local = (int)get_local_id(1);
    const int row_idx   = (int)get_group_id(0) * 4 + row_local;
    const int m_base    = (int)get_group_id(1) * 4;
    const int nb32      = K >> 5;
    __local float4 lbuf[4][16];

    float4 acc = (float4)(0.0f);
    if (row_idx < n_rows) {
        __global const uchar* wr = W_raw + w_byte_offset + (ulong)row_idx * row_bytes;
        const ulong x_stride = (ulong)nb32 * 9ul;
        const bool has1 = (m_base + 1 < M);
        const bool has2 = (m_base + 2 < M);
        const bool has3 = (m_base + 3 < M);
        __global const uint* x0 = X_q8_u32 + (ulong)m_base * x_stride;
        __global const uint* x1 = has1 ? (x0 + x_stride) : x0;
        __global const uint* x2 = has2 ? (x0 + 2ul * x_stride) : x0;
        __global const uint* x3 = has3 ? (x0 + 3ul * x_stride) : x0;

        for (int b32 = lane; b32 < nb32; b32 += 16) {
            const int kbx = b32 >> 3;
            const int b   = b32 & 7;
            __global const uchar* blk = wr + (ulong)kbx * 98ul;
            const float d3 = cl_fp16_to_fp32(rd_u16(blk));
            __global const uchar* q3 = blk + 2 + 8 * b;
            const uint aux32 = rd_u32(blk + 66 + 4 * b);
            const float ls = 0.5f * ((float)(aux32 >> 28) + 0.5f);

            uint w_u32[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                ulong sv = ksigns64[(aux32 >> (7 * l)) & 0x7Fu];
                w_u32[2 * l + 0] = apply_iq_signs_4B(iq3xxs_grid[q3[2 * l + 0]], (uint)(sv & 0xFFFFFFFFul));
                w_u32[2 * l + 1] = apply_iq_signs_4B(iq3xxs_grid[q3[2 * l + 1]], (uint)(sv >> 32));
            }

            const float eff_d = d3 * ls;
            const ulong xo = (ulong)b32 * 9ul;
            {
                int dp = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) dp += dot4_s8_s8(w_u32[u], x0[xo + 1 + u]);
                acc.s0 += (eff_d * cl_fp16_to_fp32((ushort)(x0[xo] & 0xFFFFu))) * (float)dp;
            }
            if (has1) {
                int dp = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) dp += dot4_s8_s8(w_u32[u], x1[xo + 1 + u]);
                acc.s1 += (eff_d * cl_fp16_to_fp32((ushort)(x1[xo] & 0xFFFFu))) * (float)dp;
            }
            if (has2) {
                int dp = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) dp += dot4_s8_s8(w_u32[u], x2[xo + 1 + u]);
                acc.s2 += (eff_d * cl_fp16_to_fp32((ushort)(x2[xo] & 0xFFFFu))) * (float)dp;
            }
            if (has3) {
                int dp = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) dp += dot4_s8_s8(w_u32[u], x3[xo + 1 + u]);
                acc.s3 += (eff_d * cl_fp16_to_fp32((ushort)(x3[xo] & 0xFFFFu))) * (float)dp;
            }
        }
    }
    float4 tot = reduce16_f4(acc, lane, row_local, lbuf);
    store_tile_f4(Y, n_rows, M, row_idx, m_base, lane, tot);
}
)CLC"
};

static constexpr unsigned int kX86IgpuOpenClSourceChunkCount =
    (unsigned int)(sizeof(kX86IgpuOpenClSourceChunks) / sizeof(kX86IgpuOpenClSourceChunks[0]));

} // namespace x86_igpu
} // namespace moecher
