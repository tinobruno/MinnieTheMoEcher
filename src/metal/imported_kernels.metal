// ════════════════════════════════════════════════════════════════════════════════
//  imported_kernels.metal — Native Apple Silicon Metal Compute Shaders for:
//    - Nemotron-3.5 / Bolt (NVFP4, FP8 Scalar, Q8_0, IQ2_XXS, Squared ReLU, Binned MoE, Mamba-2 SSM)
//    - DeepSeek-V4.1-Flash (MXFP4/E8M0, Grouped FP8/INT4, Hyper-Connections Sinkhorn, Engram,
//      KV Compressor, Top-K Bit-Space Indexer, Online-Softmax Dual-Cache MLA, Mixed Hot/Cold MoE)
//    - General cuBLAS BF16/FP32 Matrix Multiplication on Metal Streams
// ════════════════════════════════════════════════════════════════════════════════

constant uchar imp_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

constant float imp_fp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float imp_bf16_to_fp32(ushort b) {
    return as_type<float>((uint)b << 16);
}

inline ushort imp_fp32_to_bf16(float f) {
    if (isnan(f)) return 0x7FC0u;
    uint u = as_type<uint>(f);
    uint rounding = 0x00007FFFu + ((u >> 16) & 1u);
    return (ushort)((u + rounding) >> 16);
}

inline float imp_fp16_bits_to_fp32(ushort h) {
    return (float)as_type<half>(h);
}

inline float imp_e8m0_to_fp32(uchar bits) {
    return as_type<float>((uint)bits << 23);
}

inline float imp_fp8_e4m3_to_fp32(uchar val) {
    uint exp_mant = (uint)(val & 0x7Fu);
    if (exp_mant == 0u) return 0.0f;
    if (exp_mant < 8u) {
        float f = (float)exp_mant * (1.0f / 512.0f);
        return (val & 0x80u) ? -f : f;
    }
    uint sign = (uint)(val & 0x80u) << 24;
    uint body = (exp_mant << 20) + 0x3C000000u;
    return as_type<float>(sign | body);
}

inline uchar imp_fp32_to_fp8_e4m3(float val) {
    uint u = as_type<uint>(val);
    uint sign = (u >> 24) & 0x80u;
    u &= 0x7FFFFFFFu;
    if (u == 0u) return (uchar)sign;
    u += (1u << 19);
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 7;
    uint mant = (u >> 20) & 0x7u;
    if (exp >= 15) {
        return (uchar)(sign | 0x7Eu);
    } else if (exp <= 0) {
        if (exp < -3) return (uchar)sign;
        mant = ((u & 0x007FFFFFu) | 0x00800000u) >> (21 - exp);
        return (uchar)(sign | mant);
    }
    return (uchar)(sign | ((uint)exp << 3) | mant);
}

inline float2 imp_fp4_byte_to_fp32x2(uchar b) {
    return float2(imp_fp4_e2m1_lut[b & 0x0Fu], imp_fp4_e2m1_lut[(b >> 4) & 0x0Fu]);
}

inline uchar imp_fp32_to_fp4_e2m1_nibble(float x) {
    uint sign = (as_type<uint>(x) >> 28) & 0x8u;
    float ax = fabs(x);
    uint mag = 0u;
    if (ax <= 0.25f)      mag = 0u;
    else if (ax <  0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax <  1.75f) mag = 3u;
    else if (ax <= 2.50f) mag = 4u;
    else if (ax <  3.50f) mag = 5u;
    else if (ax <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return (uchar)(sign | mag);
}

inline void imp_atomic_add_bf16(device atomic_uint* base_u32, ulong elem_idx, float delta) {
    if (delta == 0.0f) return;
    ulong word_idx = elem_idx >> 1;
    bool is_hi = (elem_idx & 1ul) != 0ul;
    uint expected = atomic_load_explicit(&base_u32[word_idx], memory_order_relaxed);
    while (true) {
        ushort cur_bf = is_hi ? (ushort)(expected >> 16) : (ushort)(expected & 0xFFFFu);
        ushort new_bf = imp_fp32_to_bf16(imp_bf16_to_fp32(cur_bf) + delta);
        uint desired = is_hi
            ? ((expected & 0x0000FFFFu) | ((uint)new_bf << 16))
            : ((expected & 0xFFFF0000u) | (uint)new_bf);
        if (atomic_compare_exchange_weak_explicit(
                &base_u32[word_idx], &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline void imp_atomic_add_bf16_pair(device atomic_uint* base_u32, ulong first_elem_idx, float d0, float d1) {
    if ((first_elem_idx & 1ul) == 0ul) {
        if (d0 == 0.0f && d1 == 0.0f) return;
        ulong word_idx = first_elem_idx >> 1;
        uint expected = atomic_load_explicit(&base_u32[word_idx], memory_order_relaxed);
        while (true) {
            ushort b0 = imp_fp32_to_bf16(imp_bf16_to_fp32((ushort)(expected & 0xFFFFu)) + d0);
            ushort b1 = imp_fp32_to_bf16(imp_bf16_to_fp32((ushort)(expected >> 16)) + d1);
            uint desired = (uint)b0 | ((uint)b1 << 16);
            if (atomic_compare_exchange_weak_explicit(
                    &base_u32[word_idx], &expected, desired,
                    memory_order_relaxed, memory_order_relaxed)) {
                break;
            }
        }
    } else {
        imp_atomic_add_bf16(base_u32, first_elem_idx, d0);
        imp_atomic_add_bf16(base_u32, first_elem_idx + 1ul, d1);
    }
}

inline ushort imp_read_u16_unaligned(device const uchar* p) {
    return (ushort)p[0] | ((ushort)p[1] << 8);
}

inline uint imp_read_u32_unaligned(device const uchar* p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

struct ImpGpuPtr {
    device const uchar* p;
};

struct ImpMoEWorkTile {
    int eid;
    int count;
    int tk_idx[8];
};

// ════════════════════════════════════════════════════════════════════════════════
//  0. Stream-Ordered General cuBLAS GEMM Kernel (Col-Major, BF16/F32)
// ════════════════════════════════════════════════════════════════════════════════

struct ImpCublasGemmParams {
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    int transa; // 0 = N, 1 = T
    int transb; // 0 = N, 1 = T
    int a_type; // 0 = F32, 14 = BF16
    int b_type; // 0 = F32, 14 = BF16
    int c_type; // 0 = F32, 14 = BF16
    float alpha;
    float beta;
};

// Each 32-lane SIMD group computes 1 output element C(row, col) = alpha * dot(A_row, B_col) + beta * C(row, col)
// Threadgroup: 256 threads = 8 warps -> 8 rows per threadgroup along m, grid.y along n.
// For large n & m, coalesced 32-lane reduction over k handles arbitrary lda/ldb/ldc & transposes cleanly on stream.
kernel void imp_cublas_gemm_kernel(
    device const uchar* A           [[buffer(0)]],
    device const uchar* B           [[buffer(1)]],
    device uchar*       C           [[buffer(2)]],
    constant ImpCublasGemmParams& p [[buffer(3)]],
    uint2 tgpig                     [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int col = (int)tgpig.y;
    if (row >= p.m || col >= p.n) return;

    device const float*  Af = (device const float*)A;
    device const ushort* Ab = (device const ushort*)A;
    device const float*  Bf = (device const float*)B;
    device const ushort* Bb = (device const ushort*)B;

    float acc = 0.0f;
    if (p.transa == 1 && p.transb == 0 && p.a_type == 14 && p.b_type == 14) {
        // Fast path for standard cuBLAS call: C(N, M) = B^T(N, K) * A(K, M) where lda=K, ldb=K
        device const ushort* a_col = Ab + (ulong)row * (ulong)p.lda;
        device const ushort* b_col = Bb + (ulong)col * (ulong)p.ldb;
        int k4 = p.k >> 2;
        for (int idx = (int)lane; idx < k4; idx += 32) {
            int base = idx << 2;
            float a0 = imp_bf16_to_fp32(a_col[base + 0]);
            float a1 = imp_bf16_to_fp32(a_col[base + 1]);
            float a2 = imp_bf16_to_fp32(a_col[base + 2]);
            float a3 = imp_bf16_to_fp32(a_col[base + 3]);
            float b0 = imp_bf16_to_fp32(b_col[base + 0]);
            float b1 = imp_bf16_to_fp32(b_col[base + 1]);
            float b2 = imp_bf16_to_fp32(b_col[base + 2]);
            float b3 = imp_bf16_to_fp32(b_col[base + 3]);
            acc += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
        }
        for (int idx = (k4 << 2) + (int)lane; idx < p.k; idx += 32) {
            acc += imp_bf16_to_fp32(a_col[idx]) * imp_bf16_to_fp32(b_col[idx]);
        }
    } else {
        for (int idx = (int)lane; idx < p.k; idx += 32) {
            ulong a_idx = (p.transa == 0) ? ((ulong)idx * (ulong)p.lda + (ulong)row)
                                          : ((ulong)row * (ulong)p.lda + (ulong)idx);
            ulong b_idx = (p.transb == 0) ? ((ulong)col * (ulong)p.ldb + (ulong)idx)
                                          : ((ulong)idx * (ulong)p.ldb + (ulong)col);
            float va = (p.a_type == 0) ? Af[a_idx] : imp_bf16_to_fp32(Ab[a_idx]);
            float vb = (p.b_type == 0) ? Bf[b_idx] : imp_bf16_to_fp32(Bb[b_idx]);
            acc += va * vb;
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        ulong c_idx = (ulong)col * (ulong)p.ldc + (ulong)row;
        float res = p.alpha * acc;
        if (p.c_type == 0) {
            device float* Cf = (device float*)C;
            if (p.beta != 0.0f) res += p.beta * Cf[c_idx];
            Cf[c_idx] = res;
        } else {
            device ushort* Cb = (device ushort*)C;
            if (p.beta != 0.0f) res += p.beta * imp_bf16_to_fp32(Cb[c_idx]);
            Cb[c_idx] = imp_fp32_to_bf16(res);
        }
    }
}

// Apple M6 Hardware MetalPerformancePrimitives (matmul2d) Col-Major BF16 cuBLAS GEMM (all 4 transpose modes!)
template <bool TRANS_A, bool TRANS_B>
inline void imp_cublas_mpp_bf16_impl(
    device const bfloat* Ab,
    device const bfloat* Bb,
    device uchar* C,
    constant ImpCublasGemmParams& p,
    uint3 tgpig)
{
    constexpr int NRB = 32; // tile along n
    constexpr int NRA = 64; // tile along m
    const int rb = int(tgpig.x) * NRB;
    const int ra = int(tgpig.y) * NRA;
    if (rb >= p.n || ra >= p.m) return;

    device bfloat* ptrB = (device bfloat*)(Bb + (TRANS_B ? ulong(rb) : (ulong(rb) * ulong(p.ldb))));
    device bfloat* ptrA = (device bfloat*)(Ab + (TRANS_A ? (ulong(ra) * ulong(p.lda)) : ulong(ra)));

    auto extB = TRANS_B ? dextents<int32_t, 2>(p.n - rb, p.k) : dextents<int32_t, 2>(p.k, p.n - rb);
    auto extA = TRANS_A ? dextents<int32_t, 2>(p.k, p.m - ra) : dextents<int32_t, 2>(p.m - ra, p.k);

    auto tLeft  = tensor(ptrB, extB, array<int, 2>({1, p.ldb}));
    auto tRight = tensor(ptrA, extA, array<int, 2>({1, p.lda}));

    matmul2d<
        matmul2d_descriptor(NRB, NRA, dynamic_extent, TRANS_B, TRANS_A, true,
                            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tLeft), decltype(tRight), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    mm.run(tLeft, tRight, cT);

    if (p.c_type == 0) {
        device float* dstC = (device float*)C + ulong(rb) * ulong(p.ldc) + ulong(ra);
        auto tC = tensor(dstC, dextents<int32_t, 2>(p.m - ra, p.n - rb), array<int, 2>({1, p.ldc}));
        if (p.beta != 0.0f) {
            auto oldT = mm.template get_destination_cooperative_tensor<decltype(tLeft), decltype(tRight), float>();
            oldT.load(tC);
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] = p.alpha * cT[i] + p.beta * oldT[i];
        } else if (p.alpha != 1.0f) {
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] *= p.alpha;
        }
        cT.store(tC);
    } else {
        device bfloat* dstC = (device bfloat*)C + ulong(rb) * ulong(p.ldc) + ulong(ra);
        auto tC = tensor(dstC, dextents<int32_t, 2>(p.m - ra, p.n - rb), array<int, 2>({1, p.ldc}));
        auto outT = mm.template get_destination_cooperative_tensor<decltype(tLeft), decltype(tRight), bfloat>();
        if (p.beta != 0.0f) {
            outT.load(tC);
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                outT[i] = bfloat(p.alpha * cT[i] + p.beta * float(outT[i]));
            }
        } else {
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                outT[i] = bfloat(p.alpha * cT[i]);
            }
        }
        outT.store(tC);
    }
}

#define DEFINE_IMP_CUBLAS_MPP_BF16(NAME, TA, TB) \
kernel void NAME( \
    device const bfloat* A [[buffer(0)]], \
    device const bfloat* B [[buffer(1)]], \
    device uchar*        C [[buffer(2)]], \
    constant ImpCublasGemmParams& p [[buffer(3)]], \
    uint3 tgpig [[threadgroup_position_in_grid]]) \
{ \
    imp_cublas_mpp_bf16_impl<TA, TB>(A, B, C, p, tgpig); \
}

DEFINE_IMP_CUBLAS_MPP_BF16(imp_cublas_mpp_bf16_nn_kernel, false, false)
DEFINE_IMP_CUBLAS_MPP_BF16(imp_cublas_mpp_bf16_tn_kernel, true,  false)
DEFINE_IMP_CUBLAS_MPP_BF16(imp_cublas_mpp_bf16_nt_kernel, false, true)
DEFINE_IMP_CUBLAS_MPP_BF16(imp_cublas_mpp_bf16_tt_kernel, true,  true)

// ════════════════════════════════════════════════════════════════════════════════
//  1. Elementwise, Quantize, Dequantize & Device-Pos Helpers
// ════════════════════════════════════════════════════════════════════════════════

kernel void imp_relu2_bf16_kernel(
    device ushort*       out [[buffer(0)]],
    device const ushort* in  [[buffer(1)]],
    constant int&        n   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    float f = imp_bf16_to_fp32(in[gid]);
    f = (f > 0.0f) ? (f * f) : 0.0f;
    out[gid] = imp_fp32_to_bf16(f);
}

kernel void imp_quantize_bf16_to_fp8_e4m3_kernel(
    device uchar*        out [[buffer(0)]],
    device const ushort* in  [[buffer(1)]],
    constant int&        n   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    out[gid] = imp_fp32_to_fp8_e4m3(imp_bf16_to_fp32(in[gid]));
}

kernel void imp_increment_i32_kernel(
    device int*   ptr [[buffer(0)]],
    constant int& inc [[buffer(1)]],
    uint gid          [[thread_position_in_grid]])
{
    if (gid == 0u) ptr[0] += inc;
}

kernel void imp_engram_gated_residual_kernel(
    device ushort*       hc_state [[buffer(0)]],
    device const ushort* kv       [[buffer(1)]],
    device const ushort* q_weight [[buffer(2)]],
    device const ushort* k_weight [[buffer(3)]],
    constant int&        hc_mult  [[buffer(4)]],
    constant int&        dim      [[buffer(5)]],
    constant float&      eps      [[buffer(6)]],
    uint2 tgpig                   [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    int c = (int)tgpig.x;
    int m = (int)tgpig.y;
    if (c >= hc_mult) return;

    device ushort*       h_mc = hc_state + ((ulong)m * (ulong)hc_mult + (ulong)c) * (ulong)dim;
    device const ushort* k_mc = kv + ((ulong)m * (ulong)(hc_mult + 1) + (ulong)c) * (ulong)dim;
    device const ushort* v_m  = kv + ((ulong)m * (ulong)(hc_mult + 1) + (ulong)hc_mult) * (ulong)dim;
    device const ushort* qw_c = q_weight + (ulong)c * (ulong)dim;
    device const ushort* kw_c = k_weight + (ulong)c * (ulong)dim;

    float local_h_sq = 0.0f;
    float local_k_sq = 0.0f;
    float local_dot  = 0.0f;
    for (int d = (int)tid; d < dim; d += 256) {
        float hd = imp_bf16_to_fp32(h_mc[d]);
        float kd = imp_bf16_to_fp32(k_mc[d]);
        float wd = imp_bf16_to_fp32(qw_c[d]) * imp_bf16_to_fp32(kw_c[d]);
        local_h_sq += hd * hd;
        local_k_sq += kd * kd;
        local_dot  += hd * wd * kd;
    }

    local_h_sq = simd_sum(local_h_sq);
    local_k_sq = simd_sum(local_k_sq);
    local_dot  = simd_sum(local_dot);

    threadgroup float s_h_sq[8];
    threadgroup float s_k_sq[8];
    threadgroup float s_dot[8];
    threadgroup float s_gate;

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) {
        s_h_sq[warp] = local_h_sq;
        s_k_sq[warp] = local_k_sq;
        s_dot[warp]  = local_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float h_sq    = (lane < 8u) ? s_h_sq[lane] : 0.0f;
        float k_sq    = (lane < 8u) ? s_k_sq[lane] : 0.0f;
        float dot_sum = (lane < 8u) ? s_dot[lane]  : 0.0f;
        h_sq    = simd_sum(h_sq);
        k_sq    = simd_sum(k_sq);
        dot_sum = simd_sum(dot_sum);
        if (lane == 0u) {
            float inv_dim = 1.0f / (float)dim;
            float rstd = rsqrt(h_sq * inv_dim + eps) * rsqrt(k_sq * inv_dim + eps);
            float dot_val = dot_sum * rstd * sqrt(inv_dim);
            float abs_dot = max(fabs(dot_val), 1e-6f);
            float s = copysign(sqrt(abs_dot), dot_val);
            s_gate = 1.0f / (1.0f + exp(-s));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gate = s_gate;
    for (int d = (int)tid; d < dim; d += 256) {
        float hd = imp_bf16_to_fp32(h_mc[d]);
        float vd = imp_bf16_to_fp32(v_m[d]);
        h_mc[d] = imp_fp32_to_bf16(hd + gate * vd);
    }
}

kernel void imp_fp8_dequant_kernel(
    device ushort*      out        [[buffer(0)]],
    device const uchar* weight     [[buffer(1)]],
    device const uchar* scale      [[buffer(2)]],
    constant int&       rows       [[buffer(3)]],
    constant int&       cols       [[buffer(4)]],
    constant int&       block_size [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]])
{
    ulong total = (ulong)rows * (ulong)cols;
    if ((ulong)gid >= total) return;
    int r = (int)((ulong)gid / (ulong)cols);
    int c = (int)((ulong)gid % (ulong)cols);
    int scale_cols = (cols + block_size - 1) / block_size;
    float s = imp_e8m0_to_fp32(scale[(r / block_size) * scale_cols + (c / block_size)]);
    float w = imp_fp8_e4m3_to_fp32(weight[gid]) * s;
    out[gid] = imp_fp32_to_bf16(w);
}

kernel void imp_fp4_dequant_kernel(
    device ushort*      out         [[buffer(0)]],
    device const uchar* weight      [[buffer(1)]],
    device const uchar* scale       [[buffer(2)]],
    constant int&       rows        [[buffer(3)]],
    constant int&       cols_packed [[buffer(4)]],
    constant int&       scale_cols  [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]])
{
    ulong total = (ulong)rows * (ulong)cols_packed;
    if ((ulong)gid >= total) return;
    int r = (int)((ulong)gid / (ulong)cols_packed);
    int cp = (int)((ulong)gid % (ulong)cols_packed);
    float2 w2 = imp_fp4_byte_to_fp32x2(weight[gid]);
    int c0 = cp * 2;
    int c1 = c0 + 1;
    float s0 = imp_e8m0_to_fp32(scale[(ulong)r * (ulong)scale_cols + (ulong)(c0 / 32)]);
    float s1 = imp_e8m0_to_fp32(scale[(ulong)r * (ulong)scale_cols + (ulong)(c1 / 32)]);
    ulong out_base = (ulong)r * (ulong)(cols_packed * 2);
    out[out_base + (ulong)c0] = imp_fp32_to_bf16(w2.x * s0);
    out[out_base + (ulong)c1] = imp_fp32_to_bf16(w2.y * s1);
}

kernel void imp_nvfp4_dequant_kernel(
    device ushort*      out       [[buffer(0)]],
    device const uchar* weight    [[buffer(1)]],
    device const uchar* scale_fp8 [[buffer(2)]],
    constant float&     scale_2   [[buffer(3)]],
    constant int&       rows      [[buffer(4)]],
    constant int&       cols      [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]])
{
    int num_groups = cols / 16;
    ulong total_groups = (ulong)rows * (ulong)num_groups;
    if ((ulong)gid >= total_groups) return;
    int r = (int)((ulong)gid / (ulong)num_groups);
    int g = (int)((ulong)gid % (ulong)num_groups);
    float s_val = imp_fp8_e4m3_to_fp32(scale_fp8[gid]) * scale_2;
    device const uchar* w_ptr = weight + (ulong)r * (ulong)(cols / 2) + (ulong)g * 8ul;
    device ushort* out_ptr = out + (ulong)r * (ulong)cols + (ulong)g * 16ul;
    for (int b = 0; b < 8; ++b) {
        float2 w2 = imp_fp4_byte_to_fp32x2(w_ptr[b]);
        out_ptr[b * 2 + 0] = imp_fp32_to_bf16(w2.x * s_val);
        out_ptr[b * 2 + 1] = imp_fp32_to_bf16(w2.y * s_val);
    }
}

kernel void imp_q8_0_dequant_kernel(
    device ushort*      out    [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant int&       rows   [[buffer(2)]],
    constant int&       cols   [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]])
{
    int n_blocks = cols / 32;
    ulong total_elems = (ulong)rows * (ulong)cols;
    if ((ulong)gid >= total_elems) return;
    int r = (int)((ulong)gid / (ulong)cols);
    int c = (int)((ulong)gid % (ulong)cols);
    int b = c >> 5;
    int l = c & 31;
    // block_q8_0 = 2B fp16 d + 32B int8 qs = 34 bytes
    device const uchar* blk = weight + ((ulong)r * (ulong)n_blocks + (ulong)b) * 34ul;
    float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
    int8_t q = (int8_t)blk[2 + l];
    out[gid] = imp_fp32_to_bf16((float)q * d);
}

kernel void imp_iq2_xxs_dequant_kernel(
    device ushort*      out    [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant int&       rows   [[buffer(2)]],
    constant int&       cols   [[buffer(3)]],
    uint2 tgpig                [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]])
{
    // threads = 128 (4 warps of 32 lanes) -> 4 rows per threadgroup, 1 256-elem block per tgpig.x
    int n_blocks = cols / 256;
    int col_blk = (int)tgpig.x;
    int row = (int)(tgpig.y * 4u + (tid >> 5));
    uint lane = tid & 31u;
    if (row >= rows || col_blk >= n_blocks) return;

    // block_iq2_xxs = 2B fp16 d + 64B qs = 66 bytes
    device const uchar* blk = weight + ((ulong)row * (ulong)n_blocks + (ulong)col_blk) * 66ul;
    float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
    device const uchar* qs = blk + 2;
    device ushort* out_row = out + (ulong)row * (ulong)cols + (ulong)col_blk * 256ul;

    uint l = lane >> 3; // 0..3
    uint j = lane & 7u; // 0..7
    uchar kmask = (uchar)(1u << j);

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint aux0 = imp_read_u32_unaligned(qs + ib32 * 8 + 0);
        uint aux1 = imp_read_u32_unaligned(qs + ib32 * 8 + 4);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        uint grid_idx = (aux0 >> (8u * l)) & 0xFFu;
        uint sign_idx = (aux1 >> (7u * l)) & 0x7Fu;
        ulong grid_val = qf4_iq2xxs_grid[grid_idx];
        uchar sign_val = imp_ksigns_iq2xs[sign_idx];
        uchar byte_val = (uchar)((grid_val >> (8u * j)) & 0xFFul);
        float sign_mult = (sign_val & kmask) ? -1.0f : 1.0f;
        out_row[(ib32 << 5) + (int)lane] = imp_fp32_to_bf16(db * (float)byte_val * sign_mult);
    }
}

kernel void imp_q2_k_dequant_kernel(
    device ushort*      out    [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant int&       rows   [[buffer(2)]],
    constant int&       cols   [[buffer(3)]],
    uint2 tgpig                [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]])
{
    // threads = 128 (4 warps of 32 lanes) -> 4 rows per threadgroup, 1 256-elem block per tgpig.x
    int n_blocks = cols / 256;
    int col_blk = (int)tgpig.x;
    int row = (int)(tgpig.y * 4u + (tid >> 5));
    uint lane = tid & 31u;
    if (row >= rows || col_blk >= n_blocks) return;

    // block_q2_K = 16B scales + 64B qs + 2B d + 2B dmin = 84 bytes
    device const uchar* blk = weight + ((ulong)row * (ulong)n_blocks + (ulong)col_blk) * 84ul;
    device const uchar* scales = blk;
    device const uchar* qs = blk + 16;
    float d    = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 80));
    float dmin = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 82));
    device ushort* out_row = out + (ulong)row * (ulong)cols + (ulong)col_blk * 256ul;

    for (int iter = 0; iter < 8; ++iter) {
        int idx = (iter << 5) + (int)lane;
        int group = idx >> 4;
        int l = idx & 15;
        int q_base = ((group >> 3) << 5) + ((group & 1) << 4);
        int shift = ((group >> 1) & 3) << 1;
        uchar q = (qs[q_base + l] >> shift) & 0x03u;
        uchar sc = scales[group];
        float dl = d * (float)(sc & 0x0Fu);
        float ml = dmin * (float)(sc >> 4);
        out_row[idx] = imp_fp32_to_bf16(dl * (float)q - ml);
    }
}

kernel void imp_dequant_int4_block_kernel(
    device void*         out        [[buffer(0)]],
    device const uchar*  weight     [[buffer(1)]],
    device const ushort* scale      [[buffer(2)]],
    constant int&        N          [[buffer(3)]],
    constant int&        K          [[buffer(4)]],
    constant int&        block_size [[buffer(5)]],
    constant int&        out_is_fp8 [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]])
{
    ulong total_bytes = (ulong)N * (ulong)(K / 2);
    if ((ulong)gid >= total_bytes) return;
    int cols_packed = K / 2;
    int r = (int)((ulong)gid / (ulong)cols_packed);
    int cp = (int)((ulong)gid % (ulong)cols_packed);
    int num_blocks = K / block_size;
    int c0 = cp * 2;
    float s = imp_bf16_to_fp32(scale[(ulong)r * (ulong)num_blocks + (ulong)(c0 / block_size)]);
    uchar b = weight[gid];
    float w0 = ((float)(b & 0x0Fu) - 8.0f) * s;
    float w1 = ((float)(b >> 4) - 8.0f) * s;
    ulong out_idx = (ulong)r * (ulong)K + (ulong)c0;
    if (out_is_fp8 != 0) {
        device uchar* out_u8 = (device uchar*)out;
        out_u8[out_idx + 0] = imp_fp32_to_fp8_e4m3(w0);
        out_u8[out_idx + 1] = imp_fp32_to_fp8_e4m3(w1);
    } else {
        device ushort* out_bf = (device ushort*)out;
        out_bf[out_idx + 0] = imp_fp32_to_bf16(w0);
        out_bf[out_idx + 1] = imp_fp32_to_bf16(w1);
    }
}

kernel void imp_dequant_int3_block_kernel(
    device void*         out        [[buffer(0)]],
    device const uchar*  weight     [[buffer(1)]],
    device const ushort* scale      [[buffer(2)]],
    constant int&        N          [[buffer(3)]],
    constant int&        K          [[buffer(4)]],
    constant int&        out_is_fp8 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]])
{
    // Each thread unpacks 1 group of 3 bytes = 8 INT3 values inside a 32-value block (4 threads per block-32)
    int groups_per_row = K / 8;
    ulong total_groups = (ulong)N * (ulong)groups_per_row;
    if ((ulong)gid >= total_groups) return;
    int r = (int)((ulong)gid / (ulong)groups_per_row);
    int g = (int)((ulong)gid % (ulong)groups_per_row);
    int blk_idx = g >> 2;
    int blocks_per_row = K / 32;
    float s = imp_bf16_to_fp32(scale[(ulong)r * (ulong)blocks_per_row + (ulong)blk_idx]);
    device const uchar* p = weight + ((ulong)r * (ulong)groups_per_row + (ulong)g) * 3ul;
    uint b0 = p[0], b1 = p[1], b2 = p[2];
    float w[8];
    w[0] = ((float)(b0 & 0x07u) - 4.0f) * s;
    w[1] = ((float)((b0 >> 3) & 0x07u) - 4.0f) * s;
    w[2] = ((float)(((b0 >> 6) & 0x03u) | ((b1 & 0x01u) << 2)) - 4.0f) * s;
    w[3] = ((float)((b1 >> 1) & 0x07u) - 4.0f) * s;
    w[4] = ((float)((b1 >> 4) & 0x07u) - 4.0f) * s;
    w[5] = ((float)(((b1 >> 7) & 0x01u) | ((b2 & 0x03u) << 1)) - 4.0f) * s;
    w[6] = ((float)((b2 >> 2) & 0x07u) - 4.0f) * s;
    w[7] = ((float)((b2 >> 5) & 0x07u) - 4.0f) * s;
    ulong out_base = (ulong)r * (ulong)K + (ulong)g * 8ul;
    if (out_is_fp8 != 0) {
        device uchar* out_u8 = (device uchar*)out;
        for (int i = 0; i < 8; ++i) out_u8[out_base + i] = imp_fp32_to_fp8_e4m3(w[i]);
    } else {
        device ushort* out_bf = (device ushort*)out;
        for (int i = 0; i < 8; ++i) out_bf[out_base + i] = imp_fp32_to_bf16(w[i]);
    }
}

kernel void imp_quantize_bf16_to_fp4_e2m1_kernel(
    device uchar*        A_fp4   [[buffer(0)]],
    device uchar*        A_scale [[buffer(1)]],
    device const ushort* A       [[buffer(2)]],
    constant int&        M       [[buffer(3)]],
    constant int&        K       [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    int b = (int)gid.x;
    int m = (int)gid.y;
    int num_blocks = K / 32;
    if (m >= M || b >= num_blocks) return;

    device const ushort* in_ptr = A + (ulong)m * (ulong)K + (ulong)b * 32ul;
    float v[32];
    float max_v = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = imp_bf16_to_fp32(in_ptr[i]);
        max_v = max(max_v, fabs(v[i]));
    }
    int exp_val = 127;
    if (max_v > 1e-12f) {
        float f_exp = ceil(log2(max_v / 6.0f));
        exp_val = (int)f_exp + 127;
        exp_val = clamp(exp_val, 1, 254);
    }
    A_scale[(ulong)m * (ulong)num_blocks + (ulong)b] = (uchar)exp_val;
    float inv_s = ldexp(1.0f, -(exp_val - 127));

    device uchar* out_ptr = A_fp4 + (ulong)m * (ulong)(K / 2) + (ulong)b * 16ul;
    for (int p = 0; p < 16; ++p) {
        uchar lo = imp_fp32_to_fp4_e2m1_nibble(v[p * 2 + 0] * inv_s);
        uchar hi = imp_fp32_to_fp4_e2m1_nibble(v[p * 2 + 1] * inv_s);
        out_ptr[p] = (uchar)(lo | (hi << 4));
    }
}

kernel void imp_quantize_bf16_to_int4_sym_kernel(
    device uchar*        out_packed [[buffer(0)]],
    device ushort*       out_scale  [[buffer(1)]],
    device const ushort* in_bf16    [[buffer(2)]],
    constant int&        N          [[buffer(3)]],
    constant int&        K          [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    int b = (int)gid.x;
    int r = (int)gid.y;
    int num_blocks = K / 32;
    if (r >= N || b >= num_blocks) return;

    device const ushort* in_ptr = in_bf16 + (ulong)r * (ulong)K + (ulong)b * 32ul;
    float v[32];
    float max_v = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = imp_bf16_to_fp32(in_ptr[i]);
        max_v = max(max_v, fabs(v[i]));
    }
    float s = (max_v > 1e-12f) ? (max_v / 7.0f) : 0.0f;
    ushort s_bf = imp_fp32_to_bf16(s);
    float s_eff = imp_bf16_to_fp32(s_bf);
    float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;
    out_scale[(ulong)r * (ulong)num_blocks + (ulong)b] = s_bf;

    device uchar* out_ptr = out_packed + (ulong)r * (ulong)(K / 2) + (ulong)b * 16ul;
    for (int p = 0; p < 16; ++p) {
        int q0 = clamp((int)rint(v[p * 2 + 0] * inv_s) + 8, 0, 15);
        int q1 = clamp((int)rint(v[p * 2 + 1] * inv_s) + 8, 0, 15);
        out_ptr[p] = (uchar)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

kernel void imp_embedding_fp4_kernel(
    device ushort*      out     [[buffer(0)]],
    device const uchar* table_w [[buffer(1)]],
    device const uchar* table_s [[buffer(2)]],
    device const int*   ids     [[buffer(3)]],
    constant int&       seq_len [[buffer(4)]],
    constant int&       dim     [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    int d = (int)gid.x;
    int s = (int)gid.y;
    if (s >= seq_len || d >= dim) return;
    int tok = ids[s];
    uchar packed = table_w[(ulong)tok * (ulong)(dim / 2) + (ulong)(d / 2)];
    float scale = imp_e8m0_to_fp32(table_s[(ulong)tok * (ulong)(dim / 32) + (ulong)(d / 32)]);
    uchar nibble = ((d & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
    out[(ulong)s * (ulong)dim + (ulong)d] = imp_fp32_to_bf16(imp_fp4_e2m1_lut[nibble] * scale);
}

kernel void imp_embedding_broadcast_batch_kernel(
    device ushort*       hidden   [[buffer(0)]],
    device ushort*       hc_state [[buffer(1)]],
    device const ushort* table    [[buffer(2)]],
    device const int*    d_tokens [[buffer(3)]],
    constant int&        M        [[buffer(4)]],
    constant int&        dim      [[buffer(5)]],
    constant int&        hc       [[buffer(6)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    int d = (int)gid.x;
    int m = (int)gid.y;
    if (m >= M || d >= dim) return;
    int tok = d_tokens[m];
    ushort val = table[(ulong)tok * (ulong)dim + (ulong)d];
    hidden[(ulong)m * (ulong)dim + (ulong)d] = val;
    ulong hc_base = (ulong)m * (ulong)(hc * dim);
    for (int h = 0; h < hc; ++h) {
        hc_state[hc_base + (ulong)h * (ulong)dim + (ulong)d] = val;
    }
}

kernel void imp_embedding_int4_broadcast_dev_kernel(
    device ushort*       hidden     [[buffer(0)]],
    device ushort*       hc_state   [[buffer(1)]],
    device const uchar*  table_w    [[buffer(2)]],
    device const ushort* table_s    [[buffer(3)]],
    device const int*    d_token_id [[buffer(4)]],
    constant int&        dim        [[buffer(5)]],
    constant int&        hc         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]])
{
    int d = (int)gid;
    if (d >= dim) return;
    int tok = d_token_id[0];
    uchar packed = table_w[(ulong)tok * (ulong)(dim / 2) + (ulong)(d / 2)];
    float scale = imp_bf16_to_fp32(table_s[(ulong)tok * (ulong)(dim / 32) + (ulong)(d / 32)]);
    uchar nibble = ((d & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
    ushort val = imp_fp32_to_bf16(((float)nibble - 8.0f) * scale);
    hidden[d] = val;
    for (int h = 0; h < hc; ++h) {
        hc_state[(ulong)h * (ulong)dim + (ulong)d] = val;
    }
}

kernel void imp_rope_device_pos_multihead_batch_kernel(
    device ushort*      x           [[buffer(0)]],
    device const int*   d_positions [[buffer(1)]],
    device const float* freq_table  [[buffer(2)]],
    constant int&       M           [[buffer(3)]],
    constant int&       n_heads     [[buffer(4)]],
    constant int&       head_dim    [[buffer(5)]],
    constant int&       rope_dim    [[buffer(6)]],
    constant int&       inverse     [[buffer(7)]],
    constant int&       single_pos  [[buffer(8)]],
    uint3 gid                       [[thread_position_in_grid]])
{
    int pair_id = (int)gid.x;
    int h = (int)gid.y;
    int m = (int)gid.z;
    int half_rope = rope_dim / 2;
    if (pair_id >= half_rope || h >= n_heads || m >= M) return;
    int pos = (single_pos != 0) ? d_positions[0] : d_positions[m];
    ulong base_idx = ((ulong)m * (ulong)n_heads + (ulong)h) * (ulong)head_dim + (ulong)(head_dim - rope_dim + 2 * pair_id);
    float x0 = imp_bf16_to_fp32(x[base_idx + 0]);
    float x1 = imp_bf16_to_fp32(x[base_idx + 1]);
    float cos_val = freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2)];
    float sin_val = freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2 + 1)];
    if (inverse != 0) sin_val = -sin_val;
    x[base_idx + 0] = imp_fp32_to_bf16(x0 * cos_val - x1 * sin_val);
    x[base_idx + 1] = imp_fp32_to_bf16(x0 * sin_val + x1 * cos_val);
}

kernel void imp_store_kv_batch_kernel(
    device ushort*       kv_cache    [[buffer(0)]],
    device const ushort* kv_val      [[buffer(1)]],
    device const int*    d_positions [[buffer(2)]],
    constant int&        M           [[buffer(3)]],
    constant int&        window      [[buffer(4)]],
    constant int&        head_dim    [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    int d = (int)gid.x;
    int m = (int)gid.y;
    if (m >= M || d >= head_dim) return;
    int pos = d_positions[m];
    int slot = pos % window;
    kv_cache[(ulong)slot * (ulong)head_dim + (ulong)d] = kv_val[(ulong)m * (ulong)head_dim + (ulong)d];
}

// ════════════════════════════════════════════════════════════════════════════════
//  2. Universal Quantized GEMV / GEMM Kernels (FP8, FP4, NVFP4, Q8_0, IQ2_XXS, Q2_K, INT4)
// ════════════════════════════════════════════════════════════════════════════════

struct ImpQuantGemmParams {
    int M;
    int N;
    int K;
    int groups;
    int block_size;
    int out_is_f32;
    int residual;
    int relu2;
    float scale_2;
    float alpha;
    float swiglu_limit;
};

// FP8 Block-2D (E8M0 scales) Grouped / Ungrouped 8-Token Batch GEMV: reads each FP8 weight row ONCE for up to 8 tokens!
kernel void imp_gemv_fp8_grouped_batch_kernel(
    device ushort*               out    [[buffer(0)]],
    device const ushort*         vec    [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    device const uchar*          scale  [[buffer(3)]],
    constant ImpQuantGemmParams& p      [[buffer(4)]],
    uint3 tgpig                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row    = (int)(tgpig.x * 8u + warp);
    int grp    = (int)tgpig.y;
    int m_base = (int)(tgpig.z * 8u);
    if (row >= p.N || grp >= p.groups || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int scale_cols = (p.K + p.block_size - 1) / p.block_size;
    int scale_rows_per_grp = (p.N + p.block_size - 1) / p.block_size;
    int br = row / p.block_size;

    device const uchar* g_w = weight + ((ulong)grp * (ulong)p.N + (ulong)row) * (ulong)p.K;
    device const uchar* g_s = scale  + ((ulong)grp * (ulong)scale_rows_per_grp + (ulong)br) * (ulong)scale_cols;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k4 = p.K >> 2;
    for (int idx = (int)lane; idx < k4; idx += 32) {
        int col = idx << 2;
        float s_val = imp_e8m0_to_fp32(g_s[col / p.block_size]);
        uint w4 = ((device const uint*)g_w)[idx];
        float fw0 = imp_fp8_e4m3_to_fp32((uchar)(w4 & 0xFFu))         * s_val;
        float fw1 = imp_fp8_e4m3_to_fp32((uchar)((w4 >> 8) & 0xFFu))  * s_val;
        float fw2 = imp_fp8_e4m3_to_fp32((uchar)((w4 >> 16) & 0xFFu)) * s_val;
        float fw3 = imp_fp8_e4m3_to_fp32((uchar)(w4 >> 24))           * s_val;
        for (int t = 0; t < active_m; ++t) {
            device const ushort* g_vec = vec + ((ulong)(m_base + t) * (ulong)p.groups + (ulong)grp) * (ulong)p.K + (ulong)col;
            acc[t] += fw0 * imp_bf16_to_fp32(g_vec[0])
                    + fw1 * imp_bf16_to_fp32(g_vec[1])
                    + fw2 * imp_bf16_to_fp32(g_vec[2])
                    + fw3 * imp_bf16_to_fp32(g_vec[3]);
        }
    }
    for (int col = (k4 << 2) + (int)lane; col < p.K; col += 32) {
        float fw = imp_fp8_e4m3_to_fp32(g_w[col]) * imp_e8m0_to_fp32(g_s[col / p.block_size]);
        for (int t = 0; t < active_m; ++t) {
            device const ushort* g_vec = vec + ((ulong)(m_base + t) * (ulong)p.groups + (ulong)grp) * (ulong)p.K;
            acc[t] += fw * imp_bf16_to_fp32(g_vec[col]);
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float sum = simd_sum(acc[t]);
        if (lane == 0u) {
            out[((ulong)(m_base + t) * (ulong)p.groups + (ulong)grp) * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(sum);
        }
    }
}

// Apple M6 Hardware MPP (matmul2d) On-The-Fly Dequant FP8 Block-2D GEMM (groups == 1, M >= 8)
kernel void imp_gemm_fp8_e8m0_mpp_kernel(
    device bfloat*               out    [[buffer(0)]],
    device const bfloat*         vec    [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    device const uchar*          scale  [[buffer(3)]],
    constant ImpQuantGemmParams& p      [[buffer(4)]],
    threadgroup bfloat*          s_w    [[threadgroup(0)]], // 4096 bytes
    uint3 tgpig                         [[threadgroup_position_in_grid]],
    ushort tiitg                        [[thread_index_in_threadgroup]])
{
    constexpr int NRA = 64;
    constexpr int NRB = 32;
    constexpr int NK  = 32;

    const int rb = int(tgpig.x) * NRB;
    const int ra = int(tgpig.y) * NRA;
    if (rb >= p.M || ra >= p.N) return;

    auto tW = tensor(s_w, dextents<int32_t, 2>(NK, NRA));
    device bfloat* ptrA = (device bfloat*)(vec + ulong(rb) * ulong(p.K));
    auto tA = tensor(ptrA, dextents<int32_t, 2>(p.K, p.M - rb), array<int, 2>({1, p.K}));

    matmul2d<
        matmul2d_descriptor(NRB, NRA, dynamic_extent, false, true, true,
                            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    int row_idx    = int(tiitg >> 1);
    int sub_half   = int(tiitg & 1u);
    int global_row = ra + row_idx;
    int scale_cols = (p.K + p.block_size - 1) / p.block_size;
    device const uchar* row_w = (global_row < p.N) ? (weight + ulong(global_row) * ulong(p.K)) : nullptr;
    device const uchar* row_s = (global_row < p.N) ? (scale  + ulong(global_row / p.block_size) * ulong(scale_cols)) : nullptr;
    threadgroup bfloat* dst = s_w + row_idx * NK + sub_half * 16;

    for (int loop_k = 0; loop_k < p.K; loop_k += NK) {
        if (row_w != nullptr) {
            int col0 = loop_k + sub_half * 16;
            float s_val = imp_e8m0_to_fp32(row_s[col0 / p.block_size]);
            device const uchar* src = row_w + col0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = bfloat(imp_fp8_e4m3_to_fp32(src[i]) * s_val);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = 0.0bf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int kExt = min(NK, p.K - loop_k);
        auto tWv = tensor(s_w, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK}));
        auto tAv = tensor(ptrA + loop_k, dextents<int32_t, 2>(kExt, p.M - rb), array<int, 2>({1, p.K}));
        mm.run(tAv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto outT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tW), bfloat>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) outT[i] = bfloat(cT[i]);
    device bfloat* dstC = out + ulong(rb) * ulong(p.N) + ulong(ra);
    auto tC = tensor(dstC, dextents<int32_t, 2>(p.N - ra, p.M - rb), array<int, 2>({1, p.N}));
    outT.store(tC);
}

// INT4 Symmetric (zero-point 8, BF16 block-32 scale) Grouped 8-Token Batch GEMV: reads weights ONCE for up to 8 tokens!
kernel void imp_gemv_int4_grouped_batch_kernel(
    device ushort*               out    [[buffer(0)]],
    device const ushort*         vec    [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    device const ushort*         scale  [[buffer(3)]],
    constant ImpQuantGemmParams& p      [[buffer(4)]],
    uint3 tgpig                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row    = (int)(tgpig.x * 8u + warp);
    int grp    = (int)tgpig.y;
    int m_base = (int)(tgpig.z * 8u);
    if (row >= p.N || grp >= p.groups || m_base >= p.M) return;

    int active_m   = min(8, p.M - m_base);
    int num_blocks = p.K / 32;
    device const uchar*  row_w = weight + ((ulong)grp * (ulong)p.N + (ulong)row) * (ulong)(p.K / 2);
    device const ushort* row_s = scale  + ((ulong)grp * (ulong)p.N + (ulong)row) * (ulong)num_blocks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = (int)lane; b < num_blocks; b += 32) {
        float s_val = imp_bf16_to_fp32(row_s[b]);
        device const uchar* bw = row_w + b * 16;
        for (int i = 0; i < 16; ++i) {
            uchar pb = bw[i];
            float w0 = ((float)(pb & 0x0Fu) - 8.0f) * s_val;
            float w1 = ((float)(pb >> 4)    - 8.0f) * s_val;
            for (int t = 0; t < active_m; ++t) {
                device const ushort* bv = vec + ((ulong)(m_base + t) * (ulong)p.groups + (ulong)grp) * (ulong)p.K + (ulong)(b * 32 + i * 2);
                acc[t] += w0 * imp_bf16_to_fp32(bv[0]) + w1 * imp_bf16_to_fp32(bv[1]);
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float sum = simd_sum(acc[t]);
        if (lane == 0u) {
            out[((ulong)(m_base + t) * (ulong)p.groups + (ulong)grp) * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(sum);
        }
    }
}

// FP8 Scalar-Scale GEMV / Batch GEMM
kernel void imp_gemm_fp8_scalar_batch_kernel(
    device ushort*               out    [[buffer(0)]],
    device const ushort*         mat    [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    constant ImpQuantGemmParams& p      [[buffer(3)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    device const uchar* row_w = weight + (ulong)row * (ulong)p.K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int k4 = p.K >> 2;
    for (int idx = (int)lane; idx < k4; idx += 32) {
        int col = idx << 2;
        uint w4 = ((device const uint*)row_w)[idx];
        float fw0 = imp_fp8_e4m3_to_fp32((uchar)(w4 & 0xFFu));
        float fw1 = imp_fp8_e4m3_to_fp32((uchar)((w4 >> 8) & 0xFFu));
        float fw2 = imp_fp8_e4m3_to_fp32((uchar)((w4 >> 16) & 0xFFu));
        float fw3 = imp_fp8_e4m3_to_fp32((uchar)(w4 >> 24));
        for (int t = 0; t < active_m; ++t) {
            device const ushort* tv = mat + (ulong)(m_base + t) * (ulong)p.K + (ulong)col;
            acc[t] += fw0 * imp_bf16_to_fp32(tv[0]) + fw1 * imp_bf16_to_fp32(tv[1])
                    + fw2 * imp_bf16_to_fp32(tv[2]) + fw3 * imp_bf16_to_fp32(tv[3]);
        }
    }
    for (int col = (k4 << 2) + (int)lane; col < p.K; col += 32) {
        float fw = imp_fp8_e4m3_to_fp32(row_w[col]);
        for (int t = 0; t < active_m; ++t) {
            acc[t] += fw * imp_bf16_to_fp32(mat[(ulong)(m_base + t) * (ulong)p.K + (ulong)col]);
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float s = simd_sum(acc[t]) * p.scale_2;
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (p.residual != 0) s += imp_bf16_to_fp32(out[o_idx]);
            out[o_idx] = imp_fp32_to_bf16(s);
        }
    }
}

// MXFP4 (Block-32 E8M0 scale) GEMV / Batch GEMM (BF16 or F32 output, optional residual)
kernel void imp_gemm_fp4_batch_kernel(
    device void*                 out    [[buffer(0)]],
    device const ushort*         A      [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    device const uchar*          scale  [[buffer(3)]],
    constant ImpQuantGemmParams& p      [[buffer(4)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int num_blocks = p.K / 32;
    device const uchar* row_w = weight + (ulong)row * (ulong)(p.K / 2);
    device const uchar* row_s = scale  + (ulong)row * (ulong)num_blocks;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = (int)lane; b < num_blocks; b += 32) {
        float s_val = imp_e8m0_to_fp32(row_s[b]);
        device const uchar* bw = row_w + b * 16;
        int a_off = b * 32;
        for (int i = 0; i < 16; ++i) {
            float2 w2 = imp_fp4_byte_to_fp32x2(bw[i]) * s_val;
            for (int t = 0; t < active_m; ++t) {
                device const ushort* av = A + (ulong)(m_base + t) * (ulong)p.K + (ulong)(a_off + i * 2);
                acc[t] += w2.x * imp_bf16_to_fp32(av[0]) + w2.y * imp_bf16_to_fp32(av[1]);
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (p.out_is_f32 != 0) {
                device float* out_f = (device float*)out;
                if (p.residual != 0) v += out_f[o_idx];
                out_f[o_idx] = v;
            } else {
                device ushort* out_bf = (device ushort*)out;
                if (p.residual != 0) v += imp_bf16_to_fp32(out_bf[o_idx]);
                out_bf[o_idx] = imp_fp32_to_bf16(v);
            }
        }
    }
}

// MXFP4 Fused SwiGLU GEMV / Batch GEMM
kernel void imp_gemm_fp4_swiglu_batch_kernel(
    device ushort*               out         [[buffer(0)]],
    device const ushort*         A           [[buffer(1)]],
    device const uchar*          gate_weight [[buffer(2)]],
    device const uchar*          gate_scale  [[buffer(3)]],
    device const uchar*          up_weight   [[buffer(4)]],
    device const uchar*          up_scale    [[buffer(5)]],
    constant ImpQuantGemmParams& p           [[buffer(6)]],
    uint2 tgpig                              [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int num_blocks = p.K / 32;
    device const uchar* gw_row = gate_weight + (ulong)row * (ulong)(p.K / 2);
    device const uchar* gs_row = gate_scale  + (ulong)row * (ulong)num_blocks;
    device const uchar* uw_row = up_weight   + (ulong)row * (ulong)(p.K / 2);
    device const uchar* us_row = up_scale    + (ulong)row * (ulong)num_blocks;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = (int)lane; b < num_blocks; b += 32) {
        float gs = imp_e8m0_to_fp32(gs_row[b]);
        float us = imp_e8m0_to_fp32(us_row[b]);
        device const uchar* gbw = gw_row + b * 16;
        device const uchar* ubw = uw_row + b * 16;
        int a_off = b * 32;
        for (int i = 0; i < 16; ++i) {
            float2 gw2 = imp_fp4_byte_to_fp32x2(gbw[i]) * gs;
            float2 uw2 = imp_fp4_byte_to_fp32x2(ubw[i]) * us;
            for (int t = 0; t < active_m; ++t) {
                device const ushort* av = A + (ulong)(m_base + t) * (ulong)p.K + (ulong)(a_off + i * 2);
                float a0 = imp_bf16_to_fp32(av[0]);
                float a1 = imp_bf16_to_fp32(av[1]);
                acc_g[t] += gw2.x * a0 + gw2.y * a1;
                acc_u[t] += uw2.x * a0 + uw2.y * a1;
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float g = simd_sum(acc_g[t]);
        float u = simd_sum(acc_u[t]);
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                g = min(g, p.swiglu_limit);
                u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
            }
            float silu_g = g / (1.0f + exp(-g));
            out[(ulong)(m_base + t) * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(silu_g * u);
        }
    }
}

// MXFP4 Quantized-Activation GEMM (for gemm_fp4_*_blackwell_tensorcore_cuda)
kernel void imp_gemm_fp4_a_fp4_kernel(
    device void*                 out     [[buffer(0)]],
    device const uchar*          A_fp4   [[buffer(1)]],
    device const uchar*          A_scale [[buffer(2)]],
    device const uchar*          weight  [[buffer(3)]],
    device const uchar*          scale   [[buffer(4)]],
    device const uchar*          up_w    [[buffer(5)]],
    device const uchar*          up_s    [[buffer(6)]],
    constant ImpQuantGemmParams& p       [[buffer(7)]],
    constant int&                is_swiglu [[buffer(8)]],
    uint2 tgpig                          [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int num_blocks = p.K / 32;
    device const uchar* row_w  = weight + (ulong)row * (ulong)(p.K / 2);
    device const uchar* row_s  = scale  + (ulong)row * (ulong)num_blocks;
    device const uchar* urow_w = up_w   + (ulong)row * (ulong)(p.K / 2);
    device const uchar* urow_s = up_s   + (ulong)row * (ulong)num_blocks;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = (int)lane; b < num_blocks; b += 32) {
        float ws = imp_e8m0_to_fp32(row_s[b]);
        float us = (is_swiglu != 0) ? imp_e8m0_to_fp32(urow_s[b]) : 0.0f;
        device const uchar* bw  = row_w  + b * 16;
        device const uchar* ubw = urow_w + b * 16;

        float as_m[8];
        for (int t = 0; t < active_m; ++t) {
            as_m[t] = imp_e8m0_to_fp32(A_scale[(ulong)(m_base + t) * (ulong)num_blocks + (ulong)b]);
        }

        for (int i = 0; i < 16; ++i) {
            float2 gw2 = imp_fp4_byte_to_fp32x2(bw[i]) * ws;
            float2 uw2 = (is_swiglu != 0) ? (imp_fp4_byte_to_fp32x2(ubw[i]) * us) : float2(0.0f);
            for (int t = 0; t < active_m; ++t) {
                uchar ab = A_fp4[(ulong)(m_base + t) * (ulong)(p.K / 2) + (ulong)(b * 16 + i)];
                float2 a2 = imp_fp4_byte_to_fp32x2(ab) * as_m[t];
                acc_g[t] += gw2.x * a2.x + gw2.y * a2.y;
                if (is_swiglu != 0) acc_u[t] += uw2.x * a2.x + uw2.y * a2.y;
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float g = simd_sum(acc_g[t]);
        float u = (is_swiglu != 0) ? simd_sum(acc_u[t]) : 0.0f;
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (is_swiglu != 0) {
                if (p.swiglu_limit > 0.0f) {
                    g = min(g, p.swiglu_limit);
                    u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
                }
                float silu_g = g / (1.0f + exp(-g));
                ((device ushort*)out)[o_idx] = imp_fp32_to_bf16(silu_g * u);
            } else if (p.out_is_f32 != 0) {
                device float* out_f = (device float*)out;
                if (p.residual != 0) g += out_f[o_idx];
                out_f[o_idx] = g;
            } else {
                device ushort* out_bf = (device ushort*)out;
                if (p.residual != 0) g += imp_bf16_to_fp32(out_bf[o_idx]);
                out_bf[o_idx] = imp_fp32_to_bf16(g);
            }
        }
    }
}

// NVFP4 (Block-16 FP8_E4M3 scale + scalar scale_2) GEMV / Batch GEMM
kernel void imp_gemm_nvfp4_batch_kernel(
    device void*                 out       [[buffer(0)]],
    device const ushort*         mat       [[buffer(1)]],
    device const uchar*          weight    [[buffer(2)]],
    device const uchar*          scale_fp8 [[buffer(3)]],
    constant ImpQuantGemmParams& p         [[buffer(4)]],
    uint2 tgpig                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int num_groups = p.K / 16;
    device const uchar* row_w = weight    + (ulong)row * (ulong)(p.K / 2);
    device const uchar* row_s = scale_fp8 + (ulong)row * (ulong)num_groups;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = (int)lane; g < num_groups; g += 32) {
        float s_val = imp_fp8_e4m3_to_fp32(row_s[g]);
        device const uchar* gw = row_w + g * 8;
        int a_off = g * 16;
        for (int b = 0; b < 8; ++b) {
            float2 w2 = imp_fp4_byte_to_fp32x2(gw[b]) * s_val;
            for (int t = 0; t < active_m; ++t) {
                device const ushort* gv = mat + (ulong)(m_base + t) * (ulong)p.K + (ulong)(a_off + b * 2);
                acc[t] += w2.x * imp_bf16_to_fp32(gv[0]) + w2.y * imp_bf16_to_fp32(gv[1]);
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float val = simd_sum(acc[t]) * p.scale_2 * p.alpha;
        if (p.relu2 != 0) val = (val > 0.0f) ? (val * val) : 0.0f;
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (p.out_is_f32 != 0) {
                device float* out_f = (device float*)out;
                if (p.residual != 0) val += out_f[o_idx];
                out_f[o_idx] = val;
            } else {
                device ushort* out_bf = (device ushort*)out;
                if (p.residual != 0) val += imp_bf16_to_fp32(out_bf[o_idx]);
                out_bf[o_idx] = imp_fp32_to_bf16(val);
            }
        }
    }
}

// Apple M6 Hardware MPP (matmul2d) On-The-Fly Dequant NVFP4 GEMM (Nemotron-3.5 / Bolt Prefill!)
kernel void imp_gemm_nvfp4_mpp_kernel(
    device void*                 out       [[buffer(0)]],
    device const bfloat*         mat       [[buffer(1)]],
    device const uchar*          weight    [[buffer(2)]],
    device const uchar*          scale_fp8 [[buffer(3)]],
    constant ImpQuantGemmParams& p         [[buffer(4)]],
    threadgroup bfloat*          s_w       [[threadgroup(0)]], // 4096 bytes
    uint3 tgpig                            [[threadgroup_position_in_grid]],
    ushort tiitg                           [[thread_index_in_threadgroup]])
{
    constexpr int NRA = 64;
    constexpr int NRB = 32;
    constexpr int NK  = 32;

    const int rb = int(tgpig.x) * NRB;
    const int ra = int(tgpig.y) * NRA;
    if (rb >= p.M || ra >= p.N) return;

    auto tW = tensor(s_w, dextents<int32_t, 2>(NK, NRA));
    device bfloat* ptrA = (device bfloat*)(mat + ulong(rb) * ulong(p.K));
    auto tA = tensor(ptrA, dextents<int32_t, 2>(p.K, p.M - rb), array<int, 2>({1, p.K}));

    matmul2d<
        matmul2d_descriptor(NRB, NRA, dynamic_extent, false, true, true,
                            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    int row_idx    = int(tiitg >> 1);
    int sub_grp    = int(tiitg & 1u); // 16 elements = 1 NVFP4 group (8 bytes)
    int global_row = ra + row_idx;
    int num_groups = p.K / 16;
    device const uchar* row_w = (global_row < p.N) ? (weight    + ulong(global_row) * ulong(p.K / 2)) : nullptr;
    device const uchar* row_s = (global_row < p.N) ? (scale_fp8 + ulong(global_row) * ulong(num_groups)) : nullptr;
    threadgroup bfloat* dst = s_w + row_idx * NK + sub_grp * 16;

    for (int loop_k = 0; loop_k < p.K; loop_k += NK) {
        if (row_w != nullptr) {
            int g = (loop_k >> 4) + sub_grp;
            float sv = imp_fp8_e4m3_to_fp32(row_s[g]);
            device const uchar* gw = row_w + g * 8;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float2 w2 = imp_fp4_byte_to_fp32x2(gw[b]) * sv;
                dst[b * 2 + 0] = bfloat(w2.x);
                dst[b * 2 + 1] = bfloat(w2.y);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = 0.0bf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int kExt = min(NK, p.K - loop_k);
        auto tWv = tensor(s_w, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK}));
        auto tAv = tensor(ptrA + loop_k, dextents<int32_t, 2>(kExt, p.M - rb), array<int, 2>({1, p.K}));
        mm.run(tAv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mult = p.scale_2 * p.alpha;
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        float v = cT[i] * mult;
        if (p.relu2 != 0) v = (v > 0.0f) ? (v * v) : 0.0f;
        cT[i] = v;
    }

    if (p.out_is_f32 != 0) {
        device float* dstC = (device float*)out + ulong(rb) * ulong(p.N) + ulong(ra);
        auto tC = tensor(dstC, dextents<int32_t, 2>(p.N - ra, p.M - rb), array<int, 2>({1, p.N}));
        if (p.residual != 0) {
            auto oldT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
            oldT.load(tC);
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) cT[i] += oldT[i];
        }
        cT.store(tC);
    } else {
        device bfloat* dstC = (device bfloat*)out + ulong(rb) * ulong(p.N) + ulong(ra);
        auto tC = tensor(dstC, dextents<int32_t, 2>(p.N - ra, p.M - rb), array<int, 2>({1, p.N}));
        auto outT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tW), bfloat>();
        if (p.residual != 0) {
            outT.load(tC);
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) outT[i] = bfloat(cT[i] + float(outT[i]));
        } else {
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); ++i) outT[i] = bfloat(cT[i]);
        }
        outT.store(tC);
    }
}

// Q8_0 (34-byte block: fp16 d + int8[32] qs) GEMV / Batch GEMM
kernel void imp_gemm_q8_0_batch_kernel(
    device void*                 out    [[buffer(0)]],
    device const ushort*         vec    [[buffer(1)]],
    device const uchar*          weight [[buffer(2)]],
    constant ImpQuantGemmParams& p      [[buffer(3)]],
    uint2 tgpig                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int n_blocks = p.K / 32;
    device const uchar* row_w = weight + (ulong)row * (ulong)n_blocks * 34ul;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = (int)lane; b < n_blocks; b += 32) {
        device const uchar* blk = row_w + (ulong)b * 34ul;
        float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
        device const char* qs = (device const char*)(blk + 2);
        int col_base = b * 32;
        for (int i = 0; i < 32; ++i) {
            float w = (float)qs[i] * d;
            for (int t = 0; t < active_m; ++t) {
                acc[t] += w * imp_bf16_to_fp32(vec[(ulong)(m_base + t) * (ulong)p.K + (ulong)(col_base + i)]);
            }
        }
    }
    for (int t = 0; t < active_m; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (p.out_is_f32 != 0) {
                device float* out_f = (device float*)out;
                if (p.residual != 0) v += out_f[o_idx];
                out_f[o_idx] = v;
            } else {
                device ushort* out_bf = (device ushort*)out;
                if (p.residual != 0) v += imp_bf16_to_fp32(out_bf[o_idx]);
                out_bf[o_idx] = imp_fp32_to_bf16(v);
            }
        }
    }
}

// IQ2_XXS (66-byte block: fp16 d + uint16[32] qs) GEMV / Batch GEMM (+ optional SwiGLU or ReLU2 or Scaled Residual)
kernel void imp_gemm_iq2_xxs_batch_kernel(
    device ushort*               out       [[buffer(0)]],
    device const ushort*         vec       [[buffer(1)]],
    device const uchar*          weight    [[buffer(2)]],
    device const uchar*          up_weight [[buffer(3)]],
    constant ImpQuantGemmParams& p         [[buffer(4)]],
    constant int&                is_swiglu [[buffer(5)]],
    uint2 tgpig                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int m_base = (int)(tgpig.y * 8u);
    if (row >= p.N || m_base >= p.M) return;

    int active_m = min(8, p.M - m_base);
    int n_blocks = p.K / 256;
    device const uchar* row_w  = weight    + (ulong)row * (ulong)n_blocks * 66ul;
    device const uchar* urow_w = up_weight + (ulong)row * (ulong)n_blocks * 66ul;

    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);

    float sums_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sums_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < n_blocks; ++b) {
        device const uchar* blk1 = row_w + (ulong)b * 66ul;
        float d1 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk1));
        device const uchar* qs1 = blk1 + 2;

        device const uchar* blk3 = (is_swiglu != 0) ? (urow_w + (ulong)b * 66ul) : nullptr;
        float d3 = (is_swiglu != 0) ? imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk3)) : 0.0f;
        device const uchar* qs3 = (is_swiglu != 0) ? (blk3 + 2) : nullptr;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint aux0_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 0);
            uint aux1_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 4);
            float db1 = d1 * (0.5f + (float)(aux1_1 >> 28)) * 0.25f;
            ulong gv1 = qf4_iq2xxs_grid[(aux0_1 >> (8u * l)) & 0xFFu];
            uchar sv1 = imp_ksigns_iq2xs[(aux1_1 >> (7u * l)) & 0x7Fu];
            float w1 = db1 * (float)((gv1 >> (8u * j)) & 0xFFul) * ((sv1 & kmask) ? -1.0f : 1.0f);

            float w3 = 0.0f;
            if (is_swiglu != 0) {
                uint aux0_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 0);
                uint aux1_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 4);
                float db3 = d3 * (0.5f + (float)(aux1_3 >> 28)) * 0.25f;
                ulong gv3 = qf4_iq2xxs_grid[(aux0_3 >> (8u * l)) & 0xFFu];
                uchar sv3 = imp_ksigns_iq2xs[(aux1_3 >> (7u * l)) & 0x7Fu];
                w3 = db3 * (float)((gv3 >> (8u * j)) & 0xFFul) * ((sv3 & kmask) ? -1.0f : 1.0f);
            }

            int col_idx = (b << 8) + (ib32 << 5) + (int)lane;
            for (int t = 0; t < active_m; ++t) {
                float a = imp_bf16_to_fp32(vec[(ulong)(m_base + t) * (ulong)p.K + (ulong)col_idx]);
                sums_g[t] += w1 * a;
                if (is_swiglu != 0) sums_u[t] += w3 * a;
            }
        }
    }

    for (int t = 0; t < active_m; ++t) {
        float g = simd_sum(sums_g[t]);
        float u = (is_swiglu != 0) ? simd_sum(sums_u[t]) : 0.0f;
        if (lane == 0u) {
            ulong o_idx = (ulong)(m_base + t) * (ulong)p.N + (ulong)row;
            if (is_swiglu != 0) {
                if (p.swiglu_limit > 0.0f) {
                    g = min(g, p.swiglu_limit);
                    u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
                }
                float silu_g = g / (1.0f + exp(-g));
                out[o_idx] = imp_fp32_to_bf16(silu_g * u);
            } else {
                float val = g * p.alpha;
                if (p.relu2 != 0) val = (val > 0.0f) ? (val * val) : 0.0f;
                if (p.residual != 0) val += imp_bf16_to_fp32(out[o_idx]);
                out[o_idx] = imp_fp32_to_bf16(val);
            }
        }
    }
}

// Q2_K (84-byte block) GEMV
kernel void imp_gemv_q2_k_kernel(
    device ushort*       out    [[buffer(0)]],
    device const ushort* vec    [[buffer(1)]],
    device const uchar*  weight [[buffer(2)]],
    constant int&        N      [[buffer(3)]],
    constant int&        K      [[buffer(4)]],
    uint  tgpig                 [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig * 8u + warp);
    if (row >= N) return;

    int n_blocks = K / 256;
    device const uchar* row_w = weight + (ulong)row * (ulong)n_blocks * 84ul;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        device const uchar* blk = row_w + (ulong)b * 84ul;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16;
        float d    = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 80));
        float dmin = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 82));

        for (int iter = 0; iter < 8; ++iter) {
            int idx = (iter << 5) + (int)lane;
            int group = idx >> 4;
            int l = idx & 15;
            int q_base = ((group >> 3) << 5) + ((group & 1) << 4);
            int shift = ((group >> 1) & 3) << 1;
            uchar q = (qs[q_base + l] >> shift) & 0x03u;
            uchar sc = scales[group];
            float dl = d * (float)(sc & 0x0Fu);
            float ml = dmin * (float)(sc >> 4);
            float w = dl * (float)q - ml;
            sum += w * imp_bf16_to_fp32(vec[(b << 8) + idx]);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        out[row] = imp_fp32_to_bf16(sum);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  3. Nemotron Mamba-2 SSM Kernels (Single-Step & Sequential Batch + Slot Saves)
// ════════════════════════════════════════════════════════════════════════════════

struct ImpMamba2Params {
    int num_heads;
    int head_dim;
    int intermediate_size;
    int conv_channels;
    int in_proj_stride;
    int in_proj_offset;
    int dt_offset;
    int group_size;
    int M;
    float eps;
    int has_conv_bias;
    int has_D;
    int has_dt_bias;
    int has_norm_w;
    int has_slot0;
    int has_slot1;
    int has_slot2;
};

kernel void imp_mamba2_conv_batch_kernel(
    device ushort*             conv_out_batch [[buffer(0)]],
    device const ushort*       in_proj_batch  [[buffer(1)]],
    device const ushort*       conv1d_w       [[buffer(2)]],
    device const ushort*       conv1d_b       [[buffer(3)]],
    device ushort*             conv_state     [[buffer(4)]],
    device ushort*             slot0          [[buffer(5)]],
    device ushort*             slot1          [[buffer(6)]],
    device ushort*             slot2          [[buffer(7)]],
    constant ImpMamba2Params&  p              [[buffer(8)]],
    uint gid                                  [[thread_position_in_grid]])
{
    int c = (int)gid;
    if (c >= p.conv_channels) return;

    device ushort* cs = conv_state + (ulong)c * 4ul;
    device const ushort* cw = conv1d_w + (ulong)c * 4ul;

    float s0 = imp_bf16_to_fp32(cs[0]);
    float s1 = imp_bf16_to_fp32(cs[1]);
    float s2 = imp_bf16_to_fp32(cs[2]);
    float s3 = imp_bf16_to_fp32(cs[3]);

    float w0 = imp_bf16_to_fp32(cw[0]);
    float w1 = imp_bf16_to_fp32(cw[1]);
    float w2 = imp_bf16_to_fp32(cw[2]);
    float w3 = imp_bf16_to_fp32(cw[3]);
    float b  = (p.has_conv_bias != 0) ? imp_bf16_to_fp32(conv1d_b[c]) : 0.0f;

    for (int m = 0; m < p.M; ++m) {
        device const ushort* in_p = in_proj_batch + (ulong)m * (ulong)p.in_proj_stride;
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = imp_bf16_to_fp32(in_p[p.in_proj_offset + c]);

        float val = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + b;
        float silu_val = val / (1.0f + exp(-val));
        conv_out_batch[(ulong)m * (ulong)p.conv_channels + (ulong)c] = imp_fp32_to_bf16(silu_val);

        if (m == 0 && p.has_slot0 != 0) {
            device ushort* cs0 = slot0 + (ulong)c * 4ul;
            cs0[0] = imp_fp32_to_bf16(s0); cs0[1] = imp_fp32_to_bf16(s1);
            cs0[2] = imp_fp32_to_bf16(s2); cs0[3] = imp_fp32_to_bf16(s3);
        }
        if (m == 1 && p.has_slot1 != 0) {
            device ushort* cs1 = slot1 + (ulong)c * 4ul;
            cs1[0] = imp_fp32_to_bf16(s0); cs1[1] = imp_fp32_to_bf16(s1);
            cs1[2] = imp_fp32_to_bf16(s2); cs1[3] = imp_fp32_to_bf16(s3);
        }
        if (m == 2 && p.has_slot2 != 0) {
            device ushort* cs2 = slot2 + (ulong)c * 4ul;
            cs2[0] = imp_fp32_to_bf16(s0); cs2[1] = imp_fp32_to_bf16(s1);
            cs2[2] = imp_fp32_to_bf16(s2); cs2[3] = imp_fp32_to_bf16(s3);
        }
    }

    cs[0] = imp_fp32_to_bf16(s0);
    cs[1] = imp_fp32_to_bf16(s1);
    cs[2] = imp_fp32_to_bf16(s2);
    cs[3] = imp_fp32_to_bf16(s3);
}

kernel void imp_mamba2_ssm_step_batch_kernel(
    device float*              temp_out_batch [[buffer(0)]],
    device const ushort*       conv_out_batch [[buffer(1)]],
    device const ushort*       in_proj_batch  [[buffer(2)]],
    device const ushort*       A_log          [[buffer(3)]],
    device const ushort*       D              [[buffer(4)]],
    device const ushort*       dt_bias        [[buffer(5)]],
    device float*              ssm_state      [[buffer(6)]],
    device float*              slot0          [[buffer(7)]],
    device float*              slot1          [[buffer(8)]],
    device float*              slot2          [[buffer(9)]],
    constant ImpMamba2Params&  p              [[buffer(10)]],
    uint tgpig                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]])
{
    int h = (int)tgpig;
    if (h >= p.num_heads) return;

    threadgroup float s_B[128];
    threadgroup float s_C[128];
    threadgroup float s_dt_val;
    threadgroup float s_dA;
    threadgroup float s_D;

    int heads_per_group = max(1, p.num_heads / 8);
    int group = h / heads_per_group;

    // Fast register-resident path when head_dim <= 64 (standard Nemotron head_dim = 64, 64 threads/tg)
    if (p.head_dim <= 64) {
        int pid = (int)tid;
        bool active = (pid < p.head_dim);
        device float* state_row = ssm_state + (ulong)(h * p.head_dim + min(pid, p.head_dim - 1)) * 128ul;
        float r_state[128];
        if (active) {
            for (int n = 0; n < 128; ++n) r_state[n] = state_row[n];
        }

        for (int m = 0; m < p.M; ++m) {
            device const ushort* conv_out = conv_out_batch + (ulong)m * (ulong)p.conv_channels;
            device const ushort* in_proj  = in_proj_batch  + (ulong)m * (ulong)p.in_proj_stride;
            device float*        temp_out = temp_out_batch + (ulong)m * (ulong)p.intermediate_size;

            for (int idx = (int)tid; idx < 128; idx += 64) {
                s_B[idx] = imp_bf16_to_fp32(conv_out[p.intermediate_size + group * 128 + idx]);
                s_C[idx] = imp_bf16_to_fp32(conv_out[p.intermediate_size + 1024 + group * 128 + idx]);
            }
            if (tid == 0u) {
                float raw_dt = imp_bf16_to_fp32(in_proj[p.dt_offset + h])
                             + ((p.has_dt_bias != 0) ? imp_bf16_to_fp32(dt_bias[h]) : 0.0f);
                float dt_val = (raw_dt > 20.0f) ? raw_dt : ((raw_dt < -20.0f) ? exp(raw_dt) : log(1.0f + exp(raw_dt)));
                s_dt_val = dt_val;
                float a_log = imp_bf16_to_fp32(A_log[h]);
                s_dA = exp(-exp(a_log) * dt_val);
                s_D = (p.has_D != 0) ? imp_bf16_to_fp32(D[h]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                float x_p = imp_bf16_to_fp32(conv_out[h * p.head_dim + pid]);
                float dt_val = s_dt_val;
                float dA = s_dA;
                float y_p = x_p * s_D;
                float x_dt = x_p * dt_val;

                for (int n = 0; n < 128; ++n) {
                    float s = r_state[n] * dA + x_dt * s_B[n];
                    r_state[n] = s;
                    y_p += s * s_C[n];
                }

                if (m == 0 && p.has_slot0 != 0) {
                    device float* s0_row = slot0 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s0_row[n] = r_state[n];
                }
                if (m == 1 && p.has_slot1 != 0) {
                    device float* s1_row = slot1 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s1_row[n] = r_state[n];
                }
                if (m == 2 && p.has_slot2 != 0) {
                    device float* s2_row = slot2 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s2_row[n] = r_state[n];
                }

                float z_p = imp_bf16_to_fp32(in_proj[h * p.head_dim + pid]);
                float silu_z = z_p / (1.0f + exp(-z_p));
                temp_out[h * p.head_dim + pid] = y_p * silu_z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            for (int n = 0; n < 128; ++n) state_row[n] = r_state[n];
        }
    } else {
        for (int m = 0; m < p.M; ++m) {
            device const ushort* conv_out = conv_out_batch + (ulong)m * (ulong)p.conv_channels;
            device const ushort* in_proj  = in_proj_batch  + (ulong)m * (ulong)p.in_proj_stride;
            device float*        temp_out = temp_out_batch + (ulong)m * (ulong)p.intermediate_size;

            for (int idx = (int)tid; idx < 128; idx += 64) {
                s_B[idx] = imp_bf16_to_fp32(conv_out[p.intermediate_size + group * 128 + idx]);
                s_C[idx] = imp_bf16_to_fp32(conv_out[p.intermediate_size + 1024 + group * 128 + idx]);
            }
            if (tid == 0u) {
                float raw_dt = imp_bf16_to_fp32(in_proj[p.dt_offset + h])
                             + ((p.has_dt_bias != 0) ? imp_bf16_to_fp32(dt_bias[h]) : 0.0f);
                float dt_val = (raw_dt > 20.0f) ? raw_dt : ((raw_dt < -20.0f) ? exp(raw_dt) : log(1.0f + exp(raw_dt)));
                s_dt_val = dt_val;
                float a_log = imp_bf16_to_fp32(A_log[h]);
                s_dA = exp(-exp(a_log) * dt_val);
                s_D = (p.has_D != 0) ? imp_bf16_to_fp32(D[h]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int pid = (int)tid; pid < p.head_dim; pid += 64) {
                device float* state_row = ssm_state + (ulong)(h * p.head_dim + pid) * 128ul;
                float x_p = imp_bf16_to_fp32(conv_out[h * p.head_dim + pid]);
                float y_p = x_p * s_D;
                float x_dt = x_p * s_dt_val;
                float dA = s_dA;
                for (int n = 0; n < 128; ++n) {
                    float s = state_row[n] * dA + x_dt * s_B[n];
                    state_row[n] = s;
                    y_p += s * s_C[n];
                }
                if (m == 0 && p.has_slot0 != 0) {
                    device float* s0_row = slot0 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s0_row[n] = state_row[n];
                }
                if (m == 1 && p.has_slot1 != 0) {
                    device float* s1_row = slot1 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s1_row[n] = state_row[n];
                }
                if (m == 2 && p.has_slot2 != 0) {
                    device float* s2_row = slot2 + (ulong)(h * p.head_dim + pid) * 128ul;
                    for (int n = 0; n < 128; ++n) s2_row[n] = state_row[n];
                }
                float z_p = imp_bf16_to_fp32(in_proj[h * p.head_dim + pid]);
                temp_out[h * p.head_dim + pid] = y_p * (z_p / (1.0f + exp(-z_p)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void imp_mamba2_group_norm_batch_kernel(
    device ushort*             ssm_out_batch  [[buffer(0)]],
    device const float*        temp_out_batch [[buffer(1)]],
    device const ushort*       norm_w         [[buffer(2)]],
    constant ImpMamba2Params&  p              [[buffer(3)]],
    uint2 tgpig                               [[threadgroup_position_in_grid]],
    uint  tid                                 [[thread_index_in_threadgroup]])
{
    int g = (int)tgpig.x;
    int m = (int)tgpig.y;
    if (g >= 8 || m >= p.M) return;

    device const float* g_in = temp_out_batch + (ulong)m * (ulong)p.intermediate_size + (ulong)(g * p.group_size);
    float sum_sq = 0.0f;
    for (int i = (int)tid; i < p.group_size; i += 256) {
        float v = g_in[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float s_warp_sums[8];
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) s_warp_sums[warp] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total_sq = 0.0f;
        for (int w = 0; w < 8; ++w) total_sq += s_warp_sums[w];
        s_warp_sums[0] = rsqrt(total_sq / (float)p.group_size + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rscale = s_warp_sums[0];
    for (int i = (int)tid; i < p.group_size; i += 256) {
        int idx = g * p.group_size + i;
        float w = (p.has_norm_w != 0) ? imp_bf16_to_fp32(norm_w[idx]) : 1.0f;
        ssm_out_batch[(ulong)m * (ulong)p.intermediate_size + (ulong)idx] = imp_fp32_to_bf16(g_in[i] * rscale * w);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  4. MoE Gating, Binning, Frequency Tracking & Routed Expert Kernels
// ════════════════════════════════════════════════════════════════════════════════

// mode == 0: sigmoid + bias (Nemotron / DeepSeek V3 moe_route_top6_from_bf16)
// mode == 1: temperature + SqrtSoftplus + bias (DeepSeek-V4.1)
kernel void imp_moe_route_top6_bf16_batch_kernel(
    device int*          topk_ids      [[buffer(0)]],
    device float*        topk_weights  [[buffer(1)]],
    device const ushort* scores_bf16   [[buffer(2)]],
    device const float*  gate_bias     [[buffer(3)]],
    constant int&        n_experts     [[buffer(4)]],
    constant int&        top_k         [[buffer(5)]],
    constant float&      routed_scale  [[buffer(6)]],
    constant float&      temperature   [[buffer(7)]],
    constant int&        has_bias      [[buffer(8)]],
    constant int&        mode          [[buffer(9)]],
    uint tgpig                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    threadgroup float s_probs[512];
    threadgroup float s_scores[512];
    threadgroup int   s_indices[512];

    int t = (int)tgpig;
    device const ushort* tok_scores = scores_bf16 + (ulong)t * (ulong)n_experts;
    device int*   tok_ids     = topk_ids     + (ulong)t * (ulong)top_k;
    device float* tok_weights = topk_weights + (ulong)t * (ulong)top_k;
    float inv_temp = (temperature > 1e-5f) ? (1.0f / temperature) : 1.0f;

    int cap_exp = min(n_experts, 512);
    for (int i = (int)tid; i < cap_exp; i += 256) {
        float raw = imp_bf16_to_fp32(tok_scores[i]);
        float score = 0.0f;
        if (mode == 1) {
            raw *= inv_temp;
            float sp = (raw > 20.0f) ? raw : log(1.0f + exp(raw));
            score = sqrt(max(0.0f, sp));
        } else {
            score = (raw < -80.0f) ? 0.0f : ((raw > 80.0f) ? 1.0f : (1.0f / (1.0f + exp(-raw))));
        }
        s_probs[i]   = score;
        s_scores[i]  = score + ((has_bias != 0) ? gate_bias[i] : 0.0f);
        s_indices[i] = i;
    }
    for (int i = cap_exp + (int)tid; i < 512; i += 256) {
        s_probs[i]   = 0.0f;
        s_scores[i]  = -1e38f;
        s_indices[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (int i = 0; i < top_k; ++i) {
            int max_idx = i;
            float max_val = s_scores[i];
            for (int j = i + 1; j < cap_exp; ++j) {
                if (s_scores[j] > max_val) {
                    max_val = s_scores[j];
                    max_idx = j;
                }
            }
            float ts = s_scores[i]; s_scores[i] = s_scores[max_idx]; s_scores[max_idx] = ts;
            float tp = s_probs[i];  s_probs[i]  = s_probs[max_idx];  s_probs[max_idx]  = tp;
            int   ti = s_indices[i]; s_indices[i] = s_indices[max_idx]; s_indices[max_idx] = ti;
        }
        float weight_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) weight_sum += s_probs[k];
        float min_sum = (mode == 1) ? 1e-6f : 6.103515625e-5f;
        if (weight_sum < min_sum) weight_sum = min_sum;
        for (int k = 0; k < top_k; ++k) {
            tok_ids[k]     = s_indices[k];
            tok_weights[k] = (s_probs[k] / weight_sum) * routed_scale;
        }
    }
}

kernel void imp_moe_route_hash_batch_kernel(
    device int*         topk_ids      [[buffer(0)]],
    device float*       topk_weights  [[buffer(1)]],
    device const long*  tid2eid_table [[buffer(2)]],
    device const int*   d_tokens      [[buffer(3)]],
    constant int&       M             [[buffer(4)]],
    constant int&       top_k         [[buffer(5)]],
    constant float&     routed_scale  [[buffer(6)]],
    constant int&       scalar_tok    [[buffer(7)]],
    constant int&       use_dev_tok   [[buffer(8)]],
    constant int&       has_table     [[buffer(9)]],
    uint gid                          [[thread_position_in_grid]])
{
    int t = (int)gid;
    if (t >= M) return;
    int tok = (use_dev_tok != 0) ? d_tokens[t] : scalar_tok;
    float w = routed_scale / (float)top_k;
    device const long* eid_ptr = (has_table != 0) ? (tid2eid_table + (ulong)tok * (ulong)top_k) : nullptr;
    for (int k = 0; k < top_k; ++k) {
        topk_ids[(ulong)t * (ulong)top_k + (ulong)k] = (has_table != 0) ? (int)eid_ptr[k] : -1;
        topk_weights[(ulong)t * (ulong)top_k + (ulong)k] = w;
    }
}

kernel void imp_accumulate_expert_freq_batch_kernel(
    device atomic_uint* expert_counts [[buffer(0)]],
    device const int*   topk_idx      [[buffer(1)]],
    constant int&       total_picks   [[buffer(2)]],
    constant int&       layer_id      [[buffer(3)]],
    constant int&       stride        [[buffer(4)]],
    constant int&       n_experts     [[buffer(5)]],
    uint gid                          [[thread_position_in_grid]])
{
    if ((int)gid >= total_picks) return;
    int eid = topk_idx[gid];
    if (eid >= 0 && eid < n_experts) {
        atomic_fetch_add_explicit(&expert_counts[(ulong)layer_id * (ulong)stride + (ulong)eid], 1u, memory_order_relaxed);
    }
}

kernel void imp_moe_bin_tokens_kernel(
    device int*       expert_offsets       [[buffer(0)]],
    device int*       expert_token_indices [[buffer(1)]],
    device int*       expert_token_slots   [[buffer(2)]],
    device const int* topk_ids             [[buffer(3)]],
    constant int&     total_selections     [[buffer(4)]],
    constant int&     top_k                [[buffer(5)]],
    constant int&     n_experts            [[buffer(6)]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    threadgroup atomic_int counts[512];
    threadgroup int        offsets[513];
    threadgroup atomic_int cur_pos[512];

    int cap_exp = min(n_experts, 512);
    for (int i = (int)tid; i < cap_exp; i += 256) {
        atomic_store_explicit(&counts[i], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < total_selections; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < cap_exp) {
            atomic_fetch_add_explicit(&counts[eid], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int sum = 0;
        offsets[0] = 0;
        for (int e = 0; e < cap_exp; ++e) {
            int c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cur_pos[e], sum, memory_order_relaxed);
            sum += c;
            offsets[e + 1] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i <= cap_exp; i += 256) {
        expert_offsets[i] = offsets[i];
    }

    for (int i = (int)tid; i < total_selections; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < cap_exp) {
            int pos = atomic_fetch_add_explicit(&cur_pos[eid], 1, memory_order_relaxed);
            expert_token_indices[pos] = i / top_k;
            expert_token_slots[pos]   = i % top_k;
        }
    }
}

struct ImpNemotronMoEParams {
    int M;
    int N;
    int K;
    int top_k;
    int n_experts;
    int has_scales;
    int has_weights;
    ulong up_s_offset;
    ulong down_w_offset;
    ulong down_s_offset;
};

// Unbinned Nemotron NVFP4 Up + ReLU2
kernel void imp_moe_nemotron_up_relu2_batch_kernel(
    device ushort*                  gate_out      [[buffer(0)]],
    device const ushort*            hidden_in     [[buffer(1)]],
    device const int*               topk_ids      [[buffer(2)]],
    constant ImpGpuPtr*             expert_ptrs   [[buffer(3)]],
    device const float*             expert_scales [[buffer(4)]],
    constant ImpNemotronMoEParams&  p             [[buffer(5)]],
    uint3 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    // 128 threads = 4 warps -> 4 rows per tg
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int k   = (int)tgpig.y;
    int m   = (int)tgpig.z;
    if (row >= p.N || k >= p.top_k || m >= p.M) return;

    ulong out_idx = ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.N + (ulong)row;
    int eid = topk_ids[m * p.top_k + k];
    if (eid < 0 || eid >= p.n_experts || expert_ptrs[eid].p == nullptr) {
        if (lane == 0u) gate_out[out_idx] = 0u;
        return;
    }

    device const uchar* exp_ptr = expert_ptrs[eid].p;
    device const uchar* up_w = exp_ptr;
    device const uchar* up_s = exp_ptr + ((p.up_s_offset > 0ul) ? p.up_s_offset : ((ulong)p.N * (ulong)(p.K / 2)));
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 0] : 1.0f;

    int num_groups = p.K / 16;
    device const uchar*  row_w = up_w + (ulong)row * (ulong)(p.K / 2);
    device const uchar*  row_s = up_s + (ulong)row * (ulong)num_groups;
    device const ushort* vec   = hidden_in + (ulong)m * (ulong)p.K;

    float acc = 0.0f;
    for (int g = (int)lane; g < num_groups; g += 32) {
        float s_val = imp_fp8_e4m3_to_fp32(row_s[g]);
        device const uchar* gw = row_w + g * 8;
        device const ushort* gv = vec + g * 16;
        float gdot = 0.0f;
        for (int b = 0; b < 8; ++b) {
            float2 w2 = imp_fp4_byte_to_fp32x2(gw[b]);
            gdot += w2.x * imp_bf16_to_fp32(gv[b * 2 + 0]) + w2.y * imp_bf16_to_fp32(gv[b * 2 + 1]);
        }
        acc += gdot * s_val;
    }
    acc = simd_sum(acc) * scale_2;
    if (lane == 0u) {
        float r2 = (acc > 0.0f) ? (acc * acc) : 0.0f;
        gate_out[out_idx] = imp_fp32_to_bf16(r2);
    }
}

// Binned Nemotron NVFP4 Up + ReLU2
kernel void imp_moe_nemotron_binned_up_relu2_batch_kernel(
    device ushort*                  gate_out             [[buffer(0)]],
    device const ushort*            hidden_in            [[buffer(1)]],
    device const int*               expert_offsets       [[buffer(2)]],
    device const int*               expert_token_indices [[buffer(3)]],
    device const int*               expert_token_slots   [[buffer(4)]],
    constant ImpGpuPtr*             expert_ptrs          [[buffer(5)]],
    device const float*             expert_scales        [[buffer(6)]],
    constant ImpNemotronMoEParams&  p                    [[buffer(7)]],
    uint2 tgpig                                          [[threadgroup_position_in_grid]],
    uint  tid                                            [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int eid = (int)tgpig.y;
    if (row >= p.N || eid >= p.n_experts) return;

    int start_idx = expert_offsets[eid];
    int end_idx   = expert_offsets[eid + 1];
    int num_toks  = end_idx - start_idx;
    if (num_toks <= 0 || expert_ptrs[eid].p == nullptr) return;

    device const uchar* exp_ptr = expert_ptrs[eid].p;
    device const uchar* up_w = exp_ptr;
    device const uchar* up_s = exp_ptr + ((p.up_s_offset > 0ul) ? p.up_s_offset : ((ulong)p.N * (ulong)(p.K / 2)));
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 0] : 1.0f;

    int num_groups = p.K / 16;
    device const uchar* row_w = up_w + (ulong)row * (ulong)(p.K / 2);
    device const uchar* row_s = up_s + (ulong)row * (ulong)num_groups;

    for (int t_base = 0; t_base < num_toks; t_base += 8) {
        int active_t = min(8, num_toks - t_base);
        int tok_m[8];
        int tok_k[8];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < active_t; ++i) {
            tok_m[i] = expert_token_indices[start_idx + t_base + i];
            tok_k[i] = expert_token_slots[start_idx + t_base + i];
        }

        for (int g = (int)lane; g < num_groups; g += 32) {
            float s_val = imp_fp8_e4m3_to_fp32(row_s[g]);
            device const uchar* gw = row_w + g * 8;
            int a_off = g * 16;
            for (int b = 0; b < 8; ++b) {
                float2 w2 = imp_fp4_byte_to_fp32x2(gw[b]) * s_val;
                for (int i = 0; i < active_t; ++i) {
                    device const ushort* gv = hidden_in + (ulong)tok_m[i] * (ulong)p.K + (ulong)(a_off + b * 2);
                    acc[i] += w2.x * imp_bf16_to_fp32(gv[0]) + w2.y * imp_bf16_to_fp32(gv[1]);
                }
            }
        }
        for (int i = 0; i < active_t; ++i) {
            float r = simd_sum(acc[i]) * scale_2;
            if (lane == 0u) {
                float r2 = (r > 0.0f) ? (r * r) : 0.0f;
                gate_out[((ulong)tok_m[i] * (ulong)p.top_k + (ulong)tok_k[i]) * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(r2);
            }
        }
    }
}

// Unbinned Nemotron NVFP4 Down + Scaled Residual
kernel void imp_moe_nemotron_down_scaled_residual_batch_kernel(
    device ushort*                  hidden_out    [[buffer(0)]],
    device const ushort*            gate_in       [[buffer(1)]],
    device const int*               topk_ids      [[buffer(2)]],
    device const float*             topk_weights  [[buffer(3)]],
    constant ImpGpuPtr*             expert_ptrs   [[buffer(4)]],
    device const float*             expert_scales [[buffer(5)]],
    constant ImpNemotronMoEParams&  p             [[buffer(6)]],
    uint2 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int m   = (int)tgpig.y;
    if (row >= p.N || m >= p.M) return;

    int num_groups = p.K / 16;
    float total_acc = 0.0f;

    for (int k = 0; k < p.top_k; ++k) {
        int eid = topk_ids[m * p.top_k + k];
        float w_k = (p.has_weights != 0) ? topk_weights[m * p.top_k + k] : 1.0f;
        if (eid < 0 || eid >= p.n_experts || w_k == 0.0f || expert_ptrs[eid].p == nullptr) continue;

        device const uchar* exp_ptr = expert_ptrs[eid].p;
        device const uchar* down_w = exp_ptr + p.down_w_offset;
        device const uchar* down_s = exp_ptr + p.down_s_offset;
        float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 1] : 1.0f;

        device const uchar*  row_w = down_w + (ulong)row * (ulong)(p.K / 2);
        device const uchar*  row_s = down_s + (ulong)row * (ulong)num_groups;
        device const ushort* vec   = gate_in + ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.K;

        float acc = 0.0f;
        for (int g = (int)lane; g < num_groups; g += 32) {
            float s_val = imp_fp8_e4m3_to_fp32(row_s[g]);
            device const uchar* gw = row_w + g * 8;
            device const ushort* gv = vec + g * 16;
            float gdot = 0.0f;
            for (int b = 0; b < 8; ++b) {
                float2 w2 = imp_fp4_byte_to_fp32x2(gw[b]);
                gdot += w2.x * imp_bf16_to_fp32(gv[b * 2 + 0]) + w2.y * imp_bf16_to_fp32(gv[b * 2 + 1]);
            }
            acc += gdot * s_val;
        }
        acc = simd_sum(acc);
        if (lane == 0u) total_acc += acc * (scale_2 * w_k);
    }

    if (lane == 0u) {
        ulong h_idx = (ulong)m * (ulong)p.N + (ulong)row;
        hidden_out[h_idx] = imp_fp32_to_bf16(imp_bf16_to_fp32(hidden_out[h_idx]) + total_acc);
    }
}

// Binned Nemotron NVFP4 Down + Atomic BF16 Scaled Residual (2 rows per warp)
kernel void imp_moe_nemotron_binned_down_scaled_residual_batch_kernel(
    device atomic_uint*             hidden_out_u32       [[buffer(0)]],
    device const ushort*            gate_in              [[buffer(1)]],
    device const float*             topk_weights         [[buffer(2)]],
    device const int*               expert_offsets       [[buffer(3)]],
    device const int*               expert_token_indices [[buffer(4)]],
    device const int*               expert_token_slots   [[buffer(5)]],
    constant ImpGpuPtr*             expert_ptrs          [[buffer(6)]],
    device const float*             expert_scales        [[buffer(7)]],
    constant ImpNemotronMoEParams&  p                    [[buffer(8)]],
    constant ulong&                 out_elem_offset      [[buffer(9)]],
    uint2 tgpig                                          [[threadgroup_position_in_grid]],
    uint  tid                                            [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int r = (int)(tgpig.x * 4u + warp);
    int row0 = r * 2;
    int row1 = row0 + 1;
    int eid  = (int)tgpig.y;
    if (row0 >= p.N || eid >= p.n_experts) return;

    int start_idx = expert_offsets[eid];
    int end_idx   = expert_offsets[eid + 1];
    int num_toks  = end_idx - start_idx;
    if (num_toks <= 0 || expert_ptrs[eid].p == nullptr) return;

    device const uchar* exp_ptr = expert_ptrs[eid].p;
    device const uchar* down_w = exp_ptr + p.down_w_offset;
    device const uchar* down_s = exp_ptr + p.down_s_offset;
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 1] : 1.0f;

    int num_groups = p.K / 16;
    device const uchar* row0_w = down_w + (ulong)row0 * (ulong)(p.K / 2);
    device const uchar* row0_s = down_s + (ulong)row0 * (ulong)num_groups;
    device const uchar* row1_w = (row1 < p.N) ? (down_w + (ulong)row1 * (ulong)(p.K / 2)) : row0_w;
    device const uchar* row1_s = (row1 < p.N) ? (down_s + (ulong)row1 * (ulong)num_groups) : row0_s;

    for (int t_base = 0; t_base < num_toks; t_base += 8) {
        int active_t = min(8, num_toks - t_base);
        int tok_m[8];
        int tok_k[8];
        float sw[8];
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < active_t; ++i) {
            int m = expert_token_indices[start_idx + t_base + i];
            int k = expert_token_slots[start_idx + t_base + i];
            tok_m[i] = m;
            tok_k[i] = k;
            sw[i] = ((p.has_weights != 0) ? topk_weights[m * p.top_k + k] : 1.0f) * scale_2;
        }

        for (int g = (int)lane; g < num_groups; g += 32) {
            float s0 = imp_fp8_e4m3_to_fp32(row0_s[g]);
            float s1 = imp_fp8_e4m3_to_fp32(row1_s[g]);
            device const uchar* gw0 = row0_w + g * 8;
            device const uchar* gw1 = row1_w + g * 8;
            int a_off = g * 16;
            for (int b = 0; b < 8; ++b) {
                float2 w0 = imp_fp4_byte_to_fp32x2(gw0[b]) * s0;
                float2 w1 = imp_fp4_byte_to_fp32x2(gw1[b]) * s1;
                for (int i = 0; i < active_t; ++i) {
                    device const ushort* gv = gate_in + ((ulong)tok_m[i] * (ulong)p.top_k + (ulong)tok_k[i]) * (ulong)p.K + (ulong)(a_off + b * 2);
                    float v0 = imp_bf16_to_fp32(gv[0]);
                    float v1 = imp_bf16_to_fp32(gv[1]);
                    acc0[i] += w0.x * v0 + w0.y * v1;
                    acc1[i] += w1.x * v0 + w1.y * v1;
                }
            }
        }

        for (int i = 0; i < active_t; ++i) {
            float r0 = simd_sum(acc0[i]);
            float r1 = simd_sum(acc1[i]);
            if (lane == 0u && sw[i] != 0.0f) {
                ulong dst_idx = out_elem_offset + (ulong)tok_m[i] * (ulong)p.N + (ulong)row0;
                if (row1 < p.N) {
                    imp_atomic_add_bf16_pair(hidden_out_u32, dst_idx, r0 * sw[i], r1 * sw[i]);
                } else {
                    imp_atomic_add_bf16(hidden_out_u32, dst_idx, r0 * sw[i]);
                }
            }
        }
    }
}

// Nemotron Bolt IQ2_XXS MoE Up + ReLU2 (M1 / unbinned)
kernel void imp_moe_iq2_xxs_up_relu2_m1_kernel(
    device ushort*                  gate_out      [[buffer(0)]],
    device const ushort*            hidden_in     [[buffer(1)]],
    device const int*               topk_ids      [[buffer(2)]],
    constant ImpGpuPtr*             expert_ptrs   [[buffer(3)]],
    device const float*             expert_scales [[buffer(4)]],
    constant ImpNemotronMoEParams&  p             [[buffer(5)]],
    uint3 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int k   = (int)tgpig.y;
    int m   = (int)tgpig.z;
    if (row >= p.N || k >= p.top_k || m >= p.M) return;

    ulong out_idx = ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.N + (ulong)row;
    int eid = topk_ids[m * p.top_k + k];
    if (eid < 0 || eid >= p.n_experts || expert_ptrs[eid].p == nullptr) {
        if (lane == 0u) gate_out[out_idx] = 0u;
        return;
    }

    int n_blocks = p.K / 256;
    device const uchar*  row_w = expert_ptrs[eid].p + (ulong)row * (ulong)n_blocks * 66ul;
    device const ushort* vec   = hidden_in + (ulong)m * (ulong)p.K;
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 0] : 1.0f;

    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        device const uchar* blk = row_w + (ulong)b * 66ul;
        float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
        device const uchar* qs = blk + 2;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint aux0 = imp_read_u32_unaligned(qs + ib32 * 8 + 0);
            uint aux1 = imp_read_u32_unaligned(qs + ib32 * 8 + 4);
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            ulong gv = qf4_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu];
            uchar sv = imp_ksigns_iq2xs[(aux1 >> (7u * l)) & 0x7Fu];
            float w = db * (float)((gv >> (8u * j)) & 0xFFul) * ((sv & kmask) ? -1.0f : 1.0f);
            acc += w * imp_bf16_to_fp32(vec[(b << 8) + (ib32 << 5) + (int)lane]);
        }
    }
    acc = simd_sum(acc) * scale_2;
    if (lane == 0u) {
        float r2 = (acc > 0.0f) ? (acc * acc) : 0.0f;
        gate_out[out_idx] = imp_fp32_to_bf16(r2);
    }
}

// Nemotron Bolt IQ2_XXS MoE Down + Scaled Residual (M1 / unbinned, accumulates across top_k with zero atomics!)
kernel void imp_moe_iq2_xxs_down_scaled_residual_m1_kernel(
    device ushort*                  hidden_out    [[buffer(0)]],
    device const ushort*            gate_in       [[buffer(1)]],
    device const int*               topk_ids      [[buffer(2)]],
    device const float*             topk_weights  [[buffer(3)]],
    constant ImpGpuPtr*             expert_ptrs   [[buffer(4)]],
    device const float*             expert_scales [[buffer(5)]],
    constant ImpNemotronMoEParams&  p             [[buffer(6)]],
    uint2 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int m   = (int)tgpig.y;
    if (row >= p.N || m >= p.M) return;

    int n_blocks = p.K / 256;
    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);
    float total_acc = 0.0f;

    for (int k = 0; k < p.top_k; ++k) {
        int eid = topk_ids[m * p.top_k + k];
        float w_k = (p.has_weights != 0) ? topk_weights[m * p.top_k + k] : 1.0f;
        if (eid < 0 || eid >= p.n_experts || w_k == 0.0f || expert_ptrs[eid].p == nullptr) continue;

        device const uchar*  row_w = expert_ptrs[eid].p + p.down_w_offset + (ulong)row * (ulong)n_blocks * 66ul;
        device const ushort* vec   = gate_in + ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.K;
        float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 1] : 1.0f;

        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            device const uchar* blk = row_w + (ulong)b * 66ul;
            float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
            device const uchar* qs = blk + 2;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint aux0 = imp_read_u32_unaligned(qs + ib32 * 8 + 0);
                uint aux1 = imp_read_u32_unaligned(qs + ib32 * 8 + 4);
                float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                ulong gv = qf4_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu];
                uchar sv = imp_ksigns_iq2xs[(aux1 >> (7u * l)) & 0x7Fu];
                float w = db * (float)((gv >> (8u * j)) & 0xFFul) * ((sv & kmask) ? -1.0f : 1.0f);
                acc += w * imp_bf16_to_fp32(vec[(b << 8) + (ib32 << 5) + (int)lane]);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) total_acc += acc * (w_k * scale_2);
    }

    if (lane == 0u) {
        ulong h_idx = (ulong)m * (ulong)p.N + (ulong)row;
        hidden_out[h_idx] = imp_fp32_to_bf16(imp_bf16_to_fp32(hidden_out[h_idx]) + total_acc);
    }
}

// Nemotron Bolt Binned IQ2_XXS MoE Up + ReLU2
kernel void imp_moe_iq2_xxs_binned_up_relu2_batch_kernel(
    device ushort*                  gate_out             [[buffer(0)]],
    device const ushort*            hidden_in            [[buffer(1)]],
    device const int*               expert_offsets       [[buffer(2)]],
    device const int*               expert_token_indices [[buffer(3)]],
    device const int*               expert_token_slots   [[buffer(4)]],
    constant ImpGpuPtr*             expert_ptrs          [[buffer(5)]],
    device const float*             expert_scales        [[buffer(6)]],
    constant ImpNemotronMoEParams&  p                    [[buffer(7)]],
    uint2 tgpig                                          [[threadgroup_position_in_grid]],
    uint  tid                                            [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 4u + warp);
    int eid = (int)tgpig.y;
    if (row >= p.N || eid >= p.n_experts) return;

    int start_idx = expert_offsets[eid];
    int end_idx   = expert_offsets[eid + 1];
    int num_toks  = end_idx - start_idx;
    if (num_toks <= 0 || expert_ptrs[eid].p == nullptr) return;

    int n_blocks = p.K / 256;
    device const uchar* row_w = expert_ptrs[eid].p + (ulong)row * (ulong)n_blocks * 66ul;
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 0] : 1.0f;
    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);

    for (int t_base = 0; t_base < num_toks; t_base += 8) {
        int active_t = min(8, num_toks - t_base);
        int tok_m[8];
        int tok_k[8];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < active_t; ++i) {
            tok_m[i] = expert_token_indices[start_idx + t_base + i];
            tok_k[i] = expert_token_slots[start_idx + t_base + i];
        }

        for (int b = 0; b < n_blocks; ++b) {
            device const uchar* blk = row_w + (ulong)b * 66ul;
            float d = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk));
            device const uchar* qs = blk + 2;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint aux0 = imp_read_u32_unaligned(qs + ib32 * 8 + 0);
                uint aux1 = imp_read_u32_unaligned(qs + ib32 * 8 + 4);
                float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                ulong gv = qf4_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu];
                uchar sv = imp_ksigns_iq2xs[(aux1 >> (7u * l)) & 0x7Fu];
                float w = db * (float)((gv >> (8u * j)) & 0xFFul) * ((sv & kmask) ? -1.0f : 1.0f);
                int col_idx = (b << 8) + (ib32 << 5) + (int)lane;
                for (int i = 0; i < active_t; ++i) {
                    acc[i] += w * imp_bf16_to_fp32(hidden_in[(ulong)tok_m[i] * (ulong)p.K + (ulong)col_idx]);
                }
            }
        }
        for (int i = 0; i < active_t; ++i) {
            float r = simd_sum(acc[i]) * scale_2;
            if (lane == 0u) {
                float r2 = (r > 0.0f) ? (r * r) : 0.0f;
                gate_out[((ulong)tok_m[i] * (ulong)p.top_k + (ulong)tok_k[i]) * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(r2);
            }
        }
    }
}

// Nemotron Bolt Binned IQ2_XXS MoE Down + Atomic BF16 Scaled Residual (2 rows per warp)
kernel void imp_moe_iq2_xxs_binned_down_scaled_residual_batch_kernel(
    device atomic_uint*             hidden_out_u32       [[buffer(0)]],
    device const ushort*            gate_in              [[buffer(1)]],
    device const float*             topk_weights         [[buffer(2)]],
    device const int*               expert_offsets       [[buffer(3)]],
    device const int*               expert_token_indices [[buffer(4)]],
    device const int*               expert_token_slots   [[buffer(5)]],
    constant ImpGpuPtr*             expert_ptrs          [[buffer(6)]],
    device const float*             expert_scales        [[buffer(7)]],
    constant ImpNemotronMoEParams&  p                    [[buffer(8)]],
    constant ulong&                 out_elem_offset      [[buffer(9)]],
    uint2 tgpig                                          [[threadgroup_position_in_grid]],
    uint  tid                                            [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int r = (int)(tgpig.x * 4u + warp);
    int row0 = r * 2;
    int row1 = row0 + 1;
    int eid  = (int)tgpig.y;
    if (row0 >= p.N || eid >= p.n_experts) return;

    int start_idx = expert_offsets[eid];
    int end_idx   = expert_offsets[eid + 1];
    int num_toks  = end_idx - start_idx;
    if (num_toks <= 0 || expert_ptrs[eid].p == nullptr) return;

    int n_blocks = p.K / 256;
    device const uchar* down_base = expert_ptrs[eid].p + p.down_w_offset;
    device const uchar* row0_w = down_base + (ulong)row0 * (ulong)n_blocks * 66ul;
    device const uchar* row1_w = (row1 < p.N) ? (down_base + (ulong)row1 * (ulong)n_blocks * 66ul) : row0_w;
    float scale_2 = (p.has_scales != 0) ? expert_scales[eid * 2 + 1] : 1.0f;

    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);

    for (int t_base = 0; t_base < num_toks; t_base += 8) {
        int active_t = min(8, num_toks - t_base);
        int tok_m[8];
        int tok_k[8];
        float sw[8];
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < active_t; ++i) {
            int m = expert_token_indices[start_idx + t_base + i];
            int k = expert_token_slots[start_idx + t_base + i];
            tok_m[i] = m;
            tok_k[i] = k;
            sw[i] = ((p.has_weights != 0) ? topk_weights[m * p.top_k + k] : 1.0f) * scale_2;
        }

        for (int b = 0; b < n_blocks; ++b) {
            device const uchar* blk0 = row0_w + (ulong)b * 66ul;
            float d0 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk0));
            device const uchar* qs0 = blk0 + 2;

            device const uchar* blk1 = row1_w + (ulong)b * 66ul;
            float d1 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk1));
            device const uchar* qs1 = blk1 + 2;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint aux0_0 = imp_read_u32_unaligned(qs0 + ib32 * 8 + 0);
                uint aux1_0 = imp_read_u32_unaligned(qs0 + ib32 * 8 + 4);
                float db0 = d0 * (0.5f + (float)(aux1_0 >> 28)) * 0.25f;
                ulong gv0 = qf4_iq2xxs_grid[(aux0_0 >> (8u * l)) & 0xFFu];
                uchar sv0 = imp_ksigns_iq2xs[(aux1_0 >> (7u * l)) & 0x7Fu];
                float w0 = db0 * (float)((gv0 >> (8u * j)) & 0xFFul) * ((sv0 & kmask) ? -1.0f : 1.0f);

                uint aux0_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 0);
                uint aux1_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 4);
                float db1 = d1 * (0.5f + (float)(aux1_1 >> 28)) * 0.25f;
                ulong gv1 = qf4_iq2xxs_grid[(aux0_1 >> (8u * l)) & 0xFFu];
                uchar sv1 = imp_ksigns_iq2xs[(aux1_1 >> (7u * l)) & 0x7Fu];
                float w1 = db1 * (float)((gv1 >> (8u * j)) & 0xFFul) * ((sv1 & kmask) ? -1.0f : 1.0f);

                int col_idx = (b << 8) + (ib32 << 5) + (int)lane;
                for (int i = 0; i < active_t; ++i) {
                    float a = imp_bf16_to_fp32(gate_in[((ulong)tok_m[i] * (ulong)p.top_k + (ulong)tok_k[i]) * (ulong)p.K + (ulong)col_idx]);
                    acc0[i] += w0 * a;
                    acc1[i] += w1 * a;
                }
            }
        }

        for (int i = 0; i < active_t; ++i) {
            float r0 = simd_sum(acc0[i]);
            float r1 = simd_sum(acc1[i]);
            if (lane == 0u && sw[i] != 0.0f) {
                ulong dst_idx = out_elem_offset + (ulong)tok_m[i] * (ulong)p.N + (ulong)row0;
                if (row1 < p.N) {
                    imp_atomic_add_bf16_pair(hidden_out_u32, dst_idx, r0 * sw[i], r1 * sw[i]);
                } else {
                    imp_atomic_add_bf16(hidden_out_u32, dst_idx, r0 * sw[i]);
                }
            }
        }
    }
}

// DeepSeek Pure Cold MoE Batch Kernels (IQ2_XXS SwiGLU + Q2_K Down + Dynamic Accum)
struct ImpDsColdMoEParams {
    int M;
    int N;
    int K;
    int w1_offset;
    int w3_offset;
    int w2_offset;
    int n_experts;
    int top_k;
    int use_active_ptrs;
    float swiglu_limit;
};

kernel void imp_gemv_iq2_xxs_moe_swiglu_batch_kernel(
    device ushort*                 gate_buf       [[buffer(0)]],
    device const ushort*           vec            [[buffer(1)]],
    device const int*              topk_ids       [[buffer(2)]],
    constant ImpGpuPtr*            layer_exp_ptrs [[buffer(3)]],
    constant ImpDsColdMoEParams&   p              [[buffer(4)]],
    uint3 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int k   = (int)tgpig.y;
    int m   = (int)tgpig.z;
    if (row >= p.N || k >= p.top_k || m >= p.M) return;

    device const uchar* exp_ptr = nullptr;
    if (p.use_active_ptrs != 0) {
        exp_ptr = layer_exp_ptrs[k].p;
    } else {
        int eid = topk_ids[m * p.top_k + k];
        if (eid >= 0 && eid < p.n_experts) exp_ptr = layer_exp_ptrs[eid].p;
    }
    ulong out_idx = ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.N + (ulong)row;
    if (exp_ptr == nullptr) {
        if (lane == 0u) gate_buf[out_idx] = 0u;
        return;
    }

    int n_blocks = p.K / 256;
    device const uchar*  row_w1  = exp_ptr + p.w1_offset + (ulong)row * (ulong)n_blocks * 66ul;
    device const uchar*  row_w3  = exp_ptr + p.w3_offset + (ulong)row * (ulong)n_blocks * 66ul;
    device const ushort* tok_vec = vec + (ulong)m * (ulong)p.K;

    uint l = lane >> 3;
    uint j = lane & 7u;
    uchar kmask = (uchar)(1u << j);
    float sum1 = 0.0f;
    float sum3 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        device const uchar* blk1 = row_w1 + (ulong)b * 66ul;
        device const uchar* blk3 = row_w3 + (ulong)b * 66ul;
        float d1 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk1));
        float d3 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk3));
        device const uchar* qs1 = blk1 + 2;
        device const uchar* qs3 = blk3 + 2;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint aux0_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 0);
            uint aux1_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 4);
            float db1 = d1 * (0.5f + (float)(aux1_1 >> 28)) * 0.25f;
            ulong gv1 = qf4_iq2xxs_grid[(aux0_1 >> (8u * l)) & 0xFFu];
            uchar sv1 = imp_ksigns_iq2xs[(aux1_1 >> (7u * l)) & 0x7Fu];
            float w1 = db1 * (float)((gv1 >> (8u * j)) & 0xFFul) * ((sv1 & kmask) ? -1.0f : 1.0f);

            uint aux0_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 0);
            uint aux1_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 4);
            float db3 = d3 * (0.5f + (float)(aux1_3 >> 28)) * 0.25f;
            ulong gv3 = qf4_iq2xxs_grid[(aux0_3 >> (8u * l)) & 0xFFu];
            uchar sv3 = imp_ksigns_iq2xs[(aux1_3 >> (7u * l)) & 0x7Fu];
            float w3 = db3 * (float)((gv3 >> (8u * j)) & 0xFFul) * ((sv3 & kmask) ? -1.0f : 1.0f);

            float a = imp_bf16_to_fp32(tok_vec[(b << 8) + (ib32 << 5) + (int)lane]);
            sum1 += w1 * a;
            sum3 += w3 * a;
        }
    }
    float g = simd_sum(sum1);
    float u = simd_sum(sum3);
    if (lane == 0u) {
        if (p.swiglu_limit > 0.0f) {
            g = min(g, p.swiglu_limit);
            u = clamp(u, -p.swiglu_limit, p.swiglu_limit);
        }
        float silu_g = g / (1.0f + exp(-g));
        gate_buf[out_idx] = imp_fp32_to_bf16(silu_g * u);
    }
}

kernel void imp_gemv_q2_k_moe_batch_kernel(
    device ushort*                 down_buf       [[buffer(0)]],
    device const ushort*           gate_buf       [[buffer(1)]],
    device const int*              topk_ids       [[buffer(2)]],
    constant ImpGpuPtr*            layer_exp_ptrs [[buffer(3)]],
    constant ImpDsColdMoEParams&   p              [[buffer(4)]],
    uint3 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);
    int k   = (int)tgpig.y;
    int m   = (int)tgpig.z;
    if (row >= p.N || k >= p.top_k || m >= p.M) return;

    device const uchar* exp_ptr = nullptr;
    if (p.use_active_ptrs != 0) {
        exp_ptr = layer_exp_ptrs[k].p;
    } else {
        int eid = topk_ids[m * p.top_k + k];
        if (eid >= 0 && eid < p.n_experts) exp_ptr = layer_exp_ptrs[eid].p;
    }
    ulong out_idx = ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.N + (ulong)row;
    if (exp_ptr == nullptr) {
        if (lane == 0u) down_buf[out_idx] = 0u;
        return;
    }

    int n_blocks = p.K / 256;
    device const uchar*  row_w2 = exp_ptr + p.w2_offset + (ulong)row * (ulong)n_blocks * 84ul;
    device const ushort* k_gate = gate_buf + ((ulong)m * (ulong)p.top_k + (ulong)k) * (ulong)p.K;
    float sum = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        device const uchar* blk = row_w2 + (ulong)b * 84ul;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16;
        float d    = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 80));
        float dmin = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 82));

        for (int iter = 0; iter < 8; ++iter) {
            int idx = (iter << 5) + (int)lane;
            int group = idx >> 4;
            int l = idx & 15;
            int q_base = ((group >> 3) << 5) + ((group & 1) << 4);
            int shift = ((group >> 1) & 3) << 1;
            uchar q = (qs[q_base + l] >> shift) & 0x03u;
            uchar sc = scales[group];
            float dl = d * (float)(sc & 0x0Fu);
            float ml = dmin * (float)(sc >> 4);
            sum += (dl * (float)q - ml) * imp_bf16_to_fp32(k_gate[(b << 8) + idx]);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        down_buf[out_idx] = imp_fp32_to_bf16(sum);
    }
}

kernel void imp_fused_moe_accum_dynamic_batch_kernel(
    device ushort*       accum        [[buffer(0)]],
    device const ushort* down_buf     [[buffer(1)]],
    device const float*  topk_weights [[buffer(2)]],
    device const ushort* shared_down  [[buffer(3)]],
    constant int&        dim          [[buffer(4)]],
    constant int&        M            [[buffer(5)]],
    constant int&        top_k        [[buffer(6)]],
    constant int&        has_shared   [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    int idx = (int)gid.x;
    int m   = (int)gid.y;
    if (idx >= dim || m >= M) return;

    float sum = (has_shared != 0) ? imp_bf16_to_fp32(shared_down[(ulong)m * (ulong)dim + (ulong)idx]) : 0.0f;
    device const ushort* tok_down = down_buf + (ulong)m * (ulong)(top_k * dim);
    device const float*  tok_w    = topk_weights + (ulong)m * (ulong)top_k;
    for (int k = 0; k < top_k; ++k) {
        sum += imp_bf16_to_fp32(tok_down[(ulong)k * (ulong)dim + (ulong)idx]) * tok_w[k];
    }
    accum[(ulong)m * (ulong)dim + (ulong)idx] = imp_fp32_to_bf16(sum);
}

// DeepSeek-V4.1 Mixed Hot (MXFP4) / Cold (IQ2_XXS + Q2_K) Grouped Tile MoE Kernels
kernel void imp_build_moe_work_tiles_kernel(
    device ImpMoEWorkTile* d_hot_tiles      [[buffer(0)]],
    device int*            d_num_hot_tiles  [[buffer(1)]],
    device ImpMoEWorkTile* d_cold_tiles     [[buffer(2)]],
    device int*            d_num_cold_tiles [[buffer(3)]],
    device const int*      topk_ids         [[buffer(4)]],
    device const uchar*    expert_type_map  [[buffer(5)]],
    constant int&          layer_id         [[buffer(6)]],
    constant int&          n_experts        [[buffer(7)]],
    constant int&          total_picks      [[buffer(8)]],
    constant int&          has_type_map     [[buffer(9)]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    threadgroup atomic_int s_num_hot;
    threadgroup atomic_int s_num_cold;
    threadgroup short      s_topk[3072];

    if (tid == 0u) {
        atomic_store_explicit(&s_num_hot, 0, memory_order_relaxed);
        atomic_store_explicit(&s_num_cold, 0, memory_order_relaxed);
    }
    int cap_picks = min(total_picks, 3072);
    for (int i = (int)tid; i < cap_picks; i += 256) {
        s_topk[i] = (short)topk_ids[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int eid = (int)tid; eid < n_experts; eid += 256) {
        uchar is_hot = (has_type_map != 0) ? expert_type_map[(ulong)layer_id * (ulong)n_experts + (ulong)eid] : 0u;
        int local_tk[8];
        int local_cnt = 0;

        for (int tk = 0; tk < cap_picks; ++tk) {
            if ((int)s_topk[tk] == eid) {
                local_tk[local_cnt++] = tk;
                if (local_cnt == 8) {
                    int slot = (is_hot != 0u)
                        ? atomic_fetch_add_explicit(&s_num_hot, 1, memory_order_relaxed)
                        : atomic_fetch_add_explicit(&s_num_cold, 1, memory_order_relaxed);
                    device ImpMoEWorkTile* dst = (is_hot != 0u) ? &d_hot_tiles[slot] : &d_cold_tiles[slot];
                    dst->eid = eid;
                    dst->count = 8;
                    for (int j = 0; j < 8; ++j) dst->tk_idx[j] = local_tk[j];
                    local_cnt = 0;
                }
            }
        }
        if (local_cnt > 0) {
            int slot = (is_hot != 0u)
                ? atomic_fetch_add_explicit(&s_num_hot, 1, memory_order_relaxed)
                : atomic_fetch_add_explicit(&s_num_cold, 1, memory_order_relaxed);
            device ImpMoEWorkTile* dst = (is_hot != 0u) ? &d_hot_tiles[slot] : &d_cold_tiles[slot];
            dst->eid = eid;
            dst->count = local_cnt;
            for (int j = 0; j < 8; ++j) dst->tk_idx[j] = (j < local_cnt) ? local_tk[j] : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        d_num_hot_tiles[0]  = atomic_load_explicit(&s_num_hot, memory_order_relaxed);
        d_num_cold_tiles[0] = atomic_load_explicit(&s_num_cold, memory_order_relaxed);
    }
}

struct ImpMixedMoEParams {
    int N;
    int K;
    int w1_cold_offset;
    int w3_cold_offset;
    int w2_cold_offset;
    int n_experts;
    int is_hot_pass;
    float swiglu_limit;
};

kernel void imp_gemv_mixed_moe_swiglu_grouped_kernel(
    device ushort*                 gate_buf       [[buffer(0)]],
    device const ushort*           vec            [[buffer(1)]],
    device const ImpMoEWorkTile*   d_tiles        [[buffer(2)]],
    device const int*              d_num_tiles    [[buffer(3)]],
    constant ImpGpuPtr*            layer_exp_ptrs [[buffer(4)]],
    constant ImpMixedMoEParams&    p              [[buffer(5)]],
    uint2 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    int tile_idx = (int)tgpig.y;
    if (tile_idx >= d_num_tiles[0]) return;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);

    ImpMoEWorkTile tile = d_tiles[tile_idx];
    int eid = tile.eid;
    int count = tile.count;
    if (row >= p.N || count <= 0) return;

    device const uchar* exp_ptr = (eid >= 0 && eid < p.n_experts) ? layer_exp_ptrs[eid].p : nullptr;
    if (exp_ptr == nullptr) {
        if (lane == 0u) {
            for (int m_i = 0; m_i < count; ++m_i) {
                gate_buf[(ulong)tile.tk_idx[m_i] * (ulong)p.N + (ulong)row] = 0u;
            }
        }
        return;
    }

    device const ushort* tok_vecs[8];
    for (int m_i = 0; m_i < count; ++m_i) {
        tok_vecs[m_i] = vec + (ulong)(tile.tk_idx[m_i] / 6) * (ulong)p.K;
    }

    float sum_gate[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_up[8]   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (p.is_hot_pass != 0) {
        int w_row_stride = p.K / 2;
        int s_row_stride = p.K / 32;
        int num_blocks = s_row_stride;
        ulong w_part_bytes = (ulong)p.N * (ulong)w_row_stride;
        ulong s_part_bytes = (ulong)p.N * (ulong)s_row_stride;
        ulong w3_offset = w_part_bytes + s_part_bytes;

        device const uchar* gw_row = exp_ptr + (ulong)row * (ulong)w_row_stride;
        device const uchar* gs_row = exp_ptr + w_part_bytes + (ulong)row * (ulong)s_row_stride;
        device const uchar* uw_row = exp_ptr + w3_offset + (ulong)row * (ulong)w_row_stride;
        device const uchar* us_row = exp_ptr + w3_offset + w_part_bytes + (ulong)row * (ulong)s_row_stride;

        for (int b = (int)lane; b < num_blocks; b += 32) {
            float gs = imp_e8m0_to_fp32(gs_row[b]);
            float us = imp_e8m0_to_fp32(us_row[b]);
            device const uchar* gbw = gw_row + b * 16;
            device const uchar* ubw = uw_row + b * 16;
            int a_off = b * 32;
            for (int i = 0; i < 16; ++i) {
                float2 gw2 = imp_fp4_byte_to_fp32x2(gbw[i]) * gs;
                float2 uw2 = imp_fp4_byte_to_fp32x2(ubw[i]) * us;
                for (int m_i = 0; m_i < count; ++m_i) {
                    float a0 = imp_bf16_to_fp32(tok_vecs[m_i][a_off + i * 2 + 0]);
                    float a1 = imp_bf16_to_fp32(tok_vecs[m_i][a_off + i * 2 + 1]);
                    sum_gate[m_i] += gw2.x * a0 + gw2.y * a1;
                    sum_up[m_i]   += uw2.x * a0 + uw2.y * a1;
                }
            }
        }
    } else {
        int n_blocks = p.K / 256;
        device const uchar* row_w1 = exp_ptr + p.w1_cold_offset + (ulong)row * (ulong)n_blocks * 66ul;
        device const uchar* row_w3 = exp_ptr + p.w3_cold_offset + (ulong)row * (ulong)n_blocks * 66ul;
        uint l = lane >> 3;
        uint j = lane & 7u;
        uchar kmask = (uchar)(1u << j);

        for (int b = 0; b < n_blocks; ++b) {
            device const uchar* blk1 = row_w1 + (ulong)b * 66ul;
            device const uchar* blk3 = row_w3 + (ulong)b * 66ul;
            float d1 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk1));
            float d3 = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk3));
            device const uchar* qs1 = blk1 + 2;
            device const uchar* qs3 = blk3 + 2;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint aux0_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 0);
                uint aux1_1 = imp_read_u32_unaligned(qs1 + ib32 * 8 + 4);
                float db1 = d1 * (0.5f + (float)(aux1_1 >> 28)) * 0.25f;
                ulong gv1 = qf4_iq2xxs_grid[(aux0_1 >> (8u * l)) & 0xFFu];
                uchar sv1 = imp_ksigns_iq2xs[(aux1_1 >> (7u * l)) & 0x7Fu];
                float w1 = db1 * (float)((gv1 >> (8u * j)) & 0xFFul) * ((sv1 & kmask) ? -1.0f : 1.0f);

                uint aux0_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 0);
                uint aux1_3 = imp_read_u32_unaligned(qs3 + ib32 * 8 + 4);
                float db3 = d3 * (0.5f + (float)(aux1_3 >> 28)) * 0.25f;
                ulong gv3 = qf4_iq2xxs_grid[(aux0_3 >> (8u * l)) & 0xFFu];
                uchar sv3 = imp_ksigns_iq2xs[(aux1_3 >> (7u * l)) & 0x7Fu];
                float w3 = db3 * (float)((gv3 >> (8u * j)) & 0xFFul) * ((sv3 & kmask) ? -1.0f : 1.0f);

                int col_idx = (b << 8) + (ib32 << 5) + (int)lane;
                for (int m_i = 0; m_i < count; ++m_i) {
                    float a = imp_bf16_to_fp32(tok_vecs[m_i][col_idx]);
                    sum_gate[m_i] += w1 * a;
                    sum_up[m_i]   += w3 * a;
                }
            }
        }
    }

    for (int m_i = 0; m_i < count; ++m_i) {
        float sg = simd_sum(sum_gate[m_i]);
        float su = simd_sum(sum_up[m_i]);
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                sg = min(sg, p.swiglu_limit);
                su = clamp(su, -p.swiglu_limit, p.swiglu_limit);
            }
            float silu_g = sg / (1.0f + exp(-sg));
            gate_buf[(ulong)tile.tk_idx[m_i] * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(silu_g * su);
        }
    }
}

kernel void imp_gemv_mixed_moe_down_grouped_kernel(
    device ushort*                 down_buf       [[buffer(0)]],
    device const ushort*           gate_buf       [[buffer(1)]],
    device const ImpMoEWorkTile*   d_tiles        [[buffer(2)]],
    device const int*              d_num_tiles    [[buffer(3)]],
    constant ImpGpuPtr*            layer_exp_ptrs [[buffer(4)]],
    constant ImpMixedMoEParams&    p              [[buffer(5)]],
    uint2 tgpig                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]])
{
    int tile_idx = (int)tgpig.y;
    if (tile_idx >= d_num_tiles[0]) return;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgpig.x * 8u + warp);

    ImpMoEWorkTile tile = d_tiles[tile_idx];
    int eid = tile.eid;
    int count = tile.count;
    if (row >= p.N || count <= 0) return;

    device const uchar* exp_ptr = (eid >= 0 && eid < p.n_experts) ? layer_exp_ptrs[eid].p : nullptr;
    if (exp_ptr == nullptr) {
        if (lane == 0u) {
            for (int m_i = 0; m_i < count; ++m_i) {
                down_buf[(ulong)tile.tk_idx[m_i] * (ulong)p.N + (ulong)row] = 0u;
            }
        }
        return;
    }

    device const ushort* k_gates[8];
    for (int m_i = 0; m_i < count; ++m_i) {
        k_gates[m_i] = gate_buf + (ulong)tile.tk_idx[m_i] * (ulong)p.K;
    }

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (p.is_hot_pass != 0) {
        int w_row_stride = p.K / 2;
        int s_row_stride = p.K / 32;
        int num_blocks = s_row_stride;
        // Exact offset after w1 (weight+scale) + w3 (weight+scale): 2 * K * (N/2 + N/32)
        // Equals 12533760 and 18432000 for DeepSeek-V4.1 (N=5120, K=2304), and generalizes to any (N, K)!
        ulong w2_weight_offset = 2ul * (ulong)p.K * (ulong)(p.N / 2 + p.N / 32);
        ulong w2_scale_offset  = w2_weight_offset + (ulong)p.N * (ulong)w_row_stride;

        device const uchar* w_row = exp_ptr + w2_weight_offset + (ulong)row * (ulong)w_row_stride;
        device const uchar* s_row = exp_ptr + w2_scale_offset  + (ulong)row * (ulong)s_row_stride;

        for (int b = (int)lane; b < num_blocks; b += 32) {
            float s_val = imp_e8m0_to_fp32(s_row[b]);
            device const uchar* bw = w_row + b * 16;
            int a_off = b * 32;
            for (int i = 0; i < 16; ++i) {
                float2 w2 = imp_fp4_byte_to_fp32x2(bw[i]) * s_val;
                for (int m_i = 0; m_i < count; ++m_i) {
                    float a0 = imp_bf16_to_fp32(k_gates[m_i][a_off + i * 2 + 0]);
                    float a1 = imp_bf16_to_fp32(k_gates[m_i][a_off + i * 2 + 1]);
                    sum[m_i] += w2.x * a0 + w2.y * a1;
                }
            }
        }
    } else {
        int n_blocks = p.K / 256;
        device const uchar* row_w2 = exp_ptr + p.w2_cold_offset + (ulong)row * (ulong)n_blocks * 84ul;

        for (int b = 0; b < n_blocks; ++b) {
            device const uchar* blk = row_w2 + (ulong)b * 84ul;
            device const uchar* scales = blk;
            device const uchar* qs = blk + 16;
            float d    = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 80));
            float dmin = imp_fp16_bits_to_fp32(imp_read_u16_unaligned(blk + 82));

            for (int iter = 0; iter < 8; ++iter) {
                int idx = (iter << 5) + (int)lane;
                int group = idx >> 4;
                int l = idx & 15;
                int q_base = ((group >> 3) << 5) + ((group & 1) << 4);
                int shift = ((group >> 1) & 3) << 1;
                uchar q = (qs[q_base + l] >> shift) & 0x03u;
                uchar sc = scales[group];
                float w = d * (float)(sc & 0x0Fu) * (float)q - dmin * (float)(sc >> 4);
                int col_idx = (b << 8) + idx;
                for (int m_i = 0; m_i < count; ++m_i) {
                    sum[m_i] += w * imp_bf16_to_fp32(k_gates[m_i][col_idx]);
                }
            }
        }
    }

    for (int m_i = 0; m_i < count; ++m_i) {
        float s = simd_sum(sum[m_i]);
        if (lane == 0u) {
            down_buf[(ulong)tile.tk_idx[m_i] * (ulong)p.N + (ulong)row] = imp_fp32_to_bf16(s);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  5. DeepSeek-V4.1 Hyper-Connections, Compressor, Indexer & Online-Softmax MLA
// ════════════════════════════════════════════════════════════════════════════════

kernel void imp_gemv_hc_pre_norm_batch_kernel(
    device float*        mixes    [[buffer(0)]],
    device const ushort* hc_state [[buffer(1)]],
    device const float*  hc_fn    [[buffer(2)]],
    constant int&        mix_size [[buffer(3)]],
    constant int&        hc_dim   [[buffer(4)]],
    constant float&      eps      [[buffer(5)]],
    uint2 tgpig                   [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    int row = (int)tgpig.x;
    int t   = (int)tgpig.y;
    if (row >= mix_size) return;

    device const ushort* tok_hc = hc_state + (ulong)t * (ulong)hc_dim;
    float sum_sq = 0.0f;
    for (int i = (int)tid; i < hc_dim; i += 256) {
        float v = imp_bf16_to_fp32(tok_hc[i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float s_red[8];
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) s_red[warp] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float b_sq = (lane < 8u) ? s_red[lane] : 0.0f;
        b_sq = simd_sum(b_sq);
        if (lane == 0u) s_red[0] = rsqrt(b_sq / (float)hc_dim + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rsqrt_val = s_red[0];

    device const float* fn_row = hc_fn + (ulong)row * (ulong)hc_dim;
    float sum = 0.0f;
    for (int i = (int)tid; i < hc_dim; i += 256) {
        sum += fn_row[i] * (imp_bf16_to_fp32(tok_hc[i]) * rsqrt_val);
    }
    sum = simd_sum(sum);
    if (lane == 0u) s_red[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float bsum = (lane < 8u) ? s_red[lane] : 0.0f;
        bsum = simd_sum(bsum);
        if (lane == 0u) mixes[(ulong)t * (ulong)mix_size + (ulong)row] = bsum;
    }
}

kernel void imp_hc_split_sinkhorn_batch_kernel(
    device float*       pre            [[buffer(0)]],
    device float*       post           [[buffer(1)]],
    device float*       comb           [[buffer(2)]],
    device const float* mixes          [[buffer(3)]],
    device const float* scale          [[buffer(4)]],
    device const float* base           [[buffer(5)]],
    constant int&       hc             [[buffer(6)]],
    constant int&       sinkhorn_iters [[buffer(7)]],
    constant float&     eps            [[buffer(8)]],
    uint tgpig                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    int t = (int)tgpig;
    int mix_size = (2 + hc) * hc;
    device const float* tok_mixes = mixes + (ulong)t * (ulong)mix_size;
    device float* tok_pre  = pre  + (ulong)t * (ulong)hc;
    device float* tok_post = post + (ulong)t * (ulong)hc;
    device float* tok_comb = comb + (ulong)t * (ulong)(hc * hc);

    if ((int)tid < hc) {
        float v = tok_mixes[tid] * scale[0] + base[tid];
        tok_pre[tid] = 1.0f / (1.0f + exp(-v)) + eps;
    }
    if ((int)tid >= hc && (int)tid < 2 * hc) {
        int i = (int)tid - hc;
        float v = tok_mixes[hc + i] * scale[1] + base[hc + i];
        tok_post[i] = 2.0f / (1.0f + exp(-v));
    }

    threadgroup float s_comb[64];
    threadgroup float s_row_sum[8];
    threadgroup float s_col_sum[8];

    if ((int)tid < hc * hc) {
        int idx = 2 * hc + (int)tid;
        s_comb[tid] = tok_mixes[idx] * scale[2] + base[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)tid < hc) {
        int r = (int)tid;
        float max_val = -1e38f;
        for (int c = 0; c < hc; ++c) max_val = max(max_val, s_comb[r * hc + c]);
        float row_sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float e = exp(s_comb[r * hc + c] - max_val);
            s_comb[r * hc + c] = e;
            row_sum += e;
        }
        for (int c = 0; c < hc; ++c) {
            s_comb[r * hc + c] = (s_comb[r * hc + c] / row_sum) + eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)tid < hc) {
        int c = (int)tid;
        float col_sum = 0.0f;
        for (int r = 0; r < hc; ++r) col_sum += s_comb[r * hc + c];
        float inv = 1.0f / (col_sum + eps);
        for (int r = 0; r < hc; ++r) s_comb[r * hc + c] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
        if ((int)tid < hc) {
            int r = (int)tid;
            float row_sum = 0.0f;
            for (int c = 0; c < hc; ++c) row_sum += s_comb[r * hc + c];
            s_row_sum[r] = 1.0f / (row_sum + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < hc * hc) {
            int r = (int)tid / hc;
            s_comb[tid] *= s_row_sum[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((int)tid < hc) {
            int c = (int)tid;
            float col_sum = 0.0f;
            for (int r = 0; r < hc; ++r) col_sum += s_comb[r * hc + c];
            s_col_sum[c] = 1.0f / (col_sum + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < hc * hc) {
            int c = (int)tid % hc;
            s_comb[tid] *= s_col_sum[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((int)tid < hc * hc) {
        tok_comb[tid] = s_comb[tid];
    }
}

kernel void imp_hc_pre_weighted_add_kernel(
    device ushort*       hidden      [[buffer(0)]],
    device const ushort* hc_state    [[buffer(1)]],
    device const float*  pre_weights [[buffer(2)]],
    constant int&        dim         [[buffer(3)]],
    constant int&        hc          [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]])
{
    int d = (int)gid;
    if (d >= dim) return;
    float y = 0.0f;
    for (int h = 0; h < hc; ++h) {
        y += pre_weights[h] * imp_bf16_to_fp32(hc_state[(ulong)h * (ulong)dim + (ulong)d]);
    }
    hidden[d] = imp_fp32_to_bf16(y);
}

kernel void imp_hc_pre_weighted_add_norm_batch_kernel(
    device ushort*       out         [[buffer(0)]],
    device const ushort* hc_state    [[buffer(1)]],
    device const float*  pre_weights [[buffer(2)]],
    device const ushort* norm_weight [[buffer(3)]],
    constant int&        dim         [[buffer(4)]],
    constant int&        hc          [[buffer(5)]],
    constant float&      eps         [[buffer(6)]],
    uint tgpig                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    int t = (int)tgpig;
    device const ushort* tok_hc  = hc_state + (ulong)t * (ulong)(hc * dim);
    device const float*  tok_pre = pre_weights + (ulong)t * (ulong)hc;
    device ushort*       tok_out = out + (ulong)t * (ulong)dim;

    float w_pre[8];
    int cap_hc = min(hc, 8);
    for (int h = 0; h < cap_hc; ++h) w_pre[h] = tok_pre[h];

    float sum_sq = 0.0f;
    for (int i = (int)tid; i < dim; i += 256) {
        float y = 0.0f;
        for (int h = 0; h < cap_hc; ++h) {
            y += w_pre[h] * imp_bf16_to_fp32(tok_hc[(ulong)h * (ulong)dim + (ulong)i]);
        }
        sum_sq += y * y;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float s_sq[8];
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) s_sq[warp] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float b_sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        b_sq = simd_sum(b_sq);
        if (lane == 0u) s_sq[0] = rsqrt(b_sq / (float)dim + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rsqrt_val = s_sq[0];

    for (int i = (int)tid; i < dim; i += 256) {
        float y = 0.0f;
        for (int h = 0; h < cap_hc; ++h) {
            y += w_pre[h] * imp_bf16_to_fp32(tok_hc[(ulong)h * (ulong)dim + (ulong)i]);
        }
        float nw = imp_bf16_to_fp32(norm_weight[i]);
        tok_out[i] = imp_fp32_to_bf16(y * rsqrt_val * nw);
    }
}

kernel void imp_hc_post_update_batch_kernel(
    device ushort*       hc_state     [[buffer(0)]],
    device const ushort* hidden       [[buffer(1)]],
    device const ushort* hc_residual  [[buffer(2)]],
    device const float*  post_weights [[buffer(3)]],
    device const float*  comb_weights [[buffer(4)]],
    constant int&        M            [[buffer(5)]],
    constant int&        dim          [[buffer(6)]],
    constant int&        hc           [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    int d = (int)gid.x;
    int t = (int)gid.y;
    if (d >= dim || t >= M) return;

    device const ushort* tok_hidden = hidden      + (ulong)t * (ulong)dim;
    device const ushort* tok_res    = hc_residual + (ulong)t * (ulong)(hc * dim);
    device ushort*       tok_hc     = hc_state    + (ulong)t * (ulong)(hc * dim);
    device const float*  tok_post   = post_weights + (ulong)t * (ulong)hc;
    device const float*  tok_comb   = comb_weights + (ulong)t * (ulong)(hc * hc);

    float h_val = imp_bf16_to_fp32(tok_hidden[d]);
    float r_vals[8];
    int cap_hc = min(hc, 8);
    for (int j = 0; j < cap_hc; ++j) {
        r_vals[j] = imp_bf16_to_fp32(tok_res[(ulong)j * (ulong)dim + (ulong)d]);
    }
    for (int i = 0; i < cap_hc; ++i) {
        float acc = tok_post[i] * h_val;
        for (int j = 0; j < cap_hc; ++j) {
            acc += tok_comb[j * hc + i] * r_vals[j];
        }
        tok_hc[(ulong)i * (ulong)dim + (ulong)d] = imp_fp32_to_bf16(acc);
    }
}

// DeepSeek-V4.1 Device-Driven KV Compressor (Single-Step & Sequential Batch)
struct ImpCompressorParams {
    int M;
    int ratio;
    int head_dim;
    int rope_dim;
    int max_comp;
    float rms_norm_eps;
    int has_proj_gate;
    int has_comp_ape;
    int has_idx_proj_kv;
    int has_idx_proj_gate;
    int has_idx_ape;
    int has_idx_wk;
    int has_idx_norm;
    int has_idx_cache;
};

kernel void imp_compressor_device_batch_step_kernel(
    device const int*           d_positions           [[buffer(0)]],
    device int*                 d_comp_count          [[buffer(1)]],
    device const float*         proj_kv_batch         [[buffer(2)]],
    device const float*         proj_gate_batch       [[buffer(3)]],
    device float*               comp_kv_state         [[buffer(4)]],
    device float*               comp_score_state      [[buffer(5)]],
    device const float*         comp_ape              [[buffer(6)]],
    device const ushort*        comp_norm             [[buffer(7)]],
    device ushort*              comp_kv_cache         [[buffer(8)]],
    device const float*         rope_freqs_compressed [[buffer(9)]],
    device const float*         idx_proj_kv           [[buffer(10)]],
    device const float*         idx_proj_gate         [[buffer(11)]],
    device float*               idx_kv_state          [[buffer(12)]],
    device float*               idx_score_state       [[buffer(13)]],
    device const float*         idx_ape               [[buffer(14)]],
    device const ushort*        idx_wk                [[buffer(15)]],
    device const ushort*        idx_norm              [[buffer(16)]],
    device ushort*              idx_comp_kv_cache     [[buffer(17)]],
    constant ImpCompressorParams& p                   [[buffer(18)]],
    uint tid                                          [[thread_index_in_threadgroup]])
{
    bool overlap = (p.ratio == 4);
    int coff = overlap ? 2 : 1;
    int proj_dim = coff * p.head_dim;
    int half_rope = p.rope_dim / 2;
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    threadgroup float s_pooled[512];
    threadgroup float s_normed[512];
    threadgroup float s_warp_sq[8];
    threadgroup float s_sq_sum;
    threadgroup float s_idx_k[128];
    threadgroup float s_idx_normed[128];
    threadgroup float s_idx_sq;

    for (int m = 0; m < p.M; ++m) {
        int pos = d_positions[m];
        int pos_mod = pos % p.ratio;
        int state_idx = overlap ? (p.ratio + pos_mod) : pos_mod;
        device const float* proj_kv   = proj_kv_batch + (ulong)m * (ulong)proj_dim;
        device const float* proj_gate = (p.has_proj_gate != 0) ? (proj_gate_batch + (ulong)m * (ulong)proj_dim) : nullptr;

        for (int i = (int)tid; i < proj_dim; i += 256) {
            comp_kv_state[(ulong)state_idx * (ulong)proj_dim + (ulong)i] = proj_kv[i];
            float gv = (p.has_proj_gate != 0) ? proj_gate[i] : 0.0f;
            float av = (p.has_comp_ape != 0) ? comp_ape[(ulong)pos_mod * (ulong)proj_dim + (ulong)i] : 0.0f;
            comp_score_state[(ulong)state_idx * (ulong)proj_dim + (ulong)i] = gv + av;
        }
        if (p.has_idx_proj_kv != 0 && m == 0) {
            int idx_proj_dim = 256;
            for (int i = (int)tid; i < idx_proj_dim; i += 256) {
                idx_kv_state[(ulong)state_idx * (ulong)idx_proj_dim + (ulong)i] = idx_proj_kv[i];
                float igv = (p.has_idx_proj_gate != 0) ? idx_proj_gate[i] : 0.0f;
                float iav = (p.has_idx_ape != 0) ? idx_ape[(ulong)pos_mod * (ulong)idx_proj_dim + (ulong)i] : 0.0f;
                idx_score_state[(ulong)state_idx * (ulong)idx_proj_dim + (ulong)i] = igv + iav;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if ((pos + 1) % p.ratio != 0) {
            if (pos == 0 && tid == 0u) d_comp_count[0] = 0;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            continue;
        }

        // Attention Softmax-Gated Pooling
        for (int j = (int)tid; j < p.head_dim; j += 256) {
            float max_score = -1e38f;
            if (overlap) {
                for (int r = 0; r < p.ratio; ++r) {
                    max_score = max(max_score, comp_score_state[(ulong)r * (ulong)proj_dim + (ulong)j]);
                    max_score = max(max_score, comp_score_state[(ulong)(p.ratio + r) * (ulong)proj_dim + (ulong)(p.head_dim + j)]);
                }
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < p.ratio; ++r) {
                    float wp = exp(comp_score_state[(ulong)r * (ulong)proj_dim + (ulong)j] - max_score);
                    float wc = exp(comp_score_state[(ulong)(p.ratio + r) * (ulong)proj_dim + (ulong)(p.head_dim + j)] - max_score);
                    denom += wp + wc;
                    sum += wp * comp_kv_state[(ulong)r * (ulong)proj_dim + (ulong)j]
                         + wc * comp_kv_state[(ulong)(p.ratio + r) * (ulong)proj_dim + (ulong)(p.head_dim + j)];
                }
                s_pooled[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            } else {
                for (int r = 0; r < p.ratio; ++r) {
                    max_score = max(max_score, comp_score_state[(ulong)r * (ulong)proj_dim + (ulong)j]);
                }
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < p.ratio; ++r) {
                    float w = exp(comp_score_state[(ulong)r * (ulong)proj_dim + (ulong)j] - max_score);
                    denom += w;
                    sum += w * comp_kv_state[(ulong)r * (ulong)proj_dim + (ulong)j];
                }
                s_pooled[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float thread_sq = 0.0f;
        for (int j = (int)tid; j < p.head_dim; j += 256) thread_sq += s_pooled[j] * s_pooled[j];
        thread_sq = simd_sum(thread_sq);
        if (lane == 0u) s_warp_sq[warp] = thread_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float val = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
            val = simd_sum(val);
            if (lane == 0u) s_sq_sum = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rms_scale = rsqrt(s_sq_sum / (float)p.head_dim + p.rms_norm_eps);
        for (int j = (int)tid; j < p.head_dim; j += 256) {
            s_normed[j] = s_pooled[j] * rms_scale * imp_bf16_to_fp32(comp_norm[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int comp_pos = pos + 1 - p.ratio;
        int max_rope_pos = (p.max_comp > 0) ? (p.max_comp * p.ratio) : 1048576;
        comp_pos = clamp(comp_pos, 0, max_rope_pos - 1);
        int comp_idx = pos / p.ratio;

        // V4.1 Indexer Key Projection from pre-RoPE latent (s_normed)
        if (p.has_idx_wk != 0 && p.has_idx_norm != 0 && p.has_idx_cache != 0) {
            const int idx_head_dim = 128;
            int r = (int)(tid >> 1);  // 0..127
            int sub = (int)(tid & 1u); // 0..1
            int half_hd = p.head_dim / 2;
            float dot = 0.0f;
            device const ushort* wk_row = idx_wk + (ulong)r * (ulong)p.head_dim + (ulong)(sub * half_hd);
            for (int k = 0; k < half_hd; ++k) {
                dot += imp_bf16_to_fp32(wk_row[k]) * s_normed[sub * half_hd + k];
            }
            dot += simd_shuffle_xor(dot, 1u);
            if (sub == 0) s_idx_k[r] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float idx_sq = ((int)tid < idx_head_dim) ? (s_idx_k[tid] * s_idx_k[tid]) : 0.0f;
            idx_sq = simd_sum(idx_sq);
            if (lane == 0u) s_warp_sq[warp] = idx_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float val = (lane < 4u) ? s_warp_sq[lane] : 0.0f;
                val = simd_sum(val);
                if (lane == 0u) s_idx_sq = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float idx_rms = rsqrt(s_idx_sq / (float)idx_head_dim + p.rms_norm_eps);
            if ((int)tid < idx_head_dim) {
                s_idx_k[tid] = s_idx_k[tid] * idx_rms * imp_bf16_to_fp32(idx_norm[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((int)tid < half_rope) {
                int pair_id = (int)tid;
                int base_idx = (idx_head_dim - p.rope_dim) + 2 * pair_id;
                float x0 = s_idx_k[base_idx + 0];
                float x1 = s_idx_k[base_idx + 1];
                float cos_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2];
                float sin_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2 + 1];
                s_idx_k[base_idx + 0] = x0 * cos_v - x1 * sin_v;
                s_idx_k[base_idx + 1] = x0 * sin_v + x1 * cos_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((int)tid < idx_head_dim && (p.max_comp <= 0 || comp_idx < p.max_comp)) {
                idx_comp_kv_cache[(ulong)comp_idx * (ulong)idx_head_dim + (ulong)tid] = imp_fp32_to_bf16(s_idx_k[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Attention RoPE on tail rope_dim
        if ((int)tid < half_rope) {
            int pair_id = (int)tid;
            int base_idx = (p.head_dim - p.rope_dim) + 2 * pair_id;
            float x0 = s_normed[base_idx + 0];
            float x1 = s_normed[base_idx + 1];
            float cos_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2];
            float sin_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2 + 1];
            s_normed[base_idx + 0] = x0 * cos_v - x1 * sin_v;
            s_normed[base_idx + 1] = x0 * sin_v + x1 * cos_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.max_comp <= 0 || comp_idx < p.max_comp) {
            for (int j = (int)tid; j < p.head_dim; j += 256) {
                comp_kv_cache[(ulong)comp_idx * (ulong)p.head_dim + (ulong)j] = imp_fp32_to_bf16(s_normed[j]);
            }
        }
        if (overlap) {
            int half_elems = p.ratio * proj_dim;
            for (int i = (int)tid; i < half_elems; i += 256) {
                comp_kv_state[i]    = comp_kv_state[half_elems + i];
                comp_score_state[i] = comp_score_state[half_elems + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Optional ratio==4 separate indexer pooling path (when idx_proj_kv != nullptr)
        if (p.has_idx_proj_kv != 0 && m == 0 && p.has_idx_norm != 0 && p.has_idx_cache != 0) {
            int idx_head_dim = 128;
            int idx_proj_dim = 256;
            if ((int)tid < idx_head_dim) {
                int j = (int)tid;
                float max_score = -1e38f;
                for (int r = 0; r < p.ratio; ++r) {
                    max_score = max(max_score, idx_score_state[(ulong)r * (ulong)idx_proj_dim + (ulong)j]);
                    max_score = max(max_score, idx_score_state[(ulong)(p.ratio + r) * (ulong)idx_proj_dim + (ulong)(idx_head_dim + j)]);
                }
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < p.ratio; ++r) {
                    float wp = exp(idx_score_state[(ulong)r * (ulong)idx_proj_dim + (ulong)j] - max_score);
                    float wc = exp(idx_score_state[(ulong)(p.ratio + r) * (ulong)idx_proj_dim + (ulong)(idx_head_dim + j)] - max_score);
                    denom += wp + wc;
                    sum += wp * idx_kv_state[(ulong)r * (ulong)idx_proj_dim + (ulong)j]
                         + wc * idx_kv_state[(ulong)(p.ratio + r) * (ulong)idx_proj_dim + (ulong)(idx_head_dim + j)];
                }
                s_idx_k[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float idx_sq = ((int)tid < idx_head_dim) ? (s_idx_k[tid] * s_idx_k[tid]) : 0.0f;
            idx_sq = simd_sum(idx_sq);
            if (lane == 0u) s_warp_sq[warp] = idx_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float val = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
                val = simd_sum(val);
                if (lane == 0u) s_idx_sq = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float idx_rms = rsqrt(s_idx_sq / (float)idx_head_dim + p.rms_norm_eps);
            if ((int)tid < idx_head_dim) {
                s_idx_normed[tid] = s_idx_k[tid] * idx_rms * imp_bf16_to_fp32(idx_norm[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((int)tid < half_rope) {
                int pair_id = (int)tid;
                int base_idx = (idx_head_dim - p.rope_dim) + 2 * pair_id;
                float x0 = s_idx_normed[base_idx + 0];
                float x1 = s_idx_normed[base_idx + 1];
                float cos_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2];
                float sin_v = rope_freqs_compressed[comp_pos * half_rope * 2 + pair_id * 2 + 1];
                s_idx_normed[base_idx + 0] = x0 * cos_v - x1 * sin_v;
                s_idx_normed[base_idx + 1] = x0 * sin_v + x1 * cos_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((int)tid < idx_head_dim && (p.max_comp <= 0 || comp_idx < p.max_comp)) {
                idx_comp_kv_cache[(ulong)comp_idx * (ulong)idx_head_dim + (ulong)tid] = imp_fp32_to_bf16(s_idx_normed[tid]);
            }
            int idx_half_elems = p.ratio * idx_proj_dim;
            for (int i = (int)tid; i < idx_half_elems; i += 256) {
                idx_kv_state[i]    = idx_kv_state[idx_half_elems + i];
                idx_score_state[i] = idx_score_state[idx_half_elems + i];
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            int next_count = comp_idx + 1;
            if (p.max_comp > 0 && next_count > p.max_comp) next_count = p.max_comp;
            d_comp_count[0] = next_count;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// DeepSeek-V4.1 Indexer Scoring & Exact 1-ULP IEEE-754 Top-K Selection
inline uint imp_float_to_ordered_uint(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

inline float imp_ordered_uint_to_float(uint u) {
    uint bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (~u);
    return as_type<float>(bits);
}

struct ImpIndexerParams {
    int M;
    int ratio;
    int max_comp;
    int n_heads;
    int top_k;
    int use_comp_count; // 1 = read *d_comp_or_pos, 0 = (d_comp_or_pos[m] + 1) / ratio
    int grid_x;
    float score_scale;
};

kernel void imp_indexer_score_batch_kernel(
    device float*              out_scores_batch [[buffer(0)]],
    device const ushort*       index_comp       [[buffer(1)]],
    device const ushort*       q_batch          [[buffer(2)]],
    device const float*        weights_batch    [[buffer(3)]],
    device const int*          d_comp_or_pos    [[buffer(4)]],
    constant ImpIndexerParams& p                [[buffer(5)]],
    uint2 tgpig                                 [[threadgroup_position_in_grid]],
    uint  tid                                   [[thread_index_in_threadgroup]])
{
    int m = (int)tgpig.y;
    int n_comp = (p.use_comp_count != 0) ? d_comp_or_pos[0] : ((d_comp_or_pos[m] + 1) / p.ratio);
    if (n_comp <= p.top_k) return;
    if (n_comp > p.max_comp) n_comp = p.max_comp;

    // 128 threads = 4 warps
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    threadgroup float s_kv[128];
    threadgroup float s_warp_scores[4];

    device const ushort* q       = q_batch + (ulong)m * (ulong)(p.n_heads * 128);
    device const float*  weights = weights_batch + (ulong)m * (ulong)p.n_heads;

    for (int c = (int)tgpig.x; c < n_comp; c += p.grid_x) {
        device const ushort* kv_c = index_comp + (ulong)c * 128ul;
        if (tid < 128u) s_kv[tid] = imp_bf16_to_fp32(kv_c[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_total = 0.0f;
        for (int h = (int)tid; h < p.n_heads; h += 128) {
            device const ushort* q_h = q + (ulong)h * 128ul;
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += s_kv[d] * imp_bf16_to_fp32(q_h[d]);
            if (dot > 0.0f) local_total += dot * weights[h];
        }
        local_total = simd_sum(local_total);
        if (lane == 0u) s_warp_scores[warp] = local_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {
            float val = (lane < 4u) ? s_warp_scores[lane] : 0.0f;
            val = simd_sum(val);
            if (lane == 0u) {
                out_scores_batch[(ulong)m * (ulong)p.max_comp + (ulong)c] = val * p.score_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void imp_indexer_mask_topk_batch_kernel(
    device uchar*              out_mask_batch [[buffer(0)]],
    device const float*        scores_batch   [[buffer(1)]],
    device const int*          d_comp_or_pos  [[buffer(2)]],
    constant ImpIndexerParams& p              [[buffer(3)]],
    uint tgpig                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]])
{
    int m = (int)tgpig;
    int n_comp = (p.use_comp_count != 0) ? d_comp_or_pos[0] : ((d_comp_or_pos[m] + 1) / p.ratio);
    if (n_comp <= 0) return;
    if (n_comp > p.max_comp) n_comp = p.max_comp;

    device uchar*       out_mask = out_mask_batch + (ulong)m * (ulong)p.max_comp;
    device const float* scores   = scores_batch   + (ulong)m * (ulong)p.max_comp;

    if (n_comp <= p.top_k) {
        for (int i = (int)tid; i < n_comp; i += 256) out_mask[i] = 1u;
        return;
    }

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    threadgroup float s_min[8];
    threadgroup float s_max[8];
    threadgroup int   s_count[8];
    threadgroup atomic_int s_tie_rem;

    float local_min = 1e38f;
    float local_max = -1e38f;
    for (int i = (int)tid; i < n_comp; i += 256) {
        float v = scores[i];
        local_min = min(local_min, v);
        local_max = max(local_max, v);
    }
    local_min = simd_min(local_min);
    local_max = simd_max(local_max);
    if (lane == 0u) {
        s_min[warp] = local_min;
        s_max[warp] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float mn = (lane < 8u) ? s_min[lane] : 1e38f;
        float mx = (lane < 8u) ? s_max[lane] : -1e38f;
        mn = simd_min(mn);
        mx = simd_max(mx);
        if (lane == 0u) {
            s_min[0] = mn;
            s_max[0] = mx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lo_u = imp_float_to_ordered_uint(s_min[0]);
    uint hi_u = imp_float_to_ordered_uint(s_max[0]);

    for (int iter = 0; iter < 32; ++iter) {
        if (hi_u - lo_u <= 1u) break;
        uint mid_u = lo_u + ((hi_u - lo_u) >> 1);
        float mid = imp_ordered_uint_to_float(mid_u);
        int cnt = 0;
        for (int i = (int)tid; i < n_comp; i += 256) {
            if (scores[i] >= mid) cnt++;
        }
        cnt = simd_sum(cnt);
        if (lane == 0u) s_count[warp] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            int tot = (lane < 8u) ? s_count[lane] : 0;
            tot = simd_sum(tot);
            if (lane == 0u) s_count[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_count[0] >= p.top_k) lo_u = mid_u;
        else                       hi_u = mid_u;
    }

    float hi_val = imp_ordered_uint_to_float(hi_u);
    int hi_cnt = 0;
    for (int i = (int)tid; i < n_comp; i += 256) {
        if (scores[i] >= hi_val) hi_cnt++;
    }
    hi_cnt = simd_sum(hi_cnt);
    if (lane == 0u) s_count[warp] = hi_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        int tot = (lane < 8u) ? s_count[lane] : 0;
        tot = simd_sum(tot);
        if (lane == 0u) s_count[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float threshold = (s_count[0] >= p.top_k) ? hi_val : imp_ordered_uint_to_float(lo_u);

    int strict_cnt = 0;
    for (int i = (int)tid; i < n_comp; i += 256) {
        if (scores[i] > threshold) strict_cnt++;
    }
    strict_cnt = simd_sum(strict_cnt);
    if (lane == 0u) s_count[warp] = strict_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        int tot = (lane < 8u) ? s_count[lane] : 0;
        tot = simd_sum(tot);
        if (lane == 0u) atomic_store_explicit(&s_tie_rem, p.top_k - tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tid; idx < n_comp; idx += 256) {
        int i = n_comp - 1 - idx;
        float sc = scores[i];
        uchar keep = 0u;
        if (sc > threshold) {
            keep = 1u;
        } else if (sc == threshold) {
            if (atomic_fetch_sub_explicit(&s_tie_rem, 1, memory_order_relaxed) > 0) keep = 1u;
        }
        out_mask[i] = keep;
    }
}

// DeepSeek-V4.1 Dual-Cache Fused MLA Attention with < 6.8 KB Online Flash Softmax
struct ImpMlaParams {
    int n_heads;
    int max_cache_len;
    int head_dim;
    int rope_dim;
    int window;
    int comp_mask_stride;
    int is_batch;
    int has_comp_kv;
    int has_comp_counts;
    int has_attn_sink;
    int has_comp_mask;
    float scale;
    float q_norm_eps;
};

kernel void imp_mla_attention_fused_kernel(
    device const ushort*   raw_q           [[buffer(0)]],
    device const ushort*   raw_kv          [[buffer(1)]],
    device const ushort*   batch_kv        [[buffer(2)]],
    device const ushort*   comp_kv         [[buffer(3)]],
    device const float*    attn_sink       [[buffer(4)]],
    device ushort*         out             [[buffer(5)]],
    device const int*      d_positions     [[buffer(6)]],
    device const int*      d_comp_counts   [[buffer(7)]],
    device const float*    freq_table      [[buffer(8)]],
    device const uchar*    comp_mask_batch [[buffer(9)]],
    constant ImpMlaParams& p               [[buffer(10)]],
    uint2 tgpig                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]])
{
    int h = (int)tgpig.x;
    int m = (int)tgpig.y;
    if (h >= p.n_heads) return;

    threadgroup float      s_q[512];
    threadgroup float      s_out[512];
    threadgroup int        s_comp_indices[512];
    threadgroup atomic_int s_num_comp;
    threadgroup float      s_red[8];
    threadgroup float      s_tile_scores[32];
    threadgroup float      s_new_max;
    threadgroup float      s_alpha;

    uint lane = tid & 31u;
    uint warp = tid >> 5;

    device const ushort* q_mh   = raw_q + ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    device ushort*       out_mh = out   + ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;

    // 1. Load raw Q + optional unweighted RMSNorm
    float local_sq = 0.0f;
    for (int d = (int)tid; d < p.head_dim; d += 256) {
        float val = imp_bf16_to_fp32(q_mh[d]);
        s_q[d] = val;
        local_sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.q_norm_eps > 0.0f) {
        float w_sq = simd_sum(local_sq);
        if (lane == 0u) s_red[warp] = w_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float b_sq = (lane < 8u) ? s_red[lane] : 0.0f;
            b_sq = simd_sum(b_sq);
            if (lane == 0u) s_red[0] = rsqrt(b_sq / (float)p.head_dim + p.q_norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rsqrt_val = s_red[0];
        for (int d = (int)tid; d < p.head_dim; d += 256) s_q[d] *= rsqrt_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Forward RoPE on tail rope_dim of s_q
    int pos = (p.is_batch != 0) ? d_positions[m] : d_positions[0];
    int start_pos = d_positions[0];
    int half_rope = p.rope_dim / 2;
    if ((int)tid < half_rope) {
        int pair_id = (int)tid;
        int base_idx = (p.head_dim - p.rope_dim) + 2 * pair_id;
        float x0 = s_q[base_idx + 0];
        float x1 = s_q[base_idx + 1];
        float cos_v = freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2)];
        float sin_v = freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2 + 1)];
        s_q[base_idx + 0] = x0 * cos_v - x1 * sin_v;
        s_q[base_idx + 1] = x0 * sin_v + x1 * cos_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Compact & bitonic-sort top-512 compressed indices when n_comp > 512 and comp_mask is active
    int n_raw = min(pos + 1, p.window);
    int n_comp = (p.has_comp_counts != 0 && p.has_comp_kv != 0)
        ? ((p.is_batch != 0) ? d_comp_counts[m] : d_comp_counts[0])
        : 0;
    device const uchar* comp_mask_m = (p.has_comp_mask != 0)
        ? (comp_mask_batch + (ulong)m * (ulong)p.comp_mask_stride)
        : nullptr;
    int use_comp_indices = (n_comp > 512 && p.has_comp_mask != 0) ? 1 : 0;
    int eff_comp = n_comp;

    if (use_comp_indices != 0) {
        if (tid == 0u) atomic_store_explicit(&s_num_comp, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c = (int)tid; c < n_comp; c += 256) {
            if (comp_mask_m[c] != 0u) {
                int idx = atomic_fetch_add_explicit(&s_num_comp, 1, memory_order_relaxed);
                if (idx < 512) s_comp_indices[idx] = c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        eff_comp = min(atomic_load_explicit(&s_num_comp, memory_order_relaxed), 512);
        for (int idx = eff_comp + (int)tid; idx < 512; idx += 256) {
            s_comp_indices[idx] = 0x7FFFFFFF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int low_mask = j - 1;
                int i = (((int)tid & ~low_mask) << 1) | ((int)tid & low_mask);
                int ij = i | j;
                int a = s_comp_indices[i];
                int b = s_comp_indices[ij];
                bool asc = ((i & k) == 0);
                if ((a > b) == asc) {
                    s_comp_indices[i]  = b;
                    s_comp_indices[ij] = a;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    int cache_len = n_raw + eff_comp;
    if (p.max_cache_len > 0 && cache_len > p.max_cache_len) cache_len = p.max_cache_len;
    if (cache_len < 1) cache_len = 1;

    int raw_start     = (pos + 1 > p.window) ? ((pos + 1) % p.window) : 0;
    int first_raw_pos = (pos + 1 > p.window) ? (pos + 1 - p.window) : 0;

    // 4. Online Flash Softmax in 32-token tiles (8 threads per KV dot product, 256 threads = 32 KV vectors/tile)
    uint vec_id   = tid >> 3;  // 0..31
    uint vec_lane = tid & 7u;  // 0..7
    int d0 = (int)(tid * 2u);
    int d1 = d0 + 1;

    float running_max = (p.has_attn_sink != 0) ? attn_sink[h] : -1e38f;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t_base = 0; t_base < cache_len; t_base += 32) {
        int chunk_len = min(32, cache_len - t_base);
        int t = t_base + (int)vec_id;
        float dot = 0.0f;
        if ((int)vec_id < chunk_len) {
            device const ushort* kv_t = nullptr;
            if (t < n_raw) {
                if (p.is_batch != 0) {
                    int tau = first_raw_pos + t;
                    kv_t = (tau < start_pos)
                        ? (raw_kv + (ulong)(tau % p.window) * (ulong)p.head_dim)
                        : (batch_kv + (ulong)(tau - start_pos) * (ulong)p.head_dim);
                } else {
                    int raw_slot = (raw_start + t) % p.window;
                    kv_t = raw_kv + (ulong)raw_slot * (ulong)p.head_dim;
                }
            } else {
                int comp_slot = (use_comp_indices != 0) ? s_comp_indices[t - n_raw] : (t - n_raw);
                kv_t = comp_kv + (ulong)comp_slot * (ulong)p.head_dim;
            }

            for (int bd = (int)vec_lane * 4; bd < p.head_dim; bd += 32) {
                dot += s_q[bd + 0] * imp_bf16_to_fp32(kv_t[bd + 0])
                     + s_q[bd + 1] * imp_bf16_to_fp32(kv_t[bd + 1])
                     + s_q[bd + 2] * imp_bf16_to_fp32(kv_t[bd + 2])
                     + s_q[bd + 3] * imp_bf16_to_fp32(kv_t[bd + 3]);
            }
            dot += simd_shuffle_xor(dot, 4u);
            dot += simd_shuffle_xor(dot, 2u);
            dot += simd_shuffle_xor(dot, 1u);
            if (vec_lane == 0u) s_tile_scores[vec_id] = dot * p.scale;
        } else if (vec_lane == 0u) {
            s_tile_scores[vec_id] = -1e38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {
            float sc = ((int)lane < chunk_len) ? s_tile_scores[lane] : -1e38f;
            float tile_max = simd_max(sc);
            float new_max = max(running_max, tile_max);
            float alpha = (running_max <= -1e37f) ? 0.0f : exp(running_max - new_max);
            float exp_s = ((int)lane < chunk_len) ? exp(sc - new_max) : 0.0f;
            float tile_sum = simd_sum(exp_s);
            s_tile_scores[lane] = exp_s;
            if (lane == 0u) {
                s_new_max = new_max;
                s_alpha   = alpha;
                s_red[0]  = tile_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        running_max = s_new_max;
        float alpha = s_alpha;
        running_sum = running_sum * alpha + s_red[0];
        acc0 *= alpha;
        acc1 *= alpha;

        if (d0 < p.head_dim) {
            for (int j = 0; j < chunk_len; ++j) {
                float w = s_tile_scores[j];
                if (w == 0.0f) continue;
                int tj = t_base + j;
                device const ushort* kv_t = nullptr;
                if (tj < n_raw) {
                    if (p.is_batch != 0) {
                        int tau = first_raw_pos + tj;
                        kv_t = (tau < start_pos)
                            ? (raw_kv + (ulong)(tau % p.window) * (ulong)p.head_dim)
                            : (batch_kv + (ulong)(tau - start_pos) * (ulong)p.head_dim);
                    } else {
                        int raw_slot = (raw_start + tj) % p.window;
                        kv_t = raw_kv + (ulong)raw_slot * (ulong)p.head_dim;
                    }
                } else {
                    int comp_slot = (use_comp_indices != 0) ? s_comp_indices[tj - n_raw] : (tj - n_raw);
                    kv_t = comp_kv + (ulong)comp_slot * (ulong)p.head_dim;
                }
                acc0 += w * imp_bf16_to_fp32(kv_t[d0]);
                if (d1 < p.head_dim) acc1 += w * imp_bf16_to_fp32(kv_t[d1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.has_attn_sink != 0) {
        running_sum += exp(attn_sink[h] - running_max);
    }
    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    if (d0 < p.head_dim) s_out[d0] = acc0 * inv_sum;
    if (d1 < p.head_dim) s_out[d1] = acc1 * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Inverse RoPE on tail rope_dim & store BF16 output
    if ((int)tid < half_rope) {
        int pair_id = (int)tid;
        int base_idx = (p.head_dim - p.rope_dim) + 2 * pair_id;
        float y0 = s_out[base_idx + 0];
        float y1 = s_out[base_idx + 1];
        float cos_v =  freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2)];
        float sin_v = -freq_table[(ulong)pos * (ulong)(half_rope * 2) + (ulong)(pair_id * 2 + 1)];
        s_out[base_idx + 0] = y0 * cos_v - y1 * sin_v;
        s_out[base_idx + 1] = y0 * sin_v + y1 * cos_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d0 < p.head_dim) out_mh[d0] = imp_fp32_to_bf16(s_out[d0]);
    if (d1 < p.head_dim) out_mh[d1] = imp_fp32_to_bf16(s_out[d1]);
}

kernel void imp_accumulate_expert_freq_m1_kernel(
    device atomic_uint* expert_counts [[buffer(0)]],
    device int*         step_topk     [[buffer(1)]],
    device const int*   topk_idx      [[buffer(2)]],
    device const int*   track_flag    [[buffer(3)]],
    constant int&       layer_id      [[buffer(4)]],
    constant int&       stride        [[buffer(5)]],
    constant int&       n_experts     [[buffer(6)]],
    constant int&       top_k         [[buffer(7)]],
    constant int&       has_step_topk [[buffer(8)]],
    constant int&       has_track     [[buffer(9)]],
    uint gid                          [[thread_position_in_grid]])
{
    int k = (int)gid;
    if (k >= top_k) return;
    if (has_track != 0 && track_flag[0] == 0) return;
    int idx = topk_idx[k];
    if (idx >= 0 && idx < n_experts) {
        atomic_fetch_add_explicit(&expert_counts[(ulong)layer_id * (ulong)stride + (ulong)idx], 1u, memory_order_relaxed);
        if (has_step_topk != 0) step_topk[layer_id * top_k + k] = idx;
    }
}

kernel void imp_moe_route_top6_f32_kernel(
    device int*         topk_ids     [[buffer(0)]],
    device float*       topk_weights [[buffer(1)]],
    device const float* scores_f32   [[buffer(2)]],
    constant int&       n_experts    [[buffer(3)]],
    constant int&       top_k        [[buffer(4)]],
    constant float&     routed_scale [[buffer(5)]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup float s_scores[512];
    threadgroup int   s_indices[512];
    int cap_exp = min(n_experts, 512);
    for (int i = (int)tid; i < cap_exp; i += 256) {
        s_scores[i]  = scores_f32[i];
        s_indices[i] = i;
    }
    for (int i = cap_exp + (int)tid; i < 512; i += 256) {
        s_scores[i]  = -1e38f;
        s_indices[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (int i = 0; i < top_k; ++i) {
            int max_idx = i;
            float max_val = s_scores[i];
            for (int j = i + 1; j < cap_exp; ++j) {
                if (s_scores[j] > max_val) { max_val = s_scores[j]; max_idx = j; }
            }
            float ts = s_scores[i]; s_scores[i] = s_scores[max_idx]; s_scores[max_idx] = ts;
            int   ti = s_indices[i]; s_indices[i] = s_indices[max_idx]; s_indices[max_idx] = ti;
        }
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_scores[k];
        if (sum < 1e-6f) sum = 1e-6f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[k]     = s_indices[k];
            topk_weights[k] = (s_scores[k] / sum) * routed_scale;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  6. Ungated GQA FP8 Attention (Nemotron-H NoPE & Qwen 2.5 / VL M-RoPE)
// ════════════════════════════════════════════════════════════════════════════════

struct ImpQwen2GqaParams {
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int pos_scalar;
    int M;
    int max_seq_len;
    int has_d_pos;
    int has_q_norm;
    int has_k_norm;
    int has_mrope;
    float rope_theta;
    float eps;
};

inline int imp_mrope_eff_pos(int pos, int pair_idx, int v_start, int v_num) {
    if (v_num > 0 && v_start >= 0) {
        int grid_size = (v_num == 576) ? 24 : (int)rint(sqrt((float)v_num));
        if (grid_size < 1) grid_size = 1;
        if (pos >= v_start && pos < v_start + v_num) {
            int v_idx = pos - v_start;
            int r = v_idx / grid_size;
            int c = v_idx % grid_size;
            if (pair_idx < 16) return v_start;
            if (pair_idx < 40) return v_start + r;
            return v_start + c;
        } else if (pos >= v_start + v_num) {
            return pos - (v_num - grid_size);
        }
    }
    return pos;
}

kernel void imp_qwen2_gqa_write_kv_fp8_batch_kernel(
    device ushort*             k           [[buffer(0)]],
    device const ushort*       v           [[buffer(1)]],
    device const ushort*       k_norm_w    [[buffer(2)]],
    device uchar*              k_cache     [[buffer(3)]],
    device uchar*              v_cache     [[buffer(4)]],
    device const int*          d_pos       [[buffer(5)]],
    device const int*          d_mrope_pos [[buffer(6)]],
    constant ImpQwen2GqaParams& p          [[buffer(7)]],
    uint2 tgpig                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]])
{
    int kv_head = (int)tgpig.x;
    int m       = (int)tgpig.y;
    if (kv_head >= p.n_kv_heads || m >= p.M) return;

    int pos = (p.has_d_pos != 0) ? d_pos[m] : (p.pos_scalar + m);
    if (pos < 0 || pos >= p.max_seq_len) return;

    // 128 threads = 4 warps
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    threadgroup float s_k[256];
    threadgroup float s_red[4];

    ulong in_off = ((ulong)m * (ulong)p.n_kv_heads + (ulong)kv_head) * (ulong)p.head_dim;
    device ushort*       k_vec = k + in_off;
    device const ushort* v_vec = v + in_off;

    float k_sq = 0.0f;
    for (int i = (int)tid; i < p.head_dim; i += 128) {
        float val = imp_bf16_to_fp32(k_vec[i]);
        s_k[i] = val;
        k_sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_k_norm != 0) {
        k_sq = simd_sum(k_sq);
        if (lane == 0u) s_red[warp] = k_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 4u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / (float)p.head_dim + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rrms = s_red[0];
        for (int i = (int)tid; i < p.head_dim; i += 128) {
            s_k[i] *= rrms * imp_bf16_to_fp32(k_norm_w[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.rope_theta > 0.0f) {
        int v_start = (p.has_mrope != 0) ? d_mrope_pos[0] : -1;
        int v_num   = (p.has_mrope != 0) ? d_mrope_pos[1] : 0;
        int half_rot = p.head_dim / 2;
        for (int i = (int)tid; i < half_rot; i += 128) {
            int eff_pos = imp_mrope_eff_pos(pos, i, v_start, v_num);
            float freq = 1.0f / pow(p.rope_theta, (float)(2 * i) / (float)p.head_dim);
            float angle = (float)eff_pos * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);
            float k0 = s_k[i];
            float k1 = s_k[i + half_rot];
            s_k[i]            = k0 * cos_a - k1 * sin_a;
            s_k[i + half_rot] = k0 * sin_a + k1 * cos_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong cache_off = ((ulong)pos * (ulong)p.n_kv_heads + (ulong)kv_head) * (ulong)p.head_dim;
    for (int i = (int)tid; i < p.head_dim; i += 128) {
        k_vec[i] = imp_fp32_to_bf16(s_k[i]);
        k_cache[cache_off + (ulong)i] = imp_fp32_to_fp8_e4m3(s_k[i]);
        v_cache[cache_off + (ulong)i] = imp_fp32_to_fp8_e4m3(imp_bf16_to_fp32(v_vec[i]));
    }
}

kernel void imp_qwen2_gqa_compute_attn_fp8_batch_kernel(
    device ushort*             out         [[buffer(0)]],
    device const ushort*       q           [[buffer(1)]],
    device const ushort*       q_norm_w    [[buffer(2)]],
    device const uchar*        k_cache     [[buffer(3)]],
    device const uchar*        v_cache     [[buffer(4)]],
    device const int*          d_pos       [[buffer(5)]],
    device const int*          d_mrope_pos [[buffer(6)]],
    constant ImpQwen2GqaParams& p          [[buffer(7)]],
    uint2 tgpig                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]])
{
    int q_head = (int)tgpig.x;
    int m      = (int)tgpig.y;
    if (q_head >= p.n_q_heads || m >= p.M) return;

    int pos = (p.has_d_pos != 0) ? d_pos[m] : (p.pos_scalar + m);
    if (pos < 0) pos = 0;
    if (pos >= p.max_seq_len) pos = p.max_seq_len - 1;

    int kv_head = q_head / max(1, p.n_q_heads / p.n_kv_heads);

    // 128 threads = 4 warps; total threadgroup memory < 2 KB!
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    threadgroup float s_q[256];
    threadgroup float s_red[4];
    threadgroup float s_tile_scores[32];
    threadgroup float s_new_max;
    threadgroup float s_alpha;

    ulong q_off = ((ulong)m * (ulong)p.n_q_heads + (ulong)q_head) * (ulong)p.head_dim;
    device const ushort* q_in    = q + q_off;
    device ushort*       out_vec = out + q_off;

    float q_sq = 0.0f;
    for (int i = (int)tid; i < p.head_dim; i += 128) {
        float val = imp_bf16_to_fp32(q_in[i]);
        s_q[i] = val;
        q_sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_q_norm != 0) {
        q_sq = simd_sum(q_sq);
        if (lane == 0u) s_red[warp] = q_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 4u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / (float)p.head_dim + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rrms = s_red[0];
        for (int i = (int)tid; i < p.head_dim; i += 128) {
            s_q[i] *= rrms * imp_bf16_to_fp32(q_norm_w[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.rope_theta > 0.0f) {
        int v_start = (p.has_mrope != 0) ? d_mrope_pos[0] : -1;
        int v_num   = (p.has_mrope != 0) ? d_mrope_pos[1] : 0;
        int half_rot = p.head_dim / 2;
        for (int i = (int)tid; i < half_rot; i += 128) {
            int eff_pos = imp_mrope_eff_pos(pos, i, v_start, v_num);
            float freq = 1.0f / pow(p.rope_theta, (float)(2 * i) / (float)p.head_dim);
            float angle = (float)eff_pos * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);
            float q0 = s_q[i];
            float q1 = s_q[i + half_rot];
            s_q[i]            = q0 * cos_a - q1 * sin_a;
            s_q[i + half_rot] = q0 * sin_a + q1 * cos_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float scale = rsqrt((float)p.head_dim);
    float running_max = -1e38f;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = (int)tid;
    int d1 = d0 + 128;

    // 4 threads per token -> 128 threads evaluate 32 tokens per tile!
    uint vec_id   = tid >> 2; // 0..31
    uint vec_lane = tid & 3u; // 0..3

    for (int t_base = 0; t_base <= pos; t_base += 32) {
        int chunk_len = min(32, pos + 1 - t_base);
        if ((int)vec_id < chunk_len) {
            int t = t_base + (int)vec_id;
            device const uchar* k_t = k_cache + ((ulong)t * (ulong)p.n_kv_heads + (ulong)kv_head) * (ulong)p.head_dim;
            float dot = 0.0f;
            for (int bd = (int)vec_lane * 4; bd < p.head_dim; bd += 16) {
                uint w4 = *((device const uint*)(k_t + bd));
                dot += s_q[bd + 0] * imp_fp8_e4m3_to_fp32((uchar)(w4 & 0xFFu))
                     + s_q[bd + 1] * imp_fp8_e4m3_to_fp32((uchar)((w4 >> 8) & 0xFFu))
                     + s_q[bd + 2] * imp_fp8_e4m3_to_fp32((uchar)((w4 >> 16) & 0xFFu))
                     + s_q[bd + 3] * imp_fp8_e4m3_to_fp32((uchar)(w4 >> 24));
            }
            dot += simd_shuffle_xor(dot, 2u);
            dot += simd_shuffle_xor(dot, 1u);
            if (vec_lane == 0u) s_tile_scores[vec_id] = dot * scale;
        } else if (vec_lane == 0u) {
            s_tile_scores[vec_id] = -1e38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {
            float sc = ((int)lane < chunk_len) ? s_tile_scores[lane] : -1e38f;
            float tile_max = simd_max(sc);
            float new_max = max(running_max, tile_max);
            float alpha = (running_max <= -1e37f) ? 0.0f : exp(running_max - new_max);
            float exp_s = ((int)lane < chunk_len) ? exp(sc - new_max) : 0.0f;
            float tile_sum = simd_sum(exp_s);
            s_tile_scores[lane] = exp_s;
            if (lane == 0u) {
                s_new_max = new_max;
                s_alpha   = alpha;
                s_red[0]  = tile_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        running_max = s_new_max;
        float alpha = s_alpha;
        running_sum = running_sum * alpha + s_red[0];
        acc0 *= alpha;
        acc1 *= alpha;

        for (int j = 0; j < chunk_len; ++j) {
            float w = s_tile_scores[j];
            if (w == 0.0f) continue;
            device const uchar* v_t = v_cache + ((ulong)(t_base + j) * (ulong)p.n_kv_heads + (ulong)kv_head) * (ulong)p.head_dim;
            if (d0 < p.head_dim) acc0 += w * imp_fp8_e4m3_to_fp32(v_t[d0]);
            if (d1 < p.head_dim) acc1 += w * imp_fp8_e4m3_to_fp32(v_t[d1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_sum = 1.0f / (running_sum + 1e-8f);
    if (d0 < p.head_dim) out_vec[d0] = imp_fp32_to_bf16(acc0 * inv_sum);
    if (d1 < p.head_dim) out_vec[d1] = imp_fp32_to_bf16(acc1 * inv_sum);
}

kernel void imp_hc_head_reduce_kernel(
    device ushort*       hidden   [[buffer(0)]],
    device const ushort* hc_state [[buffer(1)]],
    device const float*  mixes    [[buffer(2)]],
    device const float*  scale    [[buffer(3)]],
    device const float*  base     [[buffer(4)]],
    constant int&        dim      [[buffer(5)]],
    constant int&        hc       [[buffer(6)]],
    uint gid                      [[thread_position_in_grid]])
{
    int d = (int)gid;
    if (d >= dim) return;
    float s = scale[0];
    float sum = 0.0f;
    for (int h = 0; h < hc; ++h) {
        float arg = mixes[h] * s + base[h];
        float w = 1.0f / (1.0f + exp(-arg)) + 1e-6f;
        sum += w * imp_bf16_to_fp32(hc_state[(ulong)h * (ulong)dim + (ulong)d]);
    }
    hidden[d] = imp_fp32_to_bf16(sum);
}
