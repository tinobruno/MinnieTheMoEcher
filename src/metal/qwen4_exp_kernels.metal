// ============================================================================
// Native Apple Silicon Metal Kernels for Qwen3.8-Flash-Next (`qwen4_*` / QWEN4_EXP)
// & DFlash2 Block-Diffusion Speculative Drafter + Sub-ms Recurrent Rollback
// Concatenated after `qf4_kernels.metal` by MetalContext & `scripts/embed_web.py`.
// ============================================================================

constant int Q4E_N_EMBD              = 2560;
constant int Q4E_N_STREAMS           = 4;
constant int Q4E_STREAM_TOTAL        = 10240;
constant int Q4E_HC_RANK             = 320;
constant int Q4E_PLE_HIST            = 9;
constant int Q4E_PLE_DIL             = 3;

constant int Q4E_GDN_N_K_HEAD        = 16;
constant int Q4E_GDN_N_V_HEAD        = 48;
constant int Q4E_GDN_HEAD_DIM        = 128;
constant int Q4E_GDN_QK_DIM          = 2048;
constant int Q4E_GDN_V_DIM           = 6144;
constant int Q4E_GDN_QKV_DIM         = 10240;

constant int Q4E_QSA_N_HEAD          = 24;
constant int Q4E_QSA_N_KV            = 2;
constant int Q4E_QSA_HEAD_DIM        = 256;
constant int Q4E_QSA_N_ROT           = 64;
constant float Q4E_QSA_THETA         = 10000000.0f;
constant int Q4E_QSA_IDX_HEADS       = 4;
constant int Q4E_QSA_IDX_DIM         = 128;
constant int Q4E_QSA_IDX_BLOCK       = 4;
constant int Q4E_QSA_MAX_SEL         = 2051;

constant int Q4E_N_EXPERTS           = 256;
constant int Q4E_N_EXPERTS_ACTIVE    = 10;
constant int Q4E_MOE_FF_DIM          = 640;
constant int Q4E_MOE_TILE_M          = 16;
constant int Q4E_SPEC_MAX_M          = 8;

constant int Q4E_DFLASH2_BLOCK       = 8;
constant int Q4E_DFLASH2_GAMMA       = 7;
constant int Q4E_DFLASH2_RANK        = 256;
constant int Q4E_DFLASH2_KV_RING     = 4096;
constant int Q4E_DFLASH2_HIDDEN      = 2560;
constant int Q4E_DFLASH2_Q_HEADS     = 32;
constant int Q4E_DFLASH2_KV_HEADS    = 8;
constant int Q4E_DFLASH2_HEAD_DIM    = 128;
constant int Q4E_DFLASH2_Q_DIM       = 4096;
constant int Q4E_DFLASH2_KV_DIM      = 1024;
constant int Q4E_DFLASH2_QKV_DIM     = 6144;
constant int Q4E_DFLASH2_INTER       = 7680;
constant int Q4E_DFLASH2_GROUPS      = 160;
constant float Q4E_DFLASH2_THETA     = 10000.0f;

struct Q4eGpuMutPtr {
    device float* p;
};

struct Q4eRangePtrs {
    device const uchar* gate[10];
    device const uchar* up[10];
    device const uchar* down[10];
};

struct Q4eMoETileTask {
    int   exp_id;
    int   n_toks;
    int   tok_idx[16];
    float tok_w[16];
};

inline void q4e_rope_neox_tg(threadgroup float* s_vec, int d, int n_rot, int pos, float theta) {
    int half_rot = n_rot >> 1;
    if (d >= half_rot) return;
    float freq = float(pos) * pow(theta, -2.0f * float(d) / float(n_rot));
    float s = sin(freq);
    float c = cos(freq);
    float v0 = s_vec[d];
    float v1 = s_vec[d + half_rot];
    s_vec[d]            = v0 * c - v1 * s;
    s_vec[d + half_rot] = v0 * s + v1 * c;
}

inline float q4e_dot_bf16x8(uint4 wv, float4 x0, float4 x1) {
    return as_type<float>(wv.x << 16) * x0.x
         + as_type<float>(wv.x & 0xFFFF0000u) * x0.y
         + as_type<float>(wv.y << 16) * x0.z
         + as_type<float>(wv.y & 0xFFFF0000u) * x0.w
         + as_type<float>(wv.z << 16) * x1.x
         + as_type<float>(wv.z & 0xFFFF0000u) * x1.y
         + as_type<float>(wv.w << 16) * x1.z
         + as_type<float>(wv.w & 0xFFFF0000u) * x1.w;
}

// ============================================================================
// 1. 4-Stream Hyper-Connection Gated Residual Read & Write
// ============================================================================

struct Q4eGrNormParams {
    float eps;
    uint  has_prev_sub;
    uint  has_q8_out;
};

kernel void q4e_gr_stream_rmsnorm_kernel(
    device float* R [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* normed [[buffer(2)]],
    device const float* prev_sub_out [[buffer(3)]],
    device const float* prev_gates [[buffer(4)]],
    device Qf4BlockQ8_1* normed_q8 [[buffer(5)]],
    constant Q4eGrNormParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int s = int(tgpig.x); // 0..3
    int m = int(tgpig.y); // 0..M-1

    device float* rs         = R      + (ulong(m) * Q4E_N_STREAMS + ulong(s)) * Q4E_N_EMBD;
    device float* ns         = normed + (ulong(m) * Q4E_N_STREAMS + ulong(s)) * Q4E_N_EMBD;
    device const float* nw_s = norm_w + ulong(s) * Q4E_N_EMBD;

    float ss = 0.0f;
    if (p.has_prev_sub != 0) {
        float pg = prev_gates[ulong(m) * Q4E_N_STREAMS + ulong(s)];
        device const float* sub_m = prev_sub_out + ulong(m) * Q4E_N_EMBD;
        for (int j = int(tid); j < Q4E_N_EMBD; j += 256) {
            float v = rs[j] + pg * sub_m[j];
            rs[j] = v;
            ss += v * v;
        }
    } else {
        for (int j = int(tid); j < Q4E_N_EMBD; j += 256) {
            float v = rs[j];
            ss += v * v;
        }
    }

    float rstd = rsqrt(qf4_block_sum<8>(ss, smem, tid) * (1.0f / float(Q4E_N_EMBD)) + p.eps);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    for (int pass = 0; pass < 10; ++pass) {
        int j = pass * 256 + int(tid);
        float val = rs[j] * rstd * nw_s[j];
        ns[j] = val;
        if (p.has_q8_out != 0) {
            device Qf4BlockQ8_1* blk = normed_q8 + (ulong(m) * Q4E_N_STREAMS + ulong(s)) * (Q4E_N_EMBD / 32) + ulong(pass * 8) + warp;
            qf4_write_q8_1_lane(blk, val, lane);
        }
    }
}

struct Q4eGrDownParams {
    uint hc_is_q8_0;
    uint has_inject;
};

kernel void q4e_gr_down_inject_kernel(
    device const uchar* down_w [[buffer(0)]],
    device const ushort* inject_bf16 [[buffer(1)]],
    device const float* normed [[buffer(2)]],
    device const Qf4BlockQ8_1* normed_q8 [[buffer(3)]],
    device float* h_out [[buffer(4)]],
    device float* gates_out [[buffer(5)]],
    constant Q4eGrDownParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int r = int(tgpig.x); // 0..319 (down) or 320..323 (inject)
    int m = int(tgpig.y);

    device const float* nm = normed + ulong(m) * Q4E_STREAM_TOTAL;
    float acc = 0.0f;

    if (r < Q4E_HC_RANK) {
        if (p.hc_is_q8_0 != 0) {
            device const uchar* w_row = down_w + ulong(r) * ulong((Q4E_STREAM_TOTAL / 32) * 34);
            device const Qf4BlockQ8_1* xq_m = normed_q8 + ulong(m) * (Q4E_STREAM_TOTAL / 32);
            acc = qf4_subwarp_row_dot_partial<256>(QF4_TYPE_Q8_0, w_row, xq_m, Q4E_STREAM_TOTAL, int(tid));
        } else {
            device const uint4* w4 = (device const uint4*)((device const ushort*)down_w + ulong(r) * Q4E_STREAM_TOTAL);
            device const float4* x4 = (device const float4*)nm;
            for (int j = int(tid); j < Q4E_STREAM_TOTAL / 8; j += 256) {
                acc += q4e_dot_bf16x8(w4[j], x4[j * 2 + 0], x4[j * 2 + 1]);
            }
        }
    } else if (p.has_inject != 0 && r < Q4E_HC_RANK + Q4E_N_STREAMS) {
        device const uint4* w4 = (device const uint4*)(inject_bf16 + ulong(r - Q4E_HC_RANK) * Q4E_STREAM_TOTAL);
        device const float4* x4 = (device const float4*)nm;
        for (int j = int(tid); j < Q4E_STREAM_TOTAL / 8; j += 256) {
            acc += q4e_dot_bf16x8(w4[j], x4[j * 2 + 0], x4[j * 2 + 1]);
        }
    }

    float dot = qf4_block_sum<8>(acc, smem, tid);
    if (tid == 0) {
        float x = dot * (1.0f / float(Q4E_N_STREAMS));
        if (r < Q4E_HC_RANK) {
            h_out[ulong(m) * Q4E_HC_RANK + ulong(r)] = x / (1.0f + exp(-x));
        } else if (p.has_inject != 0 && r < Q4E_HC_RANK + Q4E_N_STREAMS) {
            gates_out[ulong(m) * Q4E_N_STREAMS + ulong(r - Q4E_HC_RANK)] = 2.0f / (1.0f + exp(-x));
        }
    }
}

struct Q4eGrUpParams {
    uint hc_is_q8_0;
    uint has_q8_out;
    uint has_q8_peer;
};

kernel void q4e_gr_up_mean_q8_1_kernel(
    device const uchar* up_w [[buffer(0)]],
    device const float* h_in [[buffer(1)]],
    device const float* normed [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    device Qf4BlockQ8_1* x_q8_1_out [[buffer(4)]],
    device Qf4BlockQ8_1* x_q8_1_peer_out [[buffer(5)]],
    constant Q4eGrUpParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sh[Q4E_HC_RANK];
    threadgroup Qf4BlockQ8_1 sh_q8[Q4E_HC_RANK / 32];
    threadgroup float s_x_out[32];

    int bx = int(tgpig.x); // 0..79
    int m  = int(tgpig.y);

    device const float* h_m      = h_in   + ulong(m) * Q4E_HC_RANK;
    device const float* normed_m = normed + ulong(m) * Q4E_STREAM_TOTAL;
    device float*       x_out_m  = x_out  + ulong(m) * Q4E_N_EMBD;

    if (p.hc_is_q8_0 != 0) {
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        for (int k = int(warp); k < Q4E_HC_RANK / 32; k += 8) {
            float xi = qf4_finite_q8(h_m[k * 32 + int(lane)]);
            float amax = simd_max(fabs(xi));
            float sum  = simd_sum(xi);
            float d    = amax * (1.0f / 127.0f);
            sh_q8[k].qs[lane] = (amax == 0.0f) ? char(0) : char(round(xi / d));
            if (lane == 0) sh_q8[k].ds = half2(half(d), half(sum));
        }
    } else {
        for (int i = int(tid); i < Q4E_HC_RANK; i += 256) {
            sh[i] = h_m[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c        = int(tid >> 3); // 0..31 (one col per 8-lane subwarp)
    int sub_lane = int(tid & 7u); // 0..7
    int col      = bx * 32 + c;

    float val = 0.0f;
    for (int s = 0; s < Q4E_N_STREAMS; ++s) {
        float a = 0.0f;
        if (p.hc_is_q8_0 != 0) {
            device const uchar* rs = up_w + ulong(s * Q4E_N_EMBD + col) * ulong((Q4E_HC_RANK / 32) * 34);
            for (int k = 0; k < Q4E_HC_RANK / 32; ++k) {
                device const uchar* bq = rs + k * 34;
                int w4 = qf4_get_int_b2(bq + 2, sub_lane);
                int dp = qf4_dp4a(w4, QF4_Q8_I32(sh_q8[k], sub_lane), 0);
                a += (qf4_read_half(bq) * float(sh_q8[k].ds.x)) * float(dp);
            }
        } else {
            device const uint4* rs = (device const uint4*)((device const ushort*)up_w + ulong(s * Q4E_N_EMBD + col) * Q4E_HC_RANK);
            threadgroup const float4* sh4 = (threadgroup const float4*)sh;
            for (int k = sub_lane; k < Q4E_HC_RANK / 8; k += 8) {
                a += q4e_dot_bf16x8(rs[k], sh4[k * 2 + 0], sh4[k * 2 + 1]);
            }
        }
        float sum_a = qf4_subwarp_sum<8>(a);
        if (sub_lane == 0) {
            float g = 1.0f / (1.0f + exp(-sum_a));
            val += g * normed_m[s * Q4E_N_EMBD + col];
        }
    }

    if (sub_lane == 0) {
        float out_v = 0.25f * val;
        x_out_m[col] = out_v;
        s_x_out[c]   = out_v;
    }

    if (p.has_q8_out != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float xi   = qf4_finite_q8(s_x_out[tid]);
            float amax = simd_max(fabs(xi));
            float sum  = simd_sum(xi);
            float d    = amax * (1.0f / 127.0f);
            char  q    = (amax == 0.0f) ? char(0) : char(round(xi / d));
            half2 dsv  = half2(half(d), half(sum));
            device Qf4BlockQ8_1* blk = x_q8_1_out + ulong(m) * (Q4E_N_EMBD / 32) + ulong(bx);
            blk->qs[tid] = q;
            if (tid == 0) blk->ds = dsv;
            if (p.has_q8_peer != 0) {
                device Qf4BlockQ8_1* pblk = x_q8_1_peer_out + ulong(m) * (Q4E_N_EMBD / 32) + ulong(bx);
                pblk->qs[tid] = q;
                if (tid == 0) pblk->ds = dsv;
            }
        }
    }
}

kernel void q4e_gr_apply_write_kernel(
    device float* R [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const float* gates [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int idx4 = int(tgpig.x) * 256 + int(tid);
    if (idx4 >= Q4E_N_EMBD / 4) return;
    int m = int(tgpig.y);

    float4 g   = ((device const float4*)gates)[m];
    float4 sub = ((device const float4*)(sub_out + ulong(m) * Q4E_N_EMBD))[idx4];
    device float* r_m = R + ulong(m) * Q4E_STREAM_TOTAL;

    device float4* r0 = ((device float4*)(r_m + 0 * Q4E_N_EMBD)) + idx4;
    device float4* r1 = ((device float4*)(r_m + 1 * Q4E_N_EMBD)) + idx4;
    device float4* r2 = ((device float4*)(r_m + 2 * Q4E_N_EMBD)) + idx4;
    device float4* r3 = ((device float4*)(r_m + 3 * Q4E_N_EMBD)) + idx4;

    *r0 = *r0 + g.x * sub;
    *r1 = *r1 + g.y * sub;
    *r2 = *r2 + g.z * sub;
    *r3 = *r3 + g.w * sub;
}

kernel void q4e_gr_inject_and_write_kernel(
    device const ushort* inject_bf16 [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device const float* sub_out [[buffer(2)]],
    device float* R [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int s = int(tgpig);
    device const ushort* row = inject_bf16 + ulong(s) * Q4E_STREAM_TOTAL;

    float acc = 0.0f;
    for (int j = int(tid); j < Q4E_STREAM_TOTAL; j += 256) {
        acc += qf4_bf16_to_fp32(row[j]) * normed[j];
    }
    float inj  = qf4_block_sum<8>(acc, smem, tid);
    float gate = 2.0f / (1.0f + exp(-inj * (1.0f / float(Q4E_N_STREAMS))));

    device float* rs = R + ulong(s) * Q4E_N_EMBD;
    for (int j = int(tid); j < Q4E_N_EMBD; j += 256) {
        rs[j] += gate * sub_out[j];
    }
}

// ============================================================================
// 2. Layer 1 PLE + 16-Head N-Gram Gated Dilated Conv
// ============================================================================

kernel void q4e_ple_iq4nl_dequant_kernel(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device Qf4BlockQ8_1* q8_out [[buffer(2)]],
    constant uint& has_q8 [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint b = tgpig; // 0 .. M*80 - 1
    device const uchar* blk = src + ulong(b) * 18ul;
    float d = qf4_read_half(blk);
    uchar q = blk[2 + (lane & 15u)];
    int nib = (lane < 16u) ? int(q & 0x0Fu) : int(q >> 4);
    float val = d * float(qf4_kvalues_iq4nl[nib]);
    dst[b * 32u + lane] = val;

    if (has_q8 != 0) {
        qf4_write_q8_1_lane(q8_out + b, val, lane);
    }
}

kernel void q4e_ple_gate_kernel(
    device const float* R [[buffer(0)]],
    device const float* key [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device const float* nk [[buffer(3)]],
    device const float* nq [[buffer(4)]],
    device const float* nc [[buffer(5)]],
    device float* gated [[buffer(6)]],
    device float* normd [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int c = int(tgpig.x); // 0..3
    int m = int(tgpig.y); // 0..M-1
    int stream_off = c * Q4E_N_EMBD;
    ulong tok_off  = ulong(m) * Q4E_STREAM_TOTAL + ulong(stream_off);
    device const float* val_m = value + ulong(m) * Q4E_N_EMBD;

    float sk = 0.0f, sq = 0.0f;
    for (int i = int(tid); i < Q4E_N_EMBD; i += 256) {
        float kv = key[tok_off + ulong(i)];
        float qv = R[tok_off + ulong(i)];
        sk += kv * kv;
        sq += qv * qv;
    }
    float rk = rsqrt(qf4_block_sum<8>(sk, smem, tid) / float(Q4E_N_EMBD) + eps);
    float rq = rsqrt(qf4_block_sum<8>(sq, smem, tid) / float(Q4E_N_EMBD) + eps);

    float dot = 0.0f;
    for (int i = int(tid); i < Q4E_N_EMBD; i += 256) {
        float kn = key[tok_off + ulong(i)] * rk * nk[stream_off + i];
        float qn = R[tok_off + ulong(i)]   * rq * nq[stream_off + i];
        dot += kn * qn;
    }
    float s = qf4_block_sum<8>(dot, smem, tid) * rsqrt(float(Q4E_N_EMBD));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float gate = 1.0f / (1.0f + exp(-sgn * sqrt(max(fabs(s), 1e-6f))));

    float sg = 0.0f;
    for (int i = int(tid); i < Q4E_N_EMBD; i += 256) {
        float gv = val_m[i] * gate;
        gated[tok_off + ulong(i)] = gv;
        sg += gv * gv;
    }
    float rg = rsqrt(qf4_block_sum<8>(sg, smem, tid) / float(Q4E_N_EMBD) + eps);
    for (int i = int(tid); i < Q4E_N_EMBD; i += 256) {
        normd[tok_off + ulong(i)] = gated[tok_off + ulong(i)] * rg * nc[stream_off + i];
    }
}

struct Q4ePleConvParams {
    int  M;
    uint has_ckpt_hist;
    uint has_save_normd;
};

kernel void q4e_ple_conv_update_kernel(
    device float* R [[buffer(0)]],
    device const float* gated [[buffer(1)]],
    device const float* normd [[buffer(2)]],
    device const half* conv_w_f16 [[buffer(3)]],
    device float* hist [[buffer(4)]],
    device float* ckpt_hist [[buffer(5)]],
    device float* save_normd [[buffer(6)]],
    constant Q4ePleConvParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    int ch = int(gid);
    if (ch >= Q4E_STREAM_TOTAL) return;

    float pad[Q4E_PLE_HIST + 1];
    for (int i = 0; i < Q4E_PLE_HIST; ++i) {
        float hv = hist[i * Q4E_STREAM_TOTAL + ch];
        pad[i] = hv;
        if (p.has_ckpt_hist != 0) {
            ckpt_hist[i * Q4E_STREAM_TOTAL + ch] = hv;
        }
    }

    device const half* w = conv_w_f16 + ch * 4;
    float w0 = float(w[0]);
    float w1 = float(w[1]);
    float w2 = float(w[2]);
    float w3 = float(w[3]);

    for (int m = 0; m < p.M; ++m) {
        ulong off = ulong(m) * Q4E_STREAM_TOTAL + ulong(ch);
        float nv = normd[off];
        pad[Q4E_PLE_HIST] = nv;
        if (p.has_save_normd != 0) {
            save_normd[off] = nv;
        }
        float s = w0 * pad[Q4E_PLE_HIST - 3 * Q4E_PLE_DIL]
                + w1 * pad[Q4E_PLE_HIST - 2 * Q4E_PLE_DIL]
                + w2 * pad[Q4E_PLE_HIST - 1 * Q4E_PLE_DIL]
                + w3 * pad[Q4E_PLE_HIST];
        float silu_s = s / (1.0f + exp(-s));
        R[off] += gated[off] + silu_s;
        for (int i = 0; i < Q4E_PLE_HIST; ++i) {
            pad[i] = pad[i + 1];
        }
    }

    for (int i = 0; i < Q4E_PLE_HIST; ++i) {
        hist[i * Q4E_STREAM_TOTAL + ch] = pad[i];
    }
}

// ============================================================================
// 3. 36 Gated DeltaNet (GDN) Layers
// ============================================================================

kernel void q4e_gdn_alpha_beta_kernel(
    device const ushort* w_alpha_bf16 [[buffer(0)]],
    device const ushort* w_beta_bf16 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* gate [[buffer(5)]],
    device float* beta [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup float s_x[Q4E_N_EMBD];
    uint lane = tid2.x;
    uint warp = tid2.y;
    uint tid  = warp * 32u + lane;
    int m     = int(tgpig.y);

    device const float4* x_in4 = (device const float4*)(x + ulong(m) * Q4E_N_EMBD);
    for (int i = int(tid); i < Q4E_N_EMBD / 4; i += 256) {
        ((threadgroup float4*)s_x)[i] = x_in4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int h = int(tgpig.x) * 8 + int(warp); // 0..47
    if (h >= Q4E_GDN_N_V_HEAD) return;

    device const uint4*  wa4 = (device const uint4*)(w_alpha_bf16 + ulong(h) * Q4E_N_EMBD);
    device const uint4*  wb4 = (device const uint4*)(w_beta_bf16  + ulong(h) * Q4E_N_EMBD);
    threadgroup const float4* sx4 = (threadgroup const float4*)s_x;

    float acc_a = 0.0f, acc_b = 0.0f;
    for (int j = int(lane); j < Q4E_N_EMBD / 8; j += 32) {
        float4 x0 = sx4[j * 2 + 0];
        float4 x1 = sx4[j * 2 + 1];
        acc_a += q4e_dot_bf16x8(wa4[j], x0, x1);
        acc_b += q4e_dot_bf16x8(wb4[j], x0, x1);
    }
    acc_a = simd_sum(acc_a);
    acc_b = simd_sum(acc_b);

    if (lane == 0) {
        float x_dt = acc_a + dt_bias[h];
        float sp   = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
        gate[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)] = ssm_a[h] * sp;
        beta[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)] = 1.0f / (1.0f + exp(-acc_b));
    }
}

struct Q4eGdnConvParams {
    int   M;
    float eps;
    uint  has_ckpt_conv;
    uint  has_save_qkv_raw;
    uint  has_save_qkv_conv;
};

kernel void q4e_gdn_conv_silu_batchM_kernel(
    device float* conv_state [[buffer(0)]],
    device const float* qkv_in [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device float* qkv_conv [[buffer(3)]],
    device float* ckpt_conv [[buffer(4)]],
    device float* save_qkv_raw [[buffer(5)]],
    device float* save_qkv_conv [[buffer(6)]],
    constant Q4eGdnConvParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[4];
    int b = int(tgpig); // 0..79
    int c = b * 128 + int(tid);
    if (c >= Q4E_GDN_QKV_DIM) return;

    float s0 = conv_state[0 * Q4E_GDN_QKV_DIM + c];
    float s1 = conv_state[1 * Q4E_GDN_QKV_DIM + c];
    float s2 = conv_state[2 * Q4E_GDN_QKV_DIM + c];
    if (p.has_ckpt_conv != 0) {
        ckpt_conv[0 * Q4E_GDN_QKV_DIM + c] = s0;
        ckpt_conv[1 * Q4E_GDN_QKV_DIM + c] = s1;
        ckpt_conv[2 * Q4E_GDN_QKV_DIM + c] = s2;
    }
    float4 w = ((device const float4*)conv_w)[c];
    bool is_qk = (b < 2 * Q4E_GDN_N_K_HEAD);
    float q_scale = (b < Q4E_GDN_N_K_HEAD) ? rsqrt(float(Q4E_GDN_HEAD_DIM)) : 1.0f;

    for (int m = 0; m < p.M; ++m) {
        ulong off = ulong(m) * Q4E_GDN_QKV_DIM + ulong(c);
        float s3 = qkv_in[off];
        if (p.has_save_qkv_raw != 0) save_qkv_raw[off] = s3;
        float v = s0 * w.x + s1 * w.y + s2 * w.z + s3 * w.w;
        float act = v / (1.0f + exp(-v));
        float out_c = act;
        if (is_qk) {
            float ss = qf4_block_sum<4>(act * act, smem, tid);
            out_c = act * rsqrt(ss + p.eps) * q_scale;
        }
        qkv_conv[off] = out_c;
        if (p.has_save_qkv_conv != 0) save_qkv_conv[off] = out_c;
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }

    conv_state[0 * Q4E_GDN_QKV_DIM + c] = s0;
    conv_state[1 * Q4E_GDN_QKV_DIM + c] = s1;
    conv_state[2 * Q4E_GDN_QKV_DIM + c] = s2;
}

struct Q4eGdnRecParams {
    int  M;
    uint has_ckpt_ssm;
};

kernel void q4e_gdn_recurrence_warp_batchM_kernel(
    device float* ssm_state [[buffer(0)]],
    device const float* qkv_conv [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float* out_buf [[buffer(4)]],
    device float* ckpt_ssm [[buffer(5)]],
    constant Q4eGdnRecParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup float4 s_q[8][32];
    threadgroup float4 s_k[8][32];

    int h        = int(tgpig.x >> 2);
    int j_blk    = int(tgpig.x & 3u) * 32;
    int lane     = int(tid2.x);
    int warp     = int(tid2.y);
    int j_base   = j_blk + warp * 4;
    int j_sub    = lane >> 3;
    int sub_lane = lane & 7;
    int j_col    = j_base + j_sub;
    int i_base   = lane * 4;
    int qk_h     = h % Q4E_GDN_N_K_HEAD;

    device float* S = ssm_state + ulong(h) * ulong(Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM);
    device float* S_ckpt = (p.has_ckpt_ssm != 0)
        ? (ckpt_ssm + ulong(h) * ulong(Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM))
        : nullptr;

    float4 s_reg[4];
    for (int g = 0; g < 4; ++g) {
        int i0 = (g * 8 + sub_lane) * 4;
        float4 sv = float4(
            S[(i0 + 0) * Q4E_GDN_HEAD_DIM + j_col],
            S[(i0 + 1) * Q4E_GDN_HEAD_DIM + j_col],
            S[(i0 + 2) * Q4E_GDN_HEAD_DIM + j_col],
            S[(i0 + 3) * Q4E_GDN_HEAD_DIM + j_col]);
        s_reg[g] = sv;
        if (S_ckpt != nullptr) {
            S_ckpt[(i0 + 0) * Q4E_GDN_HEAD_DIM + j_col] = sv.x;
            S_ckpt[(i0 + 1) * Q4E_GDN_HEAD_DIM + j_col] = sv.y;
            S_ckpt[(i0 + 2) * Q4E_GDN_HEAD_DIM + j_col] = sv.z;
            S_ckpt[(i0 + 3) * Q4E_GDN_HEAD_DIM + j_col] = sv.w;
        }
    }

    for (int m = 0; m < p.M; ++m) {
        device const float* qkv_m = qkv_conv + ulong(m) * Q4E_GDN_QKV_DIM;
        float4 q4 = *(device const float4*)(qkv_m + qk_h * Q4E_GDN_HEAD_DIM + i_base);
        float4 k4 = *(device const float4*)(qkv_m + Q4E_GDN_QK_DIM + qk_h * Q4E_GDN_HEAD_DIM + i_base);
        float kq_dot = simd_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);

        s_q[warp][lane] = q4;
        s_k[warp][lane] = k4;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float decay = exp(gate[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)]);
        float b     = beta[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)];
        float v_col = qkv_m[2 * Q4E_GDN_QK_DIM + h * Q4E_GDN_HEAD_DIM + j_col];

        float kv = 0.0f, qv = 0.0f;
        float4 kg_reg[4];
        for (int g = 0; g < 4; ++g) {
            float4 qg = s_q[warp][g * 8 + sub_lane];
            float4 kg = s_k[warp][g * 8 + sub_lane];
            kg_reg[g] = kg;
            s_reg[g] *= decay;
            kv += dot(s_reg[g], kg);
            qv += dot(s_reg[g], qg);
        }
        for (ushort mask = 4; mask > 0; mask >>= 1) {
            kv += simd_shuffle_xor(kv, mask);
            qv += simd_shuffle_xor(qv, mask);
        }

        float d = (v_col - kv) * b;
        for (int g = 0; g < 4; ++g) {
            s_reg[g] += kg_reg[g] * d;
        }

        if (sub_lane == 0) {
            out_buf[ulong(m) * Q4E_GDN_V_DIM + ulong(h) * Q4E_GDN_HEAD_DIM + ulong(j_col)] = qv + d * kq_dot;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int g = 0; g < 4; ++g) {
        int i0 = (g * 8 + sub_lane) * 4;
        S[(i0 + 0) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].x;
        S[(i0 + 1) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].y;
        S[(i0 + 2) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].z;
        S[(i0 + 3) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].w;
    }
}

struct Q4eGdnOutNormParams {
    float eps;
    uint  has_q8_out;
};

kernel void q4e_gdn_head_rmsnorm_gate_q8_1_kernel(
    device const float* out_buf [[buffer(0)]],
    device const float* ssm_norm [[buffer(1)]],
    device float* z [[buffer(2)]],
    device Qf4BlockQ8_1* q8_out [[buffer(3)]],
    constant Q4eGdnOutNormParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[4];
    int h = int(tgpig.x); // 0..47
    int m = int(tgpig.y); // 0..M-1
    int j = int(tid);     // 0..127

    ulong idx = ulong(m) * Q4E_GDN_V_DIM + ulong(h) * Q4E_GDN_HEAD_DIM + ulong(j);
    float out_j = out_buf[idx];
    float ss = qf4_block_sum<4>(out_j * out_j, smem, tid);
    float rstd = rsqrt(ss * (1.0f / float(Q4E_GDN_HEAD_DIM)) + p.eps);
    float normed = out_j * rstd * ssm_norm[j];
    float zv = z[idx];
    float gated_val = normed / (1.0f + exp(-zv));
    z[idx] = gated_val;

    if (p.has_q8_out != 0) {
        device Qf4BlockQ8_1* blk = q8_out + ulong(m) * (Q4E_GDN_V_DIM / 32) + ulong(h * 4) + (tid >> 5);
        qf4_write_q8_1_lane(blk, gated_val, tid & 31u);
    }
}

// ============================================================================
// 4. 12 Query-Sparse Attention (QSA) Layers
// ============================================================================

struct Q4eQsaPrepParams {
    int   pos_start_arg;
    int   M;
    float eps;
    uint  has_pos_ptr;
    uint  has_q_idx;
    uint  has_ckpt_tail;
    uint  has_save_idx_raw;
};

kernel void q4e_qsa_prep_qkv_idx_kernel(
    device const float* q_gate [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q [[buffer(2)]],
    device float* gate [[buffer(3)]],
    device const float* k_in [[buffer(4)]],
    device const float* v_in [[buffer(5)]],
    device const float* k_norm [[buffer(6)]],
    device ushort* k_cache [[buffer(7)]],
    device ushort* v_cache [[buffer(8)]],
    device const float* idx_raw [[buffer(9)]],
    device const float* idx_k_norm [[buffer(10)]],
    device float* idx_pooled [[buffer(11)]],
    device float* idx_tail [[buffer(12)]],
    device float* idx_dead [[buffer(13)]],
    device float* q_idx [[buffer(14)]],
    device const float* idx_q_norm [[buffer(15)]],
    device const int* d_pos_ptr [[buffer(16)]],
    device float* ckpt_idx_tail [[buffer(17)]],
    device float* save_idx_raw [[buffer(18)]],
    constant Q4eQsaPrepParams& p [[buffer(19)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    threadgroup float s_vec[Q4E_QSA_HEAD_DIM];

    int pos_start = (p.has_pos_ptr != 0) ? *d_pos_ptr : p.pos_start_arg;
    int bx = int(tgpig.x);
    int m  = int(tgpig.y);
    int d  = int(tid); // 0..255

    if (bx < Q4E_QSA_N_HEAD) {
        int h   = bx;
        int pos = pos_start + m;
        ulong head_idx = ulong(m) * Q4E_QSA_N_HEAD + ulong(h);
        device const float* src = q_gate + head_idx * ulong(2 * Q4E_QSA_HEAD_DIM);
        device float* qh = q    + head_idx * Q4E_QSA_HEAD_DIM;
        device float* gh = gate + head_idx * Q4E_QSA_HEAD_DIM;

        float v = src[d];
        gh[d] = src[Q4E_QSA_HEAD_DIM + d];

        float ss = qf4_block_sum<8>(v * v, smem, tid);
        s_vec[d] = v * rsqrt(ss / float(Q4E_QSA_HEAD_DIM) + p.eps) * q_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q4e_rope_neox_tg(s_vec, d, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qh[d] = s_vec[d];
    } else if (bx < Q4E_QSA_N_HEAD + Q4E_QSA_N_KV) {
        int h   = bx - Q4E_QSA_N_HEAD;
        int pos = pos_start + m;
        ulong in_off = (ulong(m) * Q4E_QSA_N_KV + ulong(h)) * Q4E_QSA_HEAD_DIM;
        device ushort* kh = k_cache + ulong(pos) * ulong(Q4E_QSA_N_KV * Q4E_QSA_HEAD_DIM) + ulong(h) * Q4E_QSA_HEAD_DIM;
        device ushort* vh = v_cache + ulong(pos) * ulong(Q4E_QSA_N_KV * Q4E_QSA_HEAD_DIM) + ulong(h) * Q4E_QSA_HEAD_DIM;

        float kv = k_in[in_off + ulong(d)];
        vh[d] = qf4_fp32_to_bf16(v_in[in_off + ulong(d)]);

        float ss = qf4_block_sum<8>(kv * kv, smem, tid);
        s_vec[d] = kv * rsqrt(ss / float(Q4E_QSA_HEAD_DIM) + p.eps) * k_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q4e_rope_neox_tg(s_vec, d, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kh[d] = qf4_fp32_to_bf16(s_vec[d]);
    } else if (bx == 26) {
        int pos  = pos_start + m;
        int slot = pos & (Q4E_QSA_IDX_BLOCK - 1);
        float kn = (d < Q4E_QSA_IDX_DIM) ? idx_k_norm[d] : 0.0f;
        if (p.has_save_idx_raw != 0 && d < Q4E_QSA_IDX_DIM) {
            save_idx_raw[ulong(m) * Q4E_QSA_IDX_DIM + ulong(d)] = idx_raw[ulong(m) * Q4E_QSA_IDX_DIM + ulong(d)];
        }

        if (pos == 0) {
            float v = (d < Q4E_QSA_IDX_DIM) ? (idx_raw[ulong(m) * Q4E_QSA_IDX_DIM + ulong(d)] * 0.25f) : 0.0f;
            float tot = qf4_block_sum<8>(v * v, smem, tid);
            if (d < Q4E_QSA_IDX_DIM) {
                idx_dead[d] = v * rsqrt(tot / float(Q4E_QSA_IDX_DIM) + p.eps) * kn;
            }
        }

        if (slot == Q4E_QSA_IDX_BLOCK - 1) {
            int b = pos / Q4E_QSA_IDX_BLOCK;
            float sum4 = 0.0f;
            if (d < Q4E_QSA_IDX_DIM) {
                for (int s = 0; s < Q4E_QSA_IDX_BLOCK; ++s) {
                    int rel = m - (Q4E_QSA_IDX_BLOCK - 1 - s);
                    sum4 += (rel >= 0)
                        ? idx_raw[ulong(rel) * Q4E_QSA_IDX_DIM + ulong(d)]
                        : idx_tail[s * Q4E_QSA_IDX_DIM + d];
                }
            }
            float v = 0.25f * sum4;
            float tot = qf4_block_sum<8>(v * v, smem, tid);
            if (d < Q4E_QSA_IDX_DIM) {
                s_vec[d] = v * rsqrt(tot / float(Q4E_QSA_IDX_DIM) + p.eps) * kn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (d < Q4E_QSA_IDX_DIM) {
                q4e_rope_neox_tg(s_vec, d, Q4E_QSA_N_ROT, b * Q4E_QSA_IDX_BLOCK, Q4E_QSA_THETA);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (d < Q4E_QSA_IDX_DIM) {
                idx_pooled[ulong(b) * Q4E_QSA_IDX_DIM + ulong(d)] = s_vec[d];
            }
        }

        int first_complete_m = (pos_start & 3) ? (3 - (pos_start & 3)) : 0;
        int tail_updater_m   = (first_complete_m < p.M) ? first_complete_m : 0;
        if (m == tail_updater_m && d < Q4E_QSA_IDX_DIM) {
            if (p.has_ckpt_tail != 0) {
                for (int s = 0; s < Q4E_QSA_IDX_BLOCK; ++s) {
                    ckpt_idx_tail[s * Q4E_QSA_IDX_DIM + d] = idx_tail[s * Q4E_QSA_IDX_DIM + d];
                }
            }
            int start_step = (p.M > Q4E_QSA_IDX_BLOCK) ? (p.M - Q4E_QSA_IDX_BLOCK) : 0;
            for (int step = start_step; step < p.M; ++step) {
                int s_slot = (pos_start + step) & (Q4E_QSA_IDX_BLOCK - 1);
                idx_tail[s_slot * Q4E_QSA_IDX_DIM + d] = idx_raw[ulong(step) * Q4E_QSA_IDX_DIM + ulong(d)];
            }
        }
    } else if (p.has_q_idx != 0) {
        int h   = bx - 27; // 0..3
        int pos = pos_start + m;
        device float* qh = q_idx + (ulong(m) * Q4E_QSA_IDX_HEADS + ulong(h)) * Q4E_QSA_IDX_DIM;
        float v = (d < Q4E_QSA_IDX_DIM) ? qh[d] : 0.0f;
        float tot = qf4_block_sum<8>(v * v, smem, tid);
        if (d < Q4E_QSA_IDX_DIM) {
            s_vec[d] = v * rsqrt(tot / float(Q4E_QSA_IDX_DIM) + p.eps) * idx_q_norm[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < Q4E_QSA_IDX_DIM) {
            q4e_rope_neox_tg(s_vec, d, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < Q4E_QSA_IDX_DIM) {
            qh[d] = s_vec[d];
        }
    }
}

struct Q4eQsaIdxPrepQParams {
    int   pos;
    float eps;
};

kernel void q4e_qsa_indexer_prep_q_kernel(
    device float* q_idx [[buffer(0)]],
    device const float* idx_q_norm [[buffer(1)]],
    constant Q4eQsaIdxPrepQParams& p [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[4];
    threadgroup float s_vec[Q4E_QSA_IDX_DIM];
    int h = int(tgpig); // 0..3
    int d = int(tid);   // 0..127
    device float* qh = q_idx + ulong(h) * Q4E_QSA_IDX_DIM;
    float v = qh[d];
    float ss = qf4_block_sum<4>(v * v, smem, tid);
    s_vec[d] = v * rsqrt(ss / float(Q4E_QSA_IDX_DIM) + p.eps) * idx_q_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4e_rope_neox_tg(s_vec, d, Q4E_QSA_N_ROT, p.pos, Q4E_QSA_THETA);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qh[d] = s_vec[d];
}

struct Q4eQsaScoreParams {
    int  n_kv_arg;
    int  n_blocks_arg;
    int  n_sel;
    uint has_pos_ptr;
};

kernel void q4e_qsa_indexer_score_blocks_kernel(
    device const float* idx_pooled [[buffer(0)]],
    device const float* q_idx [[buffer(1)]],
    device float* block_scores [[buffer(2)]],
    device const int* d_pos_ptr [[buffer(3)]],
    constant Q4eQsaScoreParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int n_kv     = (p.has_pos_ptr != 0) ? (*d_pos_ptr + 1) : p.n_kv_arg;
    int n_blocks = (p.has_pos_ptr != 0) ? ((n_kv + Q4E_QSA_IDX_BLOCK - 1) / Q4E_QSA_IDX_BLOCK) : p.n_blocks_arg;
    int b        = int(tgpig.x) * 8 + int(tid2.y);
    int lane     = int(tid2.x);
    if (b >= n_blocks) return;

    int start = b * Q4E_QSA_IDX_BLOCK;
    int valid = min(n_kv - start, Q4E_QSA_IDX_BLOCK);
    if (valid < Q4E_QSA_IDX_BLOCK) {
        if (lane == 0) block_scores[b] = 1e9f;
        return;
    }

    float4 k4 = ((device const float4*)(idx_pooled + ulong(b) * Q4E_QSA_IDX_DIM))[lane];
    float total = 0.0f;
    for (int h = 0; h < Q4E_QSA_IDX_HEADS; ++h) {
        float4 q4 = ((device const float4*)(q_idx + ulong(h) * Q4E_QSA_IDX_DIM))[lane];
        float d = simd_sum(dot(k4, q4));
        if (d > 0.0f) total += d;
    }
    if (lane == 0) block_scores[b] = total;
}

kernel void q4e_qsa_indexer_select_topk_kernel(
    device const float* block_scores [[buffer(0)]],
    device int* d_sel_indices [[buffer(1)]],
    device const int* d_pos_ptr [[buffer(2)]],
    constant Q4eQsaScoreParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_min[8];
    threadgroup float s_max[8];
    threadgroup int   s_cnt[2][8];
    threadgroup float s_lohi[2];
    threadgroup atomic_int s_written;

    int n_kv     = (p.has_pos_ptr != 0) ? (*d_pos_ptr + 1) : p.n_kv_arg;
    int n_blocks = (p.has_pos_ptr != 0) ? ((n_kv + Q4E_QSA_IDX_BLOCK - 1) / Q4E_QSA_IDX_BLOCK) : p.n_blocks_arg;
    int n_sel    = p.n_sel;

    uint warp = tid >> 5;
    uint lane = tid & 31u;

    int full_blocks = n_blocks - 1;
    int tail_start  = full_blocks * Q4E_QSA_IDX_BLOCK;
    int tail_valid  = n_kv - tail_start;

    if (tid == 0) {
        int w = 0;
        for (int t = 0; t < tail_valid && w < n_sel; ++t) {
            d_sel_indices[w++] = tail_start + t;
        }
        atomic_store_explicit(&s_written, w, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur_written = atomic_load_explicit(&s_written, memory_order_relaxed);
    int need_cells  = n_sel - cur_written;
    int need_blocks = (need_cells + Q4E_QSA_IDX_BLOCK - 1) / Q4E_QSA_IDX_BLOCK;
    if (need_blocks <= 0 || full_blocks <= 0) return;

    if (full_blocks <= need_blocks) {
        for (int b = int(tid); b < full_blocks; b += 256) {
            int pos   = atomic_fetch_add_explicit(&s_written, Q4E_QSA_IDX_BLOCK, memory_order_relaxed);
            int start = b * Q4E_QSA_IDX_BLOCK;
            for (int t = 0; t < Q4E_QSA_IDX_BLOCK; ++t) {
                if (pos + t < n_sel) d_sel_indices[pos + t] = start + t;
            }
        }
        return;
    }

    float l_min = 1e30f;
    float l_max = -1e30f;
    for (int b = int(tid); b < full_blocks; b += 256) {
        float v = block_scores[b];
        l_min = min(l_min, v);
        l_max = max(l_max, v);
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    if (lane == 0) {
        s_min[warp] = l_min;
        s_max[warp] = l_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        l_min = (lane < 8u) ? s_min[lane] : 1e30f;
        l_max = (lane < 8u) ? s_max[lane] : -1e30f;
        l_min = simd_min(l_min);
        l_max = simd_max(l_max);
        if (lane == 0) {
            s_lohi[0] = l_min;
            s_lohi[1] = l_max + 1e-4f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = s_lohi[0];
    float hi = s_lohi[1];
    for (int iter = 0; iter < 16; ++iter) {
        float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int b = int(tid); b < full_blocks; b += 256) {
            if (block_scores[b] >= mid) c++;
        }
        c = simd_sum(c);
        if (lane == 0) s_cnt[iter & 1][warp] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int tot = s_cnt[iter & 1][0] + s_cnt[iter & 1][1] + s_cnt[iter & 1][2] + s_cnt[iter & 1][3]
                + s_cnt[iter & 1][4] + s_cnt[iter & 1][5] + s_cnt[iter & 1][6] + s_cnt[iter & 1][7];
        if (tot >= need_blocks) lo = mid;
        else                    hi = mid;
    }

    for (int b = int(tid); b < full_blocks; b += 256) {
        if (block_scores[b] >= hi) {
            int pos   = atomic_fetch_add_explicit(&s_written, Q4E_QSA_IDX_BLOCK, memory_order_relaxed);
            int start = b * Q4E_QSA_IDX_BLOCK;
            for (int t = 0; t < Q4E_QSA_IDX_BLOCK; ++t) {
                if (pos + t < n_sel) d_sel_indices[pos + t] = start + t;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_written, memory_order_relaxed) < n_sel) {
        for (int b = int(tid); b < full_blocks; b += 256) {
            float v = block_scores[b];
            if (v >= lo && v < hi) {
                int pos = atomic_fetch_add_explicit(&s_written, Q4E_QSA_IDX_BLOCK, memory_order_relaxed);
                if (pos < n_sel) {
                    int start = b * Q4E_QSA_IDX_BLOCK;
                    for (int t = 0; t < Q4E_QSA_IDX_BLOCK; ++t) {
                        if (pos + t < n_sel) d_sel_indices[pos + t] = start + t;
                    }
                }
            }
        }
    }
}

struct Q4eQsaAttnParams {
    int  pos_start_arg;
    int  n_sel_fixed;
    uint has_sel;
    uint has_pos_ptr;
    uint has_q8_out;
};

kernel void q4e_qsa_flash_attn_gate_q8_1_kernel(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const ushort* k_cache [[buffer(2)]],
    device const ushort* v_cache [[buffer(3)]],
    device const int* sel_indices [[buffer(4)]],
    device const int* d_pos_ptr [[buffer(5)]],
    device float* attn_gated [[buffer(6)]],
    device Qf4BlockQ8_1* q8_out [[buffer(7)]],
    constant Q4eQsaAttnParams& p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_acc[8][256];

    int pos_start = (p.has_pos_ptr != 0) ? *d_pos_ptr : p.pos_start_arg;
    int qh   = int(tgpig.x); // 0..23
    int m    = int(tgpig.y); // 0..M-1
    int lane = int(tid2.x);  // 0..31
    int warp = int(tid2.y);  // 0..7
    int tid  = warp * 32 + lane;
    int kv_h = qh / (Q4E_QSA_N_HEAD / Q4E_QSA_N_KV);

    int n_kv     = pos_start + m + 1;
    int n_attend = (p.has_sel != 0) ? min(p.n_sel_fixed, n_kv) : n_kv;

    ulong q_off = (ulong(m) * Q4E_QSA_N_HEAD + ulong(qh)) * Q4E_QSA_HEAD_DIM;
    device const float* q_vec = q_in + q_off;

    int d0 = lane * 8;
    float scale = 0.0625f; // 1 / sqrt(256)
    float4 qf0 = *(device const float4*)(q_vec + d0)     * scale;
    float4 qf1 = *(device const float4*)(q_vec + d0 + 4) * scale;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int s = warp; s < n_attend; s += 8) {
        int kv_pos = (p.has_sel != 0) ? sel_indices[s] : s;
        ulong kv_off = (ulong(kv_pos) * Q4E_QSA_N_KV + ulong(kv_h)) * Q4E_QSA_HEAD_DIM;
        uint4 ku = ((device const uint4*)(k_cache + kv_off))[lane];
        float score = simd_sum(q4e_dot_bf16x8(ku, qf0, qf1));

        if (score > m_w) {
            float alpha = exp(m_w - score);
            m_w = score;
            l_w = l_w * alpha + 1.0f;
            uint4 vu = ((device const uint4*)(v_cache + kv_off))[lane];
            acc0 = acc0 * alpha + as_type<float>(vu.x << 16);
            acc1 = acc1 * alpha + as_type<float>(vu.x & 0xFFFF0000u);
            acc2 = acc2 * alpha + as_type<float>(vu.y << 16);
            acc3 = acc3 * alpha + as_type<float>(vu.y & 0xFFFF0000u);
            acc4 = acc4 * alpha + as_type<float>(vu.z << 16);
            acc5 = acc5 * alpha + as_type<float>(vu.z & 0xFFFF0000u);
            acc6 = acc6 * alpha + as_type<float>(vu.w << 16);
            acc7 = acc7 * alpha + as_type<float>(vu.w & 0xFFFF0000u);
        } else if (score > m_w - 25.0f) {
            float pr = exp(score - m_w);
            l_w += pr;
            uint4 vu = ((device const uint4*)(v_cache + kv_off))[lane];
            acc0 += pr * as_type<float>(vu.x << 16);
            acc1 += pr * as_type<float>(vu.x & 0xFFFF0000u);
            acc2 += pr * as_type<float>(vu.y << 16);
            acc3 += pr * as_type<float>(vu.y & 0xFFFF0000u);
            acc4 += pr * as_type<float>(vu.z << 16);
            acc5 += pr * as_type<float>(vu.z & 0xFFFF0000u);
            acc6 += pr * as_type<float>(vu.w << 16);
            acc7 += pr * as_type<float>(vu.w & 0xFFFF0000u);
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -1e30f;
    for (int w = 0; w < 8; ++w) m_max = max(m_max, s_m[w]);
    float l_tot = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) l_tot += s_l[w] * exp(s_m[w] - m_max);
    }
    float ws = (l_w > 0.0f) ? exp(m_w - m_max) : 0.0f;

    s_acc[warp][d0 + 0] = acc0 * ws;
    s_acc[warp][d0 + 1] = acc1 * ws;
    s_acc[warp][d0 + 2] = acc2 * ws;
    s_acc[warp][d0 + 3] = acc3 * ws;
    s_acc[warp][d0 + 4] = acc4 * ws;
    s_acc[warp][d0 + 5] = acc5 * ws;
    s_acc[warp][d0 + 6] = acc6 * ws;
    s_acc[warp][d0 + 7] = acc7 * ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_d = 0.0f;
    for (int w = 0; w < 8; ++w) sum_d += s_acc[w][tid];
    float g = gate_in[q_off + ulong(tid)];
    float val = (l_tot > 0.0f ? (sum_d / l_tot) : 0.0f) / (1.0f + exp(-g));
    attn_gated[q_off + ulong(tid)] = val;

    if (p.has_q8_out != 0) {
        device Qf4BlockQ8_1* blk = q8_out + (ulong(m) * Q4E_QSA_N_HEAD + ulong(qh)) * (Q4E_QSA_HEAD_DIM / 32) + ulong(warp);
        qf4_write_q8_1_lane(blk, val, uint(lane));
    }
}

// ============================================================================
// 5. MoE Top-10 Router, Shared Expert, Decode Accum/Norm, & Batched Tile Tasks
// ============================================================================

struct Q4eRouterParams {
    uint has_shexp_bf16;
    uint has_host_idx;
    uint has_host_w;
    uint has_copy_q8;
};

kernel void q4e_router_top10_batchM_kernel(
    device float* logits [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const ushort* w_gate_inp_shexp_bf16 [[buffer(2)]],
    device int* top_idx [[buffer(3)]],
    device float* top_w [[buffer(4)]],
    device int* host_top_idx [[buffer(5)]],
    device float* host_top_w [[buffer(6)]],
    device const uint* d_x_q8_u32 [[buffer(7)]],
    device uint* host_x_q8_u32 [[buffer(8)]],
    constant Q4eRouterParams& p [[buffer(9)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float probs[Q4E_N_EXPERTS];
    threadgroup float smem[8];

    int m     = int(tgpig);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    if (p.has_copy_q8 != 0) {
        device const uint* sx = d_x_q8_u32    + ulong(m) * 720ul;
        device uint*       dx = host_x_q8_u32 + ulong(m) * 720ul;
        for (int i = int(tid); i < 720; i += 256) dx[i] = sx[i];
    }

    if (p.has_shexp_bf16 != 0 && m == 0) {
        device const uint4*  w4 = (device const uint4*)w_gate_inp_shexp_bf16;
        device const float4* x4 = (device const float4*)x_f32;
        float acc = 0.0f;
        for (int j = int(tid); j < Q4E_N_EMBD / 8; j += 256) {
            acc += q4e_dot_bf16x8(w4[j], x4[j * 2 + 0], x4[j * 2 + 1]);
        }
        float dot_sh = qf4_block_sum<8>(acc, smem, tid);
        if (tid == 0) {
            logits[Q4E_N_EXPERTS] = 1.0f / (1.0f + exp(-dot_sh));
        }
    }

    device float* logits_m  = logits  + ulong(m) * Q4E_N_EXPERTS;
    device int*   top_idx_m = top_idx + ulong(m) * Q4E_N_EXPERTS_ACTIVE;
    device float* top_w_m   = top_w   + ulong(m) * Q4E_N_EXPERTS_ACTIVE;

    float v = simd_max(logits_m[tid]);
    if (lane == 0) smem[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        v = (lane < 8u) ? smem[lane] : -1e30f;
        v = simd_max(v);
        if (lane == 0) smem[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = smem[0];

    float pr     = exp(logits_m[tid] - max_l);
    float sum_p  = qf4_block_sum<8>(pr, smem, tid);
    float prob_e = pr / max(sum_p, 1e-20f);
    probs[tid]    = prob_e;
    logits_m[tid] = prob_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        float p_reg[8];
        int   i_reg[8];
        for (int u = 0; u < 8; ++u) {
            int idx  = int(lane) * 8 + u;
            p_reg[u] = probs[idx];
            i_reg[u] = idx;
        }
        float w_sum = 0.0f;
        int   sel_i = 0;
        float sel_p = 0.0f;
        for (int k = 0; k < Q4E_N_EXPERTS_ACTIVE; ++k) {
            float best_p = p_reg[0];
            int   best_i = i_reg[0];
            for (int u = 1; u < 8; ++u) {
                if (p_reg[u] > best_p) {
                    best_p = p_reg[u];
                    best_i = i_reg[u];
                }
            }
            for (ushort mask = 16; mask > 0; mask >>= 1) {
                float o_p = simd_shuffle_xor(best_p, mask);
                int   o_i = simd_shuffle_xor(best_i, mask);
                if (o_p > best_p || (o_p == best_p && o_i < best_i)) {
                    best_p = o_p;
                    best_i = o_i;
                }
            }
            w_sum += best_p;
            if (int(lane) == k) {
                sel_i = best_i;
                sel_p = best_p;
            }
            for (int u = 0; u < 8; ++u) {
                if (i_reg[u] == best_i) p_reg[u] = -1.0f;
            }
        }
        if (lane < uint(Q4E_N_EXPERTS_ACTIVE)) {
            float denom = max(w_sum, 0.00006103515625f); // 2^-14 floor
            float nw    = sel_p / denom;
            top_idx_m[lane] = sel_i;
            top_w_m[lane]   = nw;
            if (p.has_host_idx != 0) host_top_idx[ulong(m) * Q4E_N_EXPERTS_ACTIVE + lane] = sel_i;
            if (p.has_host_w   != 0) host_top_w[ulong(m)   * Q4E_N_EXPERTS_ACTIVE + lane] = nw;
        }
    }
}

kernel void q4e_swiglu_q8_1_kernel(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device Qf4BlockQ8_1* out_q8_1 [[buffer(2)]],
    constant uint& has_q8 [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int bx  = int(tgpig.x); // 0..19
    int m   = int(tgpig.y); // 0..M-1
    ulong idx = ulong(m) * Q4E_MOE_FF_DIM + ulong(bx * 32) + lane;
    float g = gate[idx];
    float u = up[idx];
    float h = (g / (1.0f + exp(-g))) * u;
    gate[idx] = h;
    if (has_q8 != 0) {
        qf4_write_q8_1_lane(out_q8_1 + ulong(m) * (Q4E_MOE_FF_DIM / 32) + ulong(bx), h, lane);
    }
}

kernel void q4e_shared_expert_gate_scale_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const ushort* gate_inp_shexp_bf16 [[buffer(1)]],
    device const float* down_shexp [[buffer(2)]],
    device float* y_moe [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int m = int(tgpig);
    device const float4* x4 = (device const float4*)(x_f32 + ulong(m) * Q4E_N_EMBD);
    device const uint4*  w4 = (device const uint4*)gate_inp_shexp_bf16;

    float acc = 0.0f;
    for (int j = int(tid); j < Q4E_N_EMBD / 8; j += 256) {
        acc += q4e_dot_bf16x8(w4[j], x4[j * 2 + 0], x4[j * 2 + 1]);
    }
    float g = 1.0f / (1.0f + exp(-qf4_block_sum<8>(acc, smem, tid)));

    device const float4* d4 = (device const float4*)(down_shexp + ulong(m) * Q4E_N_EMBD);
    device float4*       y4 = (device float4*)(y_moe + ulong(m) * Q4E_N_EMBD);
    for (int j = int(tid); j < Q4E_N_EMBD / 4; j += 256) {
        y4[j] = g * d4[j];
    }
}

struct Q4eMoeAccumNormParams {
    float eps;
    uint  has_cpu_moe;
    uint  has_next_norm;
};

kernel void q4e_moe_accum_gr_write_and_norm_kernel(
    device float* R [[buffer(0)]],
    device const float* down_11 [[buffer(1)]],
    device const float* d_top_w [[buffer(2)]],
    device const float* d_shexp_gate [[buffer(3)]],
    device const float* d_cpu_moe_out [[buffer(4)]],
    device const float* next_norm_w [[buffer(5)]],
    device float* next_normed [[buffer(6)]],
    constant Q4eMoeAccumNormParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int s = int(tgpig); // 0..3

    float sh_w = d_shexp_gate[0];
    float gs   = R[Q4E_STREAM_TOTAL + s];
    device float* rs = R + ulong(s) * Q4E_N_EMBD;

    float ss = 0.0f;
    for (int j = int(tid); j < Q4E_N_EMBD; j += 256) {
        float acc = sh_w * down_11[10 * Q4E_N_EMBD + j];
        for (int k = 0; k < Q4E_N_EXPERTS_ACTIVE; ++k) {
            acc += d_top_w[k] * down_11[k * Q4E_N_EMBD + j];
        }
        if (p.has_cpu_moe != 0) {
            acc += d_cpu_moe_out[j];
        }
        float rv = rs[j] + gs * acc;
        rs[j] = rv;
        ss += rv * rv;
    }

    if (p.has_next_norm != 0) {
        float scale = rsqrt(qf4_block_sum<8>(ss, smem, tid) * (1.0f / float(Q4E_N_EMBD)) + p.eps);
        device const float* nw_s = next_norm_w + ulong(s) * Q4E_N_EMBD;
        device float*       nn_s = next_normed + ulong(s) * Q4E_N_EMBD;
        for (int j = int(tid); j < Q4E_N_EMBD; j += 256) {
            nn_s[j] = rs[j] * scale * nw_s[j];
        }
    }
}

struct Q4eRoutedRangeParams {
    int   gate_type;
    ulong gate_rb;
    ulong gate_stride;
    int   up_type;
    ulong up_rb;
    ulong up_stride;
    int   down_type;
    ulong down_rb;
    ulong down_stride;
    uint  use_ptrs;
};

kernel void q4e_routed_range_gate_up_kernel(
    device const Qf4BlockQ8_1* x_q8 [[buffer(0)]],
    device const uchar* base_gate [[buffer(1)]],
    device const uchar* base_up [[buffer(2)]],
    constant Q4eRangePtrs& ptrs [[buffer(3)]],
    device const int* top_idx_range [[buffer(4)]],
    device Qf4BlockQ8_1* q8_range [[buffer(5)]],
    constant Q4eRoutedRangeParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup Qf4BlockQ8_1 s_x[80];
    threadgroup float s_act[32];

    int bx   = int(tgpig.x); // 0..19
    int k    = int(tgpig.y); // 0..count_k-1
    uint lane = tid2.x;
    uint warp = tid2.y;
    uint tid  = warp * 32u + lane;

    device const uchar* wg = nullptr;
    device const uchar* wu = nullptr;
    if (p.use_ptrs != 0) {
        wg = ptrs.gate[k];
        wu = ptrs.up[k];
    } else {
        int eid = top_idx_range[k];
        wg = base_gate + ulong(eid) * p.gate_stride;
        wu = base_up   + ulong(eid) * p.up_stride;
    }
    if (wg == nullptr || wu == nullptr) return;

    qf4_copy_q8_1_smem(s_x, x_q8, Q4E_N_EMBD / 32, tid, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sub_id   = int(tid >> 3); // 0..31 (LANES = 8)
    int sub_lane = int(tid & 7u);
    int row      = bx * 32 + sub_id;

    float g = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.gate_type, wg + ulong(row) * p.gate_rb, s_x, Q4E_N_EMBD, sub_lane));
    float u = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.up_type,   wu + ulong(row) * p.up_rb,   s_x, Q4E_N_EMBD, sub_lane));
    if (sub_lane == 0) {
        s_act[sub_id] = (g / (1.0f + exp(-g))) * u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        qf4_write_q8_1_lane(q8_range + ulong(k * 20 + bx), s_act[lane], lane);
    }
}

kernel void q4e_routed_range_down_kernel(
    device const Qf4BlockQ8_1* q8_range [[buffer(0)]],
    device const uchar* base_down [[buffer(1)]],
    constant Q4eRangePtrs& ptrs [[buffer(2)]],
    device const int* top_idx_range [[buffer(3)]],
    device float* down_range [[buffer(4)]],
    constant Q4eRoutedRangeParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup Qf4BlockQ8_1 s_x[20];

    int bx   = int(tgpig.x); // 0..79 (32 rows/CTA with LANES=8)
    int k    = int(tgpig.y); // 0..count_k-1
    uint lane = tid2.x;
    uint warp = tid2.y;
    uint tid  = warp * 32u + lane;

    device const uchar* wd = nullptr;
    if (p.use_ptrs != 0) {
        wd = ptrs.down[k];
    } else {
        int eid = top_idx_range[k];
        wd = base_down + ulong(eid) * p.down_stride;
    }
    if (wd == nullptr) return;

    qf4_copy_q8_1_smem(s_x, q8_range + ulong(k * 20), Q4E_MOE_FF_DIM / 32, tid, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sub_id   = int(tid >> 3); // 0..31
    int sub_lane = int(tid & 7u);
    int row      = bx * 32 + sub_id;
    if (row >= Q4E_N_EMBD) return;

    float d = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.down_type, wd + ulong(row) * p.down_rb, s_x, Q4E_MOE_FF_DIM, sub_lane));
    if (sub_lane == 0) {
        down_range[ulong(k) * Q4E_N_EMBD + ulong(row)] = d;
    }
}

struct Q4eAccumRoutedParams {
    int  n_gpu_experts;
    uint has_slot;
    uint has_cpu_moe;
};

kernel void q4e_accum_routed10_kernel(
    device const float* down_all [[buffer(0)]],
    device const float* d_top_w [[buffer(1)]],
    device const int* d_slot [[buffer(2)]],
    device const float* d_cpu_moe_out [[buffer(3)]],
    device float* y_moe [[buffer(4)]],
    constant Q4eAccumRoutedParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int j = int(gid);
    if (j >= Q4E_N_EMBD) return;
    float acc = (p.has_cpu_moe != 0) ? d_cpu_moe_out[j] : 0.0f;
    for (int k = 0; k < p.n_gpu_experts; ++k) {
        int orig_k = (p.has_slot != 0) ? d_slot[k] : k;
        acc += d_top_w[orig_k] * down_all[k * Q4E_N_EMBD + j];
    }
    y_moe[j] += acc;
}

struct Q4eBuildGroupsParams {
    int  M;
    uint use_present_mask;
};

kernel void q4e_build_expert_groups_kernel(
    device const int* d_top_idx [[buffer(0)]],
    device const float* d_top_w [[buffer(1)]],
    constant uchar* present_mask [[buffer(2)]],
    device Q4eMoETileTask* d_tasks [[buffer(3)]],
    device int* d_num_tasks [[buffer(4)]],
    constant Q4eBuildGroupsParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_int s_exp_cnt[256];
    threadgroup atomic_int s_exp_write[256];
    threadgroup int        s_exp_base_slot[256];
    threadgroup atomic_int s_task_cnt;

    int e = int(tid);
    atomic_store_explicit(&s_exp_cnt[e], 0, memory_order_relaxed);
    atomic_store_explicit(&s_exp_write[e], 0, memory_order_relaxed);
    s_exp_base_slot[e] = -1;
    if (e == 0) atomic_store_explicit(&s_task_cnt, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total_pairs = p.M * Q4E_N_EXPERTS_ACTIVE;
    for (int i = e; i < total_pairs; i += 256) {
        int id = d_top_idx[i];
        if (uint(id) < 256u) {
            atomic_fetch_add_explicit(&s_exp_cnt[id], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total_cnt = atomic_load_explicit(&s_exp_cnt[e], memory_order_relaxed);
    bool is_present = (p.use_present_mask == 0) || (present_mask[e] != 0);
    if (total_cnt > 0 && is_present) {
        int n_tiles   = (total_cnt + Q4E_MOE_TILE_M - 1) / Q4E_MOE_TILE_M;
        int base_slot = atomic_fetch_add_explicit(&s_task_cnt, n_tiles, memory_order_relaxed);
        s_exp_base_slot[e] = base_slot;
        for (int t = 0; t < n_tiles; ++t) {
            int rem = total_cnt - t * Q4E_MOE_TILE_M;
            int nt  = min(rem, Q4E_MOE_TILE_M);
            d_tasks[base_slot + t].exp_id = e;
            d_tasks[base_slot + t].n_toks = nt;
            for (int j = nt; j < Q4E_MOE_TILE_M; ++j) {
                d_tasks[base_slot + t].tok_idx[j] = 0;
                d_tasks[base_slot + t].tok_w[j]   = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = e; i < total_pairs; i += 256) {
        int id = d_top_idx[i];
        if (uint(id) < 256u) {
            int base_slot = s_exp_base_slot[id];
            if (base_slot >= 0) {
                int c    = atomic_fetch_add_explicit(&s_exp_write[id], 1, memory_order_relaxed);
                int m    = i / Q4E_N_EXPERTS_ACTIVE;
                int slot = base_slot + (c / Q4E_MOE_TILE_M);
                int lane = c % Q4E_MOE_TILE_M;
                d_tasks[slot].tok_idx[lane] = m;
                d_tasks[slot].tok_w[lane]   = d_top_w[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        *d_num_tasks = atomic_load_explicit(&s_task_cnt, memory_order_relaxed);
    }
}

struct Q4eMoeTileTasksParams {
    int   gate_type;
    ulong gu_rb;
    ulong gate_stride;
    int   up_type;
    ulong up_stride;
    int   down_type;
    ulong dn_rb;
    ulong down_stride;
    uint  use_ptrs;
    uint  has_num_tasks;
};

kernel void q4e_moe_tiles_gate_up_kernel(
    device const Qf4BlockQ8_1* x_all [[buffer(0)]],
    device const uchar* base_gate [[buffer(1)]],
    device const uchar* base_up [[buffer(2)]],
    constant Qf4GpuPtr* gate_ptrs [[buffer(3)]],
    constant Qf4GpuPtr* up_ptrs [[buffer(4)]],
    device const Q4eMoETileTask* d_tasks [[buffer(5)]],
    device const int* d_num_tasks [[buffer(6)]],
    device Qf4BlockQ8_1* out_q8_1 [[buffer(7)]],
    constant Q4eMoeTileTasksParams& p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int bx      = int(tgpig.x); // 0..19
    int task_id = int(tgpig.y);
    if (p.has_num_tasks != 0 && task_id >= *d_num_tasks) return;

    threadgroup Qf4BlockQ8_1 s_x[8][80];         // 23,040 B
    threadgroup float s_up[Q4E_MOE_TILE_M][32];  // 2,048 B
    threadgroup Q4eMoETileTask s_task;           // 136 B (total = 25.2 KB < 32 KB)

    uint lane = tid2.x;
    uint warp = tid2.y;
    uint tid  = warp * 32u + lane;
    if (tid == 0) s_task = d_tasks[task_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_toks = min(s_task.n_toks, Q4E_MOE_TILE_M);
    if (n_toks <= 0) return;
    int eid = s_task.exp_id;

    device const uchar* wg_exp = (p.use_ptrs != 0) ? gate_ptrs[eid].p : (base_gate + ulong(eid) * p.gate_stride);
    device const uchar* wu_exp = (p.use_ptrs != 0) ? up_ptrs[eid].p   : (base_up   + ulong(eid) * p.up_stride);
    if (wg_exp == nullptr || wu_exp == nullptr) return;

    int sub_id   = int(tid >> 3); // 0..31 (LANES = 8, 32 rows/CTA = 1 pass!)
    int sub_lane = int(tid & 7u);
    int row      = bx * 32 + sub_id;
    device const uchar* wg_row = wg_exp + ulong(row) * p.gu_rb;
    device const uchar* wu_row = wu_exp + ulong(row) * p.gu_rb;

    for (int t_off = 0; t_off < n_toks; t_off += 8) {
        if (t_off > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        int sub_toks = min(n_toks - t_off, 8);
        if (int(warp) < sub_toks) {
            threadgroup uint* dst_t = (threadgroup uint*)s_x[warp];
            device const uint* src_t = (device const uint*)(x_all + ulong(s_task.tok_idx[t_off + int(warp)]) * 80ul);
            for (int i = int(lane); i < 80 * 9; i += 32) dst_t[i] = src_t[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.gate_type == QF4_TYPE_IQ3_XXS && p.up_type == QF4_TYPE_IQ3_XXS) {
            float g_acc[8] = {0,0,0,0,0,0,0,0}, u_acc[8] = {0,0,0,0,0,0,0,0};
            for (int ib = sub_lane; ib < (Q4E_N_EMBD >> 5); ib += 8) {
                char4 gw[8], uw[8]; float gs, us;
                qf4_unpack_iq3_xxs_sub32(wg_row, ib, gw, gs);
                qf4_unpack_iq3_xxs_sub32(wu_row, ib, uw, us);
                for (int t = 0; t < sub_toks; ++t) {
                    float dx = float(s_x[t][ib].ds.x);
                    g_acc[t] += (gs * dx) * float(qf4_dot_char4x8_sram(gw, s_x[t][ib]));
                    u_acc[t] += (us * dx) * float(qf4_dot_char4x8_sram(uw, s_x[t][ib]));
                }
            }
            for (int t = 0; t < sub_toks; ++t) {
                float g = qf4_subwarp_sum<8>(g_acc[t]);
                float u = qf4_subwarp_sum<8>(u_acc[t]);
                if (sub_lane == 0) s_up[t_off + t][sub_id] = (g / (1.0f + exp(-g))) * u;
            }
        } else if (p.gate_type == QF4_TYPE_IQ2_XS && p.up_type == QF4_TYPE_IQ2_XS) {
            float g_acc[8] = {0,0,0,0,0,0,0,0}, u_acc[8] = {0,0,0,0,0,0,0,0};
            for (int ib = sub_lane; ib < (Q4E_N_EMBD >> 5); ib += 8) {
                char4 gw[8], uw[8]; float gd, ud; int gl0, gl1, ul0, ul1;
                qf4_unpack_iq2_xs_sub32(wg_row, ib, gw, gd, gl0, gl1);
                qf4_unpack_iq2_xs_sub32(wu_row, ib, uw, ud, ul0, ul1);
                for (int t = 0; t < sub_toks; ++t) {
                    float dx = float(s_x[t][ib].ds.x);
                    int2 gp = qf4_dot_char4x4_pair_sram(gw, s_x[t][ib]);
                    int2 up = qf4_dot_char4x4_pair_sram(uw, s_x[t][ib]);
                    g_acc[t] += (gd * dx) * float((gp.x * gl0 + gp.y * gl1 + (gp.x + gp.y) / 2) / 4);
                    u_acc[t] += (ud * dx) * float((up.x * ul0 + up.y * ul1 + (up.x + up.y) / 2) / 4);
                }
            }
            for (int t = 0; t < sub_toks; ++t) {
                float g = qf4_subwarp_sum<8>(g_acc[t]);
                float u = qf4_subwarp_sum<8>(u_acc[t]);
                if (sub_lane == 0) s_up[t_off + t][sub_id] = (g / (1.0f + exp(-g))) * u;
            }
        } else {
            for (int t = 0; t < sub_toks; ++t) {
                float g = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.gate_type, wg_row, s_x[t], Q4E_N_EMBD, sub_lane));
                float u = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.up_type,   wu_row, s_x[t], Q4E_N_EMBD, sub_lane));
                if (sub_lane == 0) {
                    s_up[t_off + t][sub_id] = (g / (1.0f + exp(-g))) * u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = int(warp); t < n_toks; t += 8) {
        device Qf4BlockQ8_1* blk = out_q8_1 + (ulong(task_id) * Q4E_MOE_TILE_M + ulong(t)) * 20ul + ulong(bx);
        qf4_write_q8_1_lane(blk, s_up[t][lane], lane);
    }
}

kernel void q4e_moe_tiles_down_atomic_kernel(
    device const Qf4BlockQ8_1* in_q8_1 [[buffer(0)]],
    device const uchar* base_down [[buffer(1)]],
    constant Qf4GpuPtr* down_ptrs [[buffer(2)]],
    device const Q4eMoETileTask* d_tasks [[buffer(3)]],
    device const int* d_num_tasks [[buffer(4)]],
    device atomic_float* y_moe [[buffer(5)]],
    constant Q4eMoeTileTasksParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int bx      = int(tgpig.x); // 0..79 (32 rows/CTA with LANES=8)
    int task_id = int(tgpig.y);
    if (p.has_num_tasks != 0 && task_id >= *d_num_tasks) return;

    threadgroup Qf4BlockQ8_1 s_x[Q4E_MOE_TILE_M][20]; // 11,520 B
    threadgroup Q4eMoETileTask s_task;                // 136 B (total = 11.4 KB < 32 KB)

    uint lane = tid2.x;
    uint warp = tid2.y;
    uint tid  = warp * 32u + lane;
    if (tid == 0) s_task = d_tasks[task_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n_toks = min(s_task.n_toks, Q4E_MOE_TILE_M);
    if (n_toks <= 0) return;
    int eid = s_task.exp_id;

    device const uchar* wd_exp = (p.use_ptrs != 0) ? down_ptrs[eid].p : (base_down + ulong(eid) * p.down_stride);
    if (wd_exp == nullptr) return;

    device const uint* src_u32 = (device const uint*)(in_q8_1 + ulong(task_id) * ulong(Q4E_MOE_TILE_M * 20));
    threadgroup uint*  dst_u32 = (threadgroup uint*)s_x;
    int valid_u32 = n_toks * 20 * 9;
    for (int i = int(tid); i < valid_u32; i += 256) {
        dst_u32[i] = src_u32[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sub_id   = int(tid >> 3); // 0..31
    int sub_lane = int(tid & 7u);
    int row      = bx * 32 + sub_id;
    if (row >= Q4E_N_EMBD) return;

    device const uchar* wr = wd_exp + ulong(row) * p.dn_rb;
    if (p.down_type == QF4_TYPE_IQ3_XXS || p.down_type == QF4_TYPE_Q8_0) {
        float d_acc[Q4E_MOE_TILE_M];
        for (int t = 0; t < n_toks; ++t) d_acc[t] = 0.0f;
        for (int ib = sub_lane; ib < (Q4E_MOE_FF_DIM >> 5); ib += 8) {
            char4 dw[8]; float ds;
            if (p.down_type == QF4_TYPE_IQ3_XXS) qf4_unpack_iq3_xxs_sub32(wr, ib, dw, ds);
            else                                 qf4_unpack_q8_0_sub32(wr, ib, dw, ds);
            for (int t = 0; t < n_toks; ++t) {
                d_acc[t] += (ds * float(s_x[t][ib].ds.x)) * float(qf4_dot_char4x8_sram(dw, s_x[t][ib]));
            }
        }
        for (int t = 0; t < n_toks; ++t) {
            float s = qf4_subwarp_sum<8>(d_acc[t]);
            if (sub_lane == 0) {
                atomic_fetch_add_explicit(&y_moe[ulong(s_task.tok_idx[t]) * Q4E_N_EMBD + ulong(row)], s * s_task.tok_w[t], memory_order_relaxed);
            }
        }
    } else if (p.down_type == QF4_TYPE_IQ2_XS) {
        float d_acc[Q4E_MOE_TILE_M];
        for (int t = 0; t < n_toks; ++t) d_acc[t] = 0.0f;
        for (int ib = sub_lane; ib < (Q4E_MOE_FF_DIM >> 5); ib += 8) {
            char4 dw[8]; float ds; int l0, l1;
            qf4_unpack_iq2_xs_sub32(wr, ib, dw, ds, l0, l1);
            for (int t = 0; t < n_toks; ++t) {
                int2 dp = qf4_dot_char4x4_pair_sram(dw, s_x[t][ib]);
                d_acc[t] += (ds * float(s_x[t][ib].ds.x)) * float((dp.x * l0 + dp.y * l1 + (dp.x + dp.y) / 2) / 4);
            }
        }
        for (int t = 0; t < n_toks; ++t) {
            float s = qf4_subwarp_sum<8>(d_acc[t]);
            if (sub_lane == 0) {
                atomic_fetch_add_explicit(&y_moe[ulong(s_task.tok_idx[t]) * Q4E_N_EMBD + ulong(row)], s * s_task.tok_w[t], memory_order_relaxed);
            }
        }
    } else {
        for (int t = 0; t < n_toks; ++t) {
            float s = qf4_subwarp_sum<8>(qf4_subwarp_row_dot_partial<8>(p.down_type, wr, s_x[t], Q4E_MOE_FF_DIM, sub_lane));
            if (sub_lane == 0) {
                float w = s_task.tok_w[t];
                ulong dst_idx = ulong(s_task.tok_idx[t]) * Q4E_N_EMBD + ulong(row);
                atomic_fetch_add_explicit(&y_moe[dst_idx], s * w, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// 6. Fast Greedy Argmax, Speculative Top-K + LSE, & Recurrent Rollback
// ============================================================================

struct Q4eArgmaxParams {
    int vocab_size;
    int rel_mask0;
    int rel_mask1;
    int idx_offset;
};

kernel void q4e_argmax_f32_masked_kernel(
    device const float* logits [[buffer(0)]],
    device int* out_idx [[buffer(1)]],
    constant Q4eArgmaxParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_val[8];
    threadgroup int   s_idx[8];

    uint warp = tid >> 5;
    uint lane = tid & 31u;

    float best_v = -1e30f;
    int   best_i = 0;

    for (int i = int(tid); i < p.vocab_size; i += 256) {
        float v = (i == p.rel_mask0 || i == p.rel_mask1) ? -1e30f : logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort mask = 16; mask > 0; mask >>= 1) {
        float ov = simd_shuffle_xor(best_v, mask);
        int   oi = simd_shuffle_xor(best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        best_v = (lane < 8u) ? s_val[lane] : -1e30f;
        best_i = (lane < 8u) ? s_idx[lane] : 0x7FFFFFFF;
        for (ushort mask = 4; mask > 0; mask >>= 1) {
            float ov = simd_shuffle_xor(best_v, mask);
            int   oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_idx[0] = best_i + p.idx_offset;
            ((device float*)out_idx)[1] = best_v;
        }
    }
}

kernel void q4e_add_f32_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int& n_floats [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n_floats) {
        dst[gid] += src[gid];
    }
}

kernel void q4e_capture_dflash_tap_kernel(
    device const float* d_R [[buffer(0)]],
    device ushort* d_tap_dst [[buffer(1)]],
    constant int& tap_slot [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int j = int(tgpig.x) * 256 + int(tid);
    if (j >= Q4E_N_EMBD) return;
    int m = int(tgpig.y);

    device const float* r_base = d_R + ulong(m) * Q4E_STREAM_TOTAL;
    float mean_v = 0.25f * (r_base[0 * Q4E_N_EMBD + j] +
                            r_base[1 * Q4E_N_EMBD + j] +
                            r_base[2 * Q4E_N_EMBD + j] +
                            r_base[3 * Q4E_N_EMBD + j]);
    d_tap_dst[(ulong(m) * 5ul + ulong(tap_slot)) * Q4E_N_EMBD + ulong(j)] = qf4_fp32_to_bf16(mean_v);
}

kernel void q4e_quantize_bf16_to_q8_1_kernel(
    device const ushort* x_bf16 [[buffer(0)]],
    device Qf4BlockQ8_1* y_q8 [[buffer(1)]],
    constant int& total_blocks32 [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int blk_idx = int(tgpig) * 8 + int(tid >> 5);
    if (blk_idx >= total_blocks32) return;
    uint lane = tid & 31u;
    float val = qf4_bf16_to_fp32(x_bf16[ulong(blk_idx) * 32ul + lane]);
    qf4_write_q8_1_lane(y_q8 + blk_idx, val, lane);
}

kernel void q4e_rollback_ple_conv_kernel(
    device float* hist [[buffer(0)]],
    device const float* ckpt_hist [[buffer(1)]],
    device const float* save_normd [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int ch = int(gid);
    if (ch >= Q4E_STREAM_TOTAL) return;
    int keep = Q4E_PLE_HIST - K;
    for (int i = 0; i < Q4E_PLE_HIST; ++i) {
        hist[i * Q4E_STREAM_TOTAL + ch] = (i < keep)
            ? ckpt_hist[(i + K) * Q4E_STREAM_TOTAL + ch]
            : save_normd[ulong(i - keep) * Q4E_STREAM_TOTAL + ulong(ch)];
    }
}

kernel void q4e_rollback_all_gdn_conv_kernel(
    constant Q4eGpuMutPtr* gdn_conv_ptrs [[buffer(0)]],
    device const float* d_ckpt_gdn_conv_all [[buffer(1)]],
    device const float* d_save_gdn_qkv_raw_all [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int c = int(tgpig.x) * 256 + int(tid);
    if (c >= Q4E_GDN_QKV_DIM) return;
    int gdn_idx = int(tgpig.y); // 0..35

    device float* conv = gdn_conv_ptrs[gdn_idx].p;
    if (conv == nullptr) return;
    device const float* ckpt = d_ckpt_gdn_conv_all + ulong(gdn_idx) * ulong(3 * Q4E_GDN_QKV_DIM);
    device const float* raw  = d_save_gdn_qkv_raw_all + ulong(gdn_idx) * ulong(Q4E_SPEC_MAX_M * Q4E_GDN_QKV_DIM);
    int keep = 3 - K;
    for (int i = 0; i < 3; ++i) {
        conv[i * Q4E_GDN_QKV_DIM + c] = (i < keep)
            ? ckpt[(i + K) * Q4E_GDN_QKV_DIM + c]
            : raw[ulong(i - keep) * Q4E_GDN_QKV_DIM + ulong(c)];
    }
}

kernel void q4e_rollback_all_gdn_ssm_kernel(
    constant Q4eGpuMutPtr* gdn_ssm_ptrs [[buffer(0)]],
    device const float* d_ckpt_gdn_ssm_all [[buffer(1)]],
    device const float* d_save_gdn_qkv_conv_all [[buffer(2)]],
    device const float* d_save_gdn_gate_all [[buffer(3)]],
    device const float* d_save_gdn_beta_all [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup float4 s_k[8][32];

    int gdn_idx  = int(tgpig.y);
    device float* ssm_base = gdn_ssm_ptrs[gdn_idx].p;
    if (ssm_base == nullptr) return;

    int h        = int(tgpig.x >> 2);
    int j_blk    = int(tgpig.x & 3u) * 32;
    int lane     = int(tid2.x);
    int warp     = int(tid2.y);
    int j_base   = j_blk + warp * 4;
    int j_sub    = lane >> 3;
    int sub_lane = lane & 7;
    int j_col    = j_base + j_sub;
    int i_base   = lane * 4;
    int qk_h     = h % Q4E_GDN_N_K_HEAD;

    ulong ssm_stride  = ulong(Q4E_GDN_N_V_HEAD) * Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM;
    ulong qkv_stride  = ulong(Q4E_SPEC_MAX_M) * Q4E_GDN_QKV_DIM;
    ulong gate_stride = ulong(Q4E_SPEC_MAX_M) * Q4E_GDN_N_V_HEAD;

    device const float* S_ckpt    = d_ckpt_gdn_ssm_all + ulong(gdn_idx) * ssm_stride + ulong(h) * ulong(Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM);
    device const float* qkv_base  = d_save_gdn_qkv_conv_all + ulong(gdn_idx) * qkv_stride;
    device const float* gate_base = d_save_gdn_gate_all     + ulong(gdn_idx) * gate_stride;
    device const float* beta_base = d_save_gdn_beta_all     + ulong(gdn_idx) * gate_stride;

    float4 s_reg[4];
    for (int g = 0; g < 4; ++g) {
        int i0 = (g * 8 + sub_lane) * 4;
        s_reg[g] = float4(
            S_ckpt[(i0 + 0) * Q4E_GDN_HEAD_DIM + j_col],
            S_ckpt[(i0 + 1) * Q4E_GDN_HEAD_DIM + j_col],
            S_ckpt[(i0 + 2) * Q4E_GDN_HEAD_DIM + j_col],
            S_ckpt[(i0 + 3) * Q4E_GDN_HEAD_DIM + j_col]);
    }

    for (int m = 0; m < K; ++m) {
        device const float* qkv_m = qkv_base + ulong(m) * Q4E_GDN_QKV_DIM;
        float4 k4 = *(device const float4*)(qkv_m + Q4E_GDN_QK_DIM + qk_h * Q4E_GDN_HEAD_DIM + i_base);
        s_k[warp][lane] = k4;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float decay = exp(gate_base[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)]);
        float b     = beta_base[ulong(m) * Q4E_GDN_N_V_HEAD + ulong(h)];
        float v_col = qkv_m[2 * Q4E_GDN_QK_DIM + h * Q4E_GDN_HEAD_DIM + j_col];

        float kv = 0.0f;
        float4 kg_reg[4];
        for (int g = 0; g < 4; ++g) {
            float4 kg = s_k[warp][g * 8 + sub_lane];
            kg_reg[g] = kg;
            s_reg[g] *= decay;
            kv += dot(s_reg[g], kg);
        }
        for (ushort mask = 4; mask > 0; mask >>= 1) {
            kv += simd_shuffle_xor(kv, mask);
        }
        float d = (v_col - kv) * b;
        for (int g = 0; g < 4; ++g) {
            s_reg[g] += kg_reg[g] * d;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* S_dst = ssm_base + ulong(h) * ulong(Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM);
    for (int g = 0; g < 4; ++g) {
        int i0 = (g * 8 + sub_lane) * 4;
        S_dst[(i0 + 0) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].x;
        S_dst[(i0 + 1) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].y;
        S_dst[(i0 + 2) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].z;
        S_dst[(i0 + 3) * Q4E_GDN_HEAD_DIM + j_col] = s_reg[g].w;
    }
}

struct Q4eRollbackQsaParams {
    int pos_start;
    int K;
};

kernel void q4e_rollback_all_qsa_tail_kernel(
    constant Q4eGpuMutPtr* qsa_tail_ptrs [[buffer(0)]],
    device const float* d_ckpt_qsa_tail_all [[buffer(1)]],
    device const float* d_save_qsa_idx_raw_all [[buffer(2)]],
    constant Q4eRollbackQsaParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qsa_idx = int(tgpig); // 0..11
    int d       = int(tid);   // 0..127
    device float* tail = qsa_tail_ptrs[qsa_idx].p;
    if (tail == nullptr) return;

    device const float* ck  = d_ckpt_qsa_tail_all    + ulong(qsa_idx) * ulong(4 * Q4E_QSA_IDX_DIM);
    device const float* raw = d_save_qsa_idx_raw_all + ulong(qsa_idx) * ulong(Q4E_SPEC_MAX_M * Q4E_QSA_IDX_DIM);

    float t[4];
    for (int s = 0; s < 4; ++s) t[s] = ck[s * Q4E_QSA_IDX_DIM + d];
    for (int step = 0; step < p.K; ++step) {
        t[(p.pos_start + step) & 3] = raw[ulong(step) * Q4E_QSA_IDX_DIM + ulong(d)];
    }
    for (int s = 0; s < 4; ++s) tail[s * Q4E_QSA_IDX_DIM + d] = t[s];
}

struct Q4eTopkLseParams {
    int   vocab_size;
    int   mask0;
    int   mask1;
    int   mask2;
    int   mask3;
    float inv_temp;
    int   k_out;
    uint  has_lse;
};

kernel void q4e_spec_greedy_argmax_stage1_kernel(
    device const float* logits_batch [[buffer(0)]],
    device float* part_vals [[buffer(1)]],
    device int* part_ids [[buffer(2)]],
    constant Q4eTopkLseParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_val[8];
    threadgroup int   s_id[8];

    int bx    = int(tgpig.x); // 0..63
    int m     = int(tgpig.y);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    device const float* row = logits_batch + ulong(m) * ulong(p.vocab_size);
    float bv = -1e30f;
    int   bi = 0x7FFFFFFF;

    for (int u = 0; u < 16; ++u) {
        int blk_perm = (bx + u * 17) & 63;
        int idx = (u * 64 + blk_perm) * 256 + int(tid);
        if (idx < p.vocab_size && idx != p.mask0 && idx != p.mask1 && idx != p.mask2 && idx != p.mask3) {
            float val = row[idx];
            if (val > bv || (val == bv && idx < bi)) {
                bv = val;
                bi = idx;
            }
        }
    }

    for (ushort mask = 16; mask > 0; mask >>= 1) {
        float ov = simd_shuffle_xor(bv, mask);
        int   oi = simd_shuffle_xor(bi, mask);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_val[warp] = bv;
        s_id[warp]  = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        bv = (lane < 8u) ? s_val[lane] : -1e30f;
        bi = (lane < 8u) ? s_id[lane]  : 0x7FFFFFFF;
        for (ushort mask = 4; mask > 0; mask >>= 1) {
            float ov = simd_shuffle_xor(bv, mask);
            int   oi = simd_shuffle_xor(bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_vals[m * 64 + bx] = bv;
            part_ids[m * 64 + bx]  = bi;
        }
    }
}

kernel void q4e_spec_greedy_argmax_stage2_kernel(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    device int* out_ids [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_val[2];
    threadgroup int   s_id[2];

    int m     = int(tgpig);
    uint warp = tid >> 5; // 0..1
    uint lane = tid & 31u;

    float bv = part_vals[m * 64 + int(tid)];
    int   bi = part_ids[m * 64 + int(tid)];

    for (ushort mask = 16; mask > 0; mask >>= 1) {
        float ov = simd_shuffle_xor(bv, mask);
        int   oi = simd_shuffle_xor(bi, mask);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        s_val[warp] = bv;
        s_id[warp]  = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        bool take1 = (s_val[1] > s_val[0]) || (s_val[1] == s_val[0] && s_id[1] < s_id[0]);
        int  win   = take1 ? 1 : 0;
        out_vals[ulong(m) * 64ul] = s_val[win];
        out_ids[ulong(m) * 64ul]  = s_id[win];
    }
}

kernel void q4e_topk_lse_stage1_kernel(
    device const float* logits_batch [[buffer(0)]],
    device float* part_vals [[buffer(1)]],
    device int* part_ids [[buffer(2)]],
    device float* part_max [[buffer(3)]],
    device float* part_sum_exp [[buffer(4)]],
    constant Q4eTopkLseParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_val[8];
    threadgroup int   s_id[8];
    threadgroup int   s_wtid[8];
    threadgroup int   s_wu[8];
    threadgroup int   s_win_tid;
    threadgroup int   s_win_u;

    int bx    = int(tgpig.x); // 0..63
    int m     = int(tgpig.y);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    device const float* row = logits_batch + ulong(m) * ulong(p.vocab_size);
    float v[16];
    int   id[16];
    float l_max = -1e30f;

    for (int u = 0; u < 16; ++u) {
        int blk_perm = (bx + u * 17) & 63;
        int idx = (u * 64 + blk_perm) * 256 + int(tid);
        float val = -1e30f;
        if (idx < p.vocab_size && idx != p.mask0 && idx != p.mask1 && idx != p.mask2 && idx != p.mask3) {
            val = row[idx];
        }
        v[u]  = val;
        id[u] = idx;
        l_max = max(l_max, val);
    }

    if (p.has_lse != 0) {
        float w_max = simd_max(l_max);
        if (lane == 0) s_val[warp] = w_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0) {
            float bm = (lane < 8u) ? s_val[lane] : -1e30f;
            bm = simd_max(bm);
            if (lane == 0) s_val[0] = bm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float b_max = s_val[0];

        float l_sum = 0.0f;
        for (int u = 0; u < 16; ++u) {
            if (v[u] > -1e25f) l_sum += exp((v[u] - b_max) * p.inv_temp);
        }
        l_sum = simd_sum(l_sum);
        if (lane == 0) s_val[warp] = l_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_val[w];
            part_max[m * 64 + bx]     = b_max;
            part_sum_exp[m * 64 + bx] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out_v = part_vals + (ulong(m) * 64ul + ulong(bx)) * 16ul;
    device int*   out_i = part_ids  + (ulong(m) * 64ul + ulong(bx)) * 16ul;

    for (int k = 0; k < 16; ++k) {
        float bv   = v[0];
        int   bi   = id[0];
        int   bu   = 0;
        for (int u = 1; u < 16; ++u) {
            if (v[u] > bv || (v[u] == bv && id[u] < bi)) {
                bv = v[u]; bi = id[u]; bu = u;
            }
        }
        int btid = int(tid);
        for (ushort mask = 16; mask > 0; mask >>= 1) {
            float ov   = simd_shuffle_xor(bv, mask);
            int   oi   = simd_shuffle_xor(bi, mask);
            int   otid = simd_shuffle_xor(btid, mask);
            int   ou   = simd_shuffle_xor(bu, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; btid = otid; bu = ou;
            }
        }
        if (lane == 0) {
            s_val[warp]  = bv;
            s_id[warp]   = bi;
            s_wtid[warp] = btid;
            s_wu[warp]   = bu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0) {
            bv   = (lane < 8u) ? s_val[lane]  : -1e30f;
            bi   = (lane < 8u) ? s_id[lane]   : 0x7FFFFFFF;
            btid = (lane < 8u) ? s_wtid[lane] : -1;
            bu   = (lane < 8u) ? s_wu[lane]   : 0;
            for (ushort mask = 4; mask > 0; mask >>= 1) {
                float ov   = simd_shuffle_xor(bv, mask);
                int   oi   = simd_shuffle_xor(bi, mask);
                int   otid = simd_shuffle_xor(btid, mask);
                int   ou   = simd_shuffle_xor(bu, mask);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; btid = otid; bu = ou;
                }
            }
            if (lane == 0) {
                out_v[k]  = bv;
                out_i[k]  = bi;
                s_win_tid = btid;
                s_win_u   = bu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) == s_win_tid) {
            v[s_win_u] = -1e30f;
        }
    }
}

kernel void q4e_topk_lse_stage2_kernel(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids [[buffer(1)]],
    device const float* part_max [[buffer(2)]],
    device const float* part_sum_exp [[buffer(3)]],
    device float* out_vals [[buffer(4)]],
    device int* out_ids [[buffer(5)]],
    device float* out_max [[buffer(6)]],
    device float* out_sum_exp [[buffer(7)]],
    constant Q4eTopkLseParams& p [[buffer(8)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_val[2];
    threadgroup int   s_id[2];
    threadgroup int   s_wtid[2];
    threadgroup int   s_wu[2];
    threadgroup int   s_win_tid;
    threadgroup int   s_win_u;

    int m     = int(tgpig);
    uint warp = tid >> 5; // 0..1
    uint lane = tid & 31u;

    if (p.has_lse != 0) {
        float pm = part_max[m * 64 + int(tid)];
        float ps = part_sum_exp[m * 64 + int(tid)];
        float wm = simd_max(pm);
        if (lane == 0) s_val[warp] = wm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_max = max(s_val[0], s_val[1]);
        float ws = (ps > 0.0f) ? (ps * exp((pm - g_max) * p.inv_temp)) : 0.0f;
        ws = simd_sum(ws);
        if (lane == 0) s_val[warp] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            out_max[m]     = g_max;
            out_sum_exp[m] = s_val[0] + s_val[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* pv = part_vals + (ulong(m) * 64ul + tid) * 16ul;
    device const int*   pi = part_ids  + (ulong(m) * 64ul + tid) * 16ul;
    float v[16];
    int   id[16];
    for (int u = 0; u < 16; ++u) { v[u] = pv[u]; id[u] = pi[u]; }

    device float* ov_row = out_vals + ulong(m) * ulong(p.k_out);
    device int*   oi_row = out_ids  + ulong(m) * ulong(p.k_out);

    for (int k = 0; k < p.k_out; ++k) {
        float bv = v[0];
        int   bi = id[0];
        int   bu = 0;
        for (int u = 1; u < 16; ++u) {
            if (v[u] > bv || (v[u] == bv && id[u] < bi)) {
                bv = v[u]; bi = id[u]; bu = u;
            }
        }
        int btid = int(tid);
        for (ushort mask = 16; mask > 0; mask >>= 1) {
            float ov   = simd_shuffle_xor(bv, mask);
            int   oi   = simd_shuffle_xor(bi, mask);
            int   otid = simd_shuffle_xor(btid, mask);
            int   ou   = simd_shuffle_xor(bu, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; btid = otid; bu = ou;
            }
        }
        if (lane == 0) {
            s_val[warp]  = bv;
            s_id[warp]   = bi;
            s_wtid[warp] = btid;
            s_wu[warp]   = bu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            bool take1 = (s_val[1] > s_val[0]) || (s_val[1] == s_val[0] && s_id[1] < s_id[0]);
            int  win   = take1 ? 1 : 0;
            ov_row[k] = s_val[win];
            oi_row[k] = s_id[win];
            s_win_tid = s_wtid[win];
            s_win_u   = s_wu[win];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) == s_win_tid) {
            v[s_win_u] = -1e30f;
        }
    }
}

// ============================================================================
// 7. DFlash2 5-Layer Block-Diffusion Speculative Drafter + Selector Lattice
// ============================================================================

struct Q4eDflashNormParams {
    float eps;
    uint  has_q8;
};

kernel void q4e_dflash2_rmsnorm_2560_q8_1_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* w_norm [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    device Qf4BlockQ8_1* q8_out [[buffer(3)]],
    constant Q4eDflashNormParams& p [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int m     = int(tgpig);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    device const float* xr = x_in  + ulong(m) * Q4E_DFLASH2_HIDDEN;
    device float*       yr = x_out + ulong(m) * Q4E_DFLASH2_HIDDEN;

    float ss = 0.0f;
    for (int j = int(tid); j < Q4E_DFLASH2_HIDDEN; j += 256) {
        float v = xr[j];
        ss += v * v;
    }
    float rstd = rsqrt(qf4_block_sum<8>(ss, smem, tid) * (1.0f / float(Q4E_DFLASH2_HIDDEN)) + p.eps);

    for (int pass = 0; pass < 10; ++pass) {
        int j = pass * 256 + int(tid);
        float val = xr[j] * rstd * w_norm[j];
        yr[j] = val;
        if (p.has_q8 != 0) {
            device Qf4BlockQ8_1* blk = q8_out + ulong(m) * (Q4E_DFLASH2_HIDDEN / 32) + ulong(pass * 8) + warp;
            qf4_write_q8_1_lane(blk, val, lane);
        }
    }
}

struct Q4eDflashConvParams {
    int   side;
    float eps;
    uint  has_post_ln;
    uint  has_q8;
};

kernel void q4e_dflash2_grouped_conv_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* conv_coef [[buffer(1)]],
    device const float* base_kernel [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    device const float* post_ln_w [[buffer(4)]],
    device float* post_ln_out [[buffer(5)]],
    device Qf4BlockQ8_1* q8_out [[buffer(6)]],
    constant Q4eDflashConvParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[8];
    int pos_b = int(tgpig); // 0..7
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    device const float* bk0 = base_kernel + ulong(p.side * 2 + 0) * Q4E_DFLASH2_HIDDEN;
    device const float* bk1 = base_kernel + ulong(p.side * 2 + 1) * Q4E_DFLASH2_HIDDEN;
    device const float* cf0 = conv_coef   + ulong(pos_b * 640 + (p.side * 2 + 0) * Q4E_DFLASH2_GROUPS);
    device const float* cf1 = conv_coef   + ulong(pos_b * 640 + (p.side * 2 + 1) * Q4E_DFLASH2_GROUPS);
    device const float* xp  = x_in + ulong(pos_b) * Q4E_DFLASH2_HIDDEN;
    device const float* xm1 = (pos_b > 0) ? (x_in + ulong(pos_b - 1) * Q4E_DFLASH2_HIDDEN) : nullptr;

    if (p.side == 0) {
        device float* yp = x_out + ulong(pos_b) * Q4E_DFLASH2_HIDDEN;
        for (int pass = 0; pass < 10; ++pass) {
            int c = pass * 256 + int(tid);
            int g = c >> 4;
            float c0 = bk0[c] + cf0[g];
            float c1 = bk1[c] + cf1[g];
            float val = c0 * xp[c] + ((pos_b > 0) ? (c1 * xm1[c]) : 0.0f);
            yp[c] = val;
            if (p.has_q8 != 0) {
                device Qf4BlockQ8_1* blk = q8_out + ulong(pos_b) * (Q4E_DFLASH2_HIDDEN / 32) + ulong(pass * 8) + warp;
                qf4_write_q8_1_lane(blk, val, lane);
            }
        }
    } else {
        device float* hp = x_out + ulong(pos_b) * Q4E_DFLASH2_HIDDEN;
        float h_vals[10];
        float ss = 0.0f;
        for (int pass = 0; pass < 10; ++pass) {
            int c = pass * 256 + int(tid);
            int g = c >> 4;
            float c0 = bk0[c] + cf0[g];
            float c1 = bk1[c] + cf1[g];
            float conv_v = c0 * xp[c] + ((pos_b > 0) ? (c1 * xm1[c]) : 0.0f);
            float hv = hp[c] + conv_v;
            hp[c] = hv;
            h_vals[pass] = hv;
            ss += hv * hv;
        }
        if (p.has_post_ln != 0) {
            float rstd = rsqrt(qf4_block_sum<8>(ss, smem, tid) * (1.0f / float(Q4E_DFLASH2_HIDDEN)) + p.eps);
            device float* lnp = post_ln_out + ulong(pos_b) * Q4E_DFLASH2_HIDDEN;
            for (int pass = 0; pass < 10; ++pass) {
                int c = pass * 256 + int(tid);
                float val = h_vals[pass] * rstd * post_ln_w[c];
                lnp[c] = val;
                if (p.has_q8 != 0) {
                    device Qf4BlockQ8_1* blk = q8_out + ulong(pos_b) * (Q4E_DFLASH2_HIDDEN / 32) + ulong(pass * 8) + warp;
                    qf4_write_q8_1_lane(blk, val, lane);
                }
            }
        }
    }
}

struct Q4eDflashPrepKvParams {
    int   pos_start;
    int   sub_n;
    float eps;
    uint  split_kv;
};

kernel void q4e_dflash2_prep_ctx_kv_kernel(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device ushort* k_cache [[buffer(3)]],
    device ushort* v_cache [[buffer(4)]],
    constant Q4eDflashPrepKvParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[4];
    threadgroup float s_kh[Q4E_DFLASH2_HEAD_DIM];

    int kh   = int(tgpig.x); // 0..7
    int m    = int(tgpig.y); // 0..sub_n-1
    int d    = int(tid);     // 0..127
    int pos  = p.pos_start + m;
    int slot = pos & (Q4E_DFLASH2_KV_RING - 1);

    float kv, vv;
    if (p.split_kv != 0) {
        kv = k_in[ulong(m) * Q4E_DFLASH2_KV_DIM + ulong(kh * Q4E_DFLASH2_HEAD_DIM + d)];
        vv = v_in[ulong(m) * Q4E_DFLASH2_KV_DIM + ulong(kh * Q4E_DFLASH2_HEAD_DIM + d)];
    } else {
        device const float* row = k_in + ulong(m) * ulong(2 * Q4E_DFLASH2_KV_DIM);
        kv = row[kh * Q4E_DFLASH2_HEAD_DIM + d];
        vv = row[Q4E_DFLASH2_KV_DIM + kh * Q4E_DFLASH2_HEAD_DIM + d];
    }

    float ss = qf4_block_sum<4>(kv * kv, smem, tid);
    s_kh[d] = kv * rsqrt(ss * (1.0f / float(Q4E_DFLASH2_HEAD_DIM)) + p.eps) * k_norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q4e_rope_neox_tg(s_kh, d, Q4E_DFLASH2_HEAD_DIM, pos, Q4E_DFLASH2_THETA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong dst_off = ulong(slot) * Q4E_DFLASH2_KV_DIM + ulong(kh * Q4E_DFLASH2_HEAD_DIM + d);
    k_cache[dst_off] = qf4_fp32_to_bf16(s_kh[d]);
    v_cache[dst_off] = qf4_fp32_to_bf16(vv);
}

kernel void q4e_dflash2_prep_block_qkv_kernel(
    device const float* qkv_in [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device ushort* k_blk_out [[buffer(4)]],
    device ushort* v_blk_out [[buffer(5)]],
    constant Q4eDflashPrepKvParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float smem[4];
    threadgroup float s_vec[Q4E_DFLASH2_HEAD_DIM];

    int bx  = int(tgpig.x); // 0..47
    int m   = int(tgpig.y); // 0..7
    int d   = int(tid);     // 0..127
    int pos = p.pos_start + m;
    device const float* row = qkv_in + ulong(m) * Q4E_DFLASH2_QKV_DIM;

    if (bx < Q4E_DFLASH2_Q_HEADS) {
        int qh = bx;
        float v = row[qh * Q4E_DFLASH2_HEAD_DIM + d];
        float ss = qf4_block_sum<4>(v * v, smem, tid);
        s_vec[d] = v * rsqrt(ss * (1.0f / float(Q4E_DFLASH2_HEAD_DIM)) + p.eps) * q_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4e_rope_neox_tg(s_vec, d, Q4E_DFLASH2_HEAD_DIM, pos, Q4E_DFLASH2_THETA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q_out[(ulong(m) * Q4E_DFLASH2_Q_HEADS + ulong(qh)) * Q4E_DFLASH2_HEAD_DIM + ulong(d)] = s_vec[d];
    } else if (bx < Q4E_DFLASH2_Q_HEADS + Q4E_DFLASH2_KV_HEADS) {
        int kh = bx - Q4E_DFLASH2_Q_HEADS;
        float v = row[Q4E_DFLASH2_Q_DIM + kh * Q4E_DFLASH2_HEAD_DIM + d];
        float ss = qf4_block_sum<4>(v * v, smem, tid);
        s_vec[d] = v * rsqrt(ss * (1.0f / float(Q4E_DFLASH2_HEAD_DIM)) + p.eps) * k_norm_w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4e_rope_neox_tg(s_vec, d, Q4E_DFLASH2_HEAD_DIM, pos, Q4E_DFLASH2_THETA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_blk_out[(ulong(m) * Q4E_DFLASH2_KV_HEADS + ulong(kh)) * Q4E_DFLASH2_HEAD_DIM + ulong(d)] = qf4_fp32_to_bf16(s_vec[d]);
    } else {
        int kh = bx - (Q4E_DFLASH2_Q_HEADS + Q4E_DFLASH2_KV_HEADS);
        float v = row[Q4E_DFLASH2_Q_DIM + Q4E_DFLASH2_KV_DIM + kh * Q4E_DFLASH2_HEAD_DIM + d];
        v_blk_out[(ulong(m) * Q4E_DFLASH2_KV_HEADS + ulong(kh)) * Q4E_DFLASH2_HEAD_DIM + ulong(d)] = qf4_fp32_to_bf16(v);
    }
}

kernel void q4e_dflash2_block_attn_q8_1_kernel(
    device const float* q_blk [[buffer(0)]],
    device const ushort* k_cache [[buffer(1)]],
    device const ushort* v_cache [[buffer(2)]],
    device const ushort* k_blk [[buffer(3)]],
    device const ushort* v_blk [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    device Qf4BlockQ8_1* q8_out [[buffer(6)]],
    constant int& pos_start [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup float s_m[4][8];
    threadgroup float s_l[4][8];
    threadgroup float s_acc[2][8][Q4E_DFLASH2_HEAD_DIM]; // 8 KB

    int kv_h   = int(tgpig.x); // 0..7
    int m_tok  = int(tgpig.y); // 0..7
    int lane   = int(tid2.x);  // 0..31
    int warp   = int(tid2.y);  // 0..7
    int tid    = warp * 32 + lane;
    int d_base = lane * 4;
    int h_base = kv_h * 4;

    int q_pos     = pos_start + m_tok;
    int ctx_start = (q_pos > 2047) ? (q_pos - 2047) : 0;
    int n_ctx     = (pos_start > ctx_start) ? (pos_start - ctx_start) : 0;
    int n_total   = n_ctx + Q4E_DFLASH2_BLOCK;

    float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 q_reg[4];
    for (int qh = 0; qh < 4; ++qh) {
        q_reg[qh] = *(device const float4*)(q_blk + (ulong(m_tok) * Q4E_DFLASH2_Q_HEADS + ulong(h_base + qh)) * Q4E_DFLASH2_HEAD_DIM + ulong(d_base)) * scale;
    }

    float m_w[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc_w[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (int s = warp; s < n_total; s += 8) {
        uint2 k_u2, v_u2;
        if (s < n_ctx) {
            int slot = (ctx_start + s) & (Q4E_DFLASH2_KV_RING - 1);
            ulong off = (ulong(slot) * Q4E_DFLASH2_KV_HEADS + ulong(kv_h)) * Q4E_DFLASH2_HEAD_DIM + ulong(d_base);
            k_u2 = *(device const uint2*)(k_cache + off);
            v_u2 = *(device const uint2*)(v_cache + off);
        } else {
            int b = s - n_ctx;
            ulong off = (ulong(b) * Q4E_DFLASH2_KV_HEADS + ulong(kv_h)) * Q4E_DFLASH2_HEAD_DIM + ulong(d_base);
            k_u2 = *(device const uint2*)(k_blk + off);
            v_u2 = *(device const uint2*)(v_blk + off);
        }
        float4 kf = float4(
            as_type<float>(k_u2.x << 16),
            as_type<float>(k_u2.x & 0xFFFF0000u),
            as_type<float>(k_u2.y << 16),
            as_type<float>(k_u2.y & 0xFFFF0000u));
        float4 vf = float4(
            as_type<float>(v_u2.x << 16),
            as_type<float>(v_u2.x & 0xFFFF0000u),
            as_type<float>(v_u2.y << 16),
            as_type<float>(v_u2.y & 0xFFFF0000u));

        for (int qh = 0; qh < 4; ++qh) {
            float score = simd_sum(dot(q_reg[qh], kf));
            if (score > m_w[qh]) {
                float alpha = exp(m_w[qh] - score);
                m_w[qh] = score;
                l_w[qh] = l_w[qh] * alpha + 1.0f;
                acc_w[qh] = acc_w[qh] * alpha + vf;
            } else if (score > m_w[qh] - 20.0f) {
                float pr = exp(score - m_w[qh]);
                l_w[qh] += pr;
                acc_w[qh] += pr * vf;
            }
        }
    }

    if (lane == 0) {
        for (int qh = 0; qh < 4; ++qh) {
            s_m[qh][warp] = m_w[qh];
            s_l[qh][warp] = l_w[qh];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int part = 0; part < 2; ++part) {
        int qh0 = part * 2 + 0;
        int qh1 = part * 2 + 1;

        float m_max0 = -1e30f, m_max1 = -1e30f;
        for (int w = 0; w < 8; ++w) {
            m_max0 = max(m_max0, s_m[qh0][w]);
            m_max1 = max(m_max1, s_m[qh1][w]);
        }
        float l_tot0 = 0.0f, l_tot1 = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[qh0][w] > 0.0f) l_tot0 += s_l[qh0][w] * exp(s_m[qh0][w] - m_max0);
            if (s_l[qh1][w] > 0.0f) l_tot1 += s_l[qh1][w] * exp(s_m[qh1][w] - m_max1);
        }
        float ws0 = (l_w[qh0] > 0.0f) ? exp(m_w[qh0] - m_max0) : 0.0f;
        float ws1 = (l_w[qh1] > 0.0f) ? exp(m_w[qh1] - m_max1) : 0.0f;

        s_acc[0][warp][d_base + 0] = acc_w[qh0].x * ws0;
        s_acc[0][warp][d_base + 1] = acc_w[qh0].y * ws0;
        s_acc[0][warp][d_base + 2] = acc_w[qh0].z * ws0;
        s_acc[0][warp][d_base + 3] = acc_w[qh0].w * ws0;
        s_acc[1][warp][d_base + 0] = acc_w[qh1].x * ws1;
        s_acc[1][warp][d_base + 1] = acc_w[qh1].y * ws1;
        s_acc[1][warp][d_base + 2] = acc_w[qh1].z * ws1;
        s_acc[1][warp][d_base + 3] = acc_w[qh1].w * ws1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sub_h = tid >> 7;
        int d     = tid & 127;
        int qh    = part * 2 + sub_h;
        float l_tot = (sub_h == 0) ? l_tot0 : l_tot1;
        float sum_d = 0.0f;
        for (int w = 0; w < 8; ++w) sum_d += s_acc[sub_h][w][d];
        float val = (l_tot > 0.0f) ? (sum_d / l_tot) : 0.0f;
        ulong head_idx = ulong(m_tok) * Q4E_DFLASH2_Q_HEADS + ulong(h_base + qh);
        attn_out[head_idx * Q4E_DFLASH2_HEAD_DIM + ulong(d)] = val;

        device Qf4BlockQ8_1* blk = q8_out + head_idx * (Q4E_DFLASH2_HEAD_DIM / 32) + ulong(d >> 5);
        qf4_write_q8_1_lane(blk, val, uint(lane));

        if (part == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q4e_dflash2_swiglu_7680_q8_1_kernel(
    device const float* gate_up [[buffer(0)]],
    device Qf4BlockQ8_1* q8_out [[buffer(1)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int bx = int(tgpig.x); // 0..239
    int m  = int(tgpig.y); // 0..7
    device const float* row = gate_up + ulong(m) * ulong(2 * Q4E_DFLASH2_INTER);
    int idx = bx * 32 + int(lane);
    float g = row[idx];
    float u = row[Q4E_DFLASH2_INTER + idx];
    float val = (g / (1.0f + exp(-g))) * u;
    qf4_write_q8_1_lane(q8_out + ulong(m) * (Q4E_DFLASH2_INTER / 32) + ulong(bx), val, lane);
}

inline float q4e_dequant_q4_0_elem(device const uchar* row_blocks, int r) {
    device const uchar* blk = row_blocks + ulong(r >> 5) * 18ul;
    int sub = r & 31;
    uchar bv = blk[2 + (sub & 15)];
    int nib = (sub < 16) ? int(bv & 0x0Fu) : int(bv >> 4);
    return float(nib - 8) * qf4_read_half(blk);
}

struct Q4eSelectorParams {
    int   vocab_size;
    int   anchor_token_id;
    float temperature;
    float top_p;
    float min_p;
    float draft_conf;
    int   max_drafts;
    uint  greedy;
    uint  has_uniforms;
    uint  has_out_num_drafts;
    uint  has_out_cand_ids;
    uint  has_out_q_probs;
};

// Uses 23.0 KB threadgroup memory (< 32 KB Apple Silicon limit!) by tiling the 256-dim rank dot product in two 128-dim passes!
kernel void q4e_dflash2_selector_walk_kernel(
    device const int* cand_ids [[buffer(0)]],
    device const float* unary_logits [[buffer(1)]],
    device const float* sel_hidden [[buffer(2)]],
    device const uchar* pred_codebook [[buffer(3)]],
    device const uchar* succ_codebook [[buffer(4)]],
    device const float* uniforms_7 [[buffer(5)]],
    device int* out_tokens_7 [[buffer(6)]],
    device int* out_num_drafts [[buffer(7)]],
    device int* out_cand_ids_7x16 [[buffer(8)]],
    device float* out_q_probs_7x16 [[buffer(9)]],
    constant Q4eSelectorParams& sp [[buffer(10)]],
    uint tid_u [[thread_index_in_threadgroup]])
{
    threadgroup float s_pred_h[16][128]; // 8 KB
    threadgroup float s_succ[16][128];   // 8 KB
    threadgroup float s_scores[7][256];  // 7 KB (Total = 23 KB < 32 KB!)

    int tid = int(tid_u); // 0..255
    int p   = tid >> 4;   // 0..15
    int c   = tid & 15;   // 0..15

    if (tid < 7 * 16 && sp.has_out_cand_ids != 0) {
        out_cand_ids_7x16[tid] = cand_ids[tid];
    }

    int eff_max = (sp.max_drafts > 0 && sp.max_drafts <= Q4E_DFLASH2_GAMMA) ? sp.max_drafts : Q4E_DFLASH2_GAMMA;
    constexpr ulong CODEBOOK_ROW_BYTES = 8ul * 18ul; // 8 Q4_0 blocks = 144 bytes

    for (int e = 0; e < eff_max; ++e) {
        float dot_sum = 0.0f;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int r_off = half_idx * 128;
            if (tid < 128) {
                int r = r_off + tid;
                float he = sel_hidden[e * Q4E_DFLASH2_RANK + r];
                for (int k = 0; k < 16; ++k) {
                    int pred_id = (e == 0) ? sp.anchor_token_id : cand_ids[(e - 1) * 16 + k];
                    if (uint(pred_id) >= uint(sp.vocab_size)) pred_id = 0;
                    int succ_id = cand_ids[e * 16 + k];
                    if (uint(succ_id) >= uint(sp.vocab_size)) succ_id = 0;

                    s_pred_h[k][tid] = q4e_dequant_q4_0_elem(pred_codebook + ulong(pred_id) * CODEBOOK_ROW_BYTES, r) * he;
                    s_succ[k][tid]   = q4e_dequant_q4_0_elem(succ_codebook + ulong(succ_id) * CODEBOOK_ROW_BYTES, r);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (e > 0 || p == 0) {
                for (int r = 0; r < 128; ++r) {
                    dot_sum += s_pred_h[p][r] * s_succ[c][r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s_scores[e][tid] = unary_logits[e * 16 + c] + dot_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        bool is_greedy  = (sp.greedy != 0);
        float inv_t     = (!is_greedy && sp.temperature > 1e-5f) ? (1.0f / sp.temperature) : 1.0f;
        float eff_top_p = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 0.95f;
        float eff_min_p = (sp.min_p > 0.0f) ? sp.min_p : 0.0f;
        float chain_conf = 1.0f;
        int   cur_p      = 0;
        int   num_drafts = 0;

        for (int e = 0; e < eff_max; ++e) {
            threadgroup const float* sc = &s_scores[e][cur_p * 16];
            float max_s = sc[0];
            for (int j = 1; j < 16; ++j) max_s = max(max_s, sc[j]);
            float sum_t1 = 0.0f;
            for (int j = 0; j < 16; ++j) sum_t1 += exp(sc[j] - max_s);
            float step_conf_t1 = (sum_t1 > 0.0f) ? (1.0f / sum_t1) : 1.0f;
            chain_conf *= step_conf_t1;

            int chosen_c = 0;
            if (is_greedy) {
                float best_s = sc[0];
                for (int j = 1; j < 16; ++j) {
                    if (sc[j] > best_s) {
                        best_s = sc[j];
                        chosen_c = j;
                    }
                }
                float min_greedy_conf = (e == 0) ? (sp.draft_conf * 0.55f) : (sp.draft_conf * 0.85f);
                if (sp.draft_conf > 0.0f && chain_conf < min_greedy_conf) break;
                if (sp.has_out_q_probs != 0) {
                    for (int j = 0; j < 16; ++j) {
                        out_q_probs_7x16[e * 16 + j] = (j == chosen_c) ? 1.0f : 0.0f;
                    }
                }
            } else {
                float min_conf = (e == 0) ? (sp.draft_conf * 0.65f) : sp.draft_conf;
                if (sp.draft_conf > 0.0f && chain_conf < min_conf) break;

                float raw_p[16];
                float sum_p = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    raw_p[j] = exp((sc[j] - max_s) * inv_t);
                    sum_p += raw_p[j];
                }
                float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / 16.0f);
                int ord[16];
                for (int j = 0; j < 16; ++j) {
                    raw_p[j] *= inv_sum;
                    ord[j] = j;
                }

                for (int i = 1; i < 16; ++i) {
                    int key = ord[i];
                    float kv = raw_p[key];
                    int j = i - 1;
                    while (j >= 0 && raw_p[ord[j]] < kv) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = key;
                }

                float probs[16];
                for (int j = 0; j < 16; ++j) probs[j] = 0.0f;
                float p0_floor = raw_p[ord[0]] * eff_min_p;
                float cum = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    int idx = ord[k];
                    float pv = raw_p[idx];
                    if (k > 0 && eff_min_p > 0.0f && pv < p0_floor) break;
                    probs[idx] = pv;
                    cum += pv;
                    if (cum >= eff_top_p) break;
                }
                float inv_keep = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
                float u = (sp.has_uniforms != 0) ? uniforms_7[e] : 0.5f;
                float cdf = 0.0f;
                chosen_c = ord[0];
                bool picked = false;
                for (int j = 0; j < 16; ++j) {
                    probs[j] *= inv_keep;
                    if (sp.has_out_q_probs != 0) {
                        out_q_probs_7x16[e * 16 + j] = probs[j];
                    }
                    cdf += probs[j];
                    if (!picked && probs[j] > 0.0f && u <= cdf) {
                        chosen_c = j;
                        picked = true;
                    }
                }
            }
            out_tokens_7[e] = cand_ids[e * 16 + chosen_c];
            cur_p = chosen_c;
            num_drafts = e + 1;
        }
        if (sp.has_out_num_drafts != 0) {
            *out_num_drafts = num_drafts;
        }
    }
}
