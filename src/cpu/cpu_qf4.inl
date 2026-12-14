// cpu_qf4.inl — Multithreaded x86_64 AVX2 / AVX-512 Pure-CPU Kernels for Qwen4 Model Family (moecher::qwen4::qf4_*)

namespace moecher {
namespace qwen4 {

size_t qf4_ggml_row_bytes(int32_t ggml_type, int64_t n_cols) {
    return moecher_cpu::ggml_row_bytes_cpu(ggml_type, n_cols);
}

const char* qf4_ggml_type_name(int32_t ggml_type) {
    switch (ggml_type) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 40: return "Q1_0";
        case 42: return "Q2_0";
        default: return "UNKNOWN";
    }
}

size_t qf4_q8_1_bytes(int64_t n_cols) {
    return (size_t)((n_cols + 31) / 32) * sizeof(moecher::cpu_moe::block_q8_1);
}

void qf4_bind_workspace_cuda(int dev, void* cublas_handle, void* d_bf16_workspace, size_t workspace_bytes) {
    (void)dev; (void)cublas_handle; (void)d_bf16_workspace; (void)workspace_bytes;
}

void qf4_dequant_to_bf16_cuda(
    int32_t ggml_type, const void* W_raw, uint16_t* W_bf16_out,
    int n_rows, int n_cols, cudaStream_t)
{
    if (n_rows <= 0 || n_cols <= 0 || !W_raw || !W_bf16_out) return;
    const size_t rb = qf4_ggml_row_bytes(ggml_type, n_cols);
    moecher_cpu::cpu_parallel_for_chunks(n_rows, 32, [&](int r0, int r1) {
        std::vector<float> tmp((size_t)n_cols);
        for (int r = r0; r < r1; ++r) {
            moecher_cpu::dequant_ggml_row_to_f32_cpu(ggml_type, (const uint8_t*)W_raw + (size_t)r * rb, tmp.data(), n_cols);
            moecher_cpu::f32_to_bf16_vec(tmp.data(), W_bf16_out + (size_t)r * n_cols, n_cols);
        }
    });
}

void qf4_quantize_q8_0_to_q4_0_cuda(
    const void* W_q8_0, void* W_q4_0_out, int n_rows, int n_cols, cudaStream_t)
{
    if (n_rows <= 0 || n_cols <= 0 || !W_q8_0 || !W_q4_0_out) return;
    const int n_blk = n_cols / 32;
    moecher_cpu::cpu_parallel_for_chunks(n_rows, 64, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* bq8 = (const uint8_t*)W_q8_0   + ((size_t)r * n_blk + b) * 34;
                uint8_t*       bq4 = (uint8_t*)W_q4_0_out     + ((size_t)r * n_blk + b) * 18;
                const float d8 = moecher::cpu_moe::cpu_fp16_to_fp32(moecher_cpu::read_u16_unaligned(bq8));
                const int8_t* qs8 = (const int8_t*)(bq8 + 2);
                float v[32];
                float min_v = 0.0f, max_v = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    v[i] = d8 * (float)qs8[i];
                    if (i == 0) { min_v = max_v = v[0]; }
                    else { min_v = std::min(min_v, v[i]); max_v = std::max(max_v, v[i]); }
                }
                const float d_raw = std::max(0.0f, std::max(-min_v * (1.0f / 8.0f), max_v * (1.0f / 7.0f)));
                const uint16_t hd = moecher::cpu_moe::cpu_fp32_to_fp16(d_raw);
                const float df = moecher::cpu_moe::cpu_fp16_to_fp32(hd);
                std::memcpy(bq4, &hd, 2);
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = (df > 1e-12f) ? (uint8_t)std::clamp((int)std::lrint(v[i]      / df) + 8, 0, 15) : 8u;
                    uint8_t hi = (df > 1e-12f) ? (uint8_t)std::clamp((int)std::lrint(v[i + 16] / df) + 8, 0, 15) : 8u;
                    bq4[2 + i] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
    });
}

void qf4_quantize_q8_0_to_q2_k_cuda(
    const void* W_q8_0, void* W_q2_k_out, int n_rows, int n_cols, cudaStream_t)
{
    if (n_rows <= 0 || n_cols <= 0 || (n_cols % 256) != 0 || !W_q8_0 || !W_q2_k_out) return;
    const int n_sb = n_cols / 256;
    const size_t q8_rb  = (size_t)(n_sb * 8) * 34;
    const size_t q2k_rb = (size_t)n_sb * 84;

    moecher_cpu::cpu_parallel_for_chunks(n_rows, 32, [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* row_q8 = (const uint8_t*)W_q8_0   + (size_t)row * q8_rb  + (size_t)(sb * 8) * 34;
                uint8_t*       bq2    = (uint8_t*)W_q2_k_out     + (size_t)row * q2k_rb + (size_t)sb * 84;
                float sc_arr[16], m_arr[16];
                float max_sc = 0.0f, max_min = 0.0f;

                for (int s = 0; s < 16; ++s) {
                    int b8 = s >> 1;
                    int h16 = (s & 1) * 16;
                    const uint8_t* bq8 = row_q8 + (size_t)b8 * 34;
                    float d8 = moecher::cpu_moe::cpu_fp16_to_fp32(moecher_cpu::read_u16_unaligned(bq8));
                    const int8_t* qs8 = (const int8_t*)(bq8 + 2 + h16);
                    float v[16];
                    float min_v = 0.0f, max_v = -1e30f;
                    for (int i = 0; i < 16; ++i) {
                        v[i] = d8 * (float)qs8[i];
                        min_v = std::min(min_v, v[i]);
                        max_v = std::max(max_v, v[i]);
                    }
                    if (max_v < min_v) max_v = min_v;
                    float m_s  = -min_v;
                    float sc_s = (max_v - min_v) * (1.0f / 3.0f);
                    if (sc_s > 1e-12f) {
                        for (int it = 0; it < 2; ++it) {
                            float inv_s = 1.0f / sc_s;
                            float sx = 0.0f, sq = 0.0f, sq2 = 0.0f, sqx = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                float q = std::clamp(std::rint((v[i] + m_s) * inv_s), 0.0f, 3.0f);
                                sx += v[i]; sq += q; sq2 += q * q; sqx += q * v[i];
                            }
                            float den = 16.0f * sq2 - sq * sq;
                            if (den > 1e-6f) {
                                float nsc = (16.0f * sqx - sq * sx) / den;
                                float nb  = (sx - nsc * sq) * (1.0f / 16.0f);
                                if (nsc > 0.0f) { sc_s = nsc; m_s = std::max(0.0f, -nb); }
                            }
                        }
                    } else {
                        sc_s = 0.0f;
                    }
                    sc_arr[s] = sc_s;
                    m_arr[s]  = m_s;
                    max_sc  = std::max(max_sc, sc_s);
                    max_min = std::max(max_min, m_s);
                }

                uint16_t hd    = moecher::cpu_moe::cpu_fp32_to_fp16(max_sc  > 0.0f ? (max_sc  * (1.0f / 15.0f)) : 0.0f);
                uint16_t hdmin = moecher::cpu_moe::cpu_fp32_to_fp16(max_min > 0.0f ? (max_min * (1.0f / 15.0f)) : 0.0f);
                float d_f    = moecher::cpu_moe::cpu_fp16_to_fp32(hd);
                float dmin_f = moecher::cpu_moe::cpu_fp16_to_fp32(hdmin);
                std::memcpy(bq2 + 80, &hd,    2);
                std::memcpy(bq2 + 82, &hdmin, 2);

                uint8_t packed_sm[16];
                for (int s = 0; s < 16; ++s) {
                    uint8_t sn = (d_f    > 0.0f) ? (uint8_t)std::min(15L, std::lrint(sc_arr[s] / d_f))    : 0u;
                    uint8_t mn = (dmin_f > 0.0f) ? (uint8_t)std::min(15L, std::lrint(m_arr[s]  / dmin_f)) : 0u;
                    packed_sm[s] = (uint8_t)(sn | (mn << 4));
                    bq2[s] = packed_sm[s];
                }
                for (int byte_idx = 0; byte_idx < 64; ++byte_idx) {
                    int half128 = byte_idx >> 5;
                    int half16  = (byte_idx >> 4) & 1;
                    int elem_i  = byte_idx & 15;
                    uint8_t qb = 0;
                    for (int lg = 0; lg < 4; ++lg) {
                        int b8 = half128 * 4 + lg;
                        int s  = b8 * 2 + half16;
                        float sub_d = d_f    * (float)(packed_sm[s] & 0x0Fu);
                        float sub_m = dmin_f * (float)(packed_sm[s] >> 4);
                        const uint8_t* bq8 = row_q8 + (size_t)b8 * 34;
                        float wv = moecher::cpu_moe::cpu_fp16_to_fp32(moecher_cpu::read_u16_unaligned(bq8))
                                 * (float)((const int8_t*)(bq8 + 2 + half16 * 16))[elem_i];
                        uint8_t q2 = (sub_d > 1e-12f) ? (uint8_t)std::clamp((int)std::lrint((wv + sub_m) / sub_d), 0, 3) : 0u;
                        qb |= (uint8_t)(q2 << (2 * lg));
                    }
                    bq2[16 + byte_idx] = qb;
                }
            }
        }
    });
}

void qf4_quantize_q8_1_cuda(const float* x, void* vx_q8_1, int total_elems, cudaStream_t) {
    if (total_elems <= 0 || !x || !vx_q8_1) return;
    const int nb = total_elems / 32;
    auto* out = static_cast<moecher::cpu_moe::block_q8_1*>(vx_q8_1);
    moecher_cpu::cpu_parallel_for_chunks(nb, 32, [&](int b0, int b1) {
        moecher_cpu::quantize_f32_to_q8_1_row(x + (size_t)b0 * 32, out + b0, (b1 - b0) * 32);
    });
}

void qf4_project_batchM_cuda(
    int32_t ggml_type, const void* W, const float* x_f32, const void* x_q8_1,
    float* y, int M, int n_rows, int n_cols, cudaStream_t)
{
    moecher_cpu::cpu_project_ggml_batchM(
        ggml_type, W, x_f32,
        static_cast<const moecher::cpu_moe::block_q8_1*>(x_q8_1),
        y, n_rows, n_cols, M, /*accum=*/false, /*alpha=*/1.0f);
}

void qf4_project_cuda(
    int32_t ggml_type, const void* W, const float* x_f32, const void* x_q8_1,
    float* y, int n_rows, int n_cols, cudaStream_t s)
{
    qf4_project_batchM_cuda(ggml_type, W, x_f32, x_q8_1, y, 1, n_rows, n_cols, s);
}

static inline void qf4_bf16_gemm_cpu(const uint16_t* W_bf16, const float* X_f32, float* Y_f32, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0 || !W_bf16 || !X_f32 || !Y_f32) return;
    const int grain = (N >= 1024) ? 32 : ((N >= 128) ? 16 : 4);
    auto run_range = [&](int r0, int r1) {
        float dots[32];
        for (int m_blk = 0; m_blk < M; m_blk += 32) {
            const int sub_m = std::min(32, M - m_blk);
            const float* x_sub = X_f32 + (size_t)m_blk * K;
            for (int r = r0; r < r1; ++r) {
                moecher_cpu::dot_bf16_f32_multi_avx2(W_bf16 + (size_t)r * K, x_sub, (size_t)K, K, sub_m, dots);
                for (int m = 0; m < sub_m; ++m) {
                    Y_f32[(size_t)(m_blk + m) * N + r] = dots[m];
                }
            }
        }
    };
    if ((int64_t)M * N * K >= 65536) {
        moecher_cpu::cpu_parallel_for_chunks(N, grain, run_range);
    } else {
        run_range(0, N);
    }
}

void qf4_embed_to_hc_batchM_cuda(
    int32_t embd_type, const void* d_staged_embd_rows, size_t row_bytes,
    const int32_t* d_row_indices, const uint16_t* d_visual_bf16,
    int vis_rel_start, int vis_count, float* d_R,
    int M, int hidden_size, int hc_count, cudaStream_t)
{
    if (M <= 0 || hidden_size <= 0 || hc_count <= 0 || !d_R) return;
    moecher_cpu::cpu_parallel_for_chunks(M, 4, [&](int m0, int m1) {
        std::vector<float> tmp((size_t)hidden_size);
        for (int m = m0; m < m1; ++m) {
            if (d_visual_bf16 && vis_count > 0 && m >= vis_rel_start && m < vis_rel_start + vis_count) {
                moecher_cpu::bf16_to_f32_vec_avx2(d_visual_bf16 + (size_t)(m - vis_rel_start) * hidden_size, tmp.data(), hidden_size);
            } else {
                int ridx = d_row_indices ? d_row_indices[m] : m;
                moecher_cpu::dequant_ggml_row_to_f32_cpu(embd_type, (const uint8_t*)d_staged_embd_rows + (size_t)ridx * row_bytes, tmp.data(), hidden_size);
            }
            float* rm = d_R + (size_t)m * (size_t)(hc_count * hidden_size);
            for (int s = 0; s < hc_count; ++s) {
                std::memcpy(rm + (size_t)s * hidden_size, tmp.data(), (size_t)hidden_size * sizeof(float));
            }
        }
    });
}

void qf4_hc_read_batchM_cuda(
    const Qf4Dims& d, const float* R, const float* norm_w_f32,
    const uint16_t* down_bf16, const uint16_t* up_bf16, const uint16_t* inject_bf16,
    float* x_out, void* x_q8_1_out, float* gates_out, float* scratch,
    int M, float eps, cudaStream_t)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    const float inv_hc = 1.0f / (float)d.hc_count;

    float* normed = scratch;
    float* h_low  = normed + (size_t)M * hc_tot;
    float* up_raw = h_low  + (size_t)M * d.hc_lowrank;

    // 1. Per-stream RMSNorm
    moecher_cpu::cpu_parallel_for_chunks(M * d.hc_count, 4, [&](int idx0, int idx1) {
        for (int idx = idx0; idx < idx1; ++idx) {
            int s = idx % d.hc_count;
            const float* rs = R + (size_t)idx * d.hidden_size;
            const float* ws = norm_w_f32 + (size_t)s * d.hidden_size;
            float* ns       = normed + (size_t)idx * d.hidden_size;
            float ss = moecher_cpu::dot_f32_avx2(rs, rs, d.hidden_size);
            float rstd = 1.0f / std::sqrt(ss / (float)d.hidden_size + eps);
            for (int j = 0; j < d.hidden_size; ++j) ns[j] = rs[j] * rstd * ws[j];
        }
    });

    // 2. h = silu((down_bf16 @ normed) / hc_count)
    qf4_bf16_gemm_cpu(down_bf16, normed, h_low, M, d.hc_lowrank, hc_tot);
    for (int i = 0; i < M * d.hc_lowrank; ++i) {
        float x = h_low[i] * inv_hc;
        h_low[i] = x / (1.0f + std::exp(-x));
    }

    // 3. up_raw = up_bf16 @ h; optional inject gates = 2 * sigmoid((inject_bf16 @ normed) / hc_count)
    qf4_bf16_gemm_cpu(up_bf16, h_low, up_raw, M, hc_tot, d.hc_lowrank);
    if (inject_bf16 && gates_out) {
        qf4_bf16_gemm_cpu(inject_bf16, normed, gates_out, M, d.hc_count, hc_tot);
        for (int i = 0; i < M * d.hc_count; ++i) {
            float x = gates_out[i] * inv_hc;
            gates_out[i] = 2.0f / (1.0f + std::exp(-x));
        }
    }

    // 4. x_out = mean_s(sigmoid(up_raw[s]) * normed[s]) + optional Q8_1
    auto* q8_dst = static_cast<moecher::cpu_moe::block_q8_1*>(x_q8_1_out);
    const int x_blks = d.hidden_size / 32;
    moecher_cpu::cpu_parallel_for_chunks(M, 2, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* um = up_raw + (size_t)m * hc_tot;
            const float* nm = normed + (size_t)m * hc_tot;
            float* xm = x_out + (size_t)m * d.hidden_size;
            for (int c = 0; c < d.hidden_size; ++c) {
                float acc = 0.0f;
                for (int s = 0; s < d.hc_count; ++s) {
                    float a = um[s * d.hidden_size + c];
                    acc += (1.0f / (1.0f + std::exp(-a))) * nm[s * d.hidden_size + c];
                }
                xm[c] = acc * inv_hc;
            }
            if (q8_dst && (d.hidden_size % 32) == 0) {
                moecher_cpu::quantize_f32_to_q8_1_row(xm, q8_dst + (size_t)m * x_blks, d.hidden_size);
            }
        }
    });
}

void qf4_hc_write_batchM_cuda(
    const Qf4Dims& d, float* R, const float* sub_out, const float* gates,
    int M, cudaStream_t, const float* d_cpu_moe_out)
{
    if (M <= 0 || !R || !sub_out || !gates) return;
    const int hc_tot = d.hc_total();
    moecher_cpu::cpu_parallel_for_chunks(M, 2, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float* rm = R + (size_t)m * hc_tot;
            const float* sm = sub_out + (size_t)m * d.hidden_size;
            const float* cm = d_cpu_moe_out ? (d_cpu_moe_out + (size_t)m * d.hidden_size) : nullptr;
            const float* gm = gates + (size_t)m * d.hc_count;
            for (int c = 0; c < d.hidden_size; ++c) {
                float sub = sm[c] + (cm ? cm[c] : 0.0f);
                for (int s = 0; s < d.hc_count; ++s) {
                    rm[s * d.hidden_size + c] += gm[s] * sub;
                }
            }
        }
    });
}

void qf4_ple_dequant_batchM_cuda(
    int32_t ple_type, const void* d_staged_ple_rows, size_t head_row_bytes,
    int n_heads, int head_dim, float* dst_f32, void* dst_q8_1, int M, cudaStream_t)
{
    if (M <= 0 || n_heads <= 0 || head_dim <= 0 || !d_staged_ple_rows || !dst_f32) return;
    const int ple_dim = n_heads * head_dim;
    auto* q8_dst = static_cast<moecher::cpu_moe::block_q8_1*>(dst_q8_1);
    const int blks = ple_dim / 32;
    moecher_cpu::cpu_parallel_for_chunks(M, 2, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float* dm = dst_f32 + (size_t)m * ple_dim;
            for (int h = 0; h < n_heads; ++h) {
                const uint8_t* r = (const uint8_t*)d_staged_ple_rows + ((size_t)m * n_heads + h) * head_row_bytes;
                moecher_cpu::dequant_ggml_row_to_f32_cpu(ple_type, r, dm + (size_t)h * head_dim, head_dim);
            }
            if (q8_dst && (ple_dim % 32) == 0) {
                moecher_cpu::quantize_f32_to_q8_1_row(dm, q8_dst + (size_t)m * blks, ple_dim);
            }
        }
    });
}

void qf4_ple_forward_batchM_cuda(
    const Qf4Dims& d, float* R,
    const float* ple_norm_q_f32, const float* ple_norm_k_f32, const float* ple_norm_c_f32,
    const void* ple_key_w, int32_t ple_key_type,
    const void* ple_val_w, int32_t ple_val_type,
    const void* ple_conv_w, int32_t ple_conv_type,
    const float* emb_flat_f32, const void* emb_flat_q8_1,
    float* conv_state, float* scratch, int M, float eps, cudaStream_t stream,
    float* conv_after_m0_out, float* conv_after_m1_out)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    float* key_buf = scratch;
    float* val_buf = key_buf + (size_t)M * hc_tot;
    float* gated   = val_buf + (size_t)M * d.hidden_size;
    float* normd   = key_buf; // Safe alias: key_buf[t_off..+hidden] is fully consumed before normd[t_off..+hidden] is written

    qf4_project_batchM_cuda(ple_key_type, ple_key_w, emb_flat_f32, emb_flat_q8_1, key_buf, M, hc_tot,        d.ple_embed_dim, stream);
    qf4_project_batchM_cuda(ple_val_type, ple_val_w, emb_flat_f32, emb_flat_q8_1, val_buf, M, d.hidden_size, d.ple_embed_dim, stream);

    const float inv_sqrt_dim = 1.0f / std::sqrt((float)d.hidden_size);
    moecher_cpu::cpu_parallel_for_chunks(M * d.hc_count, 4, [&](int idx0, int idx1) {
        for (int idx = idx0; idx < idx1; ++idx) {
            int m = idx / d.hc_count;
            int s = idx % d.hc_count;
            size_t s_off = (size_t)s * d.hidden_size;
            size_t t_off = (size_t)m * hc_tot + s_off;
            const float* vm = val_buf + (size_t)m * d.hidden_size;

            float sk = moecher_cpu::dot_f32_avx2(key_buf + t_off, key_buf + t_off, d.hidden_size);
            float sq = moecher_cpu::dot_f32_avx2(R       + t_off, R       + t_off, d.hidden_size);
            float rk = 1.0f / std::sqrt(sk / (float)d.hidden_size + eps);
            float rq = 1.0f / std::sqrt(sq / (float)d.hidden_size + eps);

            float dot = 0.0f;
            for (int j = 0; j < d.hidden_size; ++j) {
                float kn = key_buf[t_off + j] * rk * ple_norm_k_f32[s_off + j];
                float qn = R[t_off + j]       * rq * ple_norm_q_f32[s_off + j];
                dot += kn * qn;
            }
            float g_raw = dot * inv_sqrt_dim;
            float sgn   = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
            float gate  = 1.0f / (1.0f + std::exp(-sgn * std::sqrt(std::max(std::fabs(g_raw), 1e-6f))));

            float sg = 0.0f;
            for (int j = 0; j < d.hidden_size; ++j) {
                float gv = vm[j] * gate;
                gated[t_off + j] = gv;
                sg += gv * gv;
            }
            float rg = 1.0f / std::sqrt(sg / (float)d.hidden_size + eps);
            for (int j = 0; j < d.hidden_size; ++j) {
                normd[t_off + j] = gated[t_off + j] * rg * ple_norm_c_f32[s_off + j];
            }
        }
    });

    moecher_cpu::cpu_parallel_for_chunks(hc_tot, 128, [&](int c0, int c1) {
        for (int ch = c0; ch < c1; ++ch) {
            float w0, w1, w2, w3;
            if (ple_conv_type == 1) {
                const uint16_t* wh = (const uint16_t*)ple_conv_w + (size_t)ch * 4;
                w0 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[0]);
                w1 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[1]);
                w2 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[2]);
                w3 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[3]);
            } else if (ple_conv_type == 30) {
                const uint16_t* wb = (const uint16_t*)ple_conv_w + (size_t)ch * 4;
                w0 = moecher_cpu::u16_bf16_to_f32(wb[0]);
                w1 = moecher_cpu::u16_bf16_to_f32(wb[1]);
                w2 = moecher_cpu::u16_bf16_to_f32(wb[2]);
                w3 = moecher_cpu::u16_bf16_to_f32(wb[3]);
            } else {
                const float* wf = (const float*)ple_conv_w + (size_t)ch * 4;
                w0 = wf[0]; w1 = wf[1]; w2 = wf[2]; w3 = wf[3];
            }
            float pad[10];
            for (int i = 0; i < 9; ++i) pad[i] = conv_state[(size_t)i * hc_tot + ch];
            for (int m = 0; m < M; ++m) {
                size_t off = (size_t)m * hc_tot + ch;
                pad[9] = normd[off];
                float s = w0 * pad[0] + w1 * pad[3] + w2 * pad[6] + w3 * pad[9];
                R[off] += gated[off] + (s / (1.0f + std::exp(-s)));
                for (int i = 0; i < 9; ++i) pad[i] = pad[i + 1];
                if (m == 0 && conv_after_m0_out) {
                    for (int i = 0; i < 9; ++i) conv_after_m0_out[(size_t)i * hc_tot + ch] = pad[i];
                } else if (m == 1 && conv_after_m1_out) {
                    for (int i = 0; i < 9; ++i) conv_after_m1_out[(size_t)i * hc_tot + ch] = pad[i];
                }
            }
            for (int i = 0; i < 9; ++i) conv_state[(size_t)i * hc_tot + ch] = pad[i];
        }
    });
}

void qf4_gdn_forward_batchM_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_z, int32_t z_type,
    const uint16_t* w_a_bf16, const uint16_t* w_b_bf16,
    const float* w_conv_f32, const float* ssm_a_f32, const float* dt_bias_f32, const float* ssm_norm_f32,
    const void* w_out, int32_t out_type,
    float* conv_state, float* ssm_state, float* y_out, float* scratch, void* q8_scratch,
    int M, float eps, cudaStream_t stream,
    float* conv_after_m0_out, float* ssm_after_m0_out,
    float* conv_after_m1_out, float* ssm_after_m1_out)
{
    if (M <= 0) return;
    const int qk_dim  = d.gdn_qk_dim();
    const int v_dim   = d.gdn_v_dim();
    const int qkv_dim = d.gdn_qkv_dim();
    const int n_blocks = qkv_dim / d.gdn_head_dim;

    float* qkv_raw  = scratch;
    float* qkv_conv = qkv_raw  + (size_t)M * qkv_dim;
    float* z_buf    = qkv_conv + (size_t)M * qkv_dim;
    float* a_raw    = z_buf    + (size_t)M * v_dim;
    float* b_raw    = a_raw    + (size_t)M * d.gdn_v_heads;
    float* g_act    = b_raw    + (size_t)M * d.gdn_v_heads;
    float* beta_act = g_act    + (size_t)M * d.gdn_v_heads;
    float* gated    = beta_act + (size_t)M * d.gdn_v_heads;

    qf4_project_batchM_cuda(qkv_type, w_qkv, x_f32, x_q8_1, qkv_raw, M, qkv_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(z_type,   w_z,   x_f32, x_q8_1, z_buf,   M, v_dim,   d.hidden_size, stream);
    qf4_bf16_gemm_cpu(w_a_bf16, x_f32, a_raw, M, d.gdn_v_heads, d.hidden_size);
    qf4_bf16_gemm_cpu(w_b_bf16, x_f32, b_raw, M, d.gdn_v_heads, d.hidden_size);

    // 1. Causal Conv1D (k=4) + SiLU + per-head L2-Norm on Q and K
    moecher_cpu::cpu_parallel_for_chunks(n_blocks, 2, [&](int b0, int b1) {
        const int hd = d.gdn_head_dim;
        std::vector<float> s0((size_t)hd), s1((size_t)hd), s2((size_t)hd);
        for (int blk = b0; blk < b1; ++blk) {
            const int c_base = blk * hd;
            const bool is_qk = (blk < 2 * d.gdn_k_heads);
            const float q_scale = (blk < d.gdn_k_heads) ? (1.0f / std::sqrt((float)hd)) : 1.0f;
            for (int j = 0; j < hd; ++j) {
                s0[j] = conv_state[0 * qkv_dim + c_base + j];
                s1[j] = conv_state[1 * qkv_dim + c_base + j];
                s2[j] = conv_state[2 * qkv_dim + c_base + j];
            }
            for (int m = 0; m < M; ++m) {
                const float* in_m  = qkv_raw  + (size_t)m * qkv_dim + c_base;
                float*       out_m = qkv_conv + (size_t)m * qkv_dim + c_base;
                float ss = 0.0f;
                for (int j = 0; j < hd; ++j) {
                    const float* wc = w_conv_f32 + (size_t)(c_base + j) * 4;
                    float s3 = in_m[j];
                    float v  = s0[j] * wc[0] + s1[j] * wc[1] + s2[j] * wc[2] + s3 * wc[3];
                    float act = v / (1.0f + std::exp(-v));
                    out_m[j] = act;
                    ss += act * act;
                    s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = s3;
                }
                if (is_qk) {
                    float scale = (1.0f / std::sqrt(ss + eps)) * q_scale;
                    for (int j = 0; j < hd; ++j) out_m[j] *= scale;
                }
                if (m == 0 && conv_after_m0_out) {
                    for (int j = 0; j < hd; ++j) {
                        conv_after_m0_out[0 * qkv_dim + c_base + j] = s0[j];
                        conv_after_m0_out[1 * qkv_dim + c_base + j] = s1[j];
                        conv_after_m0_out[2 * qkv_dim + c_base + j] = s2[j];
                    }
                } else if (m == 1 && conv_after_m1_out) {
                    for (int j = 0; j < hd; ++j) {
                        conv_after_m1_out[0 * qkv_dim + c_base + j] = s0[j];
                        conv_after_m1_out[1 * qkv_dim + c_base + j] = s1[j];
                        conv_after_m1_out[2 * qkv_dim + c_base + j] = s2[j];
                    }
                }
            }
            for (int j = 0; j < hd; ++j) {
                conv_state[0 * qkv_dim + c_base + j] = s0[j];
                conv_state[1 * qkv_dim + c_base + j] = s1[j];
                conv_state[2 * qkv_dim + c_base + j] = s2[j];
            }
        }
    });

    // 2. Gate & Beta Activations
    for (int idx = 0; idx < M * d.gdn_v_heads; ++idx) {
        int h = idx % d.gdn_v_heads;
        float x_dt = a_raw[idx] + dt_bias_f32[h];
        float sp   = (x_dt > 20.0f) ? x_dt : std::log(1.0f + std::exp(x_dt));
        g_act[idx]    = ssm_a_f32[h] * sp;
        beta_act[idx] = 1.0f / (1.0f + std::exp(-b_raw[idx]));
    }

    // 3. Parallel AVX2 FMA Gated DeltaNet Recurrence + Head RMSNormGated across all 32 V-heads!
    const int group_rep = d.gdn_v_heads / d.gdn_k_heads;
    moecher_cpu::cpu_parallel_for_chunks(d.gdn_v_heads, 1, [&](int h0, int h1) {
        const int hd = d.gdn_head_dim;
        alignas(32) float kv_mem[256];
        alignas(32) float delta[256];
        alignas(32) float out_vec[256];

        for (int h = h0; h < h1; ++h) {
            const int qk_h = h / group_rep;
            float* S = ssm_state + (size_t)h * (size_t)(hd * hd);

            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv_conv + (size_t)m * qkv_dim;
                const float* q_ptr = qkv_m + qk_h * hd;
                const float* k_ptr = qkv_m + qk_dim + qk_h * hd;
                const float* v_ptr = qkv_m + 2 * qk_dim + h * hd;
                const float decay  = std::exp(g_act[(size_t)m * d.gdn_v_heads + h]);
                const float beta   = beta_act[(size_t)m * d.gdn_v_heads + h];

                std::memset(kv_mem,  0, (size_t)hd * sizeof(float));
                std::memset(out_vec, 0, (size_t)hd * sizeof(float));

                if ((hd % 8) == 0 && hd <= 256) {
                    const __m256 v_decay = _mm256_set1_ps(decay);
                    for (int i = 0; i < hd; ++i) {
                        float* Si = S + (size_t)i * hd;
                        const __m256 vk = _mm256_set1_ps(k_ptr[i]);
                        for (int j = 0; j < hd; j += 8) {
                            __m256 sd = _mm256_mul_ps(_mm256_loadu_ps(Si + j), v_decay);
                            _mm256_storeu_ps(Si + j, sd);
                            _mm256_store_ps(kv_mem + j, _mm256_fmadd_ps(sd, vk, _mm256_load_ps(kv_mem + j)));
                        }
                    }
                    const __m256 v_beta = _mm256_set1_ps(beta);
                    for (int j = 0; j < hd; j += 8) {
                        __m256 dj = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_ptr + j), _mm256_load_ps(kv_mem + j)), v_beta);
                        _mm256_store_ps(delta + j, dj);
                    }
                    for (int i = 0; i < hd; ++i) {
                        float* Si = S + (size_t)i * hd;
                        const __m256 vk = _mm256_set1_ps(k_ptr[i]);
                        const __m256 vq = _mm256_set1_ps(q_ptr[i]);
                        for (int j = 0; j < hd; j += 8) {
                            __m256 sn = _mm256_fmadd_ps(vk, _mm256_load_ps(delta + j), _mm256_loadu_ps(Si + j));
                            _mm256_storeu_ps(Si + j, sn);
                            _mm256_store_ps(out_vec + j, _mm256_fmadd_ps(sn, vq, _mm256_load_ps(out_vec + j)));
                        }
                    }
                } else {
                    for (int i = 0; i < hd; ++i) {
                        float* Si = S + (size_t)i * hd;
                        float ki = k_ptr[i];
                        for (int j = 0; j < hd; ++j) {
                            float sd = Si[j] * decay;
                            Si[j] = sd;
                            kv_mem[j] += sd * ki;
                        }
                    }
                    for (int j = 0; j < hd; ++j) delta[j] = (v_ptr[j] - kv_mem[j]) * beta;
                    for (int i = 0; i < hd; ++i) {
                        float* Si = S + (size_t)i * hd;
                        float ki = k_ptr[i], qi = q_ptr[i];
                        for (int j = 0; j < hd; ++j) {
                            float sn = Si[j] + ki * delta[j];
                            Si[j] = sn;
                            out_vec[j] += sn * qi;
                        }
                    }
                }

                if (m == 0 && ssm_after_m0_out) {
                    std::memcpy(ssm_after_m0_out + (size_t)h * (size_t)(hd * hd), S, (size_t)(hd * hd) * sizeof(float));
                } else if (m == 1 && ssm_after_m1_out) {
                    std::memcpy(ssm_after_m1_out + (size_t)h * (size_t)(hd * hd), S, (size_t)(hd * hd) * sizeof(float));
                }

                float ss = moecher_cpu::dot_f32_avx2(out_vec, out_vec, hd);
                float rstd = 1.0f / std::sqrt(ss / (float)hd + eps);
                float* g_dst = gated + (size_t)m * v_dim + h * hd;
                const float* z_src = z_buf + (size_t)m * v_dim + h * hd;
                for (int j = 0; j < hd; ++j) {
                    float normed = out_vec[j] * rstd * ssm_norm_f32[j];
                    float zv = z_src[j];
                    g_dst[j] = d.gdn_sigmoid_gate
                        ? (normed / (1.0f + std::exp(-zv)))
                        : (normed * (zv / (1.0f + std::exp(-zv))));
                }
            }
        }
    });

    const bool need_q8 = (out_type != 0 && out_type != 1 && out_type != 30) && (q8_scratch != nullptr) && ((v_dim % 32) == 0);
    if (need_q8) qf4_quantize_q8_1_cuda(gated, q8_scratch, M * v_dim, stream);
    qf4_project_batchM_cuda(out_type, w_out, gated, need_q8 ? q8_scratch : nullptr, y_out, M, d.hidden_size, v_dim, stream);
}

static inline void qf4_mrope_neox_inplace_cpu(float* vec, int n_rot, int pos_t, int pos_h, int pos_w, int sec_h, int sec_w, float theta) {
    const int half_rot = n_rot >> 1;
    for (int d_idx = 0; d_idx < half_rot; ++d_idx) {
        int rem = d_idx % 3;
        int pos = pos_t;
        if (rem == 1 && d_idx < sec_h * 3)      pos = pos_h;
        else if (rem == 2 && d_idx < sec_w * 3) pos = pos_w;
        float freq = (float)pos * std::pow(theta, -2.0f * (float)d_idx / (float)n_rot);
        float s = std::sin(freq);
        float c = std::cos(freq);
        float v0 = vec[d_idx];
        float v1 = vec[d_idx + half_rot];
        vec[d_idx]            = v0 * c - v1 * s;
        vec[d_idx + half_rot] = v0 * s + v1 * c;
    }
}

void qf4_qsa_forward_batchM_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32, const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_q_bf16, const uint16_t* w_idx_k_bf16,
    const float* idx_q_norm_f32, const float* idx_k_norm_f32,
    uint16_t* k_cache, uint16_t* v_cache,
    float* idx_pooled, float* idx_tail,
    int pos_start, const int32_t* d_mrope_pos,
    int M, int max_seq_len, float* y_out, float* scratch,
    int32_t* d_sel_indices, void* q8_scratch, float eps, cudaStream_t stream,
    float* idx_tail_after_m0_out, float* idx_tail_after_m1_out)
{
    if (M <= 0) return;
    (void)max_seq_len; (void)d_sel_indices;

    const int q_dim     = d.qsa_q_dim();
    const int kv_dim    = d.qsa_kv_dim();
    const int qgate_dim = 2 * q_dim;
    const int idx_q_dim = d.idx_q_heads * d.idx_head_dim;

    float* q_gate     = scratch;
    float* q_rot      = q_gate     + (size_t)M * qgate_dim;
    float* gate_buf   = q_rot      + (size_t)M * q_dim;
    float* k_in       = gate_buf   + (size_t)M * q_dim;
    float* v_in       = k_in       + (size_t)M * kv_dim;
    float* attn_gated = v_in       + (size_t)M * kv_dim;
    float* idx_k_raw  = attn_gated + (size_t)M * q_dim;
    float* idx_q_buf  = idx_k_raw  + (size_t)M * d.idx_head_dim;

    const int group_budget = (d.idx_block_size > 0) ? (d.idx_topk / d.idx_block_size) : 0;
    const bool any_sparse  = (group_budget > 0) && (((pos_start + M) / d.idx_block_size) > group_budget);

    qf4_project_batchM_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, M, qgate_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(k_type, w_k, x_f32, x_q8_1, k_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_project_batchM_cuda(v_type, w_v, x_f32, x_q8_1, v_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_bf16_gemm_cpu(w_idx_k_bf16, x_f32, idx_k_raw, M, d.idx_head_dim, d.hidden_size);
    if (any_sparse) {
        qf4_bf16_gemm_cpu(w_idx_q_bf16, x_f32, idx_q_buf, M, idx_q_dim, d.hidden_size);
    }

    // 1. Q/K/IdxQ RMSNorm + 3D Interleaved M-RoPE + BF16 KV Cache Write
    moecher_cpu::cpu_parallel_for_chunks(M, 1, [&](int m0, int m1) {
        std::vector<float> k_tmp((size_t)d.qsa_head_dim);
        for (int m = m0; m < m1; ++m) {
            int pos = pos_start + m;
            int pt = pos, ph = pos, pw = pos;
            if (d_mrope_pos) {
                pt = d_mrope_pos[m * 3 + 0];
                ph = d_mrope_pos[m * 3 + 1];
                pw = d_mrope_pos[m * 3 + 2];
            }
            for (int h = 0; h < d.qsa_q_heads; ++h) {
                size_t h_idx = (size_t)m * d.qsa_q_heads + h;
                const float* src = q_gate + h_idx * (size_t)(2 * d.qsa_head_dim);
                float* qh = q_rot    + h_idx * (size_t)d.qsa_head_dim;
                float* gh = gate_buf + h_idx * (size_t)d.qsa_head_dim;
                std::memcpy(gh, src + d.qsa_head_dim, (size_t)d.qsa_head_dim * sizeof(float));
                float ss = moecher_cpu::dot_f32_avx2(src, src, d.qsa_head_dim);
                float rstd = 1.0f / std::sqrt(ss / (float)d.qsa_head_dim + eps);
                for (int j = 0; j < d.qsa_head_dim; ++j) qh[j] = src[j] * rstd * q_norm_f32[j];
                qf4_mrope_neox_inplace_cpu(qh, d.rope_dim, pt, ph, pw, d.mrope_sec_h, d.mrope_sec_w, d.rope_theta);
            }
            for (int kh_id = 0; kh_id < d.qsa_kv_heads; ++kh_id) {
                size_t in_off = ((size_t)m * d.qsa_kv_heads + kh_id) * (size_t)d.qsa_head_dim;
                uint16_t* kh = k_cache + (size_t)pos * kv_dim + (size_t)kh_id * d.qsa_head_dim;
                uint16_t* vh = v_cache + (size_t)pos * kv_dim + (size_t)kh_id * d.qsa_head_dim;
                moecher_cpu::f32_to_bf16_vec(v_in + in_off, vh, d.qsa_head_dim);
                const float* ks = k_in + in_off;
                float ss = moecher_cpu::dot_f32_avx2(ks, ks, d.qsa_head_dim);
                float rstd = 1.0f / std::sqrt(ss / (float)d.qsa_head_dim + eps);
                for (int j = 0; j < d.qsa_head_dim; ++j) k_tmp[j] = ks[j] * rstd * k_norm_f32[j];
                qf4_mrope_neox_inplace_cpu(k_tmp.data(), d.rope_dim, pt, ph, pw, d.mrope_sec_h, d.mrope_sec_w, d.rope_theta);
                moecher_cpu::f32_to_bf16_vec(k_tmp.data(), kh, d.qsa_head_dim);
            }
            if (any_sparse) {
                for (int ih = 0; ih < d.idx_q_heads; ++ih) {
                    float* iqh = idx_q_buf + ((size_t)m * d.idx_q_heads + ih) * (size_t)d.idx_head_dim;
                    float ss = moecher_cpu::dot_f32_avx2(iqh, iqh, d.idx_head_dim);
                    float rstd = 1.0f / std::sqrt(ss / (float)d.idx_head_dim + eps);
                    for (int j = 0; j < d.idx_head_dim; ++j) iqh[j] = iqh[j] * rstd * idx_q_norm_f32[j];
                    qf4_mrope_neox_inplace_cpu(iqh, d.rope_dim, pt, ph, pw, d.mrope_sec_h, d.mrope_sec_w, d.rope_theta);
                }
            }
        }
    });

    // 2. Sequential 4x Compressed Indexer Key Pool & Tail Update (+ m=0 / m=1 snapshots)
    if (d.idx_block_size > 0 && idx_tail && idx_pooled) {
        const int tail_stride = d.idx_head_dim + 3;
        std::vector<float> pvec((size_t)d.idx_head_dim);
        for (int m = 0; m < M; ++m) {
            int pos  = pos_start + m;
            int slot = pos % d.idx_block_size;
            int pt = pos, ph = pos, pw = pos;
            if (d_mrope_pos) {
                pt = d_mrope_pos[m * 3 + 0];
                ph = d_mrope_pos[m * 3 + 1];
                pw = d_mrope_pos[m * 3 + 2];
            }
            std::memcpy(idx_tail + (size_t)slot * tail_stride, idx_k_raw + (size_t)m * d.idx_head_dim, (size_t)d.idx_head_dim * sizeof(float));
            idx_tail[slot * tail_stride + d.idx_head_dim + 0] = (float)pt;
            idx_tail[slot * tail_stride + d.idx_head_dim + 1] = (float)ph;
            idx_tail[slot * tail_stride + d.idx_head_dim + 2] = (float)pw;

            if (m == 0 && idx_tail_after_m0_out) {
                std::memcpy(idx_tail_after_m0_out, idx_tail, (size_t)(d.idx_block_size * tail_stride) * sizeof(float));
            } else if (m == 1 && idx_tail_after_m1_out) {
                std::memcpy(idx_tail_after_m1_out, idx_tail, (size_t)(d.idx_block_size * tail_stride) * sizeof(float));
            }

            if (slot == d.idx_block_size - 1) {
                int b = pos / d.idx_block_size;
                const float inv_bs = 1.0f / (float)d.idx_block_size;
                float ss = 0.0f;
                for (int j = 0; j < d.idx_head_dim; ++j) {
                    float sum = 0.0f;
                    for (int s = 0; s < d.idx_block_size; ++s) sum += idx_tail[s * tail_stride + j];
                    pvec[j] = sum * inv_bs;
                    ss += pvec[j] * pvec[j];
                }
                float rstd = 1.0f / std::sqrt(ss / (float)d.idx_head_dim + eps);
                for (int j = 0; j < d.idx_head_dim; ++j) pvec[j] *= rstd * idx_k_norm_f32[j];
                int gpt = (int)idx_tail[0 * tail_stride + d.idx_head_dim + 0];
                int gph = (int)idx_tail[0 * tail_stride + d.idx_head_dim + 1];
                int gpw = (int)idx_tail[0 * tail_stride + d.idx_head_dim + 2];
                qf4_mrope_neox_inplace_cpu(pvec.data(), d.rope_dim, gpt, gph, gpw, d.mrope_sec_h, d.mrope_sec_w, d.rope_theta);
                std::memcpy(idx_pooled + (size_t)b * d.idx_head_dim, pvec.data(), (size_t)d.idx_head_dim * sizeof(float));
            }
        }
    }

    // 3. Sparse Block Top-K Selection (when context > idx_topk)
    const int max_sel_stride = d.idx_topk + std::max(1, d.idx_block_size);
    std::vector<int32_t> sel_indices;
    std::vector<int32_t> sel_counts((size_t)M, 0);
    if (any_sparse) {
        sel_indices.resize((size_t)M * (size_t)max_sel_stride, 0);
        const float idx_scale = 1.0f / std::sqrt((float)d.idx_head_dim);
        moecher_cpu::cpu_parallel_for_chunks(M, 1, [&](int m0, int m1) {
            std::vector<std::pair<float, int>> scored;
            for (int m = m0; m < m1; ++m) {
                int n_kv = pos_start + m + 1;
                int full_blocks = n_kv / d.idx_block_size;
                if (full_blocks <= group_budget) {
                    sel_counts[m] = 0;
                    continue;
                }
                int tail_start = full_blocks * d.idx_block_size;
                int tail_valid = n_kv - tail_start;
                int32_t* dst = sel_indices.data() + (size_t)m * max_sel_stride;
                int w = 0;
                for (int t = 0; t < tail_valid; ++t) dst[w++] = tail_start + t;

                const float* qm = idx_q_buf + (size_t)m * idx_q_dim;
                scored.resize((size_t)full_blocks);
                for (int b = 0; b < full_blocks; ++b) {
                    const float* kb = idx_pooled + (size_t)b * d.idx_head_dim;
                    float tot = 0.0f;
                    for (int h = 0; h < d.idx_q_heads; ++h) {
                        float dot = moecher_cpu::dot_f32_avx2(kb, qm + (size_t)h * d.idx_head_dim, d.idx_head_dim);
                        if (dot > 0.0f) tot += dot;
                    }
                    scored[b] = {-(tot * idx_scale), b};
                }
                std::nth_element(scored.begin(), scored.begin() + group_budget, scored.end());
                for (int i = 0; i < group_budget; ++i) {
                    int b = scored[i].second;
                    for (int t = 0; t < d.idx_block_size; ++t) dst[w++] = b * d.idx_block_size + t;
                }
                sel_counts[m] = w;
            }
        });
    }

    // 4. Online-Softmax FlashAttention + Sigmoid Gate across all (M * n_q_heads) in parallel!
    const int kv_group = d.qsa_q_heads / d.qsa_kv_heads;
    const float attn_scale = 1.0f / std::sqrt((float)d.qsa_head_dim);
    moecher_cpu::cpu_parallel_for_chunks(M * d.qsa_q_heads, 1, [&](int item0, int item1) {
        alignas(32) float q_scaled[512];
        alignas(32) float acc[512];
        for (int item = item0; item < item1; ++item) {
            int m  = item / d.qsa_q_heads;
            int qh = item % d.qsa_q_heads;
            int kv_h = qh / kv_group;
            const int hd = d.qsa_head_dim;

            const float* q_vec = q_rot + (size_t)item * hd;
            for (int j = 0; j < hd; ++j) {
                q_scaled[j] = q_vec[j] * attn_scale;
                acc[j] = 0.0f;
            }

            const bool is_sp = any_sparse && (sel_counts[m] > 0);
            const int n_attend = is_sp ? sel_counts[m] : (pos_start + m + 1);
            const int32_t* sel_m = is_sp ? (sel_indices.data() + (size_t)m * max_sel_stride) : nullptr;

            float m_max = -1e30f;
            float l_sum = 0.0f;
            for (int s = 0; s < n_attend; ++s) {
                int kv_pos = is_sp ? sel_m[s] : s;
                size_t kv_off = ((size_t)kv_pos * d.qsa_kv_heads + kv_h) * (size_t)hd;
                const uint16_t* kh = k_cache + kv_off;
                const uint16_t* vh = v_cache + kv_off;
                float score = moecher_cpu::dot_bf16_f32_avx2(kh, q_scaled, hd);

                if (score > m_max) {
                    float alpha = std::exp(m_max - score);
                    m_max = score;
                    l_sum = l_sum * alpha + 1.0f;
                    int j = 0;
                    const __m256 va = _mm256_set1_ps(alpha);
                    for (; j + 8 <= hd; j += 8) {
                        __m256 vj = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(vh + j))), 16));
                        _mm256_store_ps(acc + j, _mm256_fmadd_ps(_mm256_load_ps(acc + j), va, vj));
                    }
                    for (; j < hd; ++j) acc[j] = acc[j] * alpha + moecher_cpu::u16_bf16_to_f32(vh[j]);
                } else if (score > m_max - 25.0f) {
                    float pr = std::exp(score - m_max);
                    l_sum += pr;
                    int j = 0;
                    const __m256 vp = _mm256_set1_ps(pr);
                    for (; j + 8 <= hd; j += 8) {
                        __m256 vj = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(vh + j))), 16));
                        _mm256_store_ps(acc + j, _mm256_fmadd_ps(vp, vj, _mm256_load_ps(acc + j)));
                    }
                    for (; j < hd; ++j) acc[j] += pr * moecher_cpu::u16_bf16_to_f32(vh[j]);
                }
            }

            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const float* g_vec = gate_buf + (size_t)item * hd;
            float* out_vec     = attn_gated + (size_t)item * hd;
            for (int j = 0; j < hd; ++j) {
                out_vec[j] = (acc[j] * inv_l) / (1.0f + std::exp(-g_vec[j]));
            }
        }
    });

    const bool need_q8 = (out_type != 0 && out_type != 1 && out_type != 30) && (q8_scratch != nullptr) && ((q_dim % 32) == 0);
    if (need_q8) qf4_quantize_q8_1_cuda(attn_gated, q8_scratch, M * q_dim, stream);
    qf4_project_batchM_cuda(out_type, w_out, attn_gated, need_q8 ? q8_scratch : nullptr, y_out, M, d.hidden_size, q_dim, stream);
}

void qf4_router_topk_batchM_cuda(
    const Qf4Dims& d,
    const void* w_gate, int32_t gate_type,
    const void* w_shexp_gate, int32_t shexp_gate_type,
    const float* x_f32, float* scratch_logits,
    int32_t* d_top_idx, float* d_top_w, float* d_shexp_gate_out,
    int M, cudaStream_t stream, uint32_t* d_expert_counts_accum)
{
    if (M <= 0) return;
    float* r_logits = scratch_logits;
    float* sh_logit = r_logits + (size_t)M * d.n_experts;

    qf4_project_batchM_cuda(gate_type, w_gate, x_f32, nullptr, r_logits, M, d.n_experts, d.hidden_size, stream);
    if (w_shexp_gate && d_shexp_gate_out) {
        qf4_project_batchM_cuda(shexp_gate_type, w_shexp_gate, x_f32, nullptr, sh_logit, M, 1, d.hidden_size, stream);
    }

    for (int m = 0; m < M; ++m) {
        const float* lg = r_logits + (size_t)m * d.n_experts;
        float max_v = lg[0];
        for (int e = 1; e < d.n_experts; ++e) max_v = std::max(max_v, lg[e]);

        std::vector<float> probs((size_t)d.n_experts);
        float sum = 0.0f;
        for (int e = 0; e < d.n_experts; ++e) {
            probs[e] = std::exp(lg[e] - max_v);
            sum += probs[e];
        }
        float inv_sum = 1.0f / std::max(sum, 1e-20f);
        for (int e = 0; e < d.n_experts; ++e) probs[e] *= inv_sum;

        if (w_shexp_gate && d_shexp_gate_out) {
            d_shexp_gate_out[m] = 1.0f / (1.0f + std::exp(-sh_logit[m]));
        }

        int32_t* out_i = d_top_idx + (size_t)m * d.top_k;
        float*   out_w = d_top_w   + (size_t)m * d.top_k;
        float w_sum = 0.0f;
        for (int k = 0; k < d.top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < d.n_experts; ++e) {
                if (probs[e] > best_p) { best_p = probs[e]; best_e = e; }
            }
            out_i[k] = best_e;
            out_w[k] = best_p;
            w_sum += best_p;
            probs[best_e] = -1.0f;
            if (d_expert_counts_accum && best_e >= 0 && best_e < d.n_experts) {
                d_expert_counts_accum[best_e]++;
            }
        }
        if (d.norm_topk_prob && w_sum > 0.0f) {
            float inv_w = 1.0f / w_sum;
            for (int k = 0; k < d.top_k; ++k) out_w[k] *= inv_w;
        }
    }
}

// Helper to evaluate one expert's Gate + Up + SwiGLU + Down for a single token
static inline void qf4_eval_single_expert_cpu(
    const uint8_t* w_gate, int32_t gate_type,
    const uint8_t* w_up,   int32_t up_type,
    const uint8_t* w_down, int32_t down_type,
    const float* x_f32, const moecher::cpu_moe::block_q8_1* x_q8,
    int hidden_size, int inter_size,
    float* down_out, float* f32_interm_opt, float weight_scale = 1.0f, bool accum = false)
{
    const size_t grb = qf4_ggml_row_bytes(gate_type, hidden_size);
    const size_t urb = qf4_ggml_row_bytes(up_type,   hidden_size);
    const size_t drb = qf4_ggml_row_bytes(down_type, inter_size);
    const int inter_blks = inter_size / 32;

    std::vector<float> act((size_t)inter_size);
    for (int r = 0; r < inter_size; ++r) {
        float g = moecher_cpu::cpu_mmvq_row_dot_any(gate_type, w_gate + (size_t)r * grb, x_q8, x_f32, hidden_size);
        float u = moecher_cpu::cpu_mmvq_row_dot_any(up_type,   w_up   + (size_t)r * urb, x_q8, x_f32, hidden_size);
        act[r] = (g / (1.0f + std::exp(-g))) * u;
    }
    if (f32_interm_opt) {
        std::memcpy(f32_interm_opt, act.data(), (size_t)inter_size * sizeof(float));
    }

    std::vector<moecher::cpu_moe::block_q8_1> act_q8;
    const moecher::cpu_moe::block_q8_1* aq8_ptr = nullptr;
    if (down_type != 0 && down_type != 30 && (inter_size % 32) == 0) {
        act_q8.resize((size_t)inter_blks);
        moecher_cpu::quantize_f32_to_q8_1_row(act.data(), act_q8.data(), inter_size);
        aq8_ptr = act_q8.data();
    }

    for (int r = 0; r < hidden_size; ++r) {
        float v = moecher_cpu::cpu_mmvq_row_dot_any(down_type, w_down + (size_t)r * drb, aq8_ptr, act.data(), inter_size) * weight_scale;
        if (accum) down_out[r] += v;
        else       down_out[r]  = v;
    }
}

void qf4_moe_shexp_and_l1_decode_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint8_t* base_vram_exp, const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    const int32_t* d_top_idx, float* d_down_all, void* q8_interm_all,
    cudaStream_t, bool force_f32_interm)
{
    std::vector<moecher::cpu_moe::block_q8_1> local_xq8;
    const auto* x_q8 = static_cast<const moecher::cpu_moe::block_q8_1*>(x_q8_1);
    if (!x_q8 && x_f32 && (d.hidden_size % 32) == 0) {
        local_xq8.resize((size_t)(d.hidden_size / 32));
        moecher_cpu::quantize_f32_to_q8_1_row(x_f32, local_xq8.data(), d.hidden_size);
        x_q8 = local_xq8.data();
    }

    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_blocks = (max_inter + 31) / 32;
    const int interm_stride = interm_blocks * 32;
    float* f32_interm_base = (force_f32_interm && q8_interm_all)
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * 36)
        : nullptr;

    const int total_slots = d.top_k + 1;
    // Two-stage fine-grained parallelization across all (top_k + 1) experts * 32-row blocks so ALL cores stay 100% active at M=1!
    std::vector<moecher::cpu_moe::block_q8_1> slot_q8((size_t)total_slots * (size_t)interm_blocks);
    std::vector<float> slot_f32((size_t)total_slots * (size_t)interm_stride, 0.0f);
    std::vector<const uint8_t*> slot_gate((size_t)total_slots, nullptr);
    std::vector<const uint8_t*> slot_up((size_t)total_slots, nullptr);
    std::vector<const uint8_t*> slot_down((size_t)total_slots, nullptr);

    for (int k = 0; k < d.top_k; ++k) {
        int eid = d_top_idx ? d_top_idx[k] : -1;
        const uint8_t* ep = nullptr;
        if (eid >= 0 && eid < d.n_experts) {
            if (base_vram_exp)         ep = base_vram_exp + (size_t)eid * expert_blob_bytes;
            else if (d_vram_exp_table) ep = d_vram_exp_table[eid];
        }
        if (ep) {
            slot_gate[k] = ep;
            slot_up[k]   = ep + gate_exp_bytes;
            slot_down[k] = ep + gate_exp_bytes + up_exp_bytes;
        }
    }
    slot_gate[d.top_k] = (const uint8_t*)w_gate_shexp;
    slot_up[d.top_k]   = (const uint8_t*)w_up_shexp;
    slot_down[d.top_k] = (const uint8_t*)w_down_shexp;

    const size_t ge_rb = qf4_ggml_row_bytes(gate_exp_type,   d.hidden_size);
    const size_t ue_rb = qf4_ggml_row_bytes(up_exp_type,     d.hidden_size);
    const size_t de_rb = qf4_ggml_row_bytes(down_exp_type,   d.moe_inter);
    const size_t gs_rb = qf4_ggml_row_bytes(gate_shexp_type, d.hidden_size);
    const size_t us_rb = qf4_ggml_row_bytes(up_shexp_type,   d.hidden_size);
    const size_t ds_rb = qf4_ggml_row_bytes(down_shexp_type, d.shared_inter);

    // Stage 1: Gate + Up + SwiGLU + Q8_1 across (total_slots * interm_blocks) blocks
    moecher_cpu::cpu_parallel_for_chunks(total_slots * interm_blocks, 2, [&](int u0, int u1) {
        alignas(32) float g32[32], u32[32];
        for (int unit = u0; unit < u1; ++unit) {
            int s  = unit / interm_blocks;
            int bx = unit % interm_blocks;
            if (!slot_gate[s]) continue;
            const bool is_sh = (s == d.top_k);
            const int inter = is_sh ? d.shared_inter : d.moe_inter;
            if (bx * 32 >= inter) continue;

            const int32_t gt = is_sh ? gate_shexp_type : gate_exp_type;
            const int32_t ut = is_sh ? up_shexp_type   : up_exp_type;
            const size_t grb = is_sh ? gs_rb : ge_rb;
            const size_t urb = is_sh ? us_rb : ue_rb;
            const int n_elem = std::min(32, inter - bx * 32);

            for (int j = 0; j < n_elem; ++j) {
                int r = bx * 32 + j;
                g32[j] = moecher_cpu::cpu_mmvq_row_dot_any(gt, slot_gate[s] + (size_t)r * grb, x_q8, x_f32, d.hidden_size);
                u32[j] = moecher_cpu::cpu_mmvq_row_dot_any(ut, slot_up[s]   + (size_t)r * urb, x_q8, x_f32, d.hidden_size);
            }
            for (int j = n_elem; j < 32; ++j) { g32[j] = 0.0f; u32[j] = 0.0f; }

            float* sf = slot_f32.data() + (size_t)s * interm_stride + bx * 32;
            for (int j = 0; j < n_elem; ++j) {
                sf[j] = (g32[j] / (1.0f + std::exp(-g32[j]))) * u32[j];
            }
            if (f32_interm_base) {
                std::memcpy(f32_interm_base + (size_t)s * interm_stride + bx * 32, sf, (size_t)n_elem * sizeof(float));
            }
            if (n_elem == 32) {
                moecher::cpu_moe::cpu_swiglu_and_q8_1_block32(g32, u32, &slot_q8[(size_t)s * interm_blocks + bx]);
            }
        }
    });

    // Stage 2: Down projections across (total_slots * hidden_size) rows in 32-row chunks
    const int h_chunks = (d.hidden_size + 31) / 32;
    moecher_cpu::cpu_parallel_for_chunks(total_slots * h_chunks, 2, [&](int u0, int u1) {
        for (int unit = u0; unit < u1; ++unit) {
            int s  = unit / h_chunks;
            int hc = unit % h_chunks;
            int r0 = hc * 32;
            int r1 = std::min(d.hidden_size, r0 + 32);
            float* dst = d_down_all + (size_t)s * d.hidden_size;
            if (!slot_down[s]) {
                std::memset(dst + r0, 0, (size_t)(r1 - r0) * sizeof(float));
                continue;
            }
            const bool is_sh = (s == d.top_k);
            const int inter = is_sh ? d.shared_inter : d.moe_inter;
            const int32_t dt = is_sh ? down_shexp_type : down_exp_type;
            const size_t drb = is_sh ? ds_rb : de_rb;
            const auto* aq8 = ((inter % 32) == 0) ? (&slot_q8[(size_t)s * interm_blocks]) : nullptr;
            const float* af = slot_f32.data() + (size_t)s * interm_stride;
            for (int r = r0; r < r1; ++r) {
                dst[r] = moecher_cpu::cpu_mmvq_row_dot_any(dt, slot_down[s] + (size_t)r * drb, aq8, af, inter);
            }
        }
    });
}

void qf4_moe_misses_decode_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const Qf4ActiveExpertPtrs* d_miss_ptrs, int n_gpu_misses,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    float* d_down_all, void* q8_interm_all, cudaStream_t, bool force_f32_interm)
{
    if (n_gpu_misses <= 0 || !d_miss_ptrs) return;
    std::vector<moecher::cpu_moe::block_q8_1> local_xq8;
    const auto* x_q8 = static_cast<const moecher::cpu_moe::block_q8_1*>(x_q8_1);
    if (!x_q8 && x_f32 && (d.hidden_size % 32) == 0) {
        local_xq8.resize((size_t)(d.hidden_size / 32));
        moecher_cpu::quantize_f32_to_q8_1_row(x_f32, local_xq8.data(), d.hidden_size);
        x_q8 = local_xq8.data();
    }

    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_blocks = (max_inter + 31) / 32;
    const int interm_stride = interm_blocks * 32;
    float* f32_interm_base = (force_f32_interm && q8_interm_all)
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * 36)
        : nullptr;

    const int nm = std::min(n_gpu_misses, 16);
    moecher_cpu::cpu_parallel_for_chunks(nm, 1, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            int slot = d_miss_ptrs->slot[i];
            if (slot < 0 || slot >= d.top_k || !d_miss_ptrs->gate[i] || !d_miss_ptrs->up[i] || !d_miss_ptrs->down[i]) continue;
            qf4_eval_single_expert_cpu(
                (const uint8_t*)d_miss_ptrs->gate[i], gate_exp_type,
                (const uint8_t*)d_miss_ptrs->up[i],   up_exp_type,
                (const uint8_t*)d_miss_ptrs->down[i], down_exp_type,
                x_f32, x_q8, d.hidden_size, d.moe_inter,
                d_down_all + (size_t)slot * d.hidden_size,
                f32_interm_base ? (f32_interm_base + (size_t)slot * interm_stride) : nullptr);
        }
    });
}

void qf4_moe_accum_hc_write_decode_cuda(
    const Qf4Dims& d, float* R, const float* d_down_all,
    const float* d_top_w, const float* d_shexp_gate, const float* d_hc_gates,
    const float* d_cpu_moe_out, cudaStream_t)
{
    const float sh_g = d_shexp_gate ? d_shexp_gate[0] : 0.0f;
    for (int c = 0; c < d.hidden_size; ++c) {
        float sum = sh_g * d_down_all[(size_t)d.top_k * d.hidden_size + c];
        for (int k = 0; k < d.top_k; ++k) {
            sum += d_top_w[k] * d_down_all[(size_t)k * d.hidden_size + c];
        }
        if (d_cpu_moe_out) sum += d_cpu_moe_out[c];
        for (int s = 0; s < d.hc_count; ++s) {
            R[s * d.hidden_size + c] += d_hc_gates[s] * sum;
        }
    }
}

void qf4_moe_shexp_prefill_batchM_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate, int M,
    float* sub_out, float* scratch, void* q8_interm_scratch, cudaStream_t stream)
{
    if (M <= 0) return;
    float* sh_g   = scratch;
    float* sh_u   = sh_g + (size_t)M * d.shared_inter;
    float* sh_act = sh_u + (size_t)M * d.shared_inter;
    qf4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_f32, x_q8_1, sh_g, M, d.shared_inter, d.hidden_size, stream);
    qf4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_f32, x_q8_1, sh_u, M, d.shared_inter, d.hidden_size, stream);

    const int n_sh = M * d.shared_inter;
    for (int i = 0; i < n_sh; ++i) {
        float g = sh_g[i];
        sh_act[i] = (g / (1.0f + std::exp(-g))) * sh_u[i];
    }

    const bool need_q8 = (down_shexp_type != 0 && down_shexp_type != 1 && down_shexp_type != 30) &&
                         (q8_interm_scratch != nullptr) && ((d.shared_inter % 32) == 0);
    if (need_q8) qf4_quantize_q8_1_cuda(sh_act, q8_interm_scratch, n_sh, stream);
    qf4_project_batchM_cuda(down_shexp_type, w_down_shexp, sh_act, need_q8 ? q8_interm_scratch : nullptr, sub_out, M, d.hidden_size, d.shared_inter, stream);

    if (d_shexp_gate) {
        for (int m = 0; m < M; ++m) {
            float g = d_shexp_gate[m];
            float* row = sub_out + (size_t)m * d.hidden_size;
            for (int c = 0; c < d.hidden_size; ++c) row[c] *= g;
        }
    }
}

void qf4_moe_grouped_tiles_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const uint8_t* base_vram_exp, size_t expert_blob_bytes,
    const uint8_t* const* d_exp_blobs, const Qf4MoETileTask* d_tile_tasks, int n_tile_tasks,
    size_t gate_exp_bytes, size_t up_exp_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    float* sub_out, void* q8_interm_tiles, cudaStream_t,
    const int32_t* d_n_tiles_opt, bool small_tile_m)
{
    (void)q8_interm_tiles; (void)small_tile_m;
    const int nt = d_n_tiles_opt ? std::min(n_tile_tasks, std::max(0, d_n_tiles_opt[0])) : n_tile_tasks;
    if (nt <= 0 || !d_tile_tasks || !sub_out) return;

    int max_tok = 0;
    for (int t = 0; t < nt; ++t) {
        int c = std::clamp((int)d_tile_tasks[t].n_toks, 0, QF4_MOE_TILE_M);
        for (int i = 0; i < c; ++i) max_tok = std::max(max_tok, (int)d_tile_tasks[t].tok_idx[i] + 1);
    }
    if (max_tok <= 0) return;

    std::vector<moecher::cpu_moe::block_q8_1> local_xq8;
    const auto* x_q8 = static_cast<const moecher::cpu_moe::block_q8_1*>(x_q8_1);
    if (!x_q8 && x_f32 && (d.hidden_size % 32) == 0) {
        local_xq8.resize((size_t)max_tok * (size_t)(d.hidden_size / 32));
        for (int m = 0; m < max_tok; ++m) {
            moecher_cpu::quantize_f32_to_q8_1_row(x_f32 + (size_t)m * d.hidden_size, local_xq8.data() + (size_t)m * (d.hidden_size / 32), d.hidden_size);
        }
        x_q8 = local_xq8.data();
    }

    // Fast Path: use CpuMoEExpertPool::compute_experts_sync (lock-free 2-stage AVX2 / AVX-512 VNNI!)
    const bool pool_compat = (x_q8 != nullptr) && ((d.hidden_size % 32) == 0) && ((d.moe_inter % 32) == 0) &&
                             (d.moe_inter <= moecher::cpu_moe::CpuMoEExpertPool::MAX_INTER_DIM);
    if (pool_compat) {
        std::vector<moecher::cpu_moe::CpuExpertTaskDesc> pool_tasks;
        pool_tasks.reserve((size_t)nt * 2);
        for (int t = 0; t < nt; ++t) {
            const auto& src = d_tile_tasks[t];
            if (src.blob_idx < 0 || src.n_toks <= 0) continue;
            const uint8_t* ep = base_vram_exp ? (base_vram_exp + (size_t)src.blob_idx * expert_blob_bytes)
                                              : (d_exp_blobs ? d_exp_blobs[src.blob_idx] : nullptr);
            if (!ep) continue;
            const int c = std::clamp((int)src.n_toks, 1, QF4_MOE_TILE_M);
            // CpuExpertTaskDesc holds up to 8 tokens per task; split 9..16-token tiles into two 8-token tasks!
            for (int base = 0; base < c; base += 8) {
                int sub = std::min(8, c - base);
                moecher::cpu_moe::CpuExpertTaskDesc td{};
                td.gate_ptr = ep;
                td.up_ptr   = ep + gate_exp_bytes;
                td.down_ptr = ep + gate_exp_bytes + up_exp_bytes;
                td.n_toks   = sub;
                td.tok_idx  = src.tok_idx[base];
                td.weight   = src.tok_w[base];
                for (int j = 0; j < sub; ++j) {
                    td.multi_tok[j] = src.tok_idx[base + j];
                    td.multi_w[j]   = src.tok_w[base + j];
                }
                pool_tasks.push_back(td);
            }
        }

        const size_t ge_rb = qf4_ggml_row_bytes(gate_exp_type, d.hidden_size);
        const size_t ue_rb = qf4_ggml_row_bytes(up_exp_type,   d.hidden_size);
        const size_t de_rb = qf4_ggml_row_bytes(down_exp_type, d.moe_inter);
        std::vector<float> accum_tmp((size_t)max_tok * (size_t)d.hidden_size, 0.0f);

        const int max_batch_exp = moecher::cpu_moe::CpuMoEExpertPool::MAX_CPU_EXPERTS;
        for (size_t off = 0; off < pool_tasks.size(); off += (size_t)max_batch_exp) {
            int chunk_n = (int)std::min<size_t>((size_t)max_batch_exp, pool_tasks.size() - off);
            std::memset(accum_tmp.data(), 0, accum_tmp.size() * sizeof(float));
            moecher::cpu_moe::CpuMoEExpertPool::instance().compute_experts_sync(
                chunk_n, pool_tasks.data() + off,
                gate_exp_type, ge_rb,
                up_exp_type,   ue_rb,
                down_exp_type, de_rb,
                x_q8, accum_tmp.data(),
                d.hidden_size, d.moe_inter, max_tok);
            for (size_t i = 0; i < accum_tmp.size(); ++i) sub_out[i] += accum_tmp[i];
        }
        return;
    }

    // General fallback for arbitrary dimensions / FP types
    const int x_blks = d.hidden_size / 32;
    for (int t = 0; t < nt; ++t) {
        const auto& src = d_tile_tasks[t];
        if (src.blob_idx < 0 || src.n_toks <= 0) continue;
        const uint8_t* ep = base_vram_exp ? (base_vram_exp + (size_t)src.blob_idx * expert_blob_bytes)
                                          : (d_exp_blobs ? d_exp_blobs[src.blob_idx] : nullptr);
        if (!ep) continue;
        const int c = std::clamp((int)src.n_toks, 1, QF4_MOE_TILE_M);
        for (int j = 0; j < c; ++j) {
            int m = src.tok_idx[j];
            qf4_eval_single_expert_cpu(
                ep, gate_exp_type,
                ep + gate_exp_bytes, up_exp_type,
                ep + gate_exp_bytes + up_exp_bytes, down_exp_type,
                x_f32 ? (x_f32 + (size_t)m * d.hidden_size) : nullptr,
                x_q8  ? (x_q8  + (size_t)m * x_blks) : nullptr,
                d.hidden_size, d.moe_inter,
                sub_out + (size_t)m * d.hidden_size, nullptr, src.tok_w[j], /*accum=*/true);
        }
    }
}

void qf4_moe_prefill_batchM_cuda(
    const Qf4Dims& d, const float* x_f32, const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate,
    const uint8_t* const* d_exp_blobs, const Qf4PrefillTask* d_tasks, int n_tasks,
    size_t gate_exp_bytes, size_t up_exp_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    int M, float* sub_out, float* scratch, void* q8_interm_tasks, cudaStream_t stream)
{
    if (M <= 0) return;
    qf4_moe_shexp_prefill_batchM_cuda(
        d, x_f32, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
        d_shexp_gate, M, sub_out, scratch, q8_interm_tasks, stream);

    if (n_tasks <= 0 || !d_tasks || !d_exp_blobs) return;
    std::vector<Qf4MoETileTask> tiles;
    tiles.reserve((size_t)n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
        if (d_tasks[i].blob_idx < 0) continue;
        if (!tiles.empty() && tiles.back().blob_idx == d_tasks[i].blob_idx && tiles.back().n_toks < QF4_MOE_TILE_M) {
            auto& bk = tiles.back();
            bk.tok_idx[bk.n_toks] = d_tasks[i].tok_idx;
            bk.tok_w[bk.n_toks]   = d_tasks[i].weight;
            bk.n_toks++;
        } else {
            Qf4MoETileTask t{};
            t.blob_idx   = d_tasks[i].blob_idx;
            t.n_toks     = 1;
            t.tok_idx[0] = d_tasks[i].tok_idx;
            t.tok_w[0]   = d_tasks[i].weight;
            tiles.push_back(t);
        }
    }
    qf4_moe_grouped_tiles_cuda(
        d, x_f32, x_q8_1, nullptr, 0, d_exp_blobs, tiles.data(), (int)tiles.size(),
        gate_exp_bytes, up_exp_bytes, gate_exp_type, up_exp_type, down_exp_type,
        sub_out, q8_interm_tasks, stream, nullptr, false);
}

void qf4_moe_all_vram_smallM_cuda(
    const Qf4Dims& d, float* R, const float* x_f32, const void* x_q8_1, const float* d_hc_gates,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const float* d_shexp_gate,
    const uint8_t* base_vram_exp, const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    const int32_t* d_top_idx, const float* d_top_w, int M,
    Qf4MoETileTask* d_tile_tasks, int32_t* d_n_tiles,
    float* sub_out, float* scratch, void* q8_interm_tiles, cudaStream_t stream)
{
    if (M <= 0) return;
    qf4_moe_shexp_prefill_batchM_cuda(
        d, x_f32, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
        d_shexp_gate, M, sub_out, scratch, q8_interm_tiles, stream);

    // Group routed (m, k) picks by expert ID into Qf4MoETileTask tiles
    std::vector<Qf4MoETileTask> local_tiles;
    Qf4MoETileTask* tiles_out = d_tile_tasks;
    int nt = 0;
    const int total_picks = M * d.top_k;
    if (!tiles_out) {
        local_tiles.resize((size_t)total_picks);
        tiles_out = local_tiles.data();
    }
    for (int e = 0; e < d.n_experts; ++e) {
        Qf4MoETileTask cur{};
        cur.blob_idx = e;
        cur.n_toks   = 0;
        for (int p = 0; p < total_picks; ++p) {
            if (d_top_idx[p] == e) {
                cur.tok_idx[cur.n_toks] = p / d.top_k;
                cur.tok_w[cur.n_toks]   = d_top_w[p];
                cur.n_toks++;
                if (cur.n_toks == QF4_MOE_TILE_M) {
                    tiles_out[nt++] = cur;
                    cur.n_toks = 0;
                }
            }
        }
        if (cur.n_toks > 0) tiles_out[nt++] = cur;
    }
    if (d_n_tiles) d_n_tiles[0] = nt;

    qf4_moe_grouped_tiles_cuda(
        d, x_f32, x_q8_1, base_vram_exp, expert_blob_bytes, d_vram_exp_table,
        tiles_out, nt, gate_exp_bytes, up_exp_bytes,
        gate_exp_type, up_exp_type, down_exp_type,
        sub_out, q8_interm_tiles, stream, nullptr, true);

    qf4_hc_write_batchM_cuda(d, R, sub_out, d_hc_gates, M, stream, nullptr);
}

void qf4_mtp_eh_proj_cuda(
    const Qf4Dims& d, const float* R_trunk, const float* pre_fc_norm_emb_f32,
    int32_t embd_type, const void* d_staged_embd_row, int M,
    const float* pre_fc_norm_hid_f32,
    const void* w_fc_emb, int32_t fc_emb_type,
    const void* w_fc_hid, int32_t fc_hid_type,
    float* R_mtp_out, float* scratch, void* q8_scratch, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    const int hc_tot = d.hc_total();
    const size_t emb_rb = qf4_ggml_row_bytes(embd_type, d.hidden_size);

    float* e_norm = scratch;
    float* h_norm = e_norm + (size_t)M * d.hidden_size;
    float* e_proj = h_norm + (size_t)M * hc_tot;
    float* h_proj = e_proj + (size_t)M * d.hidden_size;

    for (int m = 0; m < M; ++m) {
        float* em = e_norm + (size_t)m * d.hidden_size;
        moecher_cpu::dequant_ggml_row_to_f32_cpu(embd_type, (const uint8_t*)d_staged_embd_row + (size_t)m * emb_rb, em, d.hidden_size);
        float ss = moecher_cpu::dot_f32_avx2(em, em, d.hidden_size);
        float rstd = 1.0f / std::sqrt(ss / (float)d.hidden_size + eps);
        for (int j = 0; j < d.hidden_size; ++j) em[j] *= rstd * pre_fc_norm_emb_f32[j];

        for (int s = 0; s < d.hc_count; ++s) {
            const float* rs = R_trunk + ((size_t)m * d.hc_count + s) * d.hidden_size;
            const float* ws = pre_fc_norm_hid_f32 + (size_t)s * d.hidden_size;
            float* hs       = h_norm  + ((size_t)m * d.hc_count + s) * d.hidden_size;
            float hss = moecher_cpu::dot_f32_avx2(rs, rs, d.hidden_size);
            float hrstd = 1.0f / std::sqrt(hss / (float)d.hidden_size + eps);
            for (int j = 0; j < d.hidden_size; ++j) hs[j] = rs[j] * hrstd * ws[j];
        }
    }

    (void)q8_scratch;
    qf4_project_batchM_cuda(fc_emb_type, w_fc_emb, e_norm, nullptr, e_proj, M, d.hidden_size, d.hidden_size, stream);
    qf4_project_batchM_cuda(fc_hid_type, w_fc_hid, h_norm, nullptr, h_proj, M * d.hc_count, d.hidden_size, d.hidden_size, stream);

    for (int m = 0; m < M; ++m) {
        const float* ep = e_proj + (size_t)m * d.hidden_size;
        for (int s = 0; s < d.hc_count; ++s) {
            const float* hp = h_proj    + ((size_t)m * d.hc_count + s) * d.hidden_size;
            float*       ro = R_mtp_out + ((size_t)m * d.hc_count + s) * d.hidden_size;
            for (int j = 0; j < d.hidden_size; ++j) ro[j] = ep[j] + hp[j];
        }
    }
}

void qf4_apply_presence_penalty_cuda(
    float* logits, const int32_t* d_unique_tokens, int n_unique, float presence_penalty, cudaStream_t)
{
    if (n_unique <= 0 || presence_penalty == 0.0f || !logits || !d_unique_tokens) return;
    for (int i = 0; i < n_unique; ++i) {
        int id = d_unique_tokens[i];
        if (id >= 0) logits[id] -= presence_penalty;
    }
}

void qf4_mask_logits_cuda(
    float* logits, int vocab_size, int id0, int id1, int id2, int id3, int id4, cudaStream_t)
{
    if (!logits || vocab_size <= 0) return;
    const int ids[5] = {id0, id1, id2, id3, id4};
    for (int id : ids) {
        if (id >= 0 && id < vocab_size) logits[id] = -1e30f;
    }
}

void qf4_masked_argmax_batchM_cuda(
    const float* logits_batch, int vocab_size, int M,
    int id0, int id1, int id2, int id3, int id4,
    float* d_scratch, int32_t* d_out_ids, cudaStream_t)
{
    (void)d_scratch;
    if (M <= 0 || vocab_size <= 0 || !logits_batch || !d_out_ids) return;
    moecher_cpu::cpu_parallel_for_chunks(M, 1, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* row = logits_batch + (size_t)m * vocab_size;
            int best_id = 0;
            float best_v = -1e38f;
            for (int i = 0; i < vocab_size; ++i) {
                if (i == id0 || i == id1 || i == id2 || i == id3 || i == id4) continue;
                float v = row[i];
                if (v > best_v) { best_v = v; best_id = i; }
            }
            d_out_ids[m] = best_id;
        }
    });
}

void qf4_accumulate_imatrix_cuda(
    const Qf4Dims& d, const float* x_f32, const float* swiglu_interm_f32,
    const int32_t* d_top_idx, float* d_gate_accum, float* d_down_accum,
    uint32_t* d_expert_counts, cudaStream_t)
{
    if (!d_top_idx) return;
    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_stride = ((max_inter + 31) / 32) * 32;
    for (int k = 0; k < d.top_k; ++k) {
        int eid = d_top_idx[k];
        if (eid < 0 || eid >= d.n_experts) continue;
        if (d_expert_counts) d_expert_counts[eid]++;
        if (d_gate_accum && x_f32) {
            float* ga = d_gate_accum + (size_t)eid * d.hidden_size;
            for (int j = 0; j < d.hidden_size; ++j) ga[j] += x_f32[j] * x_f32[j];
        }
        if (d_down_accum && swiglu_interm_f32) {
            const float* sw = swiglu_interm_f32 + (size_t)k * interm_stride;
            float* da = d_down_accum + (size_t)eid * d.moe_inter;
            for (int j = 0; j < d.moe_inter; ++j) da[j] += sw[j] * sw[j];
        }
    }
}

} // namespace qwen4
} // namespace moecher

