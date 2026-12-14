// cpu_qwen4_exp.inl — Pure-CPU AVX2/Multithreaded Suite for Qwen3.8-Flash-Next (`qwen4_*` / QWEN4_EXP),
// Sub-ms Recurrent Speculative Rollback, and DFlash2 5-Layer Block-Diffusion Speculative Drafter.
// Included directly by `src/cpu/cpu_backend.cpp`.

namespace moecher_cpu_q4e {

constexpr int Q4E_N_EMBD             = 2560;
constexpr int Q4E_N_STREAMS          = 4;
constexpr int Q4E_STREAM_TOTAL       = 10240;
constexpr int Q4E_HC_RANK            = 320;
constexpr int Q4E_PLE_HIST           = 9;
constexpr int Q4E_PLE_DIL            = 3;

constexpr int Q4E_GDN_N_K_HEAD       = 16;
constexpr int Q4E_GDN_N_V_HEAD       = 48;
constexpr int Q4E_GDN_HEAD_DIM       = 128;
constexpr int Q4E_GDN_QK_DIM         = 2048;
constexpr int Q4E_GDN_V_DIM          = 6144;
constexpr int Q4E_GDN_QKV_DIM        = 10240;

constexpr int Q4E_QSA_N_HEAD         = 24;
constexpr int Q4E_QSA_N_KV           = 2;
constexpr int Q4E_QSA_HEAD_DIM       = 256;
constexpr int Q4E_QSA_N_ROT          = 64;
constexpr float Q4E_QSA_THETA        = 10000000.0f;
constexpr int Q4E_QSA_IDX_HEADS      = 4;
constexpr int Q4E_QSA_IDX_DIM        = 128;
constexpr int Q4E_QSA_IDX_BLOCK      = 4;
constexpr int Q4E_QSA_MAX_SEL        = 2051;
constexpr int Q4E_QSA_SPARSE_THRESH  = 2304;

constexpr int Q4E_N_EXPERTS          = 256;
constexpr int Q4E_N_EXPERTS_ACTIVE   = 10;
constexpr int Q4E_MOE_FF_DIM         = 640;

constexpr int Q4E_DF2_HIDDEN         = 2560;
constexpr int Q4E_DF2_Q_HEADS        = 32;
constexpr int Q4E_DF2_KV_HEADS       = 8;
constexpr int Q4E_DF2_HEAD_DIM       = 128;
constexpr int Q4E_DF2_Q_DIM          = 4096;
constexpr int Q4E_DF2_KV_DIM         = 1024;
constexpr int Q4E_DF2_QKV_DIM        = 6144;
constexpr int Q4E_DF2_INTER          = 7680;
constexpr int Q4E_DF2_GROUPS         = 160;
constexpr float Q4E_DF2_THETA        = 10000.0f;

static inline bool q4e_is_fp_type(int32_t t) {
    return (t == QWEN4_GGML_TYPE_BF16 || t == QWEN4_GGML_TYPE_F16 || t == QWEN4_GGML_TYPE_F32);
}

static inline moecher::qwen4::Qf4Dims q4e_moe_dims() {
    moecher::qwen4::Qf4Dims d{};
    d.hidden_size  = Q4E_N_EMBD;
    d.hc_count     = Q4E_N_STREAMS;
    d.hc_lowrank   = Q4E_HC_RANK;
    d.moe_inter    = Q4E_MOE_FF_DIM;
    d.shared_inter = Q4E_MOE_FF_DIM;
    d.n_experts    = Q4E_N_EXPERTS;
    d.top_k        = Q4E_N_EXPERTS_ACTIVE;
    return d;
}

static inline void q4e_rope_neox_inplace(float* vec, int n_rot, int pos, float theta) {
    const int half_rot = n_rot >> 1;
    for (int d = 0; d < half_rot; ++d) {
        float freq = (float)pos * std::pow(theta, -2.0f * (float)d / (float)n_rot);
        float s = std::sin(freq);
        float c = std::cos(freq);
        float v0 = vec[d];
        float v1 = vec[d + half_rot];
        vec[d]            = v0 * c - v1 * s;
        vec[d + half_rot] = v0 * s + v1 * c;
    }
}

static inline float q4e_dequant_q4_0_elem(const uint8_t* row_blocks, int r) {
    const uint8_t* blk = row_blocks + (size_t)(r >> 5) * 18;
    const int sub = r & 31;
    const uint8_t bv = blk[2 + (sub & 15)];
    const int nib = (sub < 16) ? (int)(bv & 0x0Fu) : (int)(bv >> 4);
    const float d = moecher::cpu_moe::cpu_fp16_to_fp32(moecher_cpu::read_u16_unaligned(blk));
    return (float)(nib - 8) * d;
}

static void q4e_gr_read_sub_cpu(
    float* R_sub,
    const float* norm_w,
    const uint16_t* down_bf16,
    const uint16_t* up_bf16,
    float* x_sub,
    int sub_m,
    float* tmp_buf,
    float eps,
    cudaStream_t stream,
    const uint16_t* inject_bf16,
    void* q8_sub,
    const float* prev_sub,
    const float* prev_gates,
    float* gates_save,
    bool pre_normed,
    void* q8_peer_sub,
    bool hc_is_q8_0)
{
    if (sub_m <= 0) return;
    float* normed = tmp_buf;
    float* h      = normed + (size_t)sub_m * Q4E_STREAM_TOTAL;
    void* normed_q8 = hc_is_q8_0 ? (void*)(h + (size_t)sub_m * Q4E_HC_RANK) : nullptr;

    if (!pre_normed) {
        moecher_cpu::cpu_parallel_for_chunks(sub_m * Q4E_N_STREAMS, 4, [&](int idx0, int idx1) {
            for (int idx = idx0; idx < idx1; ++idx) {
                const int m = idx / Q4E_N_STREAMS;
                const int s = idx % Q4E_N_STREAMS;
                float* rs       = R_sub  + (size_t)idx * Q4E_N_EMBD;
                float* ns       = normed + (size_t)idx * Q4E_N_EMBD;
                const float* nw = norm_w + (size_t)s * Q4E_N_EMBD;

                if (prev_sub && prev_gates) {
                    const float pg = prev_gates[(size_t)m * Q4E_N_STREAMS + s];
                    const float* sm = prev_sub + (size_t)m * Q4E_N_EMBD;
                    for (int j = 0; j < Q4E_N_EMBD; ++j) rs[j] += pg * sm[j];
                }
                float ss = moecher_cpu::dot_f32_avx2(rs, rs, Q4E_N_EMBD);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_N_EMBD + eps);
                for (int j = 0; j < Q4E_N_EMBD; ++j) ns[j] = rs[j] * rstd * nw[j];
            }
        });
    }

    if (hc_is_q8_0) {
        moecher::qwen4::qf4_quantize_q8_1_cuda(normed, normed_q8, sub_m * Q4E_STREAM_TOTAL, stream);
        moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_Q8_0, down_bf16, normed, normed_q8, h, sub_m, Q4E_HC_RANK, Q4E_STREAM_TOTAL, stream);
    } else {
        moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, down_bf16, normed, nullptr, h, sub_m, Q4E_HC_RANK, Q4E_STREAM_TOTAL, stream);
    }

    for (int i = 0; i < sub_m * Q4E_HC_RANK; ++i) {
        float x = h[i] * 0.25f;
        h[i] = x / (1.0f + std::exp(-x));
    }

    if (inject_bf16 && gates_save) {
        moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, inject_bf16, normed, nullptr, gates_save, sub_m, Q4E_N_STREAMS, Q4E_STREAM_TOTAL, stream);
        for (int i = 0; i < sub_m * Q4E_N_STREAMS; ++i) {
            float x = gates_save[i] * 0.25f;
            gates_save[i] = 2.0f / (1.0f + std::exp(-x));
        }
    }

    std::vector<float> up_raw((size_t)sub_m * Q4E_STREAM_TOTAL);
    if (hc_is_q8_0) {
        std::vector<moecher::cpu_moe::block_q8_1> h_q8((size_t)sub_m * (Q4E_HC_RANK / 32));
        moecher::qwen4::qf4_quantize_q8_1_cuda(h, h_q8.data(), sub_m * Q4E_HC_RANK, stream);
        moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_Q8_0, up_bf16, h, h_q8.data(), up_raw.data(), sub_m, Q4E_STREAM_TOTAL, Q4E_HC_RANK, stream);
    } else {
        moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, up_bf16, h, nullptr, up_raw.data(), sub_m, Q4E_STREAM_TOTAL, Q4E_HC_RANK, stream);
    }

    auto* q8_dst      = static_cast<moecher::cpu_moe::block_q8_1*>(q8_sub);
    auto* q8_peer_dst = static_cast<moecher::cpu_moe::block_q8_1*>(q8_peer_sub);
    constexpr int X_BLKS = Q4E_N_EMBD / 32;

    moecher_cpu::cpu_parallel_for_chunks(sub_m, 2, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* um = up_raw.data() + (size_t)m * Q4E_STREAM_TOTAL;
            const float* nm = normed + (size_t)m * Q4E_STREAM_TOTAL;
            float*       xm = x_sub + (size_t)m * Q4E_N_EMBD;
            for (int c = 0; c < Q4E_N_EMBD; ++c) {
                float val = 0.0f;
                for (int s = 0; s < Q4E_N_STREAMS; ++s) {
                    float a = um[s * Q4E_N_EMBD + c];
                    val += (1.0f / (1.0f + std::exp(-a))) * nm[s * Q4E_N_EMBD + c];
                }
                xm[c] = 0.25f * val;
            }
            if (q8_dst) {
                moecher_cpu::quantize_f32_to_q8_1_row(xm, q8_dst + (size_t)m * X_BLKS, Q4E_N_EMBD);
                if (q8_peer_dst) {
                    std::memcpy(q8_peer_dst + (size_t)m * X_BLKS, q8_dst + (size_t)m * X_BLKS, X_BLKS * sizeof(moecher::cpu_moe::block_q8_1));
                }
            }
        }
    });
}

static void q4e_qsa_select_blocks_cpu(
    const float* idx_pooled,
    const float* q_idx_m,
    float* block_scores,
    int32_t* d_sel_indices,
    int n_kv)
{
    const int n_blocks = (n_kv + Q4E_QSA_IDX_BLOCK - 1) / Q4E_QSA_IDX_BLOCK;
    const int full_blocks = n_kv / Q4E_QSA_IDX_BLOCK;
    const float scale = 1.0f / std::sqrt((float)Q4E_QSA_IDX_DIM);

    for (int b = 0; b < full_blocks; ++b) {
        const float* kb = idx_pooled + (size_t)b * Q4E_QSA_IDX_DIM;
        float best = -1e30f;
        for (int ih = 0; ih < Q4E_QSA_IDX_HEADS; ++ih) {
            float sc = moecher_cpu::dot_f32_avx2(q_idx_m + (size_t)ih * Q4E_QSA_IDX_DIM, kb, Q4E_QSA_IDX_DIM) * scale;
            if (sc > best) best = sc;
        }
        block_scores[b] = best;
    }

    int n_written = 0;
    const int tail_start = full_blocks * Q4E_QSA_IDX_BLOCK;
    for (int pos = tail_start; pos < n_kv && n_written < Q4E_QSA_MAX_SEL; ++pos) {
        d_sel_indices[n_written++] = pos;
    }
    const int rem_slots = Q4E_QSA_MAX_SEL - n_written;
    const int need_blks = std::min(full_blocks, rem_slots / Q4E_QSA_IDX_BLOCK);
    if (need_blks <= 0) return;

    std::vector<int> ord((size_t)full_blocks);
    for (int b = 0; b < full_blocks; ++b) ord[b] = b;
    if (need_blks < full_blocks) {
        std::nth_element(ord.begin(), ord.begin() + need_blks, ord.end(), [&](int a, int b) {
            return (block_scores[a] != block_scores[b]) ? (block_scores[a] > block_scores[b]) : (a > b);
        });
        ord.resize((size_t)need_blks);
    }
    std::sort(ord.begin(), ord.end());
    for (int b : ord) {
        int base = b * Q4E_QSA_IDX_BLOCK;
        for (int t = 0; t < Q4E_QSA_IDX_BLOCK && n_written < Q4E_QSA_MAX_SEL; ++t) {
            d_sel_indices[n_written++] = base + t;
        }
    }
}

static void q4e_dflash2_rmsnorm_2560_cpu(
    const float* x_in,
    const float* w_norm,
    float* x_out,
    void* q8_out,
    int M,
    float eps)
{
    auto* q8_dst = static_cast<moecher::cpu_moe::block_q8_1*>(q8_out);
    constexpr int BLKS = Q4E_DF2_HIDDEN / 32;
    for (int m = 0; m < M; ++m) {
        const float* xr = x_in  + (size_t)m * Q4E_DF2_HIDDEN;
        float*       yr = x_out + (size_t)m * Q4E_DF2_HIDDEN;
        float ss = moecher_cpu::dot_f32_avx2(xr, xr, Q4E_DF2_HIDDEN);
        float rstd = 1.0f / std::sqrt(ss / (float)Q4E_DF2_HIDDEN + eps);
        for (int j = 0; j < Q4E_DF2_HIDDEN; ++j) yr[j] = xr[j] * rstd * w_norm[j];
        if (q8_dst) moecher_cpu::quantize_f32_to_q8_1_row(yr, q8_dst + (size_t)m * BLKS, Q4E_DF2_HIDDEN);
    }
}

static void q4e_dflash2_grouped_conv_cpu(
    const float* x_in,
    const float* conv_coef,
    const float* base_kernel,
    float* x_out,
    const float* post_ln_w,
    float* post_ln_out,
    void* q8_out,
    int side,
    float eps)
{
    auto* q8_dst = static_cast<moecher::cpu_moe::block_q8_1*>(q8_out);
    constexpr int B = QWEN4_DFLASH2_BLOCK;
    constexpr int BLKS = Q4E_DF2_HIDDEN / 32;
    const float* bk0 = base_kernel + (size_t)(side * 2 + 0) * Q4E_DF2_HIDDEN;
    const float* bk1 = base_kernel + (size_t)(side * 2 + 1) * Q4E_DF2_HIDDEN;

    // Must read x_in[pos_b - 1] cleanly without aliasing (x_in != x_out in both side==0 and side==1)
    for (int pos_b = 0; pos_b < B; ++pos_b) {
        const float* cf0 = conv_coef + (size_t)(pos_b * 640 + (side * 2 + 0) * Q4E_DF2_GROUPS);
        const float* cf1 = conv_coef + (size_t)(pos_b * 640 + (side * 2 + 1) * Q4E_DF2_GROUPS);
        const float* xp  = x_in + (size_t)pos_b * Q4E_DF2_HIDDEN;
        const float* xm1 = (pos_b > 0) ? (x_in + (size_t)(pos_b - 1) * Q4E_DF2_HIDDEN) : nullptr;

        if (side == 0) {
            float* yp = x_out + (size_t)pos_b * Q4E_DF2_HIDDEN;
            for (int c = 0; c < Q4E_DF2_HIDDEN; ++c) {
                int g = c >> 4;
                float c0 = bk0[c] + cf0[g];
                float c1 = bk1[c] + cf1[g];
                yp[c] = c0 * xp[c] + (xm1 ? (c1 * xm1[c]) : 0.0f);
            }
            if (q8_dst) moecher_cpu::quantize_f32_to_q8_1_row(yp, q8_dst + (size_t)pos_b * BLKS, Q4E_DF2_HIDDEN);
        } else {
            float* hp = x_out + (size_t)pos_b * Q4E_DF2_HIDDEN;
            float ss = 0.0f;
            for (int c = 0; c < Q4E_DF2_HIDDEN; ++c) {
                int g = c >> 4;
                float c0 = bk0[c] + cf0[g];
                float c1 = bk1[c] + cf1[g];
                float hv = hp[c] + c0 * xp[c] + (xm1 ? (c1 * xm1[c]) : 0.0f);
                hp[c] = hv;
                ss += hv * hv;
            }
            if (post_ln_w && post_ln_out) {
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_DF2_HIDDEN + eps);
                float* lnp = post_ln_out + (size_t)pos_b * Q4E_DF2_HIDDEN;
                for (int c = 0; c < Q4E_DF2_HIDDEN; ++c) lnp[c] = hp[c] * rstd * post_ln_w[c];
                if (q8_dst) moecher_cpu::quantize_f32_to_q8_1_row(lnp, q8_dst + (size_t)pos_b * BLKS, Q4E_DF2_HIDDEN);
            }
        }
    }
}

} // namespace moecher_cpu_q4e

// ============================================================================
// Public `qwen4_*` Host API (`qwen4_kernels.cuh`)
// ============================================================================

size_t qwen4_ggml_row_bytes(int32_t ggml_type, int64_t n_cols) {
    return moecher::qwen4::qf4_ggml_row_bytes(ggml_type, n_cols);
}

const char* qwen4_ggml_type_name(int32_t ggml_type) {
    switch (ggml_type) {
        case QWEN4_GGML_TYPE_F32:     return "F32";
        case QWEN4_GGML_TYPE_F16:     return "F16";
        case QWEN4_GGML_TYPE_BF16:    return "BF16";
        case QWEN4_GGML_TYPE_Q4_0:    return "Q4_0";
        case QWEN4_GGML_TYPE_Q4_1:    return "Q4_1";
        case QWEN4_GGML_TYPE_Q5_0:    return "Q5_0";
        case QWEN4_GGML_TYPE_Q5_1:    return "Q5_1";
        case QWEN4_GGML_TYPE_Q8_0:    return "Q8_0";
        case QWEN4_GGML_TYPE_Q2_K:    return "Q2_K";
        case QWEN4_GGML_TYPE_Q3_K:    return "Q3_K";
        case QWEN4_GGML_TYPE_Q4_K:    return "Q4_K";
        case QWEN4_GGML_TYPE_Q5_K:    return "Q5_K";
        case QWEN4_GGML_TYPE_Q6_K:    return "Q6_K";
        case QWEN4_GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case QWEN4_GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case QWEN4_GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case QWEN4_GGML_TYPE_IQ1_S:   return "IQ1_S";
        case QWEN4_GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case QWEN4_GGML_TYPE_IQ3_S:   return "IQ3_S";
        case QWEN4_GGML_TYPE_IQ2_S:   return "IQ2_S";
        case QWEN4_GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case QWEN4_GGML_TYPE_IQ1_M:   return "IQ1_M";
        case QWEN4_GGML_TYPE_Q1_0:    return "Q1_0";
        case QWEN4_GGML_TYPE_Q2_0:    return "Q2_0";
        default:                      return "UNKNOWN";
    }
}

size_t qwen4_q8_1_bytes(int64_t n_cols) {
    return (size_t)(n_cols / 32) * sizeof(moecher::cpu_moe::block_q8_1);
}

void qwen4_bind_device_workspace_cuda(int dev, void* cublas_handle, void* d_bf16_workspace, size_t workspace_bytes) {
    moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle, d_bf16_workspace, workspace_bytes);
}

void qwen4_quantize_q8_1_cuda(const float* x, void* vx_q8_1, int n_cols, cudaStream_t stream) {
    moecher::qwen4::qf4_quantize_q8_1_cuda(x, vx_q8_1, n_cols, stream);
}

void qwen4_quantize_q8_1_batchM_cuda(const float* x, void* vx_q8_1, int M, int n_cols, cudaStream_t stream) {
    if (M <= 0 || n_cols <= 0) return;
    moecher::qwen4::qf4_quantize_q8_1_cuda(x, vx_q8_1, M * n_cols, stream);
}

void qwen4_mmvq_cuda(int32_t ggml_type, const void* W, const void* vx_q8_1, float* y, int n_rows, int n_cols, cudaStream_t stream) {
    moecher::qwen4::qf4_project_batchM_cuda(ggml_type, W, nullptr, vx_q8_1, y, 1, n_rows, n_cols, stream);
}

void qwen4_bf16_gemv_cuda(const uint16_t* W_bf16, const float* x, float* y, int n_rows, int n_cols, cudaStream_t stream) {
    moecher::qwen4::qf4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, W_bf16, x, nullptr, y, 1, n_rows, n_cols, stream);
}

void qwen4_project_cuda(int32_t ggml_type, const void* W, const float* x_f32, const void* x_q8_1, float* y, int n_rows, int n_cols, cudaStream_t stream) {
    moecher::qwen4::qf4_project_batchM_cuda(ggml_type, W, x_f32, x_q8_1, y, 1, n_rows, n_cols, stream);
}

void qwen4_project_batchM_cuda(
    int32_t ggml_type, const void* W, const float* x_f32, const void* x_q8_1,
    float* y, int M, int n_rows, int n_cols, cudaStream_t stream, bool reuse_x_bf16)
{
    (void)reuse_x_bf16;
    moecher::qwen4::qf4_project_batchM_cuda(ggml_type, W, x_f32, x_q8_1, y, M, n_rows, n_cols, stream);
}

void qwen4_embed_to_hc_cuda(
    int32_t embd_type, const void* token_embd, int token_id,
    float* d_R, int n_embd, int n_streams, cudaStream_t stream)
{
    const size_t rb = qwen4_ggml_row_bytes(embd_type, n_embd);
    const uint8_t* row_ptr = (const uint8_t*)token_embd + (size_t)std::max(0, token_id) * rb;
    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(embd_type, row_ptr, rb, nullptr, nullptr, 0, 0, d_R, 1, n_embd, n_streams, stream);
}

void qwen4_embed_to_hc_batchM_cuda(
    int32_t embd_type, const void* token_embd, const int32_t* d_token_ids,
    int M, float* d_R, int n_embd, int n_streams, cudaStream_t stream)
{
    if (M <= 0) return;
    const size_t rb = qwen4_ggml_row_bytes(embd_type, n_embd);
    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(embd_type, token_embd, rb, d_token_ids, nullptr, 0, 0, d_R, M, n_embd, n_streams, stream);
}

void qwen4_vec_to_hc_cuda(const float* d_embd, float* d_R, int n_embd, int n_streams, cudaStream_t stream) {
    qwen4_embed_to_hc_cuda(QWEN4_GGML_TYPE_F32, d_embd, 0, d_R, n_embd, n_streams, stream);
}

void qwen4_gr_read_cuda(
    float* R, const float* norm_w, const uint16_t* down_bf16, const uint16_t* up_bf16,
    float* x_out, float* tmp_buf, float eps, cudaStream_t stream,
    const uint16_t* inject_bf16, void* x_q8_1_out, const float* prev_sub_out,
    bool pre_normed, void* x_q8_1_peer_out, bool hc_is_q8_0)
{
    float* gates_save = (inject_bf16 != nullptr) ? (R + moecher_cpu_q4e::Q4E_STREAM_TOTAL) : nullptr;
    const float* prev_gates = (prev_sub_out != nullptr) ? (R + moecher_cpu_q4e::Q4E_STREAM_TOTAL) : nullptr;
    moecher_cpu_q4e::q4e_gr_read_sub_cpu(
        R, norm_w, down_bf16, up_bf16, x_out, 1, tmp_buf, eps, stream,
        inject_bf16, x_q8_1_out, prev_sub_out, prev_gates, gates_save,
        pre_normed, x_q8_1_peer_out, hc_is_q8_0);
}

void qwen4_gr_read_batchM_cuda(
    float* R, const float* norm_w, const uint16_t* down_bf16, const uint16_t* up_bf16,
    float* x_out, int M, float* tmp_buf, float eps, cudaStream_t stream,
    const uint16_t* inject_bf16, void* x_q8_1_out, const float* prev_sub_out, bool hc_is_q8_0)
{
    if (M <= 0) return;
    if (M == 1) {
        qwen4_gr_read_cuda(R, norm_w, down_bf16, up_bf16, x_out, tmp_buf, eps, stream, inject_bf16, x_q8_1_out, prev_sub_out, false, nullptr, hc_is_q8_0);
        return;
    }

    float* gates_save_base       = (inject_bf16 != nullptr) ? (R + (size_t)M * moecher_cpu_q4e::Q4E_STREAM_TOTAL) : nullptr;
    const float* prev_gates_base = (prev_sub_out != nullptr) ? (R + (size_t)M * moecher_cpu_q4e::Q4E_STREAM_TOTAL) : nullptr;

    for (int m0 = 0; m0 < M; m0 += 1032) {
        const int sub_m = std::min(M - m0, 1032);
        moecher_cpu_q4e::q4e_gr_read_sub_cpu(
            R + (size_t)m0 * moecher_cpu_q4e::Q4E_STREAM_TOTAL,
            norm_w, down_bf16, up_bf16,
            x_out + (size_t)m0 * moecher_cpu_q4e::Q4E_N_EMBD,
            sub_m, tmp_buf, eps, stream, inject_bf16,
            x_q8_1_out ? ((uint8_t*)x_q8_1_out + (size_t)m0 * 2880) : nullptr,
            prev_sub_out ? (prev_sub_out + (size_t)m0 * moecher_cpu_q4e::Q4E_N_EMBD) : nullptr,
            prev_gates_base ? (prev_gates_base + (size_t)m0 * moecher_cpu_q4e::Q4E_N_STREAMS) : nullptr,
            gates_save_base ? (gates_save_base + (size_t)m0 * moecher_cpu_q4e::Q4E_N_STREAMS) : nullptr,
            false, nullptr, hc_is_q8_0);
    }
}

void qwen4_gr_write_batchM_cuda(float* R, const float* sub_out, int M, cudaStream_t stream) {
    if (M <= 0 || !R || !sub_out) return;
    const float* gates = R + (size_t)M * moecher_cpu_q4e::Q4E_STREAM_TOTAL;
    moecher::qwen4::qf4_hc_write_batchM_cuda(moecher_cpu_q4e::q4e_moe_dims(), R, sub_out, gates, M, stream);
}

void qwen4_gr_write_cuda(
    float* R, const float* norm_w, const uint16_t* inject_bf16, const float* sub_out,
    float* tmp_buf, float eps, cudaStream_t stream, bool precomputed_gates)
{
    if (precomputed_gates) {
        qwen4_gr_write_batchM_cuda(R, sub_out, 1, stream);
        return;
    }
    using namespace moecher_cpu_q4e;
    for (int s = 0; s < Q4E_N_STREAMS; ++s) {
        const float* rs = R + (size_t)s * Q4E_N_EMBD;
        const float* nw = norm_w + (size_t)s * Q4E_N_EMBD;
        float* ns       = tmp_buf + (size_t)s * Q4E_N_EMBD;
        float ss = moecher_cpu::dot_f32_avx2(rs, rs, Q4E_N_EMBD);
        float rstd = 1.0f / std::sqrt(ss / (float)Q4E_N_EMBD + eps);
        for (int j = 0; j < Q4E_N_EMBD; ++j) ns[j] = rs[j] * rstd * nw[j];
    }
    for (int s = 0; s < Q4E_N_STREAMS; ++s) {
        float dot = moecher_cpu::dot_bf16_f32_avx2(inject_bf16 + (size_t)s * Q4E_STREAM_TOTAL, tmp_buf, Q4E_STREAM_TOTAL);
        float gate = 2.0f / (1.0f + std::exp(-0.25f * dot));
        float* rs = R + (size_t)s * Q4E_N_EMBD;
        for (int j = 0; j < Q4E_N_EMBD; ++j) rs[j] += gate * sub_out[j];
    }
}

void qwen4_ple_iq4nl_dequant_cuda(const void* src16_iq4nl, float* dst_f32, cudaStream_t stream, void* dst_q8_1) {
    // 16 heads * 160 dim = 2560; each IQ4_NL row of 160 cols = 5 blocks * 18 bytes = 90 bytes
    moecher::qwen4::qf4_ple_dequant_batchM_cuda(QWEN4_GGML_TYPE_IQ4_NL, src16_iq4nl, 90, 16, 160, dst_f32, dst_q8_1, 1, stream);
}

void qwen4_ple_forward_cuda(
    float* R, const float* ple_norm_q, const float* ple_norm_k, const float* ple_norm_c,
    const void* ple_key, int32_t ple_key_type, const void* ple_val, int32_t ple_val_type,
    const uint16_t* ple_conv_f16, const float* emb_flat, float* conv_state,
    float* scratch, void* q8_scratch, float eps, cudaStream_t stream)
{
    moecher::qwen4::Qf4Dims d = moecher_cpu_q4e::q4e_moe_dims();
    d.ple_embed_dim = moecher_cpu_q4e::Q4E_N_EMBD;
    const bool need_q8 = (!moecher_cpu_q4e::q4e_is_fp_type(ple_key_type) || !moecher_cpu_q4e::q4e_is_fp_type(ple_val_type)) && (q8_scratch != nullptr);
    if (need_q8) qwen4_quantize_q8_1_cuda(emb_flat, q8_scratch, d.ple_embed_dim, stream);
    moecher::qwen4::qf4_ple_forward_batchM_cuda(
        d, R, ple_norm_q, ple_norm_k, ple_norm_c,
        ple_key, ple_key_type, ple_val, ple_val_type, ple_conv_f16, QWEN4_GGML_TYPE_F16,
        emb_flat, need_q8 ? q8_scratch : nullptr, conv_state, scratch, 1, eps, stream);
}

void qwen4_ple_forward_batchM_cuda(
    float* R, const float* ple_norm_q, const float* ple_norm_k, const float* ple_norm_c,
    const void* ple_key, int32_t ple_key_type, const void* ple_val, int32_t ple_val_type,
    const uint16_t* ple_conv_f16, const void* d_ple_rows_iq4nl, float* emb_flat,
    float* conv_state, int M, float* scratch, void* q8_scratch, float eps,
    cudaStream_t stream, float* d_ckpt_ple_conv, float* d_save_ple_normd)
{
    if (M <= 0) return;
    using namespace moecher_cpu_q4e;
    if (d_ckpt_ple_conv) {
        std::memcpy(d_ckpt_ple_conv, conv_state, (size_t)Q4E_PLE_HIST * Q4E_STREAM_TOTAL * sizeof(float));
    }

    float* key_out = scratch;
    float* val_out = key_out + (size_t)M * Q4E_STREAM_TOTAL;
    float* gated   = val_out + (size_t)M * Q4E_N_EMBD;
    float* normd   = gated   + (size_t)M * Q4E_STREAM_TOTAL;
    float* emb_buf = (M <= 64 && emb_flat != nullptr) ? emb_flat : normd;

    const bool need_q8 = (!q4e_is_fp_type(ple_key_type) || !q4e_is_fp_type(ple_val_type)) && (q8_scratch != nullptr);
    moecher::qwen4::qf4_ple_dequant_batchM_cuda(QWEN4_GGML_TYPE_IQ4_NL, d_ple_rows_iq4nl, 90, 16, 160, emb_buf, need_q8 ? q8_scratch : nullptr, M, stream);

    qwen4_project_batchM_cuda(ple_key_type, ple_key, emb_buf, need_q8 ? q8_scratch : nullptr, key_out, M, Q4E_STREAM_TOTAL, Q4E_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(ple_val_type, ple_val, emb_buf, need_q8 ? q8_scratch : nullptr, val_out, M, Q4E_N_EMBD,       Q4E_N_EMBD, stream, false);

    const float inv_sqrt_dim = 1.0f / std::sqrt((float)Q4E_N_EMBD);
    moecher_cpu::cpu_parallel_for_chunks(M * Q4E_N_STREAMS, 4, [&](int idx0, int idx1) {
        for (int idx = idx0; idx < idx1; ++idx) {
            int m = idx / Q4E_N_STREAMS;
            int s = idx % Q4E_N_STREAMS;
            size_t s_off = (size_t)s * Q4E_N_EMBD;
            size_t t_off = (size_t)m * Q4E_STREAM_TOTAL + s_off;
            const float* vm = val_out + (size_t)m * Q4E_N_EMBD;

            float sk = moecher_cpu::dot_f32_avx2(key_out + t_off, key_out + t_off, Q4E_N_EMBD);
            float sq = moecher_cpu::dot_f32_avx2(R       + t_off, R       + t_off, Q4E_N_EMBD);
            float rk = 1.0f / std::sqrt(sk / (float)Q4E_N_EMBD + eps);
            float rq = 1.0f / std::sqrt(sq / (float)Q4E_N_EMBD + eps);

            float dot = 0.0f;
            for (int j = 0; j < Q4E_N_EMBD; ++j) {
                dot += (key_out[t_off + j] * rk * ple_norm_k[s_off + j]) * (R[t_off + j] * rq * ple_norm_q[s_off + j]);
            }
            float g_raw = dot * inv_sqrt_dim;
            float sgn   = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
            float gate  = 1.0f / (1.0f + std::exp(-sgn * std::sqrt(std::max(std::fabs(g_raw), 1e-6f))));

            float sg = 0.0f;
            for (int j = 0; j < Q4E_N_EMBD; ++j) {
                float gv = vm[j] * gate;
                gated[t_off + j] = gv;
                sg += gv * gv;
            }
            float rg = 1.0f / std::sqrt(sg / (float)Q4E_N_EMBD + eps);
            for (int j = 0; j < Q4E_N_EMBD; ++j) {
                normd[t_off + j] = gated[t_off + j] * rg * ple_norm_c[s_off + j];
            }
        }
    });

    if (d_save_ple_normd) {
        std::memcpy(d_save_ple_normd, normd, (size_t)M * Q4E_STREAM_TOTAL * sizeof(float));
    }

    moecher_cpu::cpu_parallel_for_chunks(Q4E_STREAM_TOTAL, 128, [&](int c0, int c1) {
        for (int ch = c0; ch < c1; ++ch) {
            const uint16_t* wh = ple_conv_f16 + (size_t)ch * 4;
            float w0 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[0]);
            float w1 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[1]);
            float w2 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[2]);
            float w3 = moecher::cpu_moe::cpu_fp16_to_fp32(wh[3]);

            float pad[Q4E_PLE_HIST + 1];
            for (int i = 0; i < Q4E_PLE_HIST; ++i) pad[i] = conv_state[(size_t)i * Q4E_STREAM_TOTAL + ch];
            for (int m = 0; m < M; ++m) {
                size_t off = (size_t)m * Q4E_STREAM_TOTAL + ch;
                pad[Q4E_PLE_HIST] = normd[off];
                float s = w0 * pad[0] + w1 * pad[3] + w2 * pad[6] + w3 * pad[9];
                R[off] += gated[off] + (s / (1.0f + std::exp(-s)));
                for (int i = 0; i < Q4E_PLE_HIST; ++i) pad[i] = pad[i + 1];
            }
            for (int i = 0; i < Q4E_PLE_HIST; ++i) conv_state[(size_t)i * Q4E_STREAM_TOTAL + ch] = pad[i];
        }
    });
}

void qwen4_gdn_prefill_batchM_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_gate, int32_t gate_type,
    const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
    const float* w_conv_f32, const float* ssm_a_f32, const float* dt_bias_f32, const float* ssm_norm_f32,
    const void* w_out, int32_t out_type,
    float* conv_state, float* ssm_state, int M,
    float* y_out, float* scratch, void* q8_scratch, float eps,
    cudaStream_t stream,
    float* d_ckpt_conv, float* d_save_qkv_raw,
    float* d_ckpt_ssm, float* d_save_qkv_conv,
    float* d_save_gate, float* d_save_beta)
{
    if (M <= 0) return;
    using namespace moecher_cpu_q4e;
    if (M > 1032) {
        for (int m0 = 0; m0 < M; m0 += 1032) {
            const int sub_m = std::min(M - m0, 1032);
            qwen4_gdn_prefill_batchM_cuda(
                x_f32 + (size_t)m0 * Q4E_N_EMBD,
                x_q8_1 ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr,
                w_qkv, qkv_type, w_gate, gate_type, w_alpha_bf16, w_beta_bf16,
                w_conv_f32, ssm_a_f32, dt_bias_f32, ssm_norm_f32, w_out, out_type,
                conv_state, ssm_state, sub_m, y_out + (size_t)m0 * Q4E_N_EMBD,
                scratch, q8_scratch, eps, stream);
        }
        return;
    }

    float* qkv     = scratch;
    float* z       = qkv + (size_t)M * Q4E_GDN_QKV_DIM;
    float* gate    = d_save_gate ? d_save_gate : (z + (size_t)M * Q4E_GDN_V_DIM);
    float* beta    = d_save_beta ? d_save_beta : (gate + (size_t)M * Q4E_GDN_N_V_HEAD);
    float* out_buf = z + (size_t)M * (Q4E_GDN_V_DIM + 2 * Q4E_GDN_N_V_HEAD);

    qwen4_project_batchM_cuda(qkv_type,  w_qkv,  x_f32, x_q8_1, qkv, M, Q4E_GDN_QKV_DIM, Q4E_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(gate_type, w_gate, x_f32, x_q8_1, z,   M, Q4E_GDN_V_DIM,   Q4E_N_EMBD, stream, false);

    for (int m = 0; m < M; ++m) {
        const float* xm = x_f32 + (size_t)m * Q4E_N_EMBD;
        for (int h = 0; h < Q4E_GDN_N_V_HEAD; ++h) {
            float acc_a = moecher_cpu::dot_bf16_f32_avx2(w_alpha_bf16 + (size_t)h * Q4E_N_EMBD, xm, Q4E_N_EMBD);
            float acc_b = moecher_cpu::dot_bf16_f32_avx2(w_beta_bf16  + (size_t)h * Q4E_N_EMBD, xm, Q4E_N_EMBD);
            float x_dt  = acc_a + dt_bias_f32[h];
            float sp    = (x_dt > 20.0f) ? x_dt : std::log(1.0f + std::exp(x_dt));
            gate[(size_t)m * Q4E_GDN_N_V_HEAD + h] = ssm_a_f32[h] * sp;
            beta[(size_t)m * Q4E_GDN_N_V_HEAD + h] = 1.0f / (1.0f + std::exp(-acc_b));
        }
    }

    if (d_ckpt_conv)    std::memcpy(d_ckpt_conv,    conv_state, (size_t)3 * Q4E_GDN_QKV_DIM * sizeof(float));
    if (d_save_qkv_raw) std::memcpy(d_save_qkv_raw, qkv,        (size_t)M * Q4E_GDN_QKV_DIM * sizeof(float));

    // Causal Conv1D (k=4) + SiLU + per-head L2-norm on Q & K
    constexpr int N_CONV_BLKS = Q4E_GDN_QKV_DIM / Q4E_GDN_HEAD_DIM;
    moecher_cpu::cpu_parallel_for_chunks(N_CONV_BLKS, 2, [&](int b0, int b1) {
        float s0[Q4E_GDN_HEAD_DIM], s1[Q4E_GDN_HEAD_DIM], s2[Q4E_GDN_HEAD_DIM];
        for (int b = b0; b < b1; ++b) {
            const int c_base = b * Q4E_GDN_HEAD_DIM;
            const bool is_qk = (b < 2 * Q4E_GDN_N_K_HEAD);
            const float q_scale = (b < Q4E_GDN_N_K_HEAD) ? (1.0f / std::sqrt((float)Q4E_GDN_HEAD_DIM)) : 1.0f;
            for (int j = 0; j < Q4E_GDN_HEAD_DIM; ++j) {
                s0[j] = conv_state[0 * Q4E_GDN_QKV_DIM + c_base + j];
                s1[j] = conv_state[1 * Q4E_GDN_QKV_DIM + c_base + j];
                s2[j] = conv_state[2 * Q4E_GDN_QKV_DIM + c_base + j];
            }
            for (int m = 0; m < M; ++m) {
                float* row = qkv + (size_t)m * Q4E_GDN_QKV_DIM + c_base;
                float ss = 0.0f;
                for (int j = 0; j < Q4E_GDN_HEAD_DIM; ++j) {
                    const float* wc = w_conv_f32 + (size_t)(c_base + j) * 4;
                    float s3 = row[j];
                    float v  = s0[j] * wc[0] + s1[j] * wc[1] + s2[j] * wc[2] + s3 * wc[3];
                    float act = v / (1.0f + std::exp(-v));
                    row[j] = act;
                    ss += act * act;
                    s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = s3;
                }
                if (is_qk) {
                    float scale = (1.0f / std::sqrt(ss + eps)) * q_scale;
                    for (int j = 0; j < Q4E_GDN_HEAD_DIM; ++j) row[j] *= scale;
                }
            }
            for (int j = 0; j < Q4E_GDN_HEAD_DIM; ++j) {
                conv_state[0 * Q4E_GDN_QKV_DIM + c_base + j] = s0[j];
                conv_state[1 * Q4E_GDN_QKV_DIM + c_base + j] = s1[j];
                conv_state[2 * Q4E_GDN_QKV_DIM + c_base + j] = s2[j];
            }
        }
    });

    if (d_save_qkv_conv) std::memcpy(d_save_qkv_conv, qkv,       (size_t)M * Q4E_GDN_QKV_DIM * sizeof(float));
    if (d_ckpt_ssm)      std::memcpy(d_ckpt_ssm,      ssm_state, (size_t)Q4E_GDN_N_V_HEAD * Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM * sizeof(float));

    // Parallel AVX2 Recurrence + Head RMSNorm + Sigmoid Gate across all 48 V-heads (qk_h = h % 16!)
    moecher_cpu::cpu_parallel_for_chunks(Q4E_GDN_N_V_HEAD, 1, [&](int h0, int h1) {
        alignas(32) float kv_mem[Q4E_GDN_HEAD_DIM];
        alignas(32) float delta[Q4E_GDN_HEAD_DIM];
        alignas(32) float out_vec[Q4E_GDN_HEAD_DIM];

        for (int h = h0; h < h1; ++h) {
            const int qk_h = h % Q4E_GDN_N_K_HEAD;
            float* S = ssm_state + (size_t)h * (Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM);

            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv + (size_t)m * Q4E_GDN_QKV_DIM;
                const float* q_ptr = qkv_m + qk_h * Q4E_GDN_HEAD_DIM;
                const float* k_ptr = qkv_m + Q4E_GDN_QK_DIM + qk_h * Q4E_GDN_HEAD_DIM;
                const float* v_ptr = qkv_m + 2 * Q4E_GDN_QK_DIM + h * Q4E_GDN_HEAD_DIM;
                const float decay  = std::exp(gate[(size_t)m * Q4E_GDN_N_V_HEAD + h]);
                const float b_val  = beta[(size_t)m * Q4E_GDN_N_V_HEAD + h];

                std::memset(kv_mem,  0, sizeof(kv_mem));
                std::memset(out_vec, 0, sizeof(out_vec));

                const __m256 v_decay = _mm256_set1_ps(decay);
                for (int i = 0; i < Q4E_GDN_HEAD_DIM; ++i) {
                    float* Si = S + (size_t)i * Q4E_GDN_HEAD_DIM;
                    __m256 vk = _mm256_set1_ps(k_ptr[i]);
                    for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                        __m256 sd = _mm256_mul_ps(_mm256_loadu_ps(Si + j), v_decay);
                        _mm256_storeu_ps(Si + j, sd);
                        _mm256_store_ps(kv_mem + j, _mm256_fmadd_ps(sd, vk, _mm256_load_ps(kv_mem + j)));
                    }
                }
                const __m256 v_beta = _mm256_set1_ps(b_val);
                for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                    _mm256_store_ps(delta + j, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_ptr + j), _mm256_load_ps(kv_mem + j)), v_beta));
                }
                for (int i = 0; i < Q4E_GDN_HEAD_DIM; ++i) {
                    float* Si = S + (size_t)i * Q4E_GDN_HEAD_DIM;
                    __m256 vk = _mm256_set1_ps(k_ptr[i]);
                    __m256 vq = _mm256_set1_ps(q_ptr[i]);
                    for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                        __m256 sn = _mm256_fmadd_ps(vk, _mm256_load_ps(delta + j), _mm256_loadu_ps(Si + j));
                        _mm256_storeu_ps(Si + j, sn);
                        _mm256_store_ps(out_vec + j, _mm256_fmadd_ps(sn, vq, _mm256_load_ps(out_vec + j)));
                    }
                }

                float ss = moecher_cpu::dot_f32_avx2(out_vec, out_vec, Q4E_GDN_HEAD_DIM);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_GDN_HEAD_DIM + eps);
                float* z_row = z + (size_t)m * Q4E_GDN_V_DIM + h * Q4E_GDN_HEAD_DIM;
                float* o_row = out_buf + (size_t)m * Q4E_GDN_V_DIM + h * Q4E_GDN_HEAD_DIM;
                for (int j = 0; j < Q4E_GDN_HEAD_DIM; ++j) {
                    o_row[j] = out_vec[j];
                    float normed = out_vec[j] * rstd * ssm_norm_f32[j];
                    z_row[j] = normed / (1.0f + std::exp(-z_row[j]));
                }
            }
        }
    });

    const bool quant_out = !q4e_is_fp_type(out_type) && (q8_scratch != nullptr);
    if (quant_out) qwen4_quantize_q8_1_cuda(z, q8_scratch, M * Q4E_GDN_V_DIM, stream);
    qwen4_project_batchM_cuda(out_type, w_out, z, quant_out ? q8_scratch : nullptr, y_out, M, Q4E_N_EMBD, Q4E_GDN_V_DIM, stream, false);
}

void qwen4_gdn_decode_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_gate, int32_t gate_type,
    const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
    const float* w_conv_f32, const float* ssm_a_f32, const float* dt_bias_f32, const float* ssm_norm_f32,
    const void* w_out, int32_t out_type,
    float* conv_state, float* ssm_state,
    float* y_out, float* scratch, void* q8_scratch, float eps, cudaStream_t stream)
{
    qwen4_gdn_prefill_batchM_cuda(
        x_f32, x_q8_1, w_qkv, qkv_type, w_gate, gate_type,
        w_alpha_bf16, w_beta_bf16, w_conv_f32, ssm_a_f32, dt_bias_f32, ssm_norm_f32,
        w_out, out_type, conv_state, ssm_state, 1, y_out, scratch, q8_scratch, eps, stream);
}

void qwen4_qsa_prefill_batchM_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32, const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_k_bf16, const uint16_t* w_idx_q_bf16,
    const float* idx_k_norm_f32, const float* idx_q_norm_f32,
    uint16_t* k_cache, uint16_t* v_cache,
    float* idx_pooled, float* idx_tail, float* idx_dead,
    int pos_start, int M, int max_seq_len,
    float* y_out, float* scratch, int32_t* d_sel_indices, void* q8_scratch,
    float eps, cudaStream_t stream,
    float* d_ckpt_idx_tail, float* d_save_idx_raw)
{
    if (M <= 0) return;
    using namespace moecher_cpu_q4e;
    if (M > 1032) {
        for (int m0 = 0; m0 < M; m0 += 1032) {
            const int sub_m = std::min(M - m0, 1032);
            qwen4_qsa_prefill_batchM_cuda(
                x_f32 + (size_t)m0 * Q4E_N_EMBD,
                x_q8_1 ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr,
                w_q, q_type, w_k, k_type, w_v, v_type, q_norm_f32, k_norm_f32,
                w_out, out_type, w_idx_k_bf16, w_idx_q_bf16, idx_k_norm_f32, idx_q_norm_f32,
                k_cache, v_cache, idx_pooled, idx_tail, idx_dead,
                pos_start + m0, sub_m, max_seq_len, y_out + (size_t)m0 * Q4E_N_EMBD,
                scratch, d_sel_indices, q8_scratch, eps, stream);
        }
        return;
    }

    constexpr int Q_GATE_DIM = Q4E_QSA_N_HEAD * 2 * Q4E_QSA_HEAD_DIM; // 12288
    constexpr int Q_DIM      = Q4E_QSA_N_HEAD * Q4E_QSA_HEAD_DIM;     // 6144
    constexpr int KV_DIM     = Q4E_QSA_N_KV * Q4E_QSA_HEAD_DIM;       // 512
    constexpr int IDX_Q_DIM  = Q4E_QSA_IDX_HEADS * Q4E_QSA_IDX_DIM;   // 512

    float* q_gate       = scratch;
    float* k_cur        = q_gate + (size_t)M * Q_GATE_DIM;
    float* v_cur        = k_cur  + (size_t)M * KV_DIM;
    float* idx_raw      = v_cur  + (size_t)M * KV_DIM;
    float* q            = idx_raw + (size_t)M * Q4E_QSA_IDX_DIM;
    float* gate         = q + (size_t)M * Q_DIM;
    float* attn_gated   = scratch; // Reuses q_gate after prep!
    float* q_idx        = attn_gated + (size_t)M * Q_DIM;
    float* block_scores = q_idx + (size_t)M * IDX_Q_DIM;

    qwen4_project_batchM_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, M, Q_GATE_DIM, Q4E_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(k_type, w_k, x_f32, x_q8_1, k_cur,  M, KV_DIM,     Q4E_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(v_type, w_v, x_f32, x_q8_1, v_cur,  M, KV_DIM,     Q4E_N_EMBD, stream, false);
    if (w_idx_k_bf16 && idx_k_norm_f32 && idx_pooled && idx_tail) {
        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, w_idx_k_bf16, x_f32, nullptr, idx_raw, M, Q4E_QSA_IDX_DIM, Q4E_N_EMBD, stream, false);
    }

    if (d_ckpt_idx_tail && idx_tail) {
        std::memcpy(d_ckpt_idx_tail, idx_tail, (size_t)Q4E_QSA_IDX_BLOCK * Q4E_QSA_IDX_DIM * sizeof(float));
    }
    if (d_save_idx_raw && w_idx_k_bf16) {
        std::memcpy(d_save_idx_raw, idx_raw, (size_t)M * Q4E_QSA_IDX_DIM * sizeof(float));
    }

    // 1. Split Q + Gate, RMSNorm, NeoX RoPE, Store BF16 KV Cache & Update 4x Pooled Indexer
    for (int m = 0; m < M; ++m) {
        const int pos = pos_start + m;
        for (int qh = 0; qh < Q4E_QSA_N_HEAD; ++qh) {
            const size_t h_idx = (size_t)m * Q4E_QSA_N_HEAD + qh;
            const float* src = q_gate + h_idx * (2 * Q4E_QSA_HEAD_DIM);
            float* qh_dst    = q    + h_idx * Q4E_QSA_HEAD_DIM;
            float* gh_dst    = gate + h_idx * Q4E_QSA_HEAD_DIM;
            std::memcpy(gh_dst, src + Q4E_QSA_HEAD_DIM, Q4E_QSA_HEAD_DIM * sizeof(float));
            float ss = moecher_cpu::dot_f32_avx2(src, src, Q4E_QSA_HEAD_DIM);
            float rstd = 1.0f / std::sqrt(ss / (float)Q4E_QSA_HEAD_DIM + eps);
            for (int d = 0; d < Q4E_QSA_HEAD_DIM; ++d) qh_dst[d] = src[d] * rstd * q_norm_f32[d];
            q4e_rope_neox_inplace(qh_dst, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);
        }

        if (pos >= 0 && (max_seq_len <= 0 || pos < max_seq_len)) {
            for (int kh = 0; kh < Q4E_QSA_N_KV; ++kh) {
                const size_t in_off = ((size_t)m * Q4E_QSA_N_KV + kh) * Q4E_QSA_HEAD_DIM;
                float kh_tmp[Q4E_QSA_HEAD_DIM];
                const float* k_src = k_cur + in_off;
                const float* v_src = v_cur + in_off;
                float ss = moecher_cpu::dot_f32_avx2(k_src, k_src, Q4E_QSA_HEAD_DIM);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_QSA_HEAD_DIM + eps);
                for (int d = 0; d < Q4E_QSA_HEAD_DIM; ++d) kh_tmp[d] = k_src[d] * rstd * k_norm_f32[d];
                q4e_rope_neox_inplace(kh_tmp, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);

                uint16_t* kc_dst = k_cache + ((size_t)pos * Q4E_QSA_N_KV + kh) * Q4E_QSA_HEAD_DIM;
                uint16_t* vc_dst = v_cache + ((size_t)pos * Q4E_QSA_N_KV + kh) * Q4E_QSA_HEAD_DIM;
                moecher_cpu::f32_to_bf16_vec(kh_tmp, kc_dst, Q4E_QSA_HEAD_DIM);
                moecher_cpu::f32_to_bf16_vec(v_src,  vc_dst, Q4E_QSA_HEAD_DIM);
            }
        }

        if (w_idx_k_bf16 && idx_k_norm_f32 && idx_pooled && idx_tail) {
            const int slot = pos & (Q4E_QSA_IDX_BLOCK - 1);
            const float* raw_m = idx_raw + (size_t)m * Q4E_QSA_IDX_DIM;
            if (pos == 0 && idx_dead) {
                float ss = 0.0f;
                for (int d = 0; d < Q4E_QSA_IDX_DIM; ++d) {
                    float v = 0.25f * raw_m[d];
                    idx_dead[d] = v;
                    ss += v * v;
                }
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_QSA_IDX_DIM + eps);
                for (int d = 0; d < Q4E_QSA_IDX_DIM; ++d) idx_dead[d] *= rstd * idx_k_norm_f32[d];
            }
            std::memcpy(idx_tail + (size_t)slot * Q4E_QSA_IDX_DIM, raw_m, Q4E_QSA_IDX_DIM * sizeof(float));
            if (slot == Q4E_QSA_IDX_BLOCK - 1) {
                const int b = pos / Q4E_QSA_IDX_BLOCK;
                float* p_dst = idx_pooled + (size_t)b * Q4E_QSA_IDX_DIM;
                float ss = 0.0f;
                for (int d = 0; d < Q4E_QSA_IDX_DIM; ++d) {
                    float sum4 = 0.0f;
                    for (int s = 0; s < Q4E_QSA_IDX_BLOCK; ++s) sum4 += idx_tail[(size_t)s * Q4E_QSA_IDX_DIM + d];
                    float v = 0.25f * sum4;
                    p_dst[d] = v;
                    ss += v * v;
                }
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_QSA_IDX_DIM + eps);
                for (int d = 0; d < Q4E_QSA_IDX_DIM; ++d) p_dst[d] *= rstd * idx_k_norm_f32[d];
                q4e_rope_neox_inplace(p_dst, Q4E_QSA_N_ROT, b * Q4E_QSA_IDX_BLOCK, Q4E_QSA_THETA);
            }
        }
    }

    // 2. Sparse Indexer Q projection when any token exceeds Q4E_QSA_SPARSE_THRESH
    const int m_direct = (pos_start >= Q4E_QSA_SPARSE_THRESH)
        ? 0
        : ((pos_start + M <= Q4E_QSA_SPARSE_THRESH) ? M : (Q4E_QSA_SPARSE_THRESH - pos_start));
    const bool has_sparse = (m_direct < M) && (w_idx_q_bf16 != nullptr) && (idx_q_norm_f32 != nullptr) && (d_sel_indices != nullptr);
    if (has_sparse) {
        const int m_rem = M - m_direct;
        qwen4_project_batchM_cuda(
            QWEN4_GGML_TYPE_BF16, w_idx_q_bf16,
            x_f32 + (size_t)m_direct * Q4E_N_EMBD, nullptr,
            q_idx + (size_t)m_direct * IDX_Q_DIM,
            m_rem, IDX_Q_DIM, Q4E_N_EMBD, stream, false);
        for (int m = m_direct; m < M; ++m) {
            const int pos = pos_start + m;
            for (int ih = 0; ih < Q4E_QSA_IDX_HEADS; ++ih) {
                float* qih = q_idx + ((size_t)m * Q4E_QSA_IDX_HEADS + ih) * Q4E_QSA_IDX_DIM;
                float ss = moecher_cpu::dot_f32_avx2(qih, qih, Q4E_QSA_IDX_DIM);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_QSA_IDX_DIM + eps);
                for (int d = 0; d < Q4E_QSA_IDX_DIM; ++d) qih[d] *= rstd * idx_q_norm_f32[d];
                q4e_rope_neox_inplace(qih, Q4E_QSA_N_ROT, pos, Q4E_QSA_THETA);
            }
        }
    }

    // 3. Online-Softmax GQA Attention + Sigmoid Gate across all 24 heads in parallel!
    constexpr int GROUP_REP = Q4E_QSA_N_HEAD / Q4E_QSA_N_KV; // 12
    constexpr float ATTN_SCALE = 0.0625f; // 1 / sqrt(256)

    for (int m = 0; m < M; ++m) {
        const int n_kv = pos_start + m + 1;
        const bool use_sel = has_sparse && (m >= m_direct) && (n_kv > Q4E_QSA_SPARSE_THRESH);
        int n_attend = n_kv;
        if (use_sel) {
            q4e_qsa_select_blocks_cpu(idx_pooled, q_idx + (size_t)m * IDX_Q_DIM, block_scores, d_sel_indices, n_kv);
            n_attend = std::min(Q4E_QSA_MAX_SEL, n_kv);
        }

        moecher_cpu::cpu_parallel_for_chunks(Q4E_QSA_N_HEAD, 1, [&](int h0, int h1) {
            alignas(32) float q_scaled[Q4E_QSA_HEAD_DIM];
            alignas(32) float acc[Q4E_QSA_HEAD_DIM];
            for (int qh = h0; qh < h1; ++qh) {
                const int kv_h = qh / GROUP_REP;
                const size_t q_off = ((size_t)m * Q4E_QSA_N_HEAD + qh) * Q4E_QSA_HEAD_DIM;
                const float* q_vec = q + q_off;
                const float* g_vec = gate + q_off;
                float* out_vec     = attn_gated + q_off;

                for (int d = 0; d < Q4E_QSA_HEAD_DIM; ++d) q_scaled[d] = q_vec[d] * ATTN_SCALE;
                std::memset(acc, 0, sizeof(acc));
                float m_val = -1e30f, l_val = 0.0f;

                for (int s = 0; s < n_attend; ++s) {
                    const int kv_pos = use_sel ? d_sel_indices[s] : s;
                    const size_t kv_off = ((size_t)kv_pos * Q4E_QSA_N_KV + kv_h) * Q4E_QSA_HEAD_DIM;
                    float score = moecher_cpu::dot_bf16_f32_avx2(k_cache + kv_off, q_scaled, Q4E_QSA_HEAD_DIM);
                    if (score > m_val) {
                        float alpha = std::exp(m_val - score);
                        m_val = score;
                        l_val = l_val * alpha + 1.0f;
                        const uint16_t* vp = v_cache + kv_off;
                        __m256 va = _mm256_set1_ps(alpha);
                        for (int d = 0; d < Q4E_QSA_HEAD_DIM; d += 8) {
                            __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(vp + d))), 16));
                            _mm256_store_ps(acc + d, _mm256_fmadd_ps(_mm256_load_ps(acc + d), va, vf));
                        }
                    } else if (score > m_val - 25.0f) {
                        float pr = std::exp(score - m_val);
                        l_val += pr;
                        const uint16_t* vp = v_cache + kv_off;
                        __m256 vp_w = _mm256_set1_ps(pr);
                        for (int d = 0; d < Q4E_QSA_HEAD_DIM; d += 8) {
                            __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(vp + d))), 16));
                            _mm256_store_ps(acc + d, _mm256_fmadd_ps(vp_w, vf, _mm256_load_ps(acc + d)));
                        }
                    }
                }

                const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                for (int d = 0; d < Q4E_QSA_HEAD_DIM; ++d) {
                    out_vec[d] = (acc[d] * inv_l) / (1.0f + std::exp(-g_vec[d]));
                }
            }
        });
    }

    const bool quant_out = !q4e_is_fp_type(out_type) && (q8_scratch != nullptr);
    if (quant_out) qwen4_quantize_q8_1_cuda(attn_gated, q8_scratch, M * Q_DIM, stream);
    qwen4_project_batchM_cuda(out_type, w_out, attn_gated, quant_out ? q8_scratch : nullptr, y_out, M, Q4E_N_EMBD, Q_DIM, stream, false);
}

void qwen4_qsa_decode_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32, const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_k_bf16, const uint16_t* w_idx_q_bf16,
    const float* idx_k_norm_f32, const float* idx_q_norm_f32,
    uint16_t* k_cache, uint16_t* v_cache,
    float* idx_pooled, float* idx_tail, float* idx_dead,
    int pos, int max_seq_len,
    float* y_out, float* scratch, int32_t* d_sel_indices, void* q8_scratch,
    float eps, cudaStream_t stream,
    const int32_t* d_pos_ptr, int graph_bucket_max_n_kv)
{
    (void)graph_bucket_max_n_kv;
    const int eff_pos = d_pos_ptr ? d_pos_ptr[0] : pos;
    qwen4_qsa_prefill_batchM_cuda(
        x_f32, x_q8_1, w_q, q_type, w_k, k_type, w_v, v_type,
        q_norm_f32, k_norm_f32, w_out, out_type,
        w_idx_k_bf16, w_idx_q_bf16, idx_k_norm_f32, idx_q_norm_f32,
        k_cache, v_cache, idx_pooled, idx_tail, idx_dead,
        eff_pos, 1, max_seq_len, y_out, scratch, d_sel_indices, q8_scratch, eps, stream);
}

void qwen4_router_top10_cuda(
    const uint16_t* gate_inp_bf16,
    const float* x_f32,
    float* scratch_logits,
    int32_t* d_top_idx,
    float* d_top_w,
    cudaStream_t stream,
    const uint16_t* w_gate_inp_shexp_bf16,
    int32_t* d_host_top_idx,
    float* d_host_top_w)
{
    moecher::qwen4::qf4_router_topk_batchM_cuda(
        moecher_cpu_q4e::q4e_moe_dims(),
        gate_inp_bf16, QWEN4_GGML_TYPE_BF16,
        w_gate_inp_shexp_bf16, QWEN4_GGML_TYPE_BF16,
        x_f32, scratch_logits,
        d_top_idx, d_top_w,
        w_gate_inp_shexp_bf16 ? (scratch_logits + moecher_cpu_q4e::Q4E_N_EXPERTS) : nullptr,
        1, stream);
    if (d_host_top_idx && d_host_top_idx != d_top_idx) {
        std::memcpy(d_host_top_idx, d_top_idx, moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE * sizeof(int32_t));
    }
    if (d_host_top_w && d_host_top_w != d_top_w) {
        std::memcpy(d_host_top_w, d_top_w, moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE * sizeof(float));
    }
}

void qwen4_router_top10_batchM_cuda(
    const uint16_t* gate_inp_bf16,
    const float* x_f32,
    int M,
    float* scratch_logits,
    int32_t* d_top_idx,
    float* d_top_w,
    cudaStream_t stream,
    int32_t* d_host_top_idx,
    float* d_host_top_w,
    const void* d_x_q8_1,
    void* d_host_x_q8_1)
{
    if (M <= 0) return;
    moecher::qwen4::qf4_router_topk_batchM_cuda(
        moecher_cpu_q4e::q4e_moe_dims(),
        gate_inp_bf16, QWEN4_GGML_TYPE_BF16,
        nullptr, QWEN4_GGML_TYPE_BF16,
        x_f32, scratch_logits,
        d_top_idx, d_top_w, nullptr,
        M, stream);
    if (d_host_top_idx && d_host_top_idx != d_top_idx) {
        std::memcpy(d_host_top_idx, d_top_idx, (size_t)M * moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE * sizeof(int32_t));
    }
    if (d_host_top_w && d_host_top_w != d_top_w) {
        std::memcpy(d_host_top_w, d_top_w, (size_t)M * moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE * sizeof(float));
    }
    if (d_x_q8_1 && d_host_x_q8_1 && d_host_x_q8_1 != d_x_q8_1) {
        std::memcpy(d_host_x_q8_1, d_x_q8_1, (size_t)M * qwen4_q8_1_bytes(moecher_cpu_q4e::Q4E_N_EMBD));
    }
}

void qwen4_shared_expert_batchM_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint16_t* w_gate_inp_shexp_bf16,
    int M, float* y_moe, float* scratch, void* q8_scratch, cudaStream_t stream)
{
    if (M <= 0) return;
    using namespace moecher_cpu_q4e;
    for (int m0 = 0; m0 < M; m0 += 2080) {
        const int sub_m    = std::min(M - m0, 2080);
        const float* x_sub = x_f32 + (size_t)m0 * Q4E_N_EMBD;
        const void* q8_sub = x_q8_1 ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr;
        float* y_sub       = y_moe + (size_t)m0 * Q4E_N_EMBD;
        float* gate_sh     = scratch;
        float* up_sh       = gate_sh + (size_t)sub_m * Q4E_MOE_FF_DIM;

        qwen4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_sub, q8_sub, gate_sh, sub_m, Q4E_MOE_FF_DIM, Q4E_N_EMBD, stream, false);
        qwen4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_sub, q8_sub, up_sh,   sub_m, Q4E_MOE_FF_DIM, Q4E_N_EMBD, stream, false);

        for (int i = 0; i < sub_m * Q4E_MOE_FF_DIM; ++i) {
            float g = gate_sh[i];
            gate_sh[i] = (g / (1.0f + std::exp(-g))) * up_sh[i];
        }

        const bool quant_down = !q4e_is_fp_type(down_shexp_type) && (q8_scratch != nullptr);
        if (quant_down) qwen4_quantize_q8_1_cuda(gate_sh, q8_scratch, sub_m * Q4E_MOE_FF_DIM, stream);
        qwen4_project_batchM_cuda(down_shexp_type, w_down_shexp, gate_sh, quant_down ? q8_scratch : nullptr, y_sub, sub_m, Q4E_N_EMBD, Q4E_MOE_FF_DIM, stream, false);

        for (int m = 0; m < sub_m; ++m) {
            float dot = moecher_cpu::dot_bf16_f32_avx2(w_gate_inp_shexp_bf16, x_sub + (size_t)m * Q4E_N_EMBD, Q4E_N_EMBD);
            float g = 1.0f / (1.0f + std::exp(-dot));
            float* ym = y_sub + (size_t)m * Q4E_N_EMBD;
            for (int j = 0; j < Q4E_N_EMBD; ++j) ym[j] *= g;
        }
    }
}

void qwen4_shared_expert_cuda(
    const float* x_f32, const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint16_t* w_gate_inp_shexp_bf16,
    float* y_moe, float* scratch, void* q8_scratch, cudaStream_t stream)
{
    qwen4_shared_expert_batchM_cuda(
        x_f32, x_q8_1, w_gate_shexp, gate_shexp_type, w_up_shexp, up_shexp_type,
        w_down_shexp, down_shexp_type, w_gate_inp_shexp_bf16, 1, y_moe, scratch, q8_scratch, stream);
}

void qwen4_moe_decode_shexp_and_l1_cuda(
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint8_t* base_vram_exp,
    const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t expert_blob_bytes,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    const int32_t* d_top_idx,
    float* d_down_11,
    void* q8_scratch_11,
    cudaStream_t stream,
    const uint8_t* const* d_decode_exp_table,
    uint8_t* d_miss_stage_vram,
    size_t miss_stage_stride)
{
    using namespace moecher_cpu_q4e;
    const bool use_staged = (base_vram_exp == nullptr && d_vram_exp_table != nullptr &&
                             d_decode_exp_table != nullptr && d_miss_stage_vram != nullptr && miss_stage_stride > 0);
    const uint8_t* merged_table[Q4E_N_EXPERTS];
    const uint8_t* const* table_to_use = d_vram_exp_table;
    if (use_staged) {
        for (int e = 0; e < Q4E_N_EXPERTS; ++e) {
            merged_table[e] = d_vram_exp_table[e] ? d_vram_exp_table[e] : d_decode_exp_table[e];
        }
        table_to_use = merged_table;
    }

    moecher::qwen4::qf4_moe_shexp_and_l1_decode_cuda(
        q4e_moe_dims(), nullptr, x_q8_1,
        w_gate_shexp, gate_shexp_type, w_up_shexp, up_shexp_type, w_down_shexp, down_shexp_type,
        base_vram_exp, table_to_use,
        gate_exp_bytes, up_exp_bytes, expert_blob_bytes,
        gate_exp_type, up_exp_type, down_exp_type,
        d_top_idx, d_down_11, q8_scratch_11, stream, false);
}

void qwen4_moe_decode_misses_cuda(
    const void* x_q8_1,
    const Qwen4ActiveExpertPtrs* d_miss_ptrs,
    int n_gpu_misses,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    float* d_down_11,
    void* q8_scratch_11,
    cudaStream_t stream,
    uint8_t** d_vram_exp_table)
{
    if (n_gpu_misses <= 0 || !d_miss_ptrs) return;
    using namespace moecher_cpu_q4e;
    const int nm = std::min(n_gpu_misses, Q4E_N_EXPERTS_ACTIVE);
    if (d_vram_exp_table != nullptr) {
        for (int g = 0; g < nm; ++g) {
            int old_e = d_miss_ptrs->old_eid[g];
            int new_e = d_miss_ptrs->new_eid[g];
            if (old_e >= 0 && old_e < Q4E_N_EXPERTS) d_vram_exp_table[old_e] = nullptr;
            if (new_e >= 0 && new_e < Q4E_N_EXPERTS) d_vram_exp_table[new_e] = (uint8_t*)d_miss_ptrs->gate[g];
        }
    }

    moecher::qwen4::Qf4ActiveExpertPtrs qf_ptrs{};
    for (int g = 0; g < nm; ++g) {
        qf_ptrs.gate[g] = d_miss_ptrs->gate[g];
        qf_ptrs.up[g]   = d_miss_ptrs->up[g];
        qf_ptrs.down[g] = d_miss_ptrs->down[g];
        qf_ptrs.slot[g] = d_miss_ptrs->slot[g];
    }

    moecher::qwen4::qf4_moe_misses_decode_cuda(
        q4e_moe_dims(), nullptr, x_q8_1, &qf_ptrs, nm,
        gate_exp_type, up_exp_type, down_exp_type,
        d_down_11, q8_scratch_11, stream, false);
}

void qwen4_moe_accum_gr_write_cuda(
    float* R,
    const float* d_down_11,
    const float* d_top_w,
    const float* d_shexp_gate,
    const float* d_cpu_moe_out,
    cudaStream_t,
    const float* next_norm_w,
    float* next_normed,
    float eps)
{
    using namespace moecher_cpu_q4e;
    const float sh_w = d_shexp_gate ? d_shexp_gate[0] : 0.0f;
    float sub[Q4E_N_EMBD];
    for (int j = 0; j < Q4E_N_EMBD; ++j) {
        float acc = sh_w * d_down_11[10 * Q4E_N_EMBD + j];
        for (int k = 0; k < Q4E_N_EXPERTS_ACTIVE; ++k) {
            acc += d_top_w[k] * d_down_11[k * Q4E_N_EMBD + j];
        }
        if (d_cpu_moe_out) acc += d_cpu_moe_out[j];
        sub[j] = acc;
    }

    for (int s = 0; s < Q4E_N_STREAMS; ++s) {
        const float gs = R[Q4E_STREAM_TOTAL + s];
        float* rs = R + (size_t)s * Q4E_N_EMBD;
        float ss = 0.0f;
        for (int j = 0; j < Q4E_N_EMBD; ++j) {
            float rv = rs[j] + gs * sub[j];
            rs[j] = rv;
            ss += rv * rv;
        }
        if (next_norm_w && next_normed) {
            float scale = 1.0f / std::sqrt(ss / (float)Q4E_N_EMBD + eps);
            const float* nw_s = next_norm_w + (size_t)s * Q4E_N_EMBD;
            float*       nn_s = next_normed + (size_t)s * Q4E_N_EMBD;
            for (int j = 0; j < Q4E_N_EMBD; ++j) nn_s[j] = rs[j] * scale * nw_s[j];
        }
    }
}

void qwen4_routed_experts_range_cuda(
    const void* x_q8_1,
    const void* base_gate, size_t gate_stride_bytes, int32_t gate_type,
    const void* base_up, size_t up_stride_bytes, int32_t up_type,
    const void* base_down, size_t down_stride_bytes, int32_t down_type,
    const Qwen4ActiveExpertPtrs* d_ptrs,
    const int32_t* d_top_idx,
    const float* d_top_w,
    int start_k,
    int count_k,
    bool do_accum,
    float* y_moe,
    float* scratch,
    void* q8_scratch,
    cudaStream_t stream,
    const float* d_cpu_moe_out)
{
    using namespace moecher_cpu_q4e;
    float* gate_all = scratch;
    float* up_all   = gate_all + Q4E_N_EXPERTS_ACTIVE * Q4E_MOE_FF_DIM;
    float* down_all = up_all   + Q4E_N_EXPERTS_ACTIVE * Q4E_MOE_FF_DIM;

    if (count_k > 0) {
        const bool use_ptrs = (base_gate == nullptr && d_ptrs != nullptr);
        const int ck = std::min(count_k, Q4E_N_EXPERTS_ACTIVE - start_k);
        const size_t q8_inter_bytes = qwen4_q8_1_bytes(Q4E_MOE_FF_DIM);

        moecher_cpu::cpu_parallel_for_chunks(ck, 1, [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                const int slot = start_k + k;
                const void* wg = nullptr;
                const void* wu = nullptr;
                const void* wd = nullptr;
                if (use_ptrs) {
                    wg = d_ptrs->gate[slot];
                    wu = d_ptrs->up[slot];
                    wd = d_ptrs->down[slot];
                } else if (d_top_idx) {
                    int eid = d_top_idx[slot];
                    if (eid >= 0 && eid < Q4E_N_EXPERTS) {
                        wg = (const uint8_t*)base_gate + (size_t)eid * gate_stride_bytes;
                        wu = (const uint8_t*)base_up   + (size_t)eid * up_stride_bytes;
                        wd = (const uint8_t*)base_down + (size_t)eid * down_stride_bytes;
                    }
                }
                float* d_slot = down_all + (size_t)slot * Q4E_N_EMBD;
                if (!wg || !wu || !wd) {
                    std::memset(d_slot, 0, Q4E_N_EMBD * sizeof(float));
                    continue;
                }
                float* g_slot = gate_all + (size_t)slot * Q4E_MOE_FF_DIM;
                float* u_slot = up_all   + (size_t)slot * Q4E_MOE_FF_DIM;
                void*  q8_s   = (uint8_t*)q8_scratch + (size_t)slot * q8_inter_bytes;

                const auto* x_q8_ptr = static_cast<const moecher::cpu_moe::block_q8_1*>(x_q8_1);
                auto* q8_inter_ptr   = static_cast<moecher::cpu_moe::block_q8_1*>(q8_s);
                moecher_cpu::cpu_project_ggml_batchM(gate_type, wg, nullptr, x_q8_ptr, g_slot, 1, Q4E_MOE_FF_DIM, Q4E_N_EMBD, false);
                moecher_cpu::cpu_project_ggml_batchM(up_type,   wu, nullptr, x_q8_ptr, u_slot, 1, Q4E_MOE_FF_DIM, Q4E_N_EMBD, false);
                for (int i = 0; i < Q4E_MOE_FF_DIM; ++i) {
                    float g = g_slot[i];
                    g_slot[i] = (g / (1.0f + std::exp(-g))) * u_slot[i];
                }
                moecher_cpu::quantize_f32_to_q8_1_row(g_slot, q8_inter_ptr, Q4E_MOE_FF_DIM);
                moecher_cpu::cpu_project_ggml_batchM(down_type, wd, g_slot, q8_inter_ptr, d_slot, 1, Q4E_N_EMBD, Q4E_MOE_FF_DIM, false);
            }
        });
    }

    (void)stream;
    if (do_accum && y_moe) {
        const int n_gpu_exp = std::min(start_k + count_k, Q4E_N_EXPERTS_ACTIVE);
        for (int j = 0; j < Q4E_N_EMBD; ++j) {
            float acc = y_moe[j];
            for (int k = 0; k < n_gpu_exp; ++k) {
                int w_idx = (d_ptrs != nullptr) ? d_ptrs->slot[k] : k;
                float w = (d_top_w && w_idx >= 0 && w_idx < Q4E_N_EXPERTS_ACTIVE) ? d_top_w[w_idx] : 0.0f;
                acc += w * down_all[(size_t)k * Q4E_N_EMBD + j];
            }
            if (d_cpu_moe_out) acc += d_cpu_moe_out[j];
            y_moe[j] = acc;
        }
    }
}

void qwen4_routed_experts_batch10_cuda(
    const void* x_q8_1,
    const void* base_gate, size_t gate_stride_bytes, int32_t gate_type,
    const void* base_up, size_t up_stride_bytes, int32_t up_type,
    const void* base_down, size_t down_stride_bytes, int32_t down_type,
    const Qwen4ActiveExpertPtrs* d_ptrs,
    const int32_t* d_top_idx,
    const float* d_top_w,
    float* y_moe,
    float* scratch,
    void* q8_scratch,
    cudaStream_t stream)
{
    qwen4_routed_experts_range_cuda(
        x_q8_1, base_gate, gate_stride_bytes, gate_type, base_up, up_stride_bytes, up_type,
        base_down, down_stride_bytes, down_type, d_ptrs, d_top_idx, d_top_w,
        0, moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE, true, y_moe, scratch, q8_scratch, stream);
}

void qwen4_routed_experts_tasks_cuda(
    const void* x_q8_1,
    const void* base_gate, size_t gate_stride_bytes, int32_t gate_type,
    const void* base_up, size_t up_stride_bytes, int32_t up_type,
    const void* base_down, size_t down_stride_bytes, int32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const Qwen4MoETileTask* d_tasks,
    const int32_t* d_num_tasks,
    int max_tasks,
    float* y_moe,
    void* q8_scratch,
    cudaStream_t,
    int phase)
{
    if (max_tasks <= 0 || !d_tasks || !x_q8_1) return;
    using namespace moecher_cpu_q4e;
    const int n_tasks = d_num_tasks ? std::min(d_num_tasks[0], max_tasks) : max_tasks;
    if (n_tasks <= 0) return;

    const bool use_ptrs = (base_gate == nullptr && d_gate_ptrs != nullptr);
    const size_t x_q8_stride    = qwen4_q8_1_bytes(Q4E_N_EMBD);
    const size_t inter_q8_bytes = qwen4_q8_1_bytes(Q4E_MOE_FF_DIM);
    const size_t gu_rb = qwen4_ggml_row_bytes(gate_type, Q4E_N_EMBD);
    const size_t up_rb = qwen4_ggml_row_bytes(up_type,   Q4E_N_EMBD);
    const size_t dn_rb = qwen4_ggml_row_bytes(down_type, Q4E_MOE_FF_DIM);

    if (phase != 2) {
        moecher_cpu::cpu_parallel_for_chunks(n_tasks, 1, [&](int t0, int t1) {
            float g_row[Q4E_MOE_FF_DIM];
            for (int t = t0; t < t1; ++t) {
                const auto& task = d_tasks[t];
                if (task.exp_id < 0 || task.n_toks <= 0) continue;
                const uint8_t* wg = use_ptrs ? (const uint8_t*)d_gate_ptrs[task.exp_id] : ((const uint8_t*)base_gate + (size_t)task.exp_id * gate_stride_bytes);
                const uint8_t* wu = use_ptrs ? (const uint8_t*)d_up_ptrs[task.exp_id]   : ((const uint8_t*)base_up   + (size_t)task.exp_id * up_stride_bytes);
                if (!wg || !wu) continue;

                const int nt = std::min<int>(task.n_toks, QWEN4_MOE_TILE_M);
                for (int ti = 0; ti < nt; ++ti) {
                    const auto* xq = reinterpret_cast<const moecher::cpu_moe::block_q8_1*>((const uint8_t*)x_q8_1 + (size_t)task.tok_idx[ti] * x_q8_stride);
                    for (int r = 0; r < Q4E_MOE_FF_DIM; ++r) {
                        float g = moecher::cpu_moe::cpu_mmvq_row_dot(gate_type, wg + (size_t)r * gu_rb, xq, Q4E_N_EMBD);
                        float u = moecher::cpu_moe::cpu_mmvq_row_dot(up_type,   wu + (size_t)r * up_rb, xq, Q4E_N_EMBD);
                        g_row[r] = (g / (1.0f + std::exp(-g))) * u;
                    }
                    auto* dst_q8 = reinterpret_cast<moecher::cpu_moe::block_q8_1*>((uint8_t*)q8_scratch + ((size_t)t * QWEN4_MOE_TILE_M + ti) * inter_q8_bytes);
                    moecher_cpu::quantize_f32_to_q8_1_row(g_row, dst_q8, Q4E_MOE_FF_DIM);
                }
            }
        });
    }

    if (phase != 1 && y_moe) {
        std::vector<float> down_tiles((size_t)n_tasks * QWEN4_MOE_TILE_M * Q4E_N_EMBD, 0.0f);
        moecher_cpu::cpu_parallel_for_chunks(n_tasks, 1, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const auto& task = d_tasks[t];
                if (task.exp_id < 0 || task.n_toks <= 0) continue;
                const uint8_t* wd = use_ptrs ? (const uint8_t*)d_down_ptrs[task.exp_id] : ((const uint8_t*)base_down + (size_t)task.exp_id * down_stride_bytes);
                if (!wd) continue;

                const int nt = std::min<int>(task.n_toks, QWEN4_MOE_TILE_M);
                for (int ti = 0; ti < nt; ++ti) {
                    const auto* iq = reinterpret_cast<const moecher::cpu_moe::block_q8_1*>((const uint8_t*)q8_scratch + ((size_t)t * QWEN4_MOE_TILE_M + ti) * inter_q8_bytes);
                    float* dst = down_tiles.data() + ((size_t)t * QWEN4_MOE_TILE_M + ti) * Q4E_N_EMBD;
                    for (int r = 0; r < Q4E_N_EMBD; ++r) {
                        dst[r] = moecher::cpu_moe::cpu_mmvq_row_dot(down_type, wd + (size_t)r * dn_rb, iq, Q4E_MOE_FF_DIM);
                    }
                }
            }
        });

        for (int t = 0; t < n_tasks; ++t) {
            const auto& task = d_tasks[t];
            if (task.exp_id < 0 || task.n_toks <= 0) continue;
            const int nt = std::min<int>(task.n_toks, QWEN4_MOE_TILE_M);
            for (int ti = 0; ti < nt; ++ti) {
                const int m = task.tok_idx[ti];
                const float w = task.tok_w[ti];
                const float* src = down_tiles.data() + ((size_t)t * QWEN4_MOE_TILE_M + ti) * Q4E_N_EMBD;
                float* ym = y_moe + (size_t)m * Q4E_N_EMBD;
                for (int r = 0; r < Q4E_N_EMBD; ++r) ym[r] += w * src[r];
            }
        }
    }
}

static int q4e_build_expert_groups_cpu(
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* present_mask,
    Qwen4MoETileTask* d_tasks,
    int max_tasks_cap,
    int M)
{
    using namespace moecher_cpu_q4e;
    std::vector<std::pair<int32_t, float>> bins[Q4E_N_EXPERTS];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < Q4E_N_EXPERTS_ACTIVE; ++k) {
            int eid = d_top_idx[(size_t)m * Q4E_N_EXPERTS_ACTIVE + k];
            if (eid < 0 || eid >= Q4E_N_EXPERTS) continue;
            if (present_mask && present_mask[eid] == 0) continue;
            bins[eid].push_back({m, d_top_w[(size_t)m * Q4E_N_EXPERTS_ACTIVE + k]});
        }
    }
    int n_tasks = 0;
    for (int e = 0; e < Q4E_N_EXPERTS; ++e) {
        const auto& b = bins[e];
        for (size_t i = 0; i < b.size() && n_tasks < max_tasks_cap; i += QWEN4_MOE_TILE_M) {
            auto& task = d_tasks[n_tasks++];
            task.exp_id = e;
            int cnt = (int)std::min<size_t>(QWEN4_MOE_TILE_M, b.size() - i);
            task.n_toks = cnt;
            for (int j = 0; j < cnt; ++j) {
                task.tok_idx[j] = b[i + j].first;
                task.tok_w[j]   = b[i + j].second;
            }
        }
    }
    return n_tasks;
}

void qwen4_routed_experts_resident_batchM_cuda(
    const void* x_q8_1,
    const void* base_gate, size_t gate_stride_bytes, int32_t gate_type,
    const void* base_up, size_t up_stride_bytes, int32_t up_type,
    const void* base_down, size_t down_stride_bytes, int32_t down_type,
    const int32_t* d_top_idx,
    const float* d_top_w,
    int M,
    float* y_moe,
    float* scratch,
    void* q8_scratch,
    cudaStream_t stream)
{
    if (M <= 0) return;
    if (M == 1) {
        qwen4_routed_experts_batch10_cuda(
            x_q8_1, base_gate, gate_stride_bytes, gate_type, base_up, up_stride_bytes, up_type,
            base_down, down_stride_bytes, down_type, nullptr, d_top_idx, d_top_w, y_moe, scratch, q8_scratch, stream);
        return;
    }
    if (M > 576) {
        for (int m0 = 0; m0 < M; m0 += 576) {
            const int sub_m = std::min(M - m0, 576);
            qwen4_routed_experts_resident_batchM_cuda(
                (const uint8_t*)x_q8_1 + (size_t)m0 * 2880,
                base_gate, gate_stride_bytes, gate_type, base_up, up_stride_bytes, up_type,
                base_down, down_stride_bytes, down_type,
                d_top_idx + (size_t)m0 * moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE,
                d_top_w   + (size_t)m0 * moecher_cpu_q4e::Q4E_N_EXPERTS_ACTIVE,
                sub_m, y_moe + (size_t)m0 * moecher_cpu_q4e::Q4E_N_EMBD,
                scratch, q8_scratch, stream);
        }
        return;
    }

    Qwen4MoETileTask* d_tasks = (Qwen4MoETileTask*)scratch;
    int32_t* d_num_tasks      = (int32_t*)(d_tasks + 1024);
    void* q8_interm           = (void*)(d_num_tasks + 64);

    d_num_tasks[0] = q4e_build_expert_groups_cpu(d_top_idx, d_top_w, nullptr, d_tasks, 1024, M);
    qwen4_routed_experts_tasks_cuda(
        x_q8_1, base_gate, gate_stride_bytes, gate_type, base_up, up_stride_bytes, up_type,
        base_down, down_stride_bytes, down_type, nullptr, nullptr, nullptr,
        d_tasks, d_num_tasks, d_num_tasks[0], y_moe, q8_interm, stream);
}

void qwen4_routed_experts_l1_hits_batchM_cuda(
    const void* x_q8_1,
    const uint8_t* const* d_vram_exp_table,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    int32_t gate_type, int32_t up_type, int32_t down_type,
    const int32_t* d_top_idx,
    const float* d_top_w,
    int M,
    float* y_moe,
    float* scratch,
    cudaStream_t stream,
    const uint8_t* const* d_decode_exp_table,
    int exact_tasks,
    int phase,
    uint8_t* d_stage_pool,
    size_t stage_stride_bytes,
    size_t expert_blob_bytes)
{
    (void)d_stage_pool; (void)stage_stride_bytes; (void)expert_blob_bytes;
    if (M <= 0 || !d_vram_exp_table || exact_tasks == 0) return;
    using namespace moecher_cpu_q4e;

    const void* h_gate_ptrs[Q4E_N_EXPERTS];
    const void* h_up_ptrs[Q4E_N_EXPERTS];
    const void* h_down_ptrs[Q4E_N_EXPERTS];
    uint8_t present_mask[Q4E_N_EXPERTS];

    for (int e = 0; e < Q4E_N_EXPERTS; ++e) {
        const uint8_t* base = d_vram_exp_table[e];
        if (!base && M <= 64 && d_decode_exp_table) base = d_decode_exp_table[e];
        if (base) {
            present_mask[e] = 1;
            h_gate_ptrs[e]  = base;
            h_up_ptrs[e]    = base + gate_exp_bytes;
            h_down_ptrs[e]  = base + gate_exp_bytes + up_exp_bytes;
        } else {
            present_mask[e] = 0;
            h_gate_ptrs[e] = h_up_ptrs[e] = h_down_ptrs[e] = nullptr;
        }
    }

    Qwen4MoETileTask* d_tasks = (Qwen4MoETileTask*)scratch;
    int32_t* d_num_tasks      = (int32_t*)(d_tasks + 1520);
    const void** d_gate_dummy = (const void**)(d_num_tasks + 64);
    void* q8_interm           = (void*)(d_gate_dummy + 3 * 256);

    if (phase != 2) {
        d_num_tasks[0] = q4e_build_expert_groups_cpu(d_top_idx, d_top_w, present_mask, d_tasks, 1520, M);
    }
    const int n_tasks = (exact_tasks > 0) ? exact_tasks : d_num_tasks[0];
    qwen4_routed_experts_tasks_cuda(
        x_q8_1, nullptr, 0, gate_type, nullptr, 0, up_type, nullptr, 0, down_type,
        h_gate_ptrs, h_up_ptrs, h_down_ptrs,
        d_tasks, (exact_tasks > 0) ? nullptr : d_num_tasks, n_tasks,
        y_moe, q8_interm, stream, phase);
}

void qwen4_argmax_f32_cuda(
    const float* d_logits,
    int vocab_size,
    int mask_id0,
    int mask_id1,
    int32_t* d_out_idx,
    cudaStream_t,
    int idx_offset)
{
    if (vocab_size <= 0 || !d_logits || !d_out_idx) return;
    const int rel0 = (mask_id0 >= 0) ? (mask_id0 - idx_offset) : -1;
    const int rel1 = (mask_id1 >= 0) ? (mask_id1 - idx_offset) : -1;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = 0; i < vocab_size; ++i) {
        if (i == rel0 || i == rel1) continue;
        if (d_logits[i] > best_v) {
            best_v = d_logits[i];
            best_i = i;
        }
    }
    d_out_idx[0] = best_i + idx_offset;
}

void qwen4_add_mapped_batchM_cuda(float* d_dst, const float* d_src_mapped, int n_floats, cudaStream_t) {
    if (n_floats <= 0 || !d_dst || !d_src_mapped) return;
    for (int i = 0; i < n_floats; ++i) d_dst[i] += d_src_mapped[i];
}

void qwen4_capture_dflash_tap_cuda(const float* d_R, uint16_t* d_tap_dst, int M, int tap_slot, cudaStream_t) {
    if (M <= 0 || !d_R || !d_tap_dst || tap_slot < 0 || tap_slot >= QWEN4_DFLASH2_LAYERS) return;
    using namespace moecher_cpu_q4e;
    for (int m = 0; m < M; ++m) {
        const float* rm = d_R + (size_t)m * Q4E_STREAM_TOTAL;
        uint16_t* dst = d_tap_dst + ((size_t)m * QWEN4_DFLASH2_LAYERS + tap_slot) * Q4E_N_EMBD;
        for (int j = 0; j < Q4E_N_EMBD; ++j) {
            float mean = 0.25f * (rm[0 * Q4E_N_EMBD + j] + rm[1 * Q4E_N_EMBD + j] + rm[2 * Q4E_N_EMBD + j] + rm[3 * Q4E_N_EMBD + j]);
            dst[j] = moecher_cpu::f32_to_u16_bf16(mean);
        }
    }
}

void qwen4_rollback_spec_state_cuda(
    bool has_ple,
    float* d_ple_conv_state,
    const float* d_ckpt_ple_conv,
    const float* d_save_ple_normd,
    float* const* d_gdn_conv_ptrs,
    const float* d_ckpt_gdn_conv_all,
    const float* d_save_gdn_qkv_raw_all,
    float* const* d_gdn_ssm_ptrs,
    const float* d_ckpt_gdn_ssm_all,
    const float* d_save_gdn_qkv_conv_all,
    const float* d_save_gdn_gate_all,
    const float* d_save_gdn_beta_all,
    float* const* d_qsa_tail_ptrs,
    const float* d_ckpt_qsa_tail_all,
    const float* d_save_qsa_idx_raw_all,
    int pos_start,
    int commit_len,
    cudaStream_t)
{
    if (commit_len <= 0 || commit_len > QWEN4_SPEC_MAX_M) return;
    using namespace moecher_cpu_q4e;
    const int K = commit_len;

    if (has_ple && d_ple_conv_state && d_ckpt_ple_conv && d_save_ple_normd) {
        const int keep = Q4E_PLE_HIST - K;
        for (int i = 0; i < Q4E_PLE_HIST; ++i) {
            const float* src = (i < keep)
                ? (d_ckpt_ple_conv + (size_t)(i + K) * Q4E_STREAM_TOTAL)
                : (d_save_ple_normd + (size_t)(i - keep) * Q4E_STREAM_TOTAL);
            std::memcpy(d_ple_conv_state + (size_t)i * Q4E_STREAM_TOTAL, src, Q4E_STREAM_TOTAL * sizeof(float));
        }
    }

    if (d_gdn_conv_ptrs && d_ckpt_gdn_conv_all && d_save_gdn_qkv_raw_all) {
        const int keep = 3 - K;
        for (int g = 0; g < 36; ++g) {
            float* conv = d_gdn_conv_ptrs[g];
            if (!conv) continue;
            const float* ckpt = d_ckpt_gdn_conv_all + (size_t)g * (3 * Q4E_GDN_QKV_DIM);
            const float* raw  = d_save_gdn_qkv_raw_all + (size_t)g * (QWEN4_SPEC_MAX_M * Q4E_GDN_QKV_DIM);
            for (int i = 0; i < 3; ++i) {
                const float* src = (i < keep)
                    ? (ckpt + (size_t)(i + K) * Q4E_GDN_QKV_DIM)
                    : (raw  + (size_t)(i - keep) * Q4E_GDN_QKV_DIM);
                std::memcpy(conv + (size_t)i * Q4E_GDN_QKV_DIM, src, Q4E_GDN_QKV_DIM * sizeof(float));
            }
        }
    }

    if (d_gdn_ssm_ptrs && d_ckpt_gdn_ssm_all && d_save_gdn_qkv_conv_all && d_save_gdn_gate_all && d_save_gdn_beta_all) {
        const size_t ssm_stride  = (size_t)Q4E_GDN_N_V_HEAD * Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM;
        const size_t qkv_stride  = (size_t)QWEN4_SPEC_MAX_M * Q4E_GDN_QKV_DIM;
        const size_t gate_stride = (size_t)QWEN4_SPEC_MAX_M * Q4E_GDN_N_V_HEAD;

        moecher_cpu::cpu_parallel_for_chunks(36, 1, [&](int g0, int g1) {
            alignas(32) float kv_mem[Q4E_GDN_HEAD_DIM];
            alignas(32) float delta[Q4E_GDN_HEAD_DIM];
            for (int g = g0; g < g1; ++g) {
                float* ssm_base = d_gdn_ssm_ptrs[g];
                if (!ssm_base) continue;
                std::memcpy(ssm_base, d_ckpt_gdn_ssm_all + (size_t)g * ssm_stride, ssm_stride * sizeof(float));

                const float* qkv_base  = d_save_gdn_qkv_conv_all + (size_t)g * qkv_stride;
                const float* gate_base = d_save_gdn_gate_all     + (size_t)g * gate_stride;
                const float* beta_base = d_save_gdn_beta_all     + (size_t)g * gate_stride;

                for (int h = 0; h < Q4E_GDN_N_V_HEAD; ++h) {
                    const int qk_h = h % Q4E_GDN_N_K_HEAD;
                    float* S = ssm_base + (size_t)h * (Q4E_GDN_HEAD_DIM * Q4E_GDN_HEAD_DIM);
                    for (int m = 0; m < K; ++m) {
                        const float* qkv_m = qkv_base + (size_t)m * Q4E_GDN_QKV_DIM;
                        const float* k_ptr = qkv_m + Q4E_GDN_QK_DIM + qk_h * Q4E_GDN_HEAD_DIM;
                        const float* v_ptr = qkv_m + 2 * Q4E_GDN_QK_DIM + h * Q4E_GDN_HEAD_DIM;
                        const float decay  = std::exp(gate_base[(size_t)m * Q4E_GDN_N_V_HEAD + h]);
                        const float b_val  = beta_base[(size_t)m * Q4E_GDN_N_V_HEAD + h];

                        std::memset(kv_mem, 0, sizeof(kv_mem));
                        __m256 v_decay = _mm256_set1_ps(decay);
                        for (int i = 0; i < Q4E_GDN_HEAD_DIM; ++i) {
                            float* Si = S + (size_t)i * Q4E_GDN_HEAD_DIM;
                            __m256 vk = _mm256_set1_ps(k_ptr[i]);
                            for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                                __m256 sd = _mm256_mul_ps(_mm256_loadu_ps(Si + j), v_decay);
                                _mm256_storeu_ps(Si + j, sd);
                                _mm256_store_ps(kv_mem + j, _mm256_fmadd_ps(sd, vk, _mm256_load_ps(kv_mem + j)));
                            }
                        }
                        __m256 v_beta = _mm256_set1_ps(b_val);
                        for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                            _mm256_store_ps(delta + j, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_ptr + j), _mm256_load_ps(kv_mem + j)), v_beta));
                        }
                        for (int i = 0; i < Q4E_GDN_HEAD_DIM; ++i) {
                            float* Si = S + (size_t)i * Q4E_GDN_HEAD_DIM;
                            __m256 vk = _mm256_set1_ps(k_ptr[i]);
                            for (int j = 0; j < Q4E_GDN_HEAD_DIM; j += 8) {
                                _mm256_storeu_ps(Si + j, _mm256_fmadd_ps(vk, _mm256_load_ps(delta + j), _mm256_loadu_ps(Si + j)));
                            }
                        }
                    }
                }
            }
        });
    }

    if (d_qsa_tail_ptrs && d_ckpt_qsa_tail_all && d_save_qsa_idx_raw_all) {
        for (int q_idx = 0; q_idx < 12; ++q_idx) {
            float* tail = d_qsa_tail_ptrs[q_idx];
            if (!tail) continue;
            const float* ck  = d_ckpt_qsa_tail_all    + (size_t)q_idx * (4 * Q4E_QSA_IDX_DIM);
            const float* raw = d_save_qsa_idx_raw_all + (size_t)q_idx * (QWEN4_SPEC_MAX_M * Q4E_QSA_IDX_DIM);
            std::memcpy(tail, ck, 4 * Q4E_QSA_IDX_DIM * sizeof(float));
            for (int step = 0; step < K; ++step) {
                int slot = (pos_start + step) & 3;
                std::memcpy(tail + (size_t)slot * Q4E_QSA_IDX_DIM, raw + (size_t)step * Q4E_QSA_IDX_DIM, Q4E_QSA_IDX_DIM * sizeof(float));
            }
        }
    }
}

void qwen4_spec_topk64_lse_batchM_cuda(
    const float* d_logits_batch,
    int vocab_size,
    int M,
    int mask_id0,
    int mask_id1,
    int mask_id2,
    int mask_id3,
    float* d_scratch_tmp,
    float* d_out_vals,
    int32_t* d_out_ids,
    float* d_out_max,
    float* d_out_sum_exp,
    float inv_temp,
    cudaStream_t)
{
    (void)d_scratch_tmp;
    if (M <= 0 || vocab_size <= 0 || !d_logits_batch || !d_out_vals || !d_out_ids) return;

    moecher_cpu::cpu_parallel_for_chunks(M, 1, [&](int m0, int m1) {
        struct Pair { float v; int id; };
        for (int m = m0; m < m1; ++m) {
            const float* row = d_logits_batch + (size_t)m * vocab_size;
            if (inv_temp <= 0.0f) {
                float bv = -1e30f;
                int   bi = 0;
                for (int i = 0; i < vocab_size; ++i) {
                    if (i == mask_id0 || i == mask_id1 || i == mask_id2 || i == mask_id3) continue;
                    float v = row[i];
                    if (v > bv) { bv = v; bi = i; }
                }
                d_out_vals[(size_t)m * 64] = bv;
                d_out_ids[(size_t)m * 64]  = bi;
                continue;
            }

            float g_max = -1e30f;
            Pair heap[64];
            int h_sz = 0;
            auto worse = [](const Pair& a, const Pair& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            };

            for (int i = 0; i < vocab_size; ++i) {
                if (i == mask_id0 || i == mask_id1 || i == mask_id2 || i == mask_id3) continue;
                float v = row[i];
                if (v > g_max) g_max = v;
                if (h_sz < 64) {
                    heap[h_sz++] = {v, i};
                    if (h_sz == 64) std::make_heap(heap, heap + 64, worse);
                } else if (v > heap[0].v) {
                    std::pop_heap(heap, heap + 64, worse);
                    heap[63] = {v, i};
                    std::push_heap(heap, heap + 64, worse);
                }
            }

            std::sort(heap, heap + h_sz, worse);
            for (int k = 0; k < h_sz; ++k) {
                d_out_vals[(size_t)m * 64 + k] = heap[k].v;
                d_out_ids[(size_t)m * 64 + k]  = heap[k].id;
            }
            for (int k = h_sz; k < 64; ++k) {
                d_out_vals[(size_t)m * 64 + k] = -1e30f;
                d_out_ids[(size_t)m * 64 + k]  = 0;
            }

            if (d_out_max && d_out_sum_exp) {
                double sum_e = 0.0;
                for (int i = 0; i < vocab_size; ++i) {
                    if (i == mask_id0 || i == mask_id1 || i == mask_id2 || i == mask_id3) continue;
                    sum_e += std::exp((double)(row[i] - g_max) * (double)inv_temp);
                }
                d_out_max[m]     = g_max;
                d_out_sum_exp[m] = (float)sum_e;
            }
        }
    });
}

void qwen4_dflash2_append_kv_cuda(
    const uint16_t* d_taps,
    int pos_start,
    int N_toks,
    const void* d_fc_w,
    const float* d_hidden_norm_w,
    const Qwen4DFlash2LayerDevice* h_layers,
    float* d_work_f32,
    void* d_work_q8,
    float eps,
    cudaStream_t stream)
{
    if (N_toks <= 0 || !d_taps || !d_fc_w || !d_hidden_norm_w || !h_layers) return;
    using namespace moecher_cpu_q4e;

    for (int m0 = 0; m0 < N_toks; m0 += 64) {
        const int sub_n = std::min(N_toks - m0, 64);
        const uint16_t* taps_sub = d_taps + (size_t)m0 * (5 * Q4E_DF2_HIDDEN);
        float* d_ctx_h  = d_work_f32;
        float* d_kv_tmp = d_ctx_h + (size_t)sub_n * Q4E_DF2_HIDDEN;

        moecher_cpu::quantize_bf16_to_q8_1_row(taps_sub, static_cast<moecher::cpu_moe::block_q8_1*>(d_work_q8), sub_n * 5 * Q4E_DF2_HIDDEN);
        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, d_fc_w, nullptr, d_work_q8, d_ctx_h, sub_n, Q4E_DF2_HIDDEN, 5 * Q4E_DF2_HIDDEN, stream, false);
        q4e_dflash2_rmsnorm_2560_cpu(d_ctx_h, d_hidden_norm_w, d_ctx_h, d_work_q8, sub_n, eps);

        const size_t k_proj_bytes = (size_t)Q4E_DF2_KV_DIM * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, Q4E_DF2_HIDDEN);
        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            const auto& lw = h_layers[l];
            const bool contig_kv = (lw.d_v_proj == nullptr) || ((const uint8_t*)lw.d_v_proj == (const uint8_t*)lw.d_k_proj + k_proj_bytes);
            float* v_ptr = nullptr;
            if (contig_kv) {
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_k_proj, d_ctx_h, d_work_q8, d_kv_tmp, sub_n, 2 * Q4E_DF2_KV_DIM, Q4E_DF2_HIDDEN, stream, false);
            } else {
                v_ptr = d_kv_tmp + (size_t)sub_n * Q4E_DF2_KV_DIM;
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_k_proj, d_ctx_h, d_work_q8, d_kv_tmp, sub_n, Q4E_DF2_KV_DIM, Q4E_DF2_HIDDEN, stream, false);
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_v_proj, d_ctx_h, d_work_q8, v_ptr,    sub_n, Q4E_DF2_KV_DIM, Q4E_DF2_HIDDEN, stream, false);
            }

            float kh_vec[Q4E_DF2_HEAD_DIM];
            for (int m = 0; m < sub_n; ++m) {
                const int pos  = pos_start + m0 + m;
                const int slot = pos & (QWEN4_DFLASH2_KV_RING - 1);
                for (int kh = 0; kh < Q4E_DF2_KV_HEADS; ++kh) {
                    const float* k_src = contig_kv
                        ? (d_kv_tmp + (size_t)m * (2 * Q4E_DF2_KV_DIM) + kh * Q4E_DF2_HEAD_DIM)
                        : (d_kv_tmp + (size_t)m * Q4E_DF2_KV_DIM + kh * Q4E_DF2_HEAD_DIM);
                    const float* v_src = contig_kv
                        ? (d_kv_tmp + (size_t)m * (2 * Q4E_DF2_KV_DIM) + Q4E_DF2_KV_DIM + kh * Q4E_DF2_HEAD_DIM)
                        : (v_ptr    + (size_t)m * Q4E_DF2_KV_DIM + kh * Q4E_DF2_HEAD_DIM);

                    float ss = moecher_cpu::dot_f32_avx2(k_src, k_src, Q4E_DF2_HEAD_DIM);
                    float rstd = 1.0f / std::sqrt(ss / (float)Q4E_DF2_HEAD_DIM + eps);
                    for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) kh_vec[d] = k_src[d] * rstd * lw.d_k_norm[d];
                    q4e_rope_neox_inplace(kh_vec, Q4E_DF2_HEAD_DIM, pos, Q4E_DF2_THETA);

                    const size_t dst_off = (size_t)slot * Q4E_DF2_KV_DIM + kh * Q4E_DF2_HEAD_DIM;
                    moecher_cpu::f32_to_bf16_vec(kh_vec, lw.d_k_cache + dst_off, Q4E_DF2_HEAD_DIM);
                    moecher_cpu::f32_to_bf16_vec(v_src,  lw.d_v_cache + dst_off, Q4E_DF2_HEAD_DIM);
                }
            }
        }
    }
}

void qwen4_dflash2_propose_block_cuda(
    int32_t embd_type,
    const void* d_anchor_embd_row,
    const void* d_mask_embd_row,
    int anchor_token_id,
    int pos_start,
    const Qwen4DFlash2LayerDevice* h_layers,
    const float* d_final_norm_w,
    int32_t target_out_type,
    const void* d_target_out_w,
    int vocab_size,
    const void* d_sel_hidden_proj_w,
    const void* d_sel_pred_codebook_q4,
    const void* d_sel_succ_codebook_q4,
    float temperature,
    float top_p,
    float min_p,
    float draft_conf,
    int max_drafts,
    bool greedy,
    const float* d_uniforms_7,
    float* d_logits_work,
    float* d_work_f32,
    void* d_work_q8,
    int32_t* d_out_tokens_7,
    int32_t* d_out_num_drafts,
    int32_t* d_out_cand_ids_7x16,
    float* d_out_q_probs_7x16,
    float eps,
    cudaStream_t stream)
{
    using namespace moecher_cpu_q4e;
    constexpr int B = QWEN4_DFLASH2_BLOCK; // 8
    constexpr int G = QWEN4_DFLASH2_GAMMA; // 7

    float*    d_h          = d_work_f32;
    float*    d_x_norm     = d_h          + B * Q4E_DF2_HIDDEN;
    float*    d_x_conv     = d_x_norm     + B * Q4E_DF2_HIDDEN;
    float*    d_conv_coef  = d_x_conv     + B * Q4E_DF2_HIDDEN;
    float*    d_buf_a      = d_conv_coef  + B * 640;
    float*    d_buf_b      = d_buf_a      + B * (2 * Q4E_DF2_INTER);
    float*    d_buf_c      = d_buf_b      + B * Q4E_DF2_Q_DIM;
    uint16_t* d_k_blk      = (uint16_t*)(d_buf_c + B * Q4E_DF2_Q_DIM);
    uint16_t* d_v_blk      = d_k_blk      + B * Q4E_DF2_KV_DIM;
    float*    d_pred_hs    = (float*)(d_v_blk + B * Q4E_DF2_KV_DIM);
    float*    d_sel_h      = d_pred_hs    + G * Q4E_DF2_HIDDEN;
    float*    d_part_vals  = d_sel_h      + G * QWEN4_DFLASH2_RANK;
    int32_t*  d_part_ids   = (int32_t*)(d_part_vals + G * 64 * 16);
    float*    d_unary_vals = (float*)(d_part_ids + G * 64 * 16);
    int32_t*  d_cand_ids   = (int32_t*)(d_unary_vals + G * 16);

    // 1. Dequantize [anchor, mask x 7] -> d_h[8, 2560]
    qwen4_embed_to_hc_cuda(embd_type, d_anchor_embd_row, 0, d_h,                  Q4E_DF2_HIDDEN, 1, stream);
    qwen4_embed_to_hc_cuda(embd_type, d_mask_embd_row,   0, d_h + Q4E_DF2_HIDDEN, Q4E_DF2_HIDDEN, 7, stream);

    // 2. 5 DFlash2 Block-Diffusion Layers (bidirectional within 8-token block + sliding 2048 context)
    q4e_dflash2_rmsnorm_2560_cpu(d_h, h_layers[0].d_input_ln, d_x_norm, d_work_q8, B, eps);

    for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
        const auto& lw = h_layers[l];

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_attn_conv_proj, d_x_norm, d_work_q8, d_conv_coef, B, 640, Q4E_DF2_HIDDEN, stream, false);
        q4e_dflash2_grouped_conv_cpu(d_x_norm, d_conv_coef, lw.d_attn_conv_base, d_x_conv, nullptr, nullptr, d_work_q8, 0, eps);

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_qkv_proj, d_x_conv, d_work_q8, d_buf_a, B, Q4E_DF2_QKV_DIM, Q4E_DF2_HIDDEN, stream, false);

        for (int m = 0; m < B; ++m) {
            const int pos = pos_start + m;
            const float* row = d_buf_a + (size_t)m * Q4E_DF2_QKV_DIM;
            for (int qh = 0; qh < Q4E_DF2_Q_HEADS; ++qh) {
                const float* qs = row + qh * Q4E_DF2_HEAD_DIM;
                float* qd = d_buf_b + ((size_t)m * Q4E_DF2_Q_HEADS + qh) * Q4E_DF2_HEAD_DIM;
                float ss = moecher_cpu::dot_f32_avx2(qs, qs, Q4E_DF2_HEAD_DIM);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_DF2_HEAD_DIM + eps);
                for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) qd[d] = qs[d] * rstd * lw.d_q_norm[d];
                q4e_rope_neox_inplace(qd, Q4E_DF2_HEAD_DIM, pos, Q4E_DF2_THETA);
            }
            for (int kh = 0; kh < Q4E_DF2_KV_HEADS; ++kh) {
                const float* ks = row + Q4E_DF2_Q_DIM + kh * Q4E_DF2_HEAD_DIM;
                const float* vs = row + Q4E_DF2_Q_DIM + Q4E_DF2_KV_DIM + kh * Q4E_DF2_HEAD_DIM;
                float kv_tmp[Q4E_DF2_HEAD_DIM];
                float ss = moecher_cpu::dot_f32_avx2(ks, ks, Q4E_DF2_HEAD_DIM);
                float rstd = 1.0f / std::sqrt(ss / (float)Q4E_DF2_HEAD_DIM + eps);
                for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) kv_tmp[d] = ks[d] * rstd * lw.d_k_norm[d];
                q4e_rope_neox_inplace(kv_tmp, Q4E_DF2_HEAD_DIM, pos, Q4E_DF2_THETA);

                const size_t off = ((size_t)m * Q4E_DF2_KV_HEADS + kh) * Q4E_DF2_HEAD_DIM;
                moecher_cpu::f32_to_bf16_vec(kv_tmp, d_k_blk + off, Q4E_DF2_HEAD_DIM);
                moecher_cpu::f32_to_bf16_vec(vs,     d_v_blk + off, Q4E_DF2_HEAD_DIM);
            }
        }

        // Parallel Block Attention across (B=8 * KV_HEADS=8) = 64 head-groups!
        moecher_cpu::cpu_parallel_for_chunks(B * Q4E_DF2_KV_HEADS, 1, [&](int w0, int w1) {
            constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
            float q_s[4][Q4E_DF2_HEAD_DIM];
            float acc[4][Q4E_DF2_HEAD_DIM];
            for (int wid = w0; wid < w1; ++wid) {
                const int m_tok = wid / Q4E_DF2_KV_HEADS;
                const int kv_h  = wid % Q4E_DF2_KV_HEADS;
                const int h_base = kv_h * 4;
                const int q_pos  = pos_start + m_tok;
                const int ctx_start = (q_pos > 2047) ? (q_pos - 2047) : 0;
                const int n_ctx   = (pos_start > ctx_start) ? (pos_start - ctx_start) : 0;
                const int n_total = n_ctx + B;

                for (int qh = 0; qh < 4; ++qh) {
                    const float* q_src = d_buf_b + ((size_t)m_tok * Q4E_DF2_Q_HEADS + (h_base + qh)) * Q4E_DF2_HEAD_DIM;
                    for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) q_s[qh][d] = q_src[d] * SCALE;
                }
                std::memset(acc, 0, sizeof(acc));
                float m_w[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int s = 0; s < n_total; ++s) {
                    const uint16_t* kp = nullptr;
                    const uint16_t* vp = nullptr;
                    if (s < n_ctx) {
                        int slot = (ctx_start + s) & (QWEN4_DFLASH2_KV_RING - 1);
                        size_t off = ((size_t)slot * Q4E_DF2_KV_HEADS + kv_h) * Q4E_DF2_HEAD_DIM;
                        kp = lw.d_k_cache + off;
                        vp = lw.d_v_cache + off;
                    } else {
                        size_t off = ((size_t)(s - n_ctx) * Q4E_DF2_KV_HEADS + kv_h) * Q4E_DF2_HEAD_DIM;
                        kp = d_k_blk + off;
                        vp = d_v_blk + off;
                    }

                    for (int qh = 0; qh < 4; ++qh) {
                        float score = moecher_cpu::dot_bf16_f32_avx2(kp, q_s[qh], Q4E_DF2_HEAD_DIM);
                        if (score > m_w[qh]) {
                            float alpha = std::exp(m_w[qh] - score);
                            m_w[qh] = score;
                            l_w[qh] = l_w[qh] * alpha + 1.0f;
                            for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) acc[qh][d] = acc[qh][d] * alpha + moecher_cpu::u16_bf16_to_f32(vp[d]);
                        } else if (score > m_w[qh] - 20.0f) {
                            float pr = std::exp(score - m_w[qh]);
                            l_w[qh] += pr;
                            for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) acc[qh][d] += pr * moecher_cpu::u16_bf16_to_f32(vp[d]);
                        }
                    }
                }

                for (int qh = 0; qh < 4; ++qh) {
                    const float inv_l = (l_w[qh] > 0.0f) ? (1.0f / l_w[qh]) : 0.0f;
                    float* dst = d_buf_c + ((size_t)m_tok * Q4E_DF2_Q_HEADS + (h_base + qh)) * Q4E_DF2_HEAD_DIM;
                    for (int d = 0; d < Q4E_DF2_HEAD_DIM; ++d) dst[d] = acc[qh][d] * inv_l;
                }
            }
        });

        qwen4_quantize_q8_1_cuda(d_buf_c, d_work_q8, B * Q4E_DF2_Q_DIM, stream);
        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_o_proj, d_buf_c, d_work_q8, d_buf_a, B, Q4E_DF2_HIDDEN, Q4E_DF2_Q_DIM, stream, false);
        q4e_dflash2_grouped_conv_cpu(d_buf_a, d_conv_coef, lw.d_attn_conv_base, d_h, lw.d_post_attn_ln, d_x_norm, d_work_q8, 1, eps);

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_mlp_conv_proj, d_x_norm, d_work_q8, d_conv_coef, B, 640, Q4E_DF2_HIDDEN, stream, false);
        q4e_dflash2_grouped_conv_cpu(d_x_norm, d_conv_coef, lw.d_mlp_conv_base, d_x_conv, nullptr, nullptr, d_work_q8, 0, eps);

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_gate_up_proj, d_x_conv, d_work_q8, d_buf_a, B, 2 * Q4E_DF2_INTER, Q4E_DF2_HIDDEN, stream, false);
        for (int m = 0; m < B; ++m) {
            float* row = d_buf_a + (size_t)m * (2 * Q4E_DF2_INTER);
            for (int j = 0; j < Q4E_DF2_INTER; ++j) {
                float g = row[j];
                row[j] = (g / (1.0f + std::exp(-g))) * row[Q4E_DF2_INTER + j];
            }
            moecher_cpu::quantize_f32_to_q8_1_row(row, static_cast<moecher::cpu_moe::block_q8_1*>(d_work_q8) + (size_t)m * (Q4E_DF2_INTER / 32), Q4E_DF2_INTER);
        }
        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_down_proj, nullptr, d_work_q8, d_buf_b, B, Q4E_DF2_HIDDEN, Q4E_DF2_INTER, stream, false);

        const float* next_ln = (l + 1 < QWEN4_DFLASH2_LAYERS) ? h_layers[l + 1].d_input_ln : nullptr;
        q4e_dflash2_grouped_conv_cpu(d_buf_b, d_conv_coef, lw.d_mlp_conv_base, d_h, next_ln, next_ln ? d_x_norm : nullptr, next_ln ? d_work_q8 : nullptr, 1, eps);
    }

    // 3. Final RMSNorm on draft slots 1..eff_g + Target LM Head + Top-16 Candidate Extraction
    const int eff_g = (max_drafts > 0 && max_drafts <= G) ? max_drafts : G;
    q4e_dflash2_rmsnorm_2560_cpu(d_h + Q4E_DF2_HIDDEN, d_final_norm_w, d_pred_hs, d_work_q8, eff_g, eps);
    qwen4_project_batchM_cuda(target_out_type, d_target_out_w, d_pred_hs, d_work_q8, d_logits_work, eff_g, vocab_size, Q4E_DF2_HIDDEN, stream, false);

    moecher_cpu::cpu_parallel_for_chunks(eff_g, 1, [&](int e0, int e1) {
        struct Pair { float v; int id; };
        auto worse = [](const Pair& a, const Pair& b) {
            return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
        };
        for (int e = e0; e < e1; ++e) {
            const float* row = d_logits_work + (size_t)e * vocab_size;
            Pair heap[16];
            int h_sz = 0;
            for (int i = 0; i < vocab_size; ++i) {
                float v = row[i];
                if (h_sz < 16) {
                    heap[h_sz++] = {v, i};
                    if (h_sz == 16) std::make_heap(heap, heap + 16, worse);
                } else if (v > heap[0].v) {
                    std::pop_heap(heap, heap + 16, worse);
                    heap[15] = {v, i};
                    std::push_heap(heap, heap + 16, worse);
                }
            }
            std::sort(heap, heap + h_sz, worse);
            for (int k = 0; k < h_sz; ++k) {
                d_unary_vals[e * 16 + k] = heap[k].v;
                d_cand_ids[e * 16 + k]   = heap[k].id;
            }
            for (int k = h_sz; k < 16; ++k) {
                d_unary_vals[e * 16 + k] = -1e30f;
                d_cand_ids[e * 16 + k]   = 0;
            }
        }
    });

    if (d_out_cand_ids_7x16) {
        std::memcpy(d_out_cand_ids_7x16, d_cand_ids, (size_t)eff_g * 16 * sizeof(int32_t));
    }

    // 4. CandidateSelector Hidden Projection + 16x16 Q4_0 Lattice Walk
    qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, d_sel_hidden_proj_w, d_pred_hs, d_work_q8, d_sel_h, eff_g, QWEN4_DFLASH2_RANK, Q4E_DF2_HIDDEN, stream, false);

    constexpr size_t CODEBOOK_ROW_BYTES = 8 * 18; // 256 / 32 * 18 = 144 bytes
    const uint8_t* pred_cb = (const uint8_t*)d_sel_pred_codebook_q4;
    const uint8_t* succ_cb = (const uint8_t*)d_sel_succ_codebook_q4;

    float s_scores[7][256];
    float pred_h[16][QWEN4_DFLASH2_RANK];
    float succ_v[16][QWEN4_DFLASH2_RANK];

    for (int e = 0; e < eff_g; ++e) {
        const float* he = d_sel_h + (size_t)e * QWEN4_DFLASH2_RANK;
        const int n_p = (e == 0) ? 1 : 16;
        for (int p = 0; p < n_p; ++p) {
            int pred_id = (e == 0) ? anchor_token_id : d_cand_ids[(e - 1) * 16 + p];
            if ((uint32_t)pred_id >= (uint32_t)vocab_size) pred_id = 0;
            const uint8_t* prow = pred_cb + (size_t)pred_id * CODEBOOK_ROW_BYTES;
            for (int r = 0; r < QWEN4_DFLASH2_RANK; ++r) pred_h[p][r] = q4e_dequant_q4_0_elem(prow, r) * he[r];
        }
        for (int c = 0; c < 16; ++c) {
            int succ_id = d_cand_ids[e * 16 + c];
            if ((uint32_t)succ_id >= (uint32_t)vocab_size) succ_id = 0;
            const uint8_t* srow = succ_cb + (size_t)succ_id * CODEBOOK_ROW_BYTES;
            for (int r = 0; r < QWEN4_DFLASH2_RANK; ++r) succ_v[c][r] = q4e_dequant_q4_0_elem(srow, r);
        }
        for (int p = 0; p < 16; ++p) {
            for (int c = 0; c < 16; ++c) {
                float dot = (e == 0 && p > 0) ? 0.0f : moecher_cpu::dot_f32_avx2(pred_h[p], succ_v[c], QWEN4_DFLASH2_RANK);
                s_scores[e][p * 16 + c] = d_unary_vals[e * 16 + c] + dot;
            }
        }
    }

    const float inv_t     = (!greedy && temperature > 1e-5f) ? (1.0f / temperature) : 1.0f;
    const float eff_top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 0.95f;
    const float eff_min_p = (min_p > 0.0f) ? min_p : 0.0f;
    float chain_conf = 1.0f;
    int   cur_p      = 0;
    int   num_drafts = 0;

    for (int e = 0; e < eff_g; ++e) {
        const float* sc = &s_scores[e][cur_p * 16];
        float max_s = sc[0];
        for (int j = 1; j < 16; ++j) max_s = std::max(max_s, sc[j]);
        float sum_t1 = 0.0f;
        for (int j = 0; j < 16; ++j) sum_t1 += std::exp(sc[j] - max_s);
        chain_conf *= (sum_t1 > 0.0f) ? (1.0f / sum_t1) : 1.0f;

        int chosen_c = 0;
        if (greedy) {
            float best_s = sc[0];
            for (int j = 1; j < 16; ++j) {
                if (sc[j] > best_s) { best_s = sc[j]; chosen_c = j; }
            }
            float min_g_conf = (e == 0) ? (draft_conf * 0.55f) : (draft_conf * 0.85f);
            if (draft_conf > 0.0f && chain_conf < min_g_conf) break;
            if (d_out_q_probs_7x16) {
                for (int j = 0; j < 16; ++j) d_out_q_probs_7x16[e * 16 + j] = (j == chosen_c) ? 1.0f : 0.0f;
            }
        } else {
            float min_conf = (e == 0) ? (draft_conf * 0.65f) : draft_conf;
            if (draft_conf > 0.0f && chain_conf < min_conf) break;

            float raw_p[16];
            float sum_p = 0.0f;
            for (int j = 0; j < 16; ++j) {
                raw_p[j] = std::exp((sc[j] - max_s) * inv_t);
                sum_p += raw_p[j];
            }
            float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / 16.0f);
            int ord[16];
            for (int j = 0; j < 16; ++j) { raw_p[j] *= inv_sum; ord[j] = j; }
            std::sort(ord, ord + 16, [&](int a, int b) { return raw_p[a] > raw_p[b]; });

            float probs[16] = {0.0f};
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
            float u = d_uniforms_7 ? d_uniforms_7[e] : 0.5f;
            float cdf = 0.0f;
            chosen_c = ord[0];
            bool picked = false;
            for (int j = 0; j < 16; ++j) {
                probs[j] *= inv_keep;
                if (d_out_q_probs_7x16) d_out_q_probs_7x16[e * 16 + j] = probs[j];
                cdf += probs[j];
                if (!picked && probs[j] > 0.0f && u <= cdf) {
                    chosen_c = j;
                    picked = true;
                }
            }
        }
        d_out_tokens_7[e] = d_cand_ids[e * 16 + chosen_c];
        cur_p = chosen_c;
        num_drafts = e + 1;
    }
    if (d_out_num_drafts) *d_out_num_drafts = num_drafts;
}

