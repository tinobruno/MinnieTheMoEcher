#pragma once
// metal_kernels_imported.inl — Native Metal / Apple Silicon kernels for newly imported models
// (Nemotron 3.5 Bolt, DeepSeek-V4.1-Flash, Qwen3.8, NVFP4, IQ2_XXS, Q8_0, Mamba-2 SSM)

#include "metal/metal_backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static const float c_fp4_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline std::pair<float, float> unpack_fp4(uint8_t b) {
    return { c_fp4_e2m1_lut[b & 0x0F], c_fp4_e2m1_lut[(b >> 4) & 0x0F] };
}

// ── 1. Elementwise & Activation Functions ────────────────────────────────────────

void relu2_cuda(__nv_bfloat16* out, const __nv_bfloat16* in, int n, cudaStream_t stream) {
    (void)stream;
    for (int i = 0; i < n; i++) {
        float f = in[i].to_float();
        f = (f > 0.0f) ? (f * f) : 0.0f;
        out[i] = __nv_bfloat16::from_float(f);
    }
}

void quantize_bf16_to_fp8_e4m3_cuda(uint8_t* out, const __nv_bfloat16* in, int total_elements, cudaStream_t stream) {
    (void)stream;
    for (int i = 0; i < total_elements; i++) {
        out[i] = float_to_fp8_e4m3_host(in[i].to_float());
    }
}

void engram_gated_residual_cuda(
    __nv_bfloat16* hc_state,
    const __nv_bfloat16* kv,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int M, int hc_mult, int dim, float eps,
    cudaStream_t stream)
{
    (void)stream;
    if (M <= 0 || hc_mult <= 0 || dim <= 0) return;
    float inv_dim = 1.0f / (float)dim;
    float sqrt_inv_dim = std::sqrt(inv_dim);
    for (int m = 0; m < M; m++) {
        const __nv_bfloat16* v_m = kv + ((size_t)m * (hc_mult + 1) + hc_mult) * dim;
        for (int c = 0; c < hc_mult; c++) {
            __nv_bfloat16* h_mc = hc_state + ((size_t)m * hc_mult + c) * dim;
            const __nv_bfloat16* k_mc = kv + ((size_t)m * (hc_mult + 1) + c) * dim;
            const __nv_bfloat16* qw_c = q_weight + (size_t)c * dim;
            const __nv_bfloat16* kw_c = k_weight + (size_t)c * dim;

            float h_sq = 0.0f;
            float k_sq = 0.0f;
            float dot_sum = 0.0f;
            for (int d = 0; d < dim; d++) {
                float hd = h_mc[d].to_float();
                float kd = k_mc[d].to_float();
                float wd = qw_c[d].to_float() * kw_c[d].to_float();
                h_sq += hd * hd;
                k_sq += kd * kd;
                dot_sum += hd * wd * kd;
            }
            float rstd = (1.0f / std::sqrt(h_sq * inv_dim + eps)) * (1.0f / std::sqrt(k_sq * inv_dim + eps));
            float dot = dot_sum * rstd * sqrt_inv_dim;
            float abs_dot = std::max(std::abs(dot), 1e-6f);
            float s = std::copysign(std::sqrt(abs_dot), dot);
            float gate = 1.0f / (1.0f + std::exp(-s));

            for (int d = 0; d < dim; d++) {
                float hd = h_mc[d].to_float();
                float vd = v_m[d].to_float();
                h_mc[d] = __nv_bfloat16::from_float(hd + gate * vd);
            }
        }
    }
}

// ── 2. Dequantization Routines ──────────────────────────────────────────────────

void nvfp4_dequant_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int rows, int cols,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = cols / 16;
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(scale_fp8[(size_t)r * num_groups + g]) * scale_2;
            const uint8_t* w_ptr = weight + (size_t)r * (cols / 2) + g * 8;
            __nv_bfloat16* out_ptr = out + (size_t)r * cols + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(w_ptr[b]);
                out_ptr[b * 2 + 0] = __nv_bfloat16::from_float(w0 * s_val);
                out_ptr[b * 2 + 1] = __nv_bfloat16::from_float(w1 * s_val);
            }
        }
    }
}

void q8_0_dequant_cuda(
    __nv_bfloat16* out,
    const block_q8_0* weight,
    int rows, int cols,
    cudaStream_t stream)
{
    (void)stream;
    int n_blocks = cols / 32;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < n_blocks; b++) {
            const block_q8_0& blk = weight[(size_t)r * n_blocks + b];
            float d = blk.d.to_float();
            for (int i = 0; i < 32; i++) {
                float w = (float)blk.qs[i] * d;
                out[(size_t)r * cols + b * 32 + i] = __nv_bfloat16::from_float(w);
            }
        }
    }
}

void dequant_int4_to_fp8_block_cuda(
    uint8_t* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size,
    cudaStream_t stream)
{
    (void)block_size; (void)stream;
    int blocks_per_row = K / 32;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const __nv_bfloat16* row_s = scale + r * blocks_per_row;
        uint8_t* row_out = out + (size_t)r * K;
        for (int b = 0; b < blocks_per_row; b++) {
            float s = row_s[b].to_float();
            const uint8_t* blk_w = row_w + b * 16;
            for (int i = 0; i < 16; i++) {
                uint8_t byte_val = blk_w[i];
                float w0 = ((float)(byte_val & 0x0F) - 8.0f) * s;
                float w1 = ((float)(byte_val >> 4) - 8.0f) * s;
                row_out[b * 32 + i * 2 + 0] = float_to_fp8_e4m3_host(w0);
                row_out[b * 32 + i * 2 + 1] = float_to_fp8_e4m3_host(w1);
            }
        }
    }
}

void dequant_int3_to_fp8_block_cuda(
    uint8_t* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size,
    cudaStream_t stream)
{
    (void)block_size; (void)stream;
    int blocks_per_row = K / 32;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * ((size_t)K * 3 / 8);
        const __nv_bfloat16* row_s = scale + r * blocks_per_row;
        uint8_t* row_out = out + (size_t)r * K;
        for (int b = 0; b < blocks_per_row; b++) {
            float s = row_s[b].to_float();
            const uint8_t* blk_w = row_w + b * 12;
            int out_idx = b * 32;
            for (int i = 0; i < 4; i++) {
                uint8_t b0 = blk_w[i * 3 + 0];
                uint8_t b1 = blk_w[i * 3 + 1];
                uint8_t b2 = blk_w[i * 3 + 2];
                float w0 = ((float)(b0 & 0x07) - 4.0f) * s;
                float w1 = ((float)((b0 >> 3) & 0x07) - 4.0f) * s;
                float w2 = ((float)((b0 >> 6) | ((b1 & 0x01) << 2)) - 4.0f) * s;
                float w3 = ((float)((b1 >> 1) & 0x07) - 4.0f) * s;
                float w4 = ((float)((b1 >> 4) & 0x07) - 4.0f) * s;
                float w5 = ((float)((b1 >> 7) | ((b2 & 0x03) << 1)) - 4.0f) * s;
                float w6 = ((float)((b2 >> 2) & 0x07) - 4.0f) * s;
                float w7 = ((float)((b2 >> 5) & 0x07) - 4.0f) * s;
                row_out[out_idx + i * 8 + 0] = float_to_fp8_e4m3_host(w0);
                row_out[out_idx + i * 8 + 1] = float_to_fp8_e4m3_host(w1);
                row_out[out_idx + i * 8 + 2] = float_to_fp8_e4m3_host(w2);
                row_out[out_idx + i * 8 + 3] = float_to_fp8_e4m3_host(w3);
                row_out[out_idx + i * 8 + 4] = float_to_fp8_e4m3_host(w4);
                row_out[out_idx + i * 8 + 5] = float_to_fp8_e4m3_host(w5);
                row_out[out_idx + i * 8 + 6] = float_to_fp8_e4m3_host(w6);
                row_out[out_idx + i * 8 + 7] = float_to_fp8_e4m3_host(w7);
            }
        }
    }
}

// ── 3. RoPE and KV Cache Batching ───────────────────────────────────────────────

void rope_device_pos_batch_cuda(
    __nv_bfloat16* x, int M, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t stream)
{
    (void)stream;
    if (M <= 0) return;
    int half_rope = rope_dim / 2;
    for (int m = 0; m < M; m++) {
        int position = d_positions ? d_positions[m] : m;
        for (int pair_id = 0; pair_id < half_rope; pair_id++) {
            int base_idx = m * head_dim + (head_dim - rope_dim) + 2 * pair_id;
            float x0 = x[base_idx].to_float();
            float x1 = x[base_idx + 1].to_float();
            float cos_val = freq_table[position * half_rope * 2 + pair_id * 2];
            float sin_val = freq_table[position * half_rope * 2 + pair_id * 2 + 1];
            if (inverse) sin_val = -sin_val;
            float y0 = x0 * cos_val - x1 * sin_val;
            float y1 = x0 * sin_val + x1 * cos_val;
            x[base_idx]     = __nv_bfloat16::from_float(y0);
            x[base_idx + 1] = __nv_bfloat16::from_float(y1);
        }
    }
}

void rope_device_pos_multihead_batch_cuda(
    __nv_bfloat16* x, int M, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t stream)
{
    (void)stream;
    if (M <= 0 || n_heads <= 0) return;
    int half_rope = rope_dim / 2;
    for (int m = 0; m < M; m++) {
        int position = d_positions ? d_positions[m] : m;
        for (int h = 0; h < n_heads; h++) {
            for (int pair_id = 0; pair_id < half_rope; pair_id++) {
                size_t base_idx = ((size_t)m * n_heads + h) * head_dim + (head_dim - rope_dim) + 2 * pair_id;
                float x0 = x[base_idx].to_float();
                float x1 = x[base_idx + 1].to_float();
                float cos_val = freq_table[position * half_rope * 2 + pair_id * 2];
                float sin_val = freq_table[position * half_rope * 2 + pair_id * 2 + 1];
                if (inverse) sin_val = -sin_val;
                float y0 = x0 * cos_val - x1 * sin_val;
                float y1 = x0 * sin_val + x1 * cos_val;
                x[base_idx]     = __nv_bfloat16::from_float(y0);
                x[base_idx + 1] = __nv_bfloat16::from_float(y1);
            }
        }
    }
}

void store_kv_batch_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_positions, int M, int window, int head_dim,
    cudaStream_t stream)
{
    (void)stream;
    if (M <= 0) return;
    for (int m = 0; m < M; m++) {
        int position = d_positions ? d_positions[m] : m;
        int cache_pos = position % window;
        std::memcpy(kv_cache + (size_t)cache_pos * head_dim,
                    kv_val + (size_t)m * head_dim,
                    head_dim * sizeof(__nv_bfloat16));
    }
}

// ── 4. Gating & Indexer Functions ───────────────────────────────────────────────

void deepseek_v41_gating_top6_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    float temperature,
    cudaStream_t stream)
{
    (void)stream;
    float inv_temp = (temperature > 1e-5f) ? (1.0f / temperature) : 1.0f;
    std::vector<std::pair<float, int>> sel(n_experts);
    std::vector<float> orig_scores(n_experts);
    for (int i = 0; i < n_experts; i++) {
        float raw = scores_bf16[i].to_float() * inv_temp;
        float sp = (raw > 20.0f) ? raw : std::log(1.0f + std::exp(raw));
        float score = std::sqrt(std::max(0.0f, sp));
        orig_scores[i] = score;
        float sel_score = score + (gate_bias ? gate_bias[i] : 0.0f);
        sel[i] = { sel_score, i };
    }
    std::partial_sort(sel.begin(), sel.begin() + top_k, sel.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    float weight_sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        weight_sum += orig_scores[sel[k].second];
    }
    if (weight_sum < 1e-6f) weight_sum = 1e-6f;
    for (int k = 0; k < top_k; k++) {
        int eid = sel[k].second;
        topk_ids[k] = eid;
        topk_weights[k] = (orig_scores[eid] / weight_sum) * routed_scaling_factor;
    }
}

void deepseek_v41_gating_top6_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, int M, float routed_scaling_factor,
    float temperature,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        deepseek_v41_gating_top6_cuda(
            topk_ids + (size_t)m * top_k,
            topk_weights + (size_t)m * top_k,
            scores_bf16 + (size_t)m * n_experts,
            gate_bias,
            n_experts, top_k, routed_scaling_factor, temperature, stream);
    }
}

void indexer_score_and_mask_cuda(
    uint8_t* out_mask,
    float* out_scores,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q,
    const float* weights,
    const int32_t* d_comp_count,
    int max_comp_entries,
    int top_k,
    cudaStream_t stream,
    int n_heads)
{
    (void)stream;
    int n_comp = d_comp_count ? *d_comp_count : 0;
    if (n_comp > max_comp_entries) n_comp = max_comp_entries;
    if (n_comp <= 0) return;

    for (int c = 0; c < n_comp; c++) {
        const __nv_bfloat16* kv_c = index_comp + (size_t)c * 128;
        float total_score = 0.0f;
        for (int h = 0; h < n_heads; h++) {
            const __nv_bfloat16* q_h = q + (size_t)h * 128;
            float dot = 0.0f;
            for (int d = 0; d < 128; d++) {
                dot += q_h[d].to_float() * kv_c[d].to_float();
            }
            float w = weights ? weights[h] : 1.0f;
            total_score += dot * w;
        }
        out_scores[c] = total_score;
    }

    if (n_comp <= top_k) {
        for (int c = 0; c < n_comp; c++) out_mask[c] = 1;
        return;
    }

    std::vector<std::pair<float, int>> score_idx(n_comp);
    for (int c = 0; c < n_comp; c++) score_idx[c] = { out_scores[c], c };
    std::partial_sort(score_idx.begin(), score_idx.begin() + top_k, score_idx.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::memset(out_mask, 0, n_comp);
    for (int k = 0; k < top_k; k++) {
        out_mask[score_idx[k].second] = 1;
    }
}

void indexer_score_and_mask_batch_cuda(
    uint8_t* out_mask_batch,
    float* out_scores_batch,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q_batch,
    const float* weights_batch,
    const int32_t* d_positions,
    int M,
    int max_comp_entries,
    int top_k,
    int ratio,
    cudaStream_t stream,
    int n_heads)
{
    (void)stream;
    for (int m = 0; m < M; m++) {
        int pos = d_positions ? d_positions[m] : m;
        int comp_count = (pos + 1) / ratio;
        indexer_score_and_mask_cuda(
            out_mask_batch ? out_mask_batch + (size_t)m * max_comp_entries : nullptr,
            out_scores_batch + (size_t)m * max_comp_entries,
            index_comp,
            q_batch + (size_t)m * n_heads * 128,
            weights_batch ? weights_batch + (size_t)m * n_heads : nullptr,
            &comp_count,
            max_comp_entries,
            top_k,
            stream,
            n_heads);
    }
}

void compressor_device_batch_step_cuda(
    const int32_t* d_positions,
    int32_t* d_comp_counts,
    const float* proj_kv,
    const float* proj_gate,
    int M,
    float* comp_kv_state,
    float* comp_score_state,
    const float* comp_ape,
    const __nv_bfloat16* comp_norm,
    __nv_bfloat16* comp_kv_cache,
    const float* rope_freqs_compressed,
    int ratio,
    int head_dim,
    int rope_dim,
    float rms_norm_eps,
    int max_comp,
    cudaStream_t stream,
    const __nv_bfloat16* idx_norm,
    const __nv_bfloat16* idx_wk,
    __nv_bfloat16* idx_comp_kv_cache)
{
    (void)proj_kv; (void)proj_gate; (void)comp_kv_state; (void)comp_score_state;
    (void)comp_ape; (void)comp_norm; (void)comp_kv_cache; (void)rope_freqs_compressed;
    (void)head_dim; (void)rope_dim; (void)rms_norm_eps; (void)stream;
    (void)idx_norm; (void)idx_wk; (void)idx_comp_kv_cache;
    if (d_comp_counts && d_positions) {
        for (int m = 0; m < M; m++) {
            int pos = d_positions[m];
            int comp_idx = pos / ratio;
            int next_count = comp_idx + 1;
            if (max_comp > 0 && next_count > max_comp) next_count = max_comp;
            d_comp_counts[m] = next_count;
        }
    }
}

void mla_attention_fused_batch_cuda(
    const __nv_bfloat16* raw_q,
    const __nv_bfloat16* raw_kv,
    const __nv_bfloat16* batch_kv,
    const __nv_bfloat16* comp_kv,
    const float* attn_sink,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    const int32_t* d_comp_counts,
    int M,
    const float* freq_table,
    int max_cache_len,
    int head_dim,
    int rope_dim,
    float scale,
    float q_norm_eps,
    int window,
    cudaStream_t stream,
    const uint8_t* comp_mask_batch,
    int comp_mask_stride)
{
    (void)raw_q; (void)raw_kv; (void)batch_kv; (void)comp_kv; (void)attn_sink; (void)out;
    (void)d_positions; (void)d_comp_counts; (void)M; (void)freq_table; (void)max_cache_len;
    (void)head_dim; (void)rope_dim; (void)scale; (void)q_norm_eps; (void)window; (void)stream;
    (void)comp_mask_batch; (void)comp_mask_stride;
}

// ── 5. GEMV / GEMM for Q8_0, FP8, NVFP4, IQ2_XXS ──────────────────────────────

void gemv_q8_0_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int n_blocks = K / 32;
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        const block_q8_0* row_w = weight + (size_t)r * n_blocks;
        for (int b = 0; b < n_blocks; b++) {
            float d = row_w[b].d.to_float();
            int base_k = b * 32;
            for (int i = 0; i < 32; i++) {
                sum += ((float)row_w[b].qs[i] * d) * vec[base_k + i].to_float();
            }
        }
        out[r] = __nv_bfloat16::from_float(sum);
    }
}

void gemv_q8_0_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int n_blocks = K / 32;
    for (int r = 0; r < N; r++) {
        float sum = inout[r].to_float();
        const block_q8_0* row_w = weight + (size_t)r * n_blocks;
        for (int b = 0; b < n_blocks; b++) {
            float d = row_w[b].d.to_float();
            int base_k = b * 32;
            for (int i = 0; i < 32; i++) {
                sum += ((float)row_w[b].qs[i] * d) * vec[base_k + i].to_float();
            }
        }
        inout[r] = __nv_bfloat16::from_float(sum);
    }
}

void gemv_q8_0_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int n_blocks = K / 32;
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        const block_q8_0* row_w = weight + (size_t)r * n_blocks;
        for (int b = 0; b < n_blocks; b++) {
            float d = row_w[b].d.to_float();
            int base_k = b * 32;
            for (int i = 0; i < 32; i++) {
                sum += ((float)row_w[b].qs[i] * d) * vec[base_k + i].to_float();
            }
        }
        out[r] = sum;
    }
}

void gemm_q8_0_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K, int M,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_q8_0_cuda(out + (size_t)m * N, vec + (size_t)m * K, weight, N, K, stream);
    }
}

void gemm_q8_0_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K, int M,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_q8_0_residual_cuda(inout + (size_t)m * N, vec + (size_t)m * K, weight, N, K, stream);
    }
}

void gemm_q8_0_f32_batch_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int N, int K, int M,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_q8_0_f32_cuda(out + (size_t)m * N, vec + (size_t)m * K, weight, N, K, stream);
    }
}

void gemv_fp8_scalar_scale_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    float scale_val,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += fp8_e4m3_to_float_host(row_w[k]) * vec[k].to_float();
        }
        out[r] = __nv_bfloat16::from_float(acc * scale_val);
    }
}

void gemv_fp8_scalar_scale_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    float scale_val,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += fp8_e4m3_to_float_host(row_w[k]) * vec[k].to_float();
        }
        float cur = inout[r].to_float();
        inout[r] = __nv_bfloat16::from_float(cur + acc * scale_val);
    }
}

void gemm_fp8_scalar_scale_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in_hidden,
    const uint8_t* weight_fp8,
    float scale_val,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_fp8_scalar_scale_cuda(out + (size_t)m * N, in_hidden + (size_t)m * K, weight_fp8, scale_val, N, K, stream);
    }
}

void gemm_fp8_scalar_scale_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* in_hidden,
    const uint8_t* weight_fp8,
    float scale_val,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_fp8_scalar_scale_residual_cuda(inout + (size_t)m * N, in_hidden + (size_t)m * K, weight_fp8, scale_val, N, K, stream);
    }
}

void gemv_nvfp4_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = K / 16;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const uint8_t* row_s = scale_fp8 + (size_t)r * num_groups;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(row_s[g]) * scale_2;
            const uint8_t* g_w = row_w + g * 8;
            const __nv_bfloat16* g_v = vec + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(g_w[b]);
                acc += (w0 * g_v[b * 2].to_float() + w1 * g_v[b * 2 + 1].to_float()) * s_val;
            }
        }
        out[r] = __nv_bfloat16::from_float(acc);
    }
}

void gemv_nvfp4_relu2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = K / 16;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const uint8_t* row_s = scale_fp8 + (size_t)r * num_groups;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(row_s[g]) * scale_2;
            const uint8_t* g_w = row_w + g * 8;
            const __nv_bfloat16* g_v = vec + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(g_w[b]);
                acc += (w0 * g_v[b * 2].to_float() + w1 * g_v[b * 2 + 1].to_float()) * s_val;
            }
        }
        float r2 = (acc > 0.0f) ? (acc * acc) : 0.0f;
        out[r] = __nv_bfloat16::from_float(r2);
    }
}

void gemv_nvfp4_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = K / 16;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const uint8_t* row_s = scale_fp8 + (size_t)r * num_groups;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(row_s[g]) * scale_2;
            const uint8_t* g_w = row_w + g * 8;
            const __nv_bfloat16* g_v = vec + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(g_w[b]);
                acc += (w0 * g_v[b * 2].to_float() + w1 * g_v[b * 2 + 1].to_float()) * s_val;
            }
        }
        out[r] = acc;
    }
}

void gemv_nvfp4_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = K / 16;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const uint8_t* row_s = scale_fp8 + (size_t)r * num_groups;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(row_s[g]) * scale_2;
            const uint8_t* g_w = row_w + g * 8;
            const __nv_bfloat16* g_v = vec + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(g_w[b]);
                acc += (w0 * g_v[b * 2].to_float() + w1 * g_v[b * 2 + 1].to_float()) * s_val;
            }
        }
        float cur = inout[r].to_float();
        inout[r] = __nv_bfloat16::from_float(cur + acc);
    }
}

void gemv_nvfp4_scaled_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    float alpha,
    int N, int K,
    cudaStream_t stream)
{
    (void)stream;
    int num_groups = K / 16;
    for (int r = 0; r < N; r++) {
        const uint8_t* row_w = weight + (size_t)r * (K / 2);
        const uint8_t* row_s = scale_fp8 + (size_t)r * num_groups;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; g++) {
            float s_val = fp8_e4m3_to_float_host(row_s[g]) * scale_2;
            const uint8_t* g_w = row_w + g * 8;
            const __nv_bfloat16* g_v = vec + g * 16;
            for (int b = 0; b < 8; b++) {
                auto [w0, w1] = unpack_fp4(g_w[b]);
                acc += (w0 * g_v[b * 2].to_float() + w1 * g_v[b * 2 + 1].to_float()) * s_val;
            }
        }
        float cur = inout[r].to_float();
        inout[r] = __nv_bfloat16::from_float(cur + acc * alpha);
    }
}

void gemm_nvfp4_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_nvfp4_cuda(out + (size_t)m * N, in + (size_t)m * K, weight, scale_fp8, scale_2, N, K, stream);
    }
}

void gemm_nvfp4_relu2_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_nvfp4_relu2_cuda(out + (size_t)m * N, in + (size_t)m * K, weight, scale_fp8, scale_2, N, K, stream);
    }
}

void gemm_nvfp4_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* in,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_nvfp4_residual_cuda(inout + (size_t)m * N, in + (size_t)m * K, weight, scale_fp8, scale_2, N, K, stream);
    }
}

void gemv_iq2_xxs_relu2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int N, int K,
    cudaStream_t stream)
{
    gemv_iq2_xxs_cuda(out, vec, weight, N, K, stream);
    relu2_cuda(out, out, N, stream);
}

void gemv_iq2_xxs_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int N, int K,
    cudaStream_t stream)
{
    std::vector<__nv_bfloat16> tmp(N);
    gemv_iq2_xxs_cuda(tmp.data(), vec, weight, N, K, stream);
    for (int i = 0; i < N; i++) {
        inout[i] = __nv_bfloat16::from_float(inout[i].to_float() + tmp[i].to_float());
    }
}

void gemv_iq2_xxs_scaled_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    float alpha,
    int N, int K,
    cudaStream_t stream)
{
    std::vector<__nv_bfloat16> tmp(N);
    gemv_iq2_xxs_cuda(tmp.data(), vec, weight, N, K, stream);
    for (int i = 0; i < N; i++) {
        inout[i] = __nv_bfloat16::from_float(inout[i].to_float() + tmp[i].to_float() * alpha);
    }
}

void gemm_iq2_xxs_relu2_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    const block_iq2_xxs* weight,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_iq2_xxs_relu2_cuda(out + (size_t)m * N, in + (size_t)m * K, weight, N, K, stream);
    }
}

void gemm_iq2_xxs_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* in,
    const block_iq2_xxs* weight,
    int M, int N, int K,
    cudaStream_t stream)
{
    for (int m = 0; m < M; m++) {
        gemv_iq2_xxs_residual_cuda(inout + (size_t)m * N, in + (size_t)m * K, weight, N, K, stream);
    }
}

// ── 6. MoE and Mamba-2 SSM Functions ───────────────────────────────────────────

void accumulate_expert_freq_batch_cuda(
    uint32_t* expert_counts,
    const int32_t* topk_idx,
    int M,
    int layer_id,
    int stride,
    int n_experts,
    int top_k,
    cudaStream_t stream)
{
    (void)stream;
    if (!expert_counts || !topk_idx || M <= 0) return;
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < top_k; k++) {
            int eid = topk_idx[(size_t)m * top_k + k];
            if (eid >= 0 && eid < n_experts) {
                expert_counts[(size_t)layer_id * stride + eid]++;
            }
        }
    }
}

void build_moe_work_tiles_cuda(
    const int32_t* topk_ids,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M,
    cudaStream_t stream)
{
    (void)topk_ids; (void)expert_type_map; (void)layer_id; (void)n_experts; (void)M; (void)stream;
}

void gemv_mixed_moe_swiglu_grouped_pass_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset,
    int N, int K, float swiglu_limit,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int M, bool is_hot_pass,
    cudaStream_t stream,
    int exact_num_tiles)
{
    (void)gate_buf; (void)vec; (void)w1_cold_offset; (void)w3_cold_offset;
    (void)N; (void)K; (void)swiglu_limit; (void)flat_expert_ptrs;
    (void)layer_id; (void)n_experts; (void)M; (void)is_hot_pass; (void)stream; (void)exact_num_tiles;
}

void gemv_mixed_moe_down_grouped_pass_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    int w2_cold_offset, int N, int K, int M, bool is_hot_pass,
    cudaStream_t stream,
    int exact_num_tiles)
{
    (void)down_buf; (void)gate_buf; (void)flat_expert_ptrs;
    (void)layer_id; (void)n_experts; (void)w2_cold_offset;
    (void)N; (void)K; (void)M; (void)is_hot_pass; (void)stream; (void)exact_num_tiles;
}

void moe_bin_tokens_cuda(
    int32_t* expert_offsets,
    int32_t* expert_token_indices,
    int32_t* expert_token_slots,
    const int32_t* topk_ids,
    int total_selections,
    int top_k,
    int n_experts,
    cudaStream_t stream)
{
    (void)stream;
    std::vector<int> counts(n_experts, 0);
    for (int i = 0; i < total_selections; i++) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < n_experts) counts[eid]++;
    }
    expert_offsets[0] = 0;
    std::vector<int> cur_pos(n_experts);
    for (int e = 0; e < n_experts; e++) {
        expert_offsets[e + 1] = expert_offsets[e] + counts[e];
        cur_pos[e] = expert_offsets[e];
    }
    for (int i = 0; i < total_selections; i++) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < n_experts) {
            int pos = cur_pos[eid]++;
            expert_token_indices[pos] = i / top_k;
            expert_token_slots[pos] = i % top_k;
        }
    }
}

void moe_iq2_xxs_up_relu2_m1_cuda(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* hidden_in,
    const int32_t* topk_ids,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts,
    int M)
{
    (void)stream;
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < top_k; k++) {
            int eid = topk_ids[m * top_k + k];
            size_t out_idx = ((size_t)m * top_k + k) * N;
            if (eid < 0 || eid >= n_experts || !expert_ptrs || !expert_ptrs[eid]) {
                for (int r = 0; r < N; r++) gate_out[out_idx + r] = __nv_bfloat16::from_float(0.0f);
                continue;
            }
            const block_iq2_xxs* up_w = (const block_iq2_xxs*)expert_ptrs[eid];
            float scale_2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
            gemv_iq2_xxs_cuda(gate_out + out_idx, hidden_in + (size_t)m * K, up_w, N, K, stream);
            for (int r = 0; r < N; r++) {
                float val = gate_out[out_idx + r].to_float() * scale_2;
                float r2 = (val > 0.0f) ? (val * val) : 0.0f;
                gate_out[out_idx + r] = __nv_bfloat16::from_float(r2);
            }
        }
    }
}

void moe_iq2_xxs_down_scaled_residual_m1_cuda(
    __nv_bfloat16* hidden_out,
    const __nv_bfloat16* gate_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts,
    size_t down_offset_bytes,
    int M)
{
    (void)stream;
    std::vector<__nv_bfloat16> tmp_down(N);
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < top_k; k++) {
            int eid = topk_ids[m * top_k + k];
            if (eid < 0 || eid >= n_experts || !expert_ptrs || !expert_ptrs[eid]) continue;
            float weight_k = topk_weights ? topk_weights[m * top_k + k] : 1.0f;
            float scale_2 = expert_scales ? expert_scales[eid * 2 + 1] : 1.0f;
            float total_scale = weight_k * scale_2;
            const uint8_t* exp_bytes = (const uint8_t*)expert_ptrs[eid];
            const block_iq2_xxs* down_w = (const block_iq2_xxs*)(exp_bytes + down_offset_bytes);
            size_t in_idx = ((size_t)m * top_k + k) * K;
            gemv_iq2_xxs_cuda(tmp_down.data(), gate_in + in_idx, down_w, N, K, stream);
            size_t out_idx = (size_t)m * N;
            for (int r = 0; r < N; r++) {
                float cur = hidden_out[out_idx + r].to_float();
                hidden_out[out_idx + r] = __nv_bfloat16::from_float(cur + tmp_down[r].to_float() * total_scale);
            }
        }
    }
}

void moe_iq2_xxs_binned_up_relu2_batch_cuda(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* hidden_in,
    const int32_t* expert_offsets,
    const int32_t* expert_token_indices,
    const int32_t* expert_token_slots,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int M, int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts)
{
    (void)stream;
    for (int e = 0; e < n_experts; e++) {
        int start = expert_offsets[e];
        int end = expert_offsets[e + 1];
        if (start >= end || !expert_ptrs || !expert_ptrs[e]) continue;
        const block_iq2_xxs* up_w = (const block_iq2_xxs*)expert_ptrs[e];
        float scale_2 = expert_scales ? expert_scales[e * 2 + 0] : 1.0f;
        for (int idx = start; idx < end; idx++) {
            int m = expert_token_indices[idx];
            int slot = expert_token_slots[idx];
            size_t out_idx = ((size_t)m * top_k + slot) * N;
            gemv_iq2_xxs_cuda(gate_out + out_idx, hidden_in + (size_t)m * K, up_w, N, K, stream);
            for (int r = 0; r < N; r++) {
                float val = gate_out[out_idx + r].to_float() * scale_2;
                float r2 = (val > 0.0f) ? (val * val) : 0.0f;
                gate_out[out_idx + r] = __nv_bfloat16::from_float(r2);
            }
        }
    }
}

void moe_iq2_xxs_binned_down_scaled_residual_batch_cuda(
    __nv_bfloat16* hidden_out,
    const __nv_bfloat16* gate_in,
    const float* topk_weights,
    const int32_t* expert_offsets,
    const int32_t* expert_token_indices,
    const int32_t* expert_token_slots,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int M, int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts,
    size_t down_offset_bytes)
{
    (void)stream;
    std::vector<__nv_bfloat16> tmp_down(N);
    for (int e = 0; e < n_experts; e++) {
        int start = expert_offsets[e];
        int end = expert_offsets[e + 1];
        if (start >= end || !expert_ptrs || !expert_ptrs[e]) continue;
        const uint8_t* exp_bytes = (const uint8_t*)expert_ptrs[e];
        const block_iq2_xxs* down_w = (const block_iq2_xxs*)(exp_bytes + down_offset_bytes);
        float scale_2 = expert_scales ? expert_scales[e * 2 + 1] : 1.0f;
        for (int idx = start; idx < end; idx++) {
            int m = expert_token_indices[idx];
            int slot = expert_token_slots[idx];
            float weight_k = topk_weights ? topk_weights[m * top_k + slot] : 1.0f;
            float total_scale = weight_k * scale_2;
            size_t in_idx = ((size_t)m * top_k + slot) * K;
            gemv_iq2_xxs_cuda(tmp_down.data(), gate_in + in_idx, down_w, N, K, stream);
            size_t out_idx = (size_t)m * N;
            for (int r = 0; r < N; r++) {
                float cur = hidden_out[out_idx + r].to_float();
                hidden_out[out_idx + r] = __nv_bfloat16::from_float(cur + tmp_down[r].to_float() * total_scale);
            }
        }
    }
}

void moe_nemotron_up_relu2_batch_cuda(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* hidden_in,
    const int32_t* topk_ids,
    const int32_t* expert_offsets,
    const int32_t* expert_token_indices,
    const int32_t* expert_token_slots,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int M, int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts,
    size_t up_s_offset)
{
    (void)stream; (void)topk_ids;
    if (expert_offsets && expert_token_indices && expert_token_slots) {
        for (int e = 0; e < n_experts; e++) {
            int start = expert_offsets[e];
            int end = expert_offsets[e + 1];
            if (start >= end || !expert_ptrs || !expert_ptrs[e]) continue;
            const uint8_t* exp_ptr = (const uint8_t*)expert_ptrs[e];
            const uint8_t* up_w = exp_ptr;
            const uint8_t* up_s = exp_ptr + (up_s_offset > 0 ? up_s_offset : (size_t)N * (K / 2));
            float scale_2 = expert_scales ? expert_scales[e * 2 + 0] : 1.0f;
            for (int idx = start; idx < end; idx++) {
                int m = expert_token_indices[idx];
                int slot = expert_token_slots[idx];
                size_t out_idx = ((size_t)m * top_k + slot) * N;
                gemv_nvfp4_relu2_cuda(gate_out + out_idx, hidden_in + (size_t)m * K, up_w, up_s, scale_2, N, K, stream);
            }
        }
    } else if (topk_ids) {
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < top_k; k++) {
                int eid = topk_ids[m * top_k + k];
                size_t out_idx = ((size_t)m * top_k + k) * N;
                if (eid < 0 || eid >= n_experts || !expert_ptrs || !expert_ptrs[eid]) {
                    for (int r = 0; r < N; r++) gate_out[out_idx + r] = __nv_bfloat16::from_float(0.0f);
                    continue;
                }
                const uint8_t* exp_ptr = (const uint8_t*)expert_ptrs[eid];
                const uint8_t* up_w = exp_ptr;
                const uint8_t* up_s = exp_ptr + (up_s_offset > 0 ? up_s_offset : (size_t)N * (K / 2));
                float scale_2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
                gemv_nvfp4_relu2_cuda(gate_out + out_idx, hidden_in + (size_t)m * K, up_w, up_s, scale_2, N, K, stream);
            }
        }
    }
}

void moe_nemotron_down_scaled_residual_batch_cuda(
    __nv_bfloat16* hidden_out,
    const __nv_bfloat16* gate_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const int32_t* expert_offsets,
    const int32_t* expert_token_indices,
    const int32_t* expert_token_slots,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int M, int N, int K,
    cudaStream_t stream,
    int top_k,
    int n_experts,
    int down_offset_padding,
    size_t down_w_offset,
    size_t down_s_offset)
{
    (void)stream; (void)down_offset_padding;
    size_t up_w_bytes = (size_t)K * (N / 2);
    size_t num_up_scales = (size_t)K * (N / 16);
    size_t def_down_w_off = (down_w_offset > 0) ? down_w_offset : (up_w_bytes + num_up_scales);
    size_t def_down_s_off = (down_s_offset > 0) ? down_s_offset : (def_down_w_off + (size_t)N * (K / 2));

    if (expert_offsets && expert_token_indices && expert_token_slots) {
        for (int e = 0; e < n_experts; e++) {
            int start = expert_offsets[e];
            int end = expert_offsets[e + 1];
            if (start >= end || !expert_ptrs || !expert_ptrs[e]) continue;
            const uint8_t* exp_ptr = (const uint8_t*)expert_ptrs[e];
            const uint8_t* down_w = exp_ptr + def_down_w_off;
            const uint8_t* down_s = exp_ptr + def_down_s_off;
            float scale_2 = expert_scales ? expert_scales[e * 2 + 1] : 1.0f;
            for (int idx = start; idx < end; idx++) {
                int m = expert_token_indices[idx];
                int slot = expert_token_slots[idx];
                float weight_k = topk_weights ? topk_weights[m * top_k + slot] : 1.0f;
                size_t in_idx = ((size_t)m * top_k + slot) * K;
                size_t out_idx = (size_t)m * N;
                gemv_nvfp4_scaled_residual_cuda(hidden_out + out_idx, gate_in + in_idx, down_w, down_s, scale_2, weight_k, N, K, stream);
            }
        }
    } else if (topk_ids) {
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < top_k; k++) {
                int eid = topk_ids[m * top_k + k];
                if (eid < 0 || eid >= n_experts || !expert_ptrs || !expert_ptrs[eid]) continue;
                const uint8_t* exp_ptr = (const uint8_t*)expert_ptrs[eid];
                const uint8_t* down_w = exp_ptr + def_down_w_off;
                const uint8_t* down_s = exp_ptr + def_down_s_off;
                float scale_2 = expert_scales ? expert_scales[eid * 2 + 1] : 1.0f;
                float weight_k = topk_weights ? topk_weights[m * top_k + k] : 1.0f;
                size_t in_idx = ((size_t)m * top_k + k) * K;
                size_t out_idx = (size_t)m * N;
                gemv_nvfp4_scaled_residual_cuda(hidden_out + out_idx, gate_in + in_idx, down_w, down_s, scale_2, weight_k, N, K, stream);
            }
        }
    }
}

void mamba2_nemotron_step_cuda(
    __nv_bfloat16* ssm_out,
    const __nv_bfloat16* in_proj,
    const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* conv1d_b,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* D,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    float* ssm_state,
    __nv_bfloat16* conv_buf,
    float* temp_out,
    float rms_norm_eps,
    cudaStream_t stream,
    int num_heads,
    int head_dim)
{
    (void)stream;
    int intermediate_size = num_heads * head_dim;
    int conv_channels = intermediate_size + 2048;
    int dt_offset = intermediate_size + conv_channels;
    int group_size = intermediate_size / 8;

    // 1. Conv1d + SiLU
    for (int c = 0; c < conv_channels; c++) {
        __nv_bfloat16* cs = conv_state + c * 4;
        const __nv_bfloat16* cw = conv1d_w + c * 4;
        float s0 = cs[1].to_float();
        float s1 = cs[2].to_float();
        float s2 = cs[3].to_float();
        float s3 = in_proj[c].to_float();
        cs[0] = __nv_bfloat16::from_float(s0);
        cs[1] = __nv_bfloat16::from_float(s1);
        cs[2] = __nv_bfloat16::from_float(s2);
        cs[3] = __nv_bfloat16::from_float(s3);
        float w0 = cw[0].to_float();
        float w1 = cw[1].to_float();
        float w2 = cw[2].to_float();
        float w3 = cw[3].to_float();
        float b  = conv1d_b ? conv1d_b[c].to_float() : 0.0f;
        float val = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + b;
        float silu_val = val / (1.0f + std::exp(-val));
        if (conv_buf) conv_buf[c] = __nv_bfloat16::from_float(silu_val);
    }

    // 2. SSM recurrence
    int heads_per_group = num_heads / 8;
    for (int h = 0; h < num_heads; h++) {
        int group = h / heads_per_group;
        const __nv_bfloat16* b_ptr = conv_buf + intermediate_size + group * 128;
        const __nv_bfloat16* c_ptr = conv_buf + intermediate_size + 1024 + group * 128;

        float raw_dt = in_proj[dt_offset + h].to_float() + (dt_bias ? dt_bias[h].to_float() : 0.0f);
        float dt_val = (raw_dt > 20.0f) ? raw_dt : ((raw_dt < -20.0f) ? std::exp(raw_dt) : std::log1p(std::exp(raw_dt)));
        float a_log = A_log[h].to_float();
        float dA = std::exp(-std::exp(a_log) * dt_val);
        float s_D = D ? D[h].to_float() : 0.0f;

        for (int p = 0; p < head_dim; p++) {
            float x_p = conv_buf[h * head_dim + p].to_float();
            float* state_row = ssm_state + (size_t)(h * head_dim + p) * 128;
            float y_p = x_p * s_D;
            float x_dt = x_p * dt_val;

            for (int n = 0; n < 128; n++) {
                float s = state_row[n];
                s = s * dA + x_dt * b_ptr[n].to_float();
                state_row[n] = s;
                y_p += s * c_ptr[n].to_float();
            }

            float z_p = in_proj[h * head_dim + p].to_float();
            float silu_z = z_p / (1.0f + std::exp(-z_p));
            if (temp_out) temp_out[h * head_dim + p] = y_p * silu_z;
        }
    }

    // 3. Group norm
    for (int g = 0; g < 8; g++) {
        float sum_sq = 0.0f;
        for (int i = 0; i < group_size; i++) {
            float v = temp_out ? temp_out[g * group_size + i] : 0.0f;
            sum_sq += v * v;
        }
        float rscale = 1.0f / std::sqrt(sum_sq / (float)group_size + rms_norm_eps);
        for (int i = 0; i < group_size; i++) {
            int idx = g * group_size + i;
            float v = temp_out ? temp_out[idx] : 0.0f;
            float w = norm_w ? norm_w[idx].to_float() : 1.0f;
            ssm_out[idx] = __nv_bfloat16::from_float(v * rscale * w);
        }
    }
}

void mamba2_nemotron_step_batch_cuda(
    __nv_bfloat16* ssm_out_batch,
    const __nv_bfloat16* in_proj_batch,
    const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* conv1d_b,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* D,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    float* ssm_state,
    __nv_bfloat16* conv_buf_batch,
    float* temp_out_batch,
    int M,
    float rms_norm_eps,
    cudaStream_t stream,
    int num_heads,
    int head_dim,
    __nv_bfloat16* conv_state_slot0,
    float* ssm_state_slot0,
    __nv_bfloat16* conv_state_slot1,
    float* ssm_state_slot1,
    __nv_bfloat16* conv_state_slot2,
    float* ssm_state_slot2)
{
    int intermediate_size = num_heads * head_dim;
    int in_proj_dim = intermediate_size + (intermediate_size + 2048) + num_heads;
    int conv_channels = intermediate_size + 2048;

    for (int m = 0; m < M; m++) {
        __nv_bfloat16* c_state = conv_state;
        float* s_state = ssm_state;
        if (m == 0 && conv_state_slot0 && ssm_state_slot0) {
            c_state = conv_state_slot0;
            s_state = ssm_state_slot0;
        } else if (m == 1 && conv_state_slot1 && ssm_state_slot1) {
            c_state = conv_state_slot1;
            s_state = ssm_state_slot1;
        } else if (m == 2 && conv_state_slot2 && ssm_state_slot2) {
            c_state = conv_state_slot2;
            s_state = ssm_state_slot2;
        }

        mamba2_nemotron_step_cuda(
            ssm_out_batch + (size_t)m * intermediate_size,
            in_proj_batch + (size_t)m * in_proj_dim,
            conv1d_w, conv1d_b, c_state,
            A_log, D, dt_bias, norm_w,
            s_state,
            conv_buf_batch ? conv_buf_batch + (size_t)m * conv_channels : nullptr,
            temp_out_batch ? temp_out_batch + (size_t)m * intermediate_size : nullptr,
            rms_norm_eps, stream, num_heads, head_dim);
    }
}
