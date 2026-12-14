// cpu_models.inl — Pure-CPU AVX2/Multithreaded Implementations of:
//   1. Core Norms, Elementwise Activations, Embeddings, RoPE & Sampling
//   2. Qwen3-VL / ViT Vision Tower Kernels (vision_kernels.cuh)
//   3. Qwen 3.8 Gated GQA, Qwen 2.5 / Nemotron Ungated FP8 GQA & Gated DeltaNet
//   4. NVIDIA Nemotron-3.5 / Bolt Mamba-2 SSM Step & Batch Step
//   5. DeepSeek-V4 / V4.1 Hyper-Connections (Sinkhorn), Engram, KV Compressor,
//      Bit-Exact Top-K Indexer, Dual-Cache Online-Softmax MLA & Top-6 MoE Gating
// Included directly by `src/cpu/cpu_backend.cpp`.

#include <unordered_set>

namespace moecher_cpu_models {

using moecher_cpu::cpu_parallel_for_chunks;
using moecher_cpu::u16_bf16_to_f32;
using moecher_cpu::f32_to_u16_bf16;
using moecher_cpu::bf16_to_f32;
using moecher_cpu::f32_to_bf16;
using moecher_cpu::e8m0_to_f32;
using moecher_cpu::fp8_e4m3_to_f32;
using moecher_cpu::f32_to_fp8_e4m3;
using moecher_cpu::fp4_e2m1_to_f32;
using moecher_cpu::dot_f32_avx2;
using moecher_cpu::dot_bf16_f32_avx2;
using moecher_cpu::bf16_to_f32_vec_avx2;
using moecher_cpu::hsum256_ps;

static inline void rms_norm_bf16_rows_impl(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    int n_rows,
    int dim,
    float eps,
    bool one_centered)
{
    if (n_rows <= 0 || dim <= 0) return;
    const uint16_t* x_u16   = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* w_u16   = reinterpret_cast<const uint16_t*>(weight);
    uint16_t*       out_u16 = reinterpret_cast<uint16_t*>(out);

    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* xr = x_u16 + (size_t)r * dim;
            uint16_t*       yr = out_u16 + (size_t)r * dim;

            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= dim; i += 8) {
                __m128i b = _mm_loadu_si128((const __m128i*)(xr + i));
                __m256  v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                acc = _mm256_fmadd_ps(v, v, acc);
            }
            float sum_sq = hsum256_ps(acc);
            for (; i < dim; ++i) {
                float v = u16_bf16_to_f32(xr[i]);
                sum_sq += v * v;
            }
            const float scale = 1.0f / std::sqrt(sum_sq / (float)dim + eps);

            if (!w_u16) {
                for (int j = 0; j < dim; ++j) {
                    yr[j] = f32_to_u16_bf16(u16_bf16_to_f32(xr[j]) * scale);
                }
            } else if (one_centered) {
                for (int j = 0; j < dim; ++j) {
                    float wv = 1.0f + u16_bf16_to_f32(w_u16[j]);
                    yr[j] = f32_to_u16_bf16(u16_bf16_to_f32(xr[j]) * scale * wv);
                }
            } else {
                for (int j = 0; j < dim; ++j) {
                    float wv = u16_bf16_to_f32(w_u16[j]);
                    yr[j] = f32_to_u16_bf16(u16_bf16_to_f32(xr[j]) * scale * wv);
                }
            }
        }
    };

    if (n_rows >= 4 && (int64_t)n_rows * dim >= 16384) {
        cpu_parallel_for_chunks(n_rows, 2, worker);
    } else {
        worker(0, n_rows);
    }
}

static inline uint32_t float_to_ordered_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

static inline float ordered_u32_to_float(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (~u);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int qwen2_mrope_eff_pos(int pos, int pair_idx, int v_start, int v_num) {
    if (v_num > 0 && v_start >= 0) {
        int grid_size = (v_num == 576) ? 24 : (int)std::lrint(std::sqrt((float)v_num));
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

struct CpuMamba2Scratch {
    std::vector<__nv_bfloat16> conv;
    std::vector<float>         temp;
};

static inline CpuMamba2Scratch& get_mamba2_scratch() {
    static thread_local CpuMamba2Scratch s;
    return s;
}

static void moe_route_top6_bf16_impl(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M,
    int n_experts,
    int top_k,
    float routed_scaling_factor,
    float temperature,
    int mode)
{
    if (M <= 0 || n_experts <= 0 || top_k <= 0) return;
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(scores_bf16);
    const float inv_temp = (temperature > 1e-5f) ? (1.0f / temperature) : 1.0f;
    const int cap_exp = std::min(n_experts, 512);
    const int eff_k = std::min(top_k, cap_exp);

    for (int t = 0; t < M; ++t) {
        const uint16_t* tok_sc = sc_u16 + (size_t)t * n_experts;
        int32_t* tok_ids = topk_ids + (size_t)t * top_k;
        float*   tok_w   = topk_weights + (size_t)t * top_k;

        float probs[512];
        float scores[512];
        int   indices[512];

        for (int i = 0; i < cap_exp; ++i) {
            float raw = u16_bf16_to_f32(tok_sc[i]);
            float score = 0.0f;
            if (mode == 1) {
                raw *= inv_temp;
                float sp = (raw > 20.0f) ? raw : std::log1pf(std::exp(raw));
                score = std::sqrt(std::max(0.0f, sp));
            } else {
                score = (raw < -80.0f) ? 0.0f : ((raw > 80.0f) ? 1.0f : (1.0f / (1.0f + std::exp(-raw))));
            }
            probs[i]   = score;
            scores[i]  = score + (gate_bias ? gate_bias[i] : 0.0f);
            indices[i] = i;
        }

        for (int i = 0; i < eff_k; ++i) {
            int max_idx = i;
            float max_val = scores[i];
            for (int j = i + 1; j < cap_exp; ++j) {
                if (scores[j] > max_val) {
                    max_val = scores[j];
                    max_idx = j;
                }
            }
            std::swap(scores[i], scores[max_idx]);
            std::swap(probs[i],  probs[max_idx]);
            std::swap(indices[i], indices[max_idx]);
        }

        float weight_sum = 0.0f;
        for (int k = 0; k < eff_k; ++k) weight_sum += probs[k];
        const float min_sum = (mode == 1) ? 1e-6f : 6.103515625e-5f;
        if (weight_sum < min_sum) weight_sum = min_sum;

        for (int k = 0; k < eff_k; ++k) {
            tok_ids[k] = indices[k];
            tok_w[k]   = (probs[k] / weight_sum) * routed_scaling_factor;
        }
        for (int k = eff_k; k < top_k; ++k) {
            tok_ids[k] = -1;
            tok_w[k]   = 0.0f;
        }
    }
}

} // namespace moecher_cpu_models

// ════════════════════════════════════════════════════════════════════════════════
//  1. Core Norms, Elementwise Activations, Conversions & Counters
// ════════════════════════════════════════════════════════════════════════════════

void rms_norm_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    int dim,
    float eps,
    cudaStream_t)
{
    moecher_cpu_models::rms_norm_bf16_rows_impl(out, x, weight, 1, dim, eps, false);
}

void rms_norm_cuda_batched(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    int n, int dim,
    float eps,
    cudaStream_t)
{
    moecher_cpu_models::rms_norm_bf16_rows_impl(out, x, weight, n, dim, eps, false);
}

void rms_norm_one_centered_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    int dim,
    float eps,
    cudaStream_t)
{
    moecher_cpu_models::rms_norm_bf16_rows_impl(out, x, weight, 1, dim, eps, true);
}

void rms_norm_one_centered_cuda_batched(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    int n, int dim,
    float eps,
    cudaStream_t)
{
    moecher_cpu_models::rms_norm_bf16_rows_impl(out, x, weight, n, dim, eps, true);
}

void rms_norm_unweighted_batched_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    int n, int dim,
    float eps,
    cudaStream_t)
{
    moecher_cpu_models::rms_norm_bf16_rows_impl(out, x, nullptr, n, dim, eps, false);
}

void rms_norm_f32_cuda(float* x, int dim, float eps, cudaStream_t) {
    if (dim <= 0 || !x) return;
    float sum_sq = moecher_cpu::dot_f32_avx2(x, x, dim);
    float scale = 1.0f / std::sqrt(sum_sq / (float)dim + eps);
    for (int i = 0; i < dim; ++i) x[i] *= scale;
}

void rms_norm_weighted_f32_cuda(float* out, const float* x, const __nv_bfloat16* weight, int dim, float eps, cudaStream_t) {
    if (dim <= 0 || !out || !x) return;
    float sum_sq = moecher_cpu::dot_f32_avx2(x, x, dim);
    float scale = 1.0f / std::sqrt(sum_sq / (float)dim + eps);
    for (int i = 0; i < dim; ++i) {
        float w = weight ? weight[i].to_float() : 1.0f;
        out[i] = x[i] * scale * w;
    }
}

void silu_mul_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    int n,
    float swiglu_limit,
    cudaStream_t)
{
    if (n <= 0) return;
    const uint16_t* g_u16 = reinterpret_cast<const uint16_t*>(gate);
    const uint16_t* u_u16 = reinterpret_cast<const uint16_t*>(up);
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);

    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            float g = moecher_cpu::u16_bf16_to_f32(g_u16[i]);
            float u = moecher_cpu::u16_bf16_to_f32(u_u16[i]);
            if (swiglu_limit > 0.0f) {
                g = std::min(g, swiglu_limit);
                u = std::clamp(u, -swiglu_limit, swiglu_limit);
            }
            float silu = g / (1.0f + std::exp(-g));
            o_u16[i] = moecher_cpu::f32_to_u16_bf16(silu * u);
        }
    };
    if (n >= 16384) moecher_cpu::cpu_parallel_for_chunks(n, 4096, worker);
    else            worker(0, n);
}

void relu2_cuda(__nv_bfloat16* out, const __nv_bfloat16* in, int n, cudaStream_t) {
    if (n <= 0) return;
    const uint16_t* in_u16  = reinterpret_cast<const uint16_t*>(in);
    uint16_t*       out_u16 = reinterpret_cast<uint16_t*>(out);
    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            float v = std::max(0.0f, moecher_cpu::u16_bf16_to_f32(in_u16[i]));
            out_u16[i] = moecher_cpu::f32_to_u16_bf16(v * v);
        }
    };
    if (n >= 16384) moecher_cpu::cpu_parallel_for_chunks(n, 4096, worker);
    else            worker(0, n);
}

void vector_add_bf16_cuda(__nv_bfloat16* a, const __nv_bfloat16* b, int n, cudaStream_t) {
    if (n <= 0) return;
    uint16_t*       a_u16 = reinterpret_cast<uint16_t*>(a);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(b);
    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            float s = moecher_cpu::u16_bf16_to_f32(a_u16[i]) + moecher_cpu::u16_bf16_to_f32(b_u16[i]);
            a_u16[i] = moecher_cpu::f32_to_u16_bf16(s);
        }
    };
    if (n >= 32768) moecher_cpu::cpu_parallel_for_chunks(n, 8192, worker);
    else            worker(0, n);
}

void weighted_add_cuda(__nv_bfloat16* out, const __nv_bfloat16* x, float weight, int dim, cudaStream_t) {
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    for (int i = 0; i < dim; ++i) {
        float v = moecher_cpu::u16_bf16_to_f32(o_u16[i]) + weight * moecher_cpu::u16_bf16_to_f32(x_u16[i]);
        o_u16[i] = moecher_cpu::f32_to_u16_bf16(v);
    }
}

void add_cuda(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, int n, cudaStream_t) {
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);
    const uint16_t* a_u16 = reinterpret_cast<const uint16_t*>(a);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(b);
    for (int i = 0; i < n; ++i) {
        o_u16[i] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::u16_bf16_to_f32(a_u16[i]) + moecher_cpu::u16_bf16_to_f32(b_u16[i]));
    }
}

void add_f32_sigmoid_cuda(float* out, const float* a, const float* bias, int n, bool apply_sigmoid, cudaStream_t) {
    for (int i = 0; i < n; ++i) {
        float v = a[i] + (bias ? bias[i] : 0.0f);
        if (apply_sigmoid) v = 1.0f / (1.0f + std::exp(-v));
        out[i] = v;
    }
}

void f32_to_bf16_cuda(__nv_bfloat16* out, const float* in, int n, cudaStream_t) {
    if (n <= 0 || !out || !in) return;
    uint16_t* o_u16 = reinterpret_cast<uint16_t*>(out);
    for (int i = 0; i < n; ++i) o_u16[i] = moecher_cpu::f32_to_u16_bf16(in[i]);
}

void increment_i32_cuda(int32_t* ptr, int inc, cudaStream_t) {
    if (ptr) ptr[0] += inc;
}

// ════════════════════════════════════════════════════════════════════════════════
//  2. Embeddings, YaRN / Standard RoPE & Sliding-Window / Tree KV Helpers
// ════════════════════════════════════════════════════════════════════════════════

void embedding_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* table,
    const int32_t* ids,
    int seq_len, int dim,
    cudaStream_t)
{
    if (seq_len <= 0 || dim <= 0 || !out || !table || !ids) return;
    for (int s = 0; s < seq_len; ++s) {
        int tok = std::max(0, ids[s]);
        std::memcpy(out + (size_t)s * dim, table + (size_t)tok * dim, (size_t)dim * sizeof(__nv_bfloat16));
    }
}

void embedding_broadcast_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, int token_id, int dim, int hc,
    cudaStream_t)
{
    if (dim <= 0 || !table) return;
    int tok = std::max(0, token_id);
    const __nv_bfloat16* src = table + (size_t)tok * dim;
    if (hidden) std::memcpy(hidden, src, (size_t)dim * sizeof(__nv_bfloat16));
    if (hc_state) {
        for (int h = 0; h < hc; ++h) {
            std::memcpy(hc_state + (size_t)h * dim, src, (size_t)dim * sizeof(__nv_bfloat16));
        }
    }
}

void embedding_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_token_id, int dim, int hc,
    cudaStream_t s)
{
    if (!d_token_id) return;
    embedding_broadcast_cuda(hidden, hc_state, table, d_token_id[0], dim, hc, s);
}

void embedding_broadcast_batch_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_tokens,
    int M, int dim, int hc,
    cudaStream_t s)
{
    if (M <= 0 || !d_tokens) return;
    for (int m = 0; m < M; ++m) {
        embedding_broadcast_cuda(
            hidden ? (hidden + (size_t)m * dim) : nullptr,
            hc_state ? (hc_state + (size_t)m * hc * dim) : nullptr,
            table, d_tokens[m], dim, hc, s);
    }
}

void embedding_fp4_cuda(
    __nv_bfloat16* out,
    const uint8_t* table_w,
    const uint8_t* table_s,
    const int32_t* ids,
    int seq_len, int dim,
    cudaStream_t)
{
    if (seq_len <= 0 || dim <= 0 || !out || !table_w || !table_s || !ids) return;
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out);
    for (int s = 0; s < seq_len; ++s) {
        int tok = std::max(0, ids[s]);
        const uint8_t* row_w = table_w + (size_t)tok * (dim / 2);
        const uint8_t* row_s = table_s + (size_t)tok * (dim / 32);
        uint16_t* dst = out_u16 + (size_t)s * dim;
        for (int b = 0; b < dim / 32; ++b) {
            const float sc = moecher_cpu::e8m0_to_f32(row_s[b]);
            const uint8_t* pw = row_w + b * 16;
            for (int p = 0; p < 16; ++p) {
                uint8_t byte_v = pw[p];
                dst[b * 32 + p * 2 + 0] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::fp4_e2m1_to_f32(byte_v & 0x0Fu) * sc);
                dst[b * 32 + p * 2 + 1] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::fp4_e2m1_to_f32(byte_v >> 4) * sc);
            }
        }
    }
}

void embedding_int4_cuda(
    __nv_bfloat16* out,
    const uint8_t* table_w,
    const __nv_bfloat16* table_s,
    const int32_t* ids,
    int seq_len, int dim,
    cudaStream_t)
{
    if (seq_len <= 0 || dim <= 0 || !out || !table_w || !table_s || !ids) return;
    uint16_t*       out_u16 = reinterpret_cast<uint16_t*>(out);
    const uint16_t* sc_u16  = reinterpret_cast<const uint16_t*>(table_s);
    for (int s = 0; s < seq_len; ++s) {
        int tok = std::max(0, ids[s]);
        const uint8_t*  row_w = table_w + (size_t)tok * (dim / 2);
        const uint16_t* row_s = sc_u16  + (size_t)tok * (dim / 32);
        uint16_t* dst = out_u16 + (size_t)s * dim;
        for (int b = 0; b < dim / 32; ++b) {
            const float sc = moecher_cpu::u16_bf16_to_f32(row_s[b]);
            const uint8_t* pw = row_w + b * 16;
            for (int p = 0; p < 16; ++p) {
                uint8_t byte_v = pw[p];
                dst[b * 32 + p * 2 + 0] = moecher_cpu::f32_to_u16_bf16(((float)(byte_v & 0x0Fu) - 8.0f) * sc);
                dst[b * 32 + p * 2 + 1] = moecher_cpu::f32_to_u16_bf16(((float)(byte_v >> 4) - 8.0f) * sc);
            }
        }
    }
}

void embedding_int4_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const uint8_t* table_w, const __nv_bfloat16* table_s,
    const int32_t* d_token_id, int dim, int hc,
    cudaStream_t s)
{
    if (!d_token_id || dim <= 0) return;
    embedding_int4_cuda(hidden, table_w, table_s, d_token_id, 1, dim, s);
    if (hc_state && hidden) {
        for (int h = 0; h < hc; ++h) {
            std::memcpy(hc_state + (size_t)h * dim, hidden, (size_t)dim * sizeof(__nv_bfloat16));
        }
    }
}

void precompute_freqs_cuda(
    float* freqs,
    int max_seq_len,
    int rope_dim,
    float base,
    float factor,
    int original_seq_len,
    int beta_fast,
    int beta_slow,
    cudaStream_t)
{
    if (!freqs || max_seq_len <= 0 || rope_dim <= 0) return;
    const int half_dim = rope_dim / 2;
    const float freq_scale = (factor > 0.0f) ? (1.0f / factor) : 1.0f;
    float corr0 = 0.0f, corr1 = 0.0f;
    if (original_seq_len > 0) {
        const float denom = 2.0f * std::log(base);
        corr0 = std::floor((float)rope_dim * std::log((float)original_seq_len / ((float)beta_fast * 2.0f * 3.141592653589793f)) / denom);
        corr1 = std::ceil((float)rope_dim * std::log((float)original_seq_len / ((float)beta_slow * 2.0f * 3.141592653589793f)) / denom);
        corr0 = std::max(0.0f, corr0);
        corr1 = std::min((float)(rope_dim - 1), corr1);
    }

    std::vector<float> inv_freq(half_dim);
    std::vector<float> ramp(half_dim, 0.0f);
    for (int pair = 0; pair < half_dim; ++pair) {
        inv_freq[pair] = std::pow(base, -((float)(pair * 2)) / (float)rope_dim);
        if (original_seq_len > 0) {
            float y = ((float)pair - corr0) / std::max(0.001f, corr1 - corr0);
            ramp[pair] = 1.0f - std::min(1.0f, std::max(0.0f, y));
        }
    }

    moecher_cpu::cpu_parallel_for_chunks(max_seq_len, 256, [&](int p0, int p1) {
        for (int pos = p0; pos < p1; ++pos) {
            float* dst = freqs + (size_t)pos * half_dim * 2;
            for (int pair = 0; pair < half_dim; ++pair) {
                float theta_extrap = (float)pos * inv_freq[pair];
                float theta = freq_scale * theta_extrap;
                if (original_seq_len > 0) {
                    float rm = ramp[pair];
                    theta = theta * (1.0f - rm) + theta_extrap * rm;
                }
                dst[pair * 2 + 0] = std::cos(theta);
                dst[pair * 2 + 1] = std::sin(theta);
            }
        }
    });
}

void rope_cuda(
    __nv_bfloat16* x, int n_vectors, int head_dim, int rope_dim,
    int position, const float* freq_table, bool inverse,
    cudaStream_t)
{
    if (!x || !freq_table || n_vectors <= 0 || rope_dim <= 0) return;
    uint16_t* x_u16 = reinterpret_cast<uint16_t*>(x);
    const int half_rope = rope_dim / 2;
    const float* frow = freq_table + (size_t)position * half_rope * 2;
    for (int v = 0; v < n_vectors; ++v) {
        uint16_t* vec = x_u16 + (size_t)v * head_dim + (head_dim - rope_dim);
        for (int p = 0; p < half_rope; ++p) {
            float x0 = moecher_cpu::u16_bf16_to_f32(vec[2 * p + 0]);
            float x1 = moecher_cpu::u16_bf16_to_f32(vec[2 * p + 1]);
            float c  = frow[2 * p + 0];
            float s  = inverse ? -frow[2 * p + 1] : frow[2 * p + 1];
            vec[2 * p + 0] = moecher_cpu::f32_to_u16_bf16(x0 * c - x1 * s);
            vec[2 * p + 1] = moecher_cpu::f32_to_u16_bf16(x0 * s + x1 * c);
        }
    }
}

void rope_standard_cuda(
    __nv_bfloat16* q, __nv_bfloat16* k, int n_q_heads, int n_kv_heads,
    int head_dim, int pos, float rope_theta,
    cudaStream_t)
{
    const int half_hd = head_dim / 2;
    auto apply_heads = [&](__nv_bfloat16* tensor, int n_heads) {
        if (!tensor) return;
        uint16_t* t_u16 = reinterpret_cast<uint16_t*>(tensor);
        for (int h = 0; h < n_heads; ++h) {
            uint16_t* hv = t_u16 + (size_t)h * head_dim;
            for (int i = 0; i < half_hd; ++i) {
                float angle = (float)pos / std::pow(rope_theta, (float)(2 * i) / (float)head_dim);
                float c = std::cos(angle);
                float s = std::sin(angle);
                float v0 = moecher_cpu::u16_bf16_to_f32(hv[i]);
                float v1 = moecher_cpu::u16_bf16_to_f32(hv[i + half_hd]);
                hv[i]           = moecher_cpu::f32_to_u16_bf16(v0 * c - v1 * s);
                hv[i + half_hd] = moecher_cpu::f32_to_u16_bf16(v0 * s + v1 * c);
            }
        }
    };
    apply_heads(q, n_q_heads);
    apply_heads(k, n_kv_heads);
}

void rope_device_pos_cuda(
    __nv_bfloat16* x, int n_vectors, int head_dim, int rope_dim,
    const int32_t* d_position, const float* freq_table, bool inverse,
    cudaStream_t s)
{
    if (!d_position) return;
    rope_cuda(x, n_vectors, head_dim, rope_dim, d_position[0], freq_table, inverse, s);
}

void rope_device_pos_multihead_batch_cuda(
    __nv_bfloat16* x, int M, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t s)
{
    if (!x || !d_positions || !freq_table || M <= 0 || n_heads <= 0) return;
    for (int m = 0; m < M; ++m) {
        rope_cuda(x + (size_t)m * n_heads * head_dim, n_heads, head_dim, rope_dim, d_positions[m], freq_table, inverse, s);
    }
}

void rope_device_pos_batch_cuda(
    __nv_bfloat16* x, int M, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t s)
{
    rope_device_pos_multihead_batch_cuda(x, M, 1, head_dim, rope_dim, d_positions, freq_table, inverse, s);
}

void store_kv_batch_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_positions, int M, int window, int head_dim,
    cudaStream_t)
{
    if (!kv_cache || !kv_val || !d_positions || M <= 0 || window <= 0 || head_dim <= 0) return;
    for (int m = 0; m < M; ++m) {
        int slot = d_positions[m] % window;
        if (slot < 0) slot += window;
        std::memcpy(kv_cache + (size_t)slot * head_dim, kv_val + (size_t)m * head_dim, (size_t)head_dim * sizeof(__nv_bfloat16));
    }
}

void store_kv_device_pos_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_position, int window, int head_dim,
    cudaStream_t s)
{
    store_kv_batch_cuda(kv_cache, kv_val, d_position, 1, window, head_dim, s);
}

void compact_tree_kv_cache_cuda(
    uint8_t* k_cache,
    uint8_t* v_cache,
    const int32_t* d_winning_slots,
    int pos_base,
    int L,
    int n_kv_heads,
    int head_dim,
    cudaStream_t)
{
    if (L <= 0 || !d_winning_slots || !k_cache || !v_cache) return;
    const size_t kv_tok_bytes = (size_t)n_kv_heads * head_dim;
    for (int l = 0; l < L; ++l) {
        int src_pos = pos_base + d_winning_slots[l];
        int dst_pos = pos_base + l;
        if (src_pos != dst_pos) {
            std::memcpy(k_cache + (size_t)dst_pos * kv_tok_bytes, k_cache + (size_t)src_pos * kv_tok_bytes, kv_tok_bytes);
            std::memcpy(v_cache + (size_t)dst_pos * kv_tok_bytes, v_cache + (size_t)src_pos * kv_tok_bytes, kv_tok_bytes);
        }
    }
}

void combine_kv_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* raw_kv, int raw_len,
    const __nv_bfloat16* comp_kv, int comp_len,
    int head_dim,
    cudaStream_t)
{
    if (!out || head_dim <= 0) return;
    if (raw_kv && raw_len > 0) {
        std::memcpy(out, raw_kv, (size_t)raw_len * head_dim * sizeof(__nv_bfloat16));
    }
    if (comp_kv && comp_len > 0) {
        std::memcpy(out + (size_t)raw_len * head_dim, comp_kv, (size_t)comp_len * head_dim * sizeof(__nv_bfloat16));
    }
}

void populate_active_expert_ptrs_cuda(
    const void** active_ptrs,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int top_k,
    cudaStream_t)
{
    if (!active_ptrs || !topk_ids || !flat_expert_ptrs) return;
    for (int k = 0; k < top_k; ++k) {
        int eid = topk_ids[k];
        active_ptrs[k] = (eid >= 0 && eid < n_experts) ? flat_expert_ptrs[(size_t)layer_id * n_experts + eid] : nullptr;
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  3. Sampling, Argmax, Softmax & Repetition Penalty
// ════════════════════════════════════════════════════════════════════════════════

void argmax_f32_cuda(int32_t* out, const float* logits, int n, cudaStream_t) {
    if (!out || !logits || n <= 0) return;
    int32_t best_idx = 0;
    float   best_val = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    *out = best_idx;
}

void argmax_f32_batch_cuda(int32_t* out, const float* logits, int n, int M, cudaStream_t s) {
    for (int m = 0; m < M; ++m) {
        argmax_f32_cuda(out + m, logits + (size_t)m * n, n, s);
    }
}

void top2_f32_cuda(int32_t* out_indices, float* out_values, const float* logits, int n, cudaStream_t) {
    if (n <= 0 || !out_indices || !out_values || !logits) return;
    int32_t idx1 = 0, idx2 = (n > 1 ? 1 : 0);
    float   val1 = logits[0], val2 = (n > 1 ? logits[1] : -1e30f);
    if (n > 1 && val2 > val1) {
        std::swap(val1, val2);
        std::swap(idx1, idx2);
    }
    for (int i = 2; i < n; ++i) {
        float v = logits[i];
        if (v > val1) {
            val2 = val1; idx2 = idx1;
            val1 = v;    idx1 = i;
        } else if (v > val2) {
            val2 = v;    idx2 = i;
        }
    }
    out_indices[0] = idx1; out_indices[1] = idx2;
    out_values[0]  = val1; out_values[1]  = val2;
}

void topk_cuda(float* out_vals, int32_t* out_idx, const float* scores, int n, int k, cudaStream_t) {
    if (n <= 0 || k <= 0 || !out_vals || !out_idx || !scores) return;
    const int eff_k = std::min(k, n);
    std::vector<std::pair<float, int32_t>> items(n);
    for (int i = 0; i < n; ++i) items[i] = {scores[i], (int32_t)i};
    std::partial_sort(items.begin(), items.begin() + eff_k, items.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (int i = 0; i < eff_k; ++i) {
        out_vals[i] = items[i].first;
        out_idx[i]  = items[i].second;
    }
}

void softmax_cuda(float* out, const float* x, int rows, int cols, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || !out || !x) return;
    for (int r = 0; r < rows; ++r) {
        const float* in_r  = x + (size_t)r * cols;
        float*       out_r = out + (size_t)r * cols;
        float max_v = in_r[0];
        for (int c = 1; c < cols; ++c) if (in_r[c] > max_v) max_v = in_r[c];
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float e = std::exp(in_r[c] - max_v);
            out_r[c] = e;
            sum += e;
        }
        float inv = 1.0f / (sum + 1e-9f);
        for (int c = 0; c < cols; ++c) out_r[c] *= inv;
    }
}

void sqrtsoftplus_cuda(float* out, const float* x, int n, cudaStream_t) {
    for (int i = 0; i < n; ++i) {
        float val = x[i];
        float sp = (val > 20.0f) ? val : ((val < -20.0f) ? std::exp(val) : std::log1pf(std::exp(val)));
        out[i] = std::sqrt(std::max(0.0f, sp));
    }
}

void apply_repetition_penalty_cuda(
    float* logits,
    const int32_t* history_tokens,
    int num_tokens,
    float penalty,
    cudaStream_t)
{
    if (penalty == 1.0f || !logits || !history_tokens || num_tokens <= 0) return;
    std::unordered_set<int32_t> seen;
    seen.reserve((size_t)std::min(num_tokens, 4096));
    for (int i = 0; i < num_tokens; ++i) {
        int32_t tok = history_tokens[i];
        if (tok >= 0 && tok < 300000 && seen.insert(tok).second) {
            if (logits[tok] > 0.0f) logits[tok] /= penalty;
            else                    logits[tok] *= penalty;
        }
    }
}

void sample_multinomial_f32_cuda(
    int32_t* out,
    float* logits,
    int n,
    float temperature,
    float rand_val,
    float min_p,
    cudaStream_t s,
    int top_k,
    float top_p)
{
    if (!out || !logits || n <= 0) return;
    if (temperature <= 0.0f) {
        argmax_f32_cuda(out, logits, n, s);
        return;
    }

    int eff_k = (top_k <= 0) ? 64 : std::min(top_k, n);
    if (eff_k > 2048) eff_k = 2048;

    struct Cand {
        float logit;
        int   idx;
        bool operator>(const Cand& o) const { return logit > o.logit; }
    };
    static thread_local std::vector<Cand> heap;
    heap.clear();
    heap.reserve((size_t)eff_k);

    for (int i = 0; i < n; ++i) {
        float val = logits[i];
        if (val < -1e8f) continue;
        if ((int)heap.size() < eff_k) {
            heap.push_back({val, i});
            if ((int)heap.size() == eff_k) std::make_heap(heap.begin(), heap.end(), std::greater<Cand>());
        } else if (val > heap.front().logit) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<Cand>());
            heap.back() = {val, i};
            std::push_heap(heap.begin(), heap.end(), std::greater<Cand>());
        }
    }

    if (heap.empty()) {
        argmax_f32_cuda(out, logits, n, s);
        return;
    }

    std::sort(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) {
        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.idx < b.idx);
    });

    const float max_l = heap[0].logit;
    const float inv_t = 1.0f / std::max(temperature, 1e-4f);
    static thread_local std::vector<float> probs;
    probs.resize(heap.size());
    float sum_exp = 0.0f;
    for (size_t i = 0; i < heap.size(); ++i) {
        float e = std::exp((heap[i].logit - max_l) * inv_t);
        if (min_p > 0.0f && e < min_p) e = 0.0f;
        probs[i] = e;
        sum_exp += e;
    }

    if (sum_exp <= 0.0f) {
        *out = heap[0].idx;
        return;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        float cutoff = top_p * sum_exp;
        float running = 0.0f;
        size_t last_valid = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            running += probs[i];
            last_valid = i;
            if (running >= cutoff) break;
        }
        sum_exp = running;
        probs.resize(last_valid + 1);
        heap.resize(last_valid + 1);
    }

    const float target = rand_val * sum_exp;
    float cum = 0.0f;
    int picked = heap[0].idx;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (cum >= target) {
            picked = heap[i].idx;
            break;
        }
    }
    *out = picked;
}

// ════════════════════════════════════════════════════════════════════════════════
//  4. ViT Vision Tower Kernels (`vision_kernels.cuh` — Exact Block-Major & 2D RoPE)
// ════════════════════════════════════════════════════════════════════════════════

void layernorm_affine_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    int n_rows, int dim, float eps,
    cudaStream_t)
{
    if (n_rows <= 0 || dim <= 0) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* g_u16 = reinterpret_cast<const uint16_t*>(gamma);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(beta);
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);

    moecher_cpu::cpu_parallel_for_chunks(n_rows, 8, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* xr = x_u16 + (size_t)r * dim;
            uint16_t*       yr = o_u16 + (size_t)r * dim;
            float mean = 0.0f;
            for (int i = 0; i < dim; ++i) mean += moecher_cpu::u16_bf16_to_f32(xr[i]);
            mean /= (float)dim;

            float var = 0.0f;
            for (int i = 0; i < dim; ++i) {
                float d = moecher_cpu::u16_bf16_to_f32(xr[i]) - mean;
                var += d * d;
            }
            float rstd = 1.0f / std::sqrt(var / (float)dim + eps);
            for (int i = 0; i < dim; ++i) {
                float v = (moecher_cpu::u16_bf16_to_f32(xr[i]) - mean) * rstd;
                float g = g_u16 ? moecher_cpu::u16_bf16_to_f32(g_u16[i]) : 1.0f;
                float b = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[i]) : 0.0f;
                yr[i] = moecher_cpu::f32_to_u16_bf16(v * g + b);
            }
        }
    });
}

void gelu_bias_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int n_rows, int dim,
    cudaStream_t)
{
    if (n_rows <= 0 || dim <= 0) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(bias);
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);

    moecher_cpu::cpu_parallel_for_chunks(n_rows, 16, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* xr = x_u16 + (size_t)r * dim;
            uint16_t*       yr = o_u16 + (size_t)r * dim;
            for (int d = 0; d < dim; ++d) {
                float v = moecher_cpu::u16_bf16_to_f32(xr[d]) + (b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[d]) : 0.0f);
                float cdf = 0.5f * (1.0f + std::tanh(0.79788456f * (v + 0.044715f * v * v * v)));
                yr[d] = moecher_cpu::f32_to_u16_bf16(v * cdf);
            }
        }
    });
}

void add_residual_bias_bf16_cuda(
    __nv_bfloat16* x,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* bias,
    int n_rows, int dim,
    cudaStream_t)
{
    if (n_rows <= 0 || dim <= 0) return;
    uint16_t*       x_u16 = reinterpret_cast<uint16_t*>(x);
    const uint16_t* r_u16 = reinterpret_cast<const uint16_t*>(residual);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(bias);

    moecher_cpu::cpu_parallel_for_chunks(n_rows, 16, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            uint16_t*       xr = x_u16 + (size_t)r * dim;
            const uint16_t* rr = r_u16 + (size_t)r * dim;
            for (int d = 0; d < dim; ++d) {
                float v = moecher_cpu::u16_bf16_to_f32(xr[d]) + moecher_cpu::u16_bf16_to_f32(rr[d]);
                if (b_u16) v += moecher_cpu::u16_bf16_to_f32(b_u16[d]);
                xr[d] = moecher_cpu::f32_to_u16_bf16(v);
            }
        }
    });
}

void add_bias_bf16_cuda(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int n_rows, int dim,
    cudaStream_t)
{
    if (n_rows <= 0 || dim <= 0 || !x || !bias) return;
    uint16_t*       x_u16 = reinterpret_cast<uint16_t*>(x);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(bias);
    for (int r = 0; r < n_rows; ++r) {
        uint16_t* xr = x_u16 + (size_t)r * dim;
        for (int d = 0; d < dim; ++d) {
            xr[d] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::u16_bf16_to_f32(xr[d]) + moecher_cpu::u16_bf16_to_f32(b_u16[d]));
        }
    }
}

void add_tensors_bf16_cuda(__nv_bfloat16* dst, const __nv_bfloat16* src, size_t count, cudaStream_t s) {
    vector_add_bf16_cuda(dst, src, (int)count, s);
}

void im2col_patch_embed_bf16_cuda(
    __nv_bfloat16* im2col_out,
    const float* img_norm,
    int H, int W,
    int patch_size,
    int temporal_size,
    int in_channels,
    cudaStream_t)
{
    if (!im2col_out || !img_norm || H <= 0 || W <= 0 || patch_size <= 0) return;
    const int H_patches   = H / patch_size;
    const int W_patches   = W / patch_size;
    const int num_patches = H_patches * W_patches;
    const int patch_dim   = in_channels * temporal_size * patch_size * patch_size;
    const int W_blocks    = std::max(1, W / (patch_size * 2));
    uint16_t* out_u16     = reinterpret_cast<uint16_t*>(im2col_out);

    moecher_cpu::cpu_parallel_for_chunks(num_patches, 16, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            int block_idx = p / 4;
            int my  = block_idx / W_blocks;
            int mx  = block_idx % W_blocks;
            int sub = p % 4;
            int py  = my * 2 + (sub / 2);
            int px  = mx * 2 + (sub % 2);
            uint16_t* dst = out_u16 + (size_t)p * patch_dim;

            int k = 0;
            for (int c = 0; c < in_channels; ++c) {
                for (int t = 0; t < temporal_size; ++t) {
                    const float* plane = img_norm + ((size_t)t * in_channels + c) * (size_t)H * W;
                    for (int kh = 0; kh < patch_size; ++kh) {
                        const float* row = plane + (size_t)(py * patch_size + kh) * W + (px * patch_size);
                        for (int kw = 0; kw < patch_size; ++kw) {
                            dst[k++] = moecher_cpu::f32_to_u16_bf16(row[kw]);
                        }
                    }
                }
            }
        }
    });
}

void add_bias_and_posemb_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* pos_embed,
    int num_patches, int dim,
    cudaStream_t)
{
    if (num_patches <= 0 || dim <= 0 || !out) return;
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(bias);
    const uint16_t* p_u16 = reinterpret_cast<const uint16_t*>(pos_embed);
    const int side_patches = std::max(2, (int)std::lrint(std::sqrt((float)num_patches)));
    const int W_blocks = std::max(1, side_patches / 2);

    for (int p = 0; p < num_patches; ++p) {
        int block_idx = p / 4;
        int my  = block_idx / W_blocks;
        int mx  = block_idx % W_blocks;
        int sub = p % 4;
        int py  = my * 2 + (sub / 2);
        int px  = mx * 2 + (sub % 2);
        int pos_row = py * side_patches + px;
        if (pos_row >= num_patches) pos_row = p;

        uint16_t* row = o_u16 + (size_t)p * dim;
        const uint16_t* prow = p_u16 ? (p_u16 + (size_t)pos_row * dim) : nullptr;
        for (int d = 0; d < dim; ++d) {
            float v = moecher_cpu::u16_bf16_to_f32(row[d]);
            if (b_u16) v += moecher_cpu::u16_bf16_to_f32(b_u16[d]);
            if (prow)  v += moecher_cpu::u16_bf16_to_f32(prow[d]);
            row[d] = moecher_cpu::f32_to_u16_bf16(v);
        }
    }
}

void vit_split_qkv_bias_bf16_cuda(
    __nv_bfloat16* Q_out,
    __nv_bfloat16* K_out,
    __nv_bfloat16* V_out,
    const __nv_bfloat16* qkv_in,
    const __nv_bfloat16* bias,
    const float* cos_table,
    const float* sin_table,
    int N, int n_heads, int head_dim,
    cudaStream_t)
{
    if (N <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const int total_dim = n_heads * head_dim;
    const int half_hd   = head_dim / 2;
    const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(qkv_in);
    const uint16_t* b_u16  = reinterpret_cast<const uint16_t*>(bias);
    uint16_t* q_u16 = reinterpret_cast<uint16_t*>(Q_out);
    uint16_t* k_u16 = reinterpret_cast<uint16_t*>(K_out);
    uint16_t* v_u16 = reinterpret_cast<uint16_t*>(V_out);

    moecher_cpu::cpu_parallel_for_chunks(N, 16, [&](int n0, int n1) {
        std::vector<float> sq(head_dim), sk(head_dim);
        for (int n = n0; n < n1; ++n) {
            const uint16_t* in_row = in_u16 + (size_t)n * (3 * total_dim);
            for (int h = 0; h < n_heads; ++h) {
                const int ho = h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    float qb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[ho + d]) : 0.0f;
                    float kb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[total_dim + ho + d]) : 0.0f;
                    float vb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[2 * total_dim + ho + d]) : 0.0f;
                    sq[d] = moecher_cpu::u16_bf16_to_f32(in_row[ho + d]) + qb;
                    sk[d] = moecher_cpu::u16_bf16_to_f32(in_row[total_dim + ho + d]) + kb;
                    float vv = moecher_cpu::u16_bf16_to_f32(in_row[2 * total_dim + ho + d]) + vb;
                    v_u16[(size_t)h * (N * head_dim) + (size_t)n * head_dim + d] = moecher_cpu::f32_to_u16_bf16(vv);
                }
                const size_t out_base = (size_t)h * (N * head_dim) + (size_t)n * head_dim;
                if (cos_table && sin_table) {
                    const float* c_row = cos_table + (size_t)n * head_dim;
                    const float* s_row = sin_table + (size_t)n * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        int partner = (d < half_hd) ? (d + half_hd) : (d - half_hd);
                        float sign  = (d < half_hd) ? -1.0f : 1.0f;
                        float qr = sq[d] * c_row[d] + sign * sq[partner] * s_row[d];
                        float kr = sk[d] * c_row[d] + sign * sk[partner] * s_row[d];
                        q_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(qr);
                        k_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(kr);
                    }
                } else {
                    for (int d = 0; d < head_dim; ++d) {
                        q_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sq[d]);
                        k_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sk[d]);
                    }
                }
            }
        }
    });
}

void vit_split_qkv_bias_window_bf16_cuda(
    __nv_bfloat16* Q_out,
    __nv_bfloat16* K_out,
    __nv_bfloat16* V_out,
    const __nv_bfloat16* qkv_in,
    const __nv_bfloat16* bias,
    const float* cos_table,
    const float* sin_table,
    int N, int n_heads, int head_dim, int window_len,
    cudaStream_t)
{
    if (N <= 0 || n_heads <= 0 || head_dim <= 0 || window_len <= 0) return;
    const int total_dim = n_heads * head_dim;
    const int half_hd   = head_dim / 2;
    const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(qkv_in);
    const uint16_t* b_u16  = reinterpret_cast<const uint16_t*>(bias);
    uint16_t* q_u16 = reinterpret_cast<uint16_t*>(Q_out);
    uint16_t* k_u16 = reinterpret_cast<uint16_t*>(K_out);
    uint16_t* v_u16 = reinterpret_cast<uint16_t*>(V_out);

    moecher_cpu::cpu_parallel_for_chunks(N, 16, [&](int t0, int t1) {
        std::vector<float> sq(head_dim), sk(head_dim);
        for (int t = t0; t < t1; ++t) {
            const uint16_t* in_row = in_u16 + (size_t)t * (3 * total_dim);
            const int w = t / window_len;
            const int i = t % window_len;
            for (int h = 0; h < n_heads; ++h) {
                const int ho = h * head_dim;
                const size_t out_base = ((size_t)w * n_heads + h) * ((size_t)window_len * head_dim) + (size_t)i * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    float qb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[ho + d]) : 0.0f;
                    float kb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[total_dim + ho + d]) : 0.0f;
                    float vb = b_u16 ? moecher_cpu::u16_bf16_to_f32(b_u16[2 * total_dim + ho + d]) : 0.0f;
                    sq[d] = moecher_cpu::u16_bf16_to_f32(in_row[ho + d]) + qb;
                    sk[d] = moecher_cpu::u16_bf16_to_f32(in_row[total_dim + ho + d]) + kb;
                    float vv = moecher_cpu::u16_bf16_to_f32(in_row[2 * total_dim + ho + d]) + vb;
                    v_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(vv);
                }
                if (cos_table && sin_table) {
                    const float* c_row = cos_table + (size_t)t * head_dim;
                    const float* s_row = sin_table + (size_t)t * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        int partner = (d < half_hd) ? (d + half_hd) : (d - half_hd);
                        float sign  = (d < half_hd) ? -1.0f : 1.0f;
                        q_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sq[d] * c_row[d] + sign * sq[partner] * s_row[d]);
                        k_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sk[d] * c_row[d] + sign * sk[partner] * s_row[d]);
                    }
                } else {
                    for (int d = 0; d < head_dim; ++d) {
                        q_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sq[d]);
                        k_u16[out_base + d] = moecher_cpu::f32_to_u16_bf16(sk[d]);
                    }
                }
            }
        }
    });
}

void vit_softmax_bf16_cuda(
    __nv_bfloat16* scores,
    int total_rows, int seq_len, float scale,
    cudaStream_t)
{
    if (total_rows <= 0 || seq_len <= 0 || !scores) return;
    uint16_t* sc_u16 = reinterpret_cast<uint16_t*>(scores);
    moecher_cpu::cpu_parallel_for_chunks(total_rows, 32, [&](int r0, int r1) {
        std::vector<float> tmp((size_t)seq_len);
        for (int r = r0; r < r1; ++r) {
            uint16_t* row = sc_u16 + (size_t)r * seq_len;
            float max_v = -1e38f;
            for (int c = 0; c < seq_len; ++c) {
                float s = moecher_cpu::u16_bf16_to_f32(row[c]) * scale;
                tmp[c] = s;
                if (s > max_v) max_v = s;
            }
            float sum = 0.0f;
            for (int c = 0; c < seq_len; ++c) {
                float e = std::exp(tmp[c] - max_v);
                tmp[c] = e;
                sum += e;
            }
            float inv = 1.0f / std::max(sum, 1e-12f);
            for (int c = 0; c < seq_len; ++c) {
                row[c] = moecher_cpu::f32_to_u16_bf16(tmp[c] * inv);
            }
        }
    });
}

void vit_merge_heads_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* heads,
    int N, int n_heads, int head_dim,
    cudaStream_t)
{
    if (N <= 0 || n_heads <= 0 || head_dim <= 0) return;
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < n_heads; ++h) {
            std::memcpy(
                out + ((size_t)n * n_heads + h) * head_dim,
                heads + ((size_t)h * N + n) * head_dim,
                (size_t)head_dim * sizeof(__nv_bfloat16));
        }
    }
}

void vit_merge_heads_window_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* heads,
    int N, int n_heads, int head_dim, int window_len,
    cudaStream_t)
{
    if (N <= 0 || n_heads <= 0 || head_dim <= 0 || window_len <= 0) return;
    for (int t = 0; t < N; ++t) {
        int w = t / window_len;
        int i = t % window_len;
        for (int h = 0; h < n_heads; ++h) {
            size_t batch_idx = (size_t)w * n_heads + h;
            std::memcpy(
                out + ((size_t)t * n_heads + h) * head_dim,
                heads + (batch_idx * window_len + i) * head_dim,
                (size_t)head_dim * sizeof(__nv_bfloat16));
        }
    }
}

void spatial_merge_gather_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    int H_merged, int W_merged, int dim,
    cudaStream_t)
{
    // Input patches from im2col_patch_embed_bf16_cuda are already in Qwen 2x2 block-major order!
    if (!out || !in || H_merged <= 0 || W_merged <= 0 || dim <= 0) return;
    const size_t total_bytes = (size_t)H_merged * W_merged * (4 * (size_t)dim) * sizeof(__nv_bfloat16);
    if (out != in) std::memcpy(out, in, total_bytes);
}

void permute_patches_by_window_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    const int* window_index,
    int num_blocks, int block_size, int dim,
    cudaStream_t)
{
    if (!out || !in || !window_index || num_blocks <= 0 || block_size <= 0 || dim <= 0) return;
    const size_t blk_elems = (size_t)block_size * dim;
    for (int b = 0; b < num_blocks; ++b) {
        int src_b = window_index[b];
        std::memcpy(out + (size_t)b * blk_elems, in + (size_t)src_b * blk_elems, blk_elems * sizeof(__nv_bfloat16));
    }
}

void unpermute_merged_tokens_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    const int* reverse_indices,
    int num_tokens, int dim,
    cudaStream_t)
{
    if (!out || !in || !reverse_indices || num_tokens <= 0 || dim <= 0) return;
    for (int t = 0; t < num_tokens; ++t) {
        int src_t = reverse_indices[t];
        std::memcpy(out + (size_t)t * dim, in + (size_t)src_t * dim, (size_t)dim * sizeof(__nv_bfloat16));
    }
}

void rms_norm_scaled_batched_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    float target_scale,
    int n, int dim, float eps,
    cudaStream_t)
{
    if (n <= 0 || dim <= 0 || !out || !x) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);
    for (int r = 0; r < n; ++r) {
        const uint16_t* xr = x_u16 + (size_t)r * dim;
        uint16_t*       yr = o_u16 + (size_t)r * dim;
        float sum_sq = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float v = moecher_cpu::u16_bf16_to_f32(xr[i]);
            sum_sq += v * v;
        }
        float s = target_scale / std::sqrt(sum_sq / (float)dim + eps);
        for (int i = 0; i < dim; ++i) yr[i] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::u16_bf16_to_f32(xr[i]) * s);
    }
}

void visual_carrier_removal_and_align_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    float* d_col_mean_scratch,
    const __nv_bfloat16* d_embed_mean,
    float target_scale,
    int n, int dim, float eps,
    cudaStream_t)
{
    if (n <= 0 || dim <= 0 || !out || !x) return;
    std::vector<float> local_mean;
    float* col_mean = d_col_mean_scratch;
    if (!col_mean) {
        local_mean.assign((size_t)dim, 0.0f);
        col_mean = local_mean.data();
    } else {
        std::memset(col_mean, 0, (size_t)dim * sizeof(float));
    }

    const uint16_t* x_u16  = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* em_u16 = reinterpret_cast<const uint16_t*>(d_embed_mean);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    for (int r = 0; r < n; ++r) {
        const uint16_t* xr = x_u16 + (size_t)r * dim;
        for (int d = 0; d < dim; ++d) col_mean[d] += moecher_cpu::u16_bf16_to_f32(xr[d]);
    }
    for (int d = 0; d < dim; ++d) col_mean[d] /= (float)n;

    for (int r = 0; r < n; ++r) {
        const uint16_t* xr = x_u16 + (size_t)r * dim;
        uint16_t*       yr = o_u16 + (size_t)r * dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float v = moecher_cpu::u16_bf16_to_f32(xr[d]) - col_mean[d];
            sum_sq += v * v;
        }
        float rscale = target_scale / std::sqrt(sum_sq / (float)dim + eps);
        for (int d = 0; d < dim; ++d) {
            float v = (moecher_cpu::u16_bf16_to_f32(xr[d]) - col_mean[d]) * rscale;
            if (em_u16) v += moecher_cpu::u16_bf16_to_f32(em_u16[d]);
            yr[d] = moecher_cpu::f32_to_u16_bf16(v);
        }
    }
}

void norm_cap_bf16_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    float max_norm,
    int n, int dim, float eps,
    cudaStream_t)
{
    if (n <= 0 || dim <= 0 || !out || !x) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x);
    uint16_t*       o_u16 = reinterpret_cast<uint16_t*>(out);
    for (int r = 0; r < n; ++r) {
        const uint16_t* xr = x_u16 + (size_t)r * dim;
        uint16_t*       yr = o_u16 + (size_t)r * dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float v = moecher_cpu::u16_bf16_to_f32(xr[d]);
            sum_sq += v * v;
        }
        float norm_v = std::sqrt(sum_sq + eps);
        float scale  = (norm_v > max_norm) ? (max_norm / norm_v) : 1.0f;
        for (int d = 0; d < dim; ++d) yr[d] = moecher_cpu::f32_to_u16_bf16(moecher_cpu::u16_bf16_to_f32(xr[d]) * scale);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  5. Qwen 3.8 Gated GQA, Qwen 2.5 / Nemotron Ungated GQA & Gated DeltaNet
// ════════════════════════════════════════════════════════════════════════════════

void gqa_attention_decode_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const __nv_bfloat16* new_k,
    const __nv_bfloat16* new_v,
    int n_q_heads, int n_kv_heads, int head_dim, int pos, int max_seq_len,
    cudaStream_t)
{
    if (n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;
    const int eff_pos = std::clamp(pos, 0, std::max(0, max_seq_len - 1));
    if (new_k && k_cache) std::memcpy(k_cache + (size_t)eff_pos * n_kv_heads * head_dim, new_k, (size_t)n_kv_heads * head_dim * sizeof(__nv_bfloat16));
    if (new_v && v_cache) std::memcpy(v_cache + (size_t)eff_pos * n_kv_heads * head_dim, new_v, (size_t)n_kv_heads * head_dim * sizeof(__nv_bfloat16));

    const int group_size = std::max(1, n_q_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const uint16_t* q_u16  = reinterpret_cast<const uint16_t*>(q);
    const uint16_t* kc_u16 = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* vc_u16 = reinterpret_cast<const uint16_t*>(v_cache);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    moecher_cpu::cpu_parallel_for_chunks(n_q_heads, 1, [&](int h0, int h1) {
        std::vector<float> q_f((size_t)head_dim);
        std::vector<float> acc((size_t)head_dim);
        for (int qh = h0; qh < h1; ++qh) {
            const int kv_h = qh / group_size;
            moecher_cpu::bf16_to_f32_vec_avx2(q_u16 + (size_t)qh * head_dim, q_f.data(), head_dim);
            for (int d = 0; d < head_dim; ++d) q_f[d] *= scale;

            float m_val = -1e38f;
            float l_val = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int t = 0; t <= eff_pos; ++t) {
                const size_t off = ((size_t)t * n_kv_heads + kv_h) * head_dim;
                float score = moecher_cpu::dot_bf16_f32_avx2(kc_u16 + off, q_f.data(), head_dim);
                if (score > m_val) {
                    float alpha = (m_val <= -1e37f) ? 0.0f : std::exp(m_val - score);
                    m_val = score;
                    l_val = l_val * alpha + 1.0f;
                    const uint16_t* vt = vc_u16 + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + moecher_cpu::u16_bf16_to_f32(vt[d]);
                } else if (score > m_val - 25.0f) {
                    float w = std::exp(score - m_val);
                    l_val += w;
                    const uint16_t* vt = vc_u16 + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] += w * moecher_cpu::u16_bf16_to_f32(vt[d]);
                }
            }

            float inv_l = 1.0f / std::max(l_val, 1e-9f);
            uint16_t* dst = o_u16 + (size_t)qh * head_dim;
            for (int d = 0; d < head_dim; ++d) dst[d] = moecher_cpu::f32_to_u16_bf16(acc[d] * inv_l);
        }
    });
}

void qwen_gqa_decode_gated_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q_and_gate,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta,
    float eps,
    cudaStream_t,
    int cache_pos)
{
    if (n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;
    const int pos = d_pos ? d_pos[0] : pos_scalar;
    const int c_pos = std::clamp((cache_pos >= 0) ? cache_pos : pos, 0, std::max(0, max_seq_len - 1));
    const int rotary_dim = std::min(64, head_dim);
    const int half_rot   = rotary_dim / 2;

    uint16_t*       k_u16  = reinterpret_cast<uint16_t*>(k);
    const uint16_t* v_u16  = reinterpret_cast<const uint16_t*>(v);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm_w);
    uint16_t*       kc_u16 = reinterpret_cast<uint16_t*>(k_cache);
    uint16_t*       vc_u16 = reinterpret_cast<uint16_t*>(v_cache);
    const uint16_t* qg_u16 = reinterpret_cast<const uint16_t*>(q_and_gate);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    auto is_unit_centered = [&](const uint16_t* nw) -> bool {
        if (!nw) return false;
        int chk = std::min(head_dim, 64);
        float s = 0.0f;
        for (int d = 0; d < chk; ++d) s += moecher_cpu::u16_bf16_to_f32(nw[d]);
        return (s / (float)chk) < 0.5f;
    };
    const bool q_one_c = is_unit_centered(qn_u16);
    const bool k_one_c = is_unit_centered(kn_u16);

    if (k_u16 && v_u16 && kc_u16 && vc_u16) {
        std::vector<float> kv_f((size_t)head_dim);
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            uint16_t* kv_in = k_u16 + (size_t)kh * head_dim;
            float sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float val = moecher_cpu::u16_bf16_to_f32(kv_in[d]);
                kv_f[d] = val;
                sq += val * val;
            }
            if (kn_u16) {
                float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                for (int d = 0; d < head_dim; ++d) {
                    float nw = moecher_cpu::u16_bf16_to_f32(kn_u16[d]);
                    kv_f[d] *= rrms * (k_one_c ? (1.0f + nw) : nw);
                }
            }
            for (int i = 0; i < half_rot; ++i) {
                float angle = (float)pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                float ca = std::cos(angle), sa = std::sin(angle);
                float k0 = kv_f[i], k1 = kv_f[i + half_rot];
                kv_f[i]            = k0 * ca - k1 * sa;
                kv_f[i + half_rot] = k0 * sa + k1 * ca;
            }
            size_t coff = ((size_t)c_pos * n_kv_heads + kh) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                uint16_t kb = moecher_cpu::f32_to_u16_bf16(kv_f[d]);
                kv_in[d] = kb;
                kc_u16[coff + d] = kb;
                vc_u16[coff + d] = v_u16[(size_t)kh * head_dim + d];
            }
        }
    }

    const int group_size = std::max(1, n_q_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);

    moecher_cpu::cpu_parallel_for_chunks(n_q_heads, 1, [&](int h0, int h1) {
        std::vector<float> q_f((size_t)head_dim);
        std::vector<float> acc((size_t)head_dim);
        for (int qh = h0; qh < h1; ++qh) {
            const int kh = qh / group_size;
            const uint16_t* q_in    = qg_u16 + (size_t)qh * (2 * head_dim);
            const uint16_t* gate_in = q_in + head_dim;

            float sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float val = moecher_cpu::u16_bf16_to_f32(q_in[d]);
                q_f[d] = val;
                sq += val * val;
            }
            if (qn_u16) {
                float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                for (int d = 0; d < head_dim; ++d) {
                    float nw = moecher_cpu::u16_bf16_to_f32(qn_u16[d]);
                    q_f[d] *= rrms * (q_one_c ? (1.0f + nw) : nw);
                }
            }
            for (int i = 0; i < half_rot; ++i) {
                float angle = (float)pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                float ca = std::cos(angle), sa = std::sin(angle);
                float q0 = q_f[i], q1 = q_f[i + half_rot];
                q_f[i]            = q0 * ca - q1 * sa;
                q_f[i + half_rot] = q0 * sa + q1 * ca;
            }
            for (int d = 0; d < head_dim; ++d) q_f[d] *= scale;

            float m_val = -1e38f, l_val = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int t = 0; t <= c_pos; ++t) {
                const size_t off = ((size_t)t * n_kv_heads + kh) * head_dim;
                float score = moecher_cpu::dot_bf16_f32_avx2(kc_u16 + off, q_f.data(), head_dim);
                if (score > m_val) {
                    float alpha = (m_val <= -1e37f) ? 0.0f : std::exp(m_val - score);
                    m_val = score;
                    l_val = l_val * alpha + 1.0f;
                    const uint16_t* vt = vc_u16 + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + moecher_cpu::u16_bf16_to_f32(vt[d]);
                } else if (score > m_val - 25.0f) {
                    float w = std::exp(score - m_val);
                    l_val += w;
                    const uint16_t* vt = vc_u16 + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] += w * moecher_cpu::u16_bf16_to_f32(vt[d]);
                }
            }

            float inv_l = 1.0f / (l_val + 1e-8f);
            uint16_t* out_vec = o_u16 + (size_t)qh * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float g = moecher_cpu::u16_bf16_to_f32(gate_in[d]);
                float sig = 1.0f / (1.0f + std::exp(-g));
                out_vec[d] = moecher_cpu::f32_to_u16_bf16(acc[d] * inv_l * sig);
            }
        }
    });
}

void qwen_gqa_decode_gated_fp8_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q_and_gate,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int M,
    int max_seq_len,
    float rope_theta,
    float eps,
    cudaStream_t)
{
    if (M <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;
    const int rotary_dim = std::min(64, head_dim);
    const int half_rot   = rotary_dim / 2;

    uint16_t*       k_u16  = reinterpret_cast<uint16_t*>(k);
    const uint16_t* v_u16  = reinterpret_cast<const uint16_t*>(v);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm_w);
    const uint16_t* qg_u16 = reinterpret_cast<const uint16_t*>(q_and_gate);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    // 1. Write all M KV tokens into FP8 E4M3 cache (unit-centered 1.0 + norm_w per Qwen 3.8 CUDA kernel)
    if (k_u16 && v_u16 && k_cache && v_cache) {
        std::vector<float> kv_f((size_t)head_dim);
        for (int m = 0; m < M; ++m) {
            const int pos = d_pos ? d_pos[m] : (pos_scalar + m);
            if (pos < 0 || pos >= max_seq_len) continue;
            for (int kh = 0; kh < n_kv_heads; ++kh) {
                const size_t in_off = ((size_t)m * n_kv_heads + kh) * head_dim;
                uint16_t* kv_in = k_u16 + in_off;
                float sq = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float val = moecher_cpu::u16_bf16_to_f32(kv_in[d]);
                    kv_f[d] = val;
                    sq += val * val;
                }
                if (kn_u16) {
                    float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                    for (int d = 0; d < head_dim; ++d) {
                        kv_f[d] *= rrms * (1.0f + moecher_cpu::u16_bf16_to_f32(kn_u16[d]));
                    }
                }
                for (int i = 0; i < half_rot; ++i) {
                    float angle = (float)pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                    float ca = std::cos(angle), sa = std::sin(angle);
                    float k0 = kv_f[i], k1 = kv_f[i + half_rot];
                    kv_f[i]            = k0 * ca - k1 * sa;
                    kv_f[i + half_rot] = k0 * sa + k1 * ca;
                }
                const size_t coff = ((size_t)pos * n_kv_heads + kh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    kv_in[d] = moecher_cpu::f32_to_u16_bf16(kv_f[d]);
                    k_cache[coff + d] = moecher_cpu::f32_to_fp8_e4m3(kv_f[d]);
                    v_cache[coff + d] = moecher_cpu::f32_to_fp8_e4m3(moecher_cpu::u16_bf16_to_f32(v_u16[in_off + d]));
                }
            }
        }
    }

    // 2. Parallel Online-Softmax Attention across (M * n_q_heads)
    const int group_size = std::max(1, n_q_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const int total_work = M * n_q_heads;

    moecher_cpu::cpu_parallel_for_chunks(total_work, 1, [&](int w0, int w1) {
        std::vector<float> q_f((size_t)head_dim);
        std::vector<float> acc((size_t)head_dim);
        for (int wid = w0; wid < w1; ++wid) {
            const int m  = wid / n_q_heads;
            const int qh = wid % n_q_heads;
            const int kh = qh / group_size;
            int pos = d_pos ? d_pos[m] : (pos_scalar + m);
            pos = std::clamp(pos, 0, std::max(0, max_seq_len - 1));

            const uint16_t* q_in    = qg_u16 + ((size_t)m * n_q_heads + qh) * (2 * head_dim);
            const uint16_t* gate_in = q_in + head_dim;

            float sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float val = moecher_cpu::u16_bf16_to_f32(q_in[d]);
                q_f[d] = val;
                sq += val * val;
            }
            if (qn_u16) {
                float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                for (int d = 0; d < head_dim; ++d) {
                    q_f[d] *= rrms * (1.0f + moecher_cpu::u16_bf16_to_f32(qn_u16[d]));
                }
            }
            for (int i = 0; i < half_rot; ++i) {
                float angle = (float)pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                float ca = std::cos(angle), sa = std::sin(angle);
                float q0 = q_f[i], q1 = q_f[i + half_rot];
                q_f[i]            = q0 * ca - q1 * sa;
                q_f[i + half_rot] = q0 * sa + q1 * ca;
            }
            for (int d = 0; d < head_dim; ++d) q_f[d] *= scale;

            float m_val = -1e38f, l_val = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int t = 0; t <= pos; ++t) {
                const size_t off = ((size_t)t * n_kv_heads + kh) * head_dim;
                const uint8_t* kt = k_cache + off;
                float score = 0.0f;
                for (int d = 0; d < head_dim; ++d) score += q_f[d] * moecher_cpu::fp8_e4m3_to_f32(kt[d]);
                if (score > m_val) {
                    float alpha = (m_val <= -1e37f) ? 0.0f : std::exp(m_val - score);
                    m_val = score;
                    l_val = l_val * alpha + 1.0f;
                    const uint8_t* vt = v_cache + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + moecher_cpu::fp8_e4m3_to_f32(vt[d]);
                } else if (score > m_val - 25.0f) {
                    float w = std::exp(score - m_val);
                    l_val += w;
                    const uint8_t* vt = v_cache + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] += w * moecher_cpu::fp8_e4m3_to_f32(vt[d]);
                }
            }

            float inv_l = 1.0f / (l_val + 1e-8f);
            uint16_t* out_vec = o_u16 + ((size_t)m * n_q_heads + qh) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float g = moecher_cpu::u16_bf16_to_f32(gate_in[d]);
                float sig = 1.0f / (1.0f + std::exp(-g));
                out_vec[d] = moecher_cpu::f32_to_u16_bf16(acc[d] * inv_l * sig);
            }
        }
    });
}

void qwen_gqa_decode_gated_fp8_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q_and_gate,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta,
    float eps,
    cudaStream_t s)
{
    qwen_gqa_decode_gated_fp8_batch_cuda(
        out, q_and_gate, k, v, q_norm_w, k_norm_w,
        k_cache, v_cache, n_q_heads, n_kv_heads, head_dim,
        d_pos, pos_scalar, 1, max_seq_len, rope_theta, eps, s);
}

void qwen_gqa_decode_tree_fp8_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q_and_gate,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    const uint64_t* d_ancestor_mask,
    int pos_base,
    int M,
    int max_seq_len,
    float rope_theta,
    float eps,
    cudaStream_t s)
{
    if (!d_ancestor_mask) {
        qwen_gqa_decode_gated_fp8_batch_cuda(
            out, q_and_gate, k, v, q_norm_w, k_norm_w,
            k_cache, v_cache, n_q_heads, n_kv_heads, head_dim,
            d_pos, pos_base, M, max_seq_len, rope_theta, eps, s);
        return;
    }
    if (M <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;

    const int rotary_dim = std::min(64, head_dim);
    const int half_rot   = rotary_dim / 2;
    uint16_t*       k_u16  = reinterpret_cast<uint16_t*>(k);
    const uint16_t* v_u16  = reinterpret_cast<const uint16_t*>(v);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm_w);
    const uint16_t* qg_u16 = reinterpret_cast<const uint16_t*>(q_and_gate);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    // Tree nodes store into slot (pos_base + m), while RoPE uses logical tree depth d_pos[m]
    if (k_u16 && v_u16 && k_cache && v_cache) {
        std::vector<float> kv_f((size_t)head_dim);
        for (int m = 0; m < M; ++m) {
            const int rope_pos  = d_pos ? d_pos[m] : (pos_base + m);
            const int cache_pos = pos_base + m;
            if (cache_pos < 0 || cache_pos >= max_seq_len) continue;
            for (int kh = 0; kh < n_kv_heads; ++kh) {
                const size_t in_off = ((size_t)m * n_kv_heads + kh) * head_dim;
                uint16_t* kv_in = k_u16 + in_off;
                float sq = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float val = moecher_cpu::u16_bf16_to_f32(kv_in[d]);
                    kv_f[d] = val;
                    sq += val * val;
                }
                if (kn_u16) {
                    float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                    for (int d = 0; d < head_dim; ++d) kv_f[d] *= rrms * (1.0f + moecher_cpu::u16_bf16_to_f32(kn_u16[d]));
                }
                for (int i = 0; i < half_rot; ++i) {
                    float angle = (float)rope_pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                    float ca = std::cos(angle), sa = std::sin(angle);
                    float k0 = kv_f[i], k1 = kv_f[i + half_rot];
                    kv_f[i]            = k0 * ca - k1 * sa;
                    kv_f[i + half_rot] = k0 * sa + k1 * ca;
                }
                const size_t coff = ((size_t)cache_pos * n_kv_heads + kh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    kv_in[d] = moecher_cpu::f32_to_u16_bf16(kv_f[d]);
                    k_cache[coff + d] = moecher_cpu::f32_to_fp8_e4m3(kv_f[d]);
                    v_cache[coff + d] = moecher_cpu::f32_to_fp8_e4m3(moecher_cpu::u16_bf16_to_f32(v_u16[in_off + d]));
                }
            }
        }
    }

    const int group_size = std::max(1, n_q_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const int max_cache_t = std::min(pos_base + M - 1, max_seq_len - 1);

    moecher_cpu::cpu_parallel_for_chunks(M * n_q_heads, 1, [&](int w0, int w1) {
        std::vector<float> q_f((size_t)head_dim);
        std::vector<float> acc((size_t)head_dim);
        for (int wid = w0; wid < w1; ++wid) {
            const int m  = wid / n_q_heads;
            const int qh = wid % n_q_heads;
            const int kh = qh / group_size;
            const int rope_pos = d_pos ? d_pos[m] : (pos_base + m);
            const uint64_t mask = d_ancestor_mask[m];

            const uint16_t* q_in    = qg_u16 + ((size_t)m * n_q_heads + qh) * (2 * head_dim);
            const uint16_t* gate_in = q_in + head_dim;

            float sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float val = moecher_cpu::u16_bf16_to_f32(q_in[d]);
                q_f[d] = val;
                sq += val * val;
            }
            if (qn_u16) {
                float rrms = 1.0f / std::sqrt(sq / (float)head_dim + eps);
                for (int d = 0; d < head_dim; ++d) q_f[d] *= rrms * (1.0f + moecher_cpu::u16_bf16_to_f32(qn_u16[d]));
            }
            for (int i = 0; i < half_rot; ++i) {
                float angle = (float)rope_pos / std::pow(rope_theta, (float)(2 * i) / (float)rotary_dim);
                float ca = std::cos(angle), sa = std::sin(angle);
                float q0 = q_f[i], q1 = q_f[i + half_rot];
                q_f[i]            = q0 * ca - q1 * sa;
                q_f[i + half_rot] = q0 * sa + q1 * ca;
            }
            for (int d = 0; d < head_dim; ++d) q_f[d] *= scale;

            float m_val = -1e38f, l_val = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int t = 0; t <= max_cache_t; ++t) {
                if (t >= pos_base) {
                    int tree_slot = t - pos_base;
                    if (tree_slot >= 64 || ((mask >> tree_slot) & 1ULL) == 0ULL) continue;
                }
                const size_t off = ((size_t)t * n_kv_heads + kh) * head_dim;
                const uint8_t* kt = k_cache + off;
                float score = 0.0f;
                for (int d = 0; d < head_dim; ++d) score += q_f[d] * moecher_cpu::fp8_e4m3_to_f32(kt[d]);
                if (score > m_val) {
                    float alpha = (m_val <= -1e37f) ? 0.0f : std::exp(m_val - score);
                    m_val = score;
                    l_val = l_val * alpha + 1.0f;
                    const uint8_t* vt = v_cache + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + moecher_cpu::fp8_e4m3_to_f32(vt[d]);
                } else if (score > m_val - 25.0f) {
                    float w = std::exp(score - m_val);
                    l_val += w;
                    const uint8_t* vt = v_cache + off;
                    for (int d = 0; d < head_dim; ++d) acc[d] += w * moecher_cpu::fp8_e4m3_to_f32(vt[d]);
                }
            }

            float inv_l = 1.0f / (l_val + 1e-8f);
            uint16_t* out_vec = o_u16 + ((size_t)m * n_q_heads + qh) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float g = moecher_cpu::u16_bf16_to_f32(gate_in[d]);
                out_vec[d] = moecher_cpu::f32_to_u16_bf16(acc[d] * inv_l / (1.0f + std::exp(-g)));
            }
        }
    });
}

void qwen2_gqa_decode_fp8_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int M,
    int max_seq_len,
    float rope_theta,
    float eps,
    const int32_t* d_mrope_pos,
    cudaStream_t)
{
    if (M <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;
    uint16_t*       k_u16  = reinterpret_cast<uint16_t*>(k);
    const uint16_t* v_u16  = reinterpret_cast<const uint16_t*>(v);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm_w);
    const uint16_t* q_u16  = reinterpret_cast<const uint16_t*>(q);
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);

    const int v_start  = d_mrope_pos ? d_mrope_pos[0] : -1;
    const int v_num    = d_mrope_pos ? d_mrope_pos[1] : 0;
    const int half_rot = head_dim / 2;

    if (k_u16 && v_u16 && k_cache && v_cache) {
        std::vector<float> s_k((size_t)head_dim);
        for (int m = 0; m < M; ++m) {
            const int pos = d_pos ? d_pos[m] : (pos_scalar + m);
            if (pos < 0 || pos >= max_seq_len) continue;
            for (int kh = 0; kh < n_kv_heads; ++kh) {
                const size_t in_off = ((size_t)m * n_kv_heads + kh) * head_dim;
                uint16_t* kv_in = k_u16 + in_off;
                float k_sq = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    float val = moecher_cpu::u16_bf16_to_f32(kv_in[i]);
                    s_k[i] = val;
                    k_sq += val * val;
                }
                if (kn_u16) {
                    float rrms = 1.0f / std::sqrt(k_sq / (float)head_dim + eps);
                    for (int i = 0; i < head_dim; ++i) s_k[i] *= rrms * moecher_cpu::u16_bf16_to_f32(kn_u16[i]);
                }
                if (rope_theta > 0.0f) {
                    for (int i = 0; i < half_rot; ++i) {
                        int eff_pos = moecher_cpu_models::qwen2_mrope_eff_pos(pos, i, v_start, v_num);
                        float angle = (float)eff_pos / std::pow(rope_theta, (float)(2 * i) / (float)head_dim);
                        float ca = std::cos(angle), sa = std::sin(angle);
                        float k0 = s_k[i], k1 = s_k[i + half_rot];
                        s_k[i]            = k0 * ca - k1 * sa;
                        s_k[i + half_rot] = k0 * sa + k1 * ca;
                    }
                }
                const size_t coff = ((size_t)pos * n_kv_heads + kh) * head_dim;
                for (int i = 0; i < head_dim; ++i) {
                    kv_in[i] = moecher_cpu::f32_to_u16_bf16(s_k[i]);
                    k_cache[coff + i] = moecher_cpu::f32_to_fp8_e4m3(s_k[i]);
                    v_cache[coff + i] = moecher_cpu::f32_to_fp8_e4m3(moecher_cpu::u16_bf16_to_f32(v_u16[in_off + i]));
                }
            }
        }
    }

    const int group_size = std::max(1, n_q_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);

    moecher_cpu::cpu_parallel_for_chunks(M * n_q_heads, 1, [&](int w0, int w1) {
        std::vector<float> s_q((size_t)head_dim);
        std::vector<float> acc((size_t)head_dim);
        for (int wid = w0; wid < w1; ++wid) {
            const int m  = wid / n_q_heads;
            const int qh = wid % n_q_heads;
            const int kh = qh / group_size;
            int pos = d_pos ? d_pos[m] : (pos_scalar + m);
            pos = std::clamp(pos, 0, std::max(0, max_seq_len - 1));

            const uint16_t* q_in = q_u16 + ((size_t)m * n_q_heads + qh) * head_dim;
            float q_sq = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                float val = moecher_cpu::u16_bf16_to_f32(q_in[i]);
                s_q[i] = val;
                q_sq += val * val;
            }
            if (qn_u16) {
                float rrms = 1.0f / std::sqrt(q_sq / (float)head_dim + eps);
                for (int i = 0; i < head_dim; ++i) s_q[i] *= rrms * moecher_cpu::u16_bf16_to_f32(qn_u16[i]);
            }
            if (rope_theta > 0.0f) {
                for (int i = 0; i < half_rot; ++i) {
                    int eff_pos = moecher_cpu_models::qwen2_mrope_eff_pos(pos, i, v_start, v_num);
                    float angle = (float)eff_pos / std::pow(rope_theta, (float)(2 * i) / (float)head_dim);
                    float ca = std::cos(angle), sa = std::sin(angle);
                    float q0 = s_q[i], q1 = s_q[i + half_rot];
                    s_q[i]            = q0 * ca - q1 * sa;
                    s_q[i + half_rot] = q0 * sa + q1 * ca;
                }
            }
            for (int i = 0; i < head_dim; ++i) s_q[i] *= scale;

            float m_val = -1e38f, l_val = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int t = 0; t <= pos; ++t) {
                const size_t off = ((size_t)t * n_kv_heads + kh) * head_dim;
                const uint8_t* kt = k_cache + off;
                float score = 0.0f;
                for (int i = 0; i < head_dim; ++i) score += s_q[i] * moecher_cpu::fp8_e4m3_to_f32(kt[i]);
                if (score > m_val) {
                    float alpha = (m_val <= -1e37f) ? 0.0f : std::exp(m_val - score);
                    m_val = score;
                    l_val = l_val * alpha + 1.0f;
                    const uint8_t* vt = v_cache + off;
                    for (int i = 0; i < head_dim; ++i) acc[i] = acc[i] * alpha + moecher_cpu::fp8_e4m3_to_f32(vt[i]);
                } else if (score > m_val - 25.0f) {
                    float w = std::exp(score - m_val);
                    l_val += w;
                    const uint8_t* vt = v_cache + off;
                    for (int i = 0; i < head_dim; ++i) acc[i] += w * moecher_cpu::fp8_e4m3_to_f32(vt[i]);
                }
            }

            float inv_l = 1.0f / (l_val + 1e-8f);
            uint16_t* out_vec = o_u16 + ((size_t)m * n_q_heads + qh) * head_dim;
            for (int i = 0; i < head_dim; ++i) out_vec[i] = moecher_cpu::f32_to_u16_bf16(acc[i] * inv_l);
        }
    });
}

void qwen2_gqa_decode_fp8_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta,
    float eps,
    const int32_t* d_mrope_pos,
    cudaStream_t s)
{
    qwen2_gqa_decode_fp8_batch_cuda(
        out, q, k, v, q_norm_w, k_norm_w,
        k_cache, v_cache, n_q_heads, n_kv_heads, head_dim,
        d_pos, pos_scalar, 1, max_seq_len, rope_theta, eps, d_mrope_pos, s);
}

void deltanet_linear_attention_decode_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in_qkv,
    const __nv_bfloat16* in_z,
    const __nv_bfloat16* in_a,
    const __nv_bfloat16* in_b,
    const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* in_conv_state,
    __nv_bfloat16* out_conv_state,
    __nv_bfloat16* slot_conv_0,
    __nv_bfloat16* slot_conv_1,
    __nv_bfloat16* slot_conv_2,
    __nv_bfloat16* slot_conv_3,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* in_ssm_state,
    __nv_bfloat16* out_ssm_state,
    __nv_bfloat16* slot_ssm_0,
    __nv_bfloat16* slot_ssm_1,
    __nv_bfloat16* slot_ssm_2,
    __nv_bfloat16* slot_ssm_3,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    int M,
    cudaStream_t)
{
    if (M <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || head_dim <= 0) return;
    const int channels = (2 * num_k_heads + num_v_heads) * head_dim;
    const int v_dim    = num_v_heads * head_dim;

    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(in_qkv);
    const uint16_t* z_u16   = reinterpret_cast<const uint16_t*>(in_z);
    const uint16_t* a_u16   = reinterpret_cast<const uint16_t*>(in_a);
    const uint16_t* b_u16   = reinterpret_cast<const uint16_t*>(in_b);
    const uint16_t* cw_u16  = reinterpret_cast<const uint16_t*>(conv1d_w);
    const uint16_t* ics_u16 = reinterpret_cast<const uint16_t*>(in_conv_state);
    uint16_t*       ocs_u16 = reinterpret_cast<uint16_t*>(out_conv_state);
    const uint16_t* al_u16  = reinterpret_cast<const uint16_t*>(A_log);
    const uint16_t* dt_u16  = reinterpret_cast<const uint16_t*>(dt_bias);
    const uint16_t* nw_u16  = reinterpret_cast<const uint16_t*>(norm_w);
    const uint16_t* iss_u16 = reinterpret_cast<const uint16_t*>(in_ssm_state);
    uint16_t*       oss_u16 = reinterpret_cast<uint16_t*>(out_ssm_state);
    uint16_t*       out_u16 = reinterpret_cast<uint16_t*>(out);

    __nv_bfloat16* slot_c[4] = {slot_conv_0, slot_conv_1, slot_conv_2, slot_conv_3};
    __nv_bfloat16* slot_s[4] = {slot_ssm_0,  slot_ssm_1,  slot_ssm_2,  slot_ssm_3};

    // 1. Causal 4-tap Conv1D + SiLU across all M tokens
    std::vector<float> conv_f((size_t)M * channels);
    moecher_cpu::cpu_parallel_for_chunks(channels, 256, [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            const uint16_t* ics = ics_u16 + (size_t)c * 4;
            const uint16_t* cw  = cw_u16  + (size_t)c * 4;
            float s0 = moecher_cpu::u16_bf16_to_f32(ics[0]);
            float s1 = moecher_cpu::u16_bf16_to_f32(ics[1]);
            float s2 = moecher_cpu::u16_bf16_to_f32(ics[2]);
            float s3 = moecher_cpu::u16_bf16_to_f32(ics[3]);
            float w0 = moecher_cpu::u16_bf16_to_f32(cw[0]);
            float w1 = moecher_cpu::u16_bf16_to_f32(cw[1]);
            float w2 = moecher_cpu::u16_bf16_to_f32(cw[2]);
            float w3 = moecher_cpu::u16_bf16_to_f32(cw[3]);

            for (int m = 0; m < M; ++m) {
                s0 = s1; s1 = s2; s2 = s3;
                s3 = moecher_cpu::u16_bf16_to_f32(qkv_u16[(size_t)m * channels + c]);
                // Match BF16 intermediate rounding of deltanet_conv_kernel
                float r0 = moecher_cpu::u16_bf16_to_f32(moecher_cpu::f32_to_u16_bf16(s0));
                float r1 = moecher_cpu::u16_bf16_to_f32(moecher_cpu::f32_to_u16_bf16(s1));
                float r2 = moecher_cpu::u16_bf16_to_f32(moecher_cpu::f32_to_u16_bf16(s2));
                float r3 = moecher_cpu::u16_bf16_to_f32(moecher_cpu::f32_to_u16_bf16(s3));
                float val = r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3;
                float silu_v = val / (1.0f + std::exp(-val));
                conv_f[(size_t)m * channels + c] = moecher_cpu::u16_bf16_to_f32(moecher_cpu::f32_to_u16_bf16(silu_v));

                if (m < 4 && slot_c[m] != nullptr) {
                    uint16_t* sc = reinterpret_cast<uint16_t*>(slot_c[m]) + (size_t)c * 4;
                    sc[0] = moecher_cpu::f32_to_u16_bf16(s0);
                    sc[1] = moecher_cpu::f32_to_u16_bf16(s1);
                    sc[2] = moecher_cpu::f32_to_u16_bf16(s2);
                    sc[3] = moecher_cpu::f32_to_u16_bf16(s3);
                }
            }
            if (ocs_u16) {
                uint16_t* ocs = ocs_u16 + (size_t)c * 4;
                ocs[0] = moecher_cpu::f32_to_u16_bf16(s0);
                ocs[1] = moecher_cpu::f32_to_u16_bf16(s1);
                ocs[2] = moecher_cpu::f32_to_u16_bf16(s2);
                ocs[3] = moecher_cpu::f32_to_u16_bf16(s3);
            }
        }
    });

    // 2. Parallel AVX2 Recurrent Gated DeltaNet Step across all num_v_heads (48 heads!)
    const int heads_per_k = std::max(1, num_v_heads / num_k_heads);
    const float q_scale = 1.0f / std::sqrt((float)head_dim);

    moecher_cpu::cpu_parallel_for_chunks(num_v_heads, 1, [&](int h0, int h1) {
        std::vector<float> S((size_t)head_dim * head_dim);
        std::vector<float> q_vec((size_t)head_dim);
        std::vector<float> k_vec((size_t)head_dim);
        std::vector<float> kv_mem((size_t)head_dim);
        std::vector<float> out_h((size_t)head_dim);

        for (int h = h0; h < h1; ++h) {
            const int k_h = h / heads_per_k;
            const size_t state_elems = (size_t)head_dim * head_dim;
            moecher_cpu::bf16_to_f32_vec_avx2(iss_u16 + (size_t)h * state_elems, S.data(), (int)state_elems);

            const float a_exp = std::exp(moecher_cpu::u16_bf16_to_f32(al_u16[h]));
            const float dt_b  = moecher_cpu::u16_bf16_to_f32(dt_u16[h]);

            for (int m = 0; m < M; ++m) {
                const float* cm = conv_f.data() + (size_t)m * channels;
                const float* q_in = cm + (size_t)k_h * head_dim;
                const float* k_in = cm + (size_t)(num_k_heads + k_h) * head_dim;
                const float* v_in = cm + (size_t)(2 * num_k_heads * head_dim + h * head_dim);

                float a_val = moecher_cpu::u16_bf16_to_f32(a_u16[(size_t)m * num_v_heads + h]);
                float b_val = moecher_cpu::u16_bf16_to_f32(b_u16[(size_t)m * num_v_heads + h]);
                float beta  = 1.0f / (1.0f + std::exp(-b_val));
                float val_a = a_val + dt_b;
                float sp_a  = (val_a > 20.0f) ? val_a : std::log1pf(std::exp(val_a));
                float decay = std::exp(-a_exp * sp_a);

                float q_sq = moecher_cpu::dot_f32_avx2(q_in, q_in, head_dim);
                float k_sq = moecher_cpu::dot_f32_avx2(k_in, k_in, head_dim);
                float rq = (1.0f / std::sqrt(q_sq + 1e-6f)) * q_scale;
                float rk = 1.0f / std::sqrt(k_sq + 1e-6f);
                for (int i = 0; i < head_dim; ++i) {
                    q_vec[i] = q_in[i] * rq;
                    k_vec[i] = k_in[i] * rk;
                }

                // S = decay * S, kv_mem[c] = sum_r S[r, c] * k[r]
                std::fill(kv_mem.begin(), kv_mem.end(), 0.0f);
                __m256 v_decay = _mm256_set1_ps(decay);
                for (int r = 0; r < head_dim; ++r) {
                    float* Sr = S.data() + (size_t)r * head_dim;
                    __m256 vk = _mm256_set1_ps(k_vec[r]);
                    int c = 0;
                    for (; c + 8 <= head_dim; c += 8) {
                        __m256 s8 = _mm256_mul_ps(_mm256_loadu_ps(Sr + c), v_decay);
                        _mm256_storeu_ps(Sr + c, s8);
                        __m256 m8 = _mm256_fmadd_ps(s8, vk, _mm256_loadu_ps(kv_mem.data() + c));
                        _mm256_storeu_ps(kv_mem.data() + c, m8);
                    }
                    for (; c < head_dim; ++c) {
                        Sr[c] *= decay;
                        kv_mem[c] += Sr[c] * k_vec[r];
                    }
                }

                // delta[c] = (v[c] - kv_mem[c]) * beta; S[r, c] += k[r] * delta[c]; out_h[c] = sum_r S[r, c] * q[r]
                for (int c = 0; c < head_dim; ++c) kv_mem[c] = (v_in[c] - kv_mem[c]) * beta;
                std::fill(out_h.begin(), out_h.end(), 0.0f);
                for (int r = 0; r < head_dim; ++r) {
                    float* Sr = S.data() + (size_t)r * head_dim;
                    __m256 vk = _mm256_set1_ps(k_vec[r]);
                    __m256 vq = _mm256_set1_ps(q_vec[r]);
                    int c = 0;
                    for (; c + 8 <= head_dim; c += 8) {
                        __m256 s8 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(kv_mem.data() + c), _mm256_loadu_ps(Sr + c));
                        _mm256_storeu_ps(Sr + c, s8);
                        __m256 o8 = _mm256_fmadd_ps(vq, s8, _mm256_loadu_ps(out_h.data() + c));
                        _mm256_storeu_ps(out_h.data() + c, o8);
                    }
                    for (; c < head_dim; ++c) {
                        float ns = Sr[c] + k_vec[r] * kv_mem[c];
                        Sr[c] = ns;
                        out_h[c] += q_vec[r] * ns;
                    }
                }

                if (m < 4 && slot_s[m] != nullptr) {
                    uint16_t* ss = reinterpret_cast<uint16_t*>(slot_s[m]) + (size_t)h * state_elems;
                    for (size_t idx = 0; idx < state_elems; ++idx) ss[idx] = moecher_cpu::f32_to_u16_bf16(S[idx]);
                }

                float out_sq = moecher_cpu::dot_f32_avx2(out_h.data(), out_h.data(), head_dim);
                float r_out = 1.0f / std::sqrt(out_sq / (float)head_dim + 1e-6f);
                const uint16_t* zm = z_u16 + (size_t)m * v_dim + (size_t)h * head_dim;
                uint16_t*       om = out_u16 + (size_t)m * v_dim + (size_t)h * head_dim;
                for (int c = 0; c < head_dim; ++c) {
                    float normed = out_h[c] * r_out * moecher_cpu::u16_bf16_to_f32(nw_u16[c]);
                    float zv = moecher_cpu::u16_bf16_to_f32(zm[c]);
                    float silu_z = zv / (1.0f + std::exp(-zv));
                    om[c] = moecher_cpu::f32_to_u16_bf16(normed * silu_z);
                }
            }

            if (oss_u16) {
                uint16_t* oss = oss_u16 + (size_t)h * state_elems;
                for (size_t idx = 0; idx < state_elems; ++idx) oss[idx] = moecher_cpu::f32_to_u16_bf16(S[idx]);
            }
        }
    });
}

void deltanet_linear_attention_decode_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in_qkv,
    const __nv_bfloat16* in_z,
    const __nv_bfloat16* in_a,
    const __nv_bfloat16* in_b,
    const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* in_conv_state,
    __nv_bfloat16* out_conv_state,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* in_ssm_state,
    __nv_bfloat16* out_ssm_state,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    cudaStream_t s)
{
    deltanet_linear_attention_decode_batch_cuda(
        out, in_qkv, in_z, in_a, in_b, conv1d_w,
        in_conv_state, out_conv_state,
        nullptr, nullptr, nullptr, nullptr,
        A_log, dt_bias, norm_w,
        in_ssm_state, out_ssm_state,
        nullptr, nullptr, nullptr, nullptr,
        num_k_heads, num_v_heads, head_dim, 1, s);
}

void deltanet_linear_attention_tree_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in_qkv,
    const __nv_bfloat16* in_z,
    const __nv_bfloat16* in_a,
    const __nv_bfloat16* in_b,
    const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* in_conv_state,
    __nv_bfloat16* out_conv_state,
    __nv_bfloat16* slot_conv_0,
    __nv_bfloat16* slot_conv_1,
    __nv_bfloat16* slot_conv_2,
    __nv_bfloat16* slot_conv_3,
    __nv_bfloat16* slot_conv_4,
    __nv_bfloat16* slot_conv_5,
    __nv_bfloat16* slot_conv_6,
    __nv_bfloat16* slot_conv_7,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* in_ssm_state,
    __nv_bfloat16* out_ssm_state,
    __nv_bfloat16* slot_ssm_0,
    __nv_bfloat16* slot_ssm_1,
    __nv_bfloat16* slot_ssm_2,
    __nv_bfloat16* slot_ssm_3,
    __nv_bfloat16* slot_ssm_4,
    __nv_bfloat16* slot_ssm_5,
    __nv_bfloat16* slot_ssm_6,
    __nv_bfloat16* slot_ssm_7,
    const int32_t* d_parent_indices,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    int M,
    cudaStream_t s)
{
    if (!d_parent_indices || M <= 1) {
        deltanet_linear_attention_decode_batch_cuda(
            out, in_qkv, in_z, in_a, in_b, conv1d_w, in_conv_state, out_conv_state,
            slot_conv_0, slot_conv_1, slot_conv_2, slot_conv_3,
            A_log, dt_bias, norm_w, in_ssm_state, out_ssm_state,
            slot_ssm_0, slot_ssm_1, slot_ssm_2, slot_ssm_3,
            num_k_heads, num_v_heads, head_dim, M, s);
        return;
    }

    __nv_bfloat16* conv_slots[8] = {slot_conv_0, slot_conv_1, slot_conv_2, slot_conv_3, slot_conv_4, slot_conv_5, slot_conv_6, slot_conv_7};
    __nv_bfloat16* ssm_slots[8]  = {slot_ssm_0,  slot_ssm_1,  slot_ssm_2,  slot_ssm_3,  slot_ssm_4,  slot_ssm_5,  slot_ssm_6,  slot_ssm_7};
    const int channels = (2 * num_k_heads + num_v_heads) * head_dim;
    const int v_dim    = num_v_heads * head_dim;

    for (int m = 0; m < std::min(M, 8); ++m) {
        int parent = d_parent_indices[m];
        const __nv_bfloat16* p_conv = (parent >= 0 && parent < m && conv_slots[parent]) ? conv_slots[parent] : in_conv_state;
        const __nv_bfloat16* p_ssm  = (parent >= 0 && parent < m && ssm_slots[parent])  ? ssm_slots[parent]  : in_ssm_state;
        __nv_bfloat16* dst_conv = conv_slots[m] ? conv_slots[m] : out_conv_state;
        __nv_bfloat16* dst_ssm  = ssm_slots[m]  ? ssm_slots[m]  : out_ssm_state;

        deltanet_linear_attention_decode_cuda(
            out + (size_t)m * v_dim,
            in_qkv + (size_t)m * channels,
            in_z + (size_t)m * v_dim,
            in_a + (size_t)m * num_v_heads,
            in_b + (size_t)m * num_v_heads,
            conv1d_w, p_conv, dst_conv,
            A_log, dt_bias, norm_w, p_ssm, dst_ssm,
            num_k_heads, num_v_heads, head_dim, s);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  6. NVIDIA Nemotron-3.5 / Bolt Mamba-2 SSM Step & Sequential Batch Step
// ════════════════════════════════════════════════════════════════════════════════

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
    cudaStream_t,
    int num_heads,
    int head_dim,
    __nv_bfloat16* conv_state_slot0,
    float* ssm_state_slot0,
    __nv_bfloat16* conv_state_slot1,
    float* ssm_state_slot1,
    __nv_bfloat16* conv_state_slot2,
    float* ssm_state_slot2)
{
    if (M <= 0 || num_heads <= 0 || head_dim <= 0 || !ssm_out_batch || !in_proj_batch || !conv1d_w || !conv_state || !A_log || !ssm_state) return;

    const int intermediate_size = num_heads * head_dim;
    const int conv_channels     = intermediate_size + 2048; // 2 * 8 * 128
    const int in_proj_stride    = intermediate_size + conv_channels + num_heads;
    const int in_proj_offset    = intermediate_size;
    const int dt_offset         = intermediate_size + conv_channels;
    const int group_size        = std::max(1, intermediate_size / 8);

    auto& sc = moecher_cpu_models::get_mamba2_scratch();
    __nv_bfloat16* conv_buf = conv_buf_batch;
    if (!conv_buf) {
        sc.conv.resize((size_t)M * conv_channels);
        conv_buf = sc.conv.data();
    }
    float* temp_out = temp_out_batch;
    if (!temp_out) {
        sc.temp.resize((size_t)M * intermediate_size);
        temp_out = sc.temp.data();
    }

    const uint16_t* inp_u16  = reinterpret_cast<const uint16_t*>(in_proj_batch);
    const uint16_t* cw_u16   = reinterpret_cast<const uint16_t*>(conv1d_w);
    const uint16_t* cb_u16   = reinterpret_cast<const uint16_t*>(conv1d_b);
    uint16_t*       cs_u16   = reinterpret_cast<uint16_t*>(conv_state);
    uint16_t*       cbuf_u16 = reinterpret_cast<uint16_t*>(conv_buf);
    const uint16_t* al_u16   = reinterpret_cast<const uint16_t*>(A_log);
    const uint16_t* d_u16    = reinterpret_cast<const uint16_t*>(D);
    const uint16_t* dtb_u16  = reinterpret_cast<const uint16_t*>(dt_bias);
    const uint16_t* nw_u16   = reinterpret_cast<const uint16_t*>(norm_w);
    uint16_t*       out_u16  = reinterpret_cast<uint16_t*>(ssm_out_batch);

    __nv_bfloat16* c_slots[3] = {conv_state_slot0, conv_state_slot1, conv_state_slot2};
    float*         s_slots[3] = {ssm_state_slot0,  ssm_state_slot1,  ssm_state_slot2};

    // 1. Causal 4-tap Conv1D + Bias + SiLU
    moecher_cpu::cpu_parallel_for_chunks(conv_channels, 256, [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            uint16_t*       cs = cs_u16 + (size_t)c * 4;
            const uint16_t* cw = cw_u16 + (size_t)c * 4;
            float s0 = moecher_cpu::u16_bf16_to_f32(cs[0]);
            float s1 = moecher_cpu::u16_bf16_to_f32(cs[1]);
            float s2 = moecher_cpu::u16_bf16_to_f32(cs[2]);
            float s3 = moecher_cpu::u16_bf16_to_f32(cs[3]);
            float w0 = moecher_cpu::u16_bf16_to_f32(cw[0]);
            float w1 = moecher_cpu::u16_bf16_to_f32(cw[1]);
            float w2 = moecher_cpu::u16_bf16_to_f32(cw[2]);
            float w3 = moecher_cpu::u16_bf16_to_f32(cw[3]);
            float b  = cb_u16 ? moecher_cpu::u16_bf16_to_f32(cb_u16[c]) : 0.0f;

            for (int m = 0; m < M; ++m) {
                s0 = s1; s1 = s2; s2 = s3;
                s3 = moecher_cpu::u16_bf16_to_f32(inp_u16[(size_t)m * in_proj_stride + in_proj_offset + c]);
                float val = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + b;
                float silu_v = val / (1.0f + std::exp(-val));
                cbuf_u16[(size_t)m * conv_channels + c] = moecher_cpu::f32_to_u16_bf16(silu_v);

                if (m < 3 && c_slots[m] != nullptr) {
                    uint16_t* dst_s = reinterpret_cast<uint16_t*>(c_slots[m]) + (size_t)c * 4;
                    dst_s[0] = moecher_cpu::f32_to_u16_bf16(s0);
                    dst_s[1] = moecher_cpu::f32_to_u16_bf16(s1);
                    dst_s[2] = moecher_cpu::f32_to_u16_bf16(s2);
                    dst_s[3] = moecher_cpu::f32_to_u16_bf16(s3);
                }
            }
            cs[0] = moecher_cpu::f32_to_u16_bf16(s0);
            cs[1] = moecher_cpu::f32_to_u16_bf16(s1);
            cs[2] = moecher_cpu::f32_to_u16_bf16(s2);
            cs[3] = moecher_cpu::f32_to_u16_bf16(s3);
        }
    });

    // 2. Parallel AVX2 Mamba-2 SSM Step across all num_heads (state_dim = 128)
    const int heads_per_group = std::max(1, num_heads / 8);
    moecher_cpu::cpu_parallel_for_chunks(num_heads, 1, [&](int h0, int h1) {
        alignas(32) float s_B[128];
        alignas(32) float s_C[128];
        for (int h = h0; h < h1; ++h) {
            const int group = h / heads_per_group;
            const float a_exp = std::exp(moecher_cpu::u16_bf16_to_f32(al_u16[h]));
            const float d_val = d_u16 ? moecher_cpu::u16_bf16_to_f32(d_u16[h]) : 0.0f;
            const float dt_b  = dtb_u16 ? moecher_cpu::u16_bf16_to_f32(dtb_u16[h]) : 0.0f;

            for (int m = 0; m < M; ++m) {
                const uint16_t* co  = cbuf_u16 + (size_t)m * conv_channels;
                const uint16_t* inp = inp_u16  + (size_t)m * in_proj_stride;
                float*          to  = temp_out + (size_t)m * intermediate_size;

                moecher_cpu::bf16_to_f32_vec_avx2(co + intermediate_size + group * 128, s_B, 128);
                moecher_cpu::bf16_to_f32_vec_avx2(co + intermediate_size + 1024 + group * 128, s_C, 128);

                float raw_dt = moecher_cpu::u16_bf16_to_f32(inp[dt_offset + h]) + dt_b;
                float dt_val = (raw_dt > 20.0f) ? raw_dt : ((raw_dt < -20.0f) ? std::exp(raw_dt) : std::log1pf(std::exp(raw_dt)));
                float dA     = std::exp(-a_exp * dt_val);

                __m256 v_dA = _mm256_set1_ps(dA);
                for (int pid = 0; pid < head_dim; ++pid) {
                    float* st_row = ssm_state + (size_t)(h * head_dim + pid) * 128;
                    float x_p  = moecher_cpu::u16_bf16_to_f32(co[h * head_dim + pid]);
                    float x_dt = x_p * dt_val;
                    __m256 v_xdt = _mm256_set1_ps(x_dt);
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    for (int n = 0; n < 128; n += 16) {
                        __m256 st0 = _mm256_fmadd_ps(_mm256_loadu_ps(st_row + n + 0), v_dA, _mm256_mul_ps(v_xdt, _mm256_loadu_ps(s_B + n + 0)));
                        __m256 st1 = _mm256_fmadd_ps(_mm256_loadu_ps(st_row + n + 8), v_dA, _mm256_mul_ps(v_xdt, _mm256_loadu_ps(s_B + n + 8)));
                        _mm256_storeu_ps(st_row + n + 0, st0);
                        _mm256_storeu_ps(st_row + n + 8, st1);
                        acc0 = _mm256_fmadd_ps(st0, _mm256_loadu_ps(s_C + n + 0), acc0);
                        acc1 = _mm256_fmadd_ps(st1, _mm256_loadu_ps(s_C + n + 8), acc1);
                    }
                    float y_p = x_p * d_val + moecher_cpu::hsum256_ps(_mm256_add_ps(acc0, acc1));

                    if (m < 3 && s_slots[m] != nullptr) {
                        std::memcpy(s_slots[m] + (size_t)(h * head_dim + pid) * 128, st_row, 128 * sizeof(float));
                    }

                    float z_p = moecher_cpu::u16_bf16_to_f32(inp[h * head_dim + pid]);
                    to[h * head_dim + pid] = y_p * (z_p / (1.0f + std::exp(-z_p)));
                }
            }
        }
    });

    // 3. 8-Group RMSNorm -> BF16 Output
    for (int m = 0; m < M; ++m) {
        const float* tm  = temp_out + (size_t)m * intermediate_size;
        uint16_t*    om  = out_u16  + (size_t)m * intermediate_size;
        for (int g = 0; g < 8; ++g) {
            const float* gin = tm + (size_t)g * group_size;
            float sq = moecher_cpu::dot_f32_avx2(gin, gin, group_size);
            float rscale = 1.0f / std::sqrt(sq / (float)group_size + rms_norm_eps);
            for (int i = 0; i < group_size; ++i) {
                int idx = g * group_size + i;
                float w = nw_u16 ? moecher_cpu::u16_bf16_to_f32(nw_u16[idx]) : 1.0f;
                om[idx] = moecher_cpu::f32_to_u16_bf16(gin[i] * rscale * w);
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
    cudaStream_t s,
    int num_heads,
    int head_dim)
{
    mamba2_nemotron_step_batch_cuda(
        ssm_out, in_proj, conv1d_w, conv1d_b, conv_state,
        A_log, D, dt_bias, norm_w, ssm_state,
        conv_buf, temp_out, 1, rms_norm_eps, s,
        num_heads, head_dim);
}

// ════════════════════════════════════════════════════════════════════════════════
//  7. DeepSeek-V4 / V4.1 Hyper-Connections, Engram, Compressor, Indexer & MLA
// ════════════════════════════════════════════════════════════════════════════════

void init_mla_dynamic_shared_memory() {}

void gemv_hc_pre_norm_batch_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int M, int mix_size, int hc_dim, float eps,
    cudaStream_t)
{
    if (M <= 0 || mix_size <= 0 || hc_dim <= 0 || !mixes || !hc_state || !hc_fn) return;
    const uint16_t* hc_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    for (int t = 0; t < M; ++t) {
        const uint16_t* tok_hc = hc_u16 + (size_t)t * hc_dim;
        float sum_sq = 0.0f;
        for (int i = 0; i < hc_dim; ++i) {
            float v = moecher_cpu::u16_bf16_to_f32(tok_hc[i]);
            sum_sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sum_sq / (float)hc_dim + eps);
        for (int row = 0; row < mix_size; ++row) {
            float dot = moecher_cpu::dot_bf16_f32_avx2(tok_hc, hc_fn + (size_t)row * hc_dim, hc_dim);
            mixes[(size_t)t * mix_size + row] = dot * rstd;
        }
    }
}

void gemv_hc_pre_norm_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int mix_size, int hc_dim, float eps,
    cudaStream_t s)
{
    gemv_hc_pre_norm_batch_cuda(mixes, hc_state, hc_fn, 1, mix_size, hc_dim, eps, s);
}

void hc_split_sinkhorn_batch_cuda(
    float* pre, float* post, float* comb,
    const float* mixes, const float* scale,
    const float* base, int M, int hc_mult,
    int sinkhorn_iters, float eps,
    cudaStream_t)
{
    if (M <= 0 || hc_mult <= 0 || !pre || !post || !comb || !mixes || !scale || !base) return;
    const int hc = std::min(hc_mult, 8);
    const int mix_size = (2 + hc_mult) * hc_mult;

    for (int t = 0; t < M; ++t) {
        const float* tok_m = mixes + (size_t)t * mix_size;
        float* tok_pre  = pre  + (size_t)t * hc_mult;
        float* tok_post = post + (size_t)t * hc_mult;
        float* tok_comb = comb + (size_t)t * (hc_mult * hc_mult);

        for (int i = 0; i < hc; ++i) {
            float vp = tok_m[i] * scale[0] + base[i];
            tok_pre[i] = 1.0f / (1.0f + std::exp(-vp)) + eps;
            float vq = tok_m[hc_mult + i] * scale[1] + base[hc_mult + i];
            tok_post[i] = 2.0f / (1.0f + std::exp(-vq));
        }

        float s_comb[64];
        for (int idx = 0; idx < hc * hc; ++idx) {
            int src_i = 2 * hc_mult + idx;
            s_comb[idx] = tok_m[src_i] * scale[2] + base[src_i];
        }

        for (int r = 0; r < hc; ++r) {
            float max_v = -1e38f;
            for (int c = 0; c < hc; ++c) max_v = std::max(max_v, s_comb[r * hc + c]);
            float row_sum = 0.0f;
            for (int c = 0; c < hc; ++c) {
                float e = std::exp(s_comb[r * hc + c] - max_v);
                s_comb[r * hc + c] = e;
                row_sum += e;
            }
            for (int c = 0; c < hc; ++c) s_comb[r * hc + c] = (s_comb[r * hc + c] / row_sum) + eps;
        }
        for (int c = 0; c < hc; ++c) {
            float col_sum = 0.0f;
            for (int r = 0; r < hc; ++r) col_sum += s_comb[r * hc + c];
            float inv = 1.0f / (col_sum + eps);
            for (int r = 0; r < hc; ++r) s_comb[r * hc + c] *= inv;
        }
        for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
            for (int r = 0; r < hc; ++r) {
                float row_sum = 0.0f;
                for (int c = 0; c < hc; ++c) row_sum += s_comb[r * hc + c];
                float inv = 1.0f / (row_sum + eps);
                for (int c = 0; c < hc; ++c) s_comb[r * hc + c] *= inv;
            }
            for (int c = 0; c < hc; ++c) {
                float col_sum = 0.0f;
                for (int r = 0; r < hc; ++r) col_sum += s_comb[r * hc + c];
                float inv = 1.0f / (col_sum + eps);
                for (int r = 0; r < hc; ++r) s_comb[r * hc + c] *= inv;
            }
        }
        for (int idx = 0; idx < hc * hc; ++idx) tok_comb[idx] = s_comb[idx];
    }
}

void hc_split_sinkhorn_cuda(
    float* pre, float* post, float* comb,
    const float* mixes, const float* scale, const float* base,
    int hc_mult, int sinkhorn_iters, float eps,
    cudaStream_t s)
{
    hc_split_sinkhorn_batch_cuda(pre, post, comb, mixes, scale, base, 1, hc_mult, sinkhorn_iters, eps, s);
}

void hc_pre_weighted_add_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state, const float* pre_weights,
    int dim, int hc, cudaStream_t)
{
    if (dim <= 0 || hc <= 0 || !hidden || !hc_state || !pre_weights) return;
    uint16_t*       h_u16  = reinterpret_cast<uint16_t*>(hidden);
    const uint16_t* hc_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    for (int d = 0; d < dim; ++d) {
        float y = 0.0f;
        for (int c = 0; c < hc; ++c) y += pre_weights[c] * moecher_cpu::u16_bf16_to_f32(hc_u16[(size_t)c * dim + d]);
        h_u16[d] = moecher_cpu::f32_to_u16_bf16(y);
    }
}

void hc_pre_weighted_add_norm_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int M, int dim, int hc, float eps,
    cudaStream_t)
{
    if (M <= 0 || dim <= 0 || hc <= 0 || !out || !hc_state || !pre_weights || !norm_weight) return;
    uint16_t*       o_u16  = reinterpret_cast<uint16_t*>(out);
    const uint16_t* hc_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    const uint16_t* nw_u16 = reinterpret_cast<const uint16_t*>(norm_weight);

    std::vector<float> y_buf((size_t)dim);
    for (int t = 0; t < M; ++t) {
        const uint16_t* tok_hc  = hc_u16 + (size_t)t * (hc * dim);
        const float*    tok_pre = pre_weights + (size_t)t * hc;
        uint16_t*       tok_out = o_u16 + (size_t)t * dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float y = 0.0f;
            for (int c = 0; c < hc; ++c) y += tok_pre[c] * moecher_cpu::u16_bf16_to_f32(tok_hc[(size_t)c * dim + d]);
            y_buf[d] = y;
            sum_sq += y * y;
        }
        float rstd = 1.0f / std::sqrt(sum_sq / (float)dim + eps);
        for (int d = 0; d < dim; ++d) {
            tok_out[d] = moecher_cpu::f32_to_u16_bf16(y_buf[d] * rstd * moecher_cpu::u16_bf16_to_f32(nw_u16[d]));
        }
    }
}

void hc_pre_weighted_add_norm_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int dim, int hc, float eps, cudaStream_t s)
{
    hc_pre_weighted_add_norm_batch_cuda(out, hc_state, pre_weights, norm_weight, 1, dim, hc, eps, s);
}

void hc_post_update_batch_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden,
    const __nv_bfloat16* hc_residual, const float* post_weights,
    const float* comb_weights, int M, int dim, int hc,
    cudaStream_t)
{
    if (M <= 0 || dim <= 0 || hc <= 0 || !hc_state || !hidden || !hc_residual || !post_weights || !comb_weights) return;
    uint16_t*       hc_u16  = reinterpret_cast<uint16_t*>(hc_state);
    const uint16_t* h_u16   = reinterpret_cast<const uint16_t*>(hidden);
    const uint16_t* res_u16 = reinterpret_cast<const uint16_t*>(hc_residual);
    const int cap_hc = std::min(hc, 8);

    for (int t = 0; t < M; ++t) {
        const uint16_t* tok_h    = h_u16 + (size_t)t * dim;
        const uint16_t* tok_res  = res_u16 + (size_t)t * (hc * dim);
        uint16_t*       tok_hc   = hc_u16 + (size_t)t * (hc * dim);
        const float*    tok_post = post_weights + (size_t)t * hc;
        const float*    tok_comb = comb_weights + (size_t)t * (hc * hc);

        for (int d = 0; d < dim; ++d) {
            float hv = moecher_cpu::u16_bf16_to_f32(tok_h[d]);
            float rv[8];
            for (int j = 0; j < cap_hc; ++j) rv[j] = moecher_cpu::u16_bf16_to_f32(tok_res[(size_t)j * dim + d]);
            for (int i = 0; i < cap_hc; ++i) {
                float acc = tok_post[i] * hv;
                for (int j = 0; j < cap_hc; ++j) acc += tok_comb[j * hc + i] * rv[j];
                tok_hc[(size_t)i * dim + d] = moecher_cpu::f32_to_u16_bf16(acc);
            }
        }
    }
}

void hc_post_update_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden, const __nv_bfloat16* hc_residual,
    const float* post_weights, const float* comb_weights,
    int dim, int hc, cudaStream_t s)
{
    hc_post_update_batch_cuda(hc_state, hidden, hc_residual, post_weights, comb_weights, 1, dim, hc, s);
}

void hc_head_reduce_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state,
    const float* mixes, const float* scale, const float* base,
    int dim, int hc, cudaStream_t)
{
    if (dim <= 0 || hc <= 0 || !hidden || !hc_state || !mixes || !scale || !base) return;
    uint16_t*       h_u16  = reinterpret_cast<uint16_t*>(hidden);
    const uint16_t* hc_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    float w[8];
    const int cap_hc = std::min(hc, 8);
    for (int c = 0; c < cap_hc; ++c) {
        float arg = mixes[c] * scale[0] + base[c];
        w[c] = 1.0f / (1.0f + std::exp(-arg)) + 1e-6f;
    }
    for (int d = 0; d < dim; ++d) {
        float sum = 0.0f;
        for (int c = 0; c < cap_hc; ++c) sum += w[c] * moecher_cpu::u16_bf16_to_f32(hc_u16[(size_t)c * dim + d]);
        h_u16[d] = moecher_cpu::f32_to_u16_bf16(sum);
    }
}

void engram_gated_residual_cuda(
    __nv_bfloat16* hc_state,
    const __nv_bfloat16* kv,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int M, int hc_mult, int dim, float eps,
    cudaStream_t)
{
    if (M <= 0 || hc_mult <= 0 || dim <= 0 || !hc_state || !kv || !q_weight || !k_weight) return;
    uint16_t*       hc_u16 = reinterpret_cast<uint16_t*>(hc_state);
    const uint16_t* kv_u16 = reinterpret_cast<const uint16_t*>(kv);
    const uint16_t* qw_u16 = reinterpret_cast<const uint16_t*>(q_weight);
    const uint16_t* kw_u16 = reinterpret_cast<const uint16_t*>(k_weight);
    const float inv_dim = 1.0f / (float)dim;

    for (int m = 0; m < M; ++m) {
        const uint16_t* v_m = kv_u16 + ((size_t)m * (hc_mult + 1) + hc_mult) * dim;
        for (int c = 0; c < hc_mult; ++c) {
            uint16_t*       h_mc = hc_u16 + ((size_t)m * hc_mult + c) * dim;
            const uint16_t* k_mc = kv_u16 + ((size_t)m * (hc_mult + 1) + c) * dim;
            const uint16_t* qw_c = qw_u16 + (size_t)c * dim;
            const uint16_t* kw_c = kw_u16 + (size_t)c * dim;

            float h_sq = 0.0f, k_sq = 0.0f, dot_sum = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float hd = moecher_cpu::u16_bf16_to_f32(h_mc[d]);
                float kd = moecher_cpu::u16_bf16_to_f32(k_mc[d]);
                float wd = moecher_cpu::u16_bf16_to_f32(qw_c[d]) * moecher_cpu::u16_bf16_to_f32(kw_c[d]);
                h_sq    += hd * hd;
                k_sq    += kd * kd;
                dot_sum += hd * wd * kd;
            }
            float rstd = (1.0f / std::sqrt(h_sq * inv_dim + eps)) * (1.0f / std::sqrt(k_sq * inv_dim + eps));
            float dot_val = dot_sum * rstd * std::sqrt(inv_dim);
            float s = std::copysign(std::sqrt(std::max(std::fabs(dot_val), 1e-6f)), dot_val);
            float gate = 1.0f / (1.0f + std::exp(-s));
            for (int d = 0; d < dim; ++d) {
                float hd = moecher_cpu::u16_bf16_to_f32(h_mc[d]);
                float vd = moecher_cpu::u16_bf16_to_f32(v_m[d]);
                h_mc[d] = moecher_cpu::f32_to_u16_bf16(hd + gate * vd);
            }
        }
    }
}

static void compressor_step_impl(
    const int32_t* d_positions,
    int32_t* d_comp_count,
    const float* proj_kv_batch,
    const float* proj_gate_batch,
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
    const float* idx_proj_kv,
    const float* idx_proj_gate,
    float* idx_kv_state,
    float* idx_score_state,
    const float* idx_ape,
    const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* idx_norm,
    __nv_bfloat16* idx_comp_kv_cache)
{
    if (M <= 0 || ratio <= 0 || head_dim <= 0 || !d_positions || !d_comp_count || !proj_kv_batch || !comp_kv_state || !comp_score_state || !comp_norm || !comp_kv_cache) return;

    const bool overlap   = (ratio == 4);
    const int  coff      = overlap ? 2 : 1;
    const int  proj_dim  = coff * head_dim;
    const int  half_rope = rope_dim / 2;

    const uint16_t* cn_u16  = reinterpret_cast<const uint16_t*>(comp_norm);
    uint16_t*       ckv_u16 = reinterpret_cast<uint16_t*>(comp_kv_cache);
    const uint16_t* iwk_u16 = reinterpret_cast<const uint16_t*>(idx_wk);
    const uint16_t* in_u16  = reinterpret_cast<const uint16_t*>(idx_norm);
    uint16_t*       ikv_u16 = reinterpret_cast<uint16_t*>(idx_comp_kv_cache);

    std::vector<float> s_pooled((size_t)head_dim);
    std::vector<float> s_normed((size_t)head_dim);
    float s_idx_k[128];

    for (int m = 0; m < M; ++m) {
        const int pos = d_positions[m];
        const int pos_mod = pos % ratio;
        const int state_idx = overlap ? (ratio + pos_mod) : pos_mod;
        const float* pkv   = proj_kv_batch + (size_t)m * proj_dim;
        const float* pgate = proj_gate_batch ? (proj_gate_batch + (size_t)m * proj_dim) : nullptr;

        for (int i = 0; i < proj_dim; ++i) {
            comp_kv_state[(size_t)state_idx * proj_dim + i] = pkv[i];
            float gv = pgate ? pgate[i] : 0.0f;
            float av = comp_ape ? comp_ape[(size_t)pos_mod * proj_dim + i] : 0.0f;
            comp_score_state[(size_t)state_idx * proj_dim + i] = gv + av;
        }
        if (idx_proj_kv && idx_kv_state && idx_score_state && m == 0) {
            for (int i = 0; i < 256; ++i) {
                idx_kv_state[(size_t)state_idx * 256 + i] = idx_proj_kv[i];
                float igv = idx_proj_gate ? idx_proj_gate[i] : 0.0f;
                float iav = idx_ape ? idx_ape[(size_t)pos_mod * 256 + i] : 0.0f;
                idx_score_state[(size_t)state_idx * 256 + i] = igv + iav;
            }
        }

        if ((pos + 1) % ratio != 0) {
            if (pos == 0) d_comp_count[0] = 0;
            continue;
        }

        for (int j = 0; j < head_dim; ++j) {
            float max_sc = -1e38f;
            if (overlap) {
                for (int r = 0; r < ratio; ++r) {
                    max_sc = std::max(max_sc, comp_score_state[(size_t)r * proj_dim + j]);
                    max_sc = std::max(max_sc, comp_score_state[(size_t)(ratio + r) * proj_dim + head_dim + j]);
                }
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    float wp = std::exp(comp_score_state[(size_t)r * proj_dim + j] - max_sc);
                    float wc = std::exp(comp_score_state[(size_t)(ratio + r) * proj_dim + head_dim + j] - max_sc);
                    denom += wp + wc;
                    sum   += wp * comp_kv_state[(size_t)r * proj_dim + j]
                           + wc * comp_kv_state[(size_t)(ratio + r) * proj_dim + head_dim + j];
                }
                s_pooled[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            } else {
                for (int r = 0; r < ratio; ++r) max_sc = std::max(max_sc, comp_score_state[(size_t)r * proj_dim + j]);
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    float w = std::exp(comp_score_state[(size_t)r * proj_dim + j] - max_sc);
                    denom += w;
                    sum   += w * comp_kv_state[(size_t)r * proj_dim + j];
                }
                s_pooled[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            }
        }

        float sq_sum = moecher_cpu::dot_f32_avx2(s_pooled.data(), s_pooled.data(), head_dim);
        float rms_s  = 1.0f / std::sqrt(sq_sum / (float)head_dim + rms_norm_eps);
        for (int j = 0; j < head_dim; ++j) s_normed[j] = s_pooled[j] * rms_s * moecher_cpu::u16_bf16_to_f32(cn_u16[j]);

        int comp_pos = pos + 1 - ratio;
        int max_rope_pos = (max_comp > 0) ? (max_comp * ratio) : 1048576;
        comp_pos = std::clamp(comp_pos, 0, max_rope_pos - 1);
        const int comp_idx = pos / ratio;

        if (iwk_u16 && in_u16 && ikv_u16) {
            for (int r = 0; r < 128; ++r) {
                s_idx_k[r] = moecher_cpu::dot_bf16_f32_avx2(iwk_u16 + (size_t)r * head_dim, s_normed.data(), head_dim);
            }
            float idx_sq = moecher_cpu::dot_f32_avx2(s_idx_k, s_idx_k, 128);
            float idx_rms = 1.0f / std::sqrt(idx_sq / 128.0f + rms_norm_eps);
            for (int r = 0; r < 128; ++r) s_idx_k[r] *= idx_rms * moecher_cpu::u16_bf16_to_f32(in_u16[r]);

            if (rope_freqs_compressed) {
                const float* frow = rope_freqs_compressed + (size_t)comp_pos * half_rope * 2;
                for (int p = 0; p < half_rope; ++p) {
                    int base_i = (128 - rope_dim) + 2 * p;
                    float x0 = s_idx_k[base_i + 0], x1 = s_idx_k[base_i + 1];
                    s_idx_k[base_i + 0] = x0 * frow[2 * p + 0] - x1 * frow[2 * p + 1];
                    s_idx_k[base_i + 1] = x0 * frow[2 * p + 1] + x1 * frow[2 * p + 0];
                }
            }
            if (max_comp <= 0 || comp_idx < max_comp) {
                for (int r = 0; r < 128; ++r) ikv_u16[(size_t)comp_idx * 128 + r] = moecher_cpu::f32_to_u16_bf16(s_idx_k[r]);
            }
        }

        if (rope_freqs_compressed) {
            const float* frow = rope_freqs_compressed + (size_t)comp_pos * half_rope * 2;
            for (int p = 0; p < half_rope; ++p) {
                int base_i = (head_dim - rope_dim) + 2 * p;
                float x0 = s_normed[base_i + 0], x1 = s_normed[base_i + 1];
                s_normed[base_i + 0] = x0 * frow[2 * p + 0] - x1 * frow[2 * p + 1];
                s_normed[base_i + 1] = x0 * frow[2 * p + 1] + x1 * frow[2 * p + 0];
            }
        }

        if (max_comp <= 0 || comp_idx < max_comp) {
            for (int j = 0; j < head_dim; ++j) ckv_u16[(size_t)comp_idx * head_dim + j] = moecher_cpu::f32_to_u16_bf16(s_normed[j]);
        }

        if (overlap) {
            const size_t half_elems = (size_t)ratio * proj_dim;
            std::memcpy(comp_kv_state,    comp_kv_state    + half_elems, half_elems * sizeof(float));
            std::memcpy(comp_score_state, comp_score_state + half_elems, half_elems * sizeof(float));
        }

        if (idx_proj_kv && m == 0 && idx_kv_state && idx_score_state && in_u16 && ikv_u16) {
            for (int j = 0; j < 128; ++j) {
                float max_sc = -1e38f;
                for (int r = 0; r < ratio; ++r) {
                    max_sc = std::max(max_sc, idx_score_state[(size_t)r * 256 + j]);
                    max_sc = std::max(max_sc, idx_score_state[(size_t)(ratio + r) * 256 + 128 + j]);
                }
                float denom = 0.0f, sum = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    float wp = std::exp(idx_score_state[(size_t)r * 256 + j] - max_sc);
                    float wc = std::exp(idx_score_state[(size_t)(ratio + r) * 256 + 128 + j] - max_sc);
                    denom += wp + wc;
                    sum   += wp * idx_kv_state[(size_t)r * 256 + j] + wc * idx_kv_state[(size_t)(ratio + r) * 256 + 128 + j];
                }
                s_idx_k[j] = (denom > 0.0f) ? (sum / denom) : 0.0f;
            }
            float idx_sq  = moecher_cpu::dot_f32_avx2(s_idx_k, s_idx_k, 128);
            float idx_rms = 1.0f / std::sqrt(idx_sq / 128.0f + rms_norm_eps);
            for (int r = 0; r < 128; ++r) s_idx_k[r] *= idx_rms * moecher_cpu::u16_bf16_to_f32(in_u16[r]);
            if (rope_freqs_compressed) {
                const float* frow = rope_freqs_compressed + (size_t)comp_pos * half_rope * 2;
                for (int p = 0; p < half_rope; ++p) {
                    int base_i = (128 - rope_dim) + 2 * p;
                    float x0 = s_idx_k[base_i + 0], x1 = s_idx_k[base_i + 1];
                    s_idx_k[base_i + 0] = x0 * frow[2 * p + 0] - x1 * frow[2 * p + 1];
                    s_idx_k[base_i + 1] = x0 * frow[2 * p + 1] + x1 * frow[2 * p + 0];
                }
            }
            if (max_comp <= 0 || comp_idx < max_comp) {
                for (int r = 0; r < 128; ++r) ikv_u16[(size_t)comp_idx * 128 + r] = moecher_cpu::f32_to_u16_bf16(s_idx_k[r]);
            }
            const size_t idx_half = (size_t)ratio * 256;
            std::memcpy(idx_kv_state,    idx_kv_state    + idx_half, idx_half * sizeof(float));
            std::memcpy(idx_score_state, idx_score_state + idx_half, idx_half * sizeof(float));
        }

        int next_cnt = comp_idx + 1;
        if (max_comp > 0 && next_cnt > max_comp) next_cnt = max_comp;
        d_comp_count[0] = next_cnt;
    }
}

void compressor_device_batch_step_cuda(
    const int32_t* d_positions,
    int32_t* d_comp_count,
    const float* proj_kv_batch,
    const float* proj_gate_batch,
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
    cudaStream_t,
    const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_comp_kv_cache)
{
    compressor_step_impl(
        d_positions, d_comp_count, proj_kv_batch, proj_gate_batch, M,
        comp_kv_state, comp_score_state, comp_ape, comp_norm, comp_kv_cache,
        rope_freqs_compressed, ratio, head_dim, rope_dim, rms_norm_eps, max_comp,
        nullptr, nullptr, nullptr, nullptr, nullptr, idx_wk, idx_k_norm, idx_comp_kv_cache);
}

void compressor_device_step_cuda(
    const int32_t* d_position,
    int32_t* d_comp_count,
    const float* proj_kv,
    const float* proj_gate,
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
    const float* idx_proj_kv,
    const float* idx_proj_gate,
    float* idx_kv_state,
    float* idx_score_state,
    const float* idx_ape,
    const __nv_bfloat16* idx_norm,
    __nv_bfloat16* idx_comp_kv_cache,
    int max_comp,
    cudaStream_t,
    const __nv_bfloat16* idx_wk)
{
    compressor_step_impl(
        d_position, d_comp_count, proj_kv, proj_gate, 1,
        comp_kv_state, comp_score_state, comp_ape, comp_norm, comp_kv_cache,
        rope_freqs_compressed, ratio, head_dim, rope_dim, rms_norm_eps, max_comp,
        idx_proj_kv, idx_proj_gate, idx_kv_state, idx_score_state, idx_ape,
        idx_wk, idx_norm, idx_comp_kv_cache);
}

static void indexer_score_and_mask_impl(
    uint8_t* out_mask_batch,
    float* out_scores_batch,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q_batch,
    const float* weights_batch,
    const int32_t* d_comp_or_pos,
    int M,
    int ratio,
    int max_comp_entries,
    int top_k,
    int n_heads,
    bool use_comp_count)
{
    if (M <= 0 || max_comp_entries <= 0 || !out_mask_batch || !out_scores_batch || !index_comp || !q_batch || !weights_batch || !d_comp_or_pos) return;
    const uint16_t* ic_u16 = reinterpret_cast<const uint16_t*>(index_comp);
    const uint16_t* qb_u16 = reinterpret_cast<const uint16_t*>(q_batch);
    const float score_scale = 1.0f / std::sqrt((float)n_heads * 128.0f);

    for (int m = 0; m < M; ++m) {
        int n_comp = use_comp_count ? d_comp_or_pos[0] : ((d_comp_or_pos[m] + 1) / std::max(1, ratio));
        if (n_comp <= 0) continue;
        if (n_comp > max_comp_entries) n_comp = max_comp_entries;

        uint8_t* out_mask = out_mask_batch + (size_t)m * max_comp_entries;
        float*   scores   = out_scores_batch + (size_t)m * max_comp_entries;

        if (n_comp <= top_k) {
            std::memset(out_mask, 1, (size_t)n_comp);
            continue;
        }

        const uint16_t* q_m = qb_u16 + (size_t)m * (n_heads * 128);
        const float*    w_m = weights_batch + (size_t)m * n_heads;
        std::vector<float> q_f((size_t)n_heads * 128);
        moecher_cpu::bf16_to_f32_vec_avx2(q_m, q_f.data(), n_heads * 128);

        moecher_cpu::cpu_parallel_for_chunks(n_comp, 64, [&](int c0, int c1) {
            for (int c = c0; c < c1; ++c) {
                const uint16_t* kv_c = ic_u16 + (size_t)c * 128;
                float total = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    float dot = moecher_cpu::dot_bf16_f32_avx2(kv_c, q_f.data() + (size_t)h * 128, 128);
                    if (dot > 0.0f) total += dot * w_m[h];
                }
                scores[c] = total * score_scale;
            }
        });

        float mn = scores[0], mx = scores[0];
        for (int i = 1; i < n_comp; ++i) {
            mn = std::min(mn, scores[i]);
            mx = std::max(mx, scores[i]);
        }
        uint32_t lo_u = moecher_cpu_models::float_to_ordered_u32(mn);
        uint32_t hi_u = moecher_cpu_models::float_to_ordered_u32(mx);
        for (int iter = 0; iter < 32; ++iter) {
            if (hi_u - lo_u <= 1u) break;
            uint32_t mid_u = lo_u + ((hi_u - lo_u) >> 1);
            float mid = moecher_cpu_models::ordered_u32_to_float(mid_u);
            int cnt = 0;
            for (int i = 0; i < n_comp; ++i) if (scores[i] >= mid) ++cnt;
            if (cnt >= top_k) lo_u = mid_u;
            else              hi_u = mid_u;
        }
        float hi_val = moecher_cpu_models::ordered_u32_to_float(hi_u);
        int hi_cnt = 0;
        for (int i = 0; i < n_comp; ++i) if (scores[i] >= hi_val) ++hi_cnt;
        float threshold = (hi_cnt >= top_k) ? hi_val : moecher_cpu_models::ordered_u32_to_float(lo_u);

        int strict_cnt = 0;
        for (int i = 0; i < n_comp; ++i) if (scores[i] > threshold) ++strict_cnt;
        int tie_rem = top_k - strict_cnt;

        for (int i = n_comp - 1; i >= 0; --i) {
            float sc = scores[i];
            uint8_t keep = 0;
            if (sc > threshold) keep = 1;
            else if (sc == threshold && tie_rem > 0) { keep = 1; --tie_rem; }
            out_mask[i] = keep;
        }
    }
}

void indexer_score_and_mask_batch_cuda(
    uint8_t* out_mask_batch,
    float* out_scores_batch,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q_batch,
    const float* weights_batch,
    const int32_t* d_positions,
    int M, int ratio, int max_comp_entries, int top_k,
    cudaStream_t, int n_heads)
{
    indexer_score_and_mask_impl(out_mask_batch, out_scores_batch, index_comp, q_batch, weights_batch, d_positions, M, ratio, max_comp_entries, top_k, n_heads, false);
}

void indexer_score_and_mask_cuda(
    uint8_t* out_mask,
    float* out_scores,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q,
    const float* weights,
    const int32_t* d_comp_count,
    int max_comp_entries, int top_k,
    cudaStream_t, int n_heads)
{
    indexer_score_and_mask_impl(out_mask, out_scores, index_comp, q, weights, d_comp_count, 1, 1, max_comp_entries, top_k, n_heads, true);
}

static void mla_attention_fused_impl(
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
    const uint8_t* comp_mask_batch,
    int comp_mask_stride,
    bool is_batch)
{
    if (M <= 0 || head_dim <= 0 || !raw_q || !raw_kv || !out || !d_positions || !freq_table) return;
    constexpr int n_heads = 128; // DeepSeek V4 / V4.1 MLA n_heads
    const int half_rope = rope_dim / 2;

    const uint16_t* rq_u16  = reinterpret_cast<const uint16_t*>(raw_q);
    const uint16_t* rkv_u16 = reinterpret_cast<const uint16_t*>(raw_kv);
    const uint16_t* bkv_u16 = reinterpret_cast<const uint16_t*>(batch_kv);
    const uint16_t* ckv_u16 = reinterpret_cast<const uint16_t*>(comp_kv);
    uint16_t*       out_u16 = reinterpret_cast<uint16_t*>(out);
    const int start_pos = d_positions[0];

    for (int m = 0; m < M; ++m) {
        const int pos    = is_batch ? d_positions[m] : d_positions[0];
        const int n_raw  = std::min(pos + 1, window);
        const int n_comp = (d_comp_counts && ckv_u16) ? (is_batch ? d_comp_counts[m] : d_comp_counts[0]) : 0;
        const uint8_t* mask_m = comp_mask_batch ? (comp_mask_batch + (size_t)m * comp_mask_stride) : nullptr;

        std::vector<int> comp_indices;
        const bool use_comp_idx = (n_comp > 512 && mask_m != nullptr);
        if (use_comp_idx) {
            comp_indices.reserve(512);
            for (int c = 0; c < n_comp && (int)comp_indices.size() < 512; ++c) {
                if (mask_m[c] != 0) comp_indices.push_back(c);
            }
        }
        const int eff_comp = use_comp_idx ? (int)comp_indices.size() : n_comp;
        int cache_len = n_raw + eff_comp;
        if (max_cache_len > 0 && cache_len > max_cache_len) cache_len = max_cache_len;
        if (cache_len < 1) cache_len = 1;

        const int raw_start     = (pos + 1 > window) ? ((pos + 1) % window) : 0;
        const int first_raw_pos = (pos + 1 > window) ? (pos + 1 - window) : 0;
        const float* frow = freq_table + (size_t)pos * half_rope * 2;

        moecher_cpu::cpu_parallel_for_chunks(n_heads, 4, [&](int h0, int h1) {
            std::vector<float> s_q((size_t)head_dim);
            std::vector<float> acc((size_t)head_dim);
            for (int h = h0; h < h1; ++h) {
                const uint16_t* q_mh = rq_u16 + ((size_t)m * n_heads + h) * head_dim;
                uint16_t*       o_mh = out_u16 + ((size_t)m * n_heads + h) * head_dim;

                moecher_cpu::bf16_to_f32_vec_avx2(q_mh, s_q.data(), head_dim);
                if (q_norm_eps > 0.0f) {
                    float sq = moecher_cpu::dot_f32_avx2(s_q.data(), s_q.data(), head_dim);
                    float rs = 1.0f / std::sqrt(sq / (float)head_dim + q_norm_eps);
                    for (int d = 0; d < head_dim; ++d) s_q[d] *= rs;
                }

                for (int p = 0; p < half_rope; ++p) {
                    int bi = (head_dim - rope_dim) + 2 * p;
                    float x0 = s_q[bi + 0], x1 = s_q[bi + 1];
                    s_q[bi + 0] = x0 * frow[2 * p + 0] - x1 * frow[2 * p + 1];
                    s_q[bi + 1] = x0 * frow[2 * p + 1] + x1 * frow[2 * p + 0];
                }
                for (int d = 0; d < head_dim; ++d) s_q[d] *= scale;

                float running_max = attn_sink ? attn_sink[h] : -1e38f;
                float running_sum = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);

                for (int t = 0; t < cache_len; ++t) {
                    const uint16_t* kv_t = nullptr;
                    if (t < n_raw) {
                        if (is_batch && bkv_u16) {
                            int tau = first_raw_pos + t;
                            kv_t = (tau < start_pos)
                                ? (rkv_u16 + (size_t)(tau % window) * head_dim)
                                : (bkv_u16 + (size_t)(tau - start_pos) * head_dim);
                        } else {
                            kv_t = rkv_u16 + (size_t)((raw_start + t) % window) * head_dim;
                        }
                    } else {
                        int c_slot = use_comp_idx ? comp_indices[t - n_raw] : (t - n_raw);
                        kv_t = ckv_u16 + (size_t)c_slot * head_dim;
                    }

                    float score = moecher_cpu::dot_bf16_f32_avx2(kv_t, s_q.data(), head_dim);
                    if (score > running_max) {
                        float alpha = (running_max <= -1e37f) ? 0.0f : std::exp(running_max - score);
                        running_max = score;
                        running_sum = running_sum * alpha + 1.0f;
                        for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + moecher_cpu::u16_bf16_to_f32(kv_t[d]);
                    } else if (score > running_max - 25.0f) {
                        float w = std::exp(score - running_max);
                        running_sum += w;
                        for (int d = 0; d < head_dim; ++d) acc[d] += w * moecher_cpu::u16_bf16_to_f32(kv_t[d]);
                    }
                }

                if (attn_sink) running_sum += std::exp(attn_sink[h] - running_max);
                float inv_s = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
                for (int d = 0; d < head_dim; ++d) acc[d] *= inv_s;

                for (int p = 0; p < half_rope; ++p) {
                    int bi = (head_dim - rope_dim) + 2 * p;
                    float y0 = acc[bi + 0], y1 = acc[bi + 1];
                    float c = frow[2 * p + 0], sn = -frow[2 * p + 1];
                    acc[bi + 0] = y0 * c - y1 * sn;
                    acc[bi + 1] = y0 * sn + y1 * c;
                }
                for (int d = 0; d < head_dim; ++d) o_mh[d] = moecher_cpu::f32_to_u16_bf16(acc[d]);
            }
        });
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
    cudaStream_t,
    const uint8_t* comp_mask_batch,
    int comp_mask_stride)
{
    mla_attention_fused_impl(
        raw_q, raw_kv, batch_kv, comp_kv, attn_sink, out,
        d_positions, d_comp_counts, M, freq_table, max_cache_len,
        head_dim, rope_dim, scale, q_norm_eps, window,
        comp_mask_batch, comp_mask_stride, true);
}

void mla_attention_fused_cuda(
    const __nv_bfloat16* raw_q,
    const __nv_bfloat16* raw_kv,
    const __nv_bfloat16* comp_kv,
    const float* attn_sink,
    __nv_bfloat16* out,
    const int32_t* d_position,
    const int32_t* d_comp_count,
    const float* freq_table,
    int max_cache_len,
    int head_dim,
    int rope_dim,
    float scale,
    float q_norm_eps,
    const uint8_t* comp_mask,
    int window,
    cudaStream_t)
{
    mla_attention_fused_impl(
        raw_q, raw_kv, nullptr, comp_kv, attn_sink, out,
        d_position, d_comp_count, 1, freq_table, max_cache_len,
        head_dim, rope_dim, scale, q_norm_eps, window,
        comp_mask, 0, false);
}

// ════════════════════════════════════════════════════════════════════════════════
//  8. MoE Top-6 / Hash Gating, Expert Frequency & Imatrix Accumulation
// ════════════════════════════════════════════════════════════════════════════════

void moe_route_top6_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const float* scores_f32,
    int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t)
{
    if (n_experts <= 0 || top_k <= 0 || !topk_ids || !topk_weights || !scores_f32) return;
    const int cap_exp = std::min(n_experts, 512);
    const int eff_k   = std::min(top_k, cap_exp);
    float s[512];
    int   idx[512];
    for (int i = 0; i < cap_exp; ++i) { s[i] = scores_f32[i]; idx[i] = i; }
    for (int i = 0; i < eff_k; ++i) {
        int m_i = i;
        for (int j = i + 1; j < cap_exp; ++j) if (s[j] > s[m_i]) m_i = j;
        std::swap(s[i], s[m_i]);
        std::swap(idx[i], idx[m_i]);
    }
    float sum = 0.0f;
    for (int k = 0; k < eff_k; ++k) sum += s[k];
    if (sum < 1e-6f) sum = 1e-6f;
    for (int k = 0; k < eff_k; ++k) {
        topk_ids[k]     = idx[k];
        topk_weights[k] = (s[k] / sum) * routed_scaling_factor;
    }
}

void moe_route_top6_from_bf16_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t)
{
    moecher_cpu_models::moe_route_top6_bf16_impl(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        M, n_experts, top_k, routed_scaling_factor, 1.0f, 0);
}

void moe_route_top6_from_bf16_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t s)
{
    moe_route_top6_from_bf16_batch_cuda(topk_ids, topk_weights, scores_bf16, gate_bias, 1, n_experts, top_k, routed_scaling_factor, s);
}

void deepseek_v41_gating_top6_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    float temperature,
    cudaStream_t)
{
    moecher_cpu_models::moe_route_top6_bf16_impl(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        M, n_experts, top_k, routed_scaling_factor, temperature, 1);
}

void deepseek_v41_gating_top6_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    float temperature,
    cudaStream_t s)
{
    deepseek_v41_gating_top6_batch_cuda(topk_ids, topk_weights, scores_bf16, gate_bias, 1, n_experts, top_k, routed_scaling_factor, temperature, s);
}

void moe_route_hash_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    int token_id, int top_k, float routed_scaling_factor,
    cudaStream_t)
{
    if (top_k <= 0 || !topk_ids || !topk_weights) return;
    const float w = routed_scaling_factor / (float)top_k;
    const int64_t* row = (tid2eid_table && token_id >= 0) ? (tid2eid_table + (size_t)token_id * top_k) : nullptr;
    for (int k = 0; k < top_k; ++k) {
        topk_ids[k]     = row ? (int32_t)row[k] : -1;
        topk_weights[k] = w;
    }
}

void moe_route_hash_device_id_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    const int32_t* d_token_id, int top_k, float routed_scaling_factor,
    cudaStream_t s)
{
    if (!d_token_id) return;
    moe_route_hash_cuda(topk_ids, topk_weights, tid2eid_table, d_token_id[0], top_k, routed_scaling_factor, s);
}

void moe_route_hash_device_id_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    const int32_t* d_tokens,
    int M, int top_k, float routed_scaling_factor,
    cudaStream_t s)
{
    if (M <= 0 || !d_tokens) return;
    for (int m = 0; m < M; ++m) {
        moe_route_hash_cuda(topk_ids + (size_t)m * top_k, topk_weights + (size_t)m * top_k, tid2eid_table, d_tokens[m], top_k, routed_scaling_factor, s);
    }
}

void accumulate_expert_freq_cuda(
    uint32_t* expert_counts,
    int32_t* step_topk,
    const int32_t* topk_idx,
    const int32_t* track_flag,
    int layer_id, int stride, int n_experts, int top_k,
    cudaStream_t)
{
    if (!expert_counts || !topk_idx || top_k <= 0) return;
    if (track_flag && track_flag[0] == 0) return;
    for (int k = 0; k < top_k; ++k) {
        int idx = topk_idx[k];
        if (idx >= 0 && idx < n_experts) {
            expert_counts[(size_t)layer_id * stride + idx] += 1u;
            if (step_topk) step_topk[layer_id * top_k + k] = idx;
        }
    }
}

void accumulate_expert_freq_batch_cuda(
    uint32_t* expert_counts,
    const int32_t* topk_idx,
    int M, int layer_id, int stride, int n_experts, int top_k,
    cudaStream_t)
{
    if (!expert_counts || !topk_idx || M <= 0 || top_k <= 0) return;
    const int total = M * top_k;
    for (int i = 0; i < total; ++i) {
        int idx = topk_idx[i];
        if (idx >= 0 && idx < n_experts) {
            expert_counts[(size_t)layer_id * stride + idx] += 1u;
        }
    }
}

void accumulate_expert_imatrix_cuda(
    float* gate_accum,
    float* down_accum,
    uint32_t* expert_counts,
    const __nv_bfloat16* h_norm,
    const int32_t* topk_indices,
    int num_tokens,
    int top_k,
    int n_experts,
    int hidden_dim,
    int moe_intermediate,
    cudaStream_t)
{
    if (num_tokens <= 0 || top_k <= 0 || !h_norm || !topk_indices) return;
    const uint16_t* h_u16 = reinterpret_cast<const uint16_t*>(h_norm);
    std::vector<float> x_sq((size_t)hidden_dim);
    std::vector<float> d_sq((size_t)moe_intermediate);

    for (int t = 0; t < num_tokens; ++t) {
        const uint16_t* tn = h_u16 + (size_t)t * hidden_dim;
        for (int j = 0; j < hidden_dim; ++j) {
            float x = moecher_cpu::u16_bf16_to_f32(tn[j]);
            x_sq[j] = x * x;
        }
        const int lim_d = std::min(moe_intermediate, hidden_dim);
        for (int j = 0; j < lim_d; ++j) {
            float x = moecher_cpu::u16_bf16_to_f32(tn[j]);
            float d = std::fabs(x) / (1.0f + std::exp(-x));
            d_sq[j] = d * d;
        }
        for (int j = lim_d; j < moe_intermediate; ++j) d_sq[j] = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            int eid = topk_indices[t * top_k + k];
            if (eid < 0 || eid >= n_experts) continue;
            if (expert_counts) expert_counts[eid] += 1u;
            if (gate_accum) {
                float* ga = gate_accum + (size_t)eid * hidden_dim;
                for (int j = 0; j < hidden_dim; ++j) ga[j] += x_sq[j];
            }
            if (down_accum) {
                float* da = down_accum + (size_t)eid * moe_intermediate;
                for (int j = 0; j < moe_intermediate; ++j) da[j] += d_sq[j];
            }
        }
    }
}

