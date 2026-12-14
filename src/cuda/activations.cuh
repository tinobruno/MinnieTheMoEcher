#pragma once
// activations.cuh — CUDA kernel declarations for moecher

#if defined(USE_CPU)
#include "cpu/cpu_backend.h"
#elif defined(__APPLE__)
#include "metal/metal_backend.h"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_bf16.hpp>
#endif
#include <cstdint>

// ── RMSNorm ────────────────────────────────────────────────────────────────────
// out[i] = weight[i] * x[i] * rsqrt(mean(x^2) + eps)
void rms_norm_cuda(
    __nv_bfloat16* out,            // [dim]
    const __nv_bfloat16* x,        // [dim]
    const __nv_bfloat16* weight,   // [dim]
    int dim,
    float eps,
    cudaStream_t stream = 0);

// Qwen 3.5 unit-offset: out[i] = (1.0f + weight[i]) * x[i] * rsqrt(mean(x^2) + eps)
void rms_norm_one_centered_cuda(
    __nv_bfloat16* out,            // [dim]
    const __nv_bfloat16* x,        // [dim]
    const __nv_bfloat16* weight,   // [dim]
    int dim,
    float eps,
    cudaStream_t stream = 0);

// Batched: process multiple rows
void rms_norm_cuda_batched(
    __nv_bfloat16* out,            // [n, dim]
    const __nv_bfloat16* x,        // [n, dim]
    const __nv_bfloat16* weight,   // [dim]
    int n, int dim,
    float eps,
    cudaStream_t stream = 0);

void rms_norm_one_centered_cuda_batched(
    __nv_bfloat16* out,            // [n, dim]
    const __nv_bfloat16* x,        // [n, dim]
    const __nv_bfloat16* weight,   // [dim]
    int n, int dim,
    float eps,
    cudaStream_t stream = 0);

void rms_norm_f32_cuda(float* x, int dim, float eps, cudaStream_t stream = 0);

void rms_norm_weighted_f32_cuda(
    float* out,
    const float* x,
    const __nv_bfloat16* weight,
    int dim, float eps,
    cudaStream_t stream = 0);

// Unweighted batched: x * rsqrt(mean(x^2) + eps) per row (no learnable weight)
// Used for per-head Q normalization (DeepseekV4UnweightedRMSNorm)
void rms_norm_unweighted_batched_cuda(
    __nv_bfloat16* out,            // [n, dim]
    const __nv_bfloat16* x,        // [n, dim]
    int n, int dim,
    float eps,
    cudaStream_t stream = 0);

// ── SiLU * mul (SwiGLU) ────────────────────────────────────────────────────────
// out[i] = silu(gate[i]) * up[i], with optional clamping
void silu_mul_cuda(
    __nv_bfloat16* out,            // [n]
    const __nv_bfloat16* gate,     // [n]
    const __nv_bfloat16* up,       // [n]
    int n,
    float swiglu_limit,            // 0 = no clamp
    cudaStream_t stream = 0);

// ── RoPE (Rotary Position Embeddings) ──────────────────────────────────────────
// Apply RoPE to the last rope_dim elements of each head vector
// x shape: [n_heads, head_dim], operates on x[..., head_dim-rope_dim:]
void rope_cuda(
    __nv_bfloat16* x,              // [n_heads, head_dim] or [head_dim] for KV
    int n_vectors,                 // number of vectors (n_heads for Q, 1 for KV)
    int head_dim,
    int rope_dim,
    int position,                  // absolute position in sequence
    const float* freq_table,       // precomputed freqs [max_seq_len, rope_dim/2]
    bool inverse,                  // true for de-rotation on output
    cudaStream_t stream = 0);

// ── FP8 E4M3 dequantization ───────────────────────────────────────────────────
// Dequantize FP8 E4M3 weights to BF16 using E8M0 block scales
// weight: [rows, cols] in F8_E4M3
// scale:  [ceil(rows/block_size), ceil(cols/block_size)] in F8_E8M0
// out:    [rows, cols] in BF16
void fp8_dequant_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,         // F8_E4M3 raw bytes
    const uint8_t* scale,          // F8_E8M0 raw bytes
    int rows, int cols,
    int block_size,                // 128 for this model
    cudaStream_t stream = 0);

void gemv_fp8_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale,
    int rows, int cols,
    int block_size,
    cudaStream_t stream = 0);

void gemv_fp8_grouped_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale,
    int rows, int cols,
    int groups, int block_size,
    cudaStream_t stream = 0);

void gemv_hc_pre_norm_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int mix_size, int hc_dim, float eps, cudaStream_t stream = 0);


// ── FP4 dequantization ────────────────────────────────────────────────────────
// Dequantize FP4 (packed as I8, 2 values per byte) to BF16 using E8M0 scales
// weight: [rows, cols_packed] in I8 (cols_packed = logical_cols / 2)
// scale:  [rows, logical_cols/32] in F8_E8M0  (one scale per 32 fp4 values)
// out:    [rows, logical_cols] in BF16
void fp4_dequant_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,         // packed FP4 bytes
    const uint8_t* scale,          // E8M0 scales
    int rows, int cols_packed,     // cols_packed = logical_cols/2
    int scale_cols,                // number of scale columns
    cudaStream_t stream = 0);

// ── INT2 asymmetric dequantization ────────────────────────────────────────────
// weight: [rows, cols_packed] in I8 (cols_packed = logical_cols / 4)
// scale_min: [rows, logical_cols/64, 2] in BF16 (scale then min contiguous per block)
// out:    [rows, logical_cols] in BF16
void int2_dequant_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale_min,
    int rows, int cols_packed,
    int block_size,
    cudaStream_t stream = 0);

void gemv_int2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale_min,
    int rows, int cols_packed,
    int block_size,
    cudaStream_t stream = 0);
void gemm_int2_cuda(__nv_bfloat16* out, const __nv_bfloat16* A,
                    const uint8_t* weight, const __nv_bfloat16* scale_min,
                    int M, int N, int K_packed, int block_size,
                    cudaStream_t stream = 0);

// ── INT3 symmetric block quantization (Block Size = 32) ───────────────────────
void gemv_int3_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_int3_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemm_int3_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemv_int3_swiglu_fused_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* gate_weight,
    const __nv_bfloat16* gate_scale,
    const uint8_t* up_weight,
    const __nv_bfloat16* up_scale,
    int N, int K, float swiglu_limit = 0.0f,
    cudaStream_t stream = 0);

void gemm_int3_swiglu_fused_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* gate_weight,
    const __nv_bfloat16* gate_scale,
    const uint8_t* up_weight,
    const __nv_bfloat16* up_scale,
    int N, int K, int M, float swiglu_limit = 0.0f,
    cudaStream_t stream = 0);

void dequant_int3_block_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size = 32,
    cudaStream_t stream = 0);

// ── INT4 symmetric block quantization (Block Size = 32) ───────────────────────
void gemv_int4_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_int4_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemm_int4_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemv_int4_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemm_int4_f32_batch_cuda(
    float* out,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void dequant_int4_block_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size = 32,
    cudaStream_t stream = 0);

void gemv_int4_grouped_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int M, int N, int K, int groups,
    cudaStream_t stream = 0);

void gemv_int4_swiglu_fused_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* gate_weight,
    const __nv_bfloat16* gate_scale,
    const uint8_t* up_weight,
    const __nv_bfloat16* up_scale,
    int N, int K, float swiglu_limit,
    cudaStream_t stream = 0);

void gemm_int4_swiglu_fused_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* gate_weight,
    const __nv_bfloat16* gate_scale,
    const uint8_t* up_weight,
    const __nv_bfloat16* up_scale,
    int N, int K, int M, float swiglu_limit,
    cudaStream_t stream = 0);

// ── FP4 E2M1 Vectorized GEMV / GEMM (Block-32 F8_E8M0 scales) ─────────────────
void gemv_fp4_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_fp4_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_fp4_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemm_fp4_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemm_fp4_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemm_fp4_f32_batch_cuda(
    float* out,
    const __nv_bfloat16* A,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemv_fp4_swiglu_fused_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* gate_weight,
    const uint8_t* gate_scale,
    const uint8_t* up_weight,
    const uint8_t* up_scale,
    int N, int K, float swiglu_limit,
    cudaStream_t stream = 0);

void gemm_fp4_swiglu_fused_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* A,
    const uint8_t* gate_weight,
    const uint8_t* gate_scale,
    const uint8_t* up_weight,
    const uint8_t* up_scale,
    int N, int K, int M, float swiglu_limit,
    cudaStream_t stream = 0);

// ── 2:4 Structured Sparse NVFP4 Operations ────────────────────────────────────
void gemv_sparse_nvfp4_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* meta,
    const uint8_t* scale,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_sparse_nvfp4_swiglu_fused_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* gate_weight,
    const uint8_t* gate_meta,
    const uint8_t* gate_scale,
    const uint8_t* up_weight,
    const uint8_t* up_meta,
    const uint8_t* up_scale,
    int N, int K, float swiglu_limit,
    cudaStream_t stream = 0);

// ── Blackwell Hardware Tensor Core FP4 Operations ────────────────────────────
void quantize_bf16_to_fp4_e2m1_cuda(
    uint8_t* A_fp4,
    uint8_t* A_scale,
    const __nv_bfloat16* A,
    int M, int K,
    cudaStream_t stream = 0);

void gemm_fp4_blackwell_tensorcore_cuda(
    __nv_bfloat16* out,
    const uint8_t* A_fp4,
    const uint8_t* A_scale,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemm_fp4_residual_blackwell_tensorcore_cuda(
    __nv_bfloat16* inout,
    const uint8_t* A_fp4,
    const uint8_t* A_scale,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemm_fp4_f32_blackwell_tensorcore_cuda(
    float* out,
    const uint8_t* A_fp4,
    const uint8_t* A_scale,
    const uint8_t* weight,
    const uint8_t* scale,
    int N, int K, int M,
    cudaStream_t stream = 0);

void gemm_fp4_swiglu_blackwell_tensorcore_cuda(
    __nv_bfloat16* out,
    const uint8_t* A_fp4,
    const uint8_t* A_scale,
    const uint8_t* gate_weight,
    const uint8_t* gate_scale,
    const uint8_t* up_weight,
    const uint8_t* up_scale,
    int N, int K, int M,
    float swiglu_limit = 0.0f,
    cudaStream_t stream = 0);

void vector_add_bf16_cuda(
    __nv_bfloat16* a,
    const __nv_bfloat16* b,
    int n,
    cudaStream_t stream = 0);

// ── IQ2_XXS quantization ──────────────────────────────────────────────────────
#define QK_IQ2_XXS 256

struct __align__(2) block_iq2_xxs {
    half d;              // 16-bit scale
    uint16_t qs[32];     // 32 x 16-bit = 64 bytes (256 weights)
};
static_assert(sizeof(block_iq2_xxs) == 66, "wrong iq2_xxs block size");

void iq2_xxs_dequant_cuda(
    __nv_bfloat16* out,
    const block_iq2_xxs* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_relu2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_scaled_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    float alpha,
    int rows, int cols,
    cudaStream_t stream = 0);

// ── Q8_0 GGML Quantization ──────────────────────────────────────────────────
#define QK8_0 32

struct __align__(2) block_q8_0 {
    half d;              // 16-bit scale
    int8_t qs[32];       // 32 x 8-bit quants
};
static_assert(sizeof(block_q8_0) == 34, "wrong q8_0 block size");

void gemv_q8_0_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_q8_0_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_q8_0_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void q8_0_dequant_cuda(
    __nv_bfloat16* out,
    const block_q8_0* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemm_q8_0_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_q8_0_f32_batch_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_q8_0_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_q8_0* weight,
    int M, int N, int K,
    cudaStream_t stream = 0);

// ── Q2_K quantization ─────────────────────────────────────────────────────────
#define QK_K 256

struct __align__(4) block_q2_K {
    uint8_t scales[16];  // 16 x 8-bit scales (scale and min for 16 sub-blocks of 16 weights)
    uint8_t qs[64];      // 64 x 8-bit = 256 2-bit quants
    half d;              // super-block scale
    half dmin;           // super-block min
};
static_assert(sizeof(block_q2_K) == 84, "wrong q2_K block size");

void q2_k_dequant_cuda(
    __nv_bfloat16* out,
    const block_q2_K* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

void gemv_q2_k_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_q2_K* weight,
    int rows, int cols,
    cudaStream_t stream = 0);

// ── Embedding lookup ───────────────────────────────────────────────────────────
void embedding_cuda(
    __nv_bfloat16* out,            // [seq_len, dim]
    const __nv_bfloat16* table,    // [vocab_size, dim]
    const int32_t* ids,            // [seq_len]
    int seq_len, int dim,
    cudaStream_t stream = 0);

void embedding_int4_cuda(
    __nv_bfloat16* out,            // [seq_len, dim]
    const uint8_t* table_w,        // [vocab_size, dim / 2] (INT4 packed)
    const __nv_bfloat16* table_s,  // [vocab_size, dim / 32] (BF16 scales)
    const int32_t* ids,            // [seq_len]
    int seq_len, int dim,
    cudaStream_t stream = 0);

void embedding_fp4_cuda(
    __nv_bfloat16* out,            // [seq_len, dim]
    const uint8_t* table_w,        // [vocab_size, dim / 2] (FP4 packed)
    const uint8_t* table_s,        // [vocab_size, dim / 32] (F8_E8M0 scales)
    const int32_t* ids,            // [seq_len]
    int seq_len, int dim,
    cudaStream_t stream = 0);

void embedding_broadcast_cuda(
    __nv_bfloat16* hidden,         // [dim]
    __nv_bfloat16* hc_state,       // [hc, dim]
    const __nv_bfloat16* table,    // [vocab_size, dim]
    int token_id, int dim, int hc,
    cudaStream_t stream = 0);

// ── Softmax ────────────────────────────────────────────────────────────────────
// Row-wise softmax: out[row][col] = exp(x[row][col]) / sum_col(exp(x[row][col]))
void softmax_cuda(
    float* out,                    // [rows, cols]
    const float* x,                // [rows, cols]
    int rows, int cols,
    cudaStream_t stream = 0);

// ── Residual add ───────────────────────────────────────────────────────────────
void add_cuda(
    __nv_bfloat16* out,            // [n]
    const __nv_bfloat16* a,        // [n]
    const __nv_bfloat16* b,        // [n]
    int n,
    cudaStream_t stream = 0);

void add_f32_sigmoid_cuda(
    float* out,
    const float* a,
    const float* bias,
    int n,
    bool apply_sigmoid,
    cudaStream_t stream = 0);

// ── Weighted add (for expert combination) ──────────────────────────────────────
// out += weight * x
void weighted_add_cuda(
    __nv_bfloat16* out,            // [dim]
    const __nv_bfloat16* x,        // [dim]
    float weight,
    int dim,
    cudaStream_t stream = 0);

// ── Top-k selection ────────────────────────────────────────────────────────────
// Find top-k indices and values from scores
void topk_cuda(
    float* out_vals,               // [k]
    int32_t* out_idx,              // [k]
    const float* scores,           // [n]
    int n, int k,
    cudaStream_t stream = 0);

void argmax_f32_cuda(
    int32_t* out,
    const float* logits,
    int n,
    cudaStream_t stream = 0);

void apply_repetition_penalty_cuda(
    float* logits,
    const int32_t* history_tokens,
    int num_tokens,
    float penalty,
    cudaStream_t stream = 0);

void argmax_f32_batch_cuda(
    int32_t* out,
    const float* logits,
    int n, int M,
    cudaStream_t stream = 0);

void sample_multinomial_f32_cuda(
    int32_t* out,
    float* logits,
    int n,
    float temperature,
    float rand_val,
    float min_p = 0.0f,
    cudaStream_t stream = 0,
    int top_k = 2048,
    float top_p = 0.95f);

// ── sqrt(softplus(x)) scoring ──────────────────────────────────────────────────
void sqrtsoftplus_cuda(
    float* out,                    // [n]
    const float* x,                // [n]
    int n,
    cudaStream_t stream = 0);

// ── HC Sinkhorn split ──────────────────────────────────────────────────────────
// Implements the Hyper-Connection pre/post mixing
// mixes: [(2+hc)*hc] raw values from the linear projection
// Returns pre[hc], post[hc], comb[hc, hc] after sigmoid + Sinkhorn
void hc_split_sinkhorn_cuda(
    float* pre,                    // [hc_mult]
    float* post,                   // [hc_mult]
    float* comb,                   // [hc_mult * hc_mult]
    const float* mixes,            // [(2+hc_mult)*hc_mult]
    const float* scale,            // [3]
    const float* base,             // [(2+hc_mult)*hc_mult]
    int hc_mult,
    int sinkhorn_iters,
    float eps,
    cudaStream_t stream = 0);

// ── Precompute RoPE frequency table ────────────────────────────────────────────
void precompute_freqs_cuda(
    float* freqs,                  // [max_seq_len, rope_dim/2]  stores cos,sin interleaved
    int max_seq_len,
    int rope_dim,
    float base,
    float factor,
    int original_seq_len,
    int beta_fast,
    int beta_slow,
    cudaStream_t stream = 0);

// ── BF16 <-> F32 conversions ───────────────────────────────────────────────────
void bf16_to_f32_cuda(float* out, const __nv_bfloat16* in, int n, cudaStream_t stream = 0);
void f32_to_bf16_cuda(__nv_bfloat16* out, const float* in, int n, cudaStream_t stream = 0);

// ── Custom MLA Attention Kernel ─────────────────────────────────────────────
void mla_attention_cuda(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv,
    const float* attn_sink,
    __nv_bfloat16* out,
    int n_heads,
    int cache_len,
    int head_dim,
    float scale,
    cudaStream_t stream = 0);

// ── Compressor Kernels ─────────────────────────────────────────────────────

// BF16 matrix-vector product: out[N] = W[N,K] @ x[K] (row-major W)
// Used for compressor projections (wkv, wgate) which are BF16, not FP8
void gemv_bf16_cuda(
    float* out,                    // [N] F32 output (for accumulation precision)
    const __nv_bfloat16* W,        // [N, K] BF16 weight matrix (row-major)
    const __nv_bfloat16* x,        // [K] BF16 input vector
    int N, int K,
    cudaStream_t stream = 0);

void gemv_bf16_out_bf16_cuda(
    __nv_bfloat16* out,            // [N] BF16 output
    const __nv_bfloat16* W,        // [N, K] BF16 weight matrix (row-major)
    const __nv_bfloat16* x,        // [K] BF16 input vector
    int N, int K,
    cudaStream_t stream = 0);

void gemv_bf16_batch_cuda(
    float* out,                    // [M, N] F32 output
    const __nv_bfloat16* W,        // [N, K] BF16 weight matrix (row-major)
    const __nv_bfloat16* X,        // [M, K] BF16 input vectors
    int N, int K, int M,
    cudaStream_t stream = 0);

#if defined(__APPLE__) || defined(USE_CPU)
void deltanet_in_proj_ab_batch_cuda(
    __nv_bfloat16* out_a,
    __nv_bfloat16* out_b,
    const __nv_bfloat16* Wa,
    const __nv_bfloat16* Wb,
    const __nv_bfloat16* X,
    int N, int K, int M,
    cudaStream_t stream = 0);
#endif

void gemv_bf16_out_bf16_batch_cuda(
    __nv_bfloat16* out,            // [M, N] BF16 output
    const __nv_bfloat16* W,        // [N, K] BF16 weight matrix (row-major)
    const __nv_bfloat16* X,        // [M, K] BF16 input vectors
    int N, int K, int M,
    cudaStream_t stream = 0);

// Softmax-gated weighted sum for KV compression (non-overlapping)
// Computes: out[d] = sum_i( kv[i][d] * softmax(score[i][d]) ) for d in [0, dim)
// kv:    [window, dim] F32 — accumulated KV entries in the compression window
// score: [window, dim] F32 — gate scores (with APE already added)
// out:   [dim] F32 — compressed KV entry
void compressor_pool_cuda(
    float* out,                    // [dim]
    const float* kv,               // [window, dim]
    const float* score,            // [window, dim]
    int window,                    // compression window size (ratio or 2*ratio for overlap)
    int dim,                       // output dimension (head_dim for non-overlap, coff*head_dim)
    cudaStream_t stream = 0);

// Combine raw sliding-window KV and compressed KV into a contiguous buffer
// for attention. Copies raw_kv[raw_len, head_dim] then comp_kv[comp_len, head_dim]
void combine_kv_cuda(
    __nv_bfloat16* out,            // [raw_len + comp_len, head_dim]
    const __nv_bfloat16* raw_kv,   // [raw_len, head_dim]
    int raw_len,
    const __nv_bfloat16* comp_kv,  // [comp_len, head_dim]
    int comp_len,
    int head_dim,
    cudaStream_t stream = 0);

void hc_pre_weighted_add_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state, const float* pre_weights,
    int dim, int hc, cudaStream_t stream = 0);

void hc_pre_weighted_add_norm_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int dim, int hc, float eps, cudaStream_t stream = 0);

void hc_post_update_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden, const __nv_bfloat16* hc_residual,
    const float* post_weights, const float* comb_weights,
    int dim, int hc, cudaStream_t stream = 0);

void hc_head_reduce_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state,
    const float* mixes, const float* scale, const float* base,
    int dim, int hc, cudaStream_t stream = 0);

void gemv_iq2_xxs_swiglu_fused_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* w1,
    const block_iq2_xxs* w3,
    int N, int K, float swiglu_limit,
    cudaStream_t stream = 0);

void populate_active_expert_ptrs_cuda(
    const void** active_ptrs,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int top_k,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_moe_swiglu_fused_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    const void* const* active_expert_ptrs,
    int w1_offset, int w3_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids = nullptr,
    const void* const* flat_expert_ptrs = nullptr,
    int layer_id = 0, int n_experts = 256,
    cudaStream_t stream = 0);

void gemv_q2_k_moe_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const void* const* active_expert_ptrs,
    int w2_offset,
    int N, int K,
    const int32_t* topk_ids = nullptr,
    const void* const* flat_expert_ptrs = nullptr,
    int layer_id = 0, int n_experts = 256,
    cudaStream_t stream = 0);

void moe_route_top6_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const float* scores_f32,
    int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

void moe_route_hash_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    int token_id, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

void moe_route_hash_device_id_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    const int32_t* d_token_id, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

void moe_route_top6_from_bf16_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

// ── DeepSeek-V4.1-Flash Top-6 Gating with Softmax temperature scaling & SqrtSoftplus ──
void deepseek_v41_gating_top6_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    float temperature = 1.0f,
    cudaStream_t stream = 0);

void deepseek_v41_gating_top6_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    float temperature = 1.0f,
    cudaStream_t stream = 0);

inline void moe_route_topk_from_bf16_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0)
{
    moe_route_top6_from_bf16_cuda(topk_ids, topk_weights, scores_bf16, gate_bias, n_experts, top_k, routed_scaling_factor, stream);
}

void gemv_f32_cuda(
    float* out,
    const float* vec,
    const float* matrix,
    int M, int K,
    cudaStream_t stream = 0);

void fused_moe_accum_dynamic_cuda(
    __nv_bfloat16* accum,
    const __nv_bfloat16* down_buf,
    const float* topk_weights,
    const __nv_bfloat16* shared_down,
    int dim,
    int top_k = 6,
    cudaStream_t stream = 0);

inline void fused_moe_accum_dynamic_cuda(
    __nv_bfloat16* accum,
    const __nv_bfloat16* down_buf,
    const float* topk_weights,
    const __nv_bfloat16* shared_down,
    int dim,
    cudaStream_t stream)
{
    fused_moe_accum_dynamic_cuda(accum, down_buf, topk_weights, shared_down, dim, 6, stream);
}

void fused_moe_accum_6_cuda(
    __nv_bfloat16* accum,
    const __nv_bfloat16* down_ptrs,
    float w0, float w1, float w2, float w3, float w4, float w5,
    int dim, cudaStream_t stream = 0);

// Device-driven kernels for CUDA Graph capture
void embedding_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_token_id, int dim, int hc,
    cudaStream_t stream = 0);

void embedding_int4_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const uint8_t* table_w, const __nv_bfloat16* table_s,
    const int32_t* d_token_id, int dim, int hc,
    cudaStream_t stream = 0);

void rope_device_pos_cuda(
    __nv_bfloat16* x, int n_vectors, int head_dim, int rope_dim,
    const int32_t* d_position, const float* freq_table, bool inverse,
    cudaStream_t stream = 0);

void rope_device_pos_batch_cuda(
    __nv_bfloat16* x, int M, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t stream = 0);

void store_kv_device_pos_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_position, int window, int head_dim,
    cudaStream_t stream = 0);

void store_kv_batch_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_positions, int M, int window, int head_dim,
    cudaStream_t stream = 0);

void init_mla_dynamic_shared_memory();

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
    const uint8_t* comp_mask = nullptr,
    int window = 128,
    cudaStream_t stream = 0);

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
    int window = 128,
    cudaStream_t stream = 0,
    const uint8_t* comp_mask_batch = nullptr,
    int comp_mask_stride = 0);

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
    // Optional Indexer compressor parameters (for ratio == 4, or wk/k_norm for V4.1)
    const float* idx_proj_kv = nullptr,
    const float* idx_proj_gate = nullptr,
    float* idx_kv_state = nullptr,
    float* idx_score_state = nullptr,
    const float* idx_ape = nullptr,
    const __nv_bfloat16* idx_norm = nullptr,
    __nv_bfloat16* idx_comp_kv_cache = nullptr,
    int max_comp = 0,
    cudaStream_t stream = 0,
    const __nv_bfloat16* idx_wk = nullptr);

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
    int max_comp = 0,
    cudaStream_t stream = 0,
    const __nv_bfloat16* idx_wk = nullptr,
    const __nv_bfloat16* idx_k_norm = nullptr,
    __nv_bfloat16* idx_comp_kv_cache = nullptr);

void indexer_score_and_mask_cuda(
    uint8_t* out_mask,
    float* out_scores,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q,
    const float* weights,
    const int32_t* d_comp_count,
    int max_comp_entries,
    int top_k = 512,
    cudaStream_t stream = 0,
    int n_heads = 64);

void rope_device_pos_multihead_batch_cuda(
    __nv_bfloat16* x, int M, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse,
    cudaStream_t stream = 0);

void indexer_score_and_mask_batch_cuda(
    uint8_t* out_mask_batch,
    float* out_scores_batch,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q_batch,
    const float* weights_batch,
    const int32_t* d_positions,
    int M,
    int ratio,
    int max_comp_entries,
    int top_k = 512,
    cudaStream_t stream = 0,
    int n_heads = 32);

void accumulate_expert_imatrix_cuda(
    float* gate_accum,             // [n_experts, hidden_dim]
    float* down_accum,             // [n_experts, moe_intermediate]
    uint32_t* expert_counts,       // [n_experts]
    const __nv_bfloat16* h_norm,   // [num_tokens, hidden_dim]
    const int32_t* topk_indices,   // [num_tokens, top_k]
    int num_tokens,
    int top_k,
    int n_experts,
    int hidden_dim,
    int moe_intermediate,
    cudaStream_t stream = 0);

// ── Standard GQA & RoPE for Qwen / Llama ───────────────────────────────────────
void rope_standard_cuda(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float rope_theta = 1000000.0f,
    cudaStream_t stream = 0);

void gqa_attention_decode_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* q,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const __nv_bfloat16* new_k,
    const __nv_bfloat16* new_v,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    int max_seq_len,
    cudaStream_t stream = 0);

// ── Qwen 3.8 Gated GQA Attention Decode (with QK Norm + Gate) ────────────────
#if defined(__APPLE__) || defined(USE_CPU)
void qwen_gqa_decode_gated_cuda(
    __nv_bfloat16* out,             // [n_q_heads * head_dim] (6144)
    const __nv_bfloat16* q_and_gate,// [2 * n_q_heads * head_dim] (12288)
    __nv_bfloat16* k,               // [n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim]
    const __nv_bfloat16* k_norm_w,  // [head_dim]
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = 0,
    int cache_pos = -1);
#else
void qwen_gqa_decode_gated_cuda(
    __nv_bfloat16* out,             // [n_q_heads * head_dim] (6144)
    const __nv_bfloat16* q_and_gate,// [2 * n_q_heads * head_dim] (12288)
    __nv_bfloat16* k,               // [n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim]
    const __nv_bfloat16* k_norm_w,  // [head_dim]
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = 0);
#endif

void qwen_gqa_decode_gated_fp8_cuda(
    __nv_bfloat16* out,             // [n_q_heads * head_dim] (6144)
    const __nv_bfloat16* q_and_gate,// [2 * n_q_heads * head_dim] (12288)
    __nv_bfloat16* k,               // [n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim]
    const __nv_bfloat16* k_norm_w,  // [head_dim]
    uint8_t* k_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    uint8_t* v_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = 0);

void qwen_gqa_decode_gated_fp8_batch_cuda(
    __nv_bfloat16* out,             // [M, n_q_heads * head_dim]
    const __nv_bfloat16* q_and_gate,// [M, 2 * n_q_heads * head_dim]
    __nv_bfloat16* k,               // [M, n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [M, n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim]
    const __nv_bfloat16* k_norm_w,  // [head_dim]
    uint8_t* k_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    uint8_t* v_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int M,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = 0);

// ── Qwen 2 / 2.5 Standard GQA Attention Decode (Ungated) ─────────────────────
void qwen2_gqa_decode_fp8_cuda(
    __nv_bfloat16* out,             // [n_q_heads * head_dim]
    const __nv_bfloat16* q,         // [n_q_heads * head_dim]
    __nv_bfloat16* k,               // [n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim] (optional)
    const __nv_bfloat16* k_norm_w,  // [head_dim] (optional)
    uint8_t* k_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    uint8_t* v_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* d_mrope_pos = nullptr,
    cudaStream_t stream = 0);

void qwen2_gqa_decode_fp8_batch_cuda(
    __nv_bfloat16* out,             // [M, n_q_heads * head_dim]
    const __nv_bfloat16* q,         // [M, n_q_heads * head_dim]
    __nv_bfloat16* k,               // [M, n_kv_heads * head_dim]
    const __nv_bfloat16* v,         // [M, n_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w,  // [head_dim] (optional)
    const __nv_bfloat16* k_norm_w,  // [head_dim] (optional)
    uint8_t* k_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    uint8_t* v_cache,               // [max_seq_len, n_kv_heads, head_dim] FP8
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int32_t* d_pos,
    int pos_scalar,
    int M,
    int max_seq_len,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* d_mrope_pos = nullptr,
    cudaStream_t stream = 0);

// ── Qwen 3.8 Gated DeltaNet Linear Attention Decode ───────────────────────────
void deltanet_linear_attention_decode_cuda(
    __nv_bfloat16* out,             // [6144] (48 heads * 128)
    const __nv_bfloat16* in_qkv,    // [10240] (Q: 2048, K: 2048, V: 6144)
    const __nv_bfloat16* in_z,      // [6144]
    const __nv_bfloat16* in_a,      // [48]
    const __nv_bfloat16* in_b,      // [48]
    const __nv_bfloat16* conv1d_w,  // [10240, 4]
    const __nv_bfloat16* in_conv_state, // [10240, 4]
    __nv_bfloat16* out_conv_state,      // [10240, 4]
    const __nv_bfloat16* A_log,     // [48]
    const __nv_bfloat16* dt_bias,   // [48]
    const __nv_bfloat16* norm_w,    // [128]
    const __nv_bfloat16* in_ssm_state,  // [48, 128, 128] BF16 (50% memory cut)
    __nv_bfloat16* out_ssm_state,       // [48, 128, 128] BF16
    int num_k_heads = 16,
    int num_v_heads = 48,
    int head_dim = 128,
    cudaStream_t stream = 0);

inline void deltanet_linear_attention_decode_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in_qkv,
    const __nv_bfloat16* in_z,
    const __nv_bfloat16* in_a,
    const __nv_bfloat16* in_b,
    const __nv_bfloat16* conv1d_w,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* ssm_state,
    int num_k_heads = 16,
    int num_v_heads = 48,
    int head_dim = 128,
    cudaStream_t stream = 0)
{
    deltanet_linear_attention_decode_cuda(
        out, in_qkv, in_z, in_a, in_b, conv1d_w,
        conv_state, conv_state,
        A_log, dt_bias, norm_w,
        ssm_state, ssm_state,
        num_k_heads, num_v_heads, head_dim, stream);
}

void deltanet_linear_attention_decode_batch_cuda(
    __nv_bfloat16* out,                 // [M, 6144]
    const __nv_bfloat16* in_qkv,        // [M, 10240]
    const __nv_bfloat16* in_z,          // [M, 6144]
    const __nv_bfloat16* in_a,          // [M, 48]
    const __nv_bfloat16* in_b,          // [M, 48]
    const __nv_bfloat16* conv1d_w,      // [10240, 4]
    const __nv_bfloat16* in_conv_state, // [10240, 4]
    __nv_bfloat16* out_conv_state,      // [10240, 4]
    __nv_bfloat16* slot_conv_0,
    __nv_bfloat16* slot_conv_1,
    __nv_bfloat16* slot_conv_2,
    __nv_bfloat16* slot_conv_3,
    const __nv_bfloat16* A_log,         // [48]
    const __nv_bfloat16* dt_bias,       // [48]
    const __nv_bfloat16* norm_w,        // [128]
    const __nv_bfloat16* in_ssm_state,  // [48, 128, 128] BF16
    __nv_bfloat16* out_ssm_state,       // [48, 128, 128] BF16
    __nv_bfloat16* slot_ssm_0,
    __nv_bfloat16* slot_ssm_1,
    __nv_bfloat16* slot_ssm_2,
    __nv_bfloat16* slot_ssm_3,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    int M,
    cudaStream_t stream = 0);

// ── GPU-Native MoE Expert Activation Frequency Counter ──────────────────────────
void accumulate_expert_freq_cuda(
    uint32_t* expert_counts,
    int32_t* step_topk,
    const int32_t* topk_idx,
    const int32_t* track_flag,
    int layer_id,
    int stride,
    int n_experts,
    int top_k,
    cudaStream_t stream = 0);

void accumulate_expert_freq_batch_cuda(
    uint32_t* expert_counts,
    const int32_t* topk_idx,
    int M,
    int layer_id,
    int stride,
    int n_experts,
    int top_k,
    cudaStream_t stream = 0);

// ── Increment Int32 Scalar on Device (CUDA Graph Compatible) ────────────────────
void increment_i32_cuda(int32_t* ptr, int inc, cudaStream_t stream = 0);

// ── Fast GPU Quantization: BF16 to INT4 Symmetric (Block Size = 32, Zero-point 8) ──
void quantize_bf16_to_int4_symmetric_cuda(
    uint8_t* out_packed,
    __nv_bfloat16* out_scale,
    const __nv_bfloat16* in_bf16,
    int N, int K,
    cudaStream_t stream = 0);

// ── DeepSeek V4 Batched Prefill CUDA Kernels ──────────────────────────────────
void embedding_broadcast_batch_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_tokens,
    int M, int dim, int hc,
    cudaStream_t stream = 0);

void gemv_hc_pre_norm_batch_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int M, int mix_size, int hc_dim, float eps,
    cudaStream_t stream = 0);

void hc_split_sinkhorn_batch_cuda(
    float* pre, float* post, float* comb,
    const float* mixes, const float* scale,
    const float* base, int M, int hc_mult,
    int sinkhorn_iters, float eps,
    cudaStream_t stream = 0);

void hc_pre_weighted_add_norm_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int M, int dim, int hc, float eps,
    cudaStream_t stream = 0);

void hc_post_update_batch_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden,
    const __nv_bfloat16* hc_residual, const float* post_weights,
    const float* comb_weights, int M, int dim, int hc,
    cudaStream_t stream = 0);

void gemv_fp8_grouped_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const uint8_t* scale,
    int M, int N, int K, int groups, int block_size,
    cudaStream_t stream = 0);

void moe_route_top6_from_bf16_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

inline void moe_route_topk_from_bf16_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const __nv_bfloat16* scores_bf16,
    const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0)
{
    moe_route_top6_from_bf16_batch_cuda(topk_ids, topk_weights, scores_bf16, gate_bias, M, n_experts, top_k, routed_scaling_factor, stream);
}

void moe_route_hash_device_id_batch_cuda(
    int32_t* topk_ids,
    float* topk_weights,
    const int64_t* tid2eid_table,
    const int32_t* d_tokens,
    int M, int top_k, float routed_scaling_factor,
    cudaStream_t stream = 0);

void gemv_iq2_xxs_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_offset, int w3_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int M,
    cudaStream_t stream = 0);

void gemv_q2_k_moe_batch_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    int w2_offset, int N, int K, int M,
    cudaStream_t stream = 0);

void fused_moe_accum_dynamic_batch_cuda(
    __nv_bfloat16* accum,
    const __nv_bfloat16* down_buf,
    const float* topk_weights,
    const __nv_bfloat16* shared_down,
    int dim, int M,
    cudaStream_t stream = 0);

// ── Mixed Quantization MoE Operations (Hot: Dense FP4_E2M1, Cold: IQ2_XXS + Q2_K) ──
void build_moe_work_tiles_cuda(
    const int32_t* topk_ids,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M,
    cudaStream_t stream = 0);

void gemv_mixed_moe_swiglu_grouped_pass_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset,
    int N, int K, float swiglu_limit,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int M, bool is_hot_pass,
    cudaStream_t stream = 0,
    int exact_num_tiles = -1);

void gemv_mixed_moe_down_grouped_pass_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    int w2_cold_offset, int N, int K, int M, bool is_hot_pass,
    cudaStream_t stream = 0,
    int exact_num_tiles = -1);

void gemv_mixed_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M,
    cudaStream_t stream = 0);

void gemv_mixed_moe_down_batch_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts,
    int w2_cold_offset, int N, int K, int M,
    cudaStream_t stream = 0);

// ── Blackwell FP8 (sm_120a) Accelerators ──────────────────────────────────────
void quantize_bf16_to_fp8_e4m3_cuda(
    uint8_t* out,
    const __nv_bfloat16* in,
    int total_elements,
    cudaStream_t stream = 0);

void dequant_int4_to_fp8_block_cuda(
    uint8_t* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size = 32,
    cudaStream_t stream = 0);

void dequant_int3_to_fp8_block_cuda(
    uint8_t* out,
    const uint8_t* weight,
    const __nv_bfloat16* scale,
    int N, int K,
    int block_size = 32,
    cudaStream_t stream = 0);

// ── Speculative Tree Attention Kernels ─────────────────────────────────────────
void top2_f32_cuda(
    int32_t* out_indices,
    float* out_values,
    const float* logits,
    int n,
    cudaStream_t stream = 0);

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
    cudaStream_t stream = 0);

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
    cudaStream_t stream = 0);

void compact_tree_kv_cache_cuda(
    uint8_t* k_cache,
    uint8_t* v_cache,
    const int32_t* d_winning_slots,
    int pos_base,
    int L,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream = 0);

// ── NVIDIA Nemotron 3.5 Lightning (NVFP4, Squared ReLU, FP8 Scalar, Mamba-2) ───
void gemv_nvfp4_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_relu2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_f32_cuda(
    float* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_nvfp4_scaled_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    float alpha,
    int N, int K,
    cudaStream_t stream = 0);

void relu2_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* in,
    int n,
    cudaStream_t stream = 0);

void gemv_fp8_scalar_scale_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    float scale_val,
    int N, int K,
    cudaStream_t stream = 0);

void gemv_fp8_scalar_scale_residual_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const uint8_t* weight,
    float scale_val,
    int N, int K,
    cudaStream_t stream = 0);

void mamba2_nemotron_step_cuda(
    __nv_bfloat16* ssm_out,       // [intermediate_size] (4096 or 8192)
    const __nv_bfloat16* in_proj, // [in_proj_dim] (10304 or 18560)
    const __nv_bfloat16* conv1d_w,// [conv_channels, 4]
    const __nv_bfloat16* conv1d_b,// [conv_channels]
    __nv_bfloat16* conv_state,    // [conv_channels, 4]
    const __nv_bfloat16* A_log,   // [num_heads]
    const __nv_bfloat16* D,       // [num_heads]
    const __nv_bfloat16* dt_bias, // [num_heads]
    const __nv_bfloat16* norm_w,  // [intermediate_size]
    float* ssm_state,             // [num_heads, head_dim, 128] FP32 state for numerical stability
    __nv_bfloat16* conv_buf,      // [conv_channels]
    float* temp_out,              // [intermediate_size]
    float rms_norm_eps,
    cudaStream_t stream = 0,
    int num_heads = 64,
    int head_dim = 64);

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
    cudaStream_t stream = 0,
    int num_heads = 64,
    int head_dim = 64,
    __nv_bfloat16* conv_state_slot0 = nullptr,
    float* ssm_state_slot0 = nullptr,
    __nv_bfloat16* conv_state_slot1 = nullptr,
    float* ssm_state_slot1 = nullptr,
    __nv_bfloat16* conv_state_slot2 = nullptr,
    float* ssm_state_slot2 = nullptr);

void gemm_fp8_scalar_scale_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* mat,
    const uint8_t* weight,
    float scale_val,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_fp8_scalar_scale_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* mat,
    const uint8_t* weight,
    float scale_val,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_nvfp4_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* mat,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_nvfp4_relu2_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* mat,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_nvfp4_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* mat,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int M, int N, int K,
    cudaStream_t stream = 0);

void moe_bin_tokens_cuda(
    int32_t* expert_offsets,
    int32_t* expert_token_indices,
    int32_t* expert_token_slots,
    const int32_t* topk_ids,
    int total_selections,
    int top_k = 6,
    int n_experts = 128,
    cudaStream_t stream = 0);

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
    cudaStream_t stream = 0,
    int top_k = 6,
    int n_experts = 128,
    size_t up_s_offset = 0);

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
    cudaStream_t stream = 0,
    int top_k = 6,
    int n_experts = 128,
    int down_offset_padding = 0,
    size_t down_w_offset = 0,
    size_t down_s_offset = 0);

void gemm_iq2_xxs_relu2_batch_cuda(
    __nv_bfloat16* out,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int M, int N, int K,
    cudaStream_t stream = 0);

void gemm_iq2_xxs_residual_batch_cuda(
    __nv_bfloat16* inout,
    const __nv_bfloat16* vec,
    const block_iq2_xxs* weight,
    int M, int N, int K,
    cudaStream_t stream = 0);

void moe_iq2_xxs_binned_up_relu2_batch_cuda(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* hidden_in,
    const int32_t* expert_offsets,
    const int32_t* expert_token_indices,
    const int32_t* expert_token_slots,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int M, int N, int K,
    cudaStream_t stream = 0,
    int top_k = 9,
    int n_experts = 496);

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
    cudaStream_t stream = 0,
    int top_k = 9,
    int n_experts = 496,
    size_t down_offset_bytes = 675840);

void nvfp4_dequant_cuda(
    __nv_bfloat16* out,
    const uint8_t* weight,
    const uint8_t* scale_fp8,
    float scale_2,
    int rows, int cols,
    cudaStream_t stream = 0);

void moe_iq2_xxs_up_relu2_m1_cuda(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* hidden_in,
    const int32_t* topk_ids,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int N, int K,
    cudaStream_t stream = 0,
    int top_k = 6,
    int n_experts = 512,
    int M = 1);

void moe_iq2_xxs_down_scaled_residual_m1_cuda(
    __nv_bfloat16* hidden_out,
    const __nv_bfloat16* gate_in,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* const* expert_ptrs,
    const float* expert_scales,
    int N, int K,
    cudaStream_t stream = 0,
    int top_k = 6,
    int n_experts = 512,
    size_t down_offset_bytes = 675840,
    int M = 1);

void engram_gated_residual_cuda(
    __nv_bfloat16* hc_state,
    const __nv_bfloat16* kv,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    int M, int hc_mult, int dim, float eps,
    cudaStream_t stream = 0);


