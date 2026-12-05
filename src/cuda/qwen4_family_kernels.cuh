#pragma once

#include <cstdint>
#include <cstddef>
#if defined(__APPLE__)
#include "../metal/metal_backend.h"
#else
#include <cuda_runtime.h>
#endif

// ============================================================================
// Isolated Parameterized CUDA Kernels for the Qwen4 Model Family (`qf4_*`)
// ============================================================================
// Cleanly separated from `qwen4_kernels.cuh` (`QWEN4_EXP` / Qwen 3.8 Flash-Next)
// with zero symbol collisions and full parameter support via `Qf4Dims`.
// ============================================================================

namespace moecher {
namespace qwen4 {

struct Qf4Dims {
    int hidden_size       = 2048;
    int hc_count          = 4;
    int hc_lowrank        = 256;

    int gdn_k_heads       = 16;
    int gdn_v_heads       = 32;
    int gdn_head_dim      = 128;
    bool gdn_sigmoid_gate = true;

    int qsa_q_heads       = 16;
    int qsa_kv_heads      = 2;
    int qsa_head_dim      = 256;
    int rope_dim          = 64;
    float rope_theta      = 10000000.0f;
    int mrope_sec_t       = 11;
    int mrope_sec_h       = 11;
    int mrope_sec_w       = 10;

    int idx_q_heads       = 4;
    int idx_head_dim      = 128;
    int idx_block_size    = 4;
    int idx_topk          = 2048;

    int n_experts         = 256;
    int top_k             = 8;
    int moe_inter         = 512;
    int shared_inter      = 512;
    bool norm_topk_prob   = true;

    int ple_embed_dim     = 2048;

    int hc_total() const   { return hc_count * hidden_size; }
    int gdn_qk_dim() const { return gdn_k_heads * gdn_head_dim; }
    int gdn_v_dim() const  { return gdn_v_heads * gdn_head_dim; }
    int gdn_qkv_dim() const { return 2 * gdn_qk_dim() + gdn_v_dim(); }
    int qsa_q_dim() const  { return qsa_q_heads * qsa_head_dim; }
    int qsa_kv_dim() const { return qsa_kv_heads * qsa_head_dim; }
};

struct Qf4ActiveExpertPtrs {
    const void* gate[16];
    const void* up[16];
    const void* down[16];
    int32_t     slot[16];
};

struct Qf4PrefillTask {
    int32_t blob_idx;
    int32_t tok_idx;
    float   weight;
};

static constexpr int QF4_MOE_TILE_M = 16;

struct Qf4MoETileTask {
    int32_t blob_idx;
    int32_t n_toks;
    int32_t tok_idx[QF4_MOE_TILE_M];
    float   tok_w[QF4_MOE_TILE_M];
};

#if defined(__APPLE__)

// Clean compilation stubs for macOS Metal targets (RULES.md Rule #7)
inline size_t qf4_ggml_row_bytes(int32_t, int64_t) { return 0; }
inline const char* qf4_ggml_type_name(int32_t) { return "stub"; }
inline size_t qf4_q8_1_bytes(int64_t) { return 0; }
inline void qf4_bind_workspace_cuda(int, void*, void*, size_t) {}
inline void qf4_dequant_to_bf16_cuda(int32_t, const void*, uint16_t*, int, int, cudaStream_t = 0) {}
inline void qf4_quantize_q8_1_cuda(const float*, void*, int, cudaStream_t = 0) {}
inline void qf4_project_cuda(int32_t, const void*, const float*, const void*, float*, int, int, cudaStream_t = 0) {}
inline void qf4_project_batchM_cuda(int32_t, const void*, const float*, const void*, float*, int, int, int, cudaStream_t = 0) {}
inline void qf4_embed_to_hc_batchM_cuda(int32_t, const void*, size_t, const int32_t*, const uint16_t*, int, int, float*, int, int, int, cudaStream_t = 0) {}
inline void qf4_hc_read_batchM_cuda(const Qf4Dims&, const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*, float*, void*, float*, float*, int, float, cudaStream_t = 0) {}
inline void qf4_hc_write_batchM_cuda(const Qf4Dims&, float*, const float*, const float*, int, cudaStream_t = 0, const float* = nullptr) {}
inline void qf4_ple_dequant_batchM_cuda(int32_t, const void*, size_t, int, int, float*, void*, int, cudaStream_t = 0) {}
inline void qf4_ple_forward_batchM_cuda(const Qf4Dims&, float*, const float*, const float*, const float*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const float*, const void*, float*, float*, int, float, cudaStream_t = 0, float* = nullptr) {}
inline void qf4_gdn_forward_batchM_cuda(const Qf4Dims&, const float*, const void*, const void*, int32_t, const void*, int32_t, const uint16_t*, const uint16_t*, const float*, const float*, const float*, const float*, const void*, int32_t, float*, float*, float*, float*, void*, int, float, cudaStream_t = 0, float* = nullptr, float* = nullptr) {}
inline void qf4_qsa_forward_batchM_cuda(const Qf4Dims&, const float*, const void*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const float*, const float*, const void*, int32_t, const uint16_t*, const uint16_t*, const float*, const float*, uint16_t*, uint16_t*, float*, float*, int, const int32_t*, int, int, float*, float*, int32_t*, void*, float, cudaStream_t = 0, float* = nullptr) {}
inline void qf4_router_topk_batchM_cuda(const Qf4Dims&, const void*, int32_t, const void*, int32_t, const float*, float*, int32_t*, float*, float*, int, cudaStream_t = 0, uint32_t* = nullptr) {}
inline void qf4_moe_shexp_and_l1_decode_cuda(const Qf4Dims&, const float*, const void*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const uint8_t*, const uint8_t* const*, size_t, size_t, size_t, int32_t, int32_t, int32_t, const int32_t*, float*, void*, cudaStream_t = 0, bool = false) {}
inline void qf4_moe_misses_decode_cuda(const Qf4Dims&, const float*, const void*, const Qf4ActiveExpertPtrs*, int, int32_t, int32_t, int32_t, float*, void*, cudaStream_t = 0, bool = false) {}
inline void qf4_moe_accum_hc_write_decode_cuda(const Qf4Dims&, float*, const float*, const float*, const float*, const float*, const float*, cudaStream_t = 0) {}
inline void qf4_moe_prefill_batchM_cuda(const Qf4Dims&, const float*, const void*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const float*, const uint8_t* const*, const Qf4PrefillTask*, int, size_t, size_t, int32_t, int32_t, int32_t, int, float*, float*, void*, cudaStream_t = 0) {}
inline void qf4_moe_shexp_prefill_batchM_cuda(const Qf4Dims&, const float*, const void*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const float*, int, float*, float*, void*, cudaStream_t = 0) {}
inline void qf4_moe_grouped_tiles_cuda(const Qf4Dims&, const float*, const void*, const uint8_t*, size_t, const uint8_t* const*, const Qf4MoETileTask*, int, size_t, size_t, int32_t, int32_t, int32_t, float*, void*, cudaStream_t = 0, const int32_t* = nullptr, bool = false) {}
inline void qf4_moe_all_vram_smallM_cuda(const Qf4Dims&, float*, const float*, const void*, const float*, const void*, int32_t, const void*, int32_t, const void*, int32_t, const float*, const uint8_t*, const uint8_t* const*, size_t, size_t, size_t, int32_t, int32_t, int32_t, const int32_t*, const float*, int, Qf4MoETileTask*, int32_t*, float*, float*, void*, cudaStream_t = 0) {}
inline void qf4_mtp_eh_proj_cuda(const Qf4Dims&, const float*, const float*, int32_t, const void*, int, const float*, const void*, int32_t, const void*, int32_t, float*, float*, void*, float, cudaStream_t = 0) {}
inline void qf4_apply_presence_penalty_cuda(float*, const int32_t*, int, float, cudaStream_t = 0) {}
inline void qf4_mask_logits_cuda(float*, int, int, int, int, int, int, cudaStream_t = 0) {}
inline void qf4_masked_argmax_batchM_cuda(const float*, int, int, int, int, int, int, int, float*, int32_t*, cudaStream_t = 0) {}
inline void qf4_accumulate_imatrix_cuda(const Qf4Dims&, const float*, const float*, const int32_t*, float*, float*, uint32_t*, cudaStream_t = 0) {}

#else

size_t qf4_ggml_row_bytes(int32_t ggml_type, int64_t n_cols);
const char* qf4_ggml_type_name(int32_t ggml_type);
size_t qf4_q8_1_bytes(int64_t n_cols);

void qf4_bind_workspace_cuda(
    int dev,
    void* cublas_handle,
    void* d_bf16_workspace,
    size_t workspace_bytes);

void qf4_dequant_to_bf16_cuda(
    int32_t ggml_type,
    const void* W_raw,
    uint16_t* W_bf16_out,
    int n_rows,
    int n_cols,
    cudaStream_t stream = 0);

void qf4_quantize_q8_1_cuda(
    const float* x,
    void* vx_q8_1,
    int total_elems,
    cudaStream_t stream = 0);

void qf4_project_cuda(
    int32_t ggml_type,
    const void* W,
    const float* x_f32,
    const void* x_q8_1,
    float* y,
    int n_rows,
    int n_cols,
    cudaStream_t stream = 0);

void qf4_project_batchM_cuda(
    int32_t ggml_type,
    const void* W,
    const float* x_f32,
    const void* x_q8_1,
    float* y,
    int M,
    int n_rows,
    int n_cols,
    cudaStream_t stream = 0);

// Token embedding dequantization + optional visual token BF16 override + broadcast into R[M, hc_count, hidden_size]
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
    cudaStream_t stream = 0);

// 4-Stream Hyper-Connection Read (supports M=1 decode and M>1 prefill):
//   normed = rms_norm_per_stream(R, norm_w, eps)
//   h      = silu((down_bf16 @ normed) / hc_count)
//   mix_w  = sigmoid(up_bf16 @ h)
//   x_out  = mean_{s=0..hc_count-1}(mix_w[s] * normed[s])
//   if inject_bf16 != nullptr: gates_out[m, s] = 2 * sigmoid((inject_bf16 @ normed)[s] / hc_count)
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
    cudaStream_t stream = 0);

// 4-Stream Hyper-Connection Write: R[m, s, j] += gates[m, s] * (sub_out[m, j] + (d_cpu_moe_out ? d_cpu_moe_out[m, j] : 0))
void qf4_hc_write_batchM_cuda(
    const Qf4Dims& d,
    float* R,
    const float* sub_out,
    const float* gates,
    int M,
    cudaStream_t stream = 0,
    const float* d_cpu_moe_out = nullptr);

// Dequantize M * n_heads PLE N-gram rows (IQ4_NL, Q4_0, Q8_0, BF16, F16, F32) -> dst_f32[M, ple_embed_dim] + q8_1
void qf4_ple_dequant_batchM_cuda(
    int32_t ple_type,
    const void* d_staged_ple_rows,
    size_t head_row_bytes,
    int n_heads,
    int head_dim,
    float* dst_f32,
    void* dst_q8_1,
    int M,
    cudaStream_t stream = 0);

// Layer-1 PLE Gated Dilated Conv Block (updates R[M, hc_total] and conv_state[9, hc_total] in-place)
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
    cudaStream_t stream = 0,
    float* conv_after_m0_out = nullptr);

// Gated DeltaNet Linear Attention (supports M=1 decode and M>1 prefill; uses official consecutive V-head grouping qk_h = h / (n_v / n_k)!)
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
    cudaStream_t stream = 0,
    float* conv_after_m0_out = nullptr,
    float* ssm_after_m0_out = nullptr);

// Query-Sparse Full Attention + 3D Interleaved M-RoPE + 4x Compressed Sparse Indexer (supports M=1 decode and M>1 prefill)
//   d_mrope_pos: optional [M * 3] int32_t (pos_t, pos_h, pos_w) per token; if nullptr, uses 1D (pos_start + m).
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
    cudaStream_t stream = 0,
    float* idx_tail_after_m0_out = nullptr);

// MoE Top-K Router + Shared Expert Sigmoid Gate (supports M=1 and M>1; optional expert_counts tracking)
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
    cudaStream_t stream = 0,
    uint32_t* d_expert_counts_accum = nullptr);

// Single-Token Fused Shared Expert + L1-Resident Routed Experts (slots 0..top_k-1 = routed, slot top_k = shared)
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
    cudaStream_t stream = 0,
    bool force_f32_interm = false);

// Execute DMA-staged L1-missed routed experts into their respective slots in d_down_all
void qf4_moe_misses_decode_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const void* x_q8_1,
    const Qf4ActiveExpertPtrs* d_miss_ptrs,
    int n_gpu_misses,
    int32_t gate_exp_type, int32_t up_exp_type, int32_t down_exp_type,
    float* d_down_all,
    void* q8_interm_all,
    cudaStream_t stream = 0,
    bool force_f32_interm = false);

// Weighted MoE Accumulation (top_k routed + sigmoid shared + optional CPU AVX2 expert sum) + 4-Stream HC Write
void qf4_moe_accum_hc_write_decode_cuda(
    const Qf4Dims& d,
    float* R,
    const float* d_down_all,
    const float* d_top_w,
    const float* d_shexp_gate,
    const float* d_hc_gates,
    const float* d_cpu_moe_out,
    cudaStream_t stream = 0);

// Grouped Batched Prefill MoE (Shared Expert across M tokens + deduplicated expert blobs across n_tasks)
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
    cudaStream_t stream = 0);

// Batched Shared Expert across M tokens (initializes sub_out[M, hidden_size])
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
    cudaStream_t stream = 0);

// Grouped Tile-M (up to 16 tokens/tile) Routed Expert Execution (atomicAdds weighted outputs into sub_out[M, hidden_size])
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
    cudaStream_t stream = 0,
    const int32_t* d_n_tiles_opt = nullptr,
    bool small_tile_m = false);

// Zero-Sync GPU-Only Multi-Token MoE (`M = 2..8`) when 100% of experts are GPU-accessible (`base_vram_exp` or `d_vram_exp_table`)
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
    cudaStream_t stream = 0);

// Native NextN MTP Per-Stream Input Fusion:
//   e_norm    = rmsnorm(embed(tok_{t+1}), pre_fc_norm_emb)
//   h_norm[s] = rmsnorm(R_trunk[s], pre_fc_norm_hid[s])    for s = 0..hc_count-1
//   R_mtp[s]  = fc_emb @ e_norm + fc_hid @ h_norm[s]       for s = 0..hc_count-1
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
    cudaStream_t stream = 0);

// Additive OpenAI Presence Penalty (subtracts flat presence_penalty once per unique post-</think> token)
void qf4_apply_presence_penalty_cuda(
    float* logits,
    const int32_t* d_unique_tokens,
    int n_unique,
    float presence_penalty,
    cudaStream_t stream = 0);

// Zero-sync device-only logit masking (replaces unpinned host cudaMemcpyAsync stalls on Windows WDDM)
void qf4_mask_logits_cuda(
    float* logits,
    int vocab_size,
    int id0,
    int id1,
    int id2,
    int id3,
    int id4,
    cudaStream_t stream = 0);

// Fused 2-stage Masked Greedy Argmax across M rows ([M, vocab_size]) using pre-allocated d_scratch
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
    cudaStream_t stream = 0);

// Importance Matrix Activation Collector for routed experts (--imatrix-dataset)
void qf4_accumulate_imatrix_cuda(
    const Qf4Dims& d,
    const float* x_f32,
    const float* swiglu_interm_f32,
    const int32_t* d_top_idx,
    float* d_gate_accum,
    float* d_down_accum,
    uint32_t* d_expert_counts,
    cudaStream_t stream = 0);

#endif // __APPLE__

} // namespace qwen4
} // namespace moecher
