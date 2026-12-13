// metal_qf4.inl — Native Apple Silicon Metal dispatchers for Qwen4 (`moecher::qwen4::qf4_*`)
// Included directly by `src/metal/metal_backend.mm`.

#include "../cuda/qwen4_family_kernels.cuh"

namespace moecher {
namespace qwen4 {

namespace {

enum Qf4HostGgmlType : int32_t {
    QF4_H_TYPE_F32     = 0,
    QF4_H_TYPE_F16     = 1,
    QF4_H_TYPE_Q4_0    = 2,
    QF4_H_TYPE_Q4_1    = 3,
    QF4_H_TYPE_Q5_0    = 6,
    QF4_H_TYPE_Q5_1    = 7,
    QF4_H_TYPE_Q8_0    = 8,
    QF4_H_TYPE_Q2_K    = 10,
    QF4_H_TYPE_Q3_K    = 11,
    QF4_H_TYPE_Q4_K    = 12,
    QF4_H_TYPE_Q5_K    = 13,
    QF4_H_TYPE_Q6_K    = 14,
    QF4_H_TYPE_IQ2_XXS = 16,
    QF4_H_TYPE_IQ2_XS  = 17,
    QF4_H_TYPE_IQ3_XXS = 18,
    QF4_H_TYPE_IQ1_S   = 19,
    QF4_H_TYPE_IQ4_NL  = 20,
    QF4_H_TYPE_IQ3_S   = 21,
    QF4_H_TYPE_IQ2_S   = 22,
    QF4_H_TYPE_IQ4_XS  = 23,
    QF4_H_TYPE_IQ1_M   = 29,
    QF4_H_TYPE_BF16    = 30,
    QF4_H_TYPE_Q1_0    = 40,
    QF4_H_TYPE_Q2_0    = 42,
};

static inline MetalStreamObj* qf4_get_stream(cudaStream_t stream) {
    return stream ? (MetalStreamObj*)stream : MetalContext::instance().default_stream;
}

static inline void qf4_bind_buf(MetalContext& ctx, id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger idx) {
    if (!ptr) {
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
        return;
    }
    size_t off = 0;
    id<MTLBuffer> b = ctx.get_buffer(ptr, off);
    if (b) {
        [enc setBuffer:b offset:off atIndex:idx];
    } else {
        std::cerr << "[Metal/QF4] Unregistered buffer pointer " << ptr << " at index " << idx << "\n";
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
    }
}

// Fast CPU pointer -> Metal GPU virtual address table translator with MRU span caching & resource residency registration
struct Qf4ResolvedPtrTable {
    std::vector<uint64_t> gpu_addrs;
    std::vector<id<MTLBuffer>> unique_bufs;

    void resolve(MetalContext& ctx, MetalStreamObj* s, const uint8_t* const* cpu_ptrs, int count) {
        gpu_addrs.assign((size_t)std::max(count, 1), 0ULL);
        unique_bufs.clear();
        if (!cpu_ptrs || count <= 0) return;

        if (ctx.consume_pending_gpu_write(cpu_ptrs) && s) {
            s->commit_and_wait();
        }

        uintptr_t mru_base = 0;
        size_t    mru_size = 0;
        uint64_t  mru_gpu  = 0;

        std::lock_guard<std::mutex> lock(ctx.buf_mutex);
        for (int i = 0; i < count; ++i) {
            const void* p = cpu_ptrs[i];
            if (!p) continue;
            uintptr_t addr = (uintptr_t)p;
            if (mru_size > 0 && addr >= mru_base && addr < mru_base + mru_size) {
                gpu_addrs[i] = mru_gpu + (uint64_t)(addr - mru_base);
                continue;
            }
            if (ctx.buffers.empty()) continue;
            auto it = ctx.buffers.upper_bound(addr);
            if (it != ctx.buffers.begin()) {
                --it;
                uintptr_t base = it->first;
                size_t sz = it->second.size;
                if (addr >= base && addr < base + sz) {
                    id<MTLBuffer> b = it->second.buffer;
                    mru_base = base;
                    mru_size = sz;
                    mru_gpu  = [b gpuAddress];
                    gpu_addrs[i] = mru_gpu + (uint64_t)(addr - base);
                    bool seen = false;
                    for (id<MTLBuffer> ub : unique_bufs) {
                        if (ub == b) { seen = true; break; }
                    }
                    if (!seen) unique_bufs.push_back(b);
                }
            }
        }
    }

    void bind(MetalContext& ctx, MetalStreamObj* s, id<MTLComputeCommandEncoder> enc, NSUInteger idx) const {
        if (!unique_bufs.empty()) {
            [enc useResources:unique_bufs.data() count:unique_bufs.size() usage:MTLResourceUsageRead];
        }
        const size_t bytes = gpu_addrs.size() * sizeof(uint64_t);
        if (bytes <= 4096) {
            [enc setBytes:gpu_addrs.data() length:bytes atIndex:idx];
        } else {
            id<MTLBuffer> tb = [ctx.device newBufferWithBytes:gpu_addrs.data() length:bytes options:MTLResourceStorageModeShared];
            [enc setBuffer:tb offset:0 atIndex:idx];
            (void)s;
        }
    }
};

// Mirror structs for Metal constant parameters
struct Qf4DequantBf16ParamsH { int32_t ggml_type; uint64_t row_bytes; int32_t n_rows; int32_t n_cols; };
struct Qf4GemvParamsH        { int32_t ggml_type; uint64_t row_bytes; int32_t M; int32_t n_rows; int32_t n_cols; uint32_t has_q8; };
struct Qf4EmbedParamsH       { int32_t embd_type; uint64_t row_bytes; int32_t vis_rel_start; int32_t vis_count; int32_t M; int32_t hidden_size; int32_t hc_count; uint32_t has_row_indices; uint32_t has_visual; };
struct Qf4HcNormParamsH      { int32_t hidden_size; int32_t hc_count; float eps; };
struct Qf4ActDivParamsH      { int32_t n; float inv_hc; };
struct Qf4HcUpParamsH        { int32_t hidden_size; int32_t hc_count; uint32_t has_q8_out; };
struct Qf4HcWriteParamsH     { int32_t hidden_size; int32_t hc_count; int32_t M; uint32_t has_cpu_moe; };
struct Qf4PleDequantParamsH  { int32_t ple_type; uint64_t head_row_bytes; int32_t n_heads; int32_t head_dim; int32_t M; uint32_t has_q8; };
struct Qf4PleConvParamsH     { int32_t conv_type; int32_t hc_total; int32_t M; uint32_t has_hist_m0; };
struct Qf4GdnConvParamsH     { int32_t n_k_heads; int32_t head_dim; int32_t qkv_dim; int32_t M; float eps; uint32_t has_conv_m0; };
struct Qf4GdnGateParamsH     { int32_t n_v_heads; int32_t M; };
struct Qf4GdnRecParamsH      { int32_t n_k_heads; int32_t n_v_heads; int32_t head_dim; int32_t qkv_dim; int32_t qk_dim; int32_t v_dim; int32_t M; float eps; uint32_t sigmoid_gate; uint32_t has_q8; uint32_t has_ssm_m0; };
struct Qf4QsaPrepParamsH     { int32_t pos_start; int32_t M; int32_t n_q_heads; int32_t n_kv_heads; int32_t head_dim; int32_t rope_dim; float rope_theta; int32_t sec_h; int32_t sec_w; int32_t idx_q_heads; int32_t idx_head_dim; int32_t idx_block_size; float eps; uint32_t has_mrope_pos; uint32_t has_idx_q; uint32_t has_tail_m0; };
struct Qf4IdxScoreParamsH    { int32_t full_blocks; int32_t idx_q_heads; int32_t idx_head_dim; int32_t n_kv; int32_t idx_block_size; int32_t idx_topk; };
struct Qf4QsaAttnParamsH     { int32_t max_sel_stride; int32_t pos_start; int32_t n_q_heads; int32_t n_kv_heads; int32_t head_dim; uint32_t has_sparse; uint32_t has_q8; };
struct Qf4RouterParamsH      { int32_t n_experts; int32_t top_k; uint32_t norm_topk_prob; uint32_t has_shexp; uint32_t has_counts; };
struct Qf4MoeDecodeParamsH {
    int32_t  gate_shexp_type; uint64_t gs_rb;
    int32_t  up_shexp_type;   uint64_t us_rb;
    int32_t  down_shexp_type; uint64_t ds_rb;
    uint64_t gate_exp_bytes;  uint64_t up_exp_bytes; uint64_t down_off_bytes; uint64_t expert_blob_bytes;
    int32_t  gate_exp_type;   uint64_t ge_rb;
    int32_t  up_exp_type;     uint64_t ue_rb;
    int32_t  down_exp_type;   uint64_t de_rb;
    int32_t  hidden_size;     int32_t  moe_inter;    int32_t  shared_inter;   int32_t  top_k;
    int32_t  interm_blocks_stride;
    uint32_t has_x_q8; uint32_t has_base_vram; uint32_t has_exp_table; uint32_t has_f32_interm;
};
struct Qf4GpuMissPtrsH {
    uint64_t gate[16];
    uint64_t up[16];
    uint64_t down[16];
    int32_t  slot[16];
};
struct Qf4MoeAccumParamsH    { int32_t hidden_size; int32_t hc_count; int32_t top_k; uint32_t has_cpu_moe; };
struct Qf4ShexpSwigluParamsH { int32_t shared_inter; int32_t M; uint32_t has_shexp_gate; };
struct Qf4ScaleRowsParamsH   { int32_t hidden_size; int32_t M; };
struct Qf4MoeTileParamsH {
    int32_t  hidden_blocks; int32_t  interm_blocks;
    uint64_t expert_blob_bytes; uint64_t gate_exp_bytes; uint64_t down_offset_bytes;
    int32_t  gate_type; uint64_t ge_rb;
    int32_t  up_type;   uint64_t ue_rb;
    int32_t  down_type; uint64_t de_rb;
    int32_t  hidden_size; int32_t moe_inter;
    uint32_t has_x_f32; uint32_t has_x_q8; uint32_t has_base_vram; uint32_t has_exp_blobs; uint32_t has_n_tiles_opt; uint32_t has_f32_interm;
};
struct Qf4BuildTilesParamsH  { int32_t M; int32_t top_k; int32_t n_experts; };
struct Qf4MtpEnormParamsH    { int32_t embd_type; uint64_t row_bytes; int32_t hidden_size; float eps; };
struct Qf4MaskArgmaxParamsH  { int32_t vocab_size; int32_t id0; int32_t id1; int32_t id2; int32_t id3; int32_t id4; int32_t n_blocks_per_row; };
struct Qf4PenaltyParamsH     { int32_t n_unique; float presence_penalty; };
struct Qf4ImatrixParamsH     { int32_t interm_stride; int32_t hidden_size; int32_t moe_inter; int32_t top_k; uint32_t has_swiglu; uint32_t has_gate_accum; uint32_t has_down_accum; uint32_t has_counts; };

static void*  g_qf4_bf16_ws       = nullptr;
static size_t g_qf4_bf16_ws_bytes = 0;

static void qf4_metal_bf16_gemm(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    if (M <= 0 || n_rows <= 0 || n_cols <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    // Hardware Apple M6 MetalPerformancePrimitives (matmul2d) path for batched prefill!
    if (M >= 8 && n_rows >= 32) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_bf16_mpp_f32_kernel");
        if (pso) {
            Qf4GemvParamsH p{QF4_H_TYPE_BF16, (uint64_t)n_cols * 2, M, n_rows, n_cols, 0};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            qf4_bind_buf(ctx, enc, W_bf16, 0);
            qf4_bind_buf(ctx, enc, x_f32, 1);
            qf4_bind_buf(ctx, enc, y_f32, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (n_rows + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
            return;
        }
    }

    // High-occupancy dynamic-SRAM bfloat4-vectorized multiM8 path (single weight read for M = 1..8!)
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_bf16_multiM8_vec_kernel");
    if (pso) {
        const int rows_per_warp = (n_rows >= 16) ? 2 : 1;
        const int rows_per_cta  = 4 * rows_per_warp;
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = std::min(M - m0, 8);
            size_t smem_bytes = (size_t)mc * 512 * sizeof(float);
            Qf4GemvParamsH p{QF4_H_TYPE_BF16, (uint64_t)n_cols * 2, mc, n_rows, n_cols, 0};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            qf4_bind_buf(ctx, enc, W_bf16, 0);
            qf4_bind_buf(ctx, enc, x_f32 + (size_t)m0 * n_cols, 1);
            qf4_bind_buf(ctx, enc, y_f32 + (size_t)m0 * n_rows, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setThreadgroupMemoryLength:smem_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((n_rows + rows_per_cta - 1) / rows_per_cta, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            s->end_encoder_and_maybe_commit();
        }
        return;
    }

    id<MTLComputePipelineState> pso_fb = ctx.get_pipeline("qf4_fp_gemv_batchM_kernel");
    if (!pso_fb) return;
    Qf4GemvParamsH p{QF4_H_TYPE_BF16, (uint64_t)n_cols * 2, M, n_rows, n_cols, 0};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso_fb];
    qf4_bind_buf(ctx, enc, W_bf16, 0);
    qf4_bind_buf(ctx, enc, x_f32, 1);
    qf4_bind_buf(ctx, enc, y_f32, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    s->end_encoder_and_maybe_commit();
}

} // anonymous namespace

size_t qf4_ggml_row_bytes(int32_t ggml_type, int64_t n_cols) {
    switch (ggml_type) {
        case QF4_H_TYPE_F32:     return (size_t)n_cols * 4;
        case QF4_H_TYPE_F16:     return (size_t)n_cols * 2;
        case QF4_H_TYPE_BF16:    return (size_t)n_cols * 2;
        case QF4_H_TYPE_Q4_0:    return (size_t)(n_cols / 32) * 18;
        case QF4_H_TYPE_Q4_1:    return (size_t)(n_cols / 32) * 20;
        case QF4_H_TYPE_Q5_0:    return (size_t)(n_cols / 32) * 22;
        case QF4_H_TYPE_Q5_1:    return (size_t)(n_cols / 32) * 24;
        case QF4_H_TYPE_Q8_0:    return (size_t)(n_cols / 32) * 34;
        case QF4_H_TYPE_Q2_K:    return (size_t)(n_cols / 256) * 84;
        case QF4_H_TYPE_Q3_K:    return (size_t)(n_cols / 256) * 110;
        case QF4_H_TYPE_Q4_K:    return (size_t)(n_cols / 256) * 144;
        case QF4_H_TYPE_Q5_K:    return (size_t)(n_cols / 256) * 176;
        case QF4_H_TYPE_Q6_K:    return (size_t)(n_cols / 256) * 210;
        case QF4_H_TYPE_IQ2_XXS: return (size_t)(n_cols / 256) * 66;
        case QF4_H_TYPE_IQ2_XS:  return (size_t)(n_cols / 256) * 74;
        case QF4_H_TYPE_IQ3_XXS: return (size_t)(n_cols / 256) * 98;
        case QF4_H_TYPE_IQ1_S:   return (size_t)(n_cols / 256) * 50;
        case QF4_H_TYPE_IQ4_NL:  return (size_t)(n_cols / 32) * 18;
        case QF4_H_TYPE_IQ3_S:   return (size_t)(n_cols / 256) * 110;
        case QF4_H_TYPE_IQ2_S:   return (size_t)(n_cols / 256) * 82;
        case QF4_H_TYPE_IQ4_XS:  return (size_t)(n_cols / 256) * 136;
        case QF4_H_TYPE_IQ1_M:   return (size_t)(n_cols / 256) * 56;
        case QF4_H_TYPE_Q1_0:    return (size_t)(n_cols / 128) * 18;
        case QF4_H_TYPE_Q2_0:    return (size_t)(n_cols / 64) * 18;
        default:                 return 0;
    }
}

const char* qf4_ggml_type_name(int32_t ggml_type) {
    switch (ggml_type) {
        case QF4_H_TYPE_F32:     return "f32";
        case QF4_H_TYPE_F16:     return "f16";
        case QF4_H_TYPE_BF16:    return "bf16";
        case QF4_H_TYPE_Q4_0:    return "q4_0";
        case QF4_H_TYPE_Q8_0:    return "q8_0";
        case QF4_H_TYPE_Q2_K:    return "q2_k";
        case QF4_H_TYPE_Q3_K:    return "q3_k";
        case QF4_H_TYPE_Q4_K:    return "q4_k";
        case QF4_H_TYPE_Q5_K:    return "q5_k";
        case QF4_H_TYPE_Q6_K:    return "q6_k";
        case QF4_H_TYPE_IQ2_XXS: return "iq2_xxs";
        case QF4_H_TYPE_IQ2_XS:  return "iq2_xs";
        case QF4_H_TYPE_IQ2_S:   return "iq2_s";
        case QF4_H_TYPE_IQ3_XXS: return "iq3_xxs";
        case QF4_H_TYPE_IQ3_S:   return "iq3_s";
        case QF4_H_TYPE_IQ4_NL:  return "iq4_nl";
        case QF4_H_TYPE_IQ4_XS:  return "iq4_xs";
        case QF4_H_TYPE_IQ1_M:   return "iq1_m";
        case QF4_H_TYPE_Q2_0:    return "q2_0";
        default:                 return "unknown";
    }
}

size_t qf4_q8_1_bytes(int64_t n_cols) {
    return (size_t)((n_cols + 31) / 32) * 36;
}

void qf4_bind_workspace_cuda(int dev, void* cublas_handle, void* d_bf16_workspace, size_t workspace_bytes) {
    (void)dev; (void)cublas_handle;
    g_qf4_bf16_ws       = d_bf16_workspace;
    g_qf4_bf16_ws_bytes = workspace_bytes;
}

void qf4_dequant_to_bf16_cuda(
    int32_t ggml_type,
    const void* W_raw,
    uint16_t* W_bf16_out,
    int n_rows,
    int n_cols,
    cudaStream_t stream)
{
    if (n_rows <= 0 || n_cols <= 0) return;
    if (ggml_type == QF4_H_TYPE_BF16) {
        metal_memcpy_async(W_bf16_out, W_raw, (size_t)n_rows * n_cols * sizeof(uint16_t), cudaMemcpyDefault, stream);
        return;
    }
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_dequant_to_bf16_kernel");
    if (!pso) return;

    const size_t rb = qf4_ggml_row_bytes(ggml_type, n_cols);
    const size_t total = (size_t)n_rows * n_cols;
    Qf4DequantBf16ParamsH p{ggml_type, (uint64_t)rb, n_rows, n_cols};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, W_raw, 0);
    qf4_bind_buf(ctx, enc, W_bf16_out, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qf4_quantize_q8_1_cuda(const float* x, void* vx_q8_1, int total_elems, cudaStream_t stream) {
    const int n_blocks = total_elems / 32;
    if (n_blocks <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_quantize_q8_1_kernel");
    if (!pso) return;

    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, x, 0);
    qf4_bind_buf(ctx, enc, vx_q8_1, 1);
    [enc setBytes:&n_blocks length:sizeof(int) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_blocks + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    s->end_encoder_and_maybe_commit();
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
    if (ggml_type == QF4_H_TYPE_BF16) {
        qf4_metal_bf16_gemm((const uint16_t*)W, x_f32, y, M, n_rows, n_cols, stream);
        return;
    }

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    if (ggml_type == QF4_H_TYPE_F16 || ggml_type == QF4_H_TYPE_F32) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_fp_gemv_batchM_kernel");
        if (!pso) return;
        Qf4GemvParamsH p{ggml_type, (uint64_t)qf4_ggml_row_bytes(ggml_type, n_cols), M, n_rows, n_cols, 0};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, W, 0);
        qf4_bind_buf(ctx, enc, x_f32, 1);
        qf4_bind_buf(ctx, enc, y, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
        return;
    }

    const size_t rb = qf4_ggml_row_bytes(ggml_type, n_cols);
    const int n_blocks = n_cols >> 5;

    // 1. Hardware Apple M6 MetalPerformancePrimitives (matmul2d) Tiled Prefill Path (M >= 8)
    if (M >= 8 && x_f32 != nullptr && n_rows >= 32 && (n_cols & 31) == 0) {
        const char* mpp_name = nullptr;
        if (ggml_type == QF4_H_TYPE_Q8_0) {
            mpp_name = "qf4_q8_0_mpp_f32_kernel";
        } else if (ggml_type == QF4_H_TYPE_IQ3_XXS && (n_cols & 255) == 0) {
            mpp_name = "qf4_iq3_xxs_mpp_f32_kernel";
        }
        if (mpp_name != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline(mpp_name);
            if (pso) {
                Qf4GemvParamsH p{ggml_type, (uint64_t)rb, M, n_rows, n_cols, 0};
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso];
                qf4_bind_buf(ctx, enc, W, 0);
                qf4_bind_buf(ctx, enc, x_f32, 1);
                qf4_bind_buf(ctx, enc, y, 2);
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setThreadgroupMemoryLength:4096 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (n_rows + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                s->end_encoder_and_maybe_commit();
                return;
            }
        }
        if (g_qf4_bf16_ws != nullptr && (size_t)n_rows * (size_t)n_cols * sizeof(uint16_t) <= g_qf4_bf16_ws_bytes) {
            qf4_dequant_to_bf16_cuda(ggml_type, W, (uint16_t*)g_qf4_bf16_ws, n_rows, n_cols, stream);
            qf4_metal_bf16_gemm((const uint16_t*)g_qf4_bf16_ws, x_f32, y, M, n_rows, n_cols, stream);
            return;
        }
    }

    // 2. Specialized High-Occupancy Dynamic-SRAM Multi-Row & Unpack-Once Multi-M8 Kernels
    if (x_q8_1 != nullptr && (n_cols & 31) == 0) {
        if (ggml_type == QF4_H_TYPE_Q8_0) {
            int lanes = (n_cols <= 512) ? 8 : ((n_cols <= 2048) ? 16 : 32);
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(M - m0, 8);
                const char* kname = nullptr;
                int rows_per_cta = 16;
                if (mc <= 2) {
                    kname = (lanes == 8) ? "qf4_q8_0_4row_m12_l8_kernel"
                          : ((lanes == 16) ? "qf4_q8_0_4row_m12_l16_kernel" : "qf4_q8_0_4row_m12_l32_kernel");
                    rows_per_cta = (128 / lanes) * 4;
                } else {
                    kname = (lanes == 8) ? "qf4_q8_0_2row_m8_l8_kernel"
                          : ((lanes == 16) ? "qf4_q8_0_2row_m8_l16_kernel" : "qf4_q8_0_2row_m8_l32_kernel");
                    rows_per_cta = (128 / lanes) * 2;
                }
                id<MTLComputePipelineState> pso = ctx.get_pipeline(kname);
                if (!pso) break;
                const uint8_t* xm = (const uint8_t*)x_q8_1 + (size_t)m0 * n_blocks * 36;
                float* ym = y + (size_t)m0 * n_rows;
                size_t smem_bytes = (size_t)mc * 64 * 36; // B_TILE = 64 blocks (2,304 B at M=1 -> 8 TGs/core!)
                Qf4GemvParamsH p{ggml_type, (uint64_t)rb, mc, n_rows, n_cols, 1};
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso];
                qf4_bind_buf(ctx, enc, W, 0);
                qf4_bind_buf(ctx, enc, xm, 1);
                qf4_bind_buf(ctx, enc, ym, 2);
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setThreadgroupMemoryLength:smem_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((n_rows + rows_per_cta - 1) / rows_per_cta, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                s->end_encoder_and_maybe_commit();
                if (m0 + 8 >= M) return;
            }
        }

        const char* spec_m8 = nullptr;
        int spec_lanes = (n_cols <= 512) ? 8 : ((n_cols <= 2048) ? 16 : 32);
        if (ggml_type == QF4_H_TYPE_IQ3_XXS && (n_cols & 255) == 0) {
            spec_m8 = (spec_lanes == 8) ? "qf4_iq3_xxs_m8_l8_kernel"
                    : ((spec_lanes == 16) ? "qf4_iq3_xxs_m8_l16_kernel" : "qf4_iq3_xxs_m8_l32_kernel");
        } else if (ggml_type == QF4_H_TYPE_IQ2_XS && (n_cols & 255) == 0) {
            spec_m8 = (spec_lanes == 8) ? "qf4_iq2_xs_m8_l8_kernel"
                    : ((spec_lanes == 16) ? "qf4_iq2_xs_m8_l16_kernel" : "qf4_iq2_xs_m8_l32_kernel");
        } else if (ggml_type == QF4_H_TYPE_IQ4_NL) {
            spec_m8 = (spec_lanes == 8) ? "qf4_iq4_nl_m8_l8_kernel"
                    : ((spec_lanes == 16) ? "qf4_iq4_nl_m8_l16_kernel" : "qf4_iq4_nl_m8_l32_kernel");
        } else if (ggml_type == QF4_H_TYPE_Q4_K && (n_cols & 255) == 0) {
            spec_lanes = (n_cols <= 2048) ? 16 : 32;
            spec_m8 = (spec_lanes == 16) ? "qf4_q4_k_m8_l16_kernel" : "qf4_q4_k_m8_l32_kernel";
        }
        if (spec_m8 != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline(spec_m8);
            if (pso) {
                const int rows_per_cta = (128 / spec_lanes) * 2;
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = std::min(M - m0, 8);
                    const uint8_t* xm = (const uint8_t*)x_q8_1 + (size_t)m0 * n_blocks * 36;
                    float* ym = y + (size_t)m0 * n_rows;
                    size_t smem_bytes = (size_t)mc * 64 * 36;
                    Qf4GemvParamsH p{ggml_type, (uint64_t)rb, mc, n_rows, n_cols, 1};
                    id<MTLComputeCommandEncoder> enc = s->get_encoder();
                    [enc setComputePipelineState:pso];
                    qf4_bind_buf(ctx, enc, W, 0);
                    qf4_bind_buf(ctx, enc, xm, 1);
                    qf4_bind_buf(ctx, enc, ym, 2);
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setThreadgroupMemoryLength:smem_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((n_rows + rows_per_cta - 1) / rows_per_cta, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    s->end_encoder_and_maybe_commit();
                }
                return;
            }
        }
    }

    if (n_blocks <= 128 && x_q8_1 != nullptr) {
        const char* kname = nullptr;
        int rows_per_cta = 8;
        if (n_cols <= 512)       { kname = "qf4_mmvq_multiM4_smem_l8_kernel";  rows_per_cta = 32; }
        else if (n_cols <= 2048) { kname = "qf4_mmvq_multiM4_smem_l16_kernel"; rows_per_cta = 16; }
        else                     { kname = "qf4_mmvq_multiM4_smem_l32_kernel"; rows_per_cta = 8; }
        id<MTLComputePipelineState> pso = ctx.get_pipeline(kname);
        if (pso) {
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int mc = std::min(M - m0, 4);
                const uint8_t* xm = (const uint8_t*)x_q8_1 + (size_t)m0 * n_blocks * 36;
                float* ym = y + (size_t)m0 * n_rows;
                Qf4GemvParamsH p{ggml_type, (uint64_t)rb, mc, n_rows, n_cols, 1};
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso];
                qf4_bind_buf(ctx, enc, W, 0);
                qf4_bind_buf(ctx, enc, xm, 1);
                qf4_bind_buf(ctx, enc, ym, 2);
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_rows + rows_per_cta - 1) / rows_per_cta, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                s->end_encoder_and_maybe_commit();
            }
            return;
        }
    }

    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_mmvq_batchM_kernel");
    if (!pso) return;
    Qf4GemvParamsH p{ggml_type, (uint64_t)rb, M, n_rows, n_cols, x_q8_1 != nullptr ? 1u : 0u};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, W, 0);
    qf4_bind_buf(ctx, enc, x_f32, 1);
    qf4_bind_buf(ctx, enc, x_q8_1, 2);
    qf4_bind_buf(ctx, enc, y, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_embed_to_hc_batchM_kernel");
    if (!pso) return;

    Qf4EmbedParamsH p{
        embd_type, (uint64_t)row_bytes, vis_rel_start, vis_count,
        M, hidden_size, hc_count,
        d_row_indices != nullptr ? 1u : 0u,
        (d_visual_bf16 != nullptr && vis_count > 0) ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, d_staged_embd_rows, 0);
    qf4_bind_buf(ctx, enc, d_row_indices, 1);
    qf4_bind_buf(ctx, enc, d_visual_bf16, 2);
    qf4_bind_buf(ctx, enc, d_R, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int hc_tot = d.hc_total();
    float* normed = scratch;
    float* h      = normed + (size_t)M * hc_tot;
    float* up_raw = h      + (size_t)M * d.hc_lowrank;

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_stream_rmsnorm_kernel");
        if (!pso) return;
        Qf4HcNormParamsH p{d.hidden_size, d.hc_count, eps};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, R, 0);
        qf4_bind_buf(ctx, enc, norm_w_f32, 1);
        qf4_bind_buf(ctx, enc, normed, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d.hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qf4_metal_bf16_gemm(down_bf16, normed, h, M, d.hc_lowrank, hc_tot, stream);

    {
        const int n_h = M * d.hc_lowrank;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_silu_div_kernel");
        if (!pso) return;
        Qf4ActDivParamsH p{n_h, 1.0f / (float)d.hc_count};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, h, 0);
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n_h + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (inject_bf16 != nullptr && gates_out != nullptr) {
        qf4_metal_bf16_gemm(inject_bf16, normed, gates_out, M, d.hc_count, hc_tot, stream);
        const int n_g = M * d.hc_count;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_inject_act_kernel");
        if (!pso) return;
        Qf4ActDivParamsH p{n_g, 1.0f / (float)d.hc_count};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, gates_out, 0);
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n_g + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qf4_metal_bf16_gemm(up_bf16, h, up_raw, M, hc_tot, d.hc_lowrank, stream);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_up_gate_mean_q8_kernel");
        if (!pso) return;
        Qf4HcUpParamsH p{d.hidden_size, d.hc_count, x_q8_1_out != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, up_raw, 0);
        qf4_bind_buf(ctx, enc, normed, 1);
        qf4_bind_buf(ctx, enc, x_out, 2);
        qf4_bind_buf(ctx, enc, x_q8_1_out, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 127) / 128, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_write_batchM_kernel");
    if (!pso) return;

    Qf4HcWriteParamsH p{d.hidden_size, d.hc_count, M, d_cpu_moe_out != nullptr ? 1u : 0u};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, R, 0);
    qf4_bind_buf(ctx, enc, sub_out, 1);
    qf4_bind_buf(ctx, enc, d_cpu_moe_out, 2);
    qf4_bind_buf(ctx, enc, gates, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_ple_dequant_batchM_kernel");
    if (!pso) return;

    const int ple_dim = n_heads * head_dim;
    Qf4PleDequantParamsH p{ple_type, (uint64_t)head_row_bytes, n_heads, head_dim, M, dst_q8_1 != nullptr ? 1u : 0u};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, d_staged_ple_rows, 0);
    qf4_bind_buf(ctx, enc, dst_f32, 1);
    qf4_bind_buf(ctx, enc, dst_q8_1, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ple_dim / 32, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    float* conv_after_m0_out)
{
    if (M <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int hc_tot = d.hc_total();
    float* key_buf   = scratch;
    float* val_buf   = key_buf   + (size_t)M * hc_tot;
    float* gated_buf = val_buf   + (size_t)M * d.hidden_size;
    float* normd_buf = gated_buf + (size_t)M * hc_tot;

    qf4_project_batchM_cuda(ple_key_type, ple_key_w, emb_flat_f32, emb_flat_q8_1, key_buf, M, hc_tot, d.ple_embed_dim, stream);
    qf4_project_batchM_cuda(ple_val_type, ple_val_w, emb_flat_f32, emb_flat_q8_1, val_buf, M, d.hidden_size, d.ple_embed_dim, stream);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_ple_gate_kernel");
        if (!pso) return;
        Qf4HcNormParamsH p{d.hidden_size, d.hc_count, eps};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, R, 0);
        qf4_bind_buf(ctx, enc, key_buf, 1);
        qf4_bind_buf(ctx, enc, val_buf, 2);
        qf4_bind_buf(ctx, enc, ple_norm_k_f32, 3);
        qf4_bind_buf(ctx, enc, ple_norm_q_f32, 4);
        qf4_bind_buf(ctx, enc, ple_norm_c_f32, 5);
        qf4_bind_buf(ctx, enc, gated_buf, 6);
        qf4_bind_buf(ctx, enc, normd_buf, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(d.hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_ple_conv_update_kernel");
        if (!pso) return;
        Qf4PleConvParamsH p{ple_conv_type, hc_tot, M, conv_after_m0_out != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, R, 0);
        qf4_bind_buf(ctx, enc, gated_buf, 1);
        qf4_bind_buf(ctx, enc, normd_buf, 2);
        qf4_bind_buf(ctx, enc, ple_conv_w, 3);
        qf4_bind_buf(ctx, enc, conv_state, 4);
        qf4_bind_buf(ctx, enc, conv_after_m0_out, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((hc_tot + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    float* ssm_after_m0_out)
{
    if (M <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int qk_dim  = d.gdn_qk_dim();
    const int v_dim   = d.gdn_v_dim();
    const int qkv_dim = d.gdn_qkv_dim();

    float* qkv_raw  = scratch;
    float* qkv_conv = qkv_raw  + (size_t)M * qkv_dim;
    float* z_buf    = qkv_conv + (size_t)M * qkv_dim;
    float* gated    = z_buf    + (size_t)M * v_dim;
    float* a_raw    = gated    + (size_t)M * v_dim;
    float* b_raw    = a_raw    + (size_t)M * d.gdn_v_heads;
    float* g_act    = b_raw    + (size_t)M * d.gdn_v_heads;
    float* beta_act = g_act    + (size_t)M * d.gdn_v_heads;

    qf4_project_batchM_cuda(qkv_type, w_qkv, x_f32, x_q8_1, qkv_raw, M, qkv_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(z_type,   w_z,   x_f32, x_q8_1, z_buf,   M, v_dim,   d.hidden_size, stream);
    qf4_metal_bf16_gemm(w_a_bf16, x_f32, a_raw, M, d.gdn_v_heads, d.hidden_size, stream);
    qf4_metal_bf16_gemm(w_b_bf16, x_f32, b_raw, M, d.gdn_v_heads, d.hidden_size, stream);

    {
        const int n_conv_blocks = qkv_dim / d.gdn_head_dim;
        const int tg_threads = ((d.gdn_head_dim + 31) / 32) * 32;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_gdn_conv_silu_l2norm_batchM_kernel");
        if (!pso) return;
        Qf4GdnConvParamsH p{d.gdn_k_heads, d.gdn_head_dim, qkv_dim, M, eps, conv_after_m0_out != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, conv_state, 0);
        qf4_bind_buf(ctx, enc, qkv_raw, 1);
        qf4_bind_buf(ctx, enc, w_conv_f32, 2);
        qf4_bind_buf(ctx, enc, qkv_conv, 3);
        qf4_bind_buf(ctx, enc, conv_after_m0_out, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_conv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        const int n_ab = M * d.gdn_v_heads;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_gdn_gate_beta_act_kernel");
        if (!pso) return;
        Qf4GdnGateParamsH p{d.gdn_v_heads, M};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, a_raw, 0);
        qf4_bind_buf(ctx, enc, b_raw, 1);
        qf4_bind_buf(ctx, enc, ssm_a_f32, 2);
        qf4_bind_buf(ctx, enc, dt_bias_f32, 3);
        qf4_bind_buf(ctx, enc, g_act, 4);
        qf4_bind_buf(ctx, enc, beta_act, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n_ab + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const bool need_q8 = (out_type != QF4_H_TYPE_BF16 && out_type != QF4_H_TYPE_F16 && out_type != QF4_H_TYPE_F32);
    if (d.gdn_head_dim == 128) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_gdn_recurrence_norm_q8_kernel");
        if (!pso) return;
        Qf4GdnRecParamsH p{
            d.gdn_k_heads, d.gdn_v_heads, d.gdn_head_dim, qkv_dim, qk_dim, v_dim, M, eps,
            d.gdn_sigmoid_gate ? 1u : 0u,
            (need_q8 && q8_scratch != nullptr) ? 1u : 0u,
            ssm_after_m0_out != nullptr ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, ssm_state, 0);
        qf4_bind_buf(ctx, enc, qkv_conv, 1);
        qf4_bind_buf(ctx, enc, g_act, 2);
        qf4_bind_buf(ctx, enc, beta_act, 3);
        qf4_bind_buf(ctx, enc, ssm_norm_f32, 4);
        qf4_bind_buf(ctx, enc, z_buf, 5);
        qf4_bind_buf(ctx, enc, gated, 6);
        qf4_bind_buf(ctx, enc, need_q8 ? q8_scratch : nullptr, 7);
        qf4_bind_buf(ctx, enc, ssm_after_m0_out, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(d.gdn_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 2, 1)];
        s->end_encoder_and_maybe_commit();
    } else {
        const int tg_threads = ((d.gdn_head_dim + 31) / 32) * 32;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_gdn_recurrence_general_kernel");
        if (!pso) return;
        Qf4GdnRecParamsH p{
            d.gdn_k_heads, d.gdn_v_heads, d.gdn_head_dim, qkv_dim, qk_dim, v_dim, M, eps,
            d.gdn_sigmoid_gate ? 1u : 0u, 0u,
            ssm_after_m0_out != nullptr ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, ssm_state, 0);
        qf4_bind_buf(ctx, enc, qkv_conv, 1);
        qf4_bind_buf(ctx, enc, g_act, 2);
        qf4_bind_buf(ctx, enc, beta_act, 3);
        qf4_bind_buf(ctx, enc, ssm_norm_f32, 4);
        qf4_bind_buf(ctx, enc, z_buf, 5);
        qf4_bind_buf(ctx, enc, gated, 6);
        qf4_bind_buf(ctx, enc, ssm_after_m0_out, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(d.gdn_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    float* idx_tail_after_m0_out)
{
    if (M <= 0) return;
    (void)max_seq_len;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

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
    float* blk_scores = idx_q_buf  + (size_t)M * idx_q_dim;

    const int group_budget = d.idx_topk / d.idx_block_size;
    const bool any_sparse = (group_budget > 0) && (((pos_start + M) / d.idx_block_size) > group_budget);

    qf4_project_batchM_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, M, qgate_dim, d.hidden_size, stream);
    qf4_project_batchM_cuda(k_type, w_k, x_f32, x_q8_1, k_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_project_batchM_cuda(v_type, w_v, x_f32, x_q8_1, v_in,   M, kv_dim,    d.hidden_size, stream);
    qf4_metal_bf16_gemm(w_idx_k_bf16, x_f32, idx_k_raw, M, d.idx_head_dim, d.hidden_size, stream);
    if (any_sparse) {
        qf4_metal_bf16_gemm(w_idx_q_bf16, x_f32, idx_q_buf, M, idx_q_dim, d.hidden_size, stream);
    }

    Qf4QsaPrepParamsH prep_p{
        pos_start, M, d.qsa_q_heads, d.qsa_kv_heads, d.qsa_head_dim,
        d.rope_dim, d.rope_theta, d.mrope_sec_h, d.mrope_sec_w,
        d.idx_q_heads, d.idx_head_dim, d.idx_block_size, eps,
        d_mrope_pos != nullptr ? 1u : 0u,
        any_sparse ? 1u : 0u,
        idx_tail_after_m0_out != nullptr ? 1u : 0u
    };

    {
        const int prep_blocks = d.qsa_q_heads + d.qsa_kv_heads + (any_sparse ? d.idx_q_heads : 0);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_qsa_prep_qkv_idx_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, q_gate, 0);
        qf4_bind_buf(ctx, enc, q_norm_f32, 1);
        qf4_bind_buf(ctx, enc, q_rot, 2);
        qf4_bind_buf(ctx, enc, gate_buf, 3);
        qf4_bind_buf(ctx, enc, k_in, 4);
        qf4_bind_buf(ctx, enc, v_in, 5);
        qf4_bind_buf(ctx, enc, k_norm_f32, 6);
        qf4_bind_buf(ctx, enc, k_cache, 7);
        qf4_bind_buf(ctx, enc, v_cache, 8);
        qf4_bind_buf(ctx, enc, any_sparse ? idx_q_buf : nullptr, 9);
        qf4_bind_buf(ctx, enc, idx_q_norm_f32, 10);
        qf4_bind_buf(ctx, enc, d_mrope_pos, 11);
        [enc setBytes:&prep_p length:sizeof(prep_p) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(prep_blocks, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_qsa_indexer_update_k_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, idx_k_raw, 0);
        qf4_bind_buf(ctx, enc, idx_k_norm_f32, 1);
        qf4_bind_buf(ctx, enc, idx_pooled, 2);
        qf4_bind_buf(ctx, enc, idx_tail, 3);
        qf4_bind_buf(ctx, enc, d_mrope_pos, 4);
        qf4_bind_buf(ctx, enc, idx_tail_after_m0_out, 5);
        [enc setBytes:&prep_p length:sizeof(prep_p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const int max_sel_stride = d.idx_topk + d.idx_block_size;
    int32_t* sel_counts = nullptr;
    if (any_sparse && d_sel_indices != nullptr) {
        sel_counts = d_sel_indices + (size_t)M * max_sel_stride;
        id<MTLComputePipelineState> pso_score = ctx.get_pipeline("qf4_qsa_indexer_score_kernel");
        id<MTLComputePipelineState> pso_sel   = ctx.get_pipeline("qf4_qsa_indexer_select_topk_kernel");
        if (!pso_score || !pso_sel) return;
        for (int m = 0; m < M; ++m) {
            const int n_kv = pos_start + m + 1;
            const int full_b = n_kv / d.idx_block_size;
            if (full_b > group_budget) {
                Qf4IdxScoreParamsH sp{full_b, d.idx_q_heads, d.idx_head_dim, n_kv, d.idx_block_size, d.idx_topk};
                {
                    id<MTLComputeCommandEncoder> enc = s->get_encoder();
                    [enc setComputePipelineState:pso_score];
                    qf4_bind_buf(ctx, enc, idx_pooled, 0);
                    qf4_bind_buf(ctx, enc, idx_q_buf + (size_t)m * idx_q_dim, 1);
                    qf4_bind_buf(ctx, enc, blk_scores, 2);
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((full_b + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    s->end_encoder_and_maybe_commit();
                }
                {
                    id<MTLComputeCommandEncoder> enc = s->get_encoder();
                    [enc setComputePipelineState:pso_sel];
                    qf4_bind_buf(ctx, enc, blk_scores, 0);
                    qf4_bind_buf(ctx, enc, d_sel_indices + (size_t)m * max_sel_stride, 1);
                    qf4_bind_buf(ctx, enc, sel_counts + m, 2);
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    s->end_encoder_and_maybe_commit();
                }
            } else {
                metal_memset_async(sel_counts + m, 0, sizeof(int32_t), stream);
            }
        }
    }

    const bool need_q8 = (out_type != QF4_H_TYPE_BF16 && out_type != QF4_H_TYPE_F16 && out_type != QF4_H_TYPE_F32);
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_qsa_flash_attn_gate_q8_kernel");
        if (!pso) return;
        Qf4QsaAttnParamsH ap{
            max_sel_stride, pos_start, d.qsa_q_heads, d.qsa_kv_heads, d.qsa_head_dim,
            (any_sparse && d_sel_indices != nullptr && sel_counts != nullptr) ? 1u : 0u,
            (need_q8 && q8_scratch != nullptr) ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, q_rot, 0);
        qf4_bind_buf(ctx, enc, gate_buf, 1);
        qf4_bind_buf(ctx, enc, k_cache, 2);
        qf4_bind_buf(ctx, enc, v_cache, 3);
        qf4_bind_buf(ctx, enc, any_sparse ? d_sel_indices : nullptr, 4);
        qf4_bind_buf(ctx, enc, any_sparse ? sel_counts : nullptr, 5);
        qf4_bind_buf(ctx, enc, attn_gated, 6);
        qf4_bind_buf(ctx, enc, need_q8 ? q8_scratch : nullptr, 7);
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(d.qsa_q_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    float* r_logits = scratch_logits;
    float* s_logits = scratch_logits + (size_t)M * d.n_experts;

    qf4_project_batchM_cuda(gate_type, w_gate, x_f32, nullptr, r_logits, M, d.n_experts, d.hidden_size, stream);
    if (w_shexp_gate != nullptr) {
        qf4_project_batchM_cuda(shexp_gate_type, w_shexp_gate, x_f32, nullptr, s_logits, M, 1, d.hidden_size, stream);
    }

    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_router_softmax_topk_kernel");
    if (!pso) return;
    Qf4RouterParamsH p{
        d.n_experts, d.top_k,
        d.norm_topk_prob ? 1u : 0u,
        (w_shexp_gate != nullptr && d_shexp_gate_out != nullptr) ? 1u : 0u,
        d_expert_counts_accum != nullptr ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, r_logits, 0);
    qf4_bind_buf(ctx, enc, w_shexp_gate != nullptr ? s_logits : nullptr, 1);
    qf4_bind_buf(ctx, enc, d_top_idx, 2);
    qf4_bind_buf(ctx, enc, d_top_w, 3);
    qf4_bind_buf(ctx, enc, d_shexp_gate_out, 4);
    qf4_bind_buf(ctx, enc, d_expert_counts_accum, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_blocks = (max_inter + 31) / 32;
    const bool need_f32_interm = force_f32_interm ||
        (down_shexp_type == QF4_H_TYPE_BF16 || down_shexp_type == QF4_H_TYPE_F16 || down_shexp_type == QF4_H_TYPE_F32 ||
         down_exp_type   == QF4_H_TYPE_BF16 || down_exp_type   == QF4_H_TYPE_F16 || down_exp_type   == QF4_H_TYPE_F32);

    void* q8_ptr = q8_interm_all;
    float* f32_interm = need_f32_interm
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * 36)
        : nullptr;

    Qf4ResolvedPtrTable ptr_table;
    const bool use_table = (base_vram_exp == nullptr && d_vram_exp_table != nullptr);
    if (use_table) {
        ptr_table.resolve(ctx, s, d_vram_exp_table, d.n_experts);
    }

    Qf4MoeDecodeParamsH p{
        gate_shexp_type, (uint64_t)qf4_ggml_row_bytes(gate_shexp_type, d.hidden_size),
        up_shexp_type,   (uint64_t)qf4_ggml_row_bytes(up_shexp_type,   d.hidden_size),
        down_shexp_type, (uint64_t)qf4_ggml_row_bytes(down_shexp_type, d.shared_inter),
        (uint64_t)gate_exp_bytes, (uint64_t)up_exp_bytes, (uint64_t)(gate_exp_bytes + up_exp_bytes), (uint64_t)expert_blob_bytes,
        gate_exp_type, (uint64_t)qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   (uint64_t)qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        down_exp_type, (uint64_t)qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d.hidden_size, d.moe_inter, d.shared_inter, d.top_k, interm_blocks,
        x_q8_1 != nullptr ? 1u : 0u,
        base_vram_exp != nullptr ? 1u : 0u,
        use_table ? 1u : 0u,
        need_f32_interm ? 1u : 0u
    };

    const bool can_spec_decode = (x_q8_1 != nullptr) && ((d.hidden_size & 255) == 0) && ((d.hidden_size >> 5) <= 80) &&
                                 ((d.moe_inter & 255) == 0) && ((d.shared_inter & 31) == 0) && (interm_blocks <= 32);
    const char* gu_kname = "qf4_moe_gate_up_swiglu_q8_kernel";
    if (can_spec_decode && gate_exp_type == up_exp_type && gate_shexp_type == up_shexp_type) {
        if (gate_exp_type == QF4_H_TYPE_IQ3_XXS && gate_shexp_type == QF4_H_TYPE_Q8_0) {
            gu_kname = "qf4_moe_gate_up_iq3_xxs_q8_0_kernel";
        } else if (gate_exp_type == QF4_H_TYPE_IQ3_XXS && gate_shexp_type == QF4_H_TYPE_IQ3_XXS) {
            gu_kname = "qf4_moe_gate_up_iq3_xxs_iq3_xxs_kernel";
        } else if (gate_exp_type == QF4_H_TYPE_IQ2_XS && gate_shexp_type == QF4_H_TYPE_Q8_0) {
            gu_kname = "qf4_moe_gate_up_iq2_xs_q8_0_kernel";
        }
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline(gu_kname);
        if (!pso) pso = ctx.get_pipeline("qf4_moe_gate_up_swiglu_q8_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, x_f32, 0);
        qf4_bind_buf(ctx, enc, x_q8_1, 1);
        qf4_bind_buf(ctx, enc, w_gate_shexp, 2);
        qf4_bind_buf(ctx, enc, w_up_shexp, 3);
        qf4_bind_buf(ctx, enc, base_vram_exp, 4);
        if (use_table) ptr_table.bind(ctx, s, enc, 5);
        else           [enc setBuffer:ctx.dummy_buf offset:0 atIndex:5];
        qf4_bind_buf(ctx, enc, d_top_idx, 6);
        qf4_bind_buf(ctx, enc, q8_ptr, 7);
        qf4_bind_buf(ctx, enc, f32_interm, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(interm_blocks, d.top_k + 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const char* dn_kname = nullptr;
    if (can_spec_decode && !need_f32_interm) {
        if (down_exp_type == QF4_H_TYPE_IQ3_XXS && down_shexp_type == QF4_H_TYPE_Q8_0) {
            dn_kname = "qf4_moe_down_iq3_xxs_q8_0_kernel";
        } else if (down_exp_type == QF4_H_TYPE_IQ3_XXS && down_shexp_type == QF4_H_TYPE_IQ3_XXS && (d.shared_inter & 255) == 0) {
            dn_kname = "qf4_moe_down_iq3_xxs_iq3_xxs_kernel";
        } else if (down_exp_type == QF4_H_TYPE_IQ2_XS && down_shexp_type == QF4_H_TYPE_Q8_0) {
            dn_kname = "qf4_moe_down_iq2_xs_q8_0_kernel";
        }
    }

    {
        id<MTLComputePipelineState> pso = dn_kname ? ctx.get_pipeline(dn_kname) : nil;
        NSUInteger tg_y = 4;
        if (!pso) {
            pso = ctx.get_pipeline("qf4_moe_down_l1_shexp_kernel");
            tg_y = 8;
        }
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, q8_ptr, 0);
        qf4_bind_buf(ctx, enc, f32_interm, 1);
        qf4_bind_buf(ctx, enc, w_down_shexp, 2);
        qf4_bind_buf(ctx, enc, base_vram_exp, 3);
        if (use_table) ptr_table.bind(ctx, s, enc, 4);
        else           [enc setBuffer:ctx.dummy_buf offset:0 atIndex:4];
        qf4_bind_buf(ctx, enc, d_top_idx, 5);
        qf4_bind_buf(ctx, enc, d_down_all, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 31) / 32, d.top_k + 1, 1) threadsPerThreadgroup:MTLSizeMake(32, tg_y, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    if (n_gpu_misses <= 0 || !d_miss_ptrs) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_blocks = (max_inter + 31) / 32;
    const bool need_f32_interm = force_f32_interm ||
        (down_exp_type == QF4_H_TYPE_BF16 || down_exp_type == QF4_H_TYPE_F16 || down_exp_type == QF4_H_TYPE_F32);

    void* q8_ptr = q8_interm_all;
    float* f32_interm = need_f32_interm
        ? (float*)((uint8_t*)q8_interm_all + (size_t)(d.top_k + 1) * interm_blocks * 36)
        : nullptr;

    Qf4GpuMissPtrsH gp{};
    std::vector<id<MTLBuffer>> used_bufs;
    auto resolve_one = [&](const void* ptr) -> uint64_t {
        if (!ptr) return 0ULL;
        size_t off = 0;
        id<MTLBuffer> b = ctx.get_buffer(ptr, off);
        if (!b) return 0ULL;
        bool seen = false;
        for (id<MTLBuffer> ub : used_bufs) if (ub == b) { seen = true; break; }
        if (!seen) used_bufs.push_back(b);
        return [b gpuAddress] + (uint64_t)off;
    };

    const int nm = std::min(n_gpu_misses, 16);
    for (int i = 0; i < nm; ++i) {
        gp.gate[i] = resolve_one(d_miss_ptrs->gate[i]);
        gp.up[i]   = resolve_one(d_miss_ptrs->up[i]);
        gp.down[i] = resolve_one(d_miss_ptrs->down[i]);
        gp.slot[i] = d_miss_ptrs->slot[i];
    }

    Qf4MoeDecodeParamsH p{};
    p.gate_exp_type = gate_exp_type; p.ge_rb = (uint64_t)qf4_ggml_row_bytes(gate_exp_type, d.hidden_size);
    p.up_exp_type   = up_exp_type;   p.ue_rb = (uint64_t)qf4_ggml_row_bytes(up_exp_type,   d.hidden_size);
    p.down_exp_type = down_exp_type; p.de_rb = (uint64_t)qf4_ggml_row_bytes(down_exp_type, d.moe_inter);
    p.hidden_size   = d.hidden_size; p.moe_inter = d.moe_inter; p.shared_inter = d.shared_inter; p.top_k = d.top_k;
    p.interm_blocks_stride = interm_blocks;
    p.has_x_q8 = x_q8_1 != nullptr ? 1u : 0u;
    p.has_f32_interm = need_f32_interm ? 1u : 0u;

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_moe_misses_gate_up_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        if (!used_bufs.empty()) [enc useResources:used_bufs.data() count:used_bufs.size() usage:MTLResourceUsageRead];
        qf4_bind_buf(ctx, enc, x_f32, 0);
        qf4_bind_buf(ctx, enc, x_q8_1, 1);
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        qf4_bind_buf(ctx, enc, q8_ptr, 3);
        qf4_bind_buf(ctx, enc, f32_interm, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((d.moe_inter + 31) / 32, nm, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_moe_misses_down_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        if (!used_bufs.empty()) [enc useResources:used_bufs.data() count:used_bufs.size() usage:MTLResourceUsageRead];
        qf4_bind_buf(ctx, enc, q8_ptr, 0);
        qf4_bind_buf(ctx, enc, f32_interm, 1);
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        qf4_bind_buf(ctx, enc, d_down_all, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 31) / 32, nm, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_moe_accum_hc_write_kernel");
    if (!pso) return;

    Qf4MoeAccumParamsH p{d.hidden_size, d.hc_count, d.top_k, d_cpu_moe_out != nullptr ? 1u : 0u};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, R, 0);
    qf4_bind_buf(ctx, enc, d_down_all, 1);
    qf4_bind_buf(ctx, enc, d_top_w, 2);
    qf4_bind_buf(ctx, enc, d_shexp_gate, 3);
    qf4_bind_buf(ctx, enc, d_hc_gates, 4);
    qf4_bind_buf(ctx, enc, d_cpu_moe_out, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    float* sh_g   = scratch;
    float* sh_u   = sh_g + (size_t)M * d.shared_inter;
    float* sh_act = sh_u + (size_t)M * d.shared_inter;
    qf4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_f32, x_q8_1, sh_g, M, d.shared_inter, d.hidden_size, stream);
    qf4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_f32, x_q8_1, sh_u, M, d.shared_inter, d.hidden_size, stream);

    const int n_sh = M * d.shared_inter;
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_prefill_shexp_swiglu_kernel");
        if (!pso) return;
        Qf4ShexpSwigluParamsH p{d.shared_inter, M, 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, sh_g, 0);
        qf4_bind_buf(ctx, enc, sh_u, 1);
        qf4_bind_buf(ctx, enc, nullptr, 2);
        qf4_bind_buf(ctx, enc, sh_act, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_sh + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const bool sh_need_q8 = (down_shexp_type != QF4_H_TYPE_BF16 && down_shexp_type != QF4_H_TYPE_F16 && down_shexp_type != QF4_H_TYPE_F32);
    if (sh_need_q8) {
        qf4_quantize_q8_1_cuda(sh_act, q8_interm_scratch, n_sh, stream);
    }
    qf4_project_batchM_cuda(down_shexp_type, w_down_shexp, sh_act, q8_interm_scratch, sub_out, M, d.hidden_size, d.shared_inter, stream);

    if (d_shexp_gate != nullptr) {
        const int n_out = M * d.hidden_size;
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_scale_rows_batchM_kernel");
        if (!pso) return;
        Qf4ScaleRowsParamsH p{d.hidden_size, M};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, sub_out, 0);
        qf4_bind_buf(ctx, enc, d_shexp_gate, 1);
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    qf4_moe_shexp_prefill_batchM_cuda(
        d, x_f32, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
        d_shexp_gate, M, sub_out, scratch, q8_interm_tasks, stream);

    if (n_tasks <= 0 || !d_tasks || !d_exp_blobs) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    if (ctx.consume_pending_gpu_write(d_tasks) && s) {
        s->commit_and_wait();
    }
    int max_blob = 0;
    for (int i = 0; i < n_tasks; ++i) {
        if (d_tasks[i].blob_idx >= 0) max_blob = std::max(max_blob, d_tasks[i].blob_idx + 1);
    }
    Qf4ResolvedPtrTable ptr_table;
    ptr_table.resolve(ctx, s, d_exp_blobs, max_blob);

    const int hidden_blocks = (d.hidden_size + 31) / 32;
    const int interm_blocks = (d.moe_inter + 31) / 32;
    const bool need_f32 = (down_exp_type == QF4_H_TYPE_BF16 || down_exp_type == QF4_H_TYPE_F16 || down_exp_type == QF4_H_TYPE_F32);

    void* q8_ptr = q8_interm_tasks;
    float* f32_ptr = need_f32
        ? (float*)((uint8_t*)q8_interm_tasks + (size_t)n_tasks * interm_blocks * 36)
        : nullptr;

    Qf4MoeTileParamsH p{
        hidden_blocks, interm_blocks,
        0ULL, (uint64_t)gate_exp_bytes, (uint64_t)(gate_exp_bytes + up_exp_bytes),
        gate_exp_type, (uint64_t)qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   (uint64_t)qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        down_exp_type, (uint64_t)qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d.hidden_size, d.moe_inter,
        x_f32 != nullptr ? 1u : 0u,
        x_q8_1 != nullptr ? 1u : 0u,
        0u, 1u, 0u,
        need_f32 ? 1u : 0u
    };

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_prefill_tasks_gate_up_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, x_f32, 0);
        qf4_bind_buf(ctx, enc, x_q8_1, 1);
        ptr_table.bind(ctx, s, enc, 2);
        qf4_bind_buf(ctx, enc, d_tasks, 3);
        qf4_bind_buf(ctx, enc, q8_ptr, 4);
        qf4_bind_buf(ctx, enc, f32_ptr, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(interm_blocks, n_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_prefill_tasks_down_atomic_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, q8_ptr, 0);
        qf4_bind_buf(ctx, enc, f32_ptr, 1);
        ptr_table.bind(ctx, s, enc, 2);
        qf4_bind_buf(ctx, enc, d_tasks, 3);
        qf4_bind_buf(ctx, enc, sub_out, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 7) / 8, n_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

static void qf4_moe_grouped_tiles_impl(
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
    int max_tile_m)
{
    if (n_tile_tasks <= 0 || !d_tile_tasks) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int hidden_blocks = (d.hidden_size + 31) / 32;
    const int interm_blocks = (d.moe_inter + 31) / 32;
    const bool need_f32 = (down_exp_type == QF4_H_TYPE_BF16 || down_exp_type == QF4_H_TYPE_F16 || down_exp_type == QF4_H_TYPE_F32);
    const int cap_tile_m = std::clamp(max_tile_m, 1, QF4_MOE_TILE_M);

    void* q8_ptr = q8_interm_tiles;
    float* f32_ptr = need_f32
        ? (float*)((uint8_t*)q8_interm_tiles + (size_t)n_tile_tasks * QF4_MOE_TILE_M * interm_blocks * 36)
        : nullptr;

    Qf4ResolvedPtrTable ptr_table;
    const bool use_exp_blobs = (d_exp_blobs != nullptr);
    if (use_exp_blobs) {
        int n_blobs = d.n_experts;
        if (d_n_tiles_opt == nullptr) {
            if (ctx.consume_pending_gpu_write(d_tile_tasks) && s) {
                s->commit_and_wait();
            }
            int max_b = 0;
            for (int i = 0; i < n_tile_tasks; ++i) {
                int bi = d_tile_tasks[i].blob_idx;
                int idx = (bi >= 0) ? (bi + 1) : (-bi);
                if (idx > max_b) max_b = idx;
            }
            n_blobs = max_b;
        }
        ptr_table.resolve(ctx, s, d_exp_blobs, n_blobs);
    }

    Qf4MoeTileParamsH p{
        hidden_blocks, interm_blocks,
        (uint64_t)expert_blob_bytes, (uint64_t)gate_exp_bytes, (uint64_t)(gate_exp_bytes + up_exp_bytes),
        gate_exp_type, (uint64_t)qf4_ggml_row_bytes(gate_exp_type, d.hidden_size),
        up_exp_type,   (uint64_t)qf4_ggml_row_bytes(up_exp_type,   d.hidden_size),
        down_exp_type, (uint64_t)qf4_ggml_row_bytes(down_exp_type, d.moe_inter),
        d.hidden_size, d.moe_inter,
        x_f32 != nullptr ? 1u : 0u,
        x_q8_1 != nullptr ? 1u : 0u,
        base_vram_exp != nullptr ? 1u : 0u,
        use_exp_blobs ? 1u : 0u,
        d_n_tiles_opt != nullptr ? 1u : 0u,
        need_f32 ? 1u : 0u
    };

    const bool can_spec_tiles = (x_q8_1 != nullptr) && !need_f32 &&
                                (hidden_blocks <= 68) && ((d.hidden_size & 255) == 0) &&
                                (interm_blocks <= 32) && ((d.moe_inter & 255) == 0);
    const char* tile_gu_name = nullptr;
    if (can_spec_tiles && gate_exp_type == up_exp_type) {
        if      (gate_exp_type == QF4_H_TYPE_IQ3_XXS) tile_gu_name = "qf4_moe_tiles_gate_up_iq3_xxs_kernel";
        else if (gate_exp_type == QF4_H_TYPE_IQ2_XS)  tile_gu_name = "qf4_moe_tiles_gate_up_iq2_xs_kernel";
        else if (gate_exp_type == QF4_H_TYPE_Q4_K)    tile_gu_name = "qf4_moe_tiles_gate_up_q4_k_kernel";
        else if (gate_exp_type == QF4_H_TYPE_Q8_0)    tile_gu_name = "qf4_moe_tiles_gate_up_q8_0_kernel";
    }
    const char* tile_dn_name = nullptr;
    if (can_spec_tiles) {
        if      (down_exp_type == QF4_H_TYPE_IQ3_XXS) tile_dn_name = "qf4_moe_tiles_down_iq3_xxs_kernel";
        else if (down_exp_type == QF4_H_TYPE_IQ2_XS)  tile_dn_name = "qf4_moe_tiles_down_iq2_xs_kernel";
        else if (down_exp_type == QF4_H_TYPE_Q4_K)    tile_dn_name = "qf4_moe_tiles_down_q4_k_kernel";
        else if (down_exp_type == QF4_H_TYPE_Q8_0)    tile_dn_name = "qf4_moe_tiles_down_q8_0_kernel";
    }

    {
        id<MTLComputePipelineState> pso = tile_gu_name ? ctx.get_pipeline(tile_gu_name) : nil;
        const bool is_spec_gu = (pso != nil);
        if (!pso) pso = ctx.get_pipeline("qf4_moe_tiles_gate_up_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, x_f32, 0);
        qf4_bind_buf(ctx, enc, x_q8_1, 1);
        qf4_bind_buf(ctx, enc, base_vram_exp, 2);
        if (use_exp_blobs) ptr_table.bind(ctx, s, enc, 3);
        else               [enc setBuffer:ctx.dummy_buf offset:0 atIndex:3];
        qf4_bind_buf(ctx, enc, d_tile_tasks, 4);
        qf4_bind_buf(ctx, enc, d_n_tiles_opt, 5);
        qf4_bind_buf(ctx, enc, q8_ptr, 6);
        qf4_bind_buf(ctx, enc, f32_ptr, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        if (is_spec_gu) {
            const size_t gu_smem = ((size_t)std::min(cap_tile_m, 8) * (size_t)hidden_blocks * 36ULL + 15ULL) & ~15ULL;
            [enc setThreadgroupMemoryLength:gu_smem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(interm_blocks, n_tile_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = tile_dn_name ? ctx.get_pipeline(tile_dn_name) : nil;
        const bool is_spec_dn = (pso != nil);
        if (!pso) pso = ctx.get_pipeline("qf4_moe_tiles_down_atomic_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, q8_ptr, 0);
        qf4_bind_buf(ctx, enc, f32_ptr, 1);
        qf4_bind_buf(ctx, enc, base_vram_exp, 2);
        if (use_exp_blobs) ptr_table.bind(ctx, s, enc, 3);
        else               [enc setBuffer:ctx.dummy_buf offset:0 atIndex:3];
        qf4_bind_buf(ctx, enc, d_tile_tasks, 4);
        qf4_bind_buf(ctx, enc, d_n_tiles_opt, 5);
        qf4_bind_buf(ctx, enc, sub_out, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        if (is_spec_dn) {
            const size_t dn_smem = ((size_t)cap_tile_m * (size_t)interm_blocks * 36ULL + 15ULL) & ~15ULL;
            [enc setThreadgroupMemoryLength:dn_smem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 31) / 32, n_tile_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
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
    qf4_moe_grouped_tiles_impl(
        d, x_f32, x_q8_1, base_vram_exp, expert_blob_bytes, d_exp_blobs,
        d_tile_tasks, n_tile_tasks, gate_exp_bytes, up_exp_bytes,
        gate_exp_type, up_exp_type, down_exp_type, sub_out, q8_interm_tiles,
        stream, d_n_tiles_opt, small_tile_m ? 8 : QF4_MOE_TILE_M);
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    qf4_moe_shexp_prefill_batchM_cuda(
        d, x_f32, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
        d_shexp_gate, M, sub_out, scratch, q8_interm_tiles, stream);

    const int total = M * d.top_k;
    int max_tiles = total;
    Qf4BuildTilesParamsH bp{M, d.top_k, d.n_experts};
    if (M <= 8 && total <= 128) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_build_vram_tiles_smallM_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, d_top_idx, 0);
        qf4_bind_buf(ctx, enc, d_top_w, 1);
        qf4_bind_buf(ctx, enc, d_tile_tasks, 2);
        qf4_bind_buf(ctx, enc, d_n_tiles, 3);
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s->end_encoder_and_maybe_commit();
    } else {
        const int upper = (total + QF4_MOE_TILE_M - 1) / QF4_MOE_TILE_M + d.n_experts;
        max_tiles = std::min(upper, total);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_build_vram_tiles_batchM_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, d_top_idx, 0);
        qf4_bind_buf(ctx, enc, d_top_w, 1);
        qf4_bind_buf(ctx, enc, d_tile_tasks, 2);
        qf4_bind_buf(ctx, enc, d_n_tiles, 3);
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qf4_moe_grouped_tiles_impl(
        d, x_f32, x_q8_1,
        base_vram_exp, expert_blob_bytes,
        (base_vram_exp != nullptr) ? nullptr : d_vram_exp_table,
        d_tile_tasks, max_tiles,
        gate_exp_bytes, up_exp_bytes,
        gate_exp_type, up_exp_type, down_exp_type,
        sub_out, q8_interm_tiles, stream, d_n_tiles, std::min(M, QF4_MOE_TILE_M));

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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);

    const int hc_tot = d.hc_total();
    float* e_norm = scratch;
    float* h_norm = e_norm + (size_t)M * d.hidden_size;
    float* e_proj = h_norm + (size_t)M * hc_tot;
    float* h_proj = e_proj + (size_t)M * d.hidden_size;

    {
        const size_t emb_rb = qf4_ggml_row_bytes(embd_type, d.hidden_size);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_mtp_enorm_kernel");
        if (!pso) return;
        Qf4MtpEnormParamsH p{embd_type, (uint64_t)emb_rb, d.hidden_size, eps};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, d_staged_embd_row, 0);
        qf4_bind_buf(ctx, enc, pre_fc_norm_emb_f32, 1);
        qf4_bind_buf(ctx, enc, e_norm, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_hc_stream_rmsnorm_kernel");
        if (!pso) return;
        Qf4HcNormParamsH p{d.hidden_size, d.hc_count, eps};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, R_trunk, 0);
        qf4_bind_buf(ctx, enc, pre_fc_norm_hid_f32, 1);
        qf4_bind_buf(ctx, enc, h_norm, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d.hc_count, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const bool emb_q8 = (fc_emb_type != QF4_H_TYPE_BF16 && fc_emb_type != QF4_H_TYPE_F16 && fc_emb_type != QF4_H_TYPE_F32);
    if (emb_q8) qf4_quantize_q8_1_cuda(e_norm, q8_scratch, M * d.hidden_size, stream);
    qf4_project_batchM_cuda(fc_emb_type, w_fc_emb, e_norm, q8_scratch, e_proj, M, d.hidden_size, d.hidden_size, stream);

    const bool hid_q8 = (fc_hid_type != QF4_H_TYPE_BF16 && fc_hid_type != QF4_H_TYPE_F16 && fc_hid_type != QF4_H_TYPE_F32);
    if (hid_q8) qf4_quantize_q8_1_cuda(h_norm, q8_scratch, M * d.hc_count * d.hidden_size, stream);
    qf4_project_batchM_cuda(fc_hid_type, w_fc_hid, h_norm, q8_scratch, h_proj, M * d.hc_count, d.hidden_size, d.hidden_size, stream);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_mtp_add_eh_streams_kernel");
        if (!pso) return;
        Qf4HcWriteParamsH p{d.hidden_size, d.hc_count, M, 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        qf4_bind_buf(ctx, enc, e_proj, 0);
        qf4_bind_buf(ctx, enc, h_proj, 1);
        qf4_bind_buf(ctx, enc, R_mtp_out, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((d.hidden_size + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (!logits || vocab_size <= 0) return;
    if (id0 < 0 && id1 < 0 && id2 < 0 && id3 < 0 && id4 < 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_mask_logits_kernel");
    if (!pso) return;

    Qf4MaskArgmaxParamsH p{vocab_size, id0, id1, id2, id3, id4, 0};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, logits, 0);
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || vocab_size <= 0 || !logits_batch || !d_scratch || !d_out_ids) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso1 = ctx.get_pipeline("qf4_masked_argmax_stage1_kernel");
    id<MTLComputePipelineState> pso2 = ctx.get_pipeline("qf4_masked_argmax_stage2_kernel");
    if (!pso1 || !pso2) return;

    static constexpr int N_BLK = 128;
    float*   b_max = d_scratch;
    int32_t* b_idx = (int32_t*)(d_scratch + (size_t)M * N_BLK);
    Qf4MaskArgmaxParamsH p{vocab_size, id0, id1, id2, id3, id4, N_BLK};

    {
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso1];
        qf4_bind_buf(ctx, enc, logits_batch, 0);
        qf4_bind_buf(ctx, enc, b_max, 1);
        qf4_bind_buf(ctx, enc, b_idx, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N_BLK, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
    {
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso2];
        qf4_bind_buf(ctx, enc, b_max, 0);
        qf4_bind_buf(ctx, enc, b_idx, 1);
        qf4_bind_buf(ctx, enc, d_out_ids, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void qf4_apply_presence_penalty_cuda(
    float* logits,
    const int32_t* d_unique_tokens,
    int n_unique,
    float presence_penalty,
    cudaStream_t stream)
{
    if (n_unique <= 0 || presence_penalty == 0.0f || !logits || !d_unique_tokens) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_apply_presence_penalty_kernel");
    if (!pso) return;

    Qf4PenaltyParamsH p{n_unique, presence_penalty};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, logits, 0);
    qf4_bind_buf(ctx, enc, d_unique_tokens, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_unique + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    if (!d_top_idx) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = qf4_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("qf4_accumulate_imatrix_kernel");
    if (!pso) return;

    const int max_inter = std::max(d.moe_inter, d.shared_inter);
    const int interm_stride = ((max_inter + 31) / 32) * 32;
    const int max_col = std::max(d.hidden_size, d.moe_inter);

    Qf4ImatrixParamsH p{
        interm_stride, d.hidden_size, d.moe_inter, d.top_k,
        swiglu_interm_f32 != nullptr ? 1u : 0u,
        d_gate_accum != nullptr ? 1u : 0u,
        d_down_accum != nullptr ? 1u : 0u,
        d_expert_counts != nullptr ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    qf4_bind_buf(ctx, enc, x_f32, 0);
    qf4_bind_buf(ctx, enc, swiglu_interm_f32, 1);
    qf4_bind_buf(ctx, enc, d_top_idx, 2);
    qf4_bind_buf(ctx, enc, d_gate_accum, 3);
    qf4_bind_buf(ctx, enc, d_down_accum, 4);
    qf4_bind_buf(ctx, enc, d_expert_counts, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((max_col + 255) / 256, d.top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

} // namespace qwen4
} // namespace moecher
