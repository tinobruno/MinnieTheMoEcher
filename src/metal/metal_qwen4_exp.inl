// metal_qwen4_exp.inl — Native Apple Silicon Metal dispatchers for Qwen3.8-Flash-Next (`qwen4_*` / QWEN4_EXP)
// & DFlash2 Block-Diffusion Speculative Drafter + Sub-ms Recurrent Rollback.
// Included directly by `src/metal/metal_backend.mm` after `metal_qf4.inl`.

namespace {

constexpr int Q4E_H_N_EMBD              = 2560;
constexpr int Q4E_H_N_STREAMS           = 4;
constexpr int Q4E_H_STREAM_TOTAL        = 10240;
constexpr int Q4E_H_HC_RANK             = 320;
constexpr int Q4E_H_GDN_N_V_HEAD        = 48;
constexpr int Q4E_H_GDN_HEAD_DIM        = 128;
constexpr int Q4E_H_GDN_V_DIM           = 6144;
constexpr int Q4E_H_GDN_QKV_DIM         = 10240;
constexpr int Q4E_H_QSA_N_HEAD          = 24;
constexpr int Q4E_H_QSA_N_KV            = 2;
constexpr int Q4E_H_QSA_HEAD_DIM        = 256;
constexpr int Q4E_H_QSA_IDX_HEADS       = 4;
constexpr int Q4E_H_QSA_IDX_DIM         = 128;
constexpr int Q4E_H_QSA_IDX_BLOCK       = 4;
constexpr int Q4E_H_QSA_MAX_SEL         = 2051;
constexpr int Q4E_H_QSA_SPARSE_THRESH   = 2304;
constexpr int Q4E_H_N_EXPERTS           = 256;
constexpr int Q4E_H_N_EXPERTS_ACTIVE    = 10;
constexpr int Q4E_H_MOE_FF_DIM          = 640;

static inline MetalStreamObj* q4e_get_stream(cudaStream_t stream) {
    return stream ? (MetalStreamObj*)stream : MetalContext::instance().default_stream;
}

static inline void q4e_bind_buf(MetalContext& ctx, id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger idx) {
    if (!ptr) {
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
        return;
    }
    size_t off = 0;
    id<MTLBuffer> b = ctx.get_buffer(ptr, off);
    if (b) {
        [enc setBuffer:b offset:off atIndex:idx];
    } else {
        std::cerr << "[Metal/Q4E] Unregistered buffer pointer " << ptr << " at index " << idx << "\n";
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
    }
}

static inline void q4e_sync_if_pending_gpu_write(MetalContext& ctx, MetalStreamObj* s, const void* ptr) {
    if (!ptr) return;
    MetalStreamObj* writer = nullptr;
    if (ctx.consume_pending_gpu_write(ptr, &writer)) {
        if (writer && writer != s) writer->commit_and_wait();
        if (s) s->commit_and_wait();
    }
}

static inline bool q4e_is_fp_type(int32_t t) {
    return (t == QWEN4_GGML_TYPE_BF16 || t == QWEN4_GGML_TYPE_F16 || t == QWEN4_GGML_TYPE_F32);
}

struct Q4eResolvedPtrTable {
    std::vector<uint64_t> gpu_addrs;
    std::vector<id<MTLBuffer>> unique_bufs;

    void resolve(MetalContext& ctx, MetalStreamObj* s, const void* const* cpu_ptrs, int count) {
        gpu_addrs.assign((size_t)std::max(count, 1), 0ULL);
        unique_bufs.clear();
        if (!cpu_ptrs || count <= 0) return;

        q4e_sync_if_pending_gpu_write(ctx, s, cpu_ptrs);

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

    void bind(MetalContext& ctx, id<MTLComputeCommandEncoder> enc, NSUInteger idx, MTLResourceUsage usage = MTLResourceUsageRead) const {
        if (!unique_bufs.empty()) {
            [enc useResources:unique_bufs.data() count:unique_bufs.size() usage:usage];
        }
        const size_t bytes = gpu_addrs.size() * sizeof(uint64_t);
        if (bytes <= 4096) {
            [enc setBytes:gpu_addrs.data() length:bytes atIndex:idx];
        } else {
            id<MTLBuffer> tb = [ctx.device newBufferWithBytes:gpu_addrs.data() length:bytes options:MTLResourceStorageModeShared];
            [enc setBuffer:tb offset:0 atIndex:idx];
        }
    }
};

struct Q4eGrNormParamsH      { float eps; uint32_t has_prev_sub; uint32_t has_q8_out; };
struct Q4eGrDownParamsH      { uint32_t hc_is_q8_0; uint32_t has_inject; };
struct Q4eGrUpParamsH        { uint32_t hc_is_q8_0; uint32_t has_q8_out; uint32_t has_q8_peer; };
struct Q4ePleConvParamsH     { int32_t M; uint32_t has_ckpt_hist; uint32_t has_save_normd; };
struct Q4eGdnConvParamsH     { int32_t M; float eps; uint32_t has_ckpt_conv; uint32_t has_save_qkv_raw; uint32_t has_save_qkv_conv; };
struct Q4eGdnRecParamsH      { int32_t M; uint32_t has_ckpt_ssm; };
struct Q4eGdnOutNormParamsH  { float eps; uint32_t has_q8_out; };
struct Q4eQsaPrepParamsH     { int32_t pos_start_arg; int32_t M; float eps; uint32_t has_pos_ptr; uint32_t has_q_idx; uint32_t has_ckpt_tail; uint32_t has_save_idx_raw; };
struct Q4eQsaIdxPrepQParamsH { int32_t pos; float eps; };
struct Q4eQsaScoreParamsH    { int32_t n_kv_arg; int32_t n_blocks_arg; int32_t n_sel; uint32_t has_pos_ptr; };
struct Q4eQsaAttnParamsH     { int32_t pos_start_arg; int32_t n_sel_fixed; uint32_t has_sel; uint32_t has_pos_ptr; uint32_t has_q8_out; };
struct Q4eRouterParamsH      { uint32_t has_shexp_bf16; uint32_t has_host_idx; uint32_t has_host_w; uint32_t has_copy_q8; };
struct Q4eMoeAccumNormParamsH{ float eps; uint32_t has_cpu_moe; uint32_t has_next_norm; };
struct Q4eRangePtrsH         { uint64_t gate[10]; uint64_t up[10]; uint64_t down[10]; };
struct Q4eRoutedRangeParamsH {
    int32_t  gate_type; uint64_t gate_rb; uint64_t gate_stride;
    int32_t  up_type;   uint64_t up_rb;   uint64_t up_stride;
    int32_t  down_type; uint64_t down_rb; uint64_t down_stride;
    uint32_t use_ptrs;
};
struct Q4eAccumRoutedParamsH { int32_t n_gpu_experts; uint32_t has_slot; uint32_t has_cpu_moe; };
struct Q4eBuildGroupsParamsH { int32_t M; uint32_t use_present_mask; };
struct Q4eMoeTileTasksParamsH {
    int32_t  gate_type; uint64_t gu_rb; uint64_t gate_stride;
    int32_t  up_type;   uint64_t up_stride;
    int32_t  down_type; uint64_t dn_rb; uint64_t down_stride;
    uint32_t use_ptrs;  uint32_t has_num_tasks;
};
struct Q4eArgmaxParamsH      { int32_t vocab_size; int32_t rel_mask0; int32_t rel_mask1; int32_t idx_offset; };
struct Q4eRollbackQsaParamsH { int32_t pos_start; int32_t K; };
struct Q4eTopkLseParamsH     { int32_t vocab_size; int32_t mask0; int32_t mask1; int32_t mask2; int32_t mask3; float inv_temp; int32_t k_out; uint32_t has_lse; };
struct Q4eDflashNormParamsH  { float eps; uint32_t has_q8; };
struct Q4eDflashConvParamsH  { int32_t side; float eps; uint32_t has_post_ln; uint32_t has_q8; };
struct Q4eDflashPrepKvParamsH{ int32_t pos_start; int32_t sub_n; float eps; uint32_t split_kv; };
struct Q4eSelectorParamsH {
    int32_t vocab_size; int32_t anchor_token_id;
    float temperature; float top_p; float min_p; float draft_conf;
    int32_t max_drafts; uint32_t greedy;
    uint32_t has_uniforms; uint32_t has_out_num_drafts; uint32_t has_out_cand_ids; uint32_t has_out_q_probs;
};

static inline moecher::qwen4::Qf4Dims q4e_moe_dims() {
    moecher::qwen4::Qf4Dims d{};
    d.hidden_size   = Q4E_H_N_EMBD;
    d.hc_count      = Q4E_H_N_STREAMS;
    d.hc_lowrank    = Q4E_H_HC_RANK;
    d.moe_inter     = Q4E_H_MOE_FF_DIM;
    d.shared_inter  = Q4E_H_MOE_FF_DIM;
    d.n_experts     = Q4E_H_N_EXPERTS;
    d.top_k         = Q4E_H_N_EXPERTS_ACTIVE;
    return d;
}

static void q4e_dispatch_gr_read_sub(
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    float* normed   = tmp_buf;
    float* h        = normed + (size_t)sub_m * Q4E_H_STREAM_TOTAL;
    void* normed_q8 = hc_is_q8_0 ? (void*)(h + (size_t)sub_m * Q4E_H_HC_RANK) : nullptr;

    if (!pre_normed) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_stream_rmsnorm_kernel");
        if (!pso) return;
        Q4eGrNormParamsH p{eps, (prev_sub != nullptr && prev_gates != nullptr) ? 1u : 0u, hc_is_q8_0 ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R_sub, 0);
        q4e_bind_buf(ctx, enc, norm_w, 1);
        q4e_bind_buf(ctx, enc, normed, 2);
        q4e_bind_buf(ctx, enc, prev_sub, 3);
        q4e_bind_buf(ctx, enc, prev_gates, 4);
        q4e_bind_buf(ctx, enc, normed_q8, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, sub_m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    } else if (hc_is_q8_0) {
        moecher::qwen4::qf4_quantize_q8_1_cuda(normed, normed_q8, sub_m * Q4E_H_STREAM_TOTAL, stream);
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_down_inject_kernel");
        if (!pso) return;
        const bool do_inj = (inject_bf16 != nullptr && gates_save != nullptr);
        Q4eGrDownParamsH p{hc_is_q8_0 ? 1u : 0u, do_inj ? 1u : 0u};
        const int n_rows = do_inj ? (Q4E_H_HC_RANK + Q4E_H_N_STREAMS) : Q4E_H_HC_RANK;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, down_bf16, 0);
        q4e_bind_buf(ctx, enc, inject_bf16, 1);
        q4e_bind_buf(ctx, enc, normed, 2);
        q4e_bind_buf(ctx, enc, normed_q8, 3);
        q4e_bind_buf(ctx, enc, h, 4);
        q4e_bind_buf(ctx, enc, gates_save, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, sub_m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_up_mean_q8_1_kernel");
        if (!pso) return;
        Q4eGrUpParamsH p{hc_is_q8_0 ? 1u : 0u, q8_sub != nullptr ? 1u : 0u, (q8_sub != nullptr && q8_peer_sub != nullptr) ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, up_bf16, 0);
        q4e_bind_buf(ctx, enc, h, 1);
        q4e_bind_buf(ctx, enc, normed, 2);
        q4e_bind_buf(ctx, enc, x_sub, 3);
        q4e_bind_buf(ctx, enc, q8_sub, 4);
        q4e_bind_buf(ctx, enc, q8_peer_sub, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 32, sub_m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

} // anonymous namespace

// ============================================================================
// Public `qwen4_*` Host API (43 Functions)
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
    return (size_t)(n_cols / 32) * 36;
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
    int32_t ggml_type,
    const void* W,
    const float* x_f32,
    const void* x_q8_1,
    float* y,
    int M,
    int n_rows,
    int n_cols,
    cudaStream_t stream,
    bool reuse_x_bf16)
{
    (void)reuse_x_bf16;
    moecher::qwen4::qf4_project_batchM_cuda(ggml_type, W, x_f32, x_q8_1, y, M, n_rows, n_cols, stream);
}

void qwen4_embed_to_hc_cuda(
    int32_t embd_type,
    const void* token_embd,
    int token_id,
    float* d_R,
    int n_embd,
    int n_streams,
    cudaStream_t stream)
{
    const size_t rb = qwen4_ggml_row_bytes(embd_type, n_embd);
    const uint8_t* row_ptr = (const uint8_t*)token_embd + (size_t)token_id * rb;
    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(embd_type, row_ptr, rb, nullptr, nullptr, 0, 0, d_R, 1, n_embd, n_streams, stream);
}

void qwen4_embed_to_hc_batchM_cuda(
    int32_t embd_type,
    const void* token_embd,
    const int32_t* d_token_ids,
    int M,
    float* d_R,
    int n_embd,
    int n_streams,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const size_t rb = qwen4_ggml_row_bytes(embd_type, n_embd);
    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(embd_type, token_embd, rb, d_token_ids, nullptr, 0, 0, d_R, M, n_embd, n_streams, stream);
}

void qwen4_vec_to_hc_cuda(
    const float* d_embd,
    float* d_R,
    int n_embd,
    int n_streams,
    cudaStream_t stream)
{
    qwen4_embed_to_hc_cuda(QWEN4_GGML_TYPE_F32, d_embd, 0, d_R, n_embd, n_streams, stream);
}

void qwen4_gr_read_cuda(
    float* R,
    const float* norm_w,
    const uint16_t* down_bf16,
    const uint16_t* up_bf16,
    float* x_out,
    float* tmp_buf,
    float eps,
    cudaStream_t stream,
    const uint16_t* inject_bf16,
    void* x_q8_1_out,
    const float* prev_sub_out,
    bool pre_normed,
    void* x_q8_1_peer_out,
    bool hc_is_q8_0)
{
    float* gates_save = (inject_bf16 != nullptr) ? (R + Q4E_H_STREAM_TOTAL) : nullptr;
    const float* prev_gates = (prev_sub_out != nullptr) ? (R + Q4E_H_STREAM_TOTAL) : nullptr;
    q4e_dispatch_gr_read_sub(
        R, norm_w, down_bf16, up_bf16, x_out, 1, tmp_buf, eps, stream,
        inject_bf16, x_q8_1_out, prev_sub_out, prev_gates, gates_save,
        pre_normed, x_q8_1_peer_out, hc_is_q8_0);
}

void qwen4_gr_read_batchM_cuda(
    float* R,
    const float* norm_w,
    const uint16_t* down_bf16,
    const uint16_t* up_bf16,
    float* x_out,
    int M,
    float* tmp_buf,
    float eps,
    cudaStream_t stream,
    const uint16_t* inject_bf16,
    void* x_q8_1_out,
    const float* prev_sub_out,
    bool hc_is_q8_0)
{
    if (M <= 0) return;
    if (M == 1) {
        qwen4_gr_read_cuda(R, norm_w, down_bf16, up_bf16, x_out, tmp_buf, eps, stream, inject_bf16, x_q8_1_out, prev_sub_out, false, nullptr, hc_is_q8_0);
        return;
    }

    float* gates_save_base       = (inject_bf16 != nullptr) ? (R + (size_t)M * Q4E_H_STREAM_TOTAL) : nullptr;
    const float* prev_gates_base = (prev_sub_out != nullptr) ? (R + (size_t)M * Q4E_H_STREAM_TOTAL) : nullptr;

    for (int m0 = 0; m0 < M; m0 += 1032) {
        const int sub_m         = std::min(M - m0, 1032);
        float* R_sub            = R + (size_t)m0 * Q4E_H_STREAM_TOTAL;
        float* x_sub            = x_out + (size_t)m0 * Q4E_H_N_EMBD;
        void* q8_sub            = (x_q8_1_out != nullptr) ? ((uint8_t*)x_q8_1_out + (size_t)m0 * 2880) : nullptr;
        const float* prev_sub   = (prev_sub_out != nullptr) ? (prev_sub_out + (size_t)m0 * Q4E_H_N_EMBD) : nullptr;
        float* gates_save       = (gates_save_base != nullptr) ? (gates_save_base + (size_t)m0 * Q4E_H_N_STREAMS) : nullptr;
        const float* prev_gates = (prev_gates_base != nullptr) ? (prev_gates_base + (size_t)m0 * Q4E_H_N_STREAMS) : nullptr;

        q4e_dispatch_gr_read_sub(
            R_sub, norm_w, down_bf16, up_bf16, x_sub, sub_m, tmp_buf, eps, stream,
            inject_bf16, q8_sub, prev_sub, prev_gates, gates_save,
            false, nullptr, hc_is_q8_0);
    }
}

void qwen4_gr_write_batchM_cuda(float* R, const float* sub_out, int M, cudaStream_t stream) {
    if (M <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_apply_write_kernel");
    if (!pso) return;

    const float* gates = R + (size_t)M * Q4E_H_STREAM_TOTAL;
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, R, 0);
    q4e_bind_buf(ctx, enc, sub_out, 1);
    q4e_bind_buf(ctx, enc, gates, 2);
    [enc dispatchThreadgroups:MTLSizeMake(3, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qwen4_gr_write_cuda(
    float* R,
    const float* norm_w,
    const uint16_t* inject_bf16,
    const float* sub_out,
    float* tmp_buf,
    float eps,
    cudaStream_t stream,
    bool precomputed_gates)
{
    if (precomputed_gates) {
        qwen4_gr_write_batchM_cuda(R, sub_out, 1, stream);
        return;
    }
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_stream_rmsnorm_kernel");
        if (!pso) return;
        Q4eGrNormParamsH p{eps, 0u, 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R, 0);
        q4e_bind_buf(ctx, enc, norm_w, 1);
        q4e_bind_buf(ctx, enc, tmp_buf, 2);
        q4e_bind_buf(ctx, enc, nullptr, 3);
        q4e_bind_buf(ctx, enc, nullptr, 4);
        q4e_bind_buf(ctx, enc, nullptr, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gr_inject_and_write_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, inject_bf16, 0);
        q4e_bind_buf(ctx, enc, tmp_buf, 1);
        q4e_bind_buf(ctx, enc, sub_out, 2);
        q4e_bind_buf(ctx, enc, R, 3);
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void qwen4_ple_iq4nl_dequant_cuda(const void* src16_iq4nl, float* dst_f32, cudaStream_t stream, void* dst_q8_1) {
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_iq4nl_dequant_kernel");
    if (!pso) return;

    uint32_t has_q8 = (dst_q8_1 != nullptr) ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, src16_iq4nl, 0);
    q4e_bind_buf(ctx, enc, dst_f32, 1);
    q4e_bind_buf(ctx, enc, dst_q8_1, 2);
    [enc setBytes:&has_q8 length:sizeof(uint32_t) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qwen4_ple_forward_cuda(
    float* R,
    const float* ple_norm_q,
    const float* ple_norm_k,
    const float* ple_norm_c,
    const void* ple_key,
    int32_t ple_key_type,
    const void* ple_val,
    int32_t ple_val_type,
    const uint16_t* ple_conv_f16,
    const float* emb_flat,
    float* conv_state,
    float* scratch,
    void* q8_scratch,
    float eps,
    cudaStream_t stream)
{
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    float* key_out = scratch;
    float* val_out = key_out + Q4E_H_STREAM_TOTAL;
    float* gated   = val_out + Q4E_H_N_EMBD;
    float* normd   = gated   + Q4E_H_STREAM_TOTAL;

    qwen4_project_cuda(ple_key_type, ple_key, emb_flat, q8_scratch, key_out, Q4E_H_STREAM_TOTAL, Q4E_H_N_EMBD, stream);
    qwen4_project_cuda(ple_val_type, ple_val, emb_flat, q8_scratch, val_out, Q4E_H_N_EMBD, Q4E_H_N_EMBD, stream);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_gate_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R, 0);
        q4e_bind_buf(ctx, enc, key_out, 1);
        q4e_bind_buf(ctx, enc, val_out, 2);
        q4e_bind_buf(ctx, enc, ple_norm_k, 3);
        q4e_bind_buf(ctx, enc, ple_norm_q, 4);
        q4e_bind_buf(ctx, enc, ple_norm_c, 5);
        q4e_bind_buf(ctx, enc, gated, 6);
        q4e_bind_buf(ctx, enc, normd, 7);
        [enc setBytes:&eps length:sizeof(float) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_conv_update_kernel");
        if (!pso) return;
        Q4ePleConvParamsH p{1, 0u, 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R, 0);
        q4e_bind_buf(ctx, enc, gated, 1);
        q4e_bind_buf(ctx, enc, normd, 2);
        q4e_bind_buf(ctx, enc, ple_conv_f16, 3);
        q4e_bind_buf(ctx, enc, conv_state, 4);
        q4e_bind_buf(ctx, enc, nullptr, 5);
        q4e_bind_buf(ctx, enc, nullptr, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((Q4E_H_STREAM_TOTAL + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void qwen4_ple_forward_batchM_cuda(
    float* R,
    const float* ple_norm_q,
    const float* ple_norm_k,
    const float* ple_norm_c,
    const void* ple_key,
    int32_t ple_key_type,
    const void* ple_val,
    int32_t ple_val_type,
    const uint16_t* ple_conv_f16,
    const void* d_ple_rows_iq4nl,
    float* emb_flat,
    float* conv_state,
    int M,
    float* scratch,
    void* q8_scratch,
    float eps,
    cudaStream_t stream,
    float* d_ckpt_ple_conv,
    float* d_save_ple_normd)
{
    if (M <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    float* key_out = scratch;
    float* val_out = key_out + (size_t)M * Q4E_H_STREAM_TOTAL;
    float* gated   = val_out + (size_t)M * Q4E_H_N_EMBD;
    float* normd   = gated   + (size_t)M * Q4E_H_STREAM_TOTAL;
    float* emb_buf = (M <= 64 && emb_flat != nullptr) ? emb_flat : normd;

    const bool need_q8 = (!q4e_is_fp_type(ple_key_type) || !q4e_is_fp_type(ple_val_type)) && (q8_scratch != nullptr);
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_iq4nl_dequant_kernel");
        if (!pso) return;
        uint32_t has_q8 = need_q8 ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, d_ple_rows_iq4nl, 0);
        q4e_bind_buf(ctx, enc, emb_buf, 1);
        q4e_bind_buf(ctx, enc, need_q8 ? q8_scratch : nullptr, 2);
        [enc setBytes:&has_q8 length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((size_t)M * (Q4E_H_N_EMBD / 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qwen4_project_batchM_cuda(ple_key_type, ple_key, emb_buf, q8_scratch, key_out, M, Q4E_H_STREAM_TOTAL, Q4E_H_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(ple_val_type, ple_val, emb_buf, q8_scratch, val_out, M, Q4E_H_N_EMBD, Q4E_H_N_EMBD, stream, false);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_gate_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R, 0);
        q4e_bind_buf(ctx, enc, key_out, 1);
        q4e_bind_buf(ctx, enc, val_out, 2);
        q4e_bind_buf(ctx, enc, ple_norm_k, 3);
        q4e_bind_buf(ctx, enc, ple_norm_q, 4);
        q4e_bind_buf(ctx, enc, ple_norm_c, 5);
        q4e_bind_buf(ctx, enc, gated, 6);
        q4e_bind_buf(ctx, enc, normd, 7);
        [enc setBytes:&eps length:sizeof(float) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_ple_conv_update_kernel");
        if (!pso) return;
        Q4ePleConvParamsH p{M, d_ckpt_ple_conv != nullptr ? 1u : 0u, d_save_ple_normd != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, R, 0);
        q4e_bind_buf(ctx, enc, gated, 1);
        q4e_bind_buf(ctx, enc, normd, 2);
        q4e_bind_buf(ctx, enc, ple_conv_f16, 3);
        q4e_bind_buf(ctx, enc, conv_state, 4);
        q4e_bind_buf(ctx, enc, d_ckpt_ple_conv, 5);
        q4e_bind_buf(ctx, enc, d_save_ple_normd, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((Q4E_H_STREAM_TOTAL + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void qwen4_gdn_prefill_batchM_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_gate, int32_t gate_type,
    const uint16_t* w_alpha_bf16,
    const uint16_t* w_beta_bf16,
    const float* w_conv_f32,
    const float* ssm_a_f32,
    const float* dt_bias_f32,
    const float* ssm_norm_f32,
    const void* w_out, int32_t out_type,
    float* conv_state,
    float* ssm_state,
    int M,
    float* y_out,
    float* scratch,
    void* q8_scratch,
    float eps,
    cudaStream_t stream,
    float* d_ckpt_conv,
    float* d_save_qkv_raw,
    float* d_ckpt_ssm,
    float* d_save_qkv_conv,
    float* d_save_gate,
    float* d_save_beta)
{
    if (M <= 0) return;
    if (M > 1032) {
        for (int m0 = 0; m0 < M; m0 += 1032) {
            const int sub_m = std::min(M - m0, 1032);
            qwen4_gdn_prefill_batchM_cuda(
                x_f32 + (size_t)m0 * Q4E_H_N_EMBD,
                (x_q8_1 != nullptr) ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr,
                w_qkv, qkv_type, w_gate, gate_type, w_alpha_bf16, w_beta_bf16,
                w_conv_f32, ssm_a_f32, dt_bias_f32, ssm_norm_f32, w_out, out_type,
                conv_state, ssm_state, sub_m,
                y_out + (size_t)m0 * Q4E_H_N_EMBD,
                scratch, q8_scratch, eps, stream);
        }
        return;
    }

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    float* qkv     = scratch;
    float* z       = qkv + (size_t)M * Q4E_H_GDN_QKV_DIM;
    float* gate    = (d_save_gate != nullptr) ? d_save_gate : (z + (size_t)M * Q4E_H_GDN_V_DIM);
    float* beta    = (d_save_beta != nullptr) ? d_save_beta : (gate + (size_t)M * Q4E_H_GDN_N_V_HEAD);
    float* out_buf = z + (size_t)M * (Q4E_H_GDN_V_DIM + 2 * Q4E_H_GDN_N_V_HEAD);

    qwen4_project_batchM_cuda(qkv_type,  w_qkv,  x_f32, x_q8_1, qkv, M, Q4E_H_GDN_QKV_DIM, Q4E_H_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(gate_type, w_gate, x_f32, x_q8_1, z,   M, Q4E_H_GDN_V_DIM,   Q4E_H_N_EMBD, stream, false);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gdn_alpha_beta_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, w_alpha_bf16, 0);
        q4e_bind_buf(ctx, enc, w_beta_bf16, 1);
        q4e_bind_buf(ctx, enc, x_f32, 2);
        q4e_bind_buf(ctx, enc, ssm_a_f32, 3);
        q4e_bind_buf(ctx, enc, dt_bias_f32, 4);
        q4e_bind_buf(ctx, enc, gate, 5);
        q4e_bind_buf(ctx, enc, beta, 6);
        [enc dispatchThreadgroups:MTLSizeMake(6, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gdn_conv_silu_batchM_kernel");
        if (!pso) return;
        Q4eGdnConvParamsH p{
            M, eps,
            d_ckpt_conv != nullptr ? 1u : 0u,
            d_save_qkv_raw != nullptr ? 1u : 0u,
            d_save_qkv_conv != nullptr ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, conv_state, 0);
        q4e_bind_buf(ctx, enc, qkv, 1);
        q4e_bind_buf(ctx, enc, w_conv_f32, 2);
        q4e_bind_buf(ctx, enc, qkv, 3);
        q4e_bind_buf(ctx, enc, d_ckpt_conv, 4);
        q4e_bind_buf(ctx, enc, d_save_qkv_raw, 5);
        q4e_bind_buf(ctx, enc, d_save_qkv_conv, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_GDN_QKV_DIM / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gdn_recurrence_warp_batchM_kernel");
        if (!pso) return;
        Q4eGdnRecParamsH p{M, d_ckpt_ssm != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, ssm_state, 0);
        q4e_bind_buf(ctx, enc, qkv, 1);
        q4e_bind_buf(ctx, enc, gate, 2);
        q4e_bind_buf(ctx, enc, beta, 3);
        q4e_bind_buf(ctx, enc, out_buf, 4);
        q4e_bind_buf(ctx, enc, d_ckpt_ssm, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_GDN_N_V_HEAD * 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const bool quant_out = !q4e_is_fp_type(out_type) && (q8_scratch != nullptr);
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_gdn_head_rmsnorm_gate_q8_1_kernel");
        if (!pso) return;
        Q4eGdnOutNormParamsH p{eps, quant_out ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, out_buf, 0);
        q4e_bind_buf(ctx, enc, ssm_norm_f32, 1);
        q4e_bind_buf(ctx, enc, z, 2);
        q4e_bind_buf(ctx, enc, quant_out ? q8_scratch : nullptr, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_GDN_N_V_HEAD, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qwen4_project_batchM_cuda(out_type, w_out, z, quant_out ? q8_scratch : nullptr, y_out, M, Q4E_H_N_EMBD, Q4E_H_GDN_V_DIM, stream, false);
}

void qwen4_gdn_decode_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_qkv, int32_t qkv_type,
    const void* w_gate, int32_t gate_type,
    const uint16_t* w_alpha_bf16,
    const uint16_t* w_beta_bf16,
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
    float eps,
    cudaStream_t stream)
{
    qwen4_gdn_prefill_batchM_cuda(
        x_f32, x_q8_1, w_qkv, qkv_type, w_gate, gate_type,
        w_alpha_bf16, w_beta_bf16, w_conv_f32, ssm_a_f32, dt_bias_f32, ssm_norm_f32,
        w_out, out_type, conv_state, ssm_state, 1, y_out, scratch, q8_scratch, eps, stream);
}

void qwen4_qsa_decode_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_k_bf16,
    const uint16_t* w_idx_q_bf16,
    const float* idx_k_norm_f32,
    const float* idx_q_norm_f32,
    uint16_t* k_cache,
    uint16_t* v_cache,
    float* idx_pooled,
    float* idx_tail,
    float* idx_dead,
    int pos,
    int max_seq_len,
    float* y_out,
    float* scratch,
    int32_t* d_sel_indices,
    void* q8_scratch,
    float eps,
    cudaStream_t stream,
    const int32_t* d_pos_ptr,
    int graph_bucket_max_n_kv)
{
    (void)max_seq_len;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    constexpr int Q_GATE_DIM = Q4E_H_QSA_N_HEAD * 2 * Q4E_H_QSA_HEAD_DIM; // 12288
    constexpr int Q_DIM      = Q4E_H_QSA_N_HEAD * Q4E_H_QSA_HEAD_DIM;     // 6144
    constexpr int KV_DIM     = Q4E_H_QSA_N_KV * Q4E_H_QSA_HEAD_DIM;       // 512
    constexpr int IDX_Q_DIM  = Q4E_H_QSA_IDX_HEADS * Q4E_H_QSA_IDX_DIM;   // 512

    float* q_gate       = scratch;
    float* q            = q_gate + Q_GATE_DIM;
    float* gate         = q + Q_DIM;
    float* k_cur        = gate + Q_DIM;
    float* v_cur        = k_cur + KV_DIM;
    float* attn_gated   = v_cur + KV_DIM;
    float* q_idx        = attn_gated + Q_DIM;
    float* idx_raw      = q_idx + IDX_Q_DIM;
    float* block_scores = idx_raw + Q4E_H_QSA_IDX_DIM;

    const int n_kv = (d_pos_ptr != nullptr && graph_bucket_max_n_kv > 0) ? graph_bucket_max_n_kv : (pos + 1);
    const bool need_idx_q = (n_kv > Q4E_H_QSA_SPARSE_THRESH) && (w_idx_q_bf16 != nullptr) && (d_sel_indices != nullptr);

    qwen4_project_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, Q_GATE_DIM, Q4E_H_N_EMBD, stream);
    qwen4_project_cuda(k_type, w_k, x_f32, x_q8_1, k_cur,  KV_DIM,     Q4E_H_N_EMBD, stream);
    qwen4_project_cuda(v_type, w_v, x_f32, x_q8_1, v_cur,  KV_DIM,     Q4E_H_N_EMBD, stream);
    qwen4_bf16_gemv_cuda(w_idx_k_bf16, x_f32, idx_raw, Q4E_H_QSA_IDX_DIM, Q4E_H_N_EMBD, stream);
    if (need_idx_q) {
        qwen4_bf16_gemv_cuda(w_idx_q_bf16, x_f32, q_idx, IDX_Q_DIM, Q4E_H_N_EMBD, stream);
    }

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_prep_qkv_idx_kernel");
        if (!pso) return;
        Q4eQsaPrepParamsH pp{pos, 1, eps, d_pos_ptr != nullptr ? 1u : 0u, need_idx_q ? 1u : 0u, 0u, 0u};
        const int n_prep_blocks = need_idx_q ? 31 : 27;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q_gate, 0);
        q4e_bind_buf(ctx, enc, q_norm_f32, 1);
        q4e_bind_buf(ctx, enc, q, 2);
        q4e_bind_buf(ctx, enc, gate, 3);
        q4e_bind_buf(ctx, enc, k_cur, 4);
        q4e_bind_buf(ctx, enc, v_cur, 5);
        q4e_bind_buf(ctx, enc, k_norm_f32, 6);
        q4e_bind_buf(ctx, enc, k_cache, 7);
        q4e_bind_buf(ctx, enc, v_cache, 8);
        q4e_bind_buf(ctx, enc, idx_raw, 9);
        q4e_bind_buf(ctx, enc, idx_k_norm_f32, 10);
        q4e_bind_buf(ctx, enc, idx_pooled, 11);
        q4e_bind_buf(ctx, enc, idx_tail, 12);
        q4e_bind_buf(ctx, enc, idx_dead, 13);
        q4e_bind_buf(ctx, enc, need_idx_q ? q_idx : nullptr, 14);
        q4e_bind_buf(ctx, enc, idx_q_norm_f32, 15);
        q4e_bind_buf(ctx, enc, d_pos_ptr, 16);
        q4e_bind_buf(ctx, enc, nullptr, 17);
        q4e_bind_buf(ctx, enc, nullptr, 18);
        [enc setBytes:&pp length:sizeof(pp) atIndex:19];
        [enc dispatchThreadgroups:MTLSizeMake(n_prep_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (need_idx_q) {
        const int n_blocks = (n_kv + Q4E_H_QSA_IDX_BLOCK - 1) / Q4E_H_QSA_IDX_BLOCK;
        Q4eQsaScoreParamsH sp{n_kv, n_blocks, Q4E_H_QSA_MAX_SEL, d_pos_ptr != nullptr ? 1u : 0u};
        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_indexer_score_blocks_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, idx_pooled, 0);
            q4e_bind_buf(ctx, enc, q_idx, 1);
            q4e_bind_buf(ctx, enc, block_scores, 2);
            q4e_bind_buf(ctx, enc, d_pos_ptr, 3);
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_blocks + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_indexer_select_topk_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, block_scores, 0);
            q4e_bind_buf(ctx, enc, d_sel_indices, 1);
            q4e_bind_buf(ctx, enc, d_pos_ptr, 2);
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }

    const bool quant_out = !q4e_is_fp_type(out_type) && (q8_scratch != nullptr);
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_flash_attn_gate_q8_1_kernel");
        if (!pso) return;
        Q4eQsaAttnParamsH ap{
            pos,
            need_idx_q ? Q4E_H_QSA_MAX_SEL : n_kv,
            need_idx_q ? 1u : 0u,
            d_pos_ptr != nullptr ? 1u : 0u,
            quant_out ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q, 0);
        q4e_bind_buf(ctx, enc, gate, 1);
        q4e_bind_buf(ctx, enc, k_cache, 2);
        q4e_bind_buf(ctx, enc, v_cache, 3);
        q4e_bind_buf(ctx, enc, need_idx_q ? d_sel_indices : nullptr, 4);
        q4e_bind_buf(ctx, enc, d_pos_ptr, 5);
        q4e_bind_buf(ctx, enc, attn_gated, 6);
        q4e_bind_buf(ctx, enc, quant_out ? q8_scratch : nullptr, 7);
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_QSA_N_HEAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    qwen4_project_cuda(out_type, w_out, attn_gated, quant_out ? q8_scratch : nullptr, y_out, Q4E_H_N_EMBD, Q_DIM, stream);
}

void qwen4_qsa_prefill_batchM_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_q, int32_t q_type,
    const void* w_k, int32_t k_type,
    const void* w_v, int32_t v_type,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const void* w_out, int32_t out_type,
    const uint16_t* w_idx_k_bf16,
    const uint16_t* w_idx_q_bf16,
    const float* idx_k_norm_f32,
    const float* idx_q_norm_f32,
    uint16_t* k_cache,
    uint16_t* v_cache,
    float* idx_pooled,
    float* idx_tail,
    float* idx_dead,
    int pos_start,
    int M,
    int max_seq_len,
    float* y_out,
    float* scratch,
    int32_t* d_sel_indices,
    void* q8_scratch,
    float eps,
    cudaStream_t stream,
    float* d_ckpt_idx_tail,
    float* d_save_idx_raw)
{
    if (M <= 0) return;
    if (M == 1 && d_ckpt_idx_tail == nullptr && d_save_idx_raw == nullptr) {
        qwen4_qsa_decode_cuda(
            x_f32, x_q8_1, w_q, q_type, w_k, k_type, w_v, v_type, q_norm_f32, k_norm_f32,
            w_out, out_type, w_idx_k_bf16, w_idx_q_bf16, idx_k_norm_f32, idx_q_norm_f32,
            k_cache, v_cache, idx_pooled, idx_tail, idx_dead, pos_start, max_seq_len,
            y_out, scratch, d_sel_indices, q8_scratch, eps, stream);
        return;
    }
    if (M > 1032) {
        for (int m0 = 0; m0 < M; m0 += 1032) {
            const int sub_m = std::min(M - m0, 1032);
            qwen4_qsa_prefill_batchM_cuda(
                x_f32 + (size_t)m0 * Q4E_H_N_EMBD,
                (x_q8_1 != nullptr) ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr,
                w_q, q_type, w_k, k_type, w_v, v_type, q_norm_f32, k_norm_f32,
                w_out, out_type, w_idx_k_bf16, w_idx_q_bf16, idx_k_norm_f32, idx_q_norm_f32,
                k_cache, v_cache, idx_pooled, idx_tail, idx_dead,
                pos_start + m0, sub_m, max_seq_len,
                y_out + (size_t)m0 * Q4E_H_N_EMBD,
                scratch, d_sel_indices, q8_scratch, eps, stream);
        }
        return;
    }

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    constexpr int Q_GATE_DIM = Q4E_H_QSA_N_HEAD * 2 * Q4E_H_QSA_HEAD_DIM; // 12288
    constexpr int Q_DIM      = Q4E_H_QSA_N_HEAD * Q4E_H_QSA_HEAD_DIM;     // 6144
    constexpr int KV_DIM     = Q4E_H_QSA_N_KV * Q4E_H_QSA_HEAD_DIM;       // 512
    constexpr int IDX_Q_DIM  = Q4E_H_QSA_IDX_HEADS * Q4E_H_QSA_IDX_DIM;   // 512

    float* q_gate       = scratch;
    float* k_cur        = q_gate + (size_t)M * Q_GATE_DIM;
    float* v_cur        = k_cur  + (size_t)M * KV_DIM;
    float* idx_raw      = v_cur  + (size_t)M * KV_DIM;
    float* q            = idx_raw + (size_t)M * Q4E_H_QSA_IDX_DIM;
    float* gate         = q + (size_t)M * Q_DIM;
    float* attn_gated   = scratch; // Lifetime-partitioned: reuses q_gate after prep!
    float* q_idx        = attn_gated + (size_t)M * Q_DIM;
    float* block_scores = q_idx + (size_t)M * IDX_Q_DIM;

    qwen4_project_batchM_cuda(q_type, w_q, x_f32, x_q8_1, q_gate, M, Q_GATE_DIM, Q4E_H_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(k_type, w_k, x_f32, x_q8_1, k_cur,  M, KV_DIM,     Q4E_H_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(v_type, w_v, x_f32, x_q8_1, v_cur,  M, KV_DIM,     Q4E_H_N_EMBD, stream, false);
    qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, w_idx_k_bf16, x_f32, nullptr, idx_raw, M, Q4E_H_QSA_IDX_DIM, Q4E_H_N_EMBD, stream, false);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_prep_qkv_idx_kernel");
        if (!pso) return;
        Q4eQsaPrepParamsH pp{
            pos_start, M, eps, 0u, 0u,
            d_ckpt_idx_tail != nullptr ? 1u : 0u,
            d_save_idx_raw != nullptr ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q_gate, 0);
        q4e_bind_buf(ctx, enc, q_norm_f32, 1);
        q4e_bind_buf(ctx, enc, q, 2);
        q4e_bind_buf(ctx, enc, gate, 3);
        q4e_bind_buf(ctx, enc, k_cur, 4);
        q4e_bind_buf(ctx, enc, v_cur, 5);
        q4e_bind_buf(ctx, enc, k_norm_f32, 6);
        q4e_bind_buf(ctx, enc, k_cache, 7);
        q4e_bind_buf(ctx, enc, v_cache, 8);
        q4e_bind_buf(ctx, enc, idx_raw, 9);
        q4e_bind_buf(ctx, enc, idx_k_norm_f32, 10);
        q4e_bind_buf(ctx, enc, idx_pooled, 11);
        q4e_bind_buf(ctx, enc, idx_tail, 12);
        q4e_bind_buf(ctx, enc, idx_dead, 13);
        q4e_bind_buf(ctx, enc, nullptr, 14);
        q4e_bind_buf(ctx, enc, nullptr, 15);
        q4e_bind_buf(ctx, enc, nullptr, 16);
        q4e_bind_buf(ctx, enc, d_ckpt_idx_tail, 17);
        q4e_bind_buf(ctx, enc, d_save_idx_raw, 18);
        [enc setBytes:&pp length:sizeof(pp) atIndex:19];
        [enc dispatchThreadgroups:MTLSizeMake(27, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const int m_direct = (pos_start >= Q4E_H_QSA_SPARSE_THRESH)
        ? 0
        : ((pos_start + M <= Q4E_H_QSA_SPARSE_THRESH) ? M : (Q4E_H_QSA_SPARSE_THRESH - pos_start));
    const bool quant_out = !q4e_is_fp_type(out_type) && (q8_scratch != nullptr);

    if (m_direct > 0) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_qsa_flash_attn_gate_q8_1_kernel");
        if (!pso) return;
        Q4eQsaAttnParamsH ap{pos_start, 0, 0u, 0u, quant_out ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q, 0);
        q4e_bind_buf(ctx, enc, gate, 1);
        q4e_bind_buf(ctx, enc, k_cache, 2);
        q4e_bind_buf(ctx, enc, v_cache, 3);
        q4e_bind_buf(ctx, enc, nullptr, 4);
        q4e_bind_buf(ctx, enc, nullptr, 5);
        q4e_bind_buf(ctx, enc, attn_gated, 6);
        q4e_bind_buf(ctx, enc, quant_out ? q8_scratch : nullptr, 7);
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_QSA_N_HEAD, m_direct, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (m_direct < M) {
        const int m_rem = M - m_direct;
        qwen4_project_batchM_cuda(
            QWEN4_GGML_TYPE_BF16, w_idx_q_bf16,
            x_f32 + (size_t)m_direct * Q4E_H_N_EMBD, nullptr,
            q_idx + (size_t)m_direct * IDX_Q_DIM,
            m_rem, IDX_Q_DIM, Q4E_H_N_EMBD, stream, false);

        id<MTLComputePipelineState> pso_pq   = ctx.get_pipeline("q4e_qsa_indexer_prep_q_kernel");
        id<MTLComputePipelineState> pso_sc   = ctx.get_pipeline("q4e_qsa_indexer_score_blocks_kernel");
        id<MTLComputePipelineState> pso_sel  = ctx.get_pipeline("q4e_qsa_indexer_select_topk_kernel");
        id<MTLComputePipelineState> pso_attn = ctx.get_pipeline("q4e_qsa_flash_attn_gate_q8_1_kernel");
        if (!pso_pq || !pso_sc || !pso_sel || !pso_attn) return;

        for (int m = m_direct; m < M; ++m) {
            const int pos      = pos_start + m;
            const int n_kv     = pos + 1;
            const int n_blocks = (n_kv + Q4E_H_QSA_IDX_BLOCK - 1) / Q4E_H_QSA_IDX_BLOCK;
            float* q_m      = q + (size_t)m * Q_DIM;
            float* gate_m   = gate + (size_t)m * Q_DIM;
            float* out_m    = attn_gated + (size_t)m * Q_DIM;
            float* q_idx_m  = q_idx + (size_t)m * IDX_Q_DIM;
            void*  q8_m     = quant_out ? ((uint8_t*)q8_scratch + (size_t)m * qwen4_q8_1_bytes(Q_DIM)) : nullptr;

            {
                Q4eQsaIdxPrepQParamsH pqp{pos, eps};
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_pq];
                q4e_bind_buf(ctx, enc, q_idx_m, 0);
                q4e_bind_buf(ctx, enc, idx_q_norm_f32, 1);
                [enc setBytes:&pqp length:sizeof(pqp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_QSA_IDX_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4E_H_QSA_IDX_DIM, 1, 1)];
                s->end_encoder_and_maybe_commit();
            }
            Q4eQsaScoreParamsH sp{n_kv, n_blocks, Q4E_H_QSA_MAX_SEL, 0u};
            {
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_sc];
                q4e_bind_buf(ctx, enc, idx_pooled, 0);
                q4e_bind_buf(ctx, enc, q_idx_m, 1);
                q4e_bind_buf(ctx, enc, block_scores, 2);
                q4e_bind_buf(ctx, enc, nullptr, 3);
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_blocks + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                s->end_encoder_and_maybe_commit();
            }
            {
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_sel];
                q4e_bind_buf(ctx, enc, block_scores, 0);
                q4e_bind_buf(ctx, enc, d_sel_indices, 1);
                q4e_bind_buf(ctx, enc, nullptr, 2);
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                s->end_encoder_and_maybe_commit();
            }
            {
                Q4eQsaAttnParamsH ap{pos, Q4E_H_QSA_MAX_SEL, 1u, 0u, quant_out ? 1u : 0u};
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_attn];
                q4e_bind_buf(ctx, enc, q_m, 0);
                q4e_bind_buf(ctx, enc, gate_m, 1);
                q4e_bind_buf(ctx, enc, k_cache, 2);
                q4e_bind_buf(ctx, enc, v_cache, 3);
                q4e_bind_buf(ctx, enc, d_sel_indices, 4);
                q4e_bind_buf(ctx, enc, nullptr, 5);
                q4e_bind_buf(ctx, enc, out_m, 6);
                q4e_bind_buf(ctx, enc, q8_m, 7);
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_QSA_N_HEAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                s->end_encoder_and_maybe_commit();
            }
        }
    }

    qwen4_project_batchM_cuda(out_type, w_out, attn_gated, quant_out ? q8_scratch : nullptr, y_out, M, Q4E_H_N_EMBD, Q_DIM, stream, false);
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
    qwen4_bf16_gemv_cuda(gate_inp_bf16, x_f32, scratch_logits, Q4E_H_N_EXPERTS, Q4E_H_N_EMBD, stream);

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_router_top10_batchM_kernel");
    if (!pso) return;

    Q4eRouterParamsH p{
        w_gate_inp_shexp_bf16 != nullptr ? 1u : 0u,
        d_host_top_idx != nullptr ? 1u : 0u,
        d_host_top_w != nullptr ? 1u : 0u,
        0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, scratch_logits, 0);
    q4e_bind_buf(ctx, enc, x_f32, 1);
    q4e_bind_buf(ctx, enc, w_gate_inp_shexp_bf16, 2);
    q4e_bind_buf(ctx, enc, d_top_idx, 3);
    q4e_bind_buf(ctx, enc, d_top_w, 4);
    q4e_bind_buf(ctx, enc, d_host_top_idx, 5);
    q4e_bind_buf(ctx, enc, d_host_top_w, 6);
    q4e_bind_buf(ctx, enc, nullptr, 7);
    q4e_bind_buf(ctx, enc, nullptr, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_BF16, gate_inp_bf16, x_f32, nullptr, scratch_logits, M, Q4E_H_N_EXPERTS, Q4E_H_N_EMBD, stream, false);

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_router_top10_batchM_kernel");
    if (!pso) return;

    Q4eRouterParamsH p{
        0u,
        d_host_top_idx != nullptr ? 1u : 0u,
        d_host_top_w != nullptr ? 1u : 0u,
        (d_x_q8_1 != nullptr && d_host_x_q8_1 != nullptr) ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, scratch_logits, 0);
    q4e_bind_buf(ctx, enc, x_f32, 1);
    q4e_bind_buf(ctx, enc, nullptr, 2);
    q4e_bind_buf(ctx, enc, d_top_idx, 3);
    q4e_bind_buf(ctx, enc, d_top_w, 4);
    q4e_bind_buf(ctx, enc, d_host_top_idx, 5);
    q4e_bind_buf(ctx, enc, d_host_top_w, 6);
    q4e_bind_buf(ctx, enc, d_x_q8_1, 7);
    q4e_bind_buf(ctx, enc, d_host_x_q8_1, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qwen4_shared_expert_batchM_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint16_t* w_gate_inp_shexp_bf16,
    int M,
    float* y_moe,
    float* scratch,
    void* q8_scratch,
    cudaStream_t stream)
{
    if (M <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    for (int m0 = 0; m0 < M; m0 += 2080) {
        const int sub_m    = std::min(M - m0, 2080);
        const float* x_sub = x_f32 + (size_t)m0 * Q4E_H_N_EMBD;
        const void* q8_sub = (x_q8_1 != nullptr) ? ((const uint8_t*)x_q8_1 + (size_t)m0 * 2880) : nullptr;
        float* y_sub       = y_moe + (size_t)m0 * Q4E_H_N_EMBD;
        float* gate_sh     = scratch;
        float* up_sh       = gate_sh + (size_t)sub_m * Q4E_H_MOE_FF_DIM;

        qwen4_project_batchM_cuda(gate_shexp_type, w_gate_shexp, x_sub, q8_sub, gate_sh, sub_m, Q4E_H_MOE_FF_DIM, Q4E_H_N_EMBD, stream, false);
        qwen4_project_batchM_cuda(up_shexp_type,   w_up_shexp,   x_sub, q8_sub, up_sh,   sub_m, Q4E_H_MOE_FF_DIM, Q4E_H_N_EMBD, stream, false);

        const bool quant_down = !q4e_is_fp_type(down_shexp_type) && (q8_scratch != nullptr);
        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_swiglu_q8_1_kernel");
            if (!pso) return;
            uint32_t has_q8 = quant_down ? 1u : 0u;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, gate_sh, 0);
            q4e_bind_buf(ctx, enc, up_sh, 1);
            q4e_bind_buf(ctx, enc, quant_down ? q8_scratch : nullptr, 2);
            [enc setBytes:&has_q8 length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_MOE_FF_DIM / 32, sub_m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(down_shexp_type, w_down_shexp, gate_sh, quant_down ? q8_scratch : nullptr, y_sub, sub_m, Q4E_H_N_EMBD, Q4E_H_MOE_FF_DIM, stream, false);

        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_shared_expert_gate_scale_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, x_sub, 0);
            q4e_bind_buf(ctx, enc, w_gate_inp_shexp_bf16, 1);
            q4e_bind_buf(ctx, enc, y_sub, 2);
            q4e_bind_buf(ctx, enc, y_sub, 3);
            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }
}

void qwen4_shared_expert_cuda(
    const float* x_f32,
    const void* x_q8_1,
    const void* w_gate_shexp, int32_t gate_shexp_type,
    const void* w_up_shexp, int32_t up_shexp_type,
    const void* w_down_shexp, int32_t down_shexp_type,
    const uint16_t* w_gate_inp_shexp_bf16,
    float* y_moe,
    float* scratch,
    void* q8_scratch,
    cudaStream_t stream)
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
    const bool use_staged = (base_vram_exp == nullptr && d_vram_exp_table != nullptr &&
                             d_decode_exp_table != nullptr && d_miss_stage_vram != nullptr && miss_stage_stride > 0);
    const uint8_t* merged_table[Q4E_H_N_EXPERTS];
    const uint8_t* const* table_to_use = d_vram_exp_table;

    if (use_staged) {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = q4e_get_stream(stream);
        q4e_sync_if_pending_gpu_write(ctx, s, d_vram_exp_table);
        q4e_sync_if_pending_gpu_write(ctx, s, d_decode_exp_table);
        for (int e = 0; e < Q4E_H_N_EXPERTS; ++e) {
            merged_table[e] = d_vram_exp_table[e] ? d_vram_exp_table[e] : d_decode_exp_table[e];
        }
        table_to_use = merged_table;
    }

    moecher::qwen4::qf4_moe_shexp_and_l1_decode_cuda(
        q4e_moe_dims(),
        nullptr, x_q8_1,
        w_gate_shexp, gate_shexp_type,
        w_up_shexp,   up_shexp_type,
        w_down_shexp, down_shexp_type,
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    q4e_sync_if_pending_gpu_write(ctx, s, d_miss_ptrs);

    const int nm = std::min(n_gpu_misses, Q4E_H_N_EXPERTS_ACTIVE);
    if (d_vram_exp_table != nullptr) {
        q4e_sync_if_pending_gpu_write(ctx, s, d_vram_exp_table);
        for (int g = 0; g < nm; ++g) {
            const int old_e = d_miss_ptrs->old_eid[g];
            const int new_e = d_miss_ptrs->new_eid[g];
            if (old_e >= 0 && old_e < Q4E_H_N_EXPERTS) d_vram_exp_table[old_e] = nullptr;
            if (new_e >= 0 && new_e < Q4E_H_N_EXPERTS) d_vram_exp_table[new_e] = (uint8_t*)d_miss_ptrs->gate[g];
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
        q4e_moe_dims(),
        nullptr, x_q8_1,
        &qf_ptrs, nm,
        gate_exp_type, up_exp_type, down_exp_type,
        d_down_11, q8_scratch_11, stream, false);
}

void qwen4_moe_accum_gr_write_cuda(
    float* R,
    const float* d_down_11,
    const float* d_top_w,
    const float* d_shexp_gate,
    const float* d_cpu_moe_out,
    cudaStream_t stream,
    const float* next_norm_w,
    float* next_normed,
    float eps)
{
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_moe_accum_gr_write_and_norm_kernel");
    if (!pso) return;

    Q4eMoeAccumNormParamsH p{
        eps,
        d_cpu_moe_out != nullptr ? 1u : 0u,
        (next_norm_w != nullptr && next_normed != nullptr) ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, R, 0);
    q4e_bind_buf(ctx, enc, d_down_11, 1);
    q4e_bind_buf(ctx, enc, d_top_w, 2);
    q4e_bind_buf(ctx, enc, d_shexp_gate, 3);
    q4e_bind_buf(ctx, enc, d_cpu_moe_out, 4);
    q4e_bind_buf(ctx, enc, next_norm_w, 5);
    q4e_bind_buf(ctx, enc, next_normed, 6);
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_STREAMS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    float* gate_all = scratch;
    float* up_all   = gate_all + Q4E_H_N_EXPERTS_ACTIVE * Q4E_H_MOE_FF_DIM;
    float* down_all = up_all   + Q4E_H_N_EXPERTS_ACTIVE * Q4E_H_MOE_FF_DIM;

    if (count_k > 0) {
        const bool use_ptrs = (base_gate == nullptr && d_ptrs != nullptr);
        Q4eRangePtrsH rp{};
        std::vector<id<MTLBuffer>> used_bufs;

        if (use_ptrs) {
            q4e_sync_if_pending_gpu_write(ctx, s, d_ptrs);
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
            const int ck = std::min(count_k, 10 - start_k);
            for (int k = 0; k < ck; ++k) {
                rp.gate[k] = resolve_one(d_ptrs->gate[start_k + k]);
                rp.up[k]   = resolve_one(d_ptrs->up[start_k + k]);
                rp.down[k] = resolve_one(d_ptrs->down[start_k + k]);
            }
        }

        const int32_t* top_idx_range = (d_top_idx != nullptr) ? (d_top_idx + start_k) : nullptr;
        float* down_range = down_all + (size_t)start_k * Q4E_H_N_EMBD;
        uint8_t* q8_range = (uint8_t*)q8_scratch + (size_t)start_k * qwen4_q8_1_bytes(Q4E_H_MOE_FF_DIM);

        Q4eRoutedRangeParamsH p{
            gate_type, (uint64_t)qwen4_ggml_row_bytes(gate_type, Q4E_H_N_EMBD),      (uint64_t)gate_stride_bytes,
            up_type,   (uint64_t)qwen4_ggml_row_bytes(up_type,   Q4E_H_N_EMBD),      (uint64_t)up_stride_bytes,
            down_type, (uint64_t)qwen4_ggml_row_bytes(down_type, Q4E_H_MOE_FF_DIM),  (uint64_t)down_stride_bytes,
            use_ptrs ? 1u : 0u
        };

        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_routed_range_gate_up_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            if (!used_bufs.empty()) [enc useResources:used_bufs.data() count:used_bufs.size() usage:MTLResourceUsageRead];
            q4e_bind_buf(ctx, enc, x_q8_1, 0);
            q4e_bind_buf(ctx, enc, base_gate, 1);
            q4e_bind_buf(ctx, enc, base_up, 2);
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            q4e_bind_buf(ctx, enc, top_idx_range, 4);
            q4e_bind_buf(ctx, enc, q8_range, 5);
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_MOE_FF_DIM / 32, count_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            s->end_encoder_and_maybe_commit();
        }

        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_routed_range_down_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            if (!used_bufs.empty()) [enc useResources:used_bufs.data() count:used_bufs.size() usage:MTLResourceUsageRead];
            q4e_bind_buf(ctx, enc, q8_range, 0);
            q4e_bind_buf(ctx, enc, base_down, 1);
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            q4e_bind_buf(ctx, enc, top_idx_range, 3);
            q4e_bind_buf(ctx, enc, down_range, 4);
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 32, count_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }

    if (do_accum) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_accum_routed10_kernel");
        if (!pso) return;
        const int32_t* d_slot = (d_ptrs != nullptr) ? d_ptrs->slot : nullptr;
        Q4eAccumRoutedParamsH ap{start_k + count_k, d_slot != nullptr ? 1u : 0u, d_cpu_moe_out != nullptr ? 1u : 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, down_all, 0);
        q4e_bind_buf(ctx, enc, d_top_w, 1);
        q4e_bind_buf(ctx, enc, d_slot, 2);
        q4e_bind_buf(ctx, enc, d_cpu_moe_out, 3);
        q4e_bind_buf(ctx, enc, y_moe, 4);
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
        x_q8_1,
        base_gate, gate_stride_bytes, gate_type,
        base_up, up_stride_bytes, up_type,
        base_down, down_stride_bytes, down_type,
        d_ptrs, d_top_idx, d_top_w,
        0, Q4E_H_N_EXPERTS_ACTIVE, true,
        y_moe, scratch, q8_scratch, stream);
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
    cudaStream_t stream,
    int phase)
{
    if (max_tasks <= 0 || !d_tasks) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    const bool use_ptrs = (base_gate == nullptr && d_gate_ptrs != nullptr);
    Q4eResolvedPtrTable gate_tbl, up_tbl, down_tbl;

    if (use_ptrs) {
        int ptr_count = Q4E_H_N_EXPERTS;
        if (d_num_tasks == nullptr) {
            q4e_sync_if_pending_gpu_write(ctx, s, d_tasks);
            int max_id = 0;
            for (int i = 0; i < max_tasks; ++i) {
                if (d_tasks[i].exp_id >= 0) max_id = std::max(max_id, d_tasks[i].exp_id + 1);
            }
            ptr_count = std::max(max_id, 1);
        }
        if (phase != 2) {
            gate_tbl.resolve(ctx, s, d_gate_ptrs, ptr_count);
            up_tbl.resolve(ctx, s, d_up_ptrs, ptr_count);
        }
        if (phase != 1) {
            down_tbl.resolve(ctx, s, d_down_ptrs, ptr_count);
        }
    }

    Q4eMoeTileTasksParamsH p{
        gate_type, (uint64_t)qwen4_ggml_row_bytes(gate_type, Q4E_H_N_EMBD),     (uint64_t)gate_stride_bytes,
        up_type,                                                                (uint64_t)up_stride_bytes,
        down_type, (uint64_t)qwen4_ggml_row_bytes(down_type, Q4E_H_MOE_FF_DIM), (uint64_t)down_stride_bytes,
        use_ptrs ? 1u : 0u,
        d_num_tasks != nullptr ? 1u : 0u
    };

    if (phase != 2) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_moe_tiles_gate_up_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, x_q8_1, 0);
        q4e_bind_buf(ctx, enc, base_gate, 1);
        q4e_bind_buf(ctx, enc, base_up, 2);
        if (use_ptrs) {
            gate_tbl.bind(ctx, enc, 3);
            up_tbl.bind(ctx, enc, 4);
        } else {
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:3];
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:4];
        }
        q4e_bind_buf(ctx, enc, d_tasks, 5);
        q4e_bind_buf(ctx, enc, d_num_tasks, 6);
        q4e_bind_buf(ctx, enc, q8_scratch, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_MOE_FF_DIM / 32, max_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (phase != 1) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_moe_tiles_down_atomic_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q8_scratch, 0);
        q4e_bind_buf(ctx, enc, base_down, 1);
        if (use_ptrs) down_tbl.bind(ctx, enc, 2);
        else          [enc setBuffer:ctx.dummy_buf offset:0 atIndex:2];
        q4e_bind_buf(ctx, enc, d_tasks, 3);
        q4e_bind_buf(ctx, enc, d_num_tasks, 4);
        q4e_bind_buf(ctx, enc, y_moe, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 32, max_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
                base_gate, gate_stride_bytes, gate_type,
                base_up, up_stride_bytes, up_type,
                base_down, down_stride_bytes, down_type,
                d_top_idx + (size_t)m0 * Q4E_H_N_EXPERTS_ACTIVE,
                d_top_w + (size_t)m0 * Q4E_H_N_EXPERTS_ACTIVE,
                sub_m, y_moe + (size_t)m0 * Q4E_H_N_EMBD,
                scratch, q8_scratch, stream);
        }
        return;
    }

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    Qwen4MoETileTask* d_tasks = (Qwen4MoETileTask*)scratch;
    int32_t* d_num_tasks      = (int32_t*)(d_tasks + 1024);
    void* q8_interm           = (void*)(d_num_tasks + 64);

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_build_expert_groups_kernel");
        if (!pso) return;
        uint8_t dummy_mask[4] = {0};
        Q4eBuildGroupsParamsH bp{M, 0u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, d_top_idx, 0);
        q4e_bind_buf(ctx, enc, d_top_w, 1);
        [enc setBytes:dummy_mask length:sizeof(dummy_mask) atIndex:2];
        q4e_bind_buf(ctx, enc, d_tasks, 3);
        q4e_bind_buf(ctx, enc, d_num_tasks, 4);
        [enc setBytes:&bp length:sizeof(bp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const int max_tasks = std::min(640, std::min(256, M * Q4E_H_N_EXPERTS_ACTIVE) + (M * Q4E_H_N_EXPERTS_ACTIVE) / QWEN4_MOE_TILE_M);
    qwen4_routed_experts_tasks_cuda(
        x_q8_1, base_gate, gate_stride_bytes, gate_type, base_up, up_stride_bytes, up_type,
        base_down, down_stride_bytes, down_type, nullptr, nullptr, nullptr,
        d_tasks, d_num_tasks, max_tasks, y_moe, q8_interm, stream);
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
    if (M <= 0 || d_vram_exp_table == nullptr || exact_tasks == 0) return;

    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    q4e_sync_if_pending_gpu_write(ctx, s, d_vram_exp_table);
    if (d_decode_exp_table != nullptr && M <= 64) {
        q4e_sync_if_pending_gpu_write(ctx, s, d_decode_exp_table);
    }

    const void* h_gate_ptrs[Q4E_H_N_EXPERTS];
    const void* h_up_ptrs[Q4E_H_N_EXPERTS];
    const void* h_down_ptrs[Q4E_H_N_EXPERTS];
    uint8_t present_mask[Q4E_H_N_EXPERTS];

    for (int e = 0; e < Q4E_H_N_EXPERTS; ++e) {
        const uint8_t* base = d_vram_exp_table[e];
        if (base == nullptr && M <= 64 && d_decode_exp_table != nullptr) {
            base = d_decode_exp_table[e];
        }
        if (base != nullptr) {
            present_mask[e] = 1;
            h_gate_ptrs[e]  = base;
            h_up_ptrs[e]    = base + gate_exp_bytes;
            h_down_ptrs[e]  = base + gate_exp_bytes + up_exp_bytes;
        } else {
            present_mask[e] = 0;
            h_gate_ptrs[e]  = nullptr;
            h_up_ptrs[e]    = nullptr;
            h_down_ptrs[e]  = nullptr;
        }
    }

    Qwen4MoETileTask* d_tasks = (Qwen4MoETileTask*)scratch;
    int32_t* d_num_tasks      = (int32_t*)(d_tasks + 1520);
    const void** d_gate_dummy = (const void**)(d_num_tasks + 64);
    void* q8_interm           = (void*)(d_gate_dummy + 3 * 256);

    if (phase != 2) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_build_expert_groups_kernel");
        if (!pso) return;
        Q4eBuildGroupsParamsH bp{M, 1u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, d_top_idx, 0);
        q4e_bind_buf(ctx, enc, d_top_w, 1);
        [enc setBytes:present_mask length:sizeof(present_mask) atIndex:2];
        q4e_bind_buf(ctx, enc, d_tasks, 3);
        q4e_bind_buf(ctx, enc, d_num_tasks, 4);
        [enc setBytes:&bp length:sizeof(bp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    const int max_tasks = (exact_tasks > 0)
        ? exact_tasks
        : ((M <= QWEN4_MOE_TILE_M)
            ? std::min(256, M * Q4E_H_N_EXPERTS_ACTIVE)
            : std::min(1520, std::min(256, M * Q4E_H_N_EXPERTS_ACTIVE) + (M * Q4E_H_N_EXPERTS_ACTIVE) / QWEN4_MOE_TILE_M));

    // Note: pass d_num_tasks directly so we never block the host reading *d_num_tasks!
    const int32_t* num_tasks_arg = (exact_tasks > 0) ? nullptr : d_num_tasks;
    Q4eResolvedPtrTable gate_tbl, up_tbl, down_tbl;
    if (phase != 2) {
        gate_tbl.resolve(ctx, s, h_gate_ptrs, Q4E_H_N_EXPERTS);
        up_tbl.resolve(ctx, s, h_up_ptrs, Q4E_H_N_EXPERTS);
    }
    if (phase != 1) {
        down_tbl.resolve(ctx, s, h_down_ptrs, Q4E_H_N_EXPERTS);
    }

    Q4eMoeTileTasksParamsH p{
        gate_type, (uint64_t)qwen4_ggml_row_bytes(gate_type, Q4E_H_N_EMBD),     0ULL,
        up_type,                                                                0ULL,
        down_type, (uint64_t)qwen4_ggml_row_bytes(down_type, Q4E_H_MOE_FF_DIM), 0ULL,
        1u,
        num_tasks_arg != nullptr ? 1u : 0u
    };

    if (phase != 2) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_moe_tiles_gate_up_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, x_q8_1, 0);
        q4e_bind_buf(ctx, enc, nullptr, 1);
        q4e_bind_buf(ctx, enc, nullptr, 2);
        gate_tbl.bind(ctx, enc, 3);
        up_tbl.bind(ctx, enc, 4);
        q4e_bind_buf(ctx, enc, d_tasks, 5);
        q4e_bind_buf(ctx, enc, num_tasks_arg, 6);
        q4e_bind_buf(ctx, enc, q8_interm, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_MOE_FF_DIM / 32, max_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (phase != 1) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_moe_tiles_down_atomic_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, q8_interm, 0);
        q4e_bind_buf(ctx, enc, nullptr, 1);
        down_tbl.bind(ctx, enc, 2);
        q4e_bind_buf(ctx, enc, d_tasks, 3);
        q4e_bind_buf(ctx, enc, num_tasks_arg, 4);
        q4e_bind_buf(ctx, enc, y_moe, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_N_EMBD / 32, max_tasks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void qwen4_argmax_f32_cuda(
    const float* d_logits,
    int vocab_size,
    int mask_id0,
    int mask_id1,
    int32_t* d_out_idx,
    cudaStream_t stream,
    int idx_offset)
{
    if (vocab_size <= 0 || !d_logits || !d_out_idx) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_argmax_f32_masked_kernel");
    if (!pso) return;

    const int rel_mask0 = (mask_id0 >= 0) ? (mask_id0 - idx_offset) : -1;
    const int rel_mask1 = (mask_id1 >= 0) ? (mask_id1 - idx_offset) : -1;
    Q4eArgmaxParamsH p{vocab_size, rel_mask0, rel_mask1, idx_offset};
    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, d_logits, 0);
    q4e_bind_buf(ctx, enc, d_out_idx, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qwen4_add_mapped_batchM_cuda(float* d_dst, const float* d_src_mapped, int n_floats, cudaStream_t stream) {
    if (n_floats <= 0 || !d_dst || !d_src_mapped) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_add_f32_kernel");
    if (!pso) return;

    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, d_dst, 0);
    q4e_bind_buf(ctx, enc, d_src_mapped, 1);
    [enc setBytes:&n_floats length:sizeof(int) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_floats + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
}

void qwen4_capture_dflash_tap_cuda(const float* d_R, uint16_t* d_tap_dst, int M, int tap_slot, cudaStream_t stream) {
    if (M <= 0 || !d_R || !d_tap_dst) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_capture_dflash_tap_kernel");
    if (!pso) return;

    id<MTLComputeCommandEncoder> enc = s->get_encoder();
    [enc setComputePipelineState:pso];
    q4e_bind_buf(ctx, enc, d_R, 0);
    q4e_bind_buf(ctx, enc, d_tap_dst, 1);
    [enc setBytes:&tap_slot length:sizeof(int) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((Q4E_H_N_EMBD + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->end_encoder_and_maybe_commit();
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
    cudaStream_t stream)
{
    if (commit_len <= 0 || commit_len > QWEN4_SPEC_MAX_M) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);
    const MTLResourceUsage rw_usage = MTLResourceUsageRead | MTLResourceUsageWrite;

    if (has_ple && d_ple_conv_state != nullptr && d_ckpt_ple_conv != nullptr && d_save_ple_normd != nullptr) {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_rollback_ple_conv_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, d_ple_conv_state, 0);
        q4e_bind_buf(ctx, enc, d_ckpt_ple_conv, 1);
        q4e_bind_buf(ctx, enc, d_save_ple_normd, 2);
        [enc setBytes:&commit_len length:sizeof(int) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((Q4E_H_STREAM_TOTAL + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (d_gdn_conv_ptrs != nullptr) {
        Q4eResolvedPtrTable tbl;
        tbl.resolve(ctx, s, (const void* const*)d_gdn_conv_ptrs, 36);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_rollback_all_gdn_conv_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        tbl.bind(ctx, enc, 0, rw_usage);
        q4e_bind_buf(ctx, enc, d_ckpt_gdn_conv_all, 1);
        q4e_bind_buf(ctx, enc, d_save_gdn_qkv_raw_all, 2);
        [enc setBytes:&commit_len length:sizeof(int) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((Q4E_H_GDN_QKV_DIM + 255) / 256, 36, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (d_gdn_ssm_ptrs != nullptr) {
        Q4eResolvedPtrTable tbl;
        tbl.resolve(ctx, s, (const void* const*)d_gdn_ssm_ptrs, 36);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_rollback_all_gdn_ssm_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        tbl.bind(ctx, enc, 0, rw_usage);
        q4e_bind_buf(ctx, enc, d_ckpt_gdn_ssm_all, 1);
        q4e_bind_buf(ctx, enc, d_save_gdn_qkv_conv_all, 2);
        q4e_bind_buf(ctx, enc, d_save_gdn_gate_all, 3);
        q4e_bind_buf(ctx, enc, d_save_gdn_beta_all, 4);
        [enc setBytes:&commit_len length:sizeof(int) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4E_H_GDN_N_V_HEAD * 4, 36, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }

    if (d_qsa_tail_ptrs != nullptr) {
        Q4eResolvedPtrTable tbl;
        tbl.resolve(ctx, s, (const void* const*)d_qsa_tail_ptrs, 12);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_rollback_all_qsa_tail_kernel");
        if (!pso) return;
        Q4eRollbackQsaParamsH p{pos_start, commit_len};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        tbl.bind(ctx, enc, 0, rw_usage);
        q4e_bind_buf(ctx, enc, d_ckpt_qsa_tail_all, 1);
        q4e_bind_buf(ctx, enc, d_save_qsa_idx_raw_all, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(12, 1, 1) threadsPerThreadgroup:MTLSizeMake(Q4E_H_QSA_IDX_DIM, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    cudaStream_t stream)
{
    if (M <= 0 || vocab_size <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    if (inv_temp <= 0.0f) {
        float*   part_vals = d_scratch_tmp;
        int32_t* part_ids  = (int32_t*)(part_vals + (size_t)M * 64);
        Q4eTopkLseParamsH p{vocab_size, mask_id0, mask_id1, mask_id2, mask_id3, 0.0f, 1, 0u};

        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_spec_greedy_argmax_stage1_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, d_logits_batch, 0);
            q4e_bind_buf(ctx, enc, part_vals, 1);
            q4e_bind_buf(ctx, enc, part_ids, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_spec_greedy_argmax_stage2_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, part_vals, 0);
            q4e_bind_buf(ctx, enc, part_ids, 1);
            q4e_bind_buf(ctx, enc, d_out_vals, 2);
            q4e_bind_buf(ctx, enc, d_out_ids, 3);
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        return;
    }

    float*   part_vals = d_scratch_tmp;
    int32_t* part_ids  = (int32_t*)(part_vals + (size_t)M * 64 * 16);
    float*   part_max  = (float*)(part_ids + (size_t)M * 64 * 16);
    float*   part_sum  = part_max + (size_t)M * 64;
    const bool do_lse  = (d_out_max != nullptr && d_out_sum_exp != nullptr);
    Q4eTopkLseParamsH p{vocab_size, mask_id0, mask_id1, mask_id2, mask_id3, inv_temp, 64, do_lse ? 1u : 0u};

    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_topk_lse_stage1_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, d_logits_batch, 0);
        q4e_bind_buf(ctx, enc, part_vals, 1);
        q4e_bind_buf(ctx, enc, part_ids, 2);
        q4e_bind_buf(ctx, enc, do_lse ? part_max : nullptr, 3);
        q4e_bind_buf(ctx, enc, do_lse ? part_sum : nullptr, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
    {
        id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_topk_lse_stage2_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        q4e_bind_buf(ctx, enc, part_vals, 0);
        q4e_bind_buf(ctx, enc, part_ids, 1);
        q4e_bind_buf(ctx, enc, do_lse ? part_max : nullptr, 2);
        q4e_bind_buf(ctx, enc, do_lse ? part_sum : nullptr, 3);
        q4e_bind_buf(ctx, enc, d_out_vals, 4);
        q4e_bind_buf(ctx, enc, d_out_ids, 5);
        q4e_bind_buf(ctx, enc, d_out_max, 6);
        q4e_bind_buf(ctx, enc, d_out_sum_exp, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    if (N_toks <= 0) return;
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    constexpr int HIDDEN = 2560;
    constexpr int KV_HEADS = 8;
    constexpr int HEAD_DIM = 128;
    constexpr int KV_DIM = KV_HEADS * HEAD_DIM; // 1024

    for (int m0 = 0; m0 < N_toks; m0 += 64) {
        const int sub_n = std::min(N_toks - m0, 64);
        const uint16_t* taps_sub = d_taps + (size_t)m0 * (5 * HIDDEN);
        float* d_ctx_h  = d_work_f32;
        float* d_kv_tmp = d_ctx_h + (size_t)sub_n * HIDDEN;

        {
            const int total_blks32 = sub_n * ((5 * HIDDEN) / 32);
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_quantize_bf16_to_q8_1_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, taps_sub, 0);
            q4e_bind_buf(ctx, enc, d_work_q8, 1);
            [enc setBytes:&total_blks32 length:sizeof(int) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((total_blks32 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, d_fc_w, nullptr, d_work_q8, d_ctx_h, sub_n, HIDDEN, 5 * HIDDEN, stream, false);

        {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("q4e_dflash2_rmsnorm_2560_q8_1_kernel");
            if (!pso) return;
            Q4eDflashNormParamsH np{eps, 1u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            q4e_bind_buf(ctx, enc, d_ctx_h, 0);
            q4e_bind_buf(ctx, enc, d_hidden_norm_w, 1);
            q4e_bind_buf(ctx, enc, d_ctx_h, 2);
            q4e_bind_buf(ctx, enc, d_work_q8, 3);
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(sub_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        const size_t k_proj_bytes = (size_t)KV_DIM * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, HIDDEN);
        id<MTLComputePipelineState> pso_kv = ctx.get_pipeline("q4e_dflash2_prep_ctx_kv_kernel");
        if (!pso_kv) return;

        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            const auto& lw = h_layers[l];
            const bool contiguous_kv = (lw.d_v_proj == nullptr) ||
                                       ((const uint8_t*)lw.d_v_proj == (const uint8_t*)lw.d_k_proj + k_proj_bytes);
            float* v_ptr = nullptr;
            if (contiguous_kv) {
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_k_proj, d_ctx_h, d_work_q8, d_kv_tmp, sub_n, 2 * KV_DIM, HIDDEN, stream, false);
            } else {
                v_ptr = d_kv_tmp + (size_t)sub_n * KV_DIM;
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_k_proj, d_ctx_h, d_work_q8, d_kv_tmp, sub_n, KV_DIM, HIDDEN, stream, false);
                qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_v_proj, d_ctx_h, d_work_q8, v_ptr,    sub_n, KV_DIM, HIDDEN, stream, false);
            }

            Q4eDflashPrepKvParamsH kp{pos_start + m0, sub_n, eps, contiguous_kv ? 0u : 1u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_kv];
            q4e_bind_buf(ctx, enc, d_kv_tmp, 0);
            q4e_bind_buf(ctx, enc, v_ptr, 1);
            q4e_bind_buf(ctx, enc, lw.d_k_norm, 2);
            q4e_bind_buf(ctx, enc, lw.d_k_cache, 3);
            q4e_bind_buf(ctx, enc, lw.d_v_cache, 4);
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(KV_HEADS, sub_n, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM, 1, 1)];
            s->end_encoder_and_maybe_commit();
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
    auto& ctx = MetalContext::instance();
    MetalStreamObj* s = q4e_get_stream(stream);

    constexpr int B = QWEN4_DFLASH2_BLOCK; // 8
    constexpr int G = QWEN4_DFLASH2_GAMMA; // 7
    constexpr int HIDDEN   = 2560;
    constexpr int KV_HEADS = 8;
    constexpr int HEAD_DIM = 128;
    constexpr int Q_DIM    = 4096;
    constexpr int KV_DIM   = 1024;
    constexpr int QKV_DIM  = 6144;
    constexpr int INTER    = 7680;

    float*    d_h          = d_work_f32;
    float*    d_x_norm     = d_h          + B * HIDDEN;
    float*    d_x_conv     = d_x_norm     + B * HIDDEN;
    float*    d_conv_coef  = d_x_conv     + B * HIDDEN;
    float*    d_buf_a      = d_conv_coef  + B * 640;
    float*    d_buf_b      = d_buf_a      + B * (2 * INTER);
    float*    d_buf_c      = d_buf_b      + B * Q_DIM;
    uint16_t* d_k_blk      = (uint16_t*)(d_buf_c + B * Q_DIM);
    uint16_t* d_v_blk      = d_k_blk      + B * KV_DIM;
    float*    d_pred_hs    = (float*)(d_v_blk + B * KV_DIM);
    float*    d_sel_h      = d_pred_hs    + G * HIDDEN;
    float*    d_part_vals  = d_sel_h      + G * QWEN4_DFLASH2_RANK;
    int32_t*  d_part_ids   = (int32_t*)(d_part_vals + G * 64 * 16);
    float*    d_unary_vals = (float*)(d_part_ids + G * 64 * 16);
    int32_t*  d_cand_ids   = (int32_t*)(d_unary_vals + G * 16);

    // 1. Dequantize [anchor, mask x 7] embeddings -> d_h[8, 2560]
    qwen4_embed_to_hc_cuda(embd_type, d_anchor_embd_row, 0, d_h, HIDDEN, 1, stream);
    qwen4_embed_to_hc_cuda(embd_type, d_mask_embd_row,   0, d_h + HIDDEN, HIDDEN, 7, stream);

    id<MTLComputePipelineState> pso_norm  = ctx.get_pipeline("q4e_dflash2_rmsnorm_2560_q8_1_kernel");
    id<MTLComputePipelineState> pso_conv  = ctx.get_pipeline("q4e_dflash2_grouped_conv_kernel");
    id<MTLComputePipelineState> pso_qkv   = ctx.get_pipeline("q4e_dflash2_prep_block_qkv_kernel");
    id<MTLComputePipelineState> pso_attn  = ctx.get_pipeline("q4e_dflash2_block_attn_q8_1_kernel");
    id<MTLComputePipelineState> pso_swi   = ctx.get_pipeline("q4e_dflash2_swiglu_7680_q8_1_kernel");
    id<MTLComputePipelineState> pso_tk1   = ctx.get_pipeline("q4e_topk_lse_stage1_kernel");
    id<MTLComputePipelineState> pso_tk2   = ctx.get_pipeline("q4e_topk_lse_stage2_kernel");
    id<MTLComputePipelineState> pso_walk  = ctx.get_pipeline("q4e_dflash2_selector_walk_kernel");
    if (!pso_norm || !pso_conv || !pso_qkv || !pso_attn || !pso_swi || !pso_tk1 || !pso_tk2 || !pso_walk) return;

    // 2. 5 DFlash2 Decoder Layers
    {
        Q4eDflashNormParamsH np{eps, 1u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso_norm];
        q4e_bind_buf(ctx, enc, d_h, 0);
        q4e_bind_buf(ctx, enc, h_layers[0].d_input_ln, 1);
        q4e_bind_buf(ctx, enc, d_x_norm, 2);
        q4e_bind_buf(ctx, enc, d_work_q8, 3);
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
        const auto& lw = h_layers[l];

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_attn_conv_proj, d_x_norm, d_work_q8, d_conv_coef, B, 640, HIDDEN, stream, false);
        {
            Q4eDflashConvParamsH cp{0, eps, 0u, 1u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_conv];
            q4e_bind_buf(ctx, enc, d_x_norm, 0);
            q4e_bind_buf(ctx, enc, d_conv_coef, 1);
            q4e_bind_buf(ctx, enc, lw.d_attn_conv_base, 2);
            q4e_bind_buf(ctx, enc, d_x_conv, 3);
            q4e_bind_buf(ctx, enc, nullptr, 4);
            q4e_bind_buf(ctx, enc, nullptr, 5);
            q4e_bind_buf(ctx, enc, d_work_q8, 6);
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_qkv_proj, d_x_conv, d_work_q8, d_buf_a, B, QKV_DIM, HIDDEN, stream, false);
        {
            Q4eDflashPrepKvParamsH qp{pos_start, B, eps, 0u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_qkv];
            q4e_bind_buf(ctx, enc, d_buf_a, 0);
            q4e_bind_buf(ctx, enc, lw.d_q_norm, 1);
            q4e_bind_buf(ctx, enc, lw.d_k_norm, 2);
            q4e_bind_buf(ctx, enc, d_buf_b, 3);
            q4e_bind_buf(ctx, enc, d_k_blk, 4);
            q4e_bind_buf(ctx, enc, d_v_blk, 5);
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(48, B, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_attn];
            q4e_bind_buf(ctx, enc, d_buf_b, 0);
            q4e_bind_buf(ctx, enc, lw.d_k_cache, 1);
            q4e_bind_buf(ctx, enc, lw.d_v_cache, 2);
            q4e_bind_buf(ctx, enc, d_k_blk, 3);
            q4e_bind_buf(ctx, enc, d_v_blk, 4);
            q4e_bind_buf(ctx, enc, d_buf_c, 5);
            q4e_bind_buf(ctx, enc, d_work_q8, 6);
            [enc setBytes:&pos_start length:sizeof(int) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(KV_HEADS, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_o_proj, d_buf_c, d_work_q8, d_buf_a, B, HIDDEN, Q_DIM, stream, false);

        {
            Q4eDflashConvParamsH cp{1, eps, 1u, 1u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_conv];
            q4e_bind_buf(ctx, enc, d_buf_a, 0);
            q4e_bind_buf(ctx, enc, d_conv_coef, 1);
            q4e_bind_buf(ctx, enc, lw.d_attn_conv_base, 2);
            q4e_bind_buf(ctx, enc, d_h, 3);
            q4e_bind_buf(ctx, enc, lw.d_post_attn_ln, 4);
            q4e_bind_buf(ctx, enc, d_x_norm, 5);
            q4e_bind_buf(ctx, enc, d_work_q8, 6);
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_mlp_conv_proj, d_x_norm, d_work_q8, d_conv_coef, B, 640, HIDDEN, stream, false);
        {
            Q4eDflashConvParamsH cp{0, eps, 0u, 1u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_conv];
            q4e_bind_buf(ctx, enc, d_x_norm, 0);
            q4e_bind_buf(ctx, enc, d_conv_coef, 1);
            q4e_bind_buf(ctx, enc, lw.d_mlp_conv_base, 2);
            q4e_bind_buf(ctx, enc, d_x_conv, 3);
            q4e_bind_buf(ctx, enc, nullptr, 4);
            q4e_bind_buf(ctx, enc, nullptr, 5);
            q4e_bind_buf(ctx, enc, d_work_q8, 6);
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }

        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_gate_up_proj, d_x_conv, d_work_q8, d_buf_a, B, 2 * INTER, HIDDEN, stream, false);
        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_swi];
            q4e_bind_buf(ctx, enc, d_buf_a, 0);
            q4e_bind_buf(ctx, enc, d_work_q8, 1);
            [enc dispatchThreadgroups:MTLSizeMake(INTER / 32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, lw.d_down_proj, nullptr, d_work_q8, d_buf_b, B, HIDDEN, INTER, stream, false);

        const float* next_ln = (l + 1 < QWEN4_DFLASH2_LAYERS) ? h_layers[l + 1].d_input_ln : nullptr;
        {
            Q4eDflashConvParamsH cp{1, eps, next_ln != nullptr ? 1u : 0u, next_ln != nullptr ? 1u : 0u};
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_conv];
            q4e_bind_buf(ctx, enc, d_buf_b, 0);
            q4e_bind_buf(ctx, enc, d_conv_coef, 1);
            q4e_bind_buf(ctx, enc, lw.d_mlp_conv_base, 2);
            q4e_bind_buf(ctx, enc, d_h, 3);
            q4e_bind_buf(ctx, enc, next_ln, 4);
            q4e_bind_buf(ctx, enc, next_ln ? d_x_norm : nullptr, 5);
            q4e_bind_buf(ctx, enc, next_ln ? d_work_q8 : nullptr, 6);
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }

    // 3. Final RMSNorm on draft slots 1..eff_g
    const int eff_g = (max_drafts > 0 && max_drafts <= G) ? max_drafts : G;
    {
        Q4eDflashNormParamsH np{eps, 1u};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso_norm];
        q4e_bind_buf(ctx, enc, d_h + HIDDEN, 0);
        q4e_bind_buf(ctx, enc, d_final_norm_w, 1);
        q4e_bind_buf(ctx, enc, d_pred_hs, 2);
        q4e_bind_buf(ctx, enc, d_work_q8, 3);
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(eff_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    // 4. Target LM Head projection + Top-16 candidate extraction
    qwen4_project_batchM_cuda(target_out_type, d_target_out_w, d_pred_hs, d_work_q8, d_logits_work, eff_g, vocab_size, HIDDEN, stream, false);

    Q4eTopkLseParamsH tkp{vocab_size, -1, -1, -1, -1, 0.0f, 16, 0u};
    {
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso_tk1];
        q4e_bind_buf(ctx, enc, d_logits_work, 0);
        q4e_bind_buf(ctx, enc, d_part_vals, 1);
        q4e_bind_buf(ctx, enc, d_part_ids, 2);
        q4e_bind_buf(ctx, enc, nullptr, 3);
        q4e_bind_buf(ctx, enc, nullptr, 4);
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(64, eff_g, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
    {
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso_tk2];
        q4e_bind_buf(ctx, enc, d_part_vals, 0);
        q4e_bind_buf(ctx, enc, d_part_ids, 1);
        q4e_bind_buf(ctx, enc, nullptr, 2);
        q4e_bind_buf(ctx, enc, nullptr, 3);
        q4e_bind_buf(ctx, enc, d_unary_vals, 4);
        q4e_bind_buf(ctx, enc, d_cand_ids, 5);
        q4e_bind_buf(ctx, enc, nullptr, 6);
        q4e_bind_buf(ctx, enc, nullptr, 7);
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(eff_g, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }

    // 5. Selector hidden projection + 16x16 Q4_0 Lattice Walk
    qwen4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, d_sel_hidden_proj_w, d_pred_hs, d_work_q8, d_sel_h, eff_g, QWEN4_DFLASH2_RANK, HIDDEN, stream, false);

    {
        Q4eSelectorParamsH sp{
            vocab_size, anchor_token_id,
            temperature, top_p, min_p, draft_conf,
            eff_g, greedy ? 1u : 0u,
            d_uniforms_7 != nullptr ? 1u : 0u,
            d_out_num_drafts != nullptr ? 1u : 0u,
            d_out_cand_ids_7x16 != nullptr ? 1u : 0u,
            d_out_q_probs_7x16 != nullptr ? 1u : 0u
        };
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso_walk];
        q4e_bind_buf(ctx, enc, d_cand_ids, 0);
        q4e_bind_buf(ctx, enc, d_unary_vals, 1);
        q4e_bind_buf(ctx, enc, d_sel_h, 2);
        q4e_bind_buf(ctx, enc, d_sel_pred_codebook_q4, 3);
        q4e_bind_buf(ctx, enc, d_sel_succ_codebook_q4, 4);
        q4e_bind_buf(ctx, enc, d_uniforms_7, 5);
        q4e_bind_buf(ctx, enc, d_out_tokens_7, 6);
        q4e_bind_buf(ctx, enc, d_out_num_drafts, 7);
        q4e_bind_buf(ctx, enc, d_out_cand_ids_7x16, 8);
        q4e_bind_buf(ctx, enc, d_out_q_probs_7x16, 9);
        [enc setBytes:&sp length:sizeof(sp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

