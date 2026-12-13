// ════════════════════════════════════════════════════════════════════════════════
//  metal_kernels_imported.inl — Native Apple Silicon Metal GPU Dispatchers for:
//    - NVIDIA Nemotron-3.5 / Bolt (NVFP4, FP8 Scalar, Q8_0, IQ2_XXS, Squared ReLU,
//      Binned & M1 MoE, Mamba-2 SSM, NoPE GQA FP8)
//    - DeepSeek-V4.1-Flash (MXFP4/E8M0, Grouped FP8/INT4, Hyper-Connections Sinkhorn,
//      Engram Gated Residual, KV Compressor, Top-K Bit-Space Indexer,
//      Online-Softmax Dual-Cache MLA, Mixed Hot/Cold Grouped MoE)
//  Included directly by `src/metal/metal_backend.mm`.
// ════════════════════════════════════════════════════════════════════════════════

namespace {

static inline MetalStreamObj* imp_get_stream(cudaStream_t stream) {
    return stream ? (MetalStreamObj*)stream : MetalContext::instance().default_stream;
}

static inline void imp_bind_buf(MetalContext& ctx, id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger idx) {
    if (!ptr) {
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
        return;
    }
    size_t off = 0;
    id<MTLBuffer> b = ctx.get_buffer(ptr, off);
    if (b) {
        [enc setBuffer:b offset:off atIndex:idx];
    } else {
        std::cerr << "[Metal/Imp] Unregistered buffer pointer " << ptr << " at index " << idx << "\n";
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
    }
}

static inline void imp_bind_atomic_bf16_u32_buf(
    MetalContext& ctx, id<MTLComputeCommandEncoder> enc, const void* ptr,
    NSUInteger buf_idx, NSUInteger elem_off_idx)
{
    uint64_t elem_off = 0;
    if (!ptr) {
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:buf_idx];
        [enc setBytes:&elem_off length:sizeof(elem_off) atIndex:elem_off_idx];
        return;
    }
    size_t off = 0;
    id<MTLBuffer> b = ctx.get_buffer(ptr, off);
    if (b) {
        size_t aligned_off = off & ~3ULL;
        elem_off = (uint64_t)((off & 2ULL) >> 1);
        [enc setBuffer:b offset:aligned_off atIndex:buf_idx];
    } else {
        std::cerr << "[Metal/Imp] Unregistered atomic buffer pointer " << ptr << " at index " << buf_idx << "\n";
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:buf_idx];
    }
    [enc setBytes:&elem_off length:sizeof(elem_off) atIndex:elem_off_idx];
}

struct ImpBufferBinder {
    struct CopyBack {
        void* dst;
        id<MTLBuffer> buf;
        size_t bytes;
    };
    MetalContext& ctx;
    MetalStreamObj* s;
    std::vector<CopyBack> copy_backs;

    void bind_in(id<MTLComputeCommandEncoder> enc, const void* ptr, size_t fallback_bytes, NSUInteger idx) {
        if (!ptr) {
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
            return;
        }
        size_t off = 0;
        id<MTLBuffer> b = ctx.get_buffer(ptr, off);
        if (b) {
            [enc setBuffer:b offset:off atIndex:idx];
        } else if (fallback_bytes > 0) {
            id<MTLBuffer> tb = [ctx.device newBufferWithBytes:ptr length:fallback_bytes options:MTLResourceStorageModeShared];
            [enc setBuffer:(tb ? tb : ctx.dummy_buf) offset:0 atIndex:idx];
        } else {
            std::cerr << "[Metal/Imp] Unregistered buffer pointer " << ptr << " at index " << idx << "\n";
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
        }
    }

    void bind_out(id<MTLComputeCommandEncoder> enc, void* ptr, size_t fallback_bytes, NSUInteger idx, bool copy_in = false) {
        if (!ptr) {
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
            return;
        }
        size_t off = 0;
        id<MTLBuffer> b = ctx.get_buffer(ptr, off);
        if (b) {
            [enc setBuffer:b offset:off atIndex:idx];
        } else if (fallback_bytes > 0) {
            id<MTLBuffer> tb = copy_in
                ? [ctx.device newBufferWithBytes:ptr length:fallback_bytes options:MTLResourceStorageModeShared]
                : [ctx.device newBufferWithLength:fallback_bytes options:MTLResourceStorageModeShared];
            if (tb) {
                [enc setBuffer:tb offset:0 atIndex:idx];
                copy_backs.push_back({ptr, tb, fallback_bytes});
            } else {
                [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
            }
        } else {
            std::cerr << "[Metal/Imp] Unregistered buffer pointer " << ptr << " at index " << idx << "\n";
            [enc setBuffer:ctx.dummy_buf offset:0 atIndex:idx];
        }
    }

    void finish() {
        if (copy_backs.empty()) {
            s->end_encoder_and_maybe_commit();
        } else {
            s->commit_and_wait();
            for (const auto& cb : copy_backs) {
                std::memcpy(cb.dst, [cb.buf contents], cb.bytes);
            }
            copy_backs.clear();
        }
    }
};

struct ImpResolvedPtrTable {
    std::vector<uint64_t> gpu_addrs;
    std::vector<id<MTLBuffer>> unique_bufs;

    void resolve(MetalContext& ctx, MetalStreamObj* s, const void* const* cpu_ptrs, int count) {
        gpu_addrs.assign((size_t)std::max(count, 1), 0ULL);
        unique_bufs.clear();
        if (!cpu_ptrs || count <= 0) return;

        // If an async GPU blit/kernel wrote into this pointer table (e.g. cold-expert staging),
        // flush the stream once before reading cpu_ptrs[i] on the CPU; otherwise zero sync!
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

    void bind(MetalContext& ctx, id<MTLComputeCommandEncoder> enc, NSUInteger idx) const {
        if (!unique_bufs.empty()) {
            [enc useResources:unique_bufs.data() count:unique_bufs.size() usage:MTLResourceUsageRead];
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

struct ImpMoEWorkTileH {
    int32_t eid;
    int32_t count;
    int32_t tk_idx[8];
};

struct ImpQuantGemmParamsH {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t groups;
    int32_t block_size;
    int32_t out_is_f32;
    int32_t residual;
    int32_t relu2;
    float   scale_2;
    float   alpha;
    float   swiglu_limit;
};

struct ImpMamba2ParamsH {
    int32_t num_heads;
    int32_t head_dim;
    int32_t intermediate_size;
    int32_t conv_channels;
    int32_t in_proj_stride;
    int32_t in_proj_offset;
    int32_t dt_offset;
    int32_t group_size;
    int32_t M;
    float   eps;
    int32_t has_conv_bias;
    int32_t has_D;
    int32_t has_dt_bias;
    int32_t has_norm_w;
    int32_t has_slot0;
    int32_t has_slot1;
    int32_t has_slot2;
};

struct ImpNemotronMoEParamsH {
    int32_t  M;
    int32_t  N;
    int32_t  K;
    int32_t  top_k;
    int32_t  n_experts;
    int32_t  has_scales;
    int32_t  has_weights;
    uint64_t up_s_offset;
    uint64_t down_w_offset;
    uint64_t down_s_offset;
};

struct ImpDsColdMoEParamsH {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t w1_offset;
    int32_t w3_offset;
    int32_t w2_offset;
    int32_t n_experts;
    int32_t top_k;
    int32_t use_active_ptrs;
    float   swiglu_limit;
};

struct ImpMixedMoEParamsH {
    int32_t N;
    int32_t K;
    int32_t w1_cold_offset;
    int32_t w3_cold_offset;
    int32_t w2_cold_offset;
    int32_t n_experts;
    int32_t is_hot_pass;
    float   swiglu_limit;
};

struct ImpCompressorParamsH {
    int32_t M;
    int32_t ratio;
    int32_t head_dim;
    int32_t rope_dim;
    int32_t max_comp;
    float   rms_norm_eps;
    int32_t has_proj_gate;
    int32_t has_comp_ape;
    int32_t has_idx_proj_kv;
    int32_t has_idx_proj_gate;
    int32_t has_idx_ape;
    int32_t has_idx_wk;
    int32_t has_idx_norm;
    int32_t has_idx_cache;
};

struct ImpIndexerParamsH {
    int32_t M;
    int32_t ratio;
    int32_t max_comp;
    int32_t n_heads;
    int32_t top_k;
    int32_t use_comp_count;
    int32_t grid_x;
    float   score_scale;
};

struct ImpMlaParamsH {
    int32_t n_heads;
    int32_t max_cache_len;
    int32_t head_dim;
    int32_t rope_dim;
    int32_t window;
    int32_t comp_mask_stride;
    int32_t is_batch;
    int32_t has_comp_kv;
    int32_t has_comp_counts;
    int32_t has_attn_sink;
    int32_t has_comp_mask;
    float   scale;
    float   q_norm_eps;
};

struct ImpQwen2GqaParamsH {
    int32_t n_q_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t pos_scalar;
    int32_t M;
    int32_t max_seq_len;
    int32_t has_d_pos;
    int32_t has_q_norm;
    int32_t has_k_norm;
    int32_t has_mrope;
    float   rope_theta;
    float   eps;
};

struct ImpMixedMoEWorkspace {
    std::mutex mtx;
    ImpMoEWorkTileH* d_hot_tiles = nullptr;
    ImpMoEWorkTileH* d_cold_tiles = nullptr;
    int32_t* d_num_hot_tiles = nullptr;
    int32_t* d_num_cold_tiles = nullptr;

    void ensure() {
        if (d_hot_tiles) return;
        std::lock_guard<std::mutex> lock(mtx);
        if (d_hot_tiles) return;
        d_hot_tiles      = (ImpMoEWorkTileH*)metal_malloc(3072 * sizeof(ImpMoEWorkTileH));
        d_cold_tiles     = (ImpMoEWorkTileH*)metal_malloc(3072 * sizeof(ImpMoEWorkTileH));
        d_num_hot_tiles  = (int32_t*)metal_malloc(sizeof(int32_t));
        d_num_cold_tiles = (int32_t*)metal_malloc(sizeof(int32_t));
        if (d_num_hot_tiles) *d_num_hot_tiles = 0;
        if (d_num_cold_tiles) *d_num_cold_tiles = 0;
    }
};

static ImpMixedMoEWorkspace& imp_mixed_moe_ws() {
    static ImpMixedMoEWorkspace ws;
    ws.ensure();
    return ws;
}

struct ImpMamba2Scratch {
    std::mutex mtx;
    void* conv_scratch = nullptr;
    size_t conv_bytes = 0;
    void* temp_scratch = nullptr;
    size_t temp_bytes = 0;

    void* get_conv(size_t need) {
        std::lock_guard<std::mutex> lock(mtx);
        if (need > conv_bytes) {
            if (conv_scratch) metal_free(conv_scratch);
            conv_bytes = std::max(need, (size_t)65536);
            conv_scratch = metal_malloc(conv_bytes);
        }
        return conv_scratch;
    }

    void* get_temp(size_t need) {
        std::lock_guard<std::mutex> lock(mtx);
        if (need > temp_bytes) {
            if (temp_scratch) metal_free(temp_scratch);
            temp_bytes = std::max(need, (size_t)65536);
            temp_scratch = metal_malloc(temp_bytes);
        }
        return temp_scratch;
    }
};

static ImpMamba2Scratch& imp_mamba2_scratch() {
    static ImpMamba2Scratch sc;
    return sc;
}

} // anonymous namespace

// ════════════════════════════════════════════════════════════════════════════════
//  1. Elementwise, Residual & Device Counter Kernels
// ════════════════════════════════════════════════════════════════════════════════

void relu2_cuda(__nv_bfloat16* out, const __nv_bfloat16* in, int n, cudaStream_t stream) {
    if (n <= 0 || !out || !in) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_relu2_bf16_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, in, 1);
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void quantize_bf16_to_fp8_e4m3_cuda(uint8_t* out, const __nv_bfloat16* in, int total_elements, cudaStream_t stream) {
    if (total_elements <= 0 || !out || !in) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_quantize_bf16_to_fp8_e4m3_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, in, 1);
        [enc setBytes:&total_elements length:sizeof(total_elements) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(total_elements + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void increment_i32_cuda(int32_t* ptr, int inc, cudaStream_t stream) {
    if (!ptr) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_increment_i32_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, ptr, 0);
        [enc setBytes:&inc length:sizeof(inc) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || hc_mult <= 0 || dim <= 0 || !hc_state || !kv || !q_weight || !k_weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_engram_gated_residual_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hc_state, 0);
        imp_bind_buf(ctx, enc, kv, 1);
        imp_bind_buf(ctx, enc, q_weight, 2);
        imp_bind_buf(ctx, enc, k_weight, 3);
        [enc setBytes:&hc_mult length:sizeof(hc_mult) atIndex:4];
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc setBytes:&eps length:sizeof(eps) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hc_mult, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void accumulate_expert_freq_cuda(
    uint32_t* expert_counts,
    int32_t* step_topk,
    const int32_t* topk_idx,
    const int32_t* track_flag,
    int layer_id, int stride, int n_experts, int top_k,
    cudaStream_t stream)
{
    if (!expert_counts || !topk_idx || top_k <= 0 || n_experts <= 0) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_accumulate_expert_freq_m1_kernel");
        if (!pso) return;
        int has_step = (step_topk != nullptr) ? 1 : 0;
        int has_track = (track_flag != nullptr) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, expert_counts, 0);
        imp_bind_buf(ctx, enc, step_topk, 1);
        imp_bind_buf(ctx, enc, topk_idx, 2);
        imp_bind_buf(ctx, enc, track_flag, 3);
        [enc setBytes:&layer_id length:sizeof(layer_id) atIndex:4];
        [enc setBytes:&stride length:sizeof(stride) atIndex:5];
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:6];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:7];
        [enc setBytes:&has_step length:sizeof(has_step) atIndex:8];
        [enc setBytes:&has_track length:sizeof(has_track) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(top_k + 31) / 32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void accumulate_expert_freq_batch_cuda(
    uint32_t* expert_counts,
    const int32_t* topk_idx,
    int M, int layer_id, int stride, int n_experts, int top_k,
    cudaStream_t stream)
{
    int total_picks = M * top_k;
    if (!expert_counts || !topk_idx || total_picks <= 0 || n_experts <= 0) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_accumulate_expert_freq_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, expert_counts, 0);
        imp_bind_buf(ctx, enc, topk_idx, 1);
        [enc setBytes:&total_picks length:sizeof(total_picks) atIndex:2];
        [enc setBytes:&layer_id length:sizeof(layer_id) atIndex:3];
        [enc setBytes:&stride length:sizeof(stride) atIndex:4];
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(total_picks + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  2. Dequantization & Quantization Kernels
// ════════════════════════════════════════════════════════════════════════════════

void fp8_dequant_cuda(
    __nv_bfloat16* out, const uint8_t* weight, const uint8_t* scale,
    int rows, int cols, int block_size, cudaStream_t stream)
{
    size_t total = (size_t)rows * (size_t)cols;
    if (total == 0 || !out || !weight || !scale || block_size <= 0) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_fp8_dequant_kernel");
        if (!pso) return;
        size_t s_rows = (size_t)((rows + block_size - 1) / block_size);
        size_t s_cols = (size_t)((cols + block_size - 1) / block_size);
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, total * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, total, 1);
        bb.bind_in(enc, scale, s_rows * s_cols, 2);
        [enc setBytes:&rows length:sizeof(rows) atIndex:3];
        [enc setBytes:&cols length:sizeof(cols) atIndex:4];
        [enc setBytes:&block_size length:sizeof(block_size) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void fp4_dequant_cuda(
    __nv_bfloat16* out, const uint8_t* weight, const uint8_t* scale,
    int rows, int cols_packed, int scale_cols, cudaStream_t stream)
{
    size_t total = (size_t)rows * (size_t)cols_packed;
    if (total == 0 || !out || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_fp4_dequant_kernel");
        if (!pso) return;
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, total * 2 * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, total, 1);
        bb.bind_in(enc, scale, (size_t)rows * (size_t)scale_cols, 2);
        [enc setBytes:&rows length:sizeof(rows) atIndex:3];
        [enc setBytes:&cols_packed length:sizeof(cols_packed) atIndex:4];
        [enc setBytes:&scale_cols length:sizeof(scale_cols) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void nvfp4_dequant_cuda(
    __nv_bfloat16* out, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int rows, int cols, cudaStream_t stream)
{
    size_t total_groups = (size_t)rows * (size_t)(cols / 16);
    if (total_groups == 0 || !out || !weight || !scale_fp8) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_nvfp4_dequant_kernel");
        if (!pso) return;
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, (size_t)rows * (size_t)cols * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, (size_t)rows * (size_t)(cols / 2), 1);
        bb.bind_in(enc, scale_fp8, total_groups, 2);
        [enc setBytes:&scale_2 length:sizeof(scale_2) atIndex:3];
        [enc setBytes:&rows length:sizeof(rows) atIndex:4];
        [enc setBytes:&cols length:sizeof(cols) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total_groups + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void q8_0_dequant_cuda(
    __nv_bfloat16* out, const block_q8_0* weight, int rows, int cols, cudaStream_t stream)
{
    size_t total = (size_t)rows * (size_t)cols;
    if (total == 0 || !out || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_q8_0_dequant_kernel");
        if (!pso) return;
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, total * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, (size_t)rows * (size_t)(cols / 32) * 34ULL, 1);
        [enc setBytes:&rows length:sizeof(rows) atIndex:2];
        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void iq2_xxs_dequant_cuda(
    __nv_bfloat16* out, const block_iq2_xxs* weight, int rows, int cols, cudaStream_t stream)
{
    int n_blocks = cols / 256;
    if (rows <= 0 || n_blocks <= 0 || !out || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_iq2_xxs_dequant_kernel");
        if (!pso) return;
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, (size_t)rows * (size_t)cols * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, (size_t)rows * (size_t)n_blocks * 66ULL, 1);
        [enc setBytes:&rows length:sizeof(rows) atIndex:2];
        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_blocks, (NSUInteger)(rows + 3) / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bb.finish();
    }
}

void q2_k_dequant_cuda(
    __nv_bfloat16* out, const block_q2_K* weight, int rows, int cols, cudaStream_t stream)
{
    int n_blocks = cols / 256;
    if (rows <= 0 || n_blocks <= 0 || !out || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_q2_k_dequant_kernel");
        if (!pso) return;
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, (size_t)rows * (size_t)cols * sizeof(__nv_bfloat16), 0);
        bb.bind_in(enc, weight, (size_t)rows * (size_t)n_blocks * 84ULL, 1);
        [enc setBytes:&rows length:sizeof(rows) atIndex:2];
        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_blocks, (NSUInteger)(rows + 3) / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bb.finish();
    }
}

static void imp_launch_dequant_int4_block(
    void* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int block_size, int out_is_fp8, cudaStream_t stream)
{
    size_t total_bytes = (size_t)N * (size_t)(K / 2);
    if (total_bytes == 0 || !out || !weight || !scale || block_size <= 0) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_dequant_int4_block_kernel");
        if (!pso) return;
        size_t out_elem_sz = (out_is_fp8 != 0) ? 1ULL : sizeof(__nv_bfloat16);
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, (size_t)N * (size_t)K * out_elem_sz, 0);
        bb.bind_in(enc, weight, total_bytes, 1);
        bb.bind_in(enc, scale, (size_t)N * (size_t)(K / block_size) * sizeof(__nv_bfloat16), 2);
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc setBytes:&K length:sizeof(K) atIndex:4];
        [enc setBytes:&block_size length:sizeof(block_size) atIndex:5];
        [enc setBytes:&out_is_fp8 length:sizeof(out_is_fp8) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total_bytes + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void dequant_int4_block_cuda(
    __nv_bfloat16* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int block_size, cudaStream_t stream)
{
    imp_launch_dequant_int4_block(out, weight, scale, N, K, block_size, 0, stream);
}

void dequant_int4_to_fp8_block_cuda(
    uint8_t* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int block_size, cudaStream_t stream)
{
    imp_launch_dequant_int4_block(out, weight, scale, N, K, block_size, 1, stream);
}

static void imp_launch_dequant_int3_block(
    void* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int out_is_fp8, cudaStream_t stream)
{
    size_t total_groups = (size_t)N * (size_t)(K / 8);
    if (total_groups == 0 || !out || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_dequant_int3_block_kernel");
        if (!pso) return;
        size_t out_elem_sz = (out_is_fp8 != 0) ? 1ULL : sizeof(__nv_bfloat16);
        ImpBufferBinder bb{ctx, s, {}};
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        bb.bind_out(enc, out, (size_t)N * (size_t)K * out_elem_sz, 0);
        bb.bind_in(enc, weight, total_groups * 3ULL, 1);
        bb.bind_in(enc, scale, (size_t)N * (size_t)(K / 32) * sizeof(__nv_bfloat16), 2);
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc setBytes:&K length:sizeof(K) atIndex:4];
        [enc setBytes:&out_is_fp8 length:sizeof(out_is_fp8) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total_groups + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bb.finish();
    }
}

void dequant_int3_block_cuda(
    __nv_bfloat16* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int block_size, cudaStream_t stream)
{
    (void)block_size;
    imp_launch_dequant_int3_block(out, weight, scale, N, K, 0, stream);
}

void dequant_int3_to_fp8_block_cuda(
    uint8_t* out, const uint8_t* weight, const __nv_bfloat16* scale,
    int N, int K, int block_size, cudaStream_t stream)
{
    (void)block_size;
    imp_launch_dequant_int3_block(out, weight, scale, N, K, 1, stream);
}

void quantize_bf16_to_fp4_e2m1_cuda(
    uint8_t* A_fp4, uint8_t* A_scale, const __nv_bfloat16* A,
    int M, int K, cudaStream_t stream)
{
    int num_blocks = K / 32;
    if (M <= 0 || num_blocks <= 0 || !A_fp4 || !A_scale || !A) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_quantize_bf16_to_fp4_e2m1_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, A_fp4, 0);
        imp_bind_buf(ctx, enc, A_scale, 1);
        imp_bind_buf(ctx, enc, A, 2);
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&K length:sizeof(K) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(num_blocks + 31) / 32, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void quantize_bf16_to_int4_symmetric_cuda(
    uint8_t* out_packed, __nv_bfloat16* out_scale, const __nv_bfloat16* in_bf16,
    int N, int K, cudaStream_t stream)
{
    int num_blocks = K / 32;
    if (N <= 0 || num_blocks <= 0 || !out_packed || !out_scale || !in_bf16) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_quantize_bf16_to_int4_sym_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out_packed, 0);
        imp_bind_buf(ctx, enc, out_scale, 1);
        imp_bind_buf(ctx, enc, in_bf16, 2);
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc setBytes:&K length:sizeof(K) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(num_blocks + 31) / 32, (NSUInteger)(N + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  3. Embeddings, Device-Pos RoPE & KV Store
// ════════════════════════════════════════════════════════════════════════════════

void embedding_fp4_cuda(
    __nv_bfloat16* out, const uint8_t* table_w, const uint8_t* table_s,
    const int32_t* ids, int seq_len, int dim, cudaStream_t stream)
{
    if (seq_len <= 0 || dim <= 0 || !out || !table_w || !table_s || !ids) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_embedding_fp4_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, table_w, 1);
        imp_bind_buf(ctx, enc, table_s, 2);
        imp_bind_buf(ctx, enc, ids, 3);
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:4];
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, (NSUInteger)seq_len, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void embedding_broadcast_batch_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_tokens,
    int M, int dim, int hc, cudaStream_t stream)
{
    if (M <= 0 || dim <= 0 || !hidden || !hc_state || !table || !d_tokens) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_embedding_broadcast_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hidden, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, table, 2);
        imp_bind_buf(ctx, enc, d_tokens, 3);
        [enc setBytes:&M length:sizeof(M) atIndex:4];
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void embedding_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const __nv_bfloat16* table, const int32_t* d_token_id,
    int dim, int hc, cudaStream_t stream)
{
    embedding_broadcast_batch_cuda(hidden, hc_state, table, d_token_id, 1, dim, hc, stream);
}

void embedding_int4_broadcast_device_id_cuda(
    __nv_bfloat16* hidden, __nv_bfloat16* hc_state,
    const uint8_t* table_w, const __nv_bfloat16* table_s,
    const int32_t* d_token_id, int dim, int hc, cudaStream_t stream)
{
    if (dim <= 0 || !hidden || !hc_state || !table_w || !table_s || !d_token_id) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_embedding_int4_broadcast_dev_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hidden, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, table_w, 2);
        imp_bind_buf(ctx, enc, table_s, 3);
        imp_bind_buf(ctx, enc, d_token_id, 4);
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

static void imp_launch_rope_device_pos(
    __nv_bfloat16* x, const int32_t* d_positions, const float* freq_table,
    int M, int n_heads, int head_dim, int rope_dim, bool inverse, int single_pos,
    cudaStream_t stream)
{
    int half_rope = rope_dim / 2;
    if (M <= 0 || n_heads <= 0 || half_rope <= 0 || !x || !d_positions || !freq_table) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_rope_device_pos_multihead_batch_kernel");
        if (!pso) return;
        int inv_i = inverse ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, x, 0);
        imp_bind_buf(ctx, enc, d_positions, 1);
        imp_bind_buf(ctx, enc, freq_table, 2);
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&n_heads length:sizeof(n_heads) atIndex:4];
        [enc setBytes:&head_dim length:sizeof(head_dim) atIndex:5];
        [enc setBytes:&rope_dim length:sizeof(rope_dim) atIndex:6];
        [enc setBytes:&inv_i length:sizeof(inv_i) atIndex:7];
        [enc setBytes:&single_pos length:sizeof(single_pos) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(half_rope + 31) / 32, (NSUInteger)n_heads, (NSUInteger)M)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void rope_device_pos_cuda(
    __nv_bfloat16* x, int n_vectors, int head_dim, int rope_dim,
    const int32_t* d_position, const float* freq_table, bool inverse, cudaStream_t stream)
{
    imp_launch_rope_device_pos(x, d_position, freq_table, 1, n_vectors, head_dim, rope_dim, inverse, 1, stream);
}

void rope_device_pos_batch_cuda(
    __nv_bfloat16* x, int M, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse, cudaStream_t stream)
{
    imp_launch_rope_device_pos(x, d_positions, freq_table, M, 1, head_dim, rope_dim, inverse, 0, stream);
}

void rope_device_pos_multihead_batch_cuda(
    __nv_bfloat16* x, int M, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_positions, const float* freq_table, bool inverse, cudaStream_t stream)
{
    imp_launch_rope_device_pos(x, d_positions, freq_table, M, n_heads, head_dim, rope_dim, inverse, 0, stream);
}

void store_kv_batch_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_positions, int M, int window, int head_dim, cudaStream_t stream)
{
    if (M <= 0 || window <= 0 || head_dim <= 0 || !kv_cache || !kv_val || !d_positions) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_store_kv_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, kv_cache, 0);
        imp_bind_buf(ctx, enc, kv_val, 1);
        imp_bind_buf(ctx, enc, d_positions, 2);
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc setBytes:&window length:sizeof(window) atIndex:4];
        [enc setBytes:&head_dim length:sizeof(head_dim) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(head_dim + 255) / 256, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void store_kv_device_pos_cuda(
    __nv_bfloat16* kv_cache, const __nv_bfloat16* kv_val,
    const int32_t* d_position, int window, int head_dim, cudaStream_t stream)
{
    store_kv_batch_cuda(kv_cache, kv_val, d_position, 1, window, head_dim, stream);
}

// ════════════════════════════════════════════════════════════════════════════════
//  4. Ungated GQA FP8 Attention (Nemotron-H NoPE & Qwen 2 / 2.5 / VL M-RoPE)
// ════════════════════════════════════════════════════════════════════════════════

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
    cudaStream_t stream)
{
    if (M <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || !out || !q || !k || !v || !k_cache || !v_cache) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso_w = ctx.get_pipeline("imp_qwen2_gqa_write_kv_fp8_batch_kernel");
        id<MTLComputePipelineState> pso_a = ctx.get_pipeline("imp_qwen2_gqa_compute_attn_fp8_batch_kernel");
        if (!pso_w || !pso_a) return;

        ImpQwen2GqaParamsH p{};
        p.n_q_heads  = n_q_heads;
        p.n_kv_heads = n_kv_heads;
        p.head_dim   = head_dim;
        p.pos_scalar = pos_scalar;
        p.M          = M;
        p.max_seq_len = max_seq_len;
        p.has_d_pos  = (d_pos != nullptr) ? 1 : 0;
        p.has_q_norm = (q_norm_w != nullptr) ? 1 : 0;
        p.has_k_norm = (k_norm_w != nullptr) ? 1 : 0;
        p.has_mrope  = (d_mrope_pos != nullptr) ? 1 : 0;
        p.rope_theta = rope_theta;
        p.eps        = eps;

        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_w];
            imp_bind_buf(ctx, enc, k, 0);
            imp_bind_buf(ctx, enc, v, 1);
            imp_bind_buf(ctx, enc, k_norm_w, 2);
            imp_bind_buf(ctx, enc, k_cache, 3);
            imp_bind_buf(ctx, enc, v_cache, 4);
            imp_bind_buf(ctx, enc, d_pos, 5);
            imp_bind_buf(ctx, enc, d_mrope_pos, 6);
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_kv_heads, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_a];
            imp_bind_buf(ctx, enc, out, 0);
            imp_bind_buf(ctx, enc, q, 1);
            imp_bind_buf(ctx, enc, q_norm_w, 2);
            imp_bind_buf(ctx, enc, k_cache, 3);
            imp_bind_buf(ctx, enc, v_cache, 4);
            imp_bind_buf(ctx, enc, d_pos, 5);
            imp_bind_buf(ctx, enc, d_mrope_pos, 6);
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_q_heads, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }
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
    cudaStream_t stream)
{
    qwen2_gqa_decode_fp8_batch_cuda(
        out, q, k, v, q_norm_w, k_norm_w, k_cache, v_cache,
        n_q_heads, n_kv_heads, head_dim, d_pos, pos_scalar, 1,
        max_seq_len, rope_theta, eps, d_mrope_pos, stream);
}

// ════════════════════════════════════════════════════════════════════════════════
//  5. MoE Gating (Sigmoid / SqrtSoftplus / Hash) & Dynamic Weighted Accumulators
// ════════════════════════════════════════════════════════════════════════════════

static void imp_launch_moe_route_bf16(
    int32_t* topk_ids, float* topk_weights,
    const __nv_bfloat16* scores_bf16, const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor, float temperature,
    int mode, cudaStream_t stream)
{
    if (M <= 0 || n_experts <= 0 || top_k <= 0 || !topk_ids || !topk_weights || !scores_bf16) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_route_top6_bf16_batch_kernel");
        if (!pso) return;
        int has_bias = (gate_bias != nullptr) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, topk_ids, 0);
        imp_bind_buf(ctx, enc, topk_weights, 1);
        imp_bind_buf(ctx, enc, scores_bf16, 2);
        imp_bind_buf(ctx, enc, gate_bias, 3);
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:4];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
        [enc setBytes:&routed_scaling_factor length:sizeof(routed_scaling_factor) atIndex:6];
        [enc setBytes:&temperature length:sizeof(temperature) atIndex:7];
        [enc setBytes:&has_bias length:sizeof(has_bias) atIndex:8];
        [enc setBytes:&mode length:sizeof(mode) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void moe_route_top6_from_bf16_batch_cuda(
    int32_t* topk_ids, float* topk_weights,
    const __nv_bfloat16* scores_bf16, const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    imp_launch_moe_route_bf16(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        M, n_experts, top_k, routed_scaling_factor, 1.0f, 0, stream);
}

void moe_route_top6_from_bf16_cuda(
    int32_t* topk_ids, float* topk_weights,
    const __nv_bfloat16* scores_bf16, const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    imp_launch_moe_route_bf16(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        1, n_experts, top_k, routed_scaling_factor, 1.0f, 0, stream);
}

void deepseek_v41_gating_top6_batch_cuda(
    int32_t* topk_ids, float* topk_weights,
    const __nv_bfloat16* scores_bf16, const float* gate_bias,
    int M, int n_experts, int top_k, float routed_scaling_factor,
    float temperature, cudaStream_t stream)
{
    imp_launch_moe_route_bf16(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        M, n_experts, top_k, routed_scaling_factor, temperature, 1, stream);
}

void deepseek_v41_gating_top6_cuda(
    int32_t* topk_ids, float* topk_weights,
    const __nv_bfloat16* scores_bf16, const float* gate_bias,
    int n_experts, int top_k, float routed_scaling_factor,
    float temperature, cudaStream_t stream)
{
    imp_launch_moe_route_bf16(
        topk_ids, topk_weights, scores_bf16, gate_bias,
        1, n_experts, top_k, routed_scaling_factor, temperature, 1, stream);
}

void moe_route_top6_cuda(
    int32_t* topk_ids, float* topk_weights, const float* scores_f32,
    int n_experts, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    if (n_experts <= 0 || top_k <= 0 || !topk_ids || !topk_weights || !scores_f32) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_route_top6_f32_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, topk_ids, 0);
        imp_bind_buf(ctx, enc, topk_weights, 1);
        imp_bind_buf(ctx, enc, scores_f32, 2);
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:3];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:4];
        [enc setBytes:&routed_scaling_factor length:sizeof(routed_scaling_factor) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

static void imp_launch_moe_route_hash(
    int32_t* topk_ids, float* topk_weights,
    const int64_t* tid2eid_table, const int32_t* d_tokens,
    int M, int top_k, float routed_scaling_factor,
    int scalar_tok, int use_dev_tok, cudaStream_t stream)
{
    if (M <= 0 || top_k <= 0 || !topk_ids || !topk_weights) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_route_hash_batch_kernel");
        if (!pso) return;
        int has_table = (tid2eid_table != nullptr) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, topk_ids, 0);
        imp_bind_buf(ctx, enc, topk_weights, 1);
        imp_bind_buf(ctx, enc, tid2eid_table, 2);
        imp_bind_buf(ctx, enc, d_tokens, 3);
        [enc setBytes:&M length:sizeof(M) atIndex:4];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
        [enc setBytes:&routed_scaling_factor length:sizeof(routed_scaling_factor) atIndex:6];
        [enc setBytes:&scalar_tok length:sizeof(scalar_tok) atIndex:7];
        [enc setBytes:&use_dev_tok length:sizeof(use_dev_tok) atIndex:8];
        [enc setBytes:&has_table length:sizeof(has_table) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M + 63) / 64, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void moe_route_hash_cuda(
    int32_t* topk_ids, float* topk_weights, const int64_t* tid2eid_table,
    int token_id, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    imp_launch_moe_route_hash(topk_ids, topk_weights, tid2eid_table, nullptr, 1, top_k, routed_scaling_factor, token_id, 0, stream);
}

void moe_route_hash_device_id_cuda(
    int32_t* topk_ids, float* topk_weights, const int64_t* tid2eid_table,
    const int32_t* d_token_id, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    imp_launch_moe_route_hash(topk_ids, topk_weights, tid2eid_table, d_token_id, 1, top_k, routed_scaling_factor, 0, 1, stream);
}

void moe_route_hash_device_id_batch_cuda(
    int32_t* topk_ids, float* topk_weights, const int64_t* tid2eid_table,
    const int32_t* d_tokens, int M, int top_k, float routed_scaling_factor, cudaStream_t stream)
{
    imp_launch_moe_route_hash(topk_ids, topk_weights, tid2eid_table, d_tokens, M, top_k, routed_scaling_factor, 0, 1, stream);
}

static void imp_launch_fused_moe_accum(
    __nv_bfloat16* accum, const __nv_bfloat16* down_buf,
    const float* topk_weights, bool weights_on_host,
    const __nv_bfloat16* shared_down,
    int dim, int M, int top_k, cudaStream_t stream)
{
    if (dim <= 0 || M <= 0 || top_k <= 0 || !accum || !down_buf || !topk_weights) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_fused_moe_accum_dynamic_batch_kernel");
        if (!pso) return;
        int has_shared = (shared_down != nullptr) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, accum, 0);
        imp_bind_buf(ctx, enc, down_buf, 1);
        if (weights_on_host) {
            [enc setBytes:topk_weights length:(size_t)(M * top_k) * sizeof(float) atIndex:2];
        } else {
            imp_bind_buf(ctx, enc, topk_weights, 2);
        }
        imp_bind_buf(ctx, enc, shared_down, 3);
        [enc setBytes:&dim length:sizeof(dim) atIndex:4];
        [enc setBytes:&M length:sizeof(M) atIndex:5];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:6];
        [enc setBytes:&has_shared length:sizeof(has_shared) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void fused_moe_accum_dynamic_batch_cuda(
    __nv_bfloat16* accum, const __nv_bfloat16* down_buf,
    const float* topk_weights, const __nv_bfloat16* shared_down,
    int dim, int M, cudaStream_t stream)
{
    imp_launch_fused_moe_accum(accum, down_buf, topk_weights, false, shared_down, dim, M, 6, stream);
}

void fused_moe_accum_dynamic_cuda(
    __nv_bfloat16* accum, const __nv_bfloat16* down_buf,
    const float* topk_weights, const __nv_bfloat16* shared_down,
    int dim, int top_k, cudaStream_t stream)
{
    imp_launch_fused_moe_accum(accum, down_buf, topk_weights, false, shared_down, dim, 1, top_k, stream);
}

void fused_moe_accum_6_cuda(
    __nv_bfloat16* accum, const __nv_bfloat16* down_ptrs,
    float w0, float w1, float w2, float w3, float w4, float w5,
    int dim, cudaStream_t stream)
{
    const float w[6] = {w0, w1, w2, w3, w4, w5};
    imp_launch_fused_moe_accum(accum, down_ptrs, w, true, nullptr, dim, 1, 6, stream);
}

// ════════════════════════════════════════════════════════════════════════════════
//  6. DeepSeek-V4.1 Hyper-Connections, Compressor, Indexer & Dual-Cache MLA
// ════════════════════════════════════════════════════════════════════════════════

void gemv_hc_pre_norm_batch_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int M, int mix_size, int hc_dim, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || mix_size <= 0 || hc_dim <= 0 || !mixes || !hc_state || !hc_fn) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_hc_pre_norm_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, mixes, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, hc_fn, 2);
        [enc setBytes:&mix_size length:sizeof(mix_size) atIndex:3];
        [enc setBytes:&hc_dim length:sizeof(hc_dim) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)mix_size, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_hc_pre_norm_cuda(
    float* mixes, const __nv_bfloat16* hc_state,
    const float* hc_fn, int mix_size, int hc_dim, float eps,
    cudaStream_t stream)
{
    gemv_hc_pre_norm_batch_cuda(mixes, hc_state, hc_fn, 1, mix_size, hc_dim, eps, stream);
}

void hc_split_sinkhorn_batch_cuda(
    float* pre, float* post, float* comb,
    const float* mixes, const float* scale, const float* base,
    int M, int hc_mult, int sinkhorn_iters, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || hc_mult <= 0 || !pre || !post || !comb || !mixes || !scale || !base) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_hc_split_sinkhorn_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, pre, 0);
        imp_bind_buf(ctx, enc, post, 1);
        imp_bind_buf(ctx, enc, comb, 2);
        imp_bind_buf(ctx, enc, mixes, 3);
        imp_bind_buf(ctx, enc, scale, 4);
        imp_bind_buf(ctx, enc, base, 5);
        [enc setBytes:&hc_mult length:sizeof(hc_mult) atIndex:6];
        [enc setBytes:&sinkhorn_iters length:sizeof(sinkhorn_iters) atIndex:7];
        [enc setBytes:&eps length:sizeof(eps) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void hc_split_sinkhorn_cuda(
    float* pre, float* post, float* comb,
    const float* mixes, const float* scale, const float* base,
    int hc_mult, int sinkhorn_iters, float eps,
    cudaStream_t stream)
{
    hc_split_sinkhorn_batch_cuda(pre, post, comb, mixes, scale, base, 1, hc_mult, sinkhorn_iters, eps, stream);
}

void hc_pre_weighted_add_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state, const float* pre_weights,
    int dim, int hc, cudaStream_t stream)
{
    if (dim <= 0 || hc <= 0 || !hidden || !hc_state || !pre_weights) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_hc_pre_weighted_add_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hidden, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, pre_weights, 2);
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void hc_pre_weighted_add_norm_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int M, int dim, int hc, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || dim <= 0 || hc <= 0 || !out || !hc_state || !pre_weights || !norm_weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_hc_pre_weighted_add_norm_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, pre_weights, 2);
        imp_bind_buf(ctx, enc, norm_weight, 3);
        [enc setBytes:&dim length:sizeof(dim) atIndex:4];
        [enc setBytes:&hc length:sizeof(hc) atIndex:5];
        [enc setBytes:&eps length:sizeof(eps) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void hc_pre_weighted_add_norm_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* hc_state, const float* pre_weights,
    const __nv_bfloat16* norm_weight, int dim, int hc, float eps,
    cudaStream_t stream)
{
    hc_pre_weighted_add_norm_batch_cuda(out, hc_state, pre_weights, norm_weight, 1, dim, hc, eps, stream);
}

void hc_post_update_batch_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden,
    const __nv_bfloat16* hc_residual, const float* post_weights,
    const float* comb_weights, int M, int dim, int hc,
    cudaStream_t stream)
{
    if (M <= 0 || dim <= 0 || hc <= 0 || !hc_state || !hidden || !hc_residual || !post_weights || !comb_weights) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_hc_post_update_batch_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hc_state, 0);
        imp_bind_buf(ctx, enc, hidden, 1);
        imp_bind_buf(ctx, enc, hc_residual, 2);
        imp_bind_buf(ctx, enc, post_weights, 3);
        imp_bind_buf(ctx, enc, comb_weights, 4);
        [enc setBytes:&M length:sizeof(M) atIndex:5];
        [enc setBytes:&dim length:sizeof(dim) atIndex:6];
        [enc setBytes:&hc length:sizeof(hc) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void hc_post_update_cuda(
    __nv_bfloat16* hc_state, const __nv_bfloat16* hidden,
    const __nv_bfloat16* hc_residual, const float* post_weights,
    const float* comb_weights, int dim, int hc,
    cudaStream_t stream)
{
    hc_post_update_batch_cuda(hc_state, hidden, hc_residual, post_weights, comb_weights, 1, dim, hc, stream);
}

void hc_head_reduce_cuda(
    __nv_bfloat16* hidden, const __nv_bfloat16* hc_state,
    const float* mixes, const float* scale, const float* base,
    int dim, int hc, cudaStream_t stream)
{
    if (dim <= 0 || hc <= 0 || !hidden || !hc_state || !mixes || !scale || !base) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_hc_head_reduce_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hidden, 0);
        imp_bind_buf(ctx, enc, hc_state, 1);
        imp_bind_buf(ctx, enc, mixes, 2);
        imp_bind_buf(ctx, enc, scale, 3);
        imp_bind_buf(ctx, enc, base, 4);
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(dim + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

static void imp_launch_compressor_device_batch_step(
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
    const float* idx_proj_kv,
    const float* idx_proj_gate,
    float* idx_kv_state,
    float* idx_score_state,
    const float* idx_ape,
    const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* idx_norm,
    __nv_bfloat16* idx_comp_kv_cache,
    int max_comp,
    cudaStream_t stream)
{
    if (M <= 0 || ratio <= 0 || head_dim <= 0 || !d_positions || !d_comp_count || !proj_kv_batch || !comp_kv_state || !comp_score_state || !comp_norm || !comp_kv_cache || !rope_freqs_compressed) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_compressor_device_batch_step_kernel");
        if (!pso) return;

        ImpCompressorParamsH p{};
        p.M                 = M;
        p.ratio             = ratio;
        p.head_dim          = head_dim;
        p.rope_dim          = rope_dim;
        p.max_comp          = max_comp;
        p.rms_norm_eps      = rms_norm_eps;
        p.has_proj_gate     = (proj_gate_batch != nullptr) ? 1 : 0;
        p.has_comp_ape      = (comp_ape != nullptr) ? 1 : 0;
        p.has_idx_proj_kv   = (idx_proj_kv != nullptr && idx_kv_state != nullptr && idx_score_state != nullptr) ? 1 : 0;
        p.has_idx_proj_gate = (idx_proj_gate != nullptr) ? 1 : 0;
        p.has_idx_ape       = (idx_ape != nullptr) ? 1 : 0;
        p.has_idx_wk        = (idx_wk != nullptr) ? 1 : 0;
        p.has_idx_norm      = (idx_norm != nullptr) ? 1 : 0;
        p.has_idx_cache     = (idx_comp_kv_cache != nullptr) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, d_positions, 0);
        imp_bind_buf(ctx, enc, d_comp_count, 1);
        imp_bind_buf(ctx, enc, proj_kv_batch, 2);
        imp_bind_buf(ctx, enc, proj_gate_batch, 3);
        imp_bind_buf(ctx, enc, comp_kv_state, 4);
        imp_bind_buf(ctx, enc, comp_score_state, 5);
        imp_bind_buf(ctx, enc, comp_ape, 6);
        imp_bind_buf(ctx, enc, comp_norm, 7);
        imp_bind_buf(ctx, enc, comp_kv_cache, 8);
        imp_bind_buf(ctx, enc, rope_freqs_compressed, 9);
        imp_bind_buf(ctx, enc, idx_proj_kv, 10);
        imp_bind_buf(ctx, enc, idx_proj_gate, 11);
        imp_bind_buf(ctx, enc, idx_kv_state, 12);
        imp_bind_buf(ctx, enc, idx_score_state, 13);
        imp_bind_buf(ctx, enc, idx_ape, 14);
        imp_bind_buf(ctx, enc, idx_wk, 15);
        imp_bind_buf(ctx, enc, idx_norm, 16);
        imp_bind_buf(ctx, enc, idx_comp_kv_cache, 17);
        [enc setBytes:&p length:sizeof(p) atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    cudaStream_t stream,
    const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_comp_kv_cache)
{
    imp_launch_compressor_device_batch_step(
        d_positions, d_comp_count, proj_kv_batch, proj_gate_batch, M,
        comp_kv_state, comp_score_state, comp_ape, comp_norm, comp_kv_cache,
        rope_freqs_compressed, ratio, head_dim, rope_dim, rms_norm_eps,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        idx_wk, idx_k_norm, idx_comp_kv_cache, max_comp, stream);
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
    cudaStream_t stream,
    const __nv_bfloat16* idx_wk)
{
    imp_launch_compressor_device_batch_step(
        d_position, d_comp_count, proj_kv, proj_gate, 1,
        comp_kv_state, comp_score_state, comp_ape, comp_norm, comp_kv_cache,
        rope_freqs_compressed, ratio, head_dim, rope_dim, rms_norm_eps,
        idx_proj_kv, idx_proj_gate, idx_kv_state, idx_score_state, idx_ape,
        idx_wk, idx_norm, idx_comp_kv_cache, max_comp, stream);
}

static void imp_launch_indexer_score_and_mask(
    uint8_t* out_mask_batch,
    float* out_scores_batch,
    const __nv_bfloat16* index_comp,
    const __nv_bfloat16* q_batch,
    const float* weights_batch,
    const int32_t* d_comp_or_pos,
    int M, int ratio, int max_comp_entries, int top_k, int n_heads,
    int use_comp_count, cudaStream_t stream)
{
    if (M <= 0 || max_comp_entries <= 0 || !out_mask_batch || !out_scores_batch || !index_comp || !q_batch || !weights_batch || !d_comp_or_pos) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso_s = ctx.get_pipeline("imp_indexer_score_batch_kernel");
        id<MTLComputePipelineState> pso_m = ctx.get_pipeline("imp_indexer_mask_topk_batch_kernel");
        if (!pso_s || !pso_m) return;

        int grid_x = std::min(max_comp_entries, 4096);
        ImpIndexerParamsH p{};
        p.M              = M;
        p.ratio          = std::max(ratio, 1);
        p.max_comp       = max_comp_entries;
        p.n_heads        = n_heads;
        p.top_k          = top_k;
        p.use_comp_count = use_comp_count;
        p.grid_x         = grid_x;
        p.score_scale    = 1.0f / 64.0f;

        if (grid_x > 0) {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_s];
            imp_bind_buf(ctx, enc, out_scores_batch, 0);
            imp_bind_buf(ctx, enc, index_comp, 1);
            imp_bind_buf(ctx, enc, q_batch, 2);
            imp_bind_buf(ctx, enc, weights_batch, 3);
            imp_bind_buf(ctx, enc, d_comp_or_pos, 4);
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)grid_x, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_m];
            imp_bind_buf(ctx, enc, out_mask_batch, 0);
            imp_bind_buf(ctx, enc, out_scores_batch, 1);
            imp_bind_buf(ctx, enc, d_comp_or_pos, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
    }
}

void indexer_score_and_mask_cuda(
    uint8_t* out_mask, float* out_scores,
    const __nv_bfloat16* index_comp, const __nv_bfloat16* q, const float* weights,
    const int32_t* d_comp_count, int max_comp_entries, int top_k,
    cudaStream_t stream, int n_heads)
{
    imp_launch_indexer_score_and_mask(
        out_mask, out_scores, index_comp, q, weights, d_comp_count,
        1, 1, max_comp_entries, top_k, n_heads, 1, stream);
}

void indexer_score_and_mask_batch_cuda(
    uint8_t* out_mask_batch, float* out_scores_batch,
    const __nv_bfloat16* index_comp, const __nv_bfloat16* q_batch, const float* weights_batch,
    const int32_t* d_positions, int M, int ratio, int max_comp_entries, int top_k,
    cudaStream_t stream, int n_heads)
{
    imp_launch_indexer_score_and_mask(
        out_mask_batch, out_scores_batch, index_comp, q_batch, weights_batch, d_positions,
        M, ratio, max_comp_entries, top_k, n_heads, 0, stream);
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
    if (M <= 0 || head_dim <= 0 || !raw_q || !raw_kv || !out || !d_positions || !freq_table) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_mla_attention_fused_kernel");
        if (!pso) return;

        ImpMlaParamsH p{};
        p.n_heads          = 64;
        p.max_cache_len    = max_cache_len;
        p.head_dim         = head_dim;
        p.rope_dim         = rope_dim;
        p.window           = std::max(window, 1);
        p.comp_mask_stride = comp_mask_stride;
        p.is_batch         = (batch_kv != nullptr) ? 1 : 0;
        p.has_comp_kv      = (comp_kv != nullptr) ? 1 : 0;
        p.has_comp_counts  = (d_comp_counts != nullptr) ? 1 : 0;
        p.has_attn_sink    = (attn_sink != nullptr) ? 1 : 0;
        p.has_comp_mask    = (comp_mask_batch != nullptr) ? 1 : 0;
        p.scale            = scale;
        p.q_norm_eps       = q_norm_eps;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, raw_q, 0);
        imp_bind_buf(ctx, enc, raw_kv, 1);
        imp_bind_buf(ctx, enc, batch_kv, 2);
        imp_bind_buf(ctx, enc, comp_kv, 3);
        imp_bind_buf(ctx, enc, attn_sink, 4);
        imp_bind_buf(ctx, enc, out, 5);
        imp_bind_buf(ctx, enc, d_positions, 6);
        imp_bind_buf(ctx, enc, d_comp_counts, 7);
        imp_bind_buf(ctx, enc, freq_table, 8);
        imp_bind_buf(ctx, enc, comp_mask_batch, 9);
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(64, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    cudaStream_t stream)
{
    mla_attention_fused_batch_cuda(
        raw_q, raw_kv, nullptr, comp_kv, attn_sink, out,
        d_position, d_comp_count, 1, freq_table,
        max_cache_len, head_dim, rope_dim, scale, q_norm_eps,
        window, stream, comp_mask, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
//  7. Quantized GEMV / GEMM (FP8, INT4-Grouped, MXFP4, NVFP4, Q8_0, IQ2_XXS, Q2_K)
// ════════════════════════════════════════════════════════════════════════════════

void gemv_fp8_grouped_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const uint8_t* scale,
    int M, int N, int K, int groups, int block_size,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || groups <= 0 || block_size <= 0 || !out || !vec || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);

        ImpQuantGemmParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.groups     = groups;
        p.block_size = block_size;
        p.scale_2    = 1.0f;
        p.alpha      = 1.0f;

        if (groups == 1 && M >= 8 && N >= 32 && (K & 31) == 0 && (block_size % 16) == 0) {
            id<MTLComputePipelineState> pso_mpp = ctx.get_pipeline("imp_gemm_fp8_e8m0_mpp_kernel");
            if (pso_mpp) {
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_mpp];
                imp_bind_buf(ctx, enc, out, 0);
                imp_bind_buf(ctx, enc, vec, 1);
                imp_bind_buf(ctx, enc, weight, 2);
                imp_bind_buf(ctx, enc, scale, 3);
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setThreadgroupMemoryLength:4096 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + 31) / 32), (NSUInteger)((N + 63) / 64), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                s->end_encoder_and_maybe_commit();
                return;
            }
        }

        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_fp8_grouped_batch_kernel");
        if (!pso) return;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        imp_bind_buf(ctx, enc, scale, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)groups, (NSUInteger)((M + 7) / 8))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_fp8_grouped_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const uint8_t* scale,
    int rows, int cols, int groups, int block_size,
    cudaStream_t stream)
{
    gemv_fp8_grouped_batch_cuda(out, vec, weight, scale, 1, rows, cols, groups, block_size, stream);
}

void gemv_fp8_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const uint8_t* scale,
    int rows, int cols, int block_size,
    cudaStream_t stream)
{
    gemv_fp8_grouped_batch_cuda(out, vec, weight, scale, 1, rows, cols, 1, block_size, stream);
}

void gemv_int4_grouped_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const __nv_bfloat16* scale,
    int M, int N, int K, int groups,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || groups <= 0 || !out || !vec || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_int4_grouped_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.groups     = groups;
        p.block_size = 32;
        p.scale_2    = 1.0f;
        p.alpha      = 1.0f;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        imp_bind_buf(ctx, enc, scale, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)groups, (NSUInteger)((M + 7) / 8))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

static void imp_launch_gemm_fp8_scalar(
    __nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight,
    float scale_val, int M, int N, int K, int residual, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !mat || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_fp8_scalar_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M        = M;
        p.N        = N;
        p.K        = K;
        p.residual = residual;
        p.scale_2  = scale_val;
        p.alpha    = 1.0f;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, mat, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_fp8_scalar_scale_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight,
    float scale_val, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp8_scalar(out, vec, weight, scale_val, 1, N, K, 0, stream);
}

void gemv_fp8_scalar_scale_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight,
    float scale_val, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp8_scalar(inout, vec, weight, scale_val, 1, N, K, 1, stream);
}

void gemm_fp8_scalar_scale_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight,
    float scale_val, int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp8_scalar(out, mat, weight, scale_val, M, N, K, 0, stream);
}

void gemm_fp8_scalar_scale_residual_batch_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* mat, const uint8_t* weight,
    float scale_val, int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp8_scalar(inout, mat, weight, scale_val, M, N, K, 1, stream);
}

static void imp_launch_gemm_fp4(
    void* out, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale,
    int N, int K, int M, int out_is_f32, int residual, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !A || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_fp4_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.block_size = 32;
        p.out_is_f32 = out_is_f32;
        p.residual   = residual;
        p.scale_2    = 1.0f;
        p.alpha      = 1.0f;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, A, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        imp_bind_buf(ctx, enc, scale, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_fp4_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale,
    int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp4(out, vec, weight, scale, N, K, 1, 0, 0, stream);
}

void gemv_fp4_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale,
    int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp4(inout, vec, weight, scale, N, K, 1, 0, 1, stream);
}

void gemv_fp4_f32_cuda(
    float* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale,
    int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_fp4(out, vec, weight, scale, N, K, 1, 1, 0, stream);
}

void gemm_fp4_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale,
    int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4(out, A, weight, scale, N, K, M, 0, 0, stream);
}

void gemm_fp4_residual_batch_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale,
    int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4(inout, A, weight, scale, N, K, M, 0, 1, stream);
}

void gemm_fp4_f32_batch_cuda(
    float* out, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale,
    int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4(out, A, weight, scale, N, K, M, 1, 0, stream);
}

void gemm_fp4_swiglu_fused_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* A,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, int M, float swiglu_limit, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !A || !gate_weight || !gate_scale || !up_weight || !up_scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_fp4_swiglu_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M            = M;
        p.N            = N;
        p.K            = K;
        p.block_size   = 32;
        p.scale_2      = 1.0f;
        p.alpha        = 1.0f;
        p.swiglu_limit = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, A, 1);
        imp_bind_buf(ctx, enc, gate_weight, 2);
        imp_bind_buf(ctx, enc, gate_scale, 3);
        imp_bind_buf(ctx, enc, up_weight, 4);
        imp_bind_buf(ctx, enc, up_scale, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_fp4_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, float swiglu_limit, cudaStream_t stream)
{
    gemm_fp4_swiglu_fused_batch_cuda(out, vec, gate_weight, gate_scale, up_weight, up_scale, N, K, 1, swiglu_limit, stream);
}

static void imp_launch_gemm_fp4_a_fp4(
    void* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale,
    const uint8_t* up_w, const uint8_t* up_s,
    int N, int K, int M, int out_is_f32, int residual, int is_swiglu, float swiglu_limit,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !A_fp4 || !A_scale || !weight || !scale) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_fp4_a_fp4_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M            = M;
        p.N            = N;
        p.K            = K;
        p.block_size   = 32;
        p.out_is_f32   = out_is_f32;
        p.residual     = residual;
        p.scale_2      = 1.0f;
        p.alpha        = 1.0f;
        p.swiglu_limit = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, A_fp4, 1);
        imp_bind_buf(ctx, enc, A_scale, 2);
        imp_bind_buf(ctx, enc, weight, 3);
        imp_bind_buf(ctx, enc, scale, 4);
        imp_bind_buf(ctx, enc, up_w ? up_w : weight, 5);
        imp_bind_buf(ctx, enc, up_s ? up_s : scale, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc setBytes:&is_swiglu length:sizeof(is_swiglu) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemm_fp4_blackwell_tensorcore_cuda(
    __nv_bfloat16* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4_a_fp4(out, A_fp4, A_scale, weight, scale, nullptr, nullptr, N, K, M, 0, 0, 0, 0.0f, stream);
}

void gemm_fp4_residual_blackwell_tensorcore_cuda(
    __nv_bfloat16* inout, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4_a_fp4(inout, A_fp4, A_scale, weight, scale, nullptr, nullptr, N, K, M, 0, 1, 0, 0.0f, stream);
}

void gemm_fp4_f32_blackwell_tensorcore_cuda(
    float* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t stream)
{
    imp_launch_gemm_fp4_a_fp4(out, A_fp4, A_scale, weight, scale, nullptr, nullptr, N, K, M, 1, 0, 0, 0.0f, stream);
}

void gemm_fp4_swiglu_blackwell_tensorcore_cuda(
    __nv_bfloat16* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, int M, float swiglu_limit, cudaStream_t stream)
{
    imp_launch_gemm_fp4_a_fp4(out, A_fp4, A_scale, gate_weight, gate_scale, up_weight, up_scale, N, K, M, 0, 0, 1, swiglu_limit, stream);
}

static void imp_launch_gemm_nvfp4(
    void* out, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, float alpha, int M, int N, int K, int out_is_f32, int residual, int relu2,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !mat || !weight || !scale_fp8) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);

        ImpQuantGemmParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.block_size = 16;
        p.out_is_f32 = out_is_f32;
        p.residual   = residual;
        p.relu2      = relu2;
        p.scale_2    = scale_2;
        p.alpha      = alpha;

        if (M >= 8 && N >= 32 && (K & 31) == 0) {
            id<MTLComputePipelineState> pso_mpp = ctx.get_pipeline("imp_gemm_nvfp4_mpp_kernel");
            if (pso_mpp) {
                id<MTLComputeCommandEncoder> enc = s->get_encoder();
                [enc setComputePipelineState:pso_mpp];
                imp_bind_buf(ctx, enc, out, 0);
                imp_bind_buf(ctx, enc, mat, 1);
                imp_bind_buf(ctx, enc, weight, 2);
                imp_bind_buf(ctx, enc, scale_fp8, 3);
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setThreadgroupMemoryLength:4096 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + 31) / 32), (NSUInteger)((N + 63) / 64), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                s->end_encoder_and_maybe_commit();
                return;
            }
        }

        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_nvfp4_batch_kernel");
        if (!pso) return;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, mat, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        imp_bind_buf(ctx, enc, scale_fp8, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_nvfp4_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(out, vec, weight, scale_fp8, scale_2, 1.0f, 1, N, K, 0, 0, 0, stream);
}

void gemv_nvfp4_relu2_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(out, vec, weight, scale_fp8, scale_2, 1.0f, 1, N, K, 0, 0, 1, stream);
}

void gemv_nvfp4_f32_cuda(
    float* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(out, vec, weight, scale_fp8, scale_2, 1.0f, 1, N, K, 1, 0, 0, stream);
}

void gemv_nvfp4_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(inout, vec, weight, scale_fp8, scale_2, 1.0f, 1, N, K, 0, 1, 0, stream);
}

void gemv_nvfp4_scaled_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, float alpha, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(inout, vec, weight, scale_fp8, scale_2, alpha, 1, N, K, 0, 1, 0, stream);
}

void gemm_nvfp4_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(out, mat, weight, scale_fp8, scale_2, 1.0f, M, N, K, 0, 0, 0, stream);
}

void gemm_nvfp4_relu2_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(out, mat, weight, scale_fp8, scale_2, 1.0f, M, N, K, 0, 0, 1, stream);
}

void gemm_nvfp4_residual_batch_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8,
    float scale_2, int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_nvfp4(inout, mat, weight, scale_fp8, scale_2, 1.0f, M, N, K, 0, 1, 0, stream);
}

static void imp_launch_gemm_q8_0(
    void* out, const __nv_bfloat16* vec, const block_q8_0* weight,
    int M, int N, int K, int out_is_f32, int residual, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !vec || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_q8_0_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.block_size = 32;
        p.out_is_f32 = out_is_f32;
        p.residual   = residual;
        p.scale_2    = 1.0f;
        p.alpha      = 1.0f;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_q8_0_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_q8_0* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(out, vec, weight, 1, rows, cols, 0, 0, stream);
}

void gemv_q8_0_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const block_q8_0* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(inout, vec, weight, 1, rows, cols, 0, 1, stream);
}

void gemv_q8_0_f32_cuda(
    float* out, const __nv_bfloat16* vec, const block_q8_0* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(out, vec, weight, 1, rows, cols, 1, 0, stream);
}

void gemm_q8_0_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_q8_0* weight,
    int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(out, vec, weight, M, N, K, 0, 0, stream);
}

void gemm_q8_0_residual_batch_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const block_q8_0* weight,
    int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(inout, vec, weight, M, N, K, 0, 1, stream);
}

void gemm_q8_0_f32_batch_cuda(
    float* out, const __nv_bfloat16* vec, const block_q8_0* weight,
    int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_q8_0(out, vec, weight, M, N, K, 1, 0, stream);
}

static void imp_launch_gemm_iq2_xxs(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const block_iq2_xxs* weight, const block_iq2_xxs* up_weight,
    int M, int N, int K, float alpha, int residual, int relu2,
    int is_swiglu, float swiglu_limit, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !vec || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemm_iq2_xxs_batch_kernel");
        if (!pso) return;

        ImpQuantGemmParamsH p{};
        p.M            = M;
        p.N            = N;
        p.K            = K;
        p.block_size   = 256;
        p.residual     = residual;
        p.relu2        = relu2;
        p.scale_2      = 1.0f;
        p.alpha        = alpha;
        p.swiglu_limit = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        imp_bind_buf(ctx, enc, up_weight ? up_weight : weight, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&is_swiglu length:sizeof(is_swiglu) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)(M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_iq2_xxs_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(out, vec, weight, nullptr, 1, rows, cols, 1.0f, 0, 0, 0, 0.0f, stream);
}

void gemv_iq2_xxs_relu2_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(out, vec, weight, nullptr, 1, rows, cols, 1.0f, 0, 1, 0, 0.0f, stream);
}

void gemv_iq2_xxs_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(inout, vec, weight, nullptr, 1, rows, cols, 1.0f, 1, 0, 0, 0.0f, stream);
}

void gemv_iq2_xxs_scaled_residual_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    float alpha, int rows, int cols, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(inout, vec, weight, nullptr, 1, rows, cols, alpha, 1, 0, 0, 0.0f, stream);
}

void gemv_iq2_xxs_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const block_iq2_xxs* w1, const block_iq2_xxs* w3,
    int N, int K, float swiglu_limit, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(out, vec, w1, w3, 1, N, K, 1.0f, 0, 0, 1, swiglu_limit, stream);
}

void gemm_iq2_xxs_relu2_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(out, vec, weight, nullptr, M, N, K, 1.0f, 0, 1, 0, 0.0f, stream);
}

void gemm_iq2_xxs_residual_batch_cuda(
    __nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight,
    int M, int N, int K, cudaStream_t stream)
{
    imp_launch_gemm_iq2_xxs(inout, vec, weight, nullptr, M, N, K, 1.0f, 1, 0, 0, 0.0f, stream);
}

void gemv_q2_k_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec, const block_q2_K* weight,
    int rows, int cols, cudaStream_t stream)
{
    if (rows <= 0 || cols <= 0 || !out || !vec || !weight) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_q2_k_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, out, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, weight, 2);
        [enc setBytes:&rows length:sizeof(rows) atIndex:3];
        [enc setBytes:&cols length:sizeof(cols) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 7) / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  8. MoE Routed Kernels (DeepSeek Cold / Mixed Hot-Cold & Nemotron NVFP4 / IQ2_XXS)
// ════════════════════════════════════════════════════════════════════════════════

void gemv_iq2_xxs_moe_swiglu_fused_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    const void* const* active_expert_ptrs,
    int w1_offset, int w3_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || !gate_buf || !vec) return;
    const bool use_active = (active_expert_ptrs != nullptr);
    const void* const* table_src = use_active
        ? active_expert_ptrs
        : (flat_expert_ptrs ? (flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts) : nullptr);
    if (!table_src) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_iq2_xxs_moe_swiglu_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, table_src, use_active ? 6 : n_experts);

        ImpDsColdMoEParamsH p{};
        p.M               = 1;
        p.N               = N;
        p.K               = K;
        p.w1_offset       = w1_offset;
        p.w3_offset       = w3_offset;
        p.n_experts       = n_experts;
        p.top_k           = 6;
        p.use_active_ptrs = use_active ? 1 : 0;
        p.swiglu_limit    = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, gate_buf, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        tbl.bind(ctx, enc, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, 6, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_iq2_xxs_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_offset, int w3_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int M,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !gate_buf || !vec || !topk_ids || !flat_expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_iq2_xxs_moe_swiglu_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts, n_experts);

        ImpDsColdMoEParamsH p{};
        p.M               = M;
        p.N               = N;
        p.K               = K;
        p.w1_offset       = w1_offset;
        p.w3_offset       = w3_offset;
        p.n_experts       = n_experts;
        p.top_k           = 6;
        p.use_active_ptrs = 0;
        p.swiglu_limit    = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, gate_buf, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        tbl.bind(ctx, enc, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, 6, (NSUInteger)M)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_q2_k_moe_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const void* const* active_expert_ptrs,
    int w2_offset,
    int N, int K,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || !down_buf || !gate_buf) return;
    const bool use_active = (active_expert_ptrs != nullptr);
    const void* const* table_src = use_active
        ? active_expert_ptrs
        : (flat_expert_ptrs ? (flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts) : nullptr);
    if (!table_src) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_q2_k_moe_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, table_src, use_active ? 6 : n_experts);

        ImpDsColdMoEParamsH p{};
        p.M               = 1;
        p.N               = N;
        p.K               = K;
        p.w2_offset       = w2_offset;
        p.n_experts       = n_experts;
        p.top_k           = 6;
        p.use_active_ptrs = use_active ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, down_buf, 0);
        imp_bind_buf(ctx, enc, gate_buf, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        tbl.bind(ctx, enc, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, 6, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_q2_k_moe_batch_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    int layer_id, int n_experts,
    int w2_offset, int N, int K, int M,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || !down_buf || !gate_buf || !topk_ids || !flat_expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_q2_k_moe_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts, n_experts);

        ImpDsColdMoEParamsH p{};
        p.M               = M;
        p.N               = N;
        p.K               = K;
        p.w2_offset       = w2_offset;
        p.n_experts       = n_experts;
        p.top_k           = 6;
        p.use_active_ptrs = 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, down_buf, 0);
        imp_bind_buf(ctx, enc, gate_buf, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        tbl.bind(ctx, enc, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, 6, (NSUInteger)M)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void build_moe_work_tiles_cuda(
    const int32_t* topk_ids,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M,
    cudaStream_t stream)
{
    if (M <= 0 || n_experts <= 0 || !topk_ids) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_build_moe_work_tiles_kernel");
        if (!pso) return;

        auto& ws = imp_mixed_moe_ws();
        int total_picks = M * 6;
        int has_type_map = (expert_type_map != nullptr) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, ws.d_hot_tiles, 0);
        imp_bind_buf(ctx, enc, ws.d_num_hot_tiles, 1);
        imp_bind_buf(ctx, enc, ws.d_cold_tiles, 2);
        imp_bind_buf(ctx, enc, ws.d_num_cold_tiles, 3);
        imp_bind_buf(ctx, enc, topk_ids, 4);
        imp_bind_buf(ctx, enc, expert_type_map, 5);
        [enc setBytes:&layer_id length:sizeof(layer_id) atIndex:6];
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:7];
        [enc setBytes:&total_picks length:sizeof(total_picks) atIndex:8];
        [enc setBytes:&has_type_map length:sizeof(has_type_map) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    if (M <= 0 || N <= 0 || K <= 0 || exact_num_tiles == 0 || !gate_buf || !vec || !flat_expert_ptrs) return;
    int launch_tiles = (exact_num_tiles > 0) ? exact_num_tiles : std::min(std::max(M * 6, 1), 3072);
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_mixed_moe_swiglu_grouped_kernel");
        if (!pso) return;

        auto& ws = imp_mixed_moe_ws();
        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts, n_experts);

        ImpMixedMoEParamsH p{};
        p.N              = N;
        p.K              = K;
        p.w1_cold_offset = w1_cold_offset;
        p.w3_cold_offset = w3_cold_offset;
        p.n_experts      = n_experts;
        p.is_hot_pass    = is_hot_pass ? 1 : 0;
        p.swiglu_limit   = swiglu_limit;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, gate_buf, 0);
        imp_bind_buf(ctx, enc, vec, 1);
        imp_bind_buf(ctx, enc, is_hot_pass ? ws.d_hot_tiles : ws.d_cold_tiles, 2);
        imp_bind_buf(ctx, enc, is_hot_pass ? ws.d_num_hot_tiles : ws.d_num_cold_tiles, 3);
        tbl.bind(ctx, enc, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)launch_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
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
    if (M <= 0 || N <= 0 || K <= 0 || exact_num_tiles == 0 || !down_buf || !gate_buf || !flat_expert_ptrs) return;
    int launch_tiles = (exact_num_tiles > 0) ? exact_num_tiles : std::min(std::max(M * 6, 1), 3072);
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_gemv_mixed_moe_down_grouped_kernel");
        if (!pso) return;

        auto& ws = imp_mixed_moe_ws();
        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, flat_expert_ptrs + (size_t)layer_id * (size_t)n_experts, n_experts);

        ImpMixedMoEParamsH p{};
        p.N              = N;
        p.K              = K;
        p.w2_cold_offset = w2_cold_offset;
        p.n_experts      = n_experts;
        p.is_hot_pass    = is_hot_pass ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, down_buf, 0);
        imp_bind_buf(ctx, enc, gate_buf, 1);
        imp_bind_buf(ctx, enc, is_hot_pass ? ws.d_hot_tiles : ws.d_cold_tiles, 2);
        imp_bind_buf(ctx, enc, is_hot_pass ? ws.d_num_hot_tiles : ws.d_num_cold_tiles, 3);
        tbl.bind(ctx, enc, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 7) / 8, (NSUInteger)launch_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

void gemv_mixed_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf,
    const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset,
    int N, int K, float swiglu_limit,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M,
    cudaStream_t stream)
{
    build_moe_work_tiles_cuda(topk_ids, expert_type_map, layer_id, n_experts, M, stream);
    gemv_mixed_moe_swiglu_grouped_pass_cuda(
        gate_buf, vec, w1_cold_offset, w3_cold_offset, N, K, swiglu_limit,
        flat_expert_ptrs, layer_id, n_experts, M, true, stream, -1);
    gemv_mixed_moe_swiglu_grouped_pass_cuda(
        gate_buf, vec, w1_cold_offset, w3_cold_offset, N, K, swiglu_limit,
        flat_expert_ptrs, layer_id, n_experts, M, false, stream, -1);
}

void gemv_mixed_moe_down_batch_cuda(
    __nv_bfloat16* down_buf,
    const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids,
    const void* const* flat_expert_ptrs,
    const uint8_t* expert_type_map,
    int layer_id, int n_experts,
    int w2_cold_offset, int N, int K, int M,
    cudaStream_t stream)
{
    build_moe_work_tiles_cuda(topk_ids, expert_type_map, layer_id, n_experts, M, stream);
    gemv_mixed_moe_down_grouped_pass_cuda(
        down_buf, gate_buf, flat_expert_ptrs, layer_id, n_experts,
        w2_cold_offset, N, K, M, true, stream, -1);
    gemv_mixed_moe_down_grouped_pass_cuda(
        down_buf, gate_buf, flat_expert_ptrs, layer_id, n_experts,
        w2_cold_offset, N, K, M, false, stream, -1);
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
    if (total_selections <= 0 || top_k <= 0 || n_experts <= 0 || !expert_offsets || !expert_token_indices || !expert_token_slots || !topk_ids) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_bin_tokens_kernel");
        if (!pso) return;
        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, expert_offsets, 0);
        imp_bind_buf(ctx, enc, expert_token_indices, 1);
        imp_bind_buf(ctx, enc, expert_token_slots, 2);
        imp_bind_buf(ctx, enc, topk_ids, 3);
        [enc setBytes:&total_selections length:sizeof(total_selections) atIndex:4];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        ImpNemotronMoEParamsH p{};
        p.M           = M;
        p.N           = N;
        p.K           = K;
        p.top_k       = top_k;
        p.n_experts   = n_experts;
        p.has_scales  = (expert_scales != nullptr) ? 1 : 0;
        p.up_s_offset = (uint64_t)up_s_offset;

        if (M > 1 && expert_offsets != nullptr && expert_token_indices != nullptr && expert_token_slots != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_nemotron_binned_up_relu2_batch_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            imp_bind_buf(ctx, enc, gate_out, 0);
            imp_bind_buf(ctx, enc, hidden_in, 1);
            imp_bind_buf(ctx, enc, expert_offsets, 2);
            imp_bind_buf(ctx, enc, expert_token_indices, 3);
            imp_bind_buf(ctx, enc, expert_token_slots, 4);
            tbl.bind(ctx, enc, 5);
            imp_bind_buf(ctx, enc, expert_scales, 6);
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)n_experts, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
        } else if (topk_ids != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_nemotron_up_relu2_batch_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            imp_bind_buf(ctx, enc, gate_out, 0);
            imp_bind_buf(ctx, enc, hidden_in, 1);
            imp_bind_buf(ctx, enc, topk_ids, 2);
            tbl.bind(ctx, enc, 3);
            imp_bind_buf(ctx, enc, expert_scales, 4);
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)top_k, (NSUInteger)M)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        size_t up_w_bytes   = (size_t)K * (size_t)(N / 2);
        size_t up_s_bytes   = (size_t)K * (size_t)(N / 16);
        size_t down_w_bytes = (size_t)N * (size_t)(K / 2);
        size_t eff_down_w   = (down_w_offset > 0) ? down_w_offset : (up_w_bytes + up_s_bytes + (size_t)down_offset_padding);
        size_t eff_down_s   = (down_s_offset > 0) ? down_s_offset : (eff_down_w + down_w_bytes);

        ImpNemotronMoEParamsH p{};
        p.M             = M;
        p.N             = N;
        p.K             = K;
        p.top_k         = top_k;
        p.n_experts     = n_experts;
        p.has_scales    = (expert_scales != nullptr) ? 1 : 0;
        p.has_weights   = (topk_weights != nullptr) ? 1 : 0;
        p.down_w_offset = (uint64_t)eff_down_w;
        p.down_s_offset = (uint64_t)eff_down_s;

        if (M > 1 && expert_offsets != nullptr && expert_token_indices != nullptr && expert_token_slots != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_nemotron_binned_down_scaled_residual_batch_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            imp_bind_atomic_bf16_u32_buf(ctx, enc, hidden_out, 0, 9);
            imp_bind_buf(ctx, enc, gate_in, 1);
            imp_bind_buf(ctx, enc, topk_weights, 2);
            imp_bind_buf(ctx, enc, expert_offsets, 3);
            imp_bind_buf(ctx, enc, expert_token_indices, 4);
            imp_bind_buf(ctx, enc, expert_token_slots, 5);
            tbl.bind(ctx, enc, 6);
            imp_bind_buf(ctx, enc, expert_scales, 7);
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            int half_rows = (N + 1) / 2;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(half_rows + 3) / 4, (NSUInteger)n_experts, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
        } else if (topk_ids != nullptr) {
            id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_nemotron_down_scaled_residual_batch_kernel");
            if (!pso) return;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso];
            imp_bind_buf(ctx, enc, hidden_out, 0);
            imp_bind_buf(ctx, enc, gate_in, 1);
            imp_bind_buf(ctx, enc, topk_ids, 2);
            imp_bind_buf(ctx, enc, topk_weights, 3);
            tbl.bind(ctx, enc, 4);
            imp_bind_buf(ctx, enc, expert_scales, 5);
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !topk_ids || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_iq2_xxs_up_relu2_m1_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        ImpNemotronMoEParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.top_k      = top_k;
        p.n_experts  = n_experts;
        p.has_scales = (expert_scales != nullptr) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, gate_out, 0);
        imp_bind_buf(ctx, enc, hidden_in, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        tbl.bind(ctx, enc, 3);
        imp_bind_buf(ctx, enc, expert_scales, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)top_k, (NSUInteger)M)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !topk_ids || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_iq2_xxs_down_scaled_residual_m1_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        ImpNemotronMoEParamsH p{};
        p.M             = M;
        p.N             = N;
        p.K             = K;
        p.top_k         = top_k;
        p.n_experts     = n_experts;
        p.has_scales    = (expert_scales != nullptr) ? 1 : 0;
        p.has_weights   = (topk_weights != nullptr) ? 1 : 0;
        p.down_w_offset = (uint64_t)down_offset_bytes;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, hidden_out, 0);
        imp_bind_buf(ctx, enc, gate_in, 1);
        imp_bind_buf(ctx, enc, topk_ids, 2);
        imp_bind_buf(ctx, enc, topk_weights, 3);
        tbl.bind(ctx, enc, 4);
        imp_bind_buf(ctx, enc, expert_scales, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !expert_offsets || !expert_token_indices || !expert_token_slots || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_iq2_xxs_binned_up_relu2_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        ImpNemotronMoEParamsH p{};
        p.M          = M;
        p.N          = N;
        p.K          = K;
        p.top_k      = top_k;
        p.n_experts  = n_experts;
        p.has_scales = (expert_scales != nullptr) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_buf(ctx, enc, gate_out, 0);
        imp_bind_buf(ctx, enc, hidden_in, 1);
        imp_bind_buf(ctx, enc, expert_offsets, 2);
        imp_bind_buf(ctx, enc, expert_token_indices, 3);
        imp_bind_buf(ctx, enc, expert_token_slots, 4);
        tbl.bind(ctx, enc, 5);
        imp_bind_buf(ctx, enc, expert_scales, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N + 3) / 4, (NSUInteger)n_experts, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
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
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !expert_offsets || !expert_token_indices || !expert_token_slots || !expert_ptrs) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso = ctx.get_pipeline("imp_moe_iq2_xxs_binned_down_scaled_residual_batch_kernel");
        if (!pso) return;

        ImpResolvedPtrTable tbl;
        tbl.resolve(ctx, s, expert_ptrs, n_experts);

        ImpNemotronMoEParamsH p{};
        p.M             = M;
        p.N             = N;
        p.K             = K;
        p.top_k         = top_k;
        p.n_experts     = n_experts;
        p.has_scales    = (expert_scales != nullptr) ? 1 : 0;
        p.has_weights   = (topk_weights != nullptr) ? 1 : 0;
        p.down_w_offset = (uint64_t)down_offset_bytes;

        id<MTLComputeCommandEncoder> enc = s->get_encoder();
        [enc setComputePipelineState:pso];
        imp_bind_atomic_bf16_u32_buf(ctx, enc, hidden_out, 0, 9);
        imp_bind_buf(ctx, enc, gate_in, 1);
        imp_bind_buf(ctx, enc, topk_weights, 2);
        imp_bind_buf(ctx, enc, expert_offsets, 3);
        imp_bind_buf(ctx, enc, expert_token_indices, 4);
        imp_bind_buf(ctx, enc, expert_token_slots, 5);
        tbl.bind(ctx, enc, 6);
        imp_bind_buf(ctx, enc, expert_scales, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        int half_rows = (N + 1) / 2;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(half_rows + 3) / 4, (NSUInteger)n_experts, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        s->end_encoder_and_maybe_commit();
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  9. Nemotron Mamba-2 SSM Step & Sequential Batch Step (+ Speculative Slot Saves)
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
    if (M <= 0 || num_heads <= 0 || head_dim <= 0 || !ssm_out_batch || !in_proj_batch || !conv1d_w || !conv_state || !A_log || !ssm_state) return;
    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        MetalStreamObj* s = imp_get_stream(stream);
        id<MTLComputePipelineState> pso_conv = ctx.get_pipeline("imp_mamba2_conv_batch_kernel");
        id<MTLComputePipelineState> pso_ssm  = ctx.get_pipeline("imp_mamba2_ssm_step_batch_kernel");
        id<MTLComputePipelineState> pso_norm = ctx.get_pipeline("imp_mamba2_group_norm_batch_kernel");
        if (!pso_conv || !pso_ssm || !pso_norm) return;

        int intermediate_size = num_heads * head_dim;
        int conv_channels     = intermediate_size + 2048; // 2 * 8 * 128
        int in_proj_stride    = intermediate_size + conv_channels + num_heads;
        int dt_offset         = intermediate_size + conv_channels;
        int group_size        = std::max(1, intermediate_size / 8);

        void* conv_ptr = conv_buf_batch
            ? (void*)conv_buf_batch
            : imp_mamba2_scratch().get_conv((size_t)M * (size_t)conv_channels * sizeof(__nv_bfloat16));
        void* temp_ptr = temp_out_batch
            ? (void*)temp_out_batch
            : imp_mamba2_scratch().get_temp((size_t)M * (size_t)intermediate_size * sizeof(float));

        ImpMamba2ParamsH p{};
        p.num_heads         = num_heads;
        p.head_dim          = head_dim;
        p.intermediate_size = intermediate_size;
        p.conv_channels     = conv_channels;
        p.in_proj_stride    = in_proj_stride;
        p.in_proj_offset    = intermediate_size;
        p.dt_offset         = dt_offset;
        p.group_size        = group_size;
        p.M                 = M;
        p.eps               = rms_norm_eps;
        p.has_conv_bias     = (conv1d_b != nullptr) ? 1 : 0;
        p.has_D             = (D != nullptr) ? 1 : 0;
        p.has_dt_bias       = (dt_bias != nullptr) ? 1 : 0;
        p.has_norm_w        = (norm_w != nullptr) ? 1 : 0;
        p.has_slot0         = (conv_state_slot0 != nullptr && ssm_state_slot0 != nullptr) ? 1 : 0;
        p.has_slot1         = (conv_state_slot1 != nullptr && ssm_state_slot1 != nullptr) ? 1 : 0;
        p.has_slot2         = (conv_state_slot2 != nullptr && ssm_state_slot2 != nullptr) ? 1 : 0;

        {
            ImpMamba2ParamsH pc = p;
            pc.has_slot0 = (conv_state_slot0 != nullptr) ? 1 : 0;
            pc.has_slot1 = (conv_state_slot1 != nullptr) ? 1 : 0;
            pc.has_slot2 = (conv_state_slot2 != nullptr) ? 1 : 0;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_conv];
            imp_bind_buf(ctx, enc, conv_ptr, 0);
            imp_bind_buf(ctx, enc, in_proj_batch, 1);
            imp_bind_buf(ctx, enc, conv1d_w, 2);
            imp_bind_buf(ctx, enc, conv1d_b, 3);
            imp_bind_buf(ctx, enc, conv_state, 4);
            imp_bind_buf(ctx, enc, conv_state_slot0, 5);
            imp_bind_buf(ctx, enc, conv_state_slot1, 6);
            imp_bind_buf(ctx, enc, conv_state_slot2, 7);
            [enc setBytes:&pc length:sizeof(pc) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(conv_channels + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            ImpMamba2ParamsH ps = p;
            ps.has_slot0 = (ssm_state_slot0 != nullptr) ? 1 : 0;
            ps.has_slot1 = (ssm_state_slot1 != nullptr) ? 1 : 0;
            ps.has_slot2 = (ssm_state_slot2 != nullptr) ? 1 : 0;
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_ssm];
            imp_bind_buf(ctx, enc, temp_ptr, 0);
            imp_bind_buf(ctx, enc, conv_ptr, 1);
            imp_bind_buf(ctx, enc, in_proj_batch, 2);
            imp_bind_buf(ctx, enc, A_log, 3);
            imp_bind_buf(ctx, enc, D, 4);
            imp_bind_buf(ctx, enc, dt_bias, 5);
            imp_bind_buf(ctx, enc, ssm_state, 6);
            imp_bind_buf(ctx, enc, ssm_state_slot0, 7);
            imp_bind_buf(ctx, enc, ssm_state_slot1, 8);
            imp_bind_buf(ctx, enc, ssm_state_slot2, 9);
            [enc setBytes:&ps length:sizeof(ps) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            s->end_encoder_and_maybe_commit();
        }
        {
            id<MTLComputeCommandEncoder> enc = s->get_encoder();
            [enc setComputePipelineState:pso_norm];
            imp_bind_buf(ctx, enc, ssm_out_batch, 0);
            imp_bind_buf(ctx, enc, temp_ptr, 1);
            imp_bind_buf(ctx, enc, norm_w, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(8, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->end_encoder_and_maybe_commit();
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
    mamba2_nemotron_step_batch_cuda(
        ssm_out, in_proj, conv1d_w, conv1d_b, conv_state,
        A_log, D, dt_bias, norm_w, ssm_state,
        conv_buf, temp_out, 1, rms_norm_eps, stream,
        num_heads, head_dim,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}
