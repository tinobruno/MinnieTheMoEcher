// ============================================================================
//  Qwen4 Model Family Native MinnieTheMoEcher Engine Implementation
// ============================================================================
//  Isolated in `src/models/qwen4/` (branch `models/qwen4`) with zero changes
//  to `src/models/model_qwen4.inl` (`QWEN4_EXP` / Qwen 3.8 Flash-Next).
//
//  Architecture (`Qwen/Qwen4-35B-A3B` & parameterized Qwen4 family variants):
//    - Hybrid Gated DeltaNet (GDN, consecutive repeat_interleave head grouping)
//      + Query-Sparse Full Attention (QSA, 4x compressed top-K indexer + 3D M-RoPE)
//    - 4-Stream Gated Residual Hyper-Connections (`hc_count = 4, lowrank = 256`)
//    - Layer-1 Per-Layer N-Gram Embedding (PLE, 16-head 2/3-gram MMap table)
//    - Sparse MoE (`256` experts, Top-`8` normalized softmax) + Sigmoid Shared Expert
//    - Native 1-Layer NextN Multi-Token Prediction (`mtp.layers.0` QSA + MoE)
//    - Native 27-Block Vision Tower (`vision.bin`, on-demand lazy load/unload)
//    - 3-Tier Expert Cache engineered for 16GB VRAM GPUs:
//        * Tier 1A: Static Hot L1 VRAM (ranked by `expert_freq.bin`)
//        * Tier 1B: Per-Layer Dynamic LRU L1 VRAM
//        * Tier 2:  Contiguous Pinned Host RAM (Mapped Zero-Copy / Async DMA)
//        * Tier 2.5: Unpinned Host RAM (Hybrid AVX2 CPU compute via CpuMoEExpertPool)
//        * Tier 3:  Direct NVMe SSD Fallback (`experts.bin`)
// ============================================================================

struct Qwen4FamilyLayerWeights {
    static constexpr int MAX_EXPERTS   = 512;
    static constexpr int MAX_LRU_SLOTS = 64;

    bool is_qsa    = false;
    int  device_id = 0;

    // 4-stream Gated Residual Hyper-Connection weights (VRAM)
    void* d_hc_attn_norm   = nullptr; // F32 [hc_total] (pre-baked 1 + w)
    void* d_hc_attn_down   = nullptr; // BF16 [hc_lowrank, hc_total]
    void* d_hc_attn_up     = nullptr; // BF16 [hc_total, hc_lowrank]
    void* d_hc_attn_inject = nullptr; // BF16 [hc_count, hc_total]

    void* d_hc_ffn_norm    = nullptr; // F32 [hc_total] (pre-baked 1 + w)
    void* d_hc_ffn_down    = nullptr; // BF16 [hc_lowrank, hc_total]
    void* d_hc_ffn_up      = nullptr; // BF16 [hc_total, hc_lowrank]
    void* d_hc_ffn_inject  = nullptr; // BF16 [hc_count, hc_total]

    // GDN weights & recurrent state (`!is_qsa`)
    void* d_gdn_qkv      = nullptr; int32_t gdn_qkv_type = 0;
    void* d_gdn_z        = nullptr; int32_t gdn_z_type   = 0;
    void* d_gdn_a        = nullptr; // BF16 [gdn_v_heads, hidden_size]
    void* d_gdn_b        = nullptr; // BF16 [gdn_v_heads, hidden_size]
    void* d_gdn_conv1d   = nullptr; // F32 [gdn_qkv_dim, 4]
    void* d_gdn_ssm_a    = nullptr; // F32 [gdn_v_heads] (-exp(A_log))
    void* d_gdn_dt_bias  = nullptr; // F32 [gdn_v_heads]
    void* d_gdn_ssm_norm = nullptr; // F32 [gdn_head_dim] (1-centered)
    void* d_gdn_out      = nullptr; int32_t gdn_out_type = 0;

    float* d_gdn_conv_state   = nullptr; // F32 [3 * gdn_qkv_dim]
    float* d_gdn_ssm_state    = nullptr; // F32 [gdn_v_heads * head_dim * head_dim]
    float* d_gdn_conv_m0_snap = nullptr; // MTP M>=2 rollback snapshot after m=0
    float* d_gdn_ssm_m0_snap  = nullptr; // MTP M>=2 rollback snapshot after m=0
    float* d_gdn_conv_m1_snap = nullptr; // MTP M>=3 zero-re-advance rollback snapshot after m=1
    float* d_gdn_ssm_m1_snap  = nullptr; // MTP M>=3 zero-re-advance rollback snapshot after m=1

    // QSA weights, KV cache & 4x compressed Sparse Indexer cache (`is_qsa`)
    void* d_qsa_q          = nullptr; int32_t qsa_q_type   = 0;
    void* d_qsa_k          = nullptr; int32_t qsa_k_type   = 0;
    void* d_qsa_v          = nullptr; int32_t qsa_v_type   = 0;
    void* d_qsa_q_norm     = nullptr; // F32 [qsa_head_dim] (1 + w)
    void* d_qsa_k_norm     = nullptr; // F32 [qsa_head_dim] (1 + w)
    void* d_qsa_out        = nullptr; int32_t qsa_out_type = 0;
    void* d_qsa_idx_q      = nullptr; // BF16 [idx_q_heads * idx_head_dim, hidden_size]
    void* d_qsa_idx_k      = nullptr; // BF16 [idx_head_dim, hidden_size]
    void* d_qsa_idx_q_norm = nullptr; // F32 [idx_head_dim] (1 + w)
    void* d_qsa_idx_k_norm = nullptr; // F32 [idx_head_dim] (1 + w)

    uint16_t* d_qsa_k_cache          = nullptr; // BF16 [max_seq_len, qsa_kv_dim]
    uint16_t* d_qsa_v_cache          = nullptr; // BF16 [max_seq_len, qsa_kv_dim]
    float*    d_qsa_idx_pooled       = nullptr; // F32 [max_blocks, idx_head_dim]
    float*    d_qsa_idx_tail         = nullptr; // F32 [idx_block_size, idx_head_dim + 3]
    float*    d_qsa_idx_tail_m0_snap = nullptr; // MTP M>=2 rollback snapshot after m=0
    float*    d_qsa_idx_tail_m1_snap = nullptr; // MTP M>=3 zero-re-advance rollback snapshot after m=1

    // MoE Router + Shared Expert (VRAM)
    void* d_moe_gate_inp       = nullptr; int32_t moe_gate_inp_type       = 0;
    void* d_moe_gate_inp_shexp = nullptr; int32_t moe_gate_inp_shexp_type = 0;
    void* d_moe_gate_shexp     = nullptr; int32_t moe_gate_shexp_type     = 0;
    void* d_moe_up_shexp       = nullptr; int32_t moe_up_shexp_type       = 0;
    void* d_moe_down_shexp     = nullptr; int32_t moe_down_shexp_type     = 0;

    // Routed Expert layout in `experts.bin` ([gate_e | up_e | down_e])
    int32_t  moe_gate_exp_type = 0; size_t gate_exp_bytes = 0; size_t gate_exp_row_bytes = 0;
    int32_t  moe_up_exp_type   = 0; size_t up_exp_bytes   = 0; size_t up_exp_row_bytes   = 0;
    int32_t  moe_down_exp_type = 0; size_t down_exp_bytes = 0; size_t down_exp_row_bytes = 0;
    size_t   expert_blob_bytes = 0;
    uint64_t layer_file_offset = 0;

    // 3-Tier Expert Pointers
    uint8_t*  d_all_vram_base               = nullptr; // Non-null when 100% of layer experts fit contiguously in L1 VRAM
    bool      all_decode_gpu_accessible     = false;
    uint8_t*  d_vram_exp_ptr[MAX_EXPERTS]   = {nullptr};
    uint8_t*  d_mapped_exp_ptr[MAX_EXPERTS] = {nullptr};
    uint8_t** d_vram_exp_table              = nullptr;
    uint8_t** h_vram_exp_table              = nullptr;
    uint8_t** d_decode_exp_table            = nullptr;
    uint8_t** h_decode_exp_table            = nullptr;
    bool      is_static_vram[MAX_EXPERTS]   = {false};
    int8_t    exp_lru_slot[MAX_EXPERTS]     = {0};

    int      n_lru_slots                        = 0;
    uint8_t* d_lru_base                         = nullptr;
    int32_t  lru_slot_eid[MAX_LRU_SLOTS]        = {0};
    uint64_t lru_slot_last_used[MAX_LRU_SLOTS]  = {0};
    uint64_t lru_slot_epoch[MAX_LRU_SLOTS]      = {0};

    uint8_t* h_pinned_exp_ptr[MAX_EXPERTS]   = {nullptr};
    uint8_t* h_unpinned_exp_ptr[MAX_EXPERTS] = {nullptr};
};

struct Qwen4FamilyRuntimeState {
#if defined(__APPLE__) || defined(USE_CPU)
    static constexpr int MAX_PREFILL_CHUNK = 1024;
#else
    static constexpr int MAX_PREFILL_CHUNK = 512;
#endif
    static constexpr int MAX_MTP_K         = 4;
    static constexpr int MAX_MTP_VERIFY    = 8;

    bool loaded   = false;
    int  num_gpus = 1;
    int  pp_split_layer = 40;
    bool all_experts_vram_resident = false;

    moecher::qwen4::Qwen4FamilyConfig qcfg;
    moecher::qwen4::Qf4Dims           dims;

    moecher::platform::MemoryMappedFile ple_mmap;
    FILE* experts_fp = nullptr;

    // Host-resident token embedding table (0 MiB permanent VRAM; staged per token/chunk!)
    uint8_t* h_token_embd          = nullptr;
    int32_t  token_embd_type       = 0;
    size_t   token_embd_row_bytes  = 0;
    uint8_t* h_embd_stage          = nullptr; // Pinned [MAX_PREFILL_CHUNK * token_embd_row_bytes]
    int32_t* h_embd_row_idx        = nullptr; // Pinned [MAX_PREFILL_CHUNK]
    void*    d_embd_stage_dev[2]   = {nullptr, nullptr};
    int32_t* d_embd_row_idx_dev[2] = {nullptr, nullptr};

    // Trunk output Hyper-Connection mixer + LM head
    void* d_out_hc_norm    = nullptr; // F32 [hc_total]
    void* d_out_hc_down    = nullptr; // BF16 [hc_lowrank, hc_total]
    void* d_out_hc_up      = nullptr; // BF16 [hc_total, hc_lowrank]
    void* d_output_dev[2]  = {nullptr, nullptr};
    int32_t output_type    = 0;

    // Layer-1 PLE N-gram memory (`ple_ngram.bin` MMap + small VRAM projections)
    bool           has_ple           = false;
    bool           ple_fully_warm    = false;
    int32_t        ple_type          = 20; // default IQ4_NL
    size_t         ple_head_row_bytes = 0;
    size_t         ple_total_rows    = 0;
    const uint8_t* mmap_ple_base     = nullptr;
    std::vector<int64_t> ple_multipliers;      // [ngram_size]
    std::vector<int64_t> ple_head_offsets;     // [ple_n_heads]
    std::vector<int64_t> ple_head_vocab_sizes; // [ple_n_heads]

    void*   d_ple_norm_q       = nullptr;
    void*   d_ple_norm_k       = nullptr;
    void*   d_ple_norm_c       = nullptr;
    void*   d_ple_key          = nullptr; int32_t ple_key_type  = 0;
    void*   d_ple_val          = nullptr; int32_t ple_val_type  = 0;
    void*   d_ple_conv1d       = nullptr; int32_t ple_conv_type = 0;
    float*  d_ple_conv_state   = nullptr; // F32 [ple_hist_len * hc_total]
    float*  d_ple_conv_m0_snap = nullptr; // F32 [ple_hist_len * hc_total]
    float*  d_ple_conv_m1_snap = nullptr; // F32 [ple_hist_len * hc_total]
    uint8_t* h_ple_stage       = nullptr; // Pinned [MAX_PREFILL_CHUNK * ple_n_heads * ple_head_row_bytes]
    void*    d_ple_stage       = nullptr;
    float*   d_ple_emb_f32     = nullptr; // [MAX_PREFILL_CHUNK, ple_embed_dim]
    void*    d_ple_emb_q8_1    = nullptr; // [MAX_PREFILL_CHUNK, q8_1(ple_embed_dim)]
    std::vector<int32_t> token_history;

    // Native NextN MTP weights & working buffers
    bool    has_mtp            = false;
    bool    has_m1_snap        = false;
    bool    mtp_R_valid        = false;
    void*   d_mtp_draft_head_dev[2] = {nullptr, nullptr}; // Fast Q2_K transcoded draft LM head (verified losslessly vs exact Q8_0 d_output_dev)
    int32_t mtp_draft_head_type     = 0;
    void*   d_mtp_pre_norm_emb = nullptr; // F32 [hidden_size]
    void*   d_mtp_pre_norm_hid = nullptr; // F32 [hc_total]
    void*   d_mtp_fc_emb       = nullptr; int32_t mtp_fc_emb_type = 0;
    void*   d_mtp_fc_hid       = nullptr; int32_t mtp_fc_hid_type = 0;
    void*   d_mtp_hc_head_norm = nullptr; // F32 [hc_total]
    void*   d_mtp_hc_head_down = nullptr; // BF16 [hc_lowrank, hc_total]
    void*   d_mtp_hc_head_up   = nullptr; // BF16 [hc_total, hc_lowrank]
    float*  d_mtp_R_last       = nullptr; // F32 [hc_total] (trunk pre-mixer state at pos - 1)
    float*  d_mtp_R_chain      = nullptr; // F32 [hc_total] (chained step k-1 MTP state)
    float*  d_mtp_R_work       = nullptr; // F32 [MAX_PREFILL_CHUNK * hc_total]
    float*  d_mtp_verify_R_pair = nullptr; // F32 [MAX_MTP_VERIFY * hc_total]
    float*  d_mtp_logits       = nullptr; // F32 [vocab_size]
    float*  d_verify_logits    = nullptr; // F32 [(MAX_MTP_K + 1) * vocab_size]
    int32_t* h_mtp_draft_tok   = nullptr; // Pinned [MAX_MTP_K]
    int     cached_im_end_id   = -2;

    // Multimodal 3D M-RoPE offset (`grid_s - num_image_tokens` after image prefill)
    int      mrope_delta        = 0;
    int32_t* h_mrope_pos        = nullptr; // Pinned [MAX_PREFILL_CHUNK * 3]
    int32_t* d_mrope_pos_dev[2] = {nullptr, nullptr};

    // Per-GPU activation & scratch buffers
    void*    d_bf16_ws_dev[2]      = {nullptr, nullptr};
    size_t   bf16_ws_bytes         = 0;
    float*   d_R_dev[2]            = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, hc_total]
    float*   d_x_dev[2]            = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, hidden_size]
    void*    d_x_q8_1_dev[2]       = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, q8_1(hidden_size)]
    float*   d_hc_gates_dev[2]     = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, hc_count]
    float*   d_sub_out_dev[2]      = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, hidden_size]
    float*   d_scratch_dev[2]      = {nullptr, nullptr}; // shared layer scratch
    void*    d_q8_scratch_dev[2]   = {nullptr, nullptr}; // shared Q8_1 scratch
    int32_t* d_sel_indices_dev[2]  = {nullptr, nullptr}; // QSA selected indices + counts
    int32_t* d_top_idx_dev[2]      = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, top_k]
    float*   d_top_w_dev[2]        = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK, top_k]
    float*   d_shexp_gate_dev[2]   = {nullptr, nullptr}; // [MAX_PREFILL_CHUNK]
    float*   d_down_all_dev[2]     = {nullptr, nullptr}; // [(top_k + 1) * hidden_size]
    void*    d_q8_interm_dev[2]    = {nullptr, nullptr}; // MoE intermediate Q8_1 + F32

    // Host/Device staging for Hybrid MoE misses & batched prefill
    int32_t* h_top_idx             = nullptr; // Pinned [MAX_PREFILL_CHUNK * 16]
    float*   h_top_w               = nullptr; // Pinned [MAX_PREFILL_CHUNK * 16]
    void*    h_x_q8_1              = nullptr; // Pinned [q8_1(hidden_size)]
    float*   h_cpu_moe_out         = nullptr; // Pinned Mapped [hidden_size]
    float*   d_cpu_moe_out_dev[2]  = {nullptr, nullptr};
    size_t   max_expert_blob_bytes = 0;
    uint8_t* h_bounce_exp          = nullptr; // Pinned [16 * max_expert_blob_bytes]
    uint8_t* d_miss_stage_dev[2]   = {nullptr, nullptr}; // Device [64 * max_expert_blob_bytes] for decode/prefill misses
    moecher::qwen4::Qf4ActiveExpertPtrs* h_miss_ptrs      = nullptr;
    moecher::qwen4::Qf4ActiveExpertPtrs* d_miss_ptrs_dev[2] = {nullptr, nullptr};
    const uint8_t** h_prefill_blobs = nullptr; // Pinned [2 * 256]
    const uint8_t** d_prefill_blobs_dev[2] = {nullptr, nullptr};
    moecher::qwen4::Qf4PrefillTask* h_prefill_tasks = nullptr; // Pinned [MAX_PREFILL_CHUNK * 16]
    moecher::qwen4::Qf4PrefillTask* d_prefill_tasks_dev[2] = {nullptr, nullptr};
    moecher::qwen4::Qf4MoETileTask* h_tile_tasks = nullptr;    // Pinned [MAX_PREFILL_CHUNK * 16]
    moecher::qwen4::Qf4MoETileTask* d_tile_tasks_dev[2] = {nullptr, nullptr};
    int32_t* d_n_tiles_dev[2] = {nullptr, nullptr};

    uint64_t lru_clock       = 1;
    uint64_t cur_token_epoch = 1;

    uint64_t stat_l1_static_hits    = 0;
    uint64_t stat_l1_lru_hits       = 0;
    uint64_t stat_l2_pinned_hits    = 0;
    uint64_t stat_l25_unpinned_hits = 0;
    uint64_t stat_l3_ssd_reads      = 0;
    uint64_t stat_cpu_computed      = 0;

    cudaStream_t copy_stream_dev[2]          = {nullptr, nullptr};
    cudaEvent_t  router_event_dev[2]         = {nullptr, nullptr};
    cudaEvent_t  stage_ready_event_dev[2]    = {nullptr, nullptr};
    cudaEvent_t  wave_ready_event_dev[2][2]  = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t  stage_free_event_dev[2][2]  = {{nullptr, nullptr}, {nullptr, nullptr}};

    std::vector<Qwen4FamilyLayerWeights> layers; // size = num_layers (+ 1 if has_mtp)
    std::vector<void*> device_allocs_dev[2];
    std::vector<void*> pinned_allocs;
    std::vector<void*> unpinned_allocs;

    void* alloc_vram(size_t nbytes, int dev = 0) {
        if (nbytes == 0) nbytes = 16;
        if (num_gpus > 1) CUDA_CHECK(cudaSetDevice(dev));
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, nbytes));
        device_allocs_dev[dev].push_back(p);
        return p;
    }

    void* upload_vram(const void* src, size_t nbytes, int dev = 0) {
        void* p = alloc_vram(nbytes, dev);
        CUDA_CHECK(cudaMemcpy(p, src, nbytes, cudaMemcpyHostToDevice));
        return p;
    }

    ~Qwen4FamilyRuntimeState() {
        for (int dev = 0; dev < num_gpus; ++dev) {
            if (num_gpus > 1) cudaSetDevice(dev);
            for (int b = 0; b < 2; ++b) {
                if (wave_ready_event_dev[dev][b]) cudaEventDestroy(wave_ready_event_dev[dev][b]);
                if (stage_free_event_dev[dev][b]) cudaEventDestroy(stage_free_event_dev[dev][b]);
            }
            if (stage_ready_event_dev[dev]) cudaEventDestroy(stage_ready_event_dev[dev]);
            if (router_event_dev[dev])      cudaEventDestroy(router_event_dev[dev]);
            if (copy_stream_dev[dev])       cudaStreamDestroy(copy_stream_dev[dev]);
            for (void* p : device_allocs_dev[dev]) if (p) cudaFree(p);
            device_allocs_dev[dev].clear();
        }
        if (num_gpus > 1) cudaSetDevice(0);
        for (void* p : pinned_allocs)   if (p) cudaFreeHost(p);
        for (void* p : unpinned_allocs) if (p) std::free(p);
        pinned_allocs.clear();
        unpinned_allocs.clear();
        if (experts_fp) {
            std::fclose(experts_fp);
            experts_fp = nullptr;
        }
        ple_mmap.close();
    }
};

std::unique_ptr<Qwen4FamilyRuntimeState> qwen4_family_state_;

void apply_sampling_defaults_qwen4_family() {
    if (cfg_.bos_token_id == 0) cfg_.bos_token_id = 248044;
    if (cfg_.eos_token_id <= 1) cfg_.eos_token_id = 248044;
    if (cfg_.default_temperature < 0.0f)        cfg_.default_temperature        = 1.00f;
    if (cfg_.default_top_p < 0.0f)              cfg_.default_top_p              = 0.95f;
    if (cfg_.default_top_k < 0)                 cfg_.default_top_k              = 20;
    if (cfg_.default_min_p < 0.0f)              cfg_.default_min_p              = 0.00f;
    if (cfg_.default_repetition_penalty < 0.0f) cfg_.default_repetition_penalty = 1.00f;
    if (cfg_.default_presence_penalty < 0.0f)   cfg_.default_presence_penalty   = 0.00f;
    if (cfg_.default_reasoning_effort.empty())  cfg_.default_reasoning_effort   = "high";
    if (cfg_.default_thinking_budget < 0)       cfg_.default_thinking_budget    = 0;
}

bool qwen4_family_all_vram() const {
    return qwen4_family_state_ && qwen4_family_state_->loaded && qwen4_family_state_->all_experts_vram_resident;
}

bool load_qwen4_family(
    const json& manifest,
    const std::filesystem::path& base_dir,
    float max_vram_gb,
    float dram_cache_gb)
{
    qwen4_family_state_ = std::make_unique<Qwen4FamilyRuntimeState>();
    auto& st = *qwen4_family_state_;
    st.qcfg.from_manifest(manifest);
    const auto& qc = st.qcfg;

    // Populate Qf4Dims kernel descriptor from parameterized Qwen4FamilyConfig
    st.dims.hidden_size      = qc.hidden_size;
    st.dims.hc_count         = qc.hc_count;
    st.dims.hc_lowrank       = qc.hc_lowrank;
    st.dims.gdn_k_heads      = qc.gdn_k_heads;
    st.dims.gdn_v_heads      = qc.gdn_v_heads;
    st.dims.gdn_head_dim     = qc.gdn_v_head_dim;
    st.dims.gdn_sigmoid_gate = qc.gdn_sigmoid_gate;
    st.dims.qsa_q_heads      = qc.qsa_q_heads;
    st.dims.qsa_kv_heads     = qc.qsa_kv_heads;
    st.dims.qsa_head_dim     = qc.qsa_head_dim;
    st.dims.rope_dim         = qc.rope_dim;
    st.dims.rope_theta       = qc.rope_theta;
    st.dims.mrope_sec_t      = qc.mrope_section[0];
    st.dims.mrope_sec_h      = qc.mrope_section[1];
    st.dims.mrope_sec_w      = qc.mrope_section[2];
    st.dims.idx_q_heads      = qc.indexer_q_heads;
    st.dims.idx_head_dim     = qc.indexer_head_dim;
    st.dims.idx_block_size   = qc.indexer_compress_ratio;
    st.dims.idx_topk         = qc.indexer_budget;
    st.dims.n_experts        = qc.n_routed_experts;
    st.dims.top_k            = qc.n_experts_per_tok;
    st.dims.moe_inter        = qc.moe_inter_size;
    st.dims.shared_inter     = qc.shared_inter_size;
    st.dims.norm_topk_prob   = qc.norm_topk_prob;
    st.dims.ple_embed_dim    = qc.ple_embed_dim;

    st.num_gpus = num_gpus_;
    st.pp_split_layer = (st.num_gpus > 1) ? (qc.num_layers / 2) : qc.num_layers;
    const int out_dev = (st.num_gpus > 1) ? 1 : 0;

    if (!manifest.contains("dense_bin") || !manifest.contains("expert_bin") ||
        !manifest.contains("dense_tensors") || !manifest.contains("expert_layout")) {
        LOG_ERROR("[Qwen4] Manifest missing native Minnie pack fields (dense_bin / expert_bin / dense_tensors / expert_layout). Run scripts/quantize_qwen4.py first.");
        return false;
    }

    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaStreamCreateWithFlags(&st.copy_stream_dev[dev], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.router_event_dev[dev], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.stage_ready_event_dev[dev], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[dev], st.copy_stream_dev[dev]));
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st.wave_ready_event_dev[dev][b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&st.stage_free_event_dev[dev][b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(st.stage_free_event_dev[dev][b], st.copy_stream_dev[dev]));
        }
    }
    if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(0));
    (void)moecher::cpu_moe::CpuMoEExpertPool::instance();

    // Allocate 56 MiB+ BF16 Tensor Core / Metal matmul2d workspace per GPU (fits dense Q8_0->BF16 + X_bf16 AND Grouped MoE matmul2d!)
    const size_t max_ws_cols = std::max<size_t>({(size_t)st.dims.hc_total(), (size_t)st.dims.gdn_qkv_dim(), (size_t)2 * st.dims.qsa_q_dim(), (size_t)qc.vocab_size});
    const size_t moe_mpp_ws_bytes = ((size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * qc.n_experts_per_tok *
        ((size_t)(qc.hidden_size + qc.moe_inter_size) * sizeof(uint16_t) + sizeof(int32_t) + sizeof(float))) + 2ULL * 1024 * 1024;
    st.bf16_ws_bytes = std::max<size_t>({
        56ULL * 1024 * 1024,
        moe_mpp_ws_bytes,
        ((size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * st.dims.hc_total() + max_ws_cols + 4096) * sizeof(uint16_t)
    });
    for (int dev = 0; dev < st.num_gpus; ++dev) {
        st.d_bf16_ws_dev[dev] = st.alloc_vram(st.bf16_ws_bytes, dev);
    }
    if (st.num_gpus > 1) set_active_pp_device(0);
    moecher::qwen4::qf4_bind_workspace_cuda(0, cublas_handle_, st.d_bf16_ws_dev[0], st.bf16_ws_bytes);

    // 1. Map `resident.bin`, upload dense weights, then close MMap immediately
    const std::filesystem::path dense_bin_path  = base_dir / manifest.value("dense_bin", "resident.bin");
    const std::filesystem::path expert_bin_path = base_dir / manifest.value("expert_bin", "experts.bin");
    const std::filesystem::path freq_bin_path   = base_dir / manifest.value("expert_freq_bin", "expert_freq.bin");

    moecher::platform::MemoryMappedFile resident_mmap;
    LOG_INFO("[Qwen4] Mapping resident pack: %s", dense_bin_path.string().c_str());
    if (!resident_mmap.open_read(dense_bin_path.string())) {
        LOG_ERROR("[Qwen4] Failed to open resident.bin: %s", dense_bin_path.string().c_str());
        return false;
    }
    const uint8_t* res_base = (const uint8_t*)resident_mmap.data();
    const auto& dense_map = manifest["dense_tensors"];

    auto require_dense = [&](const std::string& name, int32_t* out_type, size_t* out_nbytes) -> const uint8_t* {
        if (!dense_map.contains(name)) {
            LOG_ERROR("[Qwen4] Missing dense tensor in resident.bin: %s", name.c_str());
            return nullptr;
        }
        const auto& ti = dense_map[name];
        if (out_type)   *out_type   = ti["ggml_type"].get<int32_t>();
        if (out_nbytes) *out_nbytes = ti["nbytes"].get<size_t>();
        return res_base + ti["offset"].get<uint64_t>();
    };

    auto upload_dense = [&](const std::string& name, int32_t* out_type = nullptr, int dev = 0) -> void* {
        size_t nb = 0;
        const uint8_t* ptr = require_dense(name, out_type, &nb);
        if (!ptr) return nullptr;
        return st.upload_vram(ptr, nb, dev);
    };

    auto upload_as_bf16 = [&](const std::string& name, int rows, int cols, int dev = 0) -> void* {
        int32_t gt = 0;
        size_t nb = 0;
        const uint8_t* ptr = require_dense(name, &gt, &nb);
        if (!ptr) return nullptr;
        if (gt == 30) { // Already BF16
            return st.upload_vram(ptr, nb, dev);
        }
        if (st.num_gpus > 1 && active_pp_dev_ != dev) set_active_pp_device(dev);
        void* d_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw, nb));
        CUDA_CHECK(cudaMemcpy(d_raw, ptr, nb, cudaMemcpyHostToDevice));
        void* d_bf16 = st.alloc_vram((size_t)rows * cols * sizeof(uint16_t), dev);
        moecher::qwen4::qf4_dequant_to_bf16_cuda(gt, d_raw, (uint16_t*)d_bf16, rows, cols, main_stream_);
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        CUDA_CHECK(cudaFree(d_raw));
        if (st.num_gpus > 1 && active_pp_dev_ != 0) set_active_pp_device(0);
        return d_bf16;
    };

    // Keep token_embd in Host RAM (0 MiB permanent VRAM!)
    {
        size_t emb_nb = 0;
        const uint8_t* emb_ptr = require_dense("token_embd.weight", &st.token_embd_type, &emb_nb);
        if (!emb_ptr) return false;
        st.token_embd_row_bytes = moecher::qwen4::qf4_ggml_row_bytes(st.token_embd_type, qc.hidden_size);
        st.h_token_embd = (uint8_t*)std::malloc(emb_nb);
        st.unpinned_allocs.push_back(st.h_token_embd);
        std::memcpy(st.h_token_embd, emb_ptr, emb_nb);

        const size_t stage_bytes = (size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * st.token_embd_row_bytes;
        CUDA_CHECK(cudaMallocHost((void**)&st.h_embd_stage, stage_bytes));
        st.pinned_allocs.push_back(st.h_embd_stage);
        CUDA_CHECK(cudaMallocHost((void**)&st.h_embd_row_idx, Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * sizeof(int32_t)));
        st.pinned_allocs.push_back(st.h_embd_row_idx);
        for (int dev = 0; dev < st.num_gpus; ++dev) {
            st.d_embd_stage_dev[dev]   = st.alloc_vram(stage_bytes, dev);
            st.d_embd_row_idx_dev[dev] = (int32_t*)st.alloc_vram(Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * sizeof(int32_t), dev);
        }
    }

    st.d_out_hc_norm = upload_dense("output_hc_norm.weight", nullptr, out_dev);
    st.d_out_hc_down = upload_as_bf16("output_hc_down.weight", qc.hc_lowrank, st.dims.hc_total(), out_dev);
    st.d_out_hc_up   = upload_as_bf16("output_hc_up.weight",   st.dims.hc_total(), qc.hc_lowrank, out_dev);
    st.d_output_dev[out_dev] = upload_dense("output.weight", &st.output_type, out_dev);
    if (st.num_gpus > 1 && out_dev != 0) {
        st.d_output_dev[0] = st.d_output_dev[out_dev];
    }

    // Check MTP presence in manifest
    st.has_mtp = qc.has_mtp_layer && dense_map.contains("mtp.fc_emb.weight") &&
                 dense_map.contains("blk." + std::to_string(qc.num_layers) + ".hc_attn_norm.weight");
    const int total_layers = qc.num_layers + (st.has_mtp ? 1 : 0);
    st.layers.resize(total_layers);

    // Upload per-layer dense weights (`0 .. num_layers - 1` trunk + optional `num_layers` MTP)
    for (int l = 0; l < total_layers; ++l) {
        auto& lw = st.layers[l];
        const bool is_mtp_layer = (l >= qc.num_layers);
        lw.is_qsa = is_mtp_layer ? true : qc.is_qsa_layer(l);
        lw.device_id = is_mtp_layer ? out_dev : ((st.num_gpus > 1 && l >= st.pp_split_layer) ? 1 : 0);
        const int dev = lw.device_id;
        const std::string pfx = "blk." + std::to_string(l) + ".";

        lw.d_hc_attn_norm   = upload_dense(pfx + "hc_attn_norm.weight", nullptr, dev);
        lw.d_hc_attn_down   = upload_as_bf16(pfx + "hc_attn_down.weight",   qc.hc_lowrank, st.dims.hc_total(), dev);
        lw.d_hc_attn_up     = upload_as_bf16(pfx + "hc_attn_up.weight",     st.dims.hc_total(), qc.hc_lowrank, dev);
        lw.d_hc_attn_inject = upload_as_bf16(pfx + "hc_attn_inject.weight", qc.hc_count, st.dims.hc_total(), dev);

        lw.d_hc_ffn_norm    = upload_dense(pfx + "hc_ffn_norm.weight", nullptr, dev);
        lw.d_hc_ffn_down    = upload_as_bf16(pfx + "hc_ffn_down.weight",   qc.hc_lowrank, st.dims.hc_total(), dev);
        lw.d_hc_ffn_up      = upload_as_bf16(pfx + "hc_ffn_up.weight",     st.dims.hc_total(), qc.hc_lowrank, dev);
        lw.d_hc_ffn_inject  = upload_as_bf16(pfx + "hc_ffn_inject.weight", qc.hc_count, st.dims.hc_total(), dev);

        if (!lw.is_qsa) {
            lw.d_gdn_qkv      = upload_dense(pfx + "gdn_qkv.weight", &lw.gdn_qkv_type, dev);
            lw.d_gdn_z        = upload_dense(pfx + "gdn_z.weight",   &lw.gdn_z_type,   dev);
            lw.d_gdn_a        = upload_as_bf16(pfx + "gdn_a.weight", qc.gdn_v_heads, qc.hidden_size, dev);
            lw.d_gdn_b        = upload_as_bf16(pfx + "gdn_b.weight", qc.gdn_v_heads, qc.hidden_size, dev);
            lw.d_gdn_conv1d   = upload_dense(pfx + "gdn_conv1d.weight", nullptr, dev);
            lw.d_gdn_ssm_a    = upload_dense(pfx + "gdn_ssm_a", nullptr, dev);
            lw.d_gdn_dt_bias  = upload_dense(pfx + "gdn_dt_bias", nullptr, dev);
            lw.d_gdn_ssm_norm = upload_dense(pfx + "gdn_ssm_norm.weight", nullptr, dev);
            lw.d_gdn_out      = upload_dense(pfx + "gdn_out.weight", &lw.gdn_out_type, dev);
        } else {
            lw.d_qsa_q          = upload_dense(pfx + "qsa_q.weight",   &lw.qsa_q_type,   dev);
            lw.d_qsa_k          = upload_dense(pfx + "qsa_k.weight",   &lw.qsa_k_type,   dev);
            lw.d_qsa_v          = upload_dense(pfx + "qsa_v.weight",   &lw.qsa_v_type,   dev);
            lw.d_qsa_q_norm     = upload_dense(pfx + "qsa_q_norm.weight", nullptr, dev);
            lw.d_qsa_k_norm     = upload_dense(pfx + "qsa_k_norm.weight", nullptr, dev);
            lw.d_qsa_out        = upload_dense(pfx + "qsa_out.weight", &lw.qsa_out_type, dev);
            lw.d_qsa_idx_q      = upload_as_bf16(pfx + "qsa_idx_q.weight", qc.indexer_q_heads * qc.indexer_head_dim, qc.hidden_size, dev);
            lw.d_qsa_idx_k      = upload_as_bf16(pfx + "qsa_idx_k.weight", qc.indexer_head_dim, qc.hidden_size, dev);
            lw.d_qsa_idx_q_norm = upload_dense(pfx + "qsa_idx_q_norm.weight", nullptr, dev);
            lw.d_qsa_idx_k_norm = upload_dense(pfx + "qsa_idx_k_norm.weight", nullptr, dev);
        }

        lw.d_moe_gate_inp       = upload_dense(pfx + "ffn_gate_inp.weight",       &lw.moe_gate_inp_type,       dev);
        lw.d_moe_gate_inp_shexp = upload_dense(pfx + "ffn_gate_inp_shexp.weight", &lw.moe_gate_inp_shexp_type, dev);
        lw.d_moe_gate_shexp     = upload_dense(pfx + "ffn_gate_shexp.weight",     &lw.moe_gate_shexp_type,     dev);
        lw.d_moe_up_shexp       = upload_dense(pfx + "ffn_up_shexp.weight",       &lw.moe_up_shexp_type,       dev);
        lw.d_moe_down_shexp     = upload_dense(pfx + "ffn_down_shexp.weight",     &lw.moe_down_shexp_type,     dev);
    }

    // Upload Layer-1 PLE weights + open `ple_ngram.bin` MMap
    if (qc.ple_layer_idx >= 0 && qc.ple_layer_idx < qc.num_layers && dense_map.contains("ple.key_proj.weight")) {
        const int ple_dev = st.layers[qc.ple_layer_idx].device_id;
        st.d_ple_norm_q = upload_dense("ple.norm_q.weight", nullptr, ple_dev);
        st.d_ple_norm_k = upload_dense("ple.norm_k.weight", nullptr, ple_dev);
        st.d_ple_norm_c = upload_dense("ple.norm_c.weight", nullptr, ple_dev);
        st.d_ple_key    = upload_dense("ple.key_proj.weight", &st.ple_key_type,  ple_dev);
        st.d_ple_val    = upload_dense("ple.val_proj.weight", &st.ple_val_type,  ple_dev);
        st.d_ple_conv1d = upload_dense("ple.conv1d.weight",   &st.ple_conv_type, ple_dev);

        if (manifest.contains("ple_bin") && manifest["ple_bin"].is_string()) {
            const std::filesystem::path ple_path = base_dir / manifest["ple_bin"].get<std::string>();
            if (st.ple_mmap.open_read(ple_path.string())) {
                st.mmap_ple_base = (const uint8_t*)st.ple_mmap.data();
                const auto& qj = manifest.value("qwen4_config", json::object());
                st.ple_type = qj.value("ple_ggml_type", 20);
                st.ple_head_row_bytes = moecher::qwen4::qf4_ggml_row_bytes(st.ple_type, qc.ple_head_dim());
                st.ple_total_rows = st.ple_mmap.size() / std::max<size_t>(1, st.ple_head_row_bytes);

                if (qj.contains("ple_layer_multipliers") && qj["ple_layer_multipliers"].is_array()) {
                    for (const auto& v : qj["ple_layer_multipliers"]) st.ple_multipliers.push_back(v.get<int64_t>());
                }
                if (qj.contains("ple_head_offsets") && qj["ple_head_offsets"].is_array()) {
                    for (const auto& v : qj["ple_head_offsets"]) st.ple_head_offsets.push_back(v.get<int64_t>());
                }
                if (qj.contains("ple_head_vocab_sizes") && qj["ple_head_vocab_sizes"].is_array()) {
                    for (const auto& v : qj["ple_head_vocab_sizes"]) st.ple_head_vocab_sizes.push_back(v.get<int64_t>());
                }
                if ((int)st.ple_multipliers.size() >= qc.ple_ngram_size &&
                    (int)st.ple_head_offsets.size() == qc.ple_n_heads() &&
                    (int)st.ple_head_vocab_sizes.size() == qc.ple_n_heads()) {
                    st.has_ple = true;
                    const size_t ple_stage_b = (size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * qc.ple_n_heads() * st.ple_head_row_bytes;
                    CUDA_CHECK(cudaMallocHost((void**)&st.h_ple_stage, ple_stage_b));
                    st.pinned_allocs.push_back(st.h_ple_stage);
                    st.d_ple_stage    = st.alloc_vram(ple_stage_b, ple_dev);
                    st.d_ple_emb_f32  = (float*)st.alloc_vram((size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * qc.ple_embed_dim * sizeof(float), ple_dev);
                    st.d_ple_emb_q8_1 = st.alloc_vram((size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * moecher::qwen4::qf4_q8_1_bytes(qc.ple_embed_dim), ple_dev);
                    st.d_ple_conv_state = (float*)st.alloc_vram((size_t)qc.ple_hist_len() * st.dims.hc_total() * sizeof(float), ple_dev);
                    CUDA_CHECK(cudaMemset(st.d_ple_conv_state, 0, (size_t)qc.ple_hist_len() * st.dims.hc_total() * sizeof(float)));
                    if (st.has_mtp) {
                        st.d_ple_conv_m0_snap = (float*)st.alloc_vram((size_t)qc.ple_hist_len() * st.dims.hc_total() * sizeof(float), ple_dev);
                    }
                    LOG_INFO("[Qwen4] Layer-%d PLE N-Gram MMap bound: %s (%.2f GiB on SSD/OS page cache, 0 MiB VRAM table)",
                             qc.ple_layer_idx, ple_path.filename().string().c_str(),
                             st.ple_mmap.size() / (1024.0 * 1024.0 * 1024.0));
                }
            }
        }
    }

    // Upload NextN MTP fusion & head weights
    if (st.has_mtp) {
        st.d_mtp_pre_norm_emb = upload_dense("mtp.pre_fc_norm_emb.weight", nullptr, out_dev);
        st.d_mtp_pre_norm_hid = upload_dense("mtp.pre_fc_norm_hid.weight", nullptr, out_dev);
        st.d_mtp_fc_emb       = upload_dense("mtp.fc_emb.weight", &st.mtp_fc_emb_type, out_dev);
        st.d_mtp_fc_hid       = upload_dense("mtp.fc_hid.weight", &st.mtp_fc_hid_type, out_dev);
        st.d_mtp_hc_head_norm = upload_dense("mtp.hc_head_norm.weight", nullptr, out_dev);
        st.d_mtp_hc_head_down = upload_as_bf16("mtp.hc_head_down.weight", qc.hc_lowrank, st.dims.hc_total(), out_dev);
        st.d_mtp_hc_head_up   = upload_as_bf16("mtp.hc_head_up.weight",   st.dims.hc_total(), qc.hc_lowrank, out_dev);

        st.d_mtp_R_last        = (float*)st.alloc_vram((size_t)st.dims.hc_total() * sizeof(float), out_dev);
        st.d_mtp_R_chain       = (float*)st.alloc_vram((size_t)st.dims.hc_total() * sizeof(float), out_dev);
        st.d_mtp_R_work        = (float*)st.alloc_vram((size_t)Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * st.dims.hc_total() * sizeof(float), out_dev);
        st.d_mtp_verify_R_pair = (float*)st.alloc_vram((size_t)Qwen4FamilyRuntimeState::MAX_MTP_VERIFY * st.dims.hc_total() * sizeof(float), out_dev);
        st.d_mtp_logits        = (float*)st.alloc_vram((size_t)qc.vocab_size * sizeof(float), out_dev);
        st.d_verify_logits     = (float*)st.alloc_vram((size_t)(Qwen4FamilyRuntimeState::MAX_MTP_K + 1) * qc.vocab_size * sizeof(float), out_dev);
        CUDA_CHECK(cudaMallocHost((void**)&st.h_mtp_draft_tok, Qwen4FamilyRuntimeState::MAX_MTP_K * sizeof(int32_t)));
        st.pinned_allocs.push_back(st.h_mtp_draft_tok);
        LOG_INFO("[Qwen4] Native 1-Layer NextN MTP Speculative Drafter loaded (blk.%d).", qc.num_layers);
    }

    // Done with `resident.bin` — release OS file mapping immediately!
    resident_mmap.close();

    // 2. Allocate GDN recurrent states, QSA KV + 4x Sparse Indexer caches, and working buffers BEFORE sizing L1 VRAM expert cache!
    const int max_seq = std::max(512, cfg_.max_seq_len);
    const int max_blocks = (max_seq + qc.indexer_compress_ratio - 1) / qc.indexer_compress_ratio;
    const size_t gdn_conv_bytes = 3 * (size_t)st.dims.gdn_qkv_dim() * sizeof(float);
    const size_t gdn_ssm_bytes  = (size_t)qc.gdn_v_heads * qc.gdn_v_head_dim * qc.gdn_v_head_dim * sizeof(float);
    const size_t qsa_kv_bytes   = (size_t)max_seq * st.dims.qsa_kv_dim() * sizeof(uint16_t);
    const size_t qsa_pool_bytes = (size_t)max_blocks * qc.indexer_head_dim * sizeof(float);
    const size_t qsa_tail_bytes = (size_t)qc.indexer_compress_ratio * (qc.indexer_head_dim + 3) * sizeof(float);

    for (int l = 0; l < total_layers; ++l) {
        auto& lw = st.layers[l];
        const int dev = lw.device_id;
        if (!lw.is_qsa) {
            lw.d_gdn_conv_state = (float*)st.alloc_vram(gdn_conv_bytes, dev);
            lw.d_gdn_ssm_state  = (float*)st.alloc_vram(gdn_ssm_bytes, dev);
            CUDA_CHECK(cudaMemset(lw.d_gdn_conv_state, 0, gdn_conv_bytes));
            CUDA_CHECK(cudaMemset(lw.d_gdn_ssm_state,  0, gdn_ssm_bytes));
            if (st.has_mtp) {
                lw.d_gdn_conv_m0_snap = (float*)st.alloc_vram(gdn_conv_bytes, dev);
                lw.d_gdn_ssm_m0_snap  = (float*)st.alloc_vram(gdn_ssm_bytes, dev);
            }
        } else {
            lw.d_qsa_k_cache    = (uint16_t*)st.alloc_vram(qsa_kv_bytes, dev);
            lw.d_qsa_v_cache    = (uint16_t*)st.alloc_vram(qsa_kv_bytes, dev);
            lw.d_qsa_idx_pooled = (float*)st.alloc_vram(qsa_pool_bytes, dev);
            lw.d_qsa_idx_tail   = (float*)st.alloc_vram(qsa_tail_bytes, dev);
            CUDA_CHECK(cudaMemset(lw.d_qsa_idx_pooled, 0, qsa_pool_bytes));
            CUDA_CHECK(cudaMemset(lw.d_qsa_idx_tail,   0, qsa_tail_bytes));
            if (st.has_mtp) {
                lw.d_qsa_idx_tail_m0_snap = (float*)st.alloc_vram(qsa_tail_bytes, dev);
            }
        }
    }

    // Working activation buffers per GPU
    const int max_M = Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK;
    const size_t scratch_floats = std::max<size_t>({
        (size_t)max_M * (2 * st.dims.hc_total() + qc.hc_lowrank + qc.hidden_size),
        (size_t)max_M * (3 * st.dims.hc_total() + qc.hidden_size),
        (size_t)max_M * (2 * st.dims.gdn_qkv_dim() + 2 * st.dims.gdn_v_dim() + 4 * qc.gdn_v_heads),
        (size_t)max_M * (5 * st.dims.qsa_q_dim() + 2 * st.dims.qsa_kv_dim() + (qc.indexer_q_heads + 1) * qc.indexer_head_dim) + (size_t)max_blocks + 1024,
        (size_t)max_M * (qc.n_routed_experts + 3 * qc.shared_inter_size + 16)
    });
    const size_t max_tasks = (size_t)max_M * qc.n_experts_per_tok;
    const size_t interm_blocks = (std::max(qc.moe_inter_size, qc.shared_inter_size) + 31) / 32;
    const size_t max_tiles_cap = std::min<size_t>(
        max_tasks,
        (max_tasks + moecher::qwen4::QF4_MOE_TILE_M - 1) / moecher::qwen4::QF4_MOE_TILE_M + 2 * Qwen4FamilyLayerWeights::MAX_EXPERTS);
    const size_t q8_interm_bytes = std::max<size_t>(
        max_tiles_cap * moecher::qwen4::QF4_MOE_TILE_M * interm_blocks * (36 + 32 * sizeof(float)),
        (size_t)max_M * interm_blocks * 36) + 65536;
    const size_t q8_scratch_bytes = (size_t)max_M * moecher::qwen4::qf4_q8_1_bytes(
        std::max({st.dims.hc_total(), st.dims.gdn_v_dim(), st.dims.qsa_q_dim(), qc.hidden_size})) + 16384;
    const size_t sel_idx_elems = (size_t)max_M * (qc.indexer_budget + qc.indexer_compress_ratio + 4);
    const size_t cpu_moe_slots = (size_t)(total_layers + 1) * Qwen4FamilyRuntimeState::MAX_MTP_VERIFY;

    CUDA_CHECK(cudaMallocHost((void**)&st.h_mrope_pos, max_M * 3 * sizeof(int32_t)));
    st.pinned_allocs.push_back(st.h_mrope_pos);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_top_idx, max_tasks * sizeof(int32_t)));
    st.pinned_allocs.push_back(st.h_top_idx);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_top_w, max_tasks * sizeof(float)));
    st.pinned_allocs.push_back(st.h_top_w);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_x_q8_1, Qwen4FamilyRuntimeState::MAX_MTP_VERIFY * moecher::qwen4::qf4_q8_1_bytes(qc.hidden_size)));
    st.pinned_allocs.push_back(st.h_x_q8_1);
    CUDA_CHECK(cudaHostAlloc((void**)&st.h_cpu_moe_out, cpu_moe_slots * qc.hidden_size * sizeof(float), cudaHostAllocMapped));
    st.pinned_allocs.push_back(st.h_cpu_moe_out);
    std::memset(st.h_cpu_moe_out, 0, cpu_moe_slots * qc.hidden_size * sizeof(float));
    CUDA_CHECK(cudaMallocHost((void**)&st.h_miss_ptrs, sizeof(moecher::qwen4::Qf4ActiveExpertPtrs)));
    st.pinned_allocs.push_back(st.h_miss_ptrs);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_prefill_blobs, 2 * Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*)));
    st.pinned_allocs.push_back(st.h_prefill_blobs);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_prefill_tasks, max_tasks * sizeof(moecher::qwen4::Qf4PrefillTask)));
    st.pinned_allocs.push_back(st.h_prefill_tasks);
    CUDA_CHECK(cudaMallocHost((void**)&st.h_tile_tasks, max_tasks * sizeof(moecher::qwen4::Qf4MoETileTask)));
    st.pinned_allocs.push_back(st.h_tile_tasks);

    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&st.d_cpu_moe_out_dev[dev], st.h_cpu_moe_out, 0));
        st.d_mrope_pos_dev[dev]    = (int32_t*)st.alloc_vram(max_M * 3 * sizeof(int32_t), dev);
        st.d_R_dev[dev]            = (float*)st.alloc_vram((size_t)max_M * st.dims.hc_total() * sizeof(float), dev);
        st.d_x_dev[dev]            = (float*)st.alloc_vram((size_t)max_M * qc.hidden_size * sizeof(float), dev);
        st.d_x_q8_1_dev[dev]       = st.alloc_vram((size_t)max_M * moecher::qwen4::qf4_q8_1_bytes(qc.hidden_size), dev);
        st.d_hc_gates_dev[dev]     = (float*)st.alloc_vram((size_t)max_M * qc.hc_count * sizeof(float), dev);
        st.d_sub_out_dev[dev]      = (float*)st.alloc_vram((size_t)max_M * qc.hidden_size * sizeof(float), dev);
        st.d_scratch_dev[dev]      = (float*)st.alloc_vram(scratch_floats * sizeof(float), dev);
        st.d_q8_scratch_dev[dev]   = st.alloc_vram(q8_scratch_bytes, dev);
        st.d_sel_indices_dev[dev]  = (int32_t*)st.alloc_vram(sel_idx_elems * sizeof(int32_t), dev);
        st.d_top_idx_dev[dev]      = (int32_t*)st.alloc_vram(max_tasks * sizeof(int32_t), dev);
        st.d_top_w_dev[dev]        = (float*)st.alloc_vram(max_tasks * sizeof(float), dev);
        st.d_shexp_gate_dev[dev]   = (float*)st.alloc_vram((size_t)max_M * sizeof(float), dev);
        st.d_down_all_dev[dev]     = (float*)st.alloc_vram((size_t)(qc.n_experts_per_tok + 1) * qc.hidden_size * sizeof(float), dev);
        st.d_q8_interm_dev[dev]    = st.alloc_vram(q8_interm_bytes, dev);
        st.d_miss_ptrs_dev[dev]    = (moecher::qwen4::Qf4ActiveExpertPtrs*)st.alloc_vram(sizeof(moecher::qwen4::Qf4ActiveExpertPtrs), dev);
        st.d_prefill_blobs_dev[dev] = (const uint8_t**)st.alloc_vram(2 * Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), dev);
        st.d_prefill_tasks_dev[dev] = (moecher::qwen4::Qf4PrefillTask*)st.alloc_vram(max_tasks * sizeof(moecher::qwen4::Qf4PrefillTask), dev);
        st.d_tile_tasks_dev[dev]    = (moecher::qwen4::Qf4MoETileTask*)st.alloc_vram(max_tasks * sizeof(moecher::qwen4::Qf4MoETileTask), dev);
        st.d_n_tiles_dev[dev]       = (int32_t*)st.alloc_vram(sizeof(int32_t), dev);
    }
    if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(0));

    // Also pre-allocate `buf_logits_` & `buf_argmax_out_` on GPU 0 so logits buffer is accounted in VRAM before sizing L1!
    buf_logits_.alloc((size_t)qc.vocab_size * sizeof(float));
    buf_argmax_out_.alloc(sizeof(int32_t));

    // 3. Parse `expert_layout` & load `experts.bin` across 3-Tier VRAM / Pinned RAM / Unpinned RAM / SSD hierarchy!
    const auto& exp_layout = manifest["expert_layout"];
    const auto& exp_layers = exp_layout["layers"];
    if ((int)exp_layers.size() < total_layers) {
        LOG_ERROR("[Qwen4] expert_layout.layers has %zu entries, expected %d", exp_layers.size(), total_layers);
        return false;
    }

    size_t total_expert_bytes_dev[2] = {0, 0};
    for (int l = 0; l < total_layers; ++l) {
        auto& lw = st.layers[l];
        const auto& lj = exp_layers[l];
        lw.layer_file_offset  = lj["offset"].get<uint64_t>();
        lw.moe_gate_exp_type  = lj["gate_type"].get<int32_t>();
        lw.moe_up_exp_type    = lj["up_type"].get<int32_t>();
        lw.moe_down_exp_type  = lj["down_type"].get<int32_t>();
        lw.gate_exp_bytes     = lj["gate_bytes"].get<size_t>();
        lw.up_exp_bytes       = lj["up_bytes"].get<size_t>();
        lw.down_exp_bytes     = lj["down_bytes"].get<size_t>();
        lw.expert_blob_bytes  = lj["expert_blob_bytes"].get<size_t>();
        lw.gate_exp_row_bytes = moecher::qwen4::qf4_ggml_row_bytes(lw.moe_gate_exp_type, qc.hidden_size);
        lw.up_exp_row_bytes   = moecher::qwen4::qf4_ggml_row_bytes(lw.moe_up_exp_type,   qc.hidden_size);
        lw.down_exp_row_bytes = moecher::qwen4::qf4_ggml_row_bytes(lw.moe_down_exp_type, qc.moe_inter_size);
        st.max_expert_blob_bytes = std::max(st.max_expert_blob_bytes, lw.expert_blob_bytes);
        total_expert_bytes_dev[lw.device_id] += (size_t)qc.n_routed_experts * lw.expert_blob_bytes;
    }

    // Load empirical expert frequencies (`expert_freq.bin`) if present; otherwise uniform fallback
    std::vector<float> exp_freq((size_t)total_layers * qc.n_routed_experts, 1.0f);
    if (std::filesystem::exists(freq_bin_path)) {
        std::ifstream ff(freq_bin_path, std::ios::binary);
        if (ff.is_open()) {
            ff.seekg(0, std::ios::end);
            const size_t fsz = (size_t)ff.tellg();
            ff.seekg(0, std::ios::beg);
            const size_t n_fl = std::min(fsz / sizeof(float), exp_freq.size());
            ff.read((char*)exp_freq.data(), n_fl * sizeof(float));
        }
    }

    // Open `experts.bin`
    st.experts_fp = std::fopen(expert_bin_path.string().c_str(), "rb");
    if (!st.experts_fp) {
        LOG_ERROR("[Qwen4] Cannot open experts.bin: %s", expert_bin_path.string().c_str());
        return false;
    }

    // Determine true physical VRAM budget for L1 Expert Cache:
    // Note: on Windows 11, `query_true_free_vram_bytes` queries DXGI `Budget - CurrentUsage` (which already
    // excludes ~1.2-1.4 GiB of OS/WDDM reserve below physical GDDR7). When 100% of experts fit inside DXGI
    // Budget with >=128 MiB spare (zero post-load dynamic CUDA allocations!), unlock full Zero-Sync All-VRAM!
    size_t l1_budget_dev[2] = {0, 0};
    bool need_hybrid_bounce = false;
    for (int dev = 0; dev < st.num_gpus; ++dev) {
        size_t phys_free = query_true_free_vram_bytes(dev);
        size_t _, cuda_tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&_, &cuda_tot));
        const size_t all_vram_margin = 32ULL * 1024 * 1024;
        const size_t safety_reserve  = (max_vram_gb <= 0.0f && total_expert_bytes_dev[dev] + all_vram_margin <= phys_free)
            ? all_vram_margin
            : (512ULL * 1024 * 1024);
        size_t avail = (phys_free > safety_reserve) ? (phys_free - safety_reserve) : 0;
        if (max_vram_gb > 0.0f) {
            const size_t used_so_far = (cuda_tot > phys_free) ? (cuda_tot - phys_free) : 0;
            const size_t cap_bytes   = (size_t)((double)max_vram_gb * 1024.0 * 1024.0 * 1024.0);
            const size_t cap_rem     = (cap_bytes > used_so_far + 256ULL * 1024 * 1024)
                                     ? (cap_bytes - used_so_far - 256ULL * 1024 * 1024)
                                     : 0;
            avail = std::min(avail, cap_rem);
        }
        LOG_INFO("[Qwen4] GPU %d L1 Expert sizing: pack=%.2f GiB, dxgi_free=%.2f GiB, budget=%.2f GiB (%s)",
                 dev,
                 total_expert_bytes_dev[dev] / (1024.0 * 1024.0 * 1024.0),
                 phys_free / (1024.0 * 1024.0 * 1024.0),
                 avail / (1024.0 * 1024.0 * 1024.0),
                 (total_expert_bytes_dev[dev] <= avail) ? "100% ALL-VRAM ZERO-SYNC" : "3-TIER HYBRID");
        if (total_expert_bytes_dev[dev] > avail) {
            // Hybrid mode: allocate 64-expert double-buffered DMA staging pool on this GPU
            need_hybrid_bounce = true;
            const size_t stage_bytes = 64 * st.max_expert_blob_bytes;
            st.d_miss_stage_dev[dev] = (uint8_t*)st.alloc_vram(stage_bytes, dev);
            avail = (avail > stage_bytes) ? (avail - stage_bytes) : 0;
        }
        l1_budget_dev[dev] = avail;
    }
    if (need_hybrid_bounce) {
        CUDA_CHECK(cudaMallocHost((void**)&st.h_bounce_exp, 64 * st.max_expert_blob_bytes));
        st.pinned_allocs.push_back(st.h_bounce_exp);
    }

    bool all_in_vram = true;
    size_t l1_static_experts_cnt = 0;
    size_t l1_lru_slots_cnt      = 0;
    size_t l2_pinned_experts_cnt = 0;
    size_t l25_unpinned_cnt      = 0;
    size_t l3_ssd_cnt            = 0;

    // Host RAM budgets for Tier 2 Pinned + Tier 2.5 Unpinned
    // (On Apple Silicon Unified Memory, VRAM and System RAM share one physical pool already budgeted in l1_budget_dev)
#if defined(__APPLE__) || defined(USE_CPU)
    const size_t default_pinned_budget   = 0;
    const size_t default_unpinned_budget = 0;
#else
    const size_t default_pinned_budget   = (size_t)(8ULL * 1024 * 1024 * 1024);
    const size_t default_unpinned_budget = (size_t)(16ULL * 1024 * 1024 * 1024);
#endif
    size_t pinned_budget_bytes   = (dram_cache_gb > 0.0f)
        ? (size_t)((double)dram_cache_gb * 0.5 * 1024.0 * 1024.0 * 1024.0)
        : default_pinned_budget;
    size_t unpinned_budget_bytes = (dram_cache_gb > 0.0f)
        ? (size_t)((double)dram_cache_gb * 0.5 * 1024.0 * 1024.0 * 1024.0)
        : default_unpinned_budget;
    size_t pinned_used   = 0;
    size_t unpinned_used = 0;

    std::vector<uint8_t> tmp_blob(st.max_expert_blob_bytes);

    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (total_expert_bytes_dev[dev] <= l1_budget_dev[dev]) {
            // 100% VRAM-resident fast path (`16g_fast` / `16g_iq2` on 16GB GPU, or `16g_q4k` on >=24GB GPU!)
            for (int l = 0; l < total_layers; ++l) {
                auto& lw = st.layers[l];
                if (lw.device_id != dev) continue;
                const size_t layer_bytes = (size_t)qc.n_routed_experts * lw.expert_blob_bytes;
                lw.d_all_vram_base = (uint8_t*)st.alloc_vram(layer_bytes, dev);
                lw.all_decode_gpu_accessible = true;
                std::vector<uint8_t> host_layer(layer_bytes);
#if defined(_WIN32)
                _fseeki64(st.experts_fp, (int64_t)lw.layer_file_offset, SEEK_SET);
#else
                fseeko(st.experts_fp, (off_t)lw.layer_file_offset, SEEK_SET);
#endif
                if (std::fread(host_layer.data(), 1, layer_bytes, st.experts_fp) != layer_bytes) {
                    LOG_ERROR("[Qwen4] Short read in experts.bin at layer %d", l);
                    return false;
                }
                CUDA_CHECK(cudaMemcpy(lw.d_all_vram_base, host_layer.data(), layer_bytes, cudaMemcpyHostToDevice));
                for (int e = 0; e < qc.n_routed_experts; ++e) {
                    lw.d_vram_exp_ptr[e] = lw.d_all_vram_base + (size_t)e * lw.expert_blob_bytes;
                    lw.is_static_vram[e] = true;
                    lw.exp_lru_slot[e]   = -1;
                }
                l1_static_experts_cnt += (size_t)qc.n_routed_experts;
            }
        } else {
            // Hybrid 3-Tier Cache (`16g_q4k` on 16GB GPU):
            // Reserve 8 LRU slots ONLY on incomplete layers, reclaiming LRU VRAM from 100%-static layers!
            all_in_vram = false;
            int n_dev_layers = 0;
            for (int l = 0; l < total_layers; ++l) if (st.layers[l].device_id == dev) n_dev_layers++;

            const int lru_per_layer = 8;
            size_t lru_bytes_total = 0;
            std::vector<bool> layer_has_lru(total_layers, false);
            std::vector<int>  layer_static_cnt(total_layers, 0);
            for (int l = 0; l < total_layers; ++l) {
                if (st.layers[l].device_id == dev) {
                    lru_bytes_total += (size_t)lru_per_layer * st.layers[l].expert_blob_bytes;
                    layer_has_lru[l] = true;
                }
            }
            const bool use_lru = (l1_budget_dev[dev] > lru_bytes_total && lru_per_layer > 0);
            size_t static_budget = use_lru ? (l1_budget_dev[dev] - lru_bytes_total) : l1_budget_dev[dev];

            // Rank all (layer, expert) pairs on `dev` globally by empirical frequency
            struct RankedExp { float freq; int l; int e; };
            std::vector<RankedExp> ranked;
            ranked.reserve((size_t)n_dev_layers * qc.n_routed_experts);
            for (int l = 0; l < total_layers; ++l) {
                if (st.layers[l].device_id != dev) continue;
                for (int e = 0; e < qc.n_routed_experts; ++e) {
                    const float bonus = (l >= qc.num_layers) ? 1000.0f : 0.0f;
                    ranked.push_back({exp_freq[(size_t)l * qc.n_routed_experts + e] + bonus, l, e});
                }
            }
            std::sort(ranked.begin(), ranked.end(), [](const RankedExp& a, const RankedExp& b) { return a.freq > b.freq; });

            size_t static_used = 0;
            bool reclaimed = true;
            while (reclaimed) {
                reclaimed = false;
                for (const auto& re : ranked) {
                    if (st.layers[re.l].is_static_vram[re.e]) continue;
                    const size_t b = st.layers[re.l].expert_blob_bytes;
                    if (static_used + b <= static_budget) {
                        st.layers[re.l].is_static_vram[re.e] = true;
                        static_used += b;
                        if (++layer_static_cnt[re.l] == qc.n_routed_experts && use_lru && layer_has_lru[re.l]) {
                            layer_has_lru[re.l] = false;
                            static_budget += (size_t)lru_per_layer * b;
                            reclaimed = true;
                        }
                    }
                }
            }

            // Stream each layer's experts from `experts.bin` into L1 Static / L2 Pinned / L2.5 Unpinned / L3 SSD
            for (int l = 0; l < total_layers; ++l) {
                auto& lw = st.layers[l];
                if (lw.device_id != dev) continue;

                int n_static_l = 0;
                for (int e = 0; e < qc.n_routed_experts; ++e) if (lw.is_static_vram[e]) n_static_l++;
                const bool full_layer_vram = (n_static_l == qc.n_routed_experts);

                if (!full_layer_vram) {
                    CUDA_CHECK(cudaMallocHost((void**)&lw.h_vram_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*)));
                    st.pinned_allocs.push_back(lw.h_vram_exp_table);
                    CUDA_CHECK(cudaMallocHost((void**)&lw.h_decode_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*)));
                    st.pinned_allocs.push_back(lw.h_decode_exp_table);
                    std::memset(lw.h_vram_exp_table, 0, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*));
                    std::memset(lw.h_decode_exp_table, 0, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*));
                    lw.d_vram_exp_table   = (uint8_t**)st.alloc_vram(Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), dev);
                    lw.d_decode_exp_table = (uint8_t**)st.alloc_vram(Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), dev);

                    if (use_lru && layer_has_lru[l]) {
                        lw.n_lru_slots = lru_per_layer;
                        lw.d_lru_base  = (uint8_t*)st.alloc_vram((size_t)lru_per_layer * lw.expert_blob_bytes, dev);
                        for (int s = 0; s < lru_per_layer; ++s) lw.lru_slot_eid[s] = -1;
                        l1_lru_slots_cnt += (size_t)lru_per_layer;
                    }
                }

                uint8_t* d_static_pool = (n_static_l > 0)
                    ? (uint8_t*)st.alloc_vram((size_t)n_static_l * lw.expert_blob_bytes, dev)
                    : nullptr;
                if (full_layer_vram) {
                    // Enable 100% Zero-Sync GPU fast path on this layer!
                    lw.d_all_vram_base = d_static_pool;
                }
                int static_idx = 0;
                bool all_gpu_mapped = true;

#if defined(_WIN32)
                _fseeki64(st.experts_fp, (int64_t)lw.layer_file_offset, SEEK_SET);
#else
                fseeko(st.experts_fp, (off_t)lw.layer_file_offset, SEEK_SET);
#endif
                for (int e = 0; e < qc.n_routed_experts; ++e) {
                    lw.exp_lru_slot[e] = -1;
                    if (std::fread(tmp_blob.data(), 1, lw.expert_blob_bytes, st.experts_fp) != lw.expert_blob_bytes) {
                        LOG_ERROR("[Qwen4] Short read in experts.bin at layer %d expert %d", l, e);
                        return false;
                    }
                    if (lw.is_static_vram[e]) {
                        uint8_t* dp = d_static_pool + (size_t)(static_idx++) * lw.expert_blob_bytes;
                        CUDA_CHECK(cudaMemcpy(dp, tmp_blob.data(), lw.expert_blob_bytes, cudaMemcpyHostToDevice));
                        lw.d_vram_exp_ptr[e] = dp;
                        if (!full_layer_vram) {
                            lw.h_vram_exp_table[e]   = dp;
                            lw.h_decode_exp_table[e] = dp;
                        }
                        l1_static_experts_cnt++;
                    } else if (pinned_used + lw.expert_blob_bytes <= pinned_budget_bytes) {
                        uint8_t* hp = nullptr;
                        if (cudaHostAlloc((void**)&hp, lw.expert_blob_bytes, cudaHostAllocMapped) == cudaSuccess && hp != nullptr) {
                            st.pinned_allocs.push_back(hp);
                            std::memcpy(hp, tmp_blob.data(), lw.expert_blob_bytes);
                            lw.h_pinned_exp_ptr[e] = hp;
                            CUDA_CHECK(cudaHostGetDevicePointer((void**)&lw.d_mapped_exp_ptr[e], hp, 0));
                            lw.h_decode_exp_table[e] = lw.d_mapped_exp_ptr[e];
                            pinned_used += lw.expert_blob_bytes;
                            l2_pinned_experts_cnt++;
                        } else {
                            cudaGetLastError();
                            all_gpu_mapped = false;
                            uint8_t* up = (uint8_t*)std::malloc(lw.expert_blob_bytes);
                            st.unpinned_allocs.push_back(up);
                            std::memcpy(up, tmp_blob.data(), lw.expert_blob_bytes);
                            lw.h_unpinned_exp_ptr[e] = up;
                            unpinned_used += lw.expert_blob_bytes;
                            l25_unpinned_cnt++;
                        }
                    } else if (unpinned_used + lw.expert_blob_bytes <= unpinned_budget_bytes) {
                        all_gpu_mapped = false;
                        uint8_t* up = (uint8_t*)std::malloc(lw.expert_blob_bytes);
                        st.unpinned_allocs.push_back(up);
                        std::memcpy(up, tmp_blob.data(), lw.expert_blob_bytes);
                        lw.h_unpinned_exp_ptr[e] = up;
                        unpinned_used += lw.expert_blob_bytes;
                        l25_unpinned_cnt++;
                    } else {
                        all_gpu_mapped = false;
                        l3_ssd_cnt++;
                    }
                }
                lw.all_decode_gpu_accessible = all_gpu_mapped;
                if (!full_layer_vram) {
                    CUDA_CHECK(cudaMemcpy(lw.d_vram_exp_table, lw.h_vram_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(lw.d_decode_exp_table, lw.h_decode_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                }
            }
        }
    }

    st.all_experts_vram_resident = all_in_vram;
    const size_t total_exp_count = (size_t)total_layers * qc.n_routed_experts;
    LOG_INFO("[Qwen4] 3-Tier Expert Hierarchy Ready (%zu total experts across %d layers):", total_exp_count, total_layers);
    LOG_INFO("        Tier 1A Static L1 VRAM: %zu (%.1f%%) + Tier 1B Dynamic LRU Slots: %zu",
             l1_static_experts_cnt, 100.0 * (double)l1_static_experts_cnt / std::max<size_t>(1, total_exp_count), l1_lru_slots_cnt);
    LOG_INFO("        Tier 2  Pinned RAM:     %zu | Tier 2.5 Unpinned RAM: %zu | Tier 3 NVMe SSD: %zu",
             l2_pinned_experts_cnt, l25_unpinned_cnt, l3_ssd_cnt);

    // Optional Post-Expert Speculative Acceleration Buffers (allocated ONLY from spare VRAM AFTER L1 experts,
    // so 16GB GPUs never lose a single L1 expert slot while >=24GB Unified Memory / 24GB+ GPUs get full speed!):
    //   1) `m=1` Trunk recurrent snapshots (~63 MiB) -> zero-re-advance <0.4ms rollback on `n_acc == 1` at `mtp_k >= 2`
    //   2) Fast `Q2_K` MTP draft head (~159 MiB, 3.24x smaller than Q8_0) -> ~1.25ms full-248K draft projection,
    //      still verified 100% losslessly against exact Q8_0 `d_output_dev`!
    if (st.has_mtp) {
        auto spare_vram_on_dev = [&](int dev) -> size_t {
            if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(dev));
            size_t phys_free = query_true_free_vram_bytes(dev);
            size_t _, cuda_tot = 0;
            CUDA_CHECK(cudaMemGetInfo(&_, &cuda_tot));
            const size_t post_margin = 256ULL * 1024 * 1024;
            size_t rem = (phys_free > post_margin) ? (phys_free - post_margin) : 0;
            if (max_vram_gb > 0.0f) {
                const size_t used_now = (cuda_tot > phys_free) ? (cuda_tot - phys_free) : 0;
                const size_t cap_b = (size_t)((double)max_vram_gb * 1024.0 * 1024.0 * 1024.0);
                const size_t cap_rem = (cap_b > used_now + post_margin) ? (cap_b - used_now - post_margin) : 0;
                rem = std::min(rem, cap_rem);
            }
            return rem;
        };

        size_t m1_need_dev[2] = {0, 0};
        if (st.has_ple) {
            const int ple_dev = st.layers[qc.ple_layer_idx].device_id;
            m1_need_dev[ple_dev] += (size_t)qc.ple_hist_len() * st.dims.hc_total() * sizeof(float);
        }
        for (int l = 0; l < qc.num_layers; ++l) {
            const auto& lw = st.layers[l];
            m1_need_dev[lw.device_id] += (!lw.is_qsa) ? (gdn_conv_bytes + gdn_ssm_bytes) : qsa_tail_bytes;
        }
        bool can_alloc_m1 = true;
        for (int dev = 0; dev < st.num_gpus; ++dev) {
            if (m1_need_dev[dev] > spare_vram_on_dev(dev)) can_alloc_m1 = false;
        }
        if (can_alloc_m1) {
            if (st.has_ple) {
                const int ple_dev = st.layers[qc.ple_layer_idx].device_id;
                st.d_ple_conv_m1_snap = (float*)st.alloc_vram((size_t)qc.ple_hist_len() * st.dims.hc_total() * sizeof(float), ple_dev);
            }
            for (int l = 0; l < qc.num_layers; ++l) {
                auto& lw = st.layers[l];
                if (!lw.is_qsa) {
                    lw.d_gdn_conv_m1_snap = (float*)st.alloc_vram(gdn_conv_bytes, lw.device_id);
                    lw.d_gdn_ssm_m1_snap  = (float*)st.alloc_vram(gdn_ssm_bytes, lw.device_id);
                } else {
                    lw.d_qsa_idx_tail_m1_snap = (float*)st.alloc_vram(qsa_tail_bytes, lw.device_id);
                }
            }
            st.has_m1_snap = true;
            LOG_INFO("[Qwen4] Allocated m=1 Trunk recurrent snapshot slot (%.1f MiB -> zero-re-advance mtp_k=2 rollback).",
                     (m1_need_dev[0] + m1_need_dev[1]) / (1024.0 * 1024.0));
        }

#if defined(__APPLE__) || defined(USE_CPU)
        if (st.output_type == 8 && st.d_output_dev[out_dev] != nullptr && (qc.hidden_size & 31) == 0) {
            const size_t spare_out = spare_vram_on_dev(out_dev);
            const size_t q40_bytes = (size_t)qc.vocab_size * moecher::qwen4::qf4_ggml_row_bytes(2, qc.hidden_size);
            const size_t q2k_bytes = ((qc.hidden_size & 255) == 0)
                ? ((size_t)qc.vocab_size * moecher::qwen4::qf4_ggml_row_bytes(10, qc.hidden_size))
                : SIZE_MAX;
            if (q40_bytes <= spare_out) {
                // Prefer 4.50-bpw Q4_0 draft head (~273 MiB): >99.8% cosine fidelity with Q8_0 (zero draft acceptance loss!)
                // while cutting M=1 draft LM-head traffic by 1.89x with zero LUT/min overhead!
                auto tq0 = std::chrono::steady_clock::now();
                if (st.num_gpus > 1) set_active_pp_device(out_dev);
                st.d_mtp_draft_head_dev[out_dev] = st.alloc_vram(q40_bytes, out_dev);
                st.mtp_draft_head_type = 2; // GGML_TYPE_Q4_0
                moecher::qwen4::qf4_quantize_q8_0_to_q4_0_cuda(
                    st.d_output_dev[out_dev],
                    st.d_mtp_draft_head_dev[out_dev],
                    qc.vocab_size,
                    qc.hidden_size,
                    main_stream_);
                CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                if (st.num_gpus > 1) set_active_pp_device(0);
                const double tq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
                LOG_INFO("[Qwen4] Transcoded fast Q4_0 MTP draft LM head on GPU (%.1f MiB, %d vocab x %d in %.1f ms; exact Q8_0 verify preserved).",
                         q40_bytes / (1024.0 * 1024.0), qc.vocab_size, qc.hidden_size, tq_ms);
            } else if (q2k_bytes <= spare_out) {
                auto tq0 = std::chrono::steady_clock::now();
                if (st.num_gpus > 1) set_active_pp_device(out_dev);
                st.d_mtp_draft_head_dev[out_dev] = st.alloc_vram(q2k_bytes, out_dev);
                st.mtp_draft_head_type = 10; // GGML_TYPE_Q2_K
                moecher::qwen4::qf4_quantize_q8_0_to_q2_k_cuda(
                    st.d_output_dev[out_dev],
                    st.d_mtp_draft_head_dev[out_dev],
                    qc.vocab_size,
                    qc.hidden_size,
                    main_stream_);
                CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                if (st.num_gpus > 1) set_active_pp_device(0);
                const double tq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
                LOG_INFO("[Qwen4] Transcoded fast Q2_K MTP draft LM head on GPU (%.1f MiB, %d vocab x %d in %.1f ms; exact Q8_0 verify preserved).",
                         q2k_bytes / (1024.0 * 1024.0), qc.vocab_size, qc.hidden_size, tq_ms);
            }
        }
#endif
        if (st.num_gpus > 1) CUDA_CHECK(cudaSetDevice(0));
    }

    // Pre-warm PLE N-Gram MMap (`ple_ngram.bin`) into OS Standby Page Cache (0 bytes private heap!)
    // so NVMe random 4KB page faults never stall prefill or decode!
    if (st.has_ple && st.mmap_ple_base != nullptr && st.ple_mmap.size() > 0) {
#if defined(_WIN32) || defined(_WIN64)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            const size_t reserve_ram = 2048ULL * 1024 * 1024;
            const size_t avail_ram   = (ms.ullAvailPhys > reserve_ram) ? (size_t)(ms.ullAvailPhys - reserve_ram) : 0;
            const size_t warm_bytes  = std::min(st.ple_mmap.size(), avail_ram);
            if (warm_bytes >= 64ULL * 1024 * 1024) {
                auto tw0 = std::chrono::steady_clock::now();
                const size_t chunk = 512ULL * 1024 * 1024;
                for (size_t off = 0; off < warm_bytes; off += chunk) {
                    WIN32_MEMORY_RANGE_ENTRY mre{};
                    mre.VirtualAddress = const_cast<uint8_t*>(st.mmap_ple_base + off);
                    mre.NumberOfBytes  = std::min(chunk, warm_bytes - off);
                    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &mre, 0);
                }
                double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                st.ple_fully_warm = (warm_bytes >= st.ple_mmap.size());
                LOG_INFO("[Qwen4] PLE N-Gram Standby Cache pre-warmed: %.2f / %.2f GiB in %.2fs (0 MiB VRAM)",
                         warm_bytes / (1024.0 * 1024.0 * 1024.0),
                         st.ple_mmap.size() / (1024.0 * 1024.0 * 1024.0),
                         warm_s);
            }
        }
#elif defined(__APPLE__) || (defined(__linux__) && defined(USE_CPU))
        size_t uma_free = 0, uma_tot = 0;
        cudaMemGetInfo(&uma_free, &uma_tot);
        const size_t reserve_uma = 3ULL * 1024 * 1024 * 1024;
        if (uma_free > st.ple_mmap.size() + reserve_uma) {
            (void)madvise(const_cast<uint8_t*>(st.mmap_ple_base), st.ple_mmap.size(), MADV_WILLNEED);
            st.ple_fully_warm = true;
        } else {
            // Avoid bulk-faulting 10.73 GiB into Unified Memory when wired GPU weights already occupy most of RAM;
            // stage_ple_rows_qwen4_family issues targeted per-page MADV_WILLNEED scatter prefetches instead.
            (void)madvise(const_cast<uint8_t*>(st.mmap_ple_base), st.ple_mmap.size(), MADV_RANDOM);
        }
#elif defined(__linux__)
        (void)madvise(const_cast<uint8_t*>(st.mmap_ple_base), st.ple_mmap.size(), MADV_WILLNEED);
#endif
    }

    st.loaded = true;
    return true;
}

void reset_state_qwen4_family() {
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded) return;
    auto& st = *qwen4_family_state_;
    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) set_active_pp_device(dev);
        if (st.copy_stream_dev[dev]) CUDA_CHECK(cudaStreamSynchronize(st.copy_stream_dev[dev]));
    }
    if (st.num_gpus > 1) set_active_pp_device(0);

    st.token_history.clear();
    st.mrope_delta = 0;
    st.mtp_R_valid = false;

    if (st.has_ple && st.d_ple_conv_state) {
        if (st.num_gpus > 1) set_active_pp_device(st.layers[st.qcfg.ple_layer_idx].device_id);
        CUDA_CHECK(cudaMemsetAsync(
            st.d_ple_conv_state, 0,
            (size_t)st.qcfg.ple_hist_len() * st.dims.hc_total() * sizeof(float),
            main_stream_));
    }
    const size_t gdn_conv_bytes = 3 * (size_t)st.dims.gdn_qkv_dim() * sizeof(float);
    const size_t gdn_ssm_bytes  = (size_t)st.qcfg.gdn_v_heads * st.qcfg.gdn_v_head_dim * st.qcfg.gdn_v_head_dim * sizeof(float);
    const size_t qsa_tail_bytes = (size_t)st.qcfg.indexer_compress_ratio * (st.qcfg.indexer_head_dim + 3) * sizeof(float);

    for (auto& lw : st.layers) {
        if (st.num_gpus > 1 && active_pp_dev_ != lw.device_id) set_active_pp_device(lw.device_id);
        if (!lw.is_qsa) {
            CUDA_CHECK(cudaMemsetAsync(lw.d_gdn_conv_state, 0, gdn_conv_bytes, main_stream_));
            CUDA_CHECK(cudaMemsetAsync(lw.d_gdn_ssm_state,  0, gdn_ssm_bytes,  main_stream_));
        } else {
            CUDA_CHECK(cudaMemsetAsync(lw.d_qsa_idx_tail, 0, qsa_tail_bytes, main_stream_));
        }
    }
    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) set_active_pp_device(dev);
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    }
    if (st.num_gpus > 1) set_active_pp_device(0);
    live_context_tokens_.store(0, std::memory_order_relaxed);
    argmax_cache_valid_ = false;
}

void snapshot_kv_qwen4_family(KVSnapshot& snap, const std::vector<int>& tokens) {
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded || tokens.empty()) return;
    auto& st = *qwen4_family_state_;
    snap.tokens = tokens;
    const int total_layers = (int)st.layers.size();
    snap.layers.resize(total_layers);

    const size_t gdn_conv_bytes = 3 * (size_t)st.dims.gdn_qkv_dim() * sizeof(float);
    const size_t gdn_ssm_bytes  = (size_t)st.qcfg.gdn_v_heads * st.qcfg.gdn_v_head_dim * st.qcfg.gdn_v_head_dim * sizeof(float);
    const size_t max_seq        = (size_t)std::max(512, cfg_.max_seq_len);
    const size_t max_blocks     = (max_seq + st.qcfg.indexer_compress_ratio - 1) / st.qcfg.indexer_compress_ratio;
    const size_t clamped_toks   = std::clamp<size_t>(tokens.size(), 1, max_seq);
    const size_t clamped_blks   = std::min<size_t>((clamped_toks + 3) / st.qcfg.indexer_compress_ratio + 2, max_blocks);
    const size_t kv_bytes       = clamped_toks * (size_t)st.dims.qsa_kv_dim() * sizeof(uint16_t);
    const size_t pool_bytes     = clamped_blks * (size_t)st.qcfg.indexer_head_dim * sizeof(float);
    const size_t tail_bytes     = (size_t)st.qcfg.indexer_compress_ratio * (st.qcfg.indexer_head_dim + 3) * sizeof(float);

    for (int l = 0; l < total_layers; ++l) {
        auto& lw = st.layers[l];
        if (st.num_gpus > 1) set_active_pp_device(lw.device_id);
        auto& ls = snap.layers[l];
        if (!lw.is_qsa) {
            ls.host_conv_state.resize(gdn_conv_bytes);
            ls.host_ssm_state.resize(gdn_ssm_bytes);
            CUDA_CHECK(cudaMemcpyAsync(ls.host_conv_state.data(), lw.d_gdn_conv_state, gdn_conv_bytes, cudaMemcpyDeviceToHost, main_stream_));
            CUDA_CHECK(cudaMemcpyAsync(ls.host_ssm_state.data(),  lw.d_gdn_ssm_state,  gdn_ssm_bytes,  cudaMemcpyDeviceToHost, main_stream_));
        } else {
            ls.host_k_cache.resize(kv_bytes);
            ls.host_v_cache.resize(kv_bytes);
            ls.host_ssm_state.resize(pool_bytes);
            ls.host_conv_state.resize(tail_bytes);
            CUDA_CHECK(cudaMemcpyAsync(ls.host_k_cache.data(),    lw.d_qsa_k_cache,    kv_bytes,   cudaMemcpyDeviceToHost, main_stream_));
            CUDA_CHECK(cudaMemcpyAsync(ls.host_v_cache.data(),    lw.d_qsa_v_cache,    kv_bytes,   cudaMemcpyDeviceToHost, main_stream_));
            CUDA_CHECK(cudaMemcpyAsync(ls.host_ssm_state.data(),  lw.d_qsa_idx_pooled, pool_bytes, cudaMemcpyDeviceToHost, main_stream_));
            CUDA_CHECK(cudaMemcpyAsync(ls.host_conv_state.data(), lw.d_qsa_idx_tail,   tail_bytes, cudaMemcpyDeviceToHost, main_stream_));
        }
    }

    const int out_dev = (st.num_gpus > 1) ? 1 : 0;
    if (st.num_gpus > 1) set_active_pp_device(out_dev);
    const size_t r_bytes = (size_t)st.dims.hc_total() * sizeof(float);
    // Pack `[d_mtp_R_last (hc_total floats) | mtp_R_valid (int32) | mrope_delta (int32)]` into `snap.host_hc_state`
    snap.host_hc_state.resize(r_bytes + 2 * sizeof(int32_t));
    if (st.has_mtp && st.d_mtp_R_last) {
        CUDA_CHECK(cudaMemcpyAsync(snap.host_hc_state.data(), st.d_mtp_R_last, r_bytes, cudaMemcpyDeviceToHost, main_stream_));
    }
    int32_t meta[2] = {st.mtp_R_valid ? 1 : 0, st.mrope_delta};
    std::memcpy(snap.host_hc_state.data() + r_bytes, meta, sizeof(meta));

    if (st.has_ple && st.d_ple_conv_state) {
        if (st.num_gpus > 1) set_active_pp_device(st.layers[st.qcfg.ple_layer_idx].device_id);
        const size_t ple_bytes = (size_t)st.qcfg.ple_hist_len() * st.dims.hc_total() * sizeof(float);
        snap.host_hc_after_attn.resize(ple_bytes);
        CUDA_CHECK(cudaMemcpyAsync(snap.host_hc_after_attn.data(), st.d_ple_conv_state, ple_bytes, cudaMemcpyDeviceToHost, main_stream_));
    }

    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) set_active_pp_device(dev);
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    }
    if (st.num_gpus > 1) set_active_pp_device(0);
    snap.valid = true;

    size_t total_snap_bytes = snap.host_hc_state.size() + snap.host_hc_after_attn.size();
    for (const auto& ls : snap.layers) {
        total_snap_bytes += ls.host_k_cache.size() + ls.host_v_cache.size() + ls.host_ssm_state.size() + ls.host_conv_state.size();
    }
    if (&snap == &system_kv_snapshot_) {
        system_snapshot_tokens_.store(tokens.size(), std::memory_order_relaxed);
        system_snapshot_bytes_.store(total_snap_bytes, std::memory_order_relaxed);
    } else if (&snap == &turn_kv_snapshot_) {
        turn_snapshot_tokens_.store(tokens.size(), std::memory_order_relaxed);
        turn_snapshot_bytes_.store(total_snap_bytes, std::memory_order_relaxed);
    }
}

void restore_kv_qwen4_family(const KVSnapshot& snap) {
    if (!snap.valid || !qwen4_family_state_ || !qwen4_family_state_->loaded) return;
    auto& st = *qwen4_family_state_;
    st.token_history.assign(snap.tokens.begin(), snap.tokens.end());

    const int total_layers = std::min<int>((int)st.layers.size(), (int)snap.layers.size());
    for (int l = 0; l < total_layers; ++l) {
        auto& lw = st.layers[l];
        if (st.num_gpus > 1) set_active_pp_device(lw.device_id);
        const auto& ls = snap.layers[l];
        if (!lw.is_qsa) {
            if (!ls.host_conv_state.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(lw.d_gdn_conv_state, ls.host_conv_state.data(), ls.host_conv_state.size(), cudaMemcpyHostToDevice, main_stream_));
            }
            if (!ls.host_ssm_state.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(lw.d_gdn_ssm_state, ls.host_ssm_state.data(), ls.host_ssm_state.size(), cudaMemcpyHostToDevice, main_stream_));
            }
        } else {
            if (!ls.host_k_cache.empty())    CUDA_CHECK(cudaMemcpyAsync(lw.d_qsa_k_cache,    ls.host_k_cache.data(),    ls.host_k_cache.size(),    cudaMemcpyHostToDevice, main_stream_));
            if (!ls.host_v_cache.empty())    CUDA_CHECK(cudaMemcpyAsync(lw.d_qsa_v_cache,    ls.host_v_cache.data(),    ls.host_v_cache.size(),    cudaMemcpyHostToDevice, main_stream_));
            if (!ls.host_ssm_state.empty())  CUDA_CHECK(cudaMemcpyAsync(lw.d_qsa_idx_pooled, ls.host_ssm_state.data(),  ls.host_ssm_state.size(),  cudaMemcpyHostToDevice, main_stream_));
            if (!ls.host_conv_state.empty()) CUDA_CHECK(cudaMemcpyAsync(lw.d_qsa_idx_tail,   ls.host_conv_state.data(), ls.host_conv_state.size(), cudaMemcpyHostToDevice, main_stream_));
        }
    }

    const int out_dev = (st.num_gpus > 1) ? 1 : 0;
    const size_t r_bytes = (size_t)st.dims.hc_total() * sizeof(float);
    if (snap.host_hc_state.size() >= r_bytes + 2 * sizeof(int32_t)) {
        if (st.has_mtp && st.d_mtp_R_last) {
            if (st.num_gpus > 1) set_active_pp_device(out_dev);
            CUDA_CHECK(cudaMemcpyAsync(st.d_mtp_R_last, snap.host_hc_state.data(), r_bytes, cudaMemcpyHostToDevice, main_stream_));
        }
        int32_t meta[2] = {0, 0};
        std::memcpy(meta, snap.host_hc_state.data() + r_bytes, sizeof(meta));
        st.mtp_R_valid = (meta[0] != 0);
        st.mrope_delta = meta[1];
    }

    if (st.has_ple && st.d_ple_conv_state && !snap.host_hc_after_attn.empty()) {
        if (st.num_gpus > 1) set_active_pp_device(st.layers[st.qcfg.ple_layer_idx].device_id);
        CUDA_CHECK(cudaMemcpyAsync(st.d_ple_conv_state, snap.host_hc_after_attn.data(), snap.host_hc_after_attn.size(), cudaMemcpyHostToDevice, main_stream_));
    }

    for (int dev = 0; dev < st.num_gpus; ++dev) {
        if (st.num_gpus > 1) set_active_pp_device(dev);
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    }
    if (st.num_gpus > 1) set_active_pp_device(0);
    cached_tokens_ = snap.tokens;
    live_context_tokens_.store(snap.tokens.size(), std::memory_order_relaxed);
    argmax_cache_valid_ = false;
}

// Exact official PLE 2/3-gram hash (`modeling_qwen4_moe.py:830-908`):
//   Respects `_shift_right_ignore_eos` across `eos_token_id` boundaries and uses
//   mathematical non-negative modulo `((mixed % V_h) + V_h) % V_h + offset_h`!
void stage_ple_rows_qwen4_family(int hist_start_idx, int M) {
    auto& st = *qwen4_family_state_;
    if (!st.has_ple || M <= 0) return;
    const auto& qc = st.qcfg;
    const int n_heads   = qc.ple_n_heads();
    const int h_per_ng  = qc.ple_heads_per_ngram;
    const int32_t eos   = qc.eos_token_id;
    const size_t rb     = st.ple_head_row_bytes;
    const int ple_dev   = st.layers[qc.ple_layer_idx].device_id;

    thread_local const uint8_t* s_row_ptrs[Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 32];
#if defined(_WIN32) || defined(_WIN64)
    thread_local WIN32_MEMORY_RANGE_ENTRY s_mre[Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 32];
    const bool do_scatter_prefetch = (!st.ple_fully_warm && M >= 2 && (M * n_heads) <= (Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 32));
#endif

    for (int m = 0; m < M; ++m) {
        const int p = hist_start_idx + m;
        const int64_t s0 = (p >= 0 && p < (int)st.token_history.size()) ? st.token_history[p] : eos;
        const int64_t s1 = (p - 1 >= 0 && p - 1 < (int)st.token_history.size()) ? st.token_history[p - 1] : eos;
        // `_shift_right_ignore_eos` for shift = 2: valid iff `p - 2 >= 0` AND `token_history[p - 1] != eos`!
        const int64_t s2 = (p - 2 >= 0 && p - 2 < (int)st.token_history.size() && s1 != eos)
                         ? st.token_history[p - 2]
                         : (int64_t)eos;

        int h_cursor = 0;
        for (int ng = 2; ng <= qc.ple_ngram_size; ++ng) {
            int64_t mixed = s0 * st.ple_multipliers[0] ^ (s1 * st.ple_multipliers[1]);
            if (ng >= 3) {
                mixed ^= (s2 * st.ple_multipliers[2]);
            }
            for (int k = 0; k < h_per_ng && h_cursor < n_heads; ++k, ++h_cursor) {
                const int64_t V = st.ple_head_vocab_sizes[h_cursor];
                int64_t rem = (V > 0) ? (mixed % V) : 0;
                if (rem < 0) rem += V;
                size_t row_id = (size_t)(rem + st.ple_head_offsets[h_cursor]);
                if (row_id >= st.ple_total_rows) row_id = row_id % std::max<size_t>(1, st.ple_total_rows);
                const uint8_t* rptr = st.mmap_ple_base + row_id * rb;
                const int flat_idx = m * n_heads + h_cursor;
                s_row_ptrs[flat_idx] = rptr;
#if defined(_WIN32) || defined(_WIN64)
                if (do_scatter_prefetch) {
                    s_mre[flat_idx].VirtualAddress = const_cast<uint8_t*>(rptr);
                    s_mre[flat_idx].NumberOfBytes  = rb;
                }
#endif
            }
        }
    }

#if defined(_WIN32) || defined(_WIN64)
    if (do_scatter_prefetch) {
        (void)PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)(M * n_heads), s_mre, 0);
    }
#elif defined(__APPLE__) || (defined(__linux__) && defined(USE_CPU))
    if (!st.ple_fully_warm && M >= 2) {
        static const size_t pg_sz = (size_t)sysconf(_SC_PAGESIZE);
        const uintptr_t pg_mask = ~(uintptr_t)(pg_sz - 1);
        const int tot_r = M * n_heads;
        for (int i = 0; i < tot_r; ++i) {
            uintptr_t p0 = ((uintptr_t)s_row_ptrs[i]) & pg_mask;
            uintptr_t p1 = ((uintptr_t)(s_row_ptrs[i] + rb - 1)) & pg_mask;
            (void)madvise((void*)p0, (p1 > p0) ? (2 * pg_sz) : pg_sz, MADV_WILLNEED);
        }
    }
#endif

    const int total_rows = M * n_heads;
    for (int i = 0; i < total_rows; ++i) {
        std::memcpy(st.h_ple_stage + (size_t)i * rb, s_row_ptrs[i], rb);
    }

    if (st.num_gpus > 1 && active_pp_dev_ != ple_dev) set_active_pp_device(ple_dev);
    CUDA_CHECK(cudaMemcpyAsync(
        st.d_ple_stage,
        st.h_ple_stage,
        (size_t)M * n_heads * rb,
        cudaMemcpyHostToDevice,
        main_stream_));
    moecher::qwen4::qf4_ple_dequant_batchM_cuda(
        st.ple_type,
        st.d_ple_stage,
        rb,
        n_heads,
        qc.ple_head_dim(),
        st.d_ple_emb_f32,
        st.d_ple_emb_q8_1,
        M,
        main_stream_);
}

// Helper to fetch an expert's host bytes (from Tier 2 Pinned, Tier 2.5 Unpinned, or Tier 3 SSD)
const uint8_t* fetch_host_expert_qwen4_family(int l, int eid, int bounce_slot) {
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    if (lw.h_pinned_exp_ptr[eid] != nullptr) {
        st.stat_l2_pinned_hits++;
        return lw.h_pinned_exp_ptr[eid];
    }
    if (lw.h_unpinned_exp_ptr[eid] != nullptr) {
        st.stat_l25_unpinned_hits++;
        return lw.h_unpinned_exp_ptr[eid];
    }
    st.stat_l3_ssd_reads++;
    uint8_t* dst = st.h_bounce_exp + (size_t)(bounce_slot & 63) * st.max_expert_blob_bytes;
    const uint64_t foff = lw.layer_file_offset + (uint64_t)eid * lw.expert_blob_bytes;
#if defined(_WIN32)
    _fseeki64(st.experts_fp, (int64_t)foff, SEEK_SET);
#else
    fseeko(st.experts_fp, (off_t)foff, SEEK_SET);
#endif
    (void)std::fread(dst, 1, lw.expert_blob_bytes, st.experts_fp);
    return dst;
}

// Helper to allocate or evict a Dynamic L1 VRAM LRU slot on layer `l` (returns nullptr if no slot available in this epoch)
inline uint8_t* try_promote_lru_qwen4_family(int l, int eid, bool& lru_dirty) {
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    if (lw.n_lru_slots <= 0) return nullptr;
    int best_s = -1;
    uint64_t best_t = UINT64_MAX;
    for (int s = 0; s < lw.n_lru_slots; ++s) {
        if (lw.lru_slot_epoch[s] == st.cur_token_epoch) continue;
        if (lw.lru_slot_eid[s] < 0) { best_s = s; break; }
        if (lw.lru_slot_last_used[s] < best_t) { best_t = lw.lru_slot_last_used[s]; best_s = s; }
    }
    if (best_s < 0) return nullptr;
    const int old_eid = lw.lru_slot_eid[best_s];
    if (old_eid >= 0) {
        lw.d_vram_exp_ptr[old_eid]   = nullptr;
        lw.h_vram_exp_table[old_eid] = nullptr;
        lw.exp_lru_slot[old_eid]     = -1;
    }
    uint8_t* d_dst = lw.d_lru_base + (size_t)best_s * lw.expert_blob_bytes;
    lw.lru_slot_eid[best_s]       = eid;
    lw.lru_slot_last_used[best_s] = ++st.lru_clock;
    lw.lru_slot_epoch[best_s]     = st.cur_token_epoch;
    lw.d_vram_exp_ptr[eid]        = d_dst;
    lw.h_vram_exp_table[eid]      = d_dst;
    lw.exp_lru_slot[eid]          = (int8_t)best_s;
    lru_dirty = true;
    return d_dst;
}

// Single-token MoE execution (`M = 1` decode or `--imatrix-dataset` calibration)
void run_moe_single_token_qwen4_family(int l, float* d_R_m, const float* d_x_m, const void* d_x_q8_m, const float* d_hc_gates_m, int m_slot = 0) {
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    const int dev = lw.device_id;
    const auto& d = st.dims;
    const int top_k = d.top_k;

    uint32_t* d_cnt_ptr = (collect_imatrix_ && l < st.qcfg.num_layers && d_expert_counts_.data)
        ? ((uint32_t*)d_expert_counts_.data + (size_t)l * d.n_experts)
        : nullptr;

    moecher::qwen4::qf4_router_topk_batchM_cuda(
        d,
        lw.d_moe_gate_inp, lw.moe_gate_inp_type,
        lw.d_moe_gate_inp_shexp, lw.moe_gate_inp_shexp_type,
        d_x_m,
        st.d_scratch_dev[dev],
        st.d_top_idx_dev[dev],
        st.d_top_w_dev[dev],
        st.d_shexp_gate_dev[dev],
        1,
        main_stream_,
        d_cnt_ptr);

    const bool force_imatrix_f32 = (collect_imatrix_ && l < st.qcfg.num_layers);

    // Fast Zero-Sync GPU Path: 100% of experts in Static L1 VRAM or Mapped Pinned L2 RAM!
    if (lw.d_all_vram_base != nullptr || (lw.all_decode_gpu_accessible && !enable_cpu_experts_)) {
        moecher::qwen4::qf4_moe_shexp_and_l1_decode_cuda(
            d, d_x_m, d_x_q8_m,
            lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
            lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
            lw.d_moe_down_shexp, lw.moe_down_shexp_type,
            lw.d_all_vram_base,
            (lw.d_all_vram_base != nullptr) ? nullptr : lw.d_decode_exp_table,
            lw.gate_exp_bytes, lw.up_exp_bytes, lw.expert_blob_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_top_idx_dev[dev],
            st.d_down_all_dev[dev],
            st.d_q8_interm_dev[dev],
            main_stream_,
            force_imatrix_f32);

        if (force_imatrix_f32) {
            const int max_inter = std::max(d.moe_inter, d.shared_inter);
            const int interm_blocks = (max_inter + 31) / 32;
            const float* f32_interm = (const float*)((const uint8_t*)st.d_q8_interm_dev[dev] + (size_t)(top_k + 1) * interm_blocks * 36);
            moecher::qwen4::qf4_accumulate_imatrix_cuda(
                d, d_x_m, f32_interm, st.d_top_idx_dev[dev],
                (float*)d_gate_accum_.data + (size_t)l * d.n_experts * d.hidden_size,
                (float*)d_down_accum_.data + (size_t)l * d.n_experts * d.moe_inter,
                nullptr, main_stream_);
        }

        moecher::qwen4::qf4_moe_accum_hc_write_decode_cuda(
            d, d_R_m, st.d_down_all_dev[dev], st.d_top_w_dev[dev],
            st.d_shexp_gate_dev[dev], d_hc_gates_m, nullptr, main_stream_);
        st.stat_l1_static_hits += (uint64_t)top_k;
        return;
    }

    // Hybrid 3-Tier Execution: Copy top_idx + top_w (64 B) & x_q8_1 (~2.3 KB if CPU experts active) async,
    // immediately launch GPU Shared Expert + L1 Hits on `main_stream_`, and overlap CPU AVX2 + `copy_stream` Dynamic LRU!
    const bool allow_cpu = enable_cpu_experts_ && !force_imatrix_f32 && (lw.moe_gate_exp_type != 30 && lw.moe_gate_exp_type != 1);
    CUDA_CHECK(cudaMemcpyAsync(st.h_top_idx, st.d_top_idx_dev[dev], top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
    CUDA_CHECK(cudaMemcpyAsync(st.h_top_w,   st.d_top_w_dev[dev],   top_k * sizeof(float),   cudaMemcpyDeviceToHost, main_stream_));
    if (allow_cpu) {
        CUDA_CHECK(cudaMemcpyAsync(st.h_x_q8_1, d_x_q8_m, moecher::qwen4::qf4_q8_1_bytes(d.hidden_size), cudaMemcpyDeviceToHost, main_stream_));
    }
    CUDA_CHECK(cudaEventRecord(st.router_event_dev[dev], main_stream_));

    // Launch Shared Expert + L1 VRAM Hits on GPU while CPU inspects `h_top_idx`!
    CUDA_CHECK(cudaMemsetAsync(st.d_down_all_dev[dev], 0, (size_t)(top_k + 1) * d.hidden_size * sizeof(float), main_stream_));
    moecher::qwen4::qf4_moe_shexp_and_l1_decode_cuda(
        d, d_x_m, d_x_q8_m,
        lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
        lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
        lw.d_moe_down_shexp, lw.moe_down_shexp_type,
        nullptr, lw.d_vram_exp_table,
        lw.gate_exp_bytes, lw.up_exp_bytes, lw.expert_blob_bytes,
        lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
        st.d_top_idx_dev[dev],
        st.d_down_all_dev[dev],
        st.d_q8_interm_dev[dev],
        main_stream_,
        force_imatrix_f32);

    CUDA_CHECK(cudaEventSynchronize(st.router_event_dev[dev]));
    st.cur_token_epoch++;

    int total_misses = 0;
    for (int k = 0; k < top_k; ++k) {
        const int eid = st.h_top_idx[k];
        if (eid >= 0 && eid < d.n_experts && lw.d_vram_exp_ptr[eid] == nullptr) total_misses++;
    }

    moecher::cpu_moe::CpuExpertTaskDesc cpu_tasks[16];
    int n_cpu = 0;
    int n_gpu_miss = 0;
    bool lru_dirty = false;

    for (int k = 0; k < top_k; ++k) {
        const int eid = st.h_top_idx[k];
        if (eid < 0 || eid >= d.n_experts) continue;
        if (lw.d_vram_exp_ptr[eid] != nullptr) {
            if (lw.is_static_vram[eid]) {
                st.stat_l1_static_hits++;
            } else {
                st.stat_l1_lru_hits++;
                const int sl = lw.exp_lru_slot[eid];
                if (sl >= 0 && sl < lw.n_lru_slots) {
                    lw.lru_slot_last_used[sl] = ++st.lru_clock;
                    lw.lru_slot_epoch[sl]     = st.cur_token_epoch;
                }
            }
            continue;
        }

        // Dual-Engine Overlap: if >= 2 misses and this expert is in Pinned RAM, promote 1 expert via PCIe `copy_stream`
        // into Dynamic L1 VRAM LRU in parallel while AVX2 CPU pool computes the remaining misses!
        const bool promote_pinned_parallel = allow_cpu && (total_misses >= 2) && (n_gpu_miss == 0) &&
                                             (lw.n_lru_slots > 0) && (lw.h_pinned_exp_ptr[eid] != nullptr);

        if (allow_cpu && !promote_pinned_parallel &&
            (lw.h_unpinned_exp_ptr[eid] != nullptr || lw.h_pinned_exp_ptr[eid] != nullptr)) {
            const uint8_t* h_blob = (lw.h_unpinned_exp_ptr[eid] != nullptr)
                ? lw.h_unpinned_exp_ptr[eid]
                : lw.h_pinned_exp_ptr[eid];
            if (lw.h_unpinned_exp_ptr[eid] != nullptr) st.stat_l25_unpinned_hits++;
            else                                       st.stat_l2_pinned_hits++;
            cpu_tasks[n_cpu].gate_ptr = h_blob;
            cpu_tasks[n_cpu].up_ptr   = h_blob + lw.gate_exp_bytes;
            cpu_tasks[n_cpu].down_ptr = h_blob + lw.gate_exp_bytes + lw.up_exp_bytes;
            cpu_tasks[n_cpu].weight   = st.h_top_w[k];
            n_cpu++;
            st.stat_cpu_computed++;
            continue;
        }

        uint8_t* d_dst = try_promote_lru_qwen4_family(l, eid, lru_dirty);
        if (d_dst == nullptr) {
            d_dst = st.d_miss_stage_dev[dev] + (size_t)n_gpu_miss * st.max_expert_blob_bytes;
        }

        const uint8_t* h_src = fetch_host_expert_qwen4_family(l, eid, n_gpu_miss);
        if (lw.h_pinned_exp_ptr[eid] != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
        } else {
            uint8_t* hb = st.h_bounce_exp + (size_t)n_gpu_miss * st.max_expert_blob_bytes;
            if (hb != h_src) std::memcpy(hb, h_src, lw.expert_blob_bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_dst, hb, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
        }

        st.h_miss_ptrs->gate[n_gpu_miss] = d_dst;
        st.h_miss_ptrs->up[n_gpu_miss]   = d_dst + lw.gate_exp_bytes;
        st.h_miss_ptrs->down[n_gpu_miss] = d_dst + lw.gate_exp_bytes + lw.up_exp_bytes;
        st.h_miss_ptrs->slot[n_gpu_miss] = k;
        n_gpu_miss++;
    }

    if (n_gpu_miss > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            st.d_miss_ptrs_dev[dev], st.h_miss_ptrs, sizeof(moecher::qwen4::Qf4ActiveExpertPtrs),
            cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
    }
    if (lru_dirty) {
        CUDA_CHECK(cudaMemcpyAsync(
            lw.d_vram_exp_table, lw.h_vram_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*),
            cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
    }
    if (n_gpu_miss > 0 || lru_dirty) {
        CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[dev], st.copy_stream_dev[dev]));
    }

    const size_t cpu_slot_off = ((size_t)l * Qwen4FamilyRuntimeState::MAX_MTP_VERIFY + (size_t)m_slot) * (size_t)d.hidden_size;
    float* h_cpu_dst = st.h_cpu_moe_out + cpu_slot_off;
    const float* d_cpu_dst = st.d_cpu_moe_out_dev[dev] + cpu_slot_off;

    // Run CPU AVX2 experts synchronously across worker pool WHILE GPU executes L1 hits + PCIe DMA!
    if (n_cpu > 0) {
        moecher::cpu_moe::CpuMoEExpertPool::instance().compute_experts_sync(
            n_cpu, cpu_tasks,
            lw.moe_gate_exp_type, lw.gate_exp_row_bytes,
            lw.moe_up_exp_type,   lw.up_exp_row_bytes,
            lw.moe_down_exp_type, lw.down_exp_row_bytes,
            st.h_x_q8_1, h_cpu_dst,
            d.hidden_size, d.moe_inter);
        _mm_sfence();
    }

    if (n_gpu_miss > 0 || lru_dirty) {
        CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[dev], 0));
    }
    if (n_gpu_miss > 0) {
        moecher::qwen4::qf4_moe_misses_decode_cuda(
            d, d_x_m, d_x_q8_m, st.d_miss_ptrs_dev[dev], n_gpu_miss,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_down_all_dev[dev], st.d_q8_interm_dev[dev], main_stream_, force_imatrix_f32);
    }

    if (force_imatrix_f32) {
        const int max_inter = std::max(d.moe_inter, d.shared_inter);
        const int interm_blocks = (max_inter + 31) / 32;
        const float* f32_interm = (const float*)((const uint8_t*)st.d_q8_interm_dev[dev] + (size_t)(top_k + 1) * interm_blocks * 36);
        moecher::qwen4::qf4_accumulate_imatrix_cuda(
            d, d_x_m, f32_interm, st.d_top_idx_dev[dev],
            (float*)d_gate_accum_.data + (size_t)l * d.n_experts * d.hidden_size,
            (float*)d_down_accum_.data + (size_t)l * d.n_experts * d.moe_inter,
            nullptr, main_stream_);
    }

    // Lock-free per-(layer, m) mapped `d_cpu_dst` eliminates `cudaStreamSynchronize(main_stream_)`!
    moecher::qwen4::qf4_moe_accum_hc_write_decode_cuda(
        d, d_R_m, st.d_down_all_dev[dev], st.d_top_w_dev[dev],
        st.d_shexp_gate_dev[dev], d_hc_gates_m,
        (n_cpu > 0) ? d_cpu_dst : nullptr,
        main_stream_);
}

// Batched Small-M MoE Execution (`M = 2..8`, e.g. NextN MTP Verification):
//   * All-VRAM (`16g_fast`): 100% zero-sync GPU execution (`qf4_moe_all_vram_smallM_cuda`)!
//   * Hybrid (`16g_q4k`): 1 batched router + 1 batched shared expert + deduplicated L1/Pinned tiles + lock-free AVX2 CPU overlap!
void run_moe_smallM_qwen4_family(int l, float* d_R, int M) {
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    const int dev = lw.device_id;
    const auto& d = st.dims;
    const int top_k = d.top_k;

    moecher::qwen4::qf4_router_topk_batchM_cuda(
        d,
        lw.d_moe_gate_inp, lw.moe_gate_inp_type,
        lw.d_moe_gate_inp_shexp, lw.moe_gate_inp_shexp_type,
        st.d_x_dev[dev],
        st.d_scratch_dev[dev],
        st.d_top_idx_dev[dev],
        st.d_top_w_dev[dev],
        st.d_shexp_gate_dev[dev],
        M,
        main_stream_);

    // Zero-Sync GPU Fast Path when 100% of experts are GPU-resident!
    if (lw.d_all_vram_base != nullptr || (lw.all_decode_gpu_accessible && !enable_cpu_experts_)) {
        moecher::qwen4::qf4_moe_all_vram_smallM_cuda(
            d, d_R,
            st.d_x_dev[dev], st.d_x_q8_1_dev[dev], st.d_hc_gates_dev[dev],
            lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
            lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
            lw.d_moe_down_shexp, lw.moe_down_shexp_type,
            st.d_shexp_gate_dev[dev],
            lw.d_all_vram_base,
            (lw.d_all_vram_base != nullptr) ? nullptr : lw.d_decode_exp_table,
            lw.gate_exp_bytes, lw.up_exp_bytes, lw.expert_blob_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_top_idx_dev[dev], st.d_top_w_dev[dev], M,
            st.d_tile_tasks_dev[dev], st.d_n_tiles_dev[dev],
            st.d_sub_out_dev[dev], st.d_scratch_dev[dev], st.d_q8_interm_dev[dev],
            main_stream_);
        st.stat_l1_static_hits += (uint64_t)(M * top_k);
        return;
    }

    const bool allow_cpu = enable_cpu_experts_ && (lw.moe_gate_exp_type != 30 && lw.moe_gate_exp_type != 1);
    const int total_pairs = M * top_k;
    const size_t x_q8_stride = moecher::qwen4::qf4_q8_1_bytes(d.hidden_size);

    CUDA_CHECK(cudaMemcpyAsync(st.h_top_idx, st.d_top_idx_dev[dev], total_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
    CUDA_CHECK(cudaMemcpyAsync(st.h_top_w,   st.d_top_w_dev[dev],   total_pairs * sizeof(float),   cudaMemcpyDeviceToHost, main_stream_));
    if (allow_cpu) {
        CUDA_CHECK(cudaMemcpyAsync(st.h_x_q8_1, st.d_x_q8_1_dev[dev], (size_t)M * x_q8_stride, cudaMemcpyDeviceToHost, main_stream_));
    }
    CUDA_CHECK(cudaEventRecord(st.router_event_dev[dev], main_stream_));

    // Immediately launch batched Shared Expert across all M tokens on GPU while CPU awaits router indices!
    moecher::qwen4::qf4_moe_shexp_prefill_batchM_cuda(
        d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
        lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
        lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
        lw.d_moe_down_shexp, lw.moe_down_shexp_type,
        st.d_shexp_gate_dev[dev], M,
        st.d_sub_out_dev[dev], st.d_scratch_dev[dev], st.d_q8_interm_dev[dev], main_stream_);

    CUDA_CHECK(cudaEventSynchronize(st.router_event_dev[dev]));
    st.cur_token_epoch++;

    // 1. Pack L1 VRAM hits across all M tokens into deduplicated `Qf4MoETileTask` tiles & count misses per expert
    int16_t open_l1_tile[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    int16_t eid_blob_slot[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    uint8_t miss_freq[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    std::fill_n(open_l1_tile, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);
    std::fill_n(eid_blob_slot, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);
    std::memset(miss_freq, 0, sizeof(miss_freq));

    int n_l1_blobs = 0;
    int n_l1_tiles = 0;
    int total_miss_pairs = 0;

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int eid = st.h_top_idx[m * top_k + k];
            const float wt = st.h_top_w[m * top_k + k];
            if (eid < 0 || eid >= d.n_experts) continue;
            if (lw.d_vram_exp_ptr[eid] != nullptr) {
                if (lw.is_static_vram[eid]) st.stat_l1_static_hits++;
                else {
                    st.stat_l1_lru_hits++;
                    const int sl = lw.exp_lru_slot[eid];
                    if (sl >= 0 && sl < lw.n_lru_slots) {
                        lw.lru_slot_last_used[sl] = ++st.lru_clock;
                        lw.lru_slot_epoch[sl]     = st.cur_token_epoch;
                    }
                }
                int bs = eid_blob_slot[eid];
                if (bs < 0) {
                    bs = n_l1_blobs++;
                    eid_blob_slot[eid] = (int16_t)bs;
                    st.h_prefill_blobs[bs] = lw.d_vram_exp_ptr[eid];
                }
                int ti = open_l1_tile[eid];
                if (ti < 0 || st.h_tile_tasks[ti].n_toks >= moecher::qwen4::QF4_MOE_TILE_M) {
                    ti = n_l1_tiles++;
                    open_l1_tile[eid] = (int16_t)ti;
                    st.h_tile_tasks[ti].blob_idx = bs;
                    st.h_tile_tasks[ti].n_toks   = 0;
                }
                const int c = st.h_tile_tasks[ti].n_toks++;
                st.h_tile_tasks[ti].tok_idx[c] = m;
                st.h_tile_tasks[ti].tok_w[c]   = wt;
            } else {
                miss_freq[eid]++;
                total_miss_pairs++;
            }
        }
    }

    if (n_l1_tiles > 0) {
        CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_blobs_dev[dev], st.h_prefill_blobs, n_l1_blobs * sizeof(uint8_t*), cudaMemcpyHostToDevice, main_stream_));
        CUDA_CHECK(cudaMemcpyAsync(st.d_tile_tasks_dev[dev], st.h_tile_tasks, n_l1_tiles * sizeof(moecher::qwen4::Qf4MoETileTask), cudaMemcpyHostToDevice, main_stream_));
        moecher::qwen4::qf4_moe_grouped_tiles_cuda(
            d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
            nullptr, lw.expert_blob_bytes, st.d_prefill_blobs_dev[dev],
            st.d_tile_tasks_dev[dev], n_l1_tiles,
            lw.gate_exp_bytes, lw.up_exp_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_sub_out_dev[dev], st.d_q8_interm_dev[dev], main_stream_, nullptr, /*small_tile_m=*/true);
    }

    // 2. Partition L1 misses: multi-hit Pinned-RAM experts (or up to 2 Pinned experts when busy, or all when !allow_cpu)
    //    stage ONCE on `copy_stream` into Dynamic LRU / `d_miss_stage`, while remaining misses run on AVX2 CPU pool!
    int16_t open_dma_tile[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    int16_t dma_blob_slot[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    std::fill_n(open_dma_tile, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);
    std::fill_n(dma_blob_slot, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);

    int n_dma_blobs = 0;
    int n_dma_tiles = 0;
    bool lru_dirty  = false;
    bool any_cpu    = false;

    moecher::cpu_moe::CpuExpertTaskDesc cpu_tasks[Qwen4FamilyRuntimeState::MAX_MTP_VERIFY][16];
    int n_cpu_m[Qwen4FamilyRuntimeState::MAX_MTP_VERIFY] = {0};

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int eid = st.h_top_idx[m * top_k + k];
            const float wt = st.h_top_w[m * top_k + k];
            if (eid < 0 || eid >= d.n_experts || miss_freq[eid] == 0) continue;

            // Route to GPU DMA if: !allow_cpu, OR in SSD, OR already staged for another token in this batch,
            // OR in Pinned RAM and (hit >= 2 times in this verify batch, or parallelizing 1-2 Pinned misses with CPU)!
            const bool in_ram = (lw.h_unpinned_exp_ptr[eid] != nullptr || lw.h_pinned_exp_ptr[eid] != nullptr);
            const bool want_dma = !allow_cpu || !in_ram || (dma_blob_slot[eid] >= 0) ||
                                  (lw.h_pinned_exp_ptr[eid] != nullptr && (miss_freq[eid] >= 2 || (total_miss_pairs >= 4 && n_dma_blobs < 2)));

            if (!want_dma) {
                const uint8_t* h_blob = (lw.h_unpinned_exp_ptr[eid] != nullptr)
                    ? lw.h_unpinned_exp_ptr[eid]
                    : lw.h_pinned_exp_ptr[eid];
                if (lw.h_unpinned_exp_ptr[eid] != nullptr) st.stat_l25_unpinned_hits++;
                else                                       st.stat_l2_pinned_hits++;
                const int ci = n_cpu_m[m]++;
                cpu_tasks[m][ci].gate_ptr = h_blob;
                cpu_tasks[m][ci].up_ptr   = h_blob + lw.gate_exp_bytes;
                cpu_tasks[m][ci].down_ptr = h_blob + lw.gate_exp_bytes + lw.up_exp_bytes;
                cpu_tasks[m][ci].weight   = wt;
                st.stat_cpu_computed++;
                any_cpu = true;
                continue;
            }

            int bs = dma_blob_slot[eid];
            if (bs < 0) {
                bs = n_dma_blobs++;
                dma_blob_slot[eid] = (int16_t)bs;
                uint8_t* d_dst = try_promote_lru_qwen4_family(l, eid, lru_dirty);
                if (d_dst == nullptr) {
                    d_dst = st.d_miss_stage_dev[dev] + (size_t)bs * st.max_expert_blob_bytes;
                }
                const uint8_t* h_src = fetch_host_expert_qwen4_family(l, eid, bs);
                if (lw.h_pinned_exp_ptr[eid] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
                } else {
                    uint8_t* hb = st.h_bounce_exp + (size_t)bs * st.max_expert_blob_bytes;
                    if (hb != h_src) std::memcpy(hb, h_src, lw.expert_blob_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, hb, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
                }
                st.h_prefill_blobs[Qwen4FamilyLayerWeights::MAX_EXPERTS + bs] = d_dst;
            }

            int ti = open_dma_tile[eid];
            const int tile_off = n_l1_tiles + n_dma_tiles;
            if (ti < 0 || st.h_tile_tasks[ti].n_toks >= moecher::qwen4::QF4_MOE_TILE_M) {
                ti = tile_off;
                n_dma_tiles++;
                open_dma_tile[eid] = (int16_t)ti;
                st.h_tile_tasks[ti].blob_idx = bs;
                st.h_tile_tasks[ti].n_toks   = 0;
            }
            const int c = st.h_tile_tasks[ti].n_toks++;
            st.h_tile_tasks[ti].tok_idx[c] = m;
            st.h_tile_tasks[ti].tok_w[c]   = wt;
        }
    }

    const uint8_t** d_dma_blobs = st.d_prefill_blobs_dev[dev] + Qwen4FamilyLayerWeights::MAX_EXPERTS;
    moecher::qwen4::Qf4MoETileTask* d_dma_tiles = st.d_tile_tasks_dev[dev] + n_l1_tiles;
    if (n_dma_tiles > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_dma_blobs, st.h_prefill_blobs + Qwen4FamilyLayerWeights::MAX_EXPERTS, n_dma_blobs * sizeof(uint8_t*), cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
        CUDA_CHECK(cudaMemcpyAsync(d_dma_tiles, st.h_tile_tasks + n_l1_tiles, n_dma_tiles * sizeof(moecher::qwen4::Qf4MoETileTask), cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
    }
    if (lru_dirty) {
        CUDA_CHECK(cudaMemcpyAsync(lw.d_vram_exp_table, lw.h_vram_exp_table, Qwen4FamilyLayerWeights::MAX_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
    }
    if (n_dma_tiles > 0 || lru_dirty) {
        CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[dev], st.copy_stream_dev[dev]));
    }

    const size_t layer_cpu_off = (size_t)l * Qwen4FamilyRuntimeState::MAX_MTP_VERIFY * (size_t)d.hidden_size;
    float* h_layer_cpu = st.h_cpu_moe_out + layer_cpu_off;
    const float* d_layer_cpu = st.d_cpu_moe_out_dev[dev] + layer_cpu_off;

    if (any_cpu) {
        for (int m = 0; m < M; ++m) {
            float* hm = h_layer_cpu + (size_t)m * d.hidden_size;
            if (n_cpu_m[m] > 0) {
                moecher::cpu_moe::CpuMoEExpertPool::instance().compute_experts_sync(
                    n_cpu_m[m], cpu_tasks[m],
                    lw.moe_gate_exp_type, lw.gate_exp_row_bytes,
                    lw.moe_up_exp_type,   lw.up_exp_row_bytes,
                    lw.moe_down_exp_type, lw.down_exp_row_bytes,
                    (const uint8_t*)st.h_x_q8_1 + (size_t)m * x_q8_stride,
                    hm, d.hidden_size, d.moe_inter);
            } else {
                std::memset(hm, 0, (size_t)d.hidden_size * sizeof(float));
            }
        }
        _mm_sfence();
    }

    if (n_dma_tiles > 0 || lru_dirty) {
        CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[dev], 0));
    }
    if (n_dma_tiles > 0) {
        const size_t interm_blocks = (d.moe_inter + 31) / 32;
        void* q8_dma_interm = (uint8_t*)st.d_q8_interm_dev[dev] + (size_t)n_l1_tiles * moecher::qwen4::QF4_MOE_TILE_M * interm_blocks * 36;
        moecher::qwen4::qf4_moe_grouped_tiles_cuda(
            d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
            nullptr, lw.expert_blob_bytes, d_dma_blobs,
            d_dma_tiles, n_dma_tiles,
            lw.gate_exp_bytes, lw.up_exp_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_sub_out_dev[dev], q8_dma_interm, main_stream_, nullptr, /*small_tile_m=*/true);
    }

    moecher::qwen4::qf4_hc_write_batchM_cuda(
        d, d_R, st.d_sub_out_dev[dev], st.d_hc_gates_dev[dev], M, main_stream_,
        any_cpu ? d_layer_cpu : nullptr);
}

// Grouped Batched Prefill MoE (`M > 8`):
//   * Packs L1 VRAM hits into `TILE_M = 8` grouped tasks (`Qf4MoETileTask`)
//   * NEVER reads Mapped Host RAM via zero-copy SM PCIe loads
//   * Overlaps double-buffered `2 x 32` async `copy_stream` DMA waves with GPU `main_stream_` compute!
void run_moe_prefill_chunk_qwen4_family(int l, float* d_R, int M) {
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    const int dev = lw.device_id;
    const auto& d = st.dims;
    const int top_k = d.top_k;

    moecher::qwen4::qf4_router_topk_batchM_cuda(
        d,
        lw.d_moe_gate_inp, lw.moe_gate_inp_type,
        lw.d_moe_gate_inp_shexp, lw.moe_gate_inp_shexp_type,
        st.d_x_dev[dev],
        st.d_scratch_dev[dev],
        st.d_top_idx_dev[dev],
        st.d_top_w_dev[dev],
        st.d_shexp_gate_dev[dev],
        M,
        main_stream_);

    // 100% Zero-Sync GPU Fast Path when all experts of layer `l` are in contiguous L1 VRAM (`16g_fast` or full static layer)!
    if (lw.d_all_vram_base != nullptr) {
        moecher::qwen4::qf4_moe_all_vram_smallM_cuda(
            d, d_R,
            st.d_x_dev[dev], st.d_x_q8_1_dev[dev], st.d_hc_gates_dev[dev],
            lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
            lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
            lw.d_moe_down_shexp, lw.moe_down_shexp_type,
            st.d_shexp_gate_dev[dev],
            lw.d_all_vram_base,
            nullptr,
            lw.gate_exp_bytes, lw.up_exp_bytes, lw.expert_blob_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_top_idx_dev[dev], st.d_top_w_dev[dev], M,
            st.d_tile_tasks_dev[dev], st.d_n_tiles_dev[dev],
            st.d_sub_out_dev[dev], st.d_scratch_dev[dev], st.d_q8_interm_dev[dev],
            main_stream_);
        st.stat_l1_static_hits += (uint64_t)(M * top_k);
        return;
    }

    const int total_pairs = M * top_k;
    CUDA_CHECK(cudaMemcpyAsync(st.h_top_idx, st.d_top_idx_dev[dev], total_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
    CUDA_CHECK(cudaMemcpyAsync(st.h_top_w,   st.d_top_w_dev[dev],   total_pairs * sizeof(float),   cudaMemcpyDeviceToHost, main_stream_));
    CUDA_CHECK(cudaEventRecord(st.router_event_dev[dev], main_stream_));

    // Immediately launch batched Shared Expert Tensor Core GEMMs on GPU while CPU awaits `router_event`!
    moecher::qwen4::qf4_moe_shexp_prefill_batchM_cuda(
        d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
        lw.d_moe_gate_shexp, lw.moe_gate_shexp_type,
        lw.d_moe_up_shexp,   lw.moe_up_shexp_type,
        lw.d_moe_down_shexp, lw.moe_down_shexp_type,
        st.d_shexp_gate_dev[dev], M,
        st.d_sub_out_dev[dev], st.d_scratch_dev[dev], st.d_q8_interm_dev[dev], main_stream_);

    CUDA_CHECK(cudaEventSynchronize(st.router_event_dev[dev]));

    int16_t open_hit_tile[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    int16_t eid_to_blob_slot[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    int32_t miss_head[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    std::fill_n(open_hit_tile, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);
    std::fill_n(eid_to_blob_slot, Qwen4FamilyLayerWeights::MAX_EXPERTS, (int16_t)-1);
    std::fill_n(miss_head, Qwen4FamilyLayerWeights::MAX_EXPERTS, -1);

    thread_local int32_t miss_next[Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 16];
    thread_local int32_t miss_tok[Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 16];
    thread_local float   miss_wt[Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK * 16];
    int     unique_miss_eids[Qwen4FamilyLayerWeights::MAX_EXPERTS];
    int     n_unique_misses = 0;
    int     n_miss_nodes    = 0;

    int n_hit_blobs = 0;
    int n_hit_tiles = 0;

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int eid = st.h_top_idx[m * top_k + k];
            const float wt = st.h_top_w[m * top_k + k];
            if (eid < 0 || eid >= d.n_experts) continue;

            // ONLY true L1 VRAM (`d_all_vram_base` or `d_vram_exp_ptr`) counts as a zero-DMA hit!
            const uint8_t* g_ptr = (lw.d_all_vram_base != nullptr)
                ? (lw.d_all_vram_base + (size_t)eid * lw.expert_blob_bytes)
                : lw.d_vram_exp_ptr[eid];

            if (g_ptr != nullptr) {
                int b_idx = -1;
                if (lw.d_all_vram_base != nullptr) {
                    b_idx = -(eid + 1);
                } else {
                    b_idx = eid_to_blob_slot[eid];
                    if (b_idx < 0) {
                        b_idx = n_hit_blobs++;
                        eid_to_blob_slot[eid] = (int16_t)b_idx;
                        st.h_prefill_blobs[b_idx] = g_ptr;
                    }
                }
                int ti = open_hit_tile[eid];
                if (ti < 0 || st.h_tile_tasks[ti].n_toks >= moecher::qwen4::QF4_MOE_TILE_M) {
                    ti = n_hit_tiles++;
                    open_hit_tile[eid] = (int16_t)ti;
                    st.h_tile_tasks[ti].blob_idx = b_idx;
                    st.h_tile_tasks[ti].n_toks   = 0;
                }
                const int c = st.h_tile_tasks[ti].n_toks++;
                st.h_tile_tasks[ti].tok_idx[c] = m;
                st.h_tile_tasks[ti].tok_w[c]   = wt;
            } else {
                if (miss_head[eid] < 0) {
                    unique_miss_eids[n_unique_misses++] = eid;
                }
                const int nd = n_miss_nodes++;
                miss_tok[nd]  = m;
                miss_wt[nd]   = wt;
                miss_next[nd] = miss_head[eid];
                miss_head[eid] = nd;
            }
        }
    }

    if (n_hit_tiles > 0) {
        if (n_hit_blobs > 0) {
            CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_blobs_dev[dev], st.h_prefill_blobs, n_hit_blobs * sizeof(uint8_t*), cudaMemcpyHostToDevice, main_stream_));
        }
        CUDA_CHECK(cudaMemcpyAsync(st.d_tile_tasks_dev[dev], st.h_tile_tasks, n_hit_tiles * sizeof(moecher::qwen4::Qf4MoETileTask), cudaMemcpyHostToDevice, main_stream_));
        moecher::qwen4::qf4_moe_grouped_tiles_cuda(
            d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
            lw.d_all_vram_base, lw.expert_blob_bytes, st.d_prefill_blobs_dev[dev],
            st.d_tile_tasks_dev[dev], n_hit_tiles,
            lw.gate_exp_bytes, lw.up_exp_bytes,
            lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
            st.d_sub_out_dev[dev], st.d_q8_interm_dev[dev], main_stream_);
    }

    // Stream deduplicated Host-RAM / SSD missed experts in double-buffered waves (`2 x 32` experts) on `copy_stream`
    // overlapped concurrently with `main_stream_` GPU execution!
    if (n_unique_misses > 0) {
        static constexpr int WAVE_CAP = 32;
        const size_t interm_blocks = (d.moe_inter + 31) / 32;
        int tile_cursor = n_hit_tiles;
        int wave_idx = 0;

        for (int u = 0; u < n_unique_misses; u += WAVE_CAP, ++wave_idx) {
            const int half_b = wave_idx & 1;
            const int wave_cnt = std::min(WAVE_CAP, n_unique_misses - u);

            // Ensure GPU `main_stream_` finished reading staging half `half_b` from wave `wave_idx - 2`
            CUDA_CHECK(cudaEventSynchronize(st.stage_free_event_dev[dev][half_b]));

            const int blob_base_off = Qwen4FamilyLayerWeights::MAX_EXPERTS + half_b * WAVE_CAP;
            const int stage_base_slot = half_b * WAVE_CAP;
            const int wave_tile_start = tile_cursor;
            int wave_tiles = 0;

            for (int b = 0; b < wave_cnt; ++b) {
                const int cur_eid = unique_miss_eids[u + b];
                uint8_t* d_stage = st.d_miss_stage_dev[dev] + (size_t)(stage_base_slot + b) * st.max_expert_blob_bytes;
                const uint8_t* h_src = fetch_host_expert_qwen4_family(l, cur_eid, stage_base_slot + b);
                if (lw.h_pinned_exp_ptr[cur_eid] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(d_stage, h_src, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
                } else {
                    uint8_t* hb = st.h_bounce_exp + (size_t)(stage_base_slot + b) * st.max_expert_blob_bytes;
                    if (hb != h_src) std::memcpy(hb, h_src, lw.expert_blob_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(d_stage, hb, lw.expert_blob_bytes, cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
                }
                st.h_prefill_blobs[blob_base_off + b] = d_stage;

                int cur_ti = -1;
                for (int nd = miss_head[cur_eid]; nd >= 0; nd = miss_next[nd]) {
                    if (cur_ti < 0 || st.h_tile_tasks[cur_ti].n_toks >= moecher::qwen4::QF4_MOE_TILE_M) {
                        cur_ti = tile_cursor++;
                        wave_tiles++;
                        st.h_tile_tasks[cur_ti].blob_idx = b;
                        st.h_tile_tasks[cur_ti].n_toks   = 0;
                    }
                    const int c = st.h_tile_tasks[cur_ti].n_toks++;
                    st.h_tile_tasks[cur_ti].tok_idx[c] = miss_tok[nd];
                    st.h_tile_tasks[cur_ti].tok_w[c]   = miss_wt[nd];
                }
            }

            const uint8_t** d_w_blobs = st.d_prefill_blobs_dev[dev] + blob_base_off;
            moecher::qwen4::Qf4MoETileTask* d_w_tiles = st.d_tile_tasks_dev[dev] + wave_tile_start;
            CUDA_CHECK(cudaMemcpyAsync(d_w_blobs, st.h_prefill_blobs + blob_base_off, wave_cnt * sizeof(uint8_t*), cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
            CUDA_CHECK(cudaMemcpyAsync(d_w_tiles, st.h_tile_tasks + wave_tile_start, wave_tiles * sizeof(moecher::qwen4::Qf4MoETileTask), cudaMemcpyHostToDevice, st.copy_stream_dev[dev]));
            CUDA_CHECK(cudaEventRecord(st.wave_ready_event_dev[dev][half_b], st.copy_stream_dev[dev]));

            CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.wave_ready_event_dev[dev][half_b], 0));
            void* q8_w_interm = (uint8_t*)st.d_q8_interm_dev[dev] + (size_t)wave_tile_start * moecher::qwen4::QF4_MOE_TILE_M * interm_blocks * 36;
            moecher::qwen4::qf4_moe_grouped_tiles_cuda(
                d, st.d_x_dev[dev], st.d_x_q8_1_dev[dev],
                nullptr, lw.expert_blob_bytes, d_w_blobs,
                d_w_tiles, wave_tiles,
                lw.gate_exp_bytes, lw.up_exp_bytes,
                lw.moe_gate_exp_type, lw.moe_up_exp_type, lw.moe_down_exp_type,
                st.d_sub_out_dev[dev], q8_w_interm, main_stream_);
            CUDA_CHECK(cudaEventRecord(st.stage_free_event_dev[dev][half_b], main_stream_));
        }
    }

    moecher::qwen4::qf4_hc_write_batchM_cuda(d, d_R, st.d_sub_out_dev[dev], st.d_hc_gates_dev[dev], M, main_stream_);
}

// Execute a single layer `l` (GDN or QSA + PLE + MoE) on `d_R` for `M` tokens starting at `pos_start`
void run_single_layer_qwen4_family(
    int l,
    float* d_R,
    int pos_start,
    int M,
    const int32_t* d_mrope_pos,
    bool save_m0_snap,
    bool skip_ffn = false,
    bool save_m1_snap = false)
{
    auto& st = *qwen4_family_state_;
    auto& lw = st.layers[l];
    const int dev = lw.device_id;
    const auto& d = st.dims;
    const float eps = st.qcfg.rms_norm_eps;
    const bool do_m1 = save_m1_snap && st.has_m1_snap && (M >= 2) && (l < st.qcfg.num_layers);

    // 1. Layer-1 PLE N-gram block (runs BEFORE attention hyper-connection on layer `ple_layer_idx`!)
    if (st.has_ple && l == st.qcfg.ple_layer_idx) {
        moecher::qwen4::qf4_ple_forward_batchM_cuda(
            d, d_R,
            (const float*)st.d_ple_norm_q,
            (const float*)st.d_ple_norm_k,
            (const float*)st.d_ple_norm_c,
            st.d_ple_key, st.ple_key_type,
            st.d_ple_val, st.ple_val_type,
            st.d_ple_conv1d, st.ple_conv_type,
            st.d_ple_emb_f32,
            st.d_ple_emb_q8_1,
            st.d_ple_conv_state,
            st.d_scratch_dev[dev],
            M, eps, main_stream_,
            save_m0_snap ? st.d_ple_conv_m0_snap : nullptr,
            do_m1 ? st.d_ple_conv_m1_snap : nullptr);
    }

    // 2. Attention Hyper-Connection Read -> GDN or QSA -> Hyper-Connection Write
    moecher::qwen4::qf4_hc_read_batchM_cuda(
        d, d_R,
        (const float*)lw.d_hc_attn_norm,
        (const uint16_t*)lw.d_hc_attn_down,
        (const uint16_t*)lw.d_hc_attn_up,
        skip_ffn ? nullptr : (const uint16_t*)lw.d_hc_attn_inject,
        st.d_x_dev[dev],
        st.d_x_q8_1_dev[dev],
        skip_ffn ? nullptr : st.d_hc_gates_dev[dev],
        st.d_scratch_dev[dev],
        M, eps, main_stream_);

    if (!lw.is_qsa) {
        moecher::qwen4::qf4_gdn_forward_batchM_cuda(
            d,
            st.d_x_dev[dev],
            st.d_x_q8_1_dev[dev],
            lw.d_gdn_qkv, lw.gdn_qkv_type,
            lw.d_gdn_z,   lw.gdn_z_type,
            (const uint16_t*)lw.d_gdn_a,
            (const uint16_t*)lw.d_gdn_b,
            (const float*)lw.d_gdn_conv1d,
            (const float*)lw.d_gdn_ssm_a,
            (const float*)lw.d_gdn_dt_bias,
            (const float*)lw.d_gdn_ssm_norm,
            lw.d_gdn_out, lw.gdn_out_type,
            lw.d_gdn_conv_state,
            lw.d_gdn_ssm_state,
            st.d_sub_out_dev[dev],
            st.d_scratch_dev[dev],
            st.d_q8_scratch_dev[dev],
            M, eps, main_stream_,
            save_m0_snap ? lw.d_gdn_conv_m0_snap : nullptr,
            save_m0_snap ? lw.d_gdn_ssm_m0_snap  : nullptr,
            do_m1 ? lw.d_gdn_conv_m1_snap : nullptr,
            do_m1 ? lw.d_gdn_ssm_m1_snap  : nullptr);
    } else {
        moecher::qwen4::qf4_qsa_forward_batchM_cuda(
            d,
            st.d_x_dev[dev],
            st.d_x_q8_1_dev[dev],
            lw.d_qsa_q, lw.qsa_q_type,
            lw.d_qsa_k, lw.qsa_k_type,
            lw.d_qsa_v, lw.qsa_v_type,
            (const float*)lw.d_qsa_q_norm,
            (const float*)lw.d_qsa_k_norm,
            lw.d_qsa_out, lw.qsa_out_type,
            (const uint16_t*)lw.d_qsa_idx_q,
            (const uint16_t*)lw.d_qsa_idx_k,
            (const float*)lw.d_qsa_idx_q_norm,
            (const float*)lw.d_qsa_idx_k_norm,
            lw.d_qsa_k_cache,
            lw.d_qsa_v_cache,
            lw.d_qsa_idx_pooled,
            lw.d_qsa_idx_tail,
            pos_start,
            d_mrope_pos,
            M,
            std::max(512, cfg_.max_seq_len),
            st.d_sub_out_dev[dev],
            st.d_scratch_dev[dev],
            st.d_sel_indices_dev[dev],
            st.d_q8_scratch_dev[dev],
            eps, main_stream_,
            save_m0_snap ? lw.d_qsa_idx_tail_m0_snap : nullptr,
            do_m1 ? lw.d_qsa_idx_tail_m1_snap : nullptr);
    }

    if (skip_ffn) {
        return;
    }

    moecher::qwen4::qf4_hc_write_batchM_cuda(d, d_R, st.d_sub_out_dev[dev], st.d_hc_gates_dev[dev], M, main_stream_);

    // 3. FFN Hyper-Connection Read -> Sparse MoE + Shared Expert -> Hyper-Connection Write
    moecher::qwen4::qf4_hc_read_batchM_cuda(
        d, d_R,
        (const float*)lw.d_hc_ffn_norm,
        (const uint16_t*)lw.d_hc_ffn_down,
        (const uint16_t*)lw.d_hc_ffn_up,
        (const uint16_t*)lw.d_hc_ffn_inject,
        st.d_x_dev[dev],
        st.d_x_q8_1_dev[dev],
        st.d_hc_gates_dev[dev],
        st.d_scratch_dev[dev],
        M, eps, main_stream_);

    if (M == 1 || collect_imatrix_) {
        const size_t x_q8_stride = moecher::qwen4::qf4_q8_1_bytes(d.hidden_size);
        for (int m = 0; m < M; ++m) {
            run_moe_single_token_qwen4_family(
                l,
                d_R + (size_t)m * d.hc_total(),
                st.d_x_dev[dev] + (size_t)m * d.hidden_size,
                (const uint8_t*)st.d_x_q8_1_dev[dev] + (size_t)m * x_q8_stride,
                st.d_hc_gates_dev[dev] + (size_t)m * d.hc_count,
                m);
        }
    } else if (M <= Qwen4FamilyRuntimeState::MAX_MTP_VERIFY) {
        run_moe_smallM_qwen4_family(l, d_R, M);
    } else {
        run_moe_prefill_chunk_qwen4_family(l, d_R, M);
    }
}

#include "qwen4_mtp.inl"

void forward_token_qwen4_family(int token_id, int position, bool compute_logits = true) {
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded) return;
    auto& st = *qwen4_family_state_;
    const auto& qc = st.qcfg;

    // Keep NextN MTP KV cache synchronized when a non-speculative step runs!
    if (st.has_mtp && st.mtp_R_valid && position > 0 && !collect_imatrix_) {
        const int32_t tok_arr[1] = {token_id};
        advance_mtp_kv_qwen4_family(st.d_mtp_R_last, tok_arr, position - 1, 1);
    }

    if (st.num_gpus > 1 && active_pp_dev_ != 0) set_active_pp_device(0);
    moecher::qwen4::qf4_bind_workspace_cuda(0, cublas_handle_, st.d_bf16_ws_dev[0], st.bf16_ws_bytes);

    // 1. Stage single token embedding (or visual embedding override if single-token prefill)
    int tok = (token_id >= 0 && token_id < qc.vocab_size) ? token_id : 0;
    std::memcpy(st.h_embd_stage, st.h_token_embd + (size_t)tok * st.token_embd_row_bytes, st.token_embd_row_bytes);
    st.h_embd_row_idx[0] = 0;
    CUDA_CHECK(cudaMemcpyAsync(st.d_embd_stage_dev[0], st.h_embd_stage, st.token_embd_row_bytes, cudaMemcpyHostToDevice, main_stream_));
    CUDA_CHECK(cudaMemcpyAsync(st.d_embd_row_idx_dev[0], st.h_embd_row_idx, sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));

    const uint16_t* d_vis_ptr = nullptr;
    int vis_rel = -1, vis_cnt = 0;
    if (active_visual_embeddings_ != nullptr && visual_embed_start_pos_ >= 0 &&
        position >= visual_embed_start_pos_ && position < visual_embed_start_pos_ + visual_embed_num_tokens_) {
        d_vis_ptr = (const uint16_t*)active_visual_embeddings_ + (size_t)(position - visual_embed_start_pos_) * qc.hidden_size;
        vis_rel = 0;
        vis_cnt = 1;
    }

    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(
        st.token_embd_type,
        st.d_embd_stage_dev[0],
        st.token_embd_row_bytes,
        st.d_embd_row_idx_dev[0],
        d_vis_ptr, vis_rel, vis_cnt,
        st.d_R_dev[0],
        1, qc.hidden_size, qc.hc_count,
        main_stream_);

    if (position == 0 && collect_imatrix_) {
        // When streaming long imatrix chunks modulo max_seq_len, keep history bounded
        if ((int)st.token_history.size() > cfg_.max_seq_len) st.token_history.clear();
    }
    st.token_history.push_back(token_id);
    if (st.has_ple) {
        stage_ple_rows_qwen4_family((int)st.token_history.size() - 1, 1);
    }

    const bool use_mrope = (st.mrope_delta != 0);
    if (use_mrope) {
        const int rp = position + st.mrope_delta;
        int32_t mp[3] = {rp, rp, rp};
        for (int dev = 0; dev < st.num_gpus; ++dev) {
            if (st.num_gpus > 1) set_active_pp_device(dev);
            CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], mp, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
        }
        if (st.num_gpus > 1) set_active_pp_device(0);
    }

    for (int l = 0; l < qc.num_layers; ++l) {
        const int dev = st.layers[l].device_id;
        if (st.num_gpus > 1 && active_pp_dev_ != dev) {
            CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[active_pp_dev_], main_stream_));
            const int prev_dev = active_pp_dev_;
            set_active_pp_device(dev);
            CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[prev_dev], 0));
            CUDA_CHECK(cudaMemcpyAsync(st.d_R_dev[dev], st.d_R_dev[prev_dev], (size_t)st.dims.hc_total() * sizeof(float), cudaMemcpyDefault, main_stream_));
            moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);
        }
        run_single_layer_qwen4_family(l, st.d_R_dev[dev], position, 1, use_mrope ? st.d_mrope_pos_dev[dev] : nullptr, /*save_m0_snap=*/false);
    }

    const int out_dev = (st.num_gpus > 1) ? 1 : 0;
    if (st.has_mtp && !collect_imatrix_) {
        CUDA_CHECK(cudaMemcpyAsync(
            st.d_mtp_R_last, st.d_R_dev[out_dev], (size_t)st.dims.hc_total() * sizeof(float), cudaMemcpyDeviceToDevice, main_stream_));
        st.mtp_R_valid = true;
    }

    if (compute_logits) {
        moecher::qwen4::qf4_hc_read_batchM_cuda(
            st.dims,
            st.d_R_dev[out_dev],
            (const float*)st.d_out_hc_norm,
            (const uint16_t*)st.d_out_hc_down,
            (const uint16_t*)st.d_out_hc_up,
            nullptr,
            st.d_x_dev[out_dev],
            st.d_x_q8_1_dev[out_dev],
            nullptr,
            st.d_scratch_dev[out_dev],
            1, qc.rms_norm_eps, main_stream_);

        float* logits_dst = (st.num_gpus > 1) ? st.d_mtp_logits : buf_logits_.f32();
        if (logits_dst == nullptr) logits_dst = buf_logits_.f32();
        moecher::qwen4::qf4_project_cuda(
            st.output_type,
            st.d_output_dev[out_dev],
            st.d_x_dev[out_dev],
            st.d_x_q8_1_dev[out_dev],
            logits_dst,
            qc.vocab_size,
            qc.hidden_size,
            main_stream_);

        if (st.num_gpus > 1 && logits_dst != buf_logits_.f32()) {
            CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            set_active_pp_device(0);
            CUDA_CHECK(cudaMemcpyAsync(buf_logits_.f32(), logits_dst, (size_t)qc.vocab_size * sizeof(float), cudaMemcpyDefault, main_stream_));
        }
    } else if (st.num_gpus > 1 && active_pp_dev_ != 0) {
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        set_active_pp_device(0);
    }
}

void prefill_prompt_batched_qwen4_family(
    const std::vector<int>& prompt,
    int start_pos,
    bool compute_last_logits = true)
{
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded) return;
    auto& st = *qwen4_family_state_;
    const auto& qc = st.qcfg;
    const int total_len = (int)prompt.size();
    if (start_pos >= total_len) return;

    // Precompute 3D M-RoPE coordinates across the prompt when multimodal image tokens are active!
    const bool has_vis = (active_visual_embeddings_ != nullptr && visual_embed_start_pos_ >= 0 && visual_embed_num_tokens_ > 0);
    std::vector<int32_t> full_mrope;
    if (has_vis || st.mrope_delta != 0) {
        full_mrope.resize((size_t)total_len * 3);
        const int p0   = visual_embed_start_pos_;
        const int vcnt = visual_embed_num_tokens_;
        const int gs   = std::max(1, (int)std::round(std::sqrt((double)vcnt)));
        int cur_delta  = has_vis ? 0 : st.mrope_delta;

        for (int i = 0; i < total_len; ++i) {
            if (has_vis && i >= p0 && i < p0 + vcnt) {
                const int k = i - p0;
                const int r = k / gs;
                const int c = k % gs;
                full_mrope[i * 3 + 0] = p0;
                full_mrope[i * 3 + 1] = p0 + r;
                full_mrope[i * 3 + 2] = p0 + c;
                if (i + 1 == p0 + vcnt) {
                    cur_delta = gs - vcnt; // e.g. 24 - 576 = -552 (`modeling_qwen4_moe.py:2195`)
                }
            } else {
                const int rp = i + cur_delta;
                full_mrope[i * 3 + 0] = rp;
                full_mrope[i * 3 + 1] = rp;
                full_mrope[i * 3 + 2] = rp;
            }
        }
        st.mrope_delta = cur_delta;
    }

    if ((int)st.token_history.size() != start_pos) {
        st.token_history.assign(prompt.begin(), prompt.begin() + start_pos);
    }

    int pos = start_pos;
    while (pos < total_len) {
        const int M = std::min(total_len - pos, Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK);
        const bool is_last_chunk = (pos + M == total_len);

        // If `pos > start_pos` or `start_pos > 0` and MTP has `d_mtp_R_last` from `pos - 1`,
        // advance MTP at `pos - 1` using `prompt[pos]` BEFORE overwriting `d_mtp_R_last`!
        if (st.has_mtp && st.mtp_R_valid && pos > 0) {
            const int32_t next_tok0[1] = {prompt[pos]};
            const int32_t* d_mp_prev = nullptr;
            if (!full_mrope.empty()) {
                const int out_dev = (st.num_gpus > 1) ? 1 : 0;
                if (st.num_gpus > 1) set_active_pp_device(out_dev);
                CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[out_dev], &full_mrope[(size_t)(pos - 1) * 3], 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
                d_mp_prev = st.d_mrope_pos_dev[out_dev];
            }
            advance_mtp_kv_qwen4_family(st.d_mtp_R_last, next_tok0, pos - 1, 1, d_mp_prev);
        }

        if (st.num_gpus > 1 && active_pp_dev_ != 0) set_active_pp_device(0);
        moecher::qwen4::qf4_bind_workspace_cuda(0, cublas_handle_, st.d_bf16_ws_dev[0], st.bf16_ws_bytes);

        // 1. Deduplicate & stage token embeddings for `prompt[pos .. pos + M - 1]`
        for (int m = 0; m < M; ++m) {
            int tok = prompt[pos + m];
            if (tok < 0 || tok >= qc.vocab_size) tok = 0;
            std::memcpy(
                st.h_embd_stage + (size_t)m * st.token_embd_row_bytes,
                st.h_token_embd + (size_t)tok * st.token_embd_row_bytes,
                st.token_embd_row_bytes);
            st.h_embd_row_idx[m] = m;
            st.token_history.push_back(prompt[pos + m]);
        }
        CUDA_CHECK(cudaMemcpyAsync(st.d_embd_stage_dev[0], st.h_embd_stage, (size_t)M * st.token_embd_row_bytes, cudaMemcpyHostToDevice, main_stream_));
        CUDA_CHECK(cudaMemcpyAsync(st.d_embd_row_idx_dev[0], st.h_embd_row_idx, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));

        const uint16_t* d_vis_sub = nullptr;
        int vis_rel = -1, vis_cnt = 0;
        if (has_vis) {
            const int ov_start = std::max(pos, visual_embed_start_pos_);
            const int ov_end   = std::min(pos + M, visual_embed_start_pos_ + visual_embed_num_tokens_);
            if (ov_end > ov_start) {
                vis_rel = ov_start - pos;
                vis_cnt = ov_end - ov_start;
                d_vis_sub = (const uint16_t*)active_visual_embeddings_ + (size_t)(ov_start - visual_embed_start_pos_) * qc.hidden_size;
            }
        }

        moecher::qwen4::qf4_embed_to_hc_batchM_cuda(
            st.token_embd_type,
            st.d_embd_stage_dev[0],
            st.token_embd_row_bytes,
            st.d_embd_row_idx_dev[0],
            d_vis_sub, vis_rel, vis_cnt,
            st.d_R_dev[0],
            M, qc.hidden_size, qc.hc_count,
            main_stream_);

        if (st.has_ple) {
            stage_ple_rows_qwen4_family((int)st.token_history.size() - M, M);
        }

        if (!full_mrope.empty()) {
            for (int dev = 0; dev < st.num_gpus; ++dev) {
                if (st.num_gpus > 1) set_active_pp_device(dev);
                CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], &full_mrope[(size_t)pos * 3], (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
            }
            if (st.num_gpus > 1) set_active_pp_device(0);
        }

        // 2. Run all 40 Trunk layers for chunk `[pos .. pos + M - 1]`
        for (int l = 0; l < qc.num_layers; ++l) {
            const int dev = st.layers[l].device_id;
            if (st.num_gpus > 1 && active_pp_dev_ != dev) {
                CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[active_pp_dev_], main_stream_));
                const int prev_dev = active_pp_dev_;
                set_active_pp_device(dev);
                CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[prev_dev], 0));
                CUDA_CHECK(cudaMemcpyAsync(
                    st.d_R_dev[dev], st.d_R_dev[prev_dev],
                    (size_t)M * st.dims.hc_total() * sizeof(float),
                    cudaMemcpyDefault, main_stream_));
                moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);
            }
            const int32_t* d_mp = !full_mrope.empty() ? st.d_mrope_pos_dev[dev] : nullptr;
            run_single_layer_qwen4_family(l, st.d_R_dev[dev], pos, M, d_mp, /*save_m0_snap=*/false);
        }

        // 3. Populate MTP KV cache for intra-chunk pairs `(R_trunk[0..M-2], prompt[pos+1..pos+M-1])`
        //    and save `R_trunk[M - 1]` into `st.d_mtp_R_last`!
        const int out_dev = (st.num_gpus > 1) ? 1 : 0;
        if (st.has_mtp) {
            CUDA_CHECK(cudaMemcpyAsync(
                st.d_mtp_R_last,
                st.d_R_dev[out_dev] + (size_t)(M - 1) * st.dims.hc_total(),
                (size_t)st.dims.hc_total() * sizeof(float),
                cudaMemcpyDeviceToDevice,
                main_stream_));
            st.mtp_R_valid = true;

            if (M > 1) {
                // Copy R_trunk[0 .. M - 2] to scratch/work buffer before MTP mutates its own R buffer
                const int32_t* d_mp_mtp = !full_mrope.empty() ? st.d_mrope_pos_dev[out_dev] : nullptr;
                advance_mtp_kv_qwen4_family(st.d_R_dev[out_dev], &prompt[pos + 1], pos, M - 1, d_mp_mtp);
            }
        }

        // 4. On final chunk, compute last token's logits via `output_hc_*` + `output.weight`!
        if (is_last_chunk && compute_last_logits) {
            if (st.num_gpus > 1 && active_pp_dev_ != out_dev) set_active_pp_device(out_dev);
            moecher::qwen4::qf4_bind_workspace_cuda(out_dev, cublas_handle_, st.d_bf16_ws_dev[out_dev], st.bf16_ws_bytes);

            const float* R_last = st.d_R_dev[out_dev] + (size_t)(M - 1) * st.dims.hc_total();
            moecher::qwen4::qf4_hc_read_batchM_cuda(
                st.dims,
                R_last,
                (const float*)st.d_out_hc_norm,
                (const uint16_t*)st.d_out_hc_down,
                (const uint16_t*)st.d_out_hc_up,
                nullptr,
                st.d_x_dev[out_dev],
                st.d_x_q8_1_dev[out_dev],
                nullptr,
                st.d_scratch_dev[out_dev],
                1, qc.rms_norm_eps, main_stream_);

            float* logits_dst = (st.num_gpus > 1) ? st.d_mtp_logits : buf_logits_.f32();
            if (logits_dst == nullptr) logits_dst = buf_logits_.f32();
            moecher::qwen4::qf4_project_cuda(
                st.output_type,
                st.d_output_dev[out_dev],
                st.d_x_dev[out_dev],
                st.d_x_q8_1_dev[out_dev],
                logits_dst,
                qc.vocab_size,
                qc.hidden_size,
                main_stream_);

            if (st.num_gpus > 1 && logits_dst != buf_logits_.f32()) {
                CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                set_active_pp_device(0);
                CUDA_CHECK(cudaMemcpyAsync(buf_logits_.f32(), logits_dst, (size_t)qc.vocab_size * sizeof(float), cudaMemcpyDefault, main_stream_));
            }
        } else if (st.num_gpus > 1 && active_pp_dev_ != 0) {
            CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            set_active_pp_device(0);
        }

        pos += M;
    }
}
