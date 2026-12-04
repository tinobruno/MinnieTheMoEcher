#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/qwen4_kernels.cuh"
#include "logging.hpp"

// ============================================================================
//  Qwen3.8-Flash-Next DFlash2 Parallel Block-Diffusion Speculative Drafter
//  - Loads "DF2P" v1 binary pack (incoai/Qwen3.8-Flash-Next-DFlash2, Q4_0+F32)
//  - 5-layer bidirectional sliding-window (2048) transformer + 2-tap dynamic conv
//  - Target backbone taps: completed 4-stream mean after layers [5, 15, 25, 35, 45]
//  - CandidateSelector: Top-16 via target LM head + rank-256 Q4_0 codebook lattice
//  - Supports both lossless greedy (temp == 0) and lossless stochastic (temp > 0)
// ============================================================================

struct Qwen4DFlash2Engine {
    bool loaded = false;
    int   mask_token_id = 248077;
    float rms_eps       = 1e-6f;
    float draft_conf    = 0.40f;
    int   max_drafts    = QWEN4_DFLASH2_GAMMA;
    int   tap_layers[5] = {5, 15, 25, 35, 45};

    // Contiguous VRAM weight slab + KV cache + workspace
    uint8_t*  d_weights_blob    = nullptr;
    size_t    weights_blob_bytes = 0;
    uint16_t* d_kv_pool         = nullptr; // [5, 2 (K/V), 4096, 1024] BF16 = 40.0 MiB
    size_t    kv_pool_bytes     = 0;
    float*    d_work_f32        = nullptr; // 512K floats = 2.0 MiB
    void*     d_work_q8         = nullptr; // 1.0 MiB
    uint8_t*  d_mask_embd_row   = nullptr; // Pre-uploaded target embedding row for mask_token_id
    uint8_t*  d_anchor_embd_row = nullptr; // Staged target embedding row for current anchor token

    // Pinned Mapped I/O packet (host <-> GPU single-packet stage + output)
    struct PinnedPacket {
        float   uniforms[8];
        int32_t out_tokens[8];
        int32_t out_num_drafts;
        int32_t pad_num[3];
        int32_t out_cand_ids[7 * 16];
        float   out_q_probs[7 * 16];
        uint8_t anchor_embd_stage[4096];
    };
    PinnedPacket* h_pkt = nullptr;
    PinnedPacket* d_pkt = nullptr;

    // Resolved device pointers inside d_weights_blob
    const void*  d_fc_w                  = nullptr;
    const float* d_hidden_norm_w         = nullptr;
    const float* d_final_norm_w          = nullptr;
    const void*  d_sel_hidden_proj_w     = nullptr;
    const void*  d_sel_pred_codebook_q4  = nullptr;
    const void*  d_sel_succ_codebook_q4  = nullptr;
    Qwen4DFlash2LayerDevice layers[QWEN4_DFLASH2_LAYERS];

    ~Qwen4DFlash2Engine() {
        unload();
    }

    void unload() {
        if (d_weights_blob)    { cudaFree(d_weights_blob);    d_weights_blob    = nullptr; }
        if (d_kv_pool)         { cudaFree(d_kv_pool);         d_kv_pool         = nullptr; }
        if (d_work_f32)        { cudaFree(d_work_f32);        d_work_f32        = nullptr; }
        if (d_work_q8)         { cudaFree(d_work_q8);         d_work_q8         = nullptr; }
        if (d_mask_embd_row)   { cudaFree(d_mask_embd_row);   d_mask_embd_row   = nullptr; }
        if (d_anchor_embd_row) { cudaFree(d_anchor_embd_row); d_anchor_embd_row = nullptr; }
        if (h_pkt)             { cudaFreeHost(h_pkt);         h_pkt             = nullptr; d_pkt = nullptr; }
        loaded = false;
    }

    size_t total_vram_bytes() const {
        if (!loaded) return 0;
        return weights_blob_bytes + kv_pool_bytes + (512ULL * 1024 * sizeof(float)) + (1024ULL * 1024) + 8192;
    }

    int tap_slot_for_layer(int l) const {
        if (!loaded) return -1;
        for (int i = 0; i < 5; ++i) {
            if (tap_layers[i] == l) return i;
        }
        return -1;
    }

    bool load(const std::string& pack_path, const uint8_t* h_target_token_embd, size_t embd_row_bytes, int target_vocab_size) {
        unload();
        if (pack_path.empty() || !std::filesystem::exists(pack_path)) return false;

        FILE* fp = std::fopen(pack_path.c_str(), "rb");
        if (!fp) return false;

        char magic[4] = {0};
        uint32_t version = 0, hdr_len = 0;
        if (std::fread(magic, 1, 4, fp) != 4 ||
            std::fread(&version, 4, 1, fp) != 1 ||
            std::fread(&hdr_len, 4, 1, fp) != 1 ||
            std::memcmp(magic, "DF2P", 4) != 0 || version != 1 || hdr_len == 0 || hdr_len > (1024 * 1024))
        {
            std::fclose(fp);
            LOG_WARN("[DFlash2] Invalid pack header in %s", pack_path.c_str());
            return false;
        }

        std::string hdr_txt(hdr_len, '\0');
        if (std::fread(&hdr_txt[0], 1, hdr_len, fp) != hdr_len) {
            std::fclose(fp);
            return false;
        }
        const uint64_t data_base_off = 12ULL + (uint64_t)hdr_len;

        struct TensorEntry {
            std::string dtype;
            int64_t d0 = 0, d1 = 0;
            uint64_t rel_off = 0, nbytes = 0;
        };
        std::unordered_map<std::string, TensorEntry> tmap;
        std::unordered_map<std::string, std::string> cfg_map;
        uint64_t max_end_off = 0;

        std::istringstream iss(hdr_txt);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line == "end") break;
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                if (!k.empty()) cfg_map[k] = v;
            } else if (tag == "t") {
                std::string name;
                TensorEntry te;
                ls >> name >> te.dtype >> te.d0 >> te.d1 >> te.rel_off >> te.nbytes;
                if (!name.empty() && te.nbytes > 0) {
                    tmap[name] = te;
                    max_end_off = std::max<uint64_t>(max_end_off, te.rel_off + te.nbytes);
                }
            }
        }

        if (cfg_map.count("mask_token")) mask_token_id = std::atoi(cfg_map["mask_token"].c_str());
        if (cfg_map.count("eps"))        rms_eps       = (float)std::atof(cfg_map["eps"].c_str());
        const int cfg_vocab = cfg_map.count("vocab") ? std::atoi(cfg_map["vocab"].c_str()) : target_vocab_size;
        if (cfg_vocab != target_vocab_size || mask_token_id < 0 || mask_token_id >= target_vocab_size) {
            std::fclose(fp);
            LOG_WARN("[DFlash2] Vocab/mask mismatch: pack vocab=%d mask=%d vs target vocab=%d",
                     cfg_vocab, mask_token_id, target_vocab_size);
            return false;
        }

        // Check free VRAM (need ~370 MiB for weights + KV ring + scratch while keeping safety reserve)
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            const size_t required = (size_t)max_end_off + (64ULL * 1024 * 1024) + (256ULL * 1024 * 1024);
            if (free_vram < required) {
                std::fclose(fp);
                LOG_WARN("[DFlash2] Skipping DFlash2 load: %.1f MiB free VRAM < %.1f MiB required.",
                         (double)free_vram / (1024.0 * 1024.0), (double)required / (1024.0 * 1024.0));
                return false;
            }
        }

        // Stream weights into VRAM in 16 MiB chunks (avoids allocating a 324 MiB temporary host buffer)
        weights_blob_bytes = (size_t)max_end_off;
        if (cudaMalloc((void**)&d_weights_blob, weights_blob_bytes) != cudaSuccess) {
            std::fclose(fp);
            unload();
            return false;
        }
#if defined(_WIN32)
        _fseeki64(fp, (int64_t)data_base_off, SEEK_SET);
#else
        fseeko(fp, (off_t)data_base_off, SEEK_SET);
#endif
        constexpr size_t CHUNK = 16ULL * 1024 * 1024;
        std::vector<uint8_t> chunk_buf(CHUNK);
        size_t copied = 0;
        while (copied < weights_blob_bytes) {
            const size_t to_read = std::min(CHUNK, weights_blob_bytes - copied);
            if (std::fread(chunk_buf.data(), 1, to_read, fp) != to_read) {
                std::fclose(fp);
                unload();
                return false;
            }
            if (cudaMemcpy(d_weights_blob + copied, chunk_buf.data(), to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fclose(fp);
                unload();
                return false;
            }
            copied += to_read;
        }
        std::fclose(fp);

        auto req_ptr = [&](const std::string& name, uint64_t* out_off = nullptr, uint64_t* out_sz = nullptr) -> const void* {
            auto it = tmap.find(name);
            if (it == tmap.end()) return nullptr;
            if (out_off) *out_off = it->second.rel_off;
            if (out_sz)  *out_sz  = it->second.nbytes;
            return (const void*)(d_weights_blob + it->second.rel_off);
        };

        d_fc_w                 = req_ptr("fc.weight");
        d_hidden_norm_w        = (const float*)req_ptr("hidden_norm.weight");
        d_final_norm_w         = (const float*)req_ptr("norm.weight");
        d_sel_hidden_proj_w    = req_ptr("candidate_selector.hidden_projection.weight");
        d_sel_pred_codebook_q4 = req_ptr("candidate_selector.predecessor_codebook");
        d_sel_succ_codebook_q4 = req_ptr("candidate_selector.successor_codebook");
        if (!d_fc_w || !d_hidden_norm_w || !d_final_norm_w ||
            !d_sel_hidden_proj_w || !d_sel_pred_codebook_q4 || !d_sel_succ_codebook_q4)
        {
            LOG_WARN("[DFlash2] Missing global or selector tensors in %s", pack_path.c_str());
            unload();
            return false;
        }

        // Allocate circular 4096-slot KV cache [5, 2, 4096, 1024] BF16 = 40.0 MiB
        const size_t per_cache_elems = (size_t)QWEN4_DFLASH2_KV_RING * 1024;
        kv_pool_bytes = (size_t)QWEN4_DFLASH2_LAYERS * 2 * per_cache_elems * sizeof(uint16_t);
        if (cudaMalloc((void**)&d_kv_pool, kv_pool_bytes) != cudaSuccess ||
            cudaMalloc((void**)&d_work_f32, 512ULL * 1024 * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_work_q8,  1024ULL * 1024) != cudaSuccess ||
            cudaMalloc((void**)&d_mask_embd_row,   embd_row_bytes) != cudaSuccess ||
            cudaMalloc((void**)&d_anchor_embd_row, embd_row_bytes) != cudaSuccess ||
            cudaHostAlloc((void**)&h_pkt, sizeof(PinnedPacket), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**)&d_pkt, h_pkt, 0) != cudaSuccess)
        {
            unload();
            return false;
        }
        cudaMemset(d_kv_pool, 0, kv_pool_bytes);
        std::memset(h_pkt, 0, sizeof(PinnedPacket));
        cudaMemcpy(
            d_mask_embd_row,
            h_target_token_embd + (size_t)mask_token_id * embd_row_bytes,
            embd_row_bytes,
            cudaMemcpyHostToDevice);

        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            const std::string pfx = "layers." + std::to_string(l) + ".";
            uint64_t q_off = 0, q_sz = 0, k_off = 0, k_sz = 0, v_off = 0, g_off = 0, g_sz = 0, u_off = 0;
            auto& lw = layers[l];
            lw.d_qkv_proj       = req_ptr(pfx + "self_attn.q_proj.weight", &q_off, &q_sz);
            lw.d_k_proj         = req_ptr(pfx + "self_attn.k_proj.weight", &k_off, &k_sz);
            lw.d_v_proj         = req_ptr(pfx + "self_attn.v_proj.weight", &v_off, nullptr);
            lw.d_o_proj         = req_ptr(pfx + "self_attn.o_proj.weight");
            lw.d_gate_up_proj   = req_ptr(pfx + "mlp.gate_proj.weight", &g_off, &g_sz);
            const void* d_up    = req_ptr(pfx + "mlp.up_proj.weight",   &u_off, nullptr);
            lw.d_down_proj      = req_ptr(pfx + "mlp.down_proj.weight");
            lw.d_attn_conv_proj = req_ptr(pfx + "attention_conv.kernel_projection.weight");
            lw.d_mlp_conv_proj  = req_ptr(pfx + "mlp_conv.kernel_projection.weight");
            lw.d_input_ln       = (const float*)req_ptr(pfx + "input_layernorm.weight");
            lw.d_post_attn_ln   = (const float*)req_ptr(pfx + "post_attention_layernorm.weight");
            lw.d_q_norm         = (const float*)req_ptr(pfx + "self_attn.q_norm.weight");
            lw.d_k_norm         = (const float*)req_ptr(pfx + "self_attn.k_norm.weight");
            lw.d_attn_conv_base = (const float*)req_ptr(pfx + "attention_conv.base_kernel");
            lw.d_mlp_conv_base  = (const float*)req_ptr(pfx + "mlp_conv.base_kernel");
            lw.d_k_cache        = d_kv_pool + (size_t)(l * 2 + 0) * per_cache_elems;
            lw.d_v_cache        = d_kv_pool + (size_t)(l * 2 + 1) * per_cache_elems;

            if (!lw.d_qkv_proj || !lw.d_k_proj || !lw.d_v_proj || !lw.d_o_proj ||
                !lw.d_gate_up_proj || !d_up || !lw.d_down_proj ||
                !lw.d_attn_conv_proj || !lw.d_mlp_conv_proj ||
                !lw.d_input_ln || !lw.d_post_attn_ln || !lw.d_q_norm || !lw.d_k_norm ||
                !lw.d_attn_conv_base || !lw.d_mlp_conv_base ||
                (q_off + q_sz != k_off) || (k_off + k_sz != v_off) || (g_off + g_sz != u_off))
            {
                LOG_WARN("[DFlash2] Layer %d layout validation failed in %s", l, pack_path.c_str());
                unload();
                return false;
            }
        }

        if (const char* env_dc = std::getenv("MOECHER_DRAFT_CONF"); env_dc && env_dc[0] != '\0') {
            draft_conf = std::clamp((float)std::atof(env_dc), 0.0f, 0.99f);
        }
        if (const char* env_mg = std::getenv("MOECHER_DFLASH2_GAMMA"); env_mg && env_mg[0] != '\0') {
            max_drafts = std::clamp(std::atoi(env_mg), 1, QWEN4_DFLASH2_GAMMA);
        }
        loaded = true;
        LOG_INFO("[DFlash2] Loaded Parallel Block-Diffusion Speculative Drafter (%s, %.1f MiB weights + %.1f MiB KV ring, block=%d, gamma=%d, conf=%.2f, top_k=%d, taps=5,15,25,35,45)!",
                 std::filesystem::path(pack_path).filename().string().c_str(),
                 (double)weights_blob_bytes / (1024.0 * 1024.0),
                 (double)kv_pool_bytes / (1024.0 * 1024.0),
                 QWEN4_DFLASH2_BLOCK,
                 max_drafts,
                 draft_conf,
                 QWEN4_DFLASH2_TOPK);
        return true;
    }

    void reset_kv(cudaStream_t stream = 0) {
        if (!loaded || !d_kv_pool) return;
        cudaMemsetAsync(d_kv_pool, 0, kv_pool_bytes, stream);
    }

    void snapshot_kv(std::vector<uint16_t>& host_kv, size_t n_tokens, cudaStream_t stream = 0) const {
        if (!loaded || !d_kv_pool || n_tokens == 0) {
            host_kv.clear();
            return;
        }
        const size_t win_toks  = std::min<size_t>(n_tokens, 2048);
        const size_t start_pos = n_tokens - win_toks;
        const size_t row_elems = 1024;
        host_kv.resize((size_t)QWEN4_DFLASH2_LAYERS * 2 * win_toks * row_elems);
        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                const uint16_t* src_ring = (kv == 0) ? layers[l].d_k_cache : layers[l].d_v_cache;
                uint16_t* dst_base = host_kv.data() + ((size_t)l * 2 + kv) * win_toks * row_elems;
                const size_t s0 = start_pos & (QWEN4_DFLASH2_KV_RING - 1);
                const size_t first_part = std::min<size_t>(win_toks, QWEN4_DFLASH2_KV_RING - s0);
                cudaMemcpyAsync(
                    dst_base, src_ring + s0 * row_elems,
                    first_part * row_elems * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, stream);
                if (first_part < win_toks) {
                    cudaMemcpyAsync(
                        dst_base + first_part * row_elems, src_ring,
                        (win_toks - first_part) * row_elems * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream);
                }
            }
        }
    }

    void restore_kv(const std::vector<uint16_t>& host_kv, size_t n_tokens, cudaStream_t stream = 0) {
        if (!loaded || !d_kv_pool || host_kv.empty() || n_tokens == 0) return;
        const size_t win_toks  = std::min<size_t>(n_tokens, 2048);
        const size_t start_pos = n_tokens - win_toks;
        const size_t row_elems = 1024;
        if (host_kv.size() < (size_t)QWEN4_DFLASH2_LAYERS * 2 * win_toks * row_elems) return;
        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                uint16_t* dst_ring = (kv == 0) ? layers[l].d_k_cache : layers[l].d_v_cache;
                const uint16_t* src_base = host_kv.data() + ((size_t)l * 2 + kv) * win_toks * row_elems;
                const size_t s0 = start_pos & (QWEN4_DFLASH2_KV_RING - 1);
                const size_t first_part = std::min<size_t>(win_toks, QWEN4_DFLASH2_KV_RING - s0);
                cudaMemcpyAsync(
                    dst_ring + s0 * row_elems, src_base,
                    first_part * row_elems * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, stream);
                if (first_part < win_toks) {
                    cudaMemcpyAsync(
                        dst_ring, src_base + first_part * row_elems,
                        (win_toks - first_part) * row_elems * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream);
                }
            }
        }
    }

    void append_context_taps(const uint16_t* d_taps, int pos_start, int n_toks, cudaStream_t stream = 0) {
        if (!loaded || n_toks <= 0 || !d_taps) return;
        qwen4_dflash2_append_kv_cuda(
            d_taps, pos_start, n_toks, d_fc_w, d_hidden_norm_w,
            layers, d_work_f32, d_work_q8, rms_eps, stream);
    }

    // Proposes up to max_drafts (<= 7) draft tokens starting after anchor_token_id (which sits at pos_start).
    // Synchronizes stream and appends confidence-gated drafts to out_cand_tokens, plus out_cand_ids[7*16] & out_q_probs[7*16].
    void propose_block(
        int anchor_token_id,
        int pos_start,
        int32_t embd_type,
        const uint8_t* h_target_token_embd,
        size_t embd_row_bytes,
        int32_t target_out_type,
        const void* d_target_out_w,
        int vocab_size,
        float temperature,
        float top_p,
        float min_p,
        std::mt19937& rng,
        float* d_logits_work,
        std::vector<int>& out_cand_tokens,
        int32_t* out_cand_ids_7x16,
        float* out_q_probs_7x16,
        cudaStream_t stream = 0)
    {
        if (!loaded) return;
        const bool greedy = (temperature <= 0.0f);
        if (!greedy) {
            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
            for (int i = 0; i < QWEN4_DFLASH2_GAMMA; ++i) {
                h_pkt->uniforms[i] = udist(rng);
            }
        }
        h_pkt->out_num_drafts = max_drafts;
        if (embd_row_bytes <= sizeof(h_pkt->anchor_embd_stage)) {
            std::memcpy(
                h_pkt->anchor_embd_stage,
                h_target_token_embd + (size_t)anchor_token_id * embd_row_bytes,
                embd_row_bytes);
            cudaMemcpyAsync(d_anchor_embd_row, h_pkt->anchor_embd_stage, embd_row_bytes, cudaMemcpyHostToDevice, stream);
        } else {
            cudaMemcpyAsync(
                d_anchor_embd_row,
                h_target_token_embd + (size_t)anchor_token_id * embd_row_bytes,
                embd_row_bytes,
                cudaMemcpyHostToDevice,
                stream);
        }

        qwen4_dflash2_propose_block_cuda(
            embd_type,
            d_anchor_embd_row,
            d_mask_embd_row,
            anchor_token_id,
            pos_start,
            layers,
            d_final_norm_w,
            target_out_type,
            d_target_out_w,
            vocab_size,
            d_sel_hidden_proj_w,
            d_sel_pred_codebook_q4,
            d_sel_succ_codebook_q4,
            greedy ? 1.0f : std::max(temperature, 1e-5f),
            top_p,
            min_p,
            draft_conf,
            max_drafts,
            greedy,
            greedy ? nullptr : d_pkt->uniforms,
            d_logits_work,
            d_work_f32,
            d_work_q8,
            d_pkt->out_tokens,
            &d_pkt->out_num_drafts,
            d_pkt->out_cand_ids,
            d_pkt->out_q_probs,
            rms_eps,
            stream);

        cudaStreamSynchronize(stream);
        const int n_drafted = std::clamp((int)h_pkt->out_num_drafts, 0, max_drafts);
        for (int i = 0; i < n_drafted; ++i) {
            out_cand_tokens.push_back(h_pkt->out_tokens[i]);
        }
        if (out_cand_ids_7x16 != nullptr) {
            std::memcpy(out_cand_ids_7x16, h_pkt->out_cand_ids, 7 * 16 * sizeof(int32_t));
        }
        if (out_q_probs_7x16 != nullptr) {
            std::memcpy(out_q_probs_7x16, h_pkt->out_q_probs, 7 * 16 * sizeof(float));
        }
    }
};
