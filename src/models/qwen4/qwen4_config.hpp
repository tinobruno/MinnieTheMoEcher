#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace moecher {
namespace qwen4 {

// ============================================================================
// Parameterized Qwen4 Model Family Configuration
// ============================================================================
// Supports Qwen/Qwen4-35B-A3B and future Qwen4 family variants without
// hardcoded layer/dimension constants.
// ============================================================================

struct Qwen4FamilyConfig {
    int vocab_size       = 248320;
    int hidden_size      = 2048;
    int num_layers       = 40;
    int full_attn_every  = 4;     // (l + 1) % 4 == 0 -> QSA indexed_attention
    float rms_norm_eps   = 1e-6f;

    // 4-stream Gated Residual Hyper-Connections (Qwen4MoeTextGatedResidual)
    int hc_count         = 4;
    int hc_lowrank       = 256;

    // Gated DeltaNet Linear Attention (Qwen4MoeTextGatedDeltaNet)
    int gdn_k_heads      = 16;
    int gdn_v_heads      = 32;
    int gdn_k_head_dim   = 128;
    int gdn_v_head_dim   = 128;
    int gdn_conv_kernel  = 4;
    bool gdn_sigmoid_gate = true; // config.output_gate_type == "sigmoid"

    // Query-Sparse Full Attention (Qwen4MoeTextAttention + QSAIndexer)
    int qsa_q_heads      = 16;
    int qsa_kv_heads     = 2;
    int qsa_head_dim     = 256;
    int rope_dim         = 64;    // head_dim * partial_rotary_factor (256 * 0.25)
    float rope_theta     = 10000000.0f;
    int mrope_section[3] = {11, 11, 10};
    bool mrope_interleaved = true;

    int indexer_q_heads        = 4;
    int indexer_kv_heads       = 1;
    int indexer_head_dim       = 128;
    int indexer_compress_ratio = 4;
    int indexer_budget         = 2048;

    // Sparse MoE + Sigmoid-Gated Shared Expert
    int n_routed_experts  = 256;
    int n_experts_per_tok = 8;
    int moe_inter_size    = 512;
    int shared_inter_size = 512;
    bool norm_topk_prob   = true;

    // Per-Layer N-Gram Embedding (PLE)
    int ple_layer_idx       = 1;    // 0-indexed (config.ple_layer_ids = [2] 1-indexed); -1 if disabled
    int ple_embed_dim       = 2048;
    int ple_conv_kernel     = 4;
    int ple_ngram_size      = 3;
    int ple_heads_per_ngram = 8;    // (ngram_size - 1) * heads_per_ngram = 16 heads

    // Native NextN Multi-Token Prediction (MTP)
    bool has_mtp_layer = true;
    int num_mtp_layers = 1;

    // Special Token IDs (Qwen4 248320 vocab)
    int bos_token_id          = 248044;
    int eos_token_id          = 248044; // <|endoftext|> (used as PLE segment boundary & padding)
    int im_start_token_id     = 248045; // <|im_start|>
    int im_end_token_id       = 248046; // <|im_end|>
    int vision_start_token_id = 248053; // <|vision_start|>
    int vision_end_token_id   = 248054; // <|vision_end|>
    int image_token_id        = 248056; // <|image_pad|>
    int video_token_id        = 248057; // <|video_pad|>
    int tool_call_start_id    = 248058; // <tool_call>
    int tool_call_end_id      = 248059; // </tool_call>
    int think_start_id        = 248068; // <think>
    int think_end_id          = 248069; // </think>

    std::vector<int> layer_is_qsa; // size = num_layers: 1 if QSA full_attention, 0 if GDN linear_attention

    int hc_total_dim() const { return hc_count * hidden_size; }
    int gdn_qk_dim() const   { return gdn_k_heads * gdn_k_head_dim; }
    int gdn_v_dim() const    { return gdn_v_heads * gdn_v_head_dim; }
    int gdn_qkv_dim() const  { return 2 * gdn_qk_dim() + gdn_v_dim(); }
    int qsa_q_dim() const    { return qsa_q_heads * qsa_head_dim; }
    int qsa_kv_dim() const   { return qsa_kv_heads * qsa_head_dim; }
    int ple_n_heads() const  { return (ple_ngram_size - 1) * ple_heads_per_ngram; }
    int ple_head_dim() const { return (ple_n_heads() > 0) ? (ple_embed_dim / ple_n_heads()) : 0; }
    int ple_hist_len() const { return (ple_conv_kernel - 1) * ple_ngram_size; } // (4 - 1) * 3 = 9

    bool is_qsa_layer(int l) const {
        if (l >= 0 && l < (int)layer_is_qsa.size()) return layer_is_qsa[l] != 0;
        return ((l + 1) % full_attn_every) == 0;
    }

    void from_manifest(const nlohmann::json& manifest) {
        const nlohmann::json mc = manifest.contains("model_config") && manifest["model_config"].is_object()
            ? manifest["model_config"]
            : nlohmann::json::object();
        const nlohmann::json qc = manifest.contains("qwen4_config") && manifest["qwen4_config"].is_object()
            ? manifest["qwen4_config"]
            : mc;

        auto rd = [&](auto& dst, const nlohmann::json& j, const char* key) {
            if (j.contains(key) && !j[key].is_null()) j[key].get_to(dst);
        };

        rd(vocab_size, mc, "vocab_size");
        rd(hidden_size, mc, "hidden_size");
        rd(num_layers, mc, "num_hidden_layers");
        rd(rms_norm_eps, mc, "rms_norm_eps");
        rd(hc_count, mc, "hc_mult");
        rd(hc_count, qc, "hc_count");
        rd(hc_lowrank, qc, "hc_lowrank");

        rd(gdn_k_heads, qc, "linear_num_key_heads");
        rd(gdn_v_heads, qc, "linear_num_value_heads");
        rd(gdn_k_head_dim, qc, "linear_key_head_dim");
        rd(gdn_v_head_dim, qc, "linear_value_head_dim");
        rd(gdn_conv_kernel, qc, "linear_conv_kernel_dim");
        if (qc.contains("output_gate_type") && qc["output_gate_type"].is_string()) {
            gdn_sigmoid_gate = (qc["output_gate_type"].get<std::string>() == "sigmoid");
        }

        rd(qsa_q_heads, mc, "num_attention_heads");
        rd(qsa_kv_heads, mc, "num_key_value_heads");
        rd(qsa_head_dim, mc, "head_dim");
        rd(rope_theta, mc, "rope_theta");
        rd(rope_dim, qc, "rope_dim");
        if (qc.contains("partial_rotary_factor") && qc["partial_rotary_factor"].is_number()) {
            rope_dim = (int)(qsa_head_dim * qc["partial_rotary_factor"].get<double>() + 0.5);
        }
        if (qc.contains("mrope_section") && qc["mrope_section"].is_array() && qc["mrope_section"].size() >= 3) {
            for (int i = 0; i < 3; ++i) mrope_section[i] = qc["mrope_section"][i].get<int>();
        }

        rd(indexer_q_heads, qc, "indexer_n_heads");
        rd(indexer_kv_heads, qc, "indexer_kv_heads");
        rd(indexer_head_dim, qc, "indexer_head_dim");
        rd(indexer_compress_ratio, qc, "indexer_compress_ratio");
        rd(indexer_budget, qc, "indexer_budget");

        rd(n_routed_experts, mc, "n_routed_experts");
        rd(n_routed_experts, qc, "num_experts");
        rd(n_experts_per_tok, mc, "num_experts_per_tok");
        rd(moe_inter_size, mc, "moe_intermediate_size");
        rd(shared_inter_size, mc, "moe_shared_expert_intermediate_size");
        rd(shared_inter_size, qc, "shared_expert_intermediate_size");
        rd(norm_topk_prob, qc, "norm_topk_prob");

        ple_embed_dim = hidden_size;
        rd(ple_embed_dim, qc, "ple_embed_dim");
        rd(ple_conv_kernel, qc, "ple_conv_kernel_size");
        rd(ple_ngram_size, qc, "ngram_size");
        rd(ple_heads_per_ngram, qc, "heads_per_ngram");
        rd(ple_layer_idx, qc, "ple_layer_idx");
        if (qc.contains("ple_layer_ids") && qc["ple_layer_ids"].is_array()) {
            if (qc["ple_layer_ids"].empty()) {
                ple_layer_idx = -1;
            } else {
                ple_layer_idx = qc["ple_layer_ids"][0].get<int>() - 1; // 1-indexed -> 0-indexed
            }
        }

        rd(has_mtp_layer, qc, "has_mtp_layer");
        rd(num_mtp_layers, qc, "mtp_num_hidden_layers");
        if (num_mtp_layers <= 0) has_mtp_layer = false;

        rd(bos_token_id, mc, "bos_token_id");
        rd(eos_token_id, mc, "eos_token_id");
        rd(eos_token_id, qc, "ple_eos_token_id");
        rd(image_token_id, qc, "image_token_id");
        rd(vision_start_token_id, qc, "vision_start_token_id");
        rd(vision_end_token_id, qc, "vision_end_token_id");

        layer_is_qsa.assign(num_layers, 0);
        if (qc.contains("layer_types") && qc["layer_types"].is_array() && (int)qc["layer_types"].size() == num_layers) {
            for (int l = 0; l < num_layers; ++l) {
                if (qc["layer_types"][l].is_string()) {
                    const std::string s = qc["layer_types"][l].get<std::string>();
                    layer_is_qsa[l] = (s == "full_attention" || s == "indexed_attention") ? 1 : 0;
                } else if (qc["layer_types"][l].is_number_integer()) {
                    layer_is_qsa[l] = (qc["layer_types"][l].get<int>() == 0) ? 1 : 0;
                }
            }
        } else {
            rd(full_attn_every, qc, "full_attention_interval");
            for (int l = 0; l < num_layers; ++l) {
                layer_is_qsa[l] = (((l + 1) % full_attn_every) == 0) ? 1 : 0;
            }
        }
    }
};

} // namespace qwen4
} // namespace moecher
