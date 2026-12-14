#include "server.hpp"
#include "engine.hpp"
#include "logging.hpp"
#include "agentic.hpp"
#include "agent_platform.hpp"
#include "agent_browser_memory.hpp"
#include "audit_v2.hpp"
#include "web_ui.hpp"
#include "multimodal.hpp"
#include "zdb.hpp"
#include "version.hpp"
#include "platform/platform_io.hpp"
#include "mcp_client.hpp"
#include "tool_exec.hpp"
#if defined(USE_CPU)
#include "cpu/igpu/x86_igpu.hpp"
#endif

#ifndef CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH
#define CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH (64 * 1024 * 1024)
#endif
#ifndef CPPHTTPLIB_PAYLOAD_MAX_LENGTH
#define CPPHTTPLIB_PAYLOAD_MAX_LENGTH (64 * 1024 * 1024)
#endif
#ifndef CPPHTTPLIB_HEADER_MAX_LENGTH
#define CPPHTTPLIB_HEADER_MAX_LENGTH (1024 * 1024)
#endif
#ifndef CPPHTTPLIB_REQUEST_URI_MAX_LENGTH
#define CPPHTTPLIB_REQUEST_URI_MAX_LENGTH (1024 * 1024)
#endif

#include <httplib.h>
#ifdef _WIN32
#include <wininet.h>
#endif

using json = nlohmann::json;
using moecher::zdb::ZeroDecodeCandidate;
using moecher::zdb::ZeroDecodeResult;

namespace moecher::server {

static std::mutex g_engine_mutex;  // serialize inference requests
static std::atomic<bool> g_engine_busy{false}; // active request lock

struct EngineBusyGuard {
    bool locked = false;
    bool interactive = false;
    explicit EngineBusyGuard(bool is_interactive = true) : interactive(is_interactive) {
        bool expected = false;
        locked = g_engine_busy.compare_exchange_strong(expected, true);
        if (locked) {
            moecher::platform::g_engine_any_busy.store(true, std::memory_order_release);
            if (interactive) {
                moecher::platform::g_active_interactive_streams.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    ~EngineBusyGuard() {
        if (locked) {
            if (interactive) {
                moecher::platform::g_active_interactive_streams.fetch_sub(1, std::memory_order_relaxed);
            }
            g_engine_busy.store(false, std::memory_order_release);
            moecher::platform::g_engine_any_busy.store(false, std::memory_order_release);
        }
    }
    bool is_locked() const { return locked; }
};

static int g_request_counter = 0;  // for unique request IDs
static json s_last_conv_messages = json::array();

// ── Persistent Authoritative Server Configuration ───────────────────────────
struct ModeSamplingProfile {
    float temperature = -1.0f;
    float repetition_penalty = 1.00f;
    float top_p = 0.95f;
    int top_k = 0;
    float min_p = 0.00f;
    float presence_penalty = -1.0f;
    std::string reasoning_effort = "high";
    int thinking_budget = 0;
    bool thinking_enabled = true;
    bool anti_loop = false;

    void init_from_recommended(const json& rec, int cli_budget_override = 0, float fallback_temp = 0.6f, float fallback_rep = 1.00f) {
        temperature = rec.value("temperature", fallback_temp);
        repetition_penalty = rec.value("repetition_penalty", fallback_rep);
        top_p = rec.value("top_p", 0.95f);
        top_k = rec.value("top_k", 0);
        min_p = rec.value("min_p", 0.00f);
        presence_penalty = rec.contains("presence_penalty") && rec["presence_penalty"].is_number()
            ? rec["presence_penalty"].get<float>()
            : -1.0f;
        reasoning_effort = rec.value("reasoning_effort", std::string("high"));
        thinking_budget = (cli_budget_override > 0) ? cli_budget_override : rec.value("thinking_budget", 0);
        if (thinking_budget < 0) thinking_budget = 0;
        thinking_enabled = rec.contains("thinking_enabled") && rec["thinking_enabled"].is_boolean()
            ? rec["thinking_enabled"].get<bool>()
            : (reasoning_effort != "none" && reasoning_effort != "off");
        anti_loop = rec.value("anti_loop", false);
    }

    json to_json() const {
        json j = {
            {"temperature", temperature},
            {"repetition_penalty", repetition_penalty},
            {"top_p", top_p},
            {"top_k", top_k},
            {"min_p", min_p},
            {"reasoning_effort", reasoning_effort},
            {"thinking_budget", thinking_budget},
            {"thinking_enabled", thinking_enabled},
            {"anti_loop", anti_loop}
        };
        if (presence_penalty >= 0.0f) {
            j["presence_penalty"] = presence_penalty;
        }
        return j;
    }

    void from_json(const json& j) {
        if (j.contains("temperature") && j["temperature"].is_number()) temperature = j["temperature"].get<float>();
        if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number()) repetition_penalty = j["repetition_penalty"].get<float>();
        if (j.contains("top_p") && j["top_p"].is_number()) top_p = j["top_p"].get<float>();
        if (j.contains("top_k") && j["top_k"].is_number_integer()) top_k = j["top_k"].get<int>();
        if (j.contains("min_p") && j["min_p"].is_number()) min_p = j["min_p"].get<float>();
        if (j.contains("presence_penalty") && j["presence_penalty"].is_number()) presence_penalty = j["presence_penalty"].get<float>();
        if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) reasoning_effort = j["reasoning_effort"].get<std::string>();
        if (j.contains("thinking_budget") && j["thinking_budget"].is_number_integer()) thinking_budget = j["thinking_budget"].get<int>();
        if (j.contains("thinking_enabled") && j["thinking_enabled"].is_boolean()) thinking_enabled = j["thinking_enabled"].get<bool>();
        if (j.contains("anti_loop") && j["anti_loop"].is_boolean()) anti_loop = j["anti_loop"].get<bool>();
    }
};

struct ServerConfigState {
    bool zdb_enabled = false;
    std::vector<std::string> zdb_choices = {"APPROVED", "REJECTED"};
    bool zdb_auto_fallback = true;
    float zdb_min_confidence = 0.70f;
    float zdb_max_top1_gap = 1.50f;

    std::string operational_mode = "chat";
    bool intent_gating = true;

    float temperature = 0.6f;
    float repetition_penalty = 1.00f;
    std::string reasoning_effort = "high";
    int thinking_budget = 0;
    bool thinking_enabled = true;
    bool cpu_experts = true;
    int max_tokens = 0;

    ModeSamplingProfile chat_profile;
    ModeSamplingProfile agentic_profile;

    std::vector<std::string> active_tools = {
        "web_search", "youtube_search", "fetch_url",
        "create_3d_model", "minnie_express", "read_file", "list_directory", "search_files", "write_file", "edit_file", "inspect_live_preview", "execute_command"
    };

    ModeSamplingProfile& active_profile() {
        return (operational_mode == "agentic") ? agentic_profile : chat_profile;
    }

    const ModeSamplingProfile& active_profile() const {
        return (operational_mode == "agentic") ? agentic_profile : chat_profile;
    }

    void apply_active_mode_profile() {
        const auto& prof = active_profile();
        if (prof.temperature >= 0.0f) temperature = prof.temperature;
        if (prof.repetition_penalty > 0.0f) repetition_penalty = prof.repetition_penalty;
        if (!prof.reasoning_effort.empty()) reasoning_effort = prof.reasoning_effort;
        thinking_budget = prof.thinking_budget >= 0 ? prof.thinking_budget : 0;
        thinking_enabled = prof.thinking_enabled;
    }

    json to_json() const {
        return json{
            {"zdb_enabled", zdb_enabled},
            {"zdb_choices", zdb_choices},
            {"zdb_auto_fallback", zdb_auto_fallback},
            {"zdb_min_confidence", zdb_min_confidence},
            {"zdb_max_top1_gap", zdb_max_top1_gap},
            {"operational_mode", operational_mode},
            {"intent_gating", intent_gating},
            {"temperature", temperature},
            {"repetition_penalty", repetition_penalty},
            {"reasoning_effort", reasoning_effort},
            {"thinking_budget", thinking_budget},
            {"thinking_enabled", thinking_enabled},
            {"cpu_experts", cpu_experts},
            {"max_tokens", max_tokens},
            {"chat_profile", chat_profile.to_json()},
            {"agentic_profile", agentic_profile.to_json()},
            {"active_tools", active_tools}
        };
    }

    void from_json(const json& j) {
        if (j.contains("zdb_enabled") && j["zdb_enabled"].is_boolean()) zdb_enabled = j["zdb_enabled"].get<bool>();
        if (j.contains("zdb_choices") && j["zdb_choices"].is_array()) {
            zdb_choices.clear();
            for (const auto& item : j["zdb_choices"]) {
                if (item.is_string() && !item.get<std::string>().empty()) zdb_choices.push_back(item.get<std::string>());
            }
            if (zdb_choices.empty()) zdb_choices = {"APPROVED", "REJECTED"};
        }
        if (j.contains("zdb_auto_fallback") && j["zdb_auto_fallback"].is_boolean()) zdb_auto_fallback = j["zdb_auto_fallback"].get<bool>();
        if (j.contains("zdb_min_confidence") && j["zdb_min_confidence"].is_number()) zdb_min_confidence = j["zdb_min_confidence"].get<float>();
        if (j.contains("zdb_max_top1_gap") && j["zdb_max_top1_gap"].is_number()) zdb_max_top1_gap = j["zdb_max_top1_gap"].get<float>();
        if (j.contains("chat_profile") && j["chat_profile"].is_object()) chat_profile.from_json(j["chat_profile"]);
        if (j.contains("agentic_profile") && j["agentic_profile"].is_object()) agentic_profile.from_json(j["agentic_profile"]);

        const std::string prev_mode = operational_mode;
        if (j.contains("operational_mode") && j["operational_mode"].is_string()) {
            operational_mode = (j["operational_mode"].get<std::string>() == "agentic") ? "agentic" : "chat";
            intent_gating = (operational_mode == "chat");
        } else if (j.contains("mode") && j["mode"].is_string()) {
            operational_mode = (j["mode"].get<std::string>() == "agentic") ? "agentic" : "chat";
            intent_gating = (operational_mode == "chat");
        }
        if (j.contains("intent_gating") && j["intent_gating"].is_boolean()) {
            intent_gating = j["intent_gating"].get<bool>();
            operational_mode = intent_gating ? "chat" : "agentic";
        }
        if (operational_mode != prev_mode) {
            apply_active_mode_profile();
        }

        auto& prof = active_profile();
        if (j.contains("temperature") && j["temperature"].is_number()) {
            temperature = j["temperature"].get<float>();
            prof.temperature = temperature;
        }
        if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number()) {
            repetition_penalty = j["repetition_penalty"].get<float>();
            prof.repetition_penalty = repetition_penalty;
        }
        if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
            reasoning_effort = j["reasoning_effort"].get<std::string>();
            prof.reasoning_effort = reasoning_effort;
        }
        if (j.contains("thinking_budget") && j["thinking_budget"].is_number_integer()) {
            thinking_budget = j["thinking_budget"].get<int>();
            prof.thinking_budget = thinking_budget;
        }
        if (j.contains("thinking_enabled") && j["thinking_enabled"].is_boolean()) {
            thinking_enabled = j["thinking_enabled"].get<bool>();
            prof.thinking_enabled = thinking_enabled;
        }
        if (j.contains("cpu_experts") && j["cpu_experts"].is_boolean()) cpu_experts = j["cpu_experts"].get<bool>();
        if (j.contains("enable_cpu_experts") && j["enable_cpu_experts"].is_boolean()) cpu_experts = j["enable_cpu_experts"].get<bool>();
        if (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) max_tokens = j["max_tokens"].get<int>();
        if (j.contains("active_tools") && j["active_tools"].is_array()) {
            active_tools.clear();
            bool has_read = false, has_list = false, has_search = false;
            for (const auto& item : j["active_tools"]) {
                if (item.is_string()) {
                    std::string tn = item.get<std::string>();
                    active_tools.push_back(tn);
                    if (tn == "read_file") has_read = true;
                    if (tn == "list_directory") has_list = true;
                    if (tn == "search_files") has_search = true;
                }
            }
            if (has_read && !j.contains("native_fs_search_migrated")) {
                if (!has_list) active_tools.push_back("list_directory");
                if (!has_search) active_tools.push_back("search_files");
            }
        }
    }
};

static ServerConfigState g_server_config;
static std::mutex g_server_config_mutex;

static void load_server_config(const std::string& path = "server_config.json") {
    std::lock_guard<std::mutex> lock(g_server_config_mutex);
    try {
        std::ifstream f(path);
        if (f.is_open()) {
            json j = json::parse(f);
            g_server_config.from_json(j);
            if (!g_intent_gating_cli_explicit) {
                g_intent_gating = g_server_config.intent_gating;
            } else {
                g_server_config.intent_gating = g_intent_gating;
                g_server_config.operational_mode = g_intent_gating ? "chat" : "agentic";
            }
            LOG_INFO("[Config] Loaded persistent server configuration from %s (zdb_enabled=%s, mode=%s, temp=%.2f, rep_pen=%.2f)",
                     path.c_str(), g_server_config.zdb_enabled ? "true" : "false",
                     g_server_config.operational_mode.c_str(),
                     g_server_config.temperature, g_server_config.repetition_penalty);
        } else {
            if (g_intent_gating_cli_explicit) {
                g_server_config.intent_gating = g_intent_gating;
                g_server_config.operational_mode = g_intent_gating ? "chat" : "agentic";
            }
        }
    } catch (const std::exception& e) {
        LOG_WARN("[Config] Could not parse %s: %s (using defaults)", path.c_str(), e.what());
    }
}

static void save_server_config(const std::string& path = "server_config.json") {
    std::lock_guard<std::mutex> lock(g_server_config_mutex);
    try {
        std::ofstream f(path);
        if (f.is_open()) {
            f << g_server_config.to_json().dump(2);
        }
    } catch (const std::exception& e) {
        LOG_WARN("[Config] Failed to save %s: %s", path.c_str(), e.what());
    }
}

static inline bool server_allows_host_exec() {
#ifdef ENABLE_UNSAFE_HOST_EXEC
    return g_server_exec;
#else
    return false;
#endif
}

void rebuild_system_prefix(
    MoecherEngine& engine,
    const std::string& base_prompt,
    const json& active_tools,
    const std::string& custom_full_prompt)
{
    std::lock_guard<std::mutex> lock(g_engine_mutex);

    json resolved_tools = (g_enable_tools && !active_tools.empty()) ? resolve_canonical_tools(active_tools) : json::array();

    std::string full_prompt_text;
    if (!custom_full_prompt.empty()) {
        full_prompt_text = custom_full_prompt;
    } else {
        bool is_qwen = (engine.cfg_.architecture == ModelArch::QWEN || engine.cfg_.is_qwen4_exp() || engine.cfg_.architecture == ModelArch::NEMOTRON_35);
        if (g_enable_tools && !resolved_tools.empty()) {
            full_prompt_text = base_prompt + build_dynamic_tools_prompt(resolved_tools, is_qwen, /*emit_schema_block=*/!engine.cfg_.is_qwen4());
        } else {
            full_prompt_text = base_prompt;
        }
    }
    // Normalize outer whitespace so UI textarea round-trips and API requests match token-for-token
    {
        size_t b = 0;
        while (b < full_prompt_text.size() && (full_prompt_text[b] == ' ' || full_prompt_text[b] == '\t' || full_prompt_text[b] == '\n' || full_prompt_text[b] == '\r')) ++b;
        size_t e = full_prompt_text.size();
        while (e > b && (full_prompt_text[e - 1] == ' ' || full_prompt_text[e - 1] == '\t' || full_prompt_text[e - 1] == '\n' || full_prompt_text[e - 1] == '\r')) --e;
        full_prompt_text = full_prompt_text.substr(b, e - b);
    }

    // If no system prompt and no active tools are configured, clear snapshot
    if (full_prompt_text.empty() && resolved_tools.empty()) {
        engine.reset_all_kv_caches();
        engine.system_kv_snapshot_.valid = false;
        engine.system_kv_snapshot_nothink_.valid = false;
        engine.turn_kv_snapshot_.valid = false;
        engine.pre_think_kv_snapshot_.valid = false;
        engine.pre_think_kv_snapshot_.tokens.clear();
        s_last_conv_messages.clear();
        g_base_system_prompt.clear();
        g_current_system_prompt.clear();
        g_current_active_tools.clear();
        LOG_INFO("No system prompt or active tools configured; System KV Cache snapshot cleared.");
        return;
    }

    static std::string s_current_system_effort = "high";
    const bool active_thinking_enabled = g_server_config.thinking_enabled &&
        g_server_config.reasoning_effort != "none" &&
        g_server_config.reasoning_effort != "off" &&
        g_server_config.reasoning_effort != "disabled";
    std::string active_effort = active_thinking_enabled ? g_server_config.reasoning_effort : "off";
    if (active_thinking_enabled && active_effort.empty()) {
        active_effort = "high";
    }

    // Idempotency guard: if the system prompt, effort, and tools have not changed and snapshot is valid, skip redundant rebuild
    if (engine.system_kv_snapshot_.valid &&
        g_base_system_prompt == base_prompt &&
        g_current_system_prompt == full_prompt_text &&
        s_current_system_effort == active_effort &&
        g_current_active_tools == resolved_tools) {
        LOG_INFO("System KV Cache snapshot already up-to-date (%zu tokens, %zu active tools). Skipping redundant rebuild.",
                 engine.system_kv_snapshot_.tokens.size(), resolved_tools.size());
        return;
    }

    // Invalidate conversation-level continuation snapshot so next query doesn't reuse stale prompt
    engine.turn_kv_snapshot_.valid = false;
    engine.pre_think_kv_snapshot_.valid = false;
    engine.pre_think_kv_snapshot_.tokens.clear();
    s_last_conv_messages.clear();

    g_base_system_prompt = base_prompt;
    g_current_system_prompt = full_prompt_text;
    g_current_active_tools = resolved_tools;
    s_current_system_effort = active_effort;

    json default_messages = json::array();
    if (!full_prompt_text.empty()) {
        default_messages.push_back({{"role", "system"}, {"content", full_prompt_text}});
    }
    default_messages.push_back({{"role", "user"}, {"content", ""}});

    std::vector<int> prompt = engine.apply_chat_template(default_messages, active_thinking_enabled, active_thinking_enabled ? active_effort : "none", resolved_tools);

    bool is_chatml = (engine.cfg_.architecture == ModelArch::QWEN || engine.cfg_.architecture == ModelArch::QWEN2 || engine.cfg_.is_qwen4_exp() || engine.cfg_.is_qwen4() || engine.cfg_.architecture == ModelArch::NEMOTRON_35);
    int user_start = is_chatml
                         ? engine.tokenizer_.get_token_id("<|im_start|>")
                         : engine.tokenizer_.get_token_id("<｜User｜>");
    if (user_start < 0) {
        user_start = is_chatml ? 151644 : 128803;
    }
    const std::vector<int> chatml_user_hdr = is_chatml ? engine.tokenizer_.encode_ordinary("user\n") : std::vector<int>{};
    auto is_user_turn_boundary = [&](const std::vector<int>& seq, size_t idx) -> bool {
        if (seq[idx] != user_start) return false;
        if (!chatml_user_hdr.empty()) {
            if (idx + 1 + chatml_user_hdr.size() > seq.size()) return false;
            return std::equal(chatml_user_hdr.begin(), chatml_user_hdr.end(), seq.begin() + idx + 1);
        }
        return true;
    };
    size_t sys_len = prompt.size();
    for (size_t i = 1; i < prompt.size(); i++) {
        if (is_user_turn_boundary(prompt, i)) {
            sys_len = i;
            break;
        }
    }
    if (sys_len > 0) {
        std::vector<int> sys_tokens(prompt.begin(), prompt.begin() + sys_len);
        LOG_INFO("Rebuilding System KV Cache snapshot (%zu tokens, %zu active tools)...",
                 sys_tokens.size(), resolved_tools.size());
        engine.reset_all_kv_caches();
        engine.prefill_prefix(sys_tokens);
        // Note: prefill_prefix() already calls snapshot_system_kv() internally
        LOG_INFO("System KV Cache snapshot pinned successfully (%zu tokens).", sys_tokens.size());

        // Also build & pin the Non-Thinking System KV Cache snapshot (for intent-gated short prompts)
        // On pure CPU in Agentic mode with thinking active, skip the secondary ~2K-token pre-warm to halve launch time.
#if defined(USE_CPU)
        const bool build_secondary_nothink = active_thinking_enabled && g_intent_gating;
#else
        const bool build_secondary_nothink = active_thinking_enabled;
#endif
        if (build_secondary_nothink) {
            std::vector<int> prompt_nt = engine.apply_chat_template(default_messages, false, "none", resolved_tools);
            size_t sys_nt_len = prompt_nt.size();
            for (size_t i = 1; i < prompt_nt.size(); i++) {
                if (is_user_turn_boundary(prompt_nt, i)) {
                    sys_nt_len = i;
                    break;
                }
            }
            if (sys_nt_len > 0 && (sys_nt_len != sys_len || !std::equal(prompt_nt.begin(), prompt_nt.begin() + sys_nt_len, prompt.begin()))) {
                std::vector<int> sys_tokens_nt(prompt_nt.begin(), prompt_nt.begin() + sys_nt_len);
                LOG_INFO("Rebuilding Non-Thinking System KV Cache snapshot (%zu tokens)...", sys_tokens_nt.size());
                engine.reset_all_kv_caches();
                engine.prefill_prefix(sys_tokens_nt, /*is_nothink=*/true);
                engine.restore_system_kv();
                LOG_INFO("Non-Thinking System KV Cache snapshot pinned successfully (%zu tokens).", sys_tokens_nt.size());
            } else {
                engine.system_kv_snapshot_nothink_.valid = false;
            }
        } else {
            engine.system_kv_snapshot_nothink_.valid = false;
        }
    } else {
        engine.reset_all_kv_caches();
        engine.system_kv_snapshot_.valid = false;
        engine.system_kv_snapshot_nothink_.valid = false;
        engine.pre_think_kv_snapshot_.valid = false;
        engine.pre_think_kv_snapshot_.tokens.clear();
        LOG_INFO("System KV Cache snapshot cleared.");
    }
}

static std::vector<int> build_continuation_prompt(
    const MoecherEngine& engine,
    const std::vector<json>& new_messages,
    bool enable_thinking,
    const std::string& reasoning_effort)
{
    const auto& tok = engine.tokenizer_;
    std::vector<int> result = engine.turn_kv_snapshot_.tokens;

    bool is_chatml = (engine.cfg_.architecture == ModelArch::QWEN || engine.cfg_.architecture == ModelArch::QWEN2 || engine.cfg_.is_qwen4_exp() || engine.cfg_.is_qwen4() || engine.cfg_.architecture == ModelArch::NEMOTRON_35);
    if (is_chatml) {
        int IM_START = tok.get_token_id("<|im_start|>");
        int IM_END = tok.get_token_id("<|im_end|>");
        auto nl = tok.encode("\n");
        result.push_back(IM_END);
        result.insert(result.end(), nl.begin(), nl.end());
        for (const auto& msg : new_messages) {
            std::string role = msg.value("role", "user");
            std::string content = get_message_content_string(msg);
            result.push_back(IM_START);
            if (role == "tool" || role == "function") {
                if (engine.cfg_.is_qwen4()) {
                    auto hdr = tok.encode("tool\n");
                    auto body_enc = tok.encode_ordinary(content);
                    result.insert(result.end(), hdr.begin(), hdr.end());
                    result.insert(result.end(), body_enc.begin(), body_enc.end());
                } else {
                    auto u_enc = tok.encode("user\n<tool_response>\n" + content + "\n</tool_response>");
                    result.insert(result.end(), u_enc.begin(), u_enc.end());
                }
            } else {
                if (engine.cfg_.is_nemotron() && enable_thinking && (reasoning_effort == "efficient" || reasoning_effort == "medium" || reasoning_effort == "low")) {
                    content += "\n\n{reasoning effort: efficient}";
                }
                if (engine.cfg_.is_qwen4()) {
                    auto hdr = tok.encode("user\n");
                    auto body_enc = tok.encode_ordinary(content);
                    result.insert(result.end(), hdr.begin(), hdr.end());
                    result.insert(result.end(), body_enc.begin(), body_enc.end());
                } else {
                    auto u_enc = tok.encode("user\n" + content);
                    result.insert(result.end(), u_enc.begin(), u_enc.end());
                }
            }
            result.push_back(IM_END);
            result.insert(result.end(), nl.begin(), nl.end());
        }
        result.push_back(IM_START);
        auto asst_enc = tok.encode("assistant\n");
        result.insert(result.end(), asst_enc.begin(), asst_enc.end());
        if (engine.cfg_.is_qwen4()) {
            auto th_enc = tok.encode(enable_thinking ? "<think>" : "<think></think>");
            result.insert(result.end(), th_enc.begin(), th_enc.end());
        } else if (engine.cfg_.is_nemotron()) {
            if (enable_thinking) {
                auto th_enc = tok.encode("<think>\n");
                result.insert(result.end(), th_enc.begin(), th_enc.end());
            } else {
                auto th_enc = tok.encode("<think></think>");
                result.insert(result.end(), th_enc.begin(), th_enc.end());
            }
        } else {
            if (enable_thinking) {
                auto th_enc = tok.encode("<think>\n");
                result.insert(result.end(), th_enc.begin(), th_enc.end());
            } else {
                auto th_enc = tok.encode("<think>\n\n</think>\n");
                result.insert(result.end(), th_enc.begin(), th_enc.end());
            }
        }
    } else {
        // DeepSeek V4
        int EOS = tok.get_token_id("<｜end of sentence｜>");
        if (EOS < 0) EOS = tok.get_token_id("<｜end\xe2\x96\x81of\xe2\x96\x81sentence｜>");
        if (EOS < 1) EOS = 1;

        int USER = tok.get_token_id("<｜User｜>");
        if (USER < 0) USER = 128803;

        int ASSISTANT = tok.get_token_id("<｜Assistant｜>");
        if (ASSISTANT < 0) ASSISTANT = 128804;

        int THINK_BEGIN = tok.get_token_id("<think>");
        if (THINK_BEGIN < 0) THINK_BEGIN = 128821;

        int THINK_END = tok.get_token_id("</think>");
        if (THINK_END < 0) THINK_END = 128822;

        result.push_back(EOS);
        for (const auto& msg : new_messages) {
            std::string role = msg.value("role", "user");
            std::string content = get_message_content_string(msg);
            result.push_back(USER);
            if (role == "tool" || role == "function") {
                auto enc = tok.encode("<tool_response>\n" + content + "\n</tool_response>");
                result.insert(result.end(), enc.begin(), enc.end());
            } else {
                auto enc = tok.encode(content);
                result.insert(result.end(), enc.begin(), enc.end());
            }
        }
        result.push_back(ASSISTANT);
        if (enable_thinking) {
            result.push_back(THINK_BEGIN);
        } else {
            result.push_back(THINK_END);
        }
    }
    return result;
}

static bool messages_match_for_kv_continuation(const json& cur_msg, const json& last_msg) {
    std::string cur_role = cur_msg.value("role", "");
    std::string last_role = last_msg.value("role", "");
    if (cur_role != last_role) return false;

    std::string cur_content = get_message_content_string(cur_msg);
    std::string last_content = get_message_content_string(last_msg);

    if (cur_role == "system" || cur_role == "user") {
        return (cur_content == last_content) && (message_has_image(cur_msg) == message_has_image(last_msg));
    }
    if (cur_role == "assistant") {
        const bool cur_has_tc = cur_msg.contains("tool_calls") && cur_msg["tool_calls"].is_array() && !cur_msg["tool_calls"].empty();
        const bool last_has_tc = last_msg.contains("tool_calls") && last_msg["tool_calls"].is_array() && !last_msg["tool_calls"].empty();
        if (cur_has_tc && last_has_tc) {
            const auto& ct = cur_msg["tool_calls"];
            const auto& lt = last_msg["tool_calls"];
            if (ct.size() != lt.size()) return false;
            for (size_t k = 0; k < ct.size(); ++k) {
                std::string cid = ct[k].value("id", "");
                std::string lid = lt[k].value("id", "");
                if (!cid.empty() && !lid.empty() && cid != lid) return false;
            }
        }
        if (cur_content == last_content) return true;
        std::string clean_last;
        std::vector<moecher::tooling::ToolCall> dummy_tcs;
        moecher::tooling::extract_tool_calls(last_content, clean_last, dummy_tcs);
        return (cur_content == clean_last);
    }
    if (cur_role == "tool" || cur_role == "function") {
        if (cur_content == last_content) return true;
        // When server-side prune_messages_to_fit condensed an older historical tool output in s_last_conv_messages,
        // its KV tokens are already baked into turn_kv_snapshot_; match by unique tool_call_id.
        std::string cid = cur_msg.value("tool_call_id", "");
        std::string lid = last_msg.value("tool_call_id", "");
        return (!cid.empty() && cid == lid);
    }
    return cur_content == last_content;
}

static bool check_and_build_continuation(
    const MoecherEngine& engine,
    const json& current_messages,
    const json& last_conv_messages,
    bool enable_thinking,
    const std::string& reasoning_effort,
    std::vector<int>& out_prompt,
    bool had_image_originally = false,
    json* out_aligned_messages = nullptr)
{
    if (had_image_originally && !engine.cfg_.is_qwen4()) {
        return false;
    }
    if (!engine.turn_kv_snapshot_.valid || engine.turn_kv_snapshot_.tokens.empty()) {
        return false;
    }
    if (engine.cfg_.is_nemotron()) {
        // Official Nemotron chat_template.jinja sets truncate_history_thinking = True:
        // prior assistant turns must have their <think>...</think> stripped to <think></think>
        // so old reasoning traces do not pollute the Mamba-2 SSM recurrent state across turns.
        int think_id = engine.tokenizer_.get_token_id("<think>");
        int think_end_id = engine.tokenizer_.get_token_id("</think>");
        const auto& snap_toks = engine.turn_kv_snapshot_.tokens;
        for (size_t i = 0; i + 1 < snap_toks.size(); i++) {
            if (snap_toks[i] == think_id && snap_toks[i + 1] != think_end_id) {
                return false;
            }
        }
    } else if (enable_thinking) {
        // Prevent `turn_kv_snapshot_` from locking in either a 0-token `<think></think>` reflex collapse
        // or verbatim-cloned `<think>` prefixes across active-turn rounds!
        int think_id = engine.tokenizer_.get_token_id("<think>");
        int think_end_id = engine.tokenizer_.get_token_id("</think>");
        int im_start_id = engine.tokenizer_.get_token_id("<|im_start|>");
        int user_role_tok = -1;
        auto u_enc = engine.tokenizer_.encode_ordinary("user\n");
        if (!u_enc.empty()) user_role_tok = u_enc[0];
        const auto& snap_toks = engine.turn_kv_snapshot_.tokens;
        if (think_id >= 0 && think_end_id >= 0 && snap_toks.size() > 4) {
            size_t active_tok_start = 0;
            if (im_start_id >= 0 && user_role_tok >= 0) {
                for (size_t i = 0; i + 1 < snap_toks.size(); ++i) {
                    if (snap_toks[i] == im_start_id && snap_toks[i + 1] == user_role_tok) {
                        active_tok_start = i;
                    }
                }
            }
            std::vector<std::pair<size_t, size_t>> think_spans;
            for (size_t i = active_tok_start; i < snap_toks.size(); ++i) {
                if (snap_toks[i] == think_id) {
                    size_t j = i + 1;
                    while (j < snap_toks.size() && snap_toks[j] != think_end_id) ++j;
                    if (j < snap_toks.size()) {
                        think_spans.push_back({i + 1, j});
                        i = j;
                    }
                }
            }
            if (!think_spans.empty()) {
                // 1) Keep `turn_kv_snapshot_` valid across single fast 0-think tool rounds!
                //    Only invalidate for empty `<think></think>` when 2+ consecutive active-turn rounds emitted
                //    0 thinking tokens AND `current_messages` provides a non-empty `reasoning_content` recovery anchor
                //    on the latest assistant message (avoiding pointless full re-prefills of identical `<think></think>` prompts).
                const auto& last_sp = think_spans.back();
                if (think_spans.size() >= 2 && last_sp.second <= last_sp.first) {
                    const auto& prev_sp = think_spans[think_spans.size() - 2];
                    if (prev_sp.second <= prev_sp.first) {
                        bool latest_asst_has_reasoning = false;
                        for (size_t mi = current_messages.size(); mi > 0; --mi) {
                            const auto& cm = current_messages[mi - 1];
                            if (cm.value("role", "") == "assistant") {
                                latest_asst_has_reasoning = cm.contains("reasoning_content") &&
                                                            cm["reasoning_content"].is_string() &&
                                                            !cm["reasoning_content"].get<std::string>().empty();
                                break;
                            }
                        }
                        if (latest_asst_has_reasoning) {
                            return false;
                        }
                    }
                }
                // 2) If the most recent `<think>` shares an identical 16-token opening prefix with an earlier active-turn `<think>`,
                //    invalidate continuation so Step 0 deduplication breaks the KV self-imitation lock!
                constexpr size_t kClonePrefixToks = 16;
                if (last_sp.second - last_sp.first >= kClonePrefixToks && think_spans.size() >= 2) {
                    for (size_t s = 0; s + 1 < think_spans.size(); ++s) {
                        if (think_spans[s].second - think_spans[s].first < kClonePrefixToks) continue;
                        bool same = true;
                        for (size_t k = 0; k < kClonePrefixToks; ++k) {
                            if (snap_toks[think_spans[s].first + k] != snap_toks[last_sp.first + k]) {
                                same = false;
                                break;
                            }
                        }
                        if (same) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    if (last_conv_messages.empty() || current_messages.size() <= last_conv_messages.size()) {
        return false;
    }

    const size_t prev_len = last_conv_messages.size();
    const size_t cur_len = current_messages.size();
    const size_t sys_prefix = (last_conv_messages[0].value("role", "") == "system") ? 1 : 0;
    if (sys_prefix == 1 && !messages_match_for_kv_continuation(current_messages[0], last_conv_messages[0])) {
        return false;
    }

    // Support both unpruned prefixes and server-pruned prefixes (where prune_messages_to_fit evicted the oldest
    // non-system turns and/or inserted a synthetic `[Earlier inspected files/commands...]` or `[Initial Project Goal...]`
    // summary header right after `[system]` / pinned Turn-1 user prompt in `last_conv_messages`).
    size_t last_start = sys_prefix;
    size_t min_cur_start = sys_prefix;
    if (last_start < prev_len && last_conv_messages[last_start].value("role", "") == "user") {
        std::string lc1 = get_message_content_string(last_conv_messages[last_start]);
        const bool is_init_goal_hdr = (lc1.rfind("[Initial Project Goal", 0) == 0);
        const bool matches_cur_first_user = (min_cur_start < cur_len &&
            messages_match_for_kv_continuation(current_messages[min_cur_start], last_conv_messages[last_start]));
        bool followed_by_synth_hdr = false;
        if (last_start + 1 < prev_len) {
            std::string lc2 = get_message_content_string(last_conv_messages[last_start + 1]);
            followed_by_synth_hdr = (lc2.rfind("[Earlier inspected files/commands", 0) == 0 ||
                                     lc2.rfind("[Session Fact Ledger", 0) == 0);
        }
        if (is_init_goal_hdr || (matches_cur_first_user && followed_by_synth_hdr)) {
            last_start++;
            if (min_cur_start < cur_len && current_messages[min_cur_start].value("role", "") == "user") {
                min_cur_start++;
            }
        }
    }
    while (last_start < prev_len) {
        std::string lc = get_message_content_string(last_conv_messages[last_start]);
        if (lc.rfind("[Session Fact Ledger", 0) == 0) {
            if (min_cur_start < cur_len &&
                get_message_content_string(current_messages[min_cur_start]).rfind("[Session Fact Ledger", 0) == 0) {
                min_cur_start++;
            }
            last_start++;
            continue;
        }
        if (lc.rfind("[Earlier inspected files/commands", 0) == 0 ||
            lc.rfind("[Initial Project Goal", 0) == 0) {
            if (min_cur_start < cur_len && get_message_content_string(current_messages[min_cur_start]) == lc) {
                min_cur_start++;
            }
            last_start++;
            continue;
        }
        break;
    }

    if (last_start >= prev_len) return false;
    const size_t n_retained = prev_len - last_start;
    if (cur_len < min_cur_start + n_retained + 1) return false;

    const size_t max_cur_start = cur_len - n_retained - 1;
    size_t matched_cur_start = (size_t)-1;
    std::vector<json> new_msgs;

    auto collect_valid_new_tail = [&](size_t tail_begin, std::vector<json>& out_tail) -> bool {
        out_tail.clear();
        for (size_t i = tail_begin; i < cur_len; ++i) {
            std::string role = current_messages[i].value("role", "");
            if (role != "user" && role != "tool" && role != "function") {
                return false;
            }
            // If any incoming delta message carries a NEW multimodal image or visual perception block,
            // bypass text-only continuation so the Vision Tower evaluates the new attachment cleanly.
            std::string content = get_message_content_string(current_messages[i]);
            if (content.find("<visual_perception>") != std::string::npos || message_has_image(current_messages[i])) {
                return false;
            }
            out_tail.push_back(current_messages[i]);
        }
        return !out_tail.empty();
    };

    for (size_t cur_start = min_cur_start; cur_start <= max_cur_start; ++cur_start) {
        bool prefix_ok = true;
        for (size_t off = 0; off < n_retained; ++off) {
            if (!messages_match_for_kv_continuation(current_messages[cur_start + off], last_conv_messages[last_start + off])) {
                prefix_ok = false;
                break;
            }
        }
        if (!prefix_ok) continue;

        std::vector<json> cand_new;
        if (collect_valid_new_tail(cur_start + n_retained, cand_new)) {
            matched_cur_start = cur_start;
            new_msgs = std::move(cand_new);
            break;
        }
    }

    // Also support active-turn intermediate round eviction where `last_conv_messages[last_start]` is the pinned
    // active `user` message (e.g. with an attached image) and older intermediate tool rounds right after it were
    // evicted before the retained active-turn tail `last_conv_messages[tail_last .. prev_len - 1]`.
    if (matched_cur_start == (size_t)-1 && last_conv_messages[last_start].value("role", "") == "user") {
        size_t tail_last = last_start + 1;
        while (tail_last < prev_len &&
               get_message_content_string(last_conv_messages[tail_last]).rfind("[Session Fact Ledger", 0) == 0) {
            tail_last++;
        }
        if (tail_last < prev_len) {
            const size_t n_tail = prev_len - tail_last;
            for (size_t cur_u = min_cur_start; cur_u + n_tail + 1 <= cur_len; ++cur_u) {
                if (!messages_match_for_kv_continuation(current_messages[cur_u], last_conv_messages[last_start])) {
                    continue;
                }
                const size_t max_tail_cur = cur_len - n_tail - 1;
                for (size_t cur_t = cur_u + 1; cur_t <= max_tail_cur; ++cur_t) {
                    bool tail_match = true;
                    for (size_t off = 0; off < n_tail; ++off) {
                        if (!messages_match_for_kv_continuation(current_messages[cur_t + off], last_conv_messages[tail_last + off])) {
                            tail_match = false;
                            break;
                        }
                    }
                    if (!tail_match) continue;
                    std::vector<json> cand_new;
                    if (collect_valid_new_tail(cur_t + n_tail, cand_new)) {
                        matched_cur_start = cur_u;
                        new_msgs = std::move(cand_new);
                        break;
                    }
                }
                if (matched_cur_start != (size_t)-1) break;
            }
        }
    }

    if (matched_cur_start == (size_t)-1 || new_msgs.empty()) return false;

    // On Qwen4, a new `user` turn advances `last_query_index` (stripping prior `<think>` blocks per encoding_qwen4.py),
    // so only use raw turn-snapshot continuation when continuing tool responses within the same turn or when thinking is off.
    if (engine.cfg_.is_qwen4() && enable_thinking) {
        for (const auto& nm : new_msgs) {
            if (nm.value("role", "") == "user") return false;
        }
    }

    if (out_aligned_messages) {
        json aligned = last_conv_messages;
        for (const auto& nm : new_msgs) {
            aligned.push_back(nm);
        }
        *out_aligned_messages = std::move(aligned);
    }

    out_prompt = build_continuation_prompt(engine, new_msgs, enable_thinking, reasoning_effort);
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Context Window Pruning: Evict oldest turns when context limit is approached
// ─────────────────────────────────────────────────────────────────────────────
static json prune_messages_to_fit(
    const json& messages,
    const MoecherEngine& engine,
    int max_allowed_tokens,
    bool enable_thinking,
    const std::string& reasoning_effort,
    const json& tools)
{
    json pruned = messages;
    if (pruned.empty()) return pruned;

    auto measure_prompt = [&](const json& arr) -> std::vector<int> {
        return engine.format_chat_prompt(arr, enable_thinking, reasoning_effort, tools, engine.has_vision()).prompt;
    };

    std::vector<int> test_prompt = measure_prompt(pruned);
    if (test_prompt.size() <= (size_t)max_allowed_tokens) {
        return pruned;
    }

    LOG_WARN("[Context] Prompt length (%zu) exceeds context budget (%d). Pruning older turns / truncating bulky tool returns...",
             test_prompt.size(), max_allowed_tokens);

    // Identify pinned header messages that must NEVER be evicted:
    // Pinned: System prompt (if present) AND the initial User instruction.
    const size_t sys_preserve = (pruned.size() > 0 && pruned[0].value("role", "") == "system") ? 1 : 0;
    size_t preserve_count = sys_preserve;
    if (pruned.size() > preserve_count && pruned[preserve_count].value("role", "") == "user") preserve_count++;

    // High-hysteresis target (~52% of max_allowed_tokens on >=24K windows, ~65% on smaller windows) so once pruning triggers,
    // the next 15-20 tool rounds hit instant (<0.2s) `turn_kv_snapshot_` prefix continuation without re-pruning every round!
    const size_t target_tokens = (size_t)std::max(1024, (max_allowed_tokens * (max_allowed_tokens >= 20000 ? 52 : 65)) / 100);

    // Preserve any multimodal `image_url` entries inside array-valued `content` whenever text content is condensed.
    auto set_message_text_preserving_images = [](json& m, const std::string& new_text) {
        if (m.contains("content") && m["content"].is_array()) {
            bool updated_text = false;
            for (auto& part : m["content"]) {
                if (part.is_object() && part.value("type", "") == "text") {
                    if (!updated_text) {
                        part["text"] = new_text;
                        updated_text = true;
                    } else {
                        part["text"] = "";
                    }
                }
            }
            if (!updated_text) {
                m["content"].insert(m["content"].begin(), json{{"type", "text"}, {"text", new_text}});
            }
        } else {
            m["content"] = new_text;
        }
    };

    // Compute the start index of the active conversational turn (latest real user message + any active-turn tool rounds / assistant prefix)
    // so pruning NEVER shreds or evicts the active turn (or its attached multimodal image) while older completed turns or intermediate rounds exist!
    auto is_synthetic_cont_user_msg = [](const std::string& s) -> bool {
        return s.rfind("Continue writing your response directly", 0) == 0 ||
               s.rfind("Please synthesize and provide your comprehensive findings", 0) == 0 ||
               s.rfind("[Citation & Snippet Verification Gate", 0) == 0 ||
               s.rfind("[Mandatory Pre-Report Verification", 0) == 0 ||
               s.rfind("[Context Window Limit Reached", 0) == 0 ||
               s.rfind("[Audit Continuation", 0) == 0 ||
               s.rfind("[System Tool Reminder", 0) == 0 ||
               s.rfind("Please provide the answer directly", 0) == 0 ||
               s.rfind("Please provide the complete answer", 0) == 0 ||
               s.rfind("Please provide your clear, user-facing final answer", 0) == 0;
    };

    auto calc_active_turn_start = [&](const json& arr) -> size_t {
        if (arr.empty()) return 0;
        for (size_t i = arr.size(); i > 0; --i) {
            const auto& m = arr[i - 1];
            if (m.value("role", "") == "user") {
                std::string c = get_message_content_string(m);
                if (!is_synthetic_cont_user_msg(c) &&
                    c.rfind("[Earlier inspected files/commands", 0) != 0 &&
                    c.rfind("[Workspace & Tool Activity", 0) != 0 &&
                    c.rfind("[Session Fact Ledger", 0) != 0 &&
                    c.rfind("[Initial Project Goal", 0) != 0) {
                    return i - 1;
                }
            }
        }
        return std::min(preserve_count, arr.size());
    };

    auto message_full_char_size = [&](const json& m) -> size_t {
        size_t sz = get_message_content_string(m).size() + 48;
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            sz += m["reasoning_content"].get<std::string>().size();
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto& tc : m["tool_calls"]) {
                sz += 64;
                if (tc.contains("function") && tc["function"].is_object() && tc["function"].contains("arguments")) {
                    const auto& a = tc["function"]["arguments"];
                    sz += a.is_string() ? a.get<std::string>().size() : a.dump().size();
                } else if (tc.contains("arguments")) {
                    const auto& a = tc["arguments"];
                    sz += a.is_string() ? a.get<std::string>().size() : a.dump().size();
                }
            }
        }
        return sz;
    };

    // Protect up to the newest 6 tool-call rounds (bounded by ~half of target budget in chars)
    // AND always protect the active user/assistant continuation turn when older turns still precede it!
    auto calc_recent_protect_start = [&](const json& arr) -> size_t {
        size_t active_start = calc_active_turn_start(arr);
        size_t idx = arr.size();
        // If trailing message is a synthesis/continuation user prompt or assistant prefix, step over it
        if (idx > preserve_count && arr[idx - 1].value("role", "") == "user") {
            idx--;
        }
        if (idx > preserve_count && arr[idx - 1].value("role", "") == "assistant" &&
            (!arr[idx - 1].contains("tool_calls") || arr[idx - 1]["tool_calls"].empty())) {
            idx--;
        }
        // Protect up to ~38 KB (~3x target hysteresis budget in chars) across the newest 8 tool rounds so an entire 800-1000 line
        // source/HTML file read across 3-4 chunks stays in working memory simultaneously while preserving ~45% KV-cache headroom
        // after pruning so the next 8-12 tool rounds hit instant (<1s) prefix continuation instead of re-pruning every round!
        const size_t max_protect_chars = std::max<size_t>(24000, target_tokens * 3);
        size_t protected_chars = 0;
        int rounds_protected = 0;
        while (idx > preserve_count && rounds_protected < 8) {
            size_t candidate = idx;
            size_t round_chars = 0;
            while (candidate > preserve_count) {
                std::string r = arr[candidate - 1].value("role", "");
                if (r == "tool" || r == "function") {
                    round_chars += message_full_char_size(arr[candidate - 1]);
                    candidate--;
                } else {
                    break;
                }
            }
            if (candidate == idx) break;
            if (candidate > preserve_count && arr[candidate - 1].value("role", "") == "assistant") {
                round_chars += message_full_char_size(arr[candidate - 1]);
                candidate--;
            }
            if (rounds_protected > 0 && (protected_chars + round_chars) > max_protect_chars) {
                break;
            }
            idx = candidate;
            protected_chars += round_chars;
            rounds_protected++;
        }
        // If there were no tool rounds in the active turn:
        // - During continuation (trailing message is assistant prefix), protect from active_start (latest user + assistant prefix).
        // - On a new follow-up user turn (trailing message is user), ALSO protect the immediately preceding assistant response
        //   (and its user prompt) so multi-turn HTML/code editing NEVER evicts the code Minnie just wrote!
        size_t eff_start = (rounds_protected > 0) ? std::max(active_start, idx) : active_start;
        if (rounds_protected == 0 && !arr.empty() && active_start == arr.size() - 1 && active_start > preserve_count) {
            size_t prev_start = active_start;
            if (arr[prev_start - 1].value("role", "") == "assistant" &&
                (!arr[prev_start - 1].contains("tool_calls") || arr[prev_start - 1]["tool_calls"].empty())) {
                prev_start--;
                if (prev_start > preserve_count && arr[prev_start - 1].value("role", "") == "user") {
                    prev_start--;
                }
            }
            eff_start = prev_start;
        }
        return std::max(preserve_count, eff_start);
    };

    // Step 0: Strip finished `reasoning_content` scratchpads from historical turns and older tool rounds so multi-thousand-token
    // <think> monologues never bloat token counts or force eviction of recent code — while preserving a compact finalized tail
    // (~720 chars) on the newest 3 active-turn assistant rounds so thinking models (e.g. Qwen4) never see consecutive empty
    // `<think></think>` blocks in the active turn and collapse into 0-token reflex mode!
    {
        const size_t active_turn_start_idx = calc_active_turn_start(pruned);
        size_t strip_limit = (pruned.size() > 0) ? (pruned.size() - 1) : 0;
        std::vector<size_t> active_reasoning_idxs;
        std::vector<size_t> active_asst_tool_idxs;
        if (enable_thinking && !engine.cfg_.is_nemotron()) {
            for (size_t i = active_turn_start_idx + 1; i < strip_limit; ++i) {
                if (pruned[i].value("role", "") == "assistant") {
                    if (pruned[i].contains("tool_calls") && pruned[i]["tool_calls"].is_array() && !pruned[i]["tool_calls"].empty()) {
                        active_asst_tool_idxs.push_back(i);
                    }
                    if (pruned[i].contains("reasoning_content") && pruned[i]["reasoning_content"].is_string() &&
                        !pruned[i]["reasoning_content"].get<std::string>().empty()) {
                        active_reasoning_idxs.push_back(i);
                    }
                }
            }
            // If 2+ active-turn assistant tool rounds in a cold/rebuilt prompt have zero reasoning_content,
            // seed a brief neutral reasoning anchor on the latest active assistant round so thinking models
            // (e.g. Qwen4) do not few-shot imitate a wall of `<think></think>` blocks into permanent 0-think mode.
            if (active_reasoning_idxs.empty() && active_asst_tool_idxs.size() >= 2) {
                const size_t anchor_idx = active_asst_tool_idxs.back();
                pruned[anchor_idx]["reasoning_content"] =
                    "Reviewing the latest tool output and proceeding with the next concrete implementation or verification step.";
                active_reasoning_idxs.push_back(anchor_idx);
            }
        }
        // Normalize a <think> block's opening signature so verbatim/near-verbatim cloned <think> blocks across
        // active-turn rounds are detected and purged before they can form a 2-shot/3-shot self-imitation lock!
        auto make_think_dedup_sig = [](const std::string& raw) -> std::string {
            std::string norm;
            norm.reserve(160);
            size_t idx = 0;
            while (idx < raw.size() && (raw[idx] == '.' || std::isspace(static_cast<unsigned char>(raw[idx])))) ++idx;
            bool prev_sp = false;
            for (; idx < raw.size() && norm.size() < 140; ++idx) {
                unsigned char ch = static_cast<unsigned char>(raw[idx]);
                if (std::isspace(ch)) {
                    if (!prev_sp) { norm.push_back(' '); prev_sp = true; }
                } else {
                    norm.push_back(static_cast<char>(std::tolower(ch)));
                    prev_sp = false;
                }
            }
            return norm;
        };

        std::unordered_map<std::string, size_t> active_sig_counts;
        if (enable_thinking && !engine.cfg_.is_nemotron()) {
            for (size_t ai : active_reasoning_idxs) {
                std::string sig = make_think_dedup_sig(pruned[ai]["reasoning_content"].get_ref<const std::string&>());
                if (sig.size() >= 24) {
                    active_sig_counts[sig]++;
                }
            }
        }

        const size_t keep_tail_from = (active_reasoning_idxs.size() > 2)
            ? active_reasoning_idxs[active_reasoning_idxs.size() - 2]
            : (active_turn_start_idx + 1);

        bool stripped_hist_reasoning = false;
        for (size_t i = 0; i < strip_limit; ++i) {
            if (pruned[i].contains("reasoning_content") && pruned[i]["reasoning_content"].is_string() &&
                !pruned[i]["reasoning_content"].get<std::string>().empty()) {
                const std::string& rc_ref = pruned[i]["reasoning_content"].get_ref<const std::string&>();
                const std::string sig = (enable_thinking && i > active_turn_start_idx) ? make_think_dedup_sig(rc_ref) : "";
                const bool is_cloned_think = (sig.size() >= 24 && active_sig_counts[sig] >= 2);
                const bool is_latest_active_think = (!active_reasoning_idxs.empty() && i == active_reasoning_idxs.back());
                if (!is_cloned_think && enable_thinking && !engine.cfg_.is_nemotron() &&
                    i > active_turn_start_idx && i >= keep_tail_from &&
                    pruned[i].value("role", "") == "assistant") {
                    constexpr size_t kMaxRecentThinkTailChars = 560;
                    if (rc_ref.size() > kMaxRecentThinkTailChars + 64) {
                        size_t cut = rc_ref.size() - kMaxRecentThinkTailChars;
                        while (cut < rc_ref.size() && (static_cast<unsigned char>(rc_ref[cut]) & 0xC0) == 0x80) {
                            ++cut; // Advance to valid UTF-8 codepoint start
                        }
                        size_t nl = rc_ref.find('\n', cut);
                        if (nl != std::string::npos && nl + 80 < rc_ref.size()) {
                            cut = nl + 1;
                        }
                        pruned[i]["reasoning_content"] = "... " + rc_ref.substr(cut);
                        stripped_hist_reasoning = true;
                    }
                } else if (is_cloned_think && is_latest_active_think && enable_thinking && !engine.cfg_.is_nemotron()) {
                    // Keep a non-empty, non-cloned summary on the latest active assistant round so thinking models
                    // never see consecutive empty `<think></think>` blocks and collapse into 0-token reflex mode!
                    pruned[i]["reasoning_content"] = "Proceeding with the next verification or edit step based on the latest tool result.";
                    stripped_hist_reasoning = true;
                } else {
                    pruned[i].erase("reasoning_content");
                    stripped_hist_reasoning = true;
                }
            }
        }
        if (stripped_hist_reasoning) {
            test_prompt = measure_prompt(pruned);
            if (test_prompt.size() <= (size_t)max_allowed_tokens) {
                LOG_INFO("[Context] Pruning complete by condensing finished reasoning_content: retained %zu messages, prompt length %zu / %d",
                         pruned.size(), test_prompt.size(), max_allowed_tokens);
                return pruned;
            }
        }
    }

    size_t recent_protect_start = calc_recent_protect_start(pruned);
    std::vector<std::string> evicted_breadcrumbs;
    std::vector<std::string> evicted_finding_notes;

    auto is_protected_summary_msg = [&](const json& m) -> bool {
        std::string r = m.value("role", "");
        if (r != "assistant" && r != "user" && r != "system") return false;
        std::string c = get_message_content_string(m);
        return c.rfind("[Earlier inspected files/commands", 0) == 0 ||
               c.rfind("[Session Fact Ledger", 0) == 0 ||
               c.rfind("[Initial Project Goal", 0) == 0;
    };

    // When all intermediate assistant responses between Turn-1 (`pruned[sys_preserve]`) and a follow-up active user turn
    // (`active_start > sys_preserve`) have been evicted, label and condense the Turn-1 prompt so the model retains
    // overall project context while unambiguously prioritizing the active user turn (`pruned[active_start]`).
    auto condense_orphaned_initial_goal_if_needed = [&]() {
        const size_t active_start = calc_active_turn_start(pruned);
        if (active_start <= sys_preserve || sys_preserve >= pruned.size()) return;
        if (pruned[sys_preserve].value("role", "") != "user") return;
        for (size_t i = sys_preserve + 1; i < active_start && i < pruned.size(); ++i) {
            if (pruned[i].value("role", "") == "assistant" && !is_protected_summary_msg(pruned[i])) {
                return; // Still has its own prior assistant reply
            }
        }
        std::string init_c = get_message_content_string(pruned[sys_preserve]);
        if (init_c.rfind("[Initial Project Goal", 0) == 0 ||
            init_c.find("<security_audit_protocol>") != std::string::npos ||
            init_c.rfind("[Earlier inspected files/commands", 0) == 0 ||
            init_c.rfind("[Session Fact Ledger", 0) == 0) {
            return;
        }
        std::string snippet = init_c.size() > 520 ? (init_c.substr(0, 500) + "...") : init_c;
        set_message_text_preserving_images(
            pruned[sys_preserve],
            "[Initial Project Goal (completed in earlier turn — prioritize the user's latest request below)]: " + snippet);
    };

    // Cap protected summary / Fact Ledger blocks tightly on <=20K context windows (~600 tokens) so they never starve recent read_file tool outputs!
    const size_t max_ledger_chars = (max_allowed_tokens <= 20480) ? 2400 : std::max<size_t>(3500, target_tokens);
    for (size_t i = preserve_count; i < pruned.size(); ++i) {
        if (!is_protected_summary_msg(pruned[i])) continue;
        std::string c = get_message_content_string(pruned[i]);
        if (c.size() > max_ledger_chars) {
            size_t first_nl = c.find('\n');
            if (first_nl != std::string::npos && first_nl + 100 < c.size()) {
                std::string hdr = c.substr(0, first_nl + 1);
                size_t tail_budget = max_ledger_chars - hdr.size() - 80;
                size_t tail_pos = (c.size() > tail_budget) ? (c.size() - tail_budget) : (first_nl + 1);
                size_t next_nl = c.find('\n', tail_pos);
                if (next_nl != std::string::npos && next_nl + 1 < c.size()) {
                    tail_pos = next_nl + 1;
                }
                pruned[i]["content"] = hdr + "• [... earlier ledger entries compacted ...]\n" + c.substr(tail_pos);
            }
        }
    }

    auto record_assistant_note_if_any = [&](const json& m) {
        if (m.value("role", "") != "assistant" || is_protected_summary_msg(m)) return;
        std::string c = get_message_content_string(m);
        if (c.size() < 60 && m.contains("reasoning_note") && m["reasoning_note"].is_string()) {
            c = m["reasoning_note"].get<std::string>();
        }
        if (c.size() < 40) return;
        std::string single_line;
        single_line.reserve(std::min<size_t>(c.size(), 300));
        bool last_sp = false;
        for (char ch : c) {
            if (ch == '\n' || ch == '\r' || ch == '\t' || ch == ' ') {
                if (!single_line.empty() && !last_sp) {
                    single_line.push_back(' ');
                    last_sp = true;
                }
            } else {
                single_line.push_back(ch);
                last_sp = false;
            }
            if (single_line.size() >= 280) break;
        }
        if (c.size() > 280) single_line += "...";
        if (!single_line.empty() && std::find(evicted_finding_notes.begin(), evicted_finding_notes.end(), single_line) == evicted_finding_notes.end()) {
            evicted_finding_notes.push_back(single_line);
        }
    };

    auto record_tool_breadcrumbs = [&](const json& m) {
        std::string r = m.value("role", "");
        if (r == "assistant") {
            record_assistant_note_if_any(m);
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    std::string fn = tc.value("function", json::object()).value("name", tc.value("name", ""));
                    if (fn == "minnie_express" || fn == "set_expression" || fn == "avatar_expression" ||
                        fn == "express_emotion" || fn == "minnie_emotion") {
                        continue;
                    }
                    std::string arg_str;
                    try {
                        json raw_a = tc.contains("function") ? tc["function"].value("arguments", json()) : tc.value("arguments", json());
                        json parsed = raw_a.is_string() ? json::parse(raw_a.get<std::string>()) : raw_a;
                        if (parsed.is_object()) {
                            if (parsed.contains("path") && parsed["path"].is_string()) arg_str = parsed["path"].get<std::string>();
                            else if (parsed.contains("command") && parsed["command"].is_string()) arg_str = parsed["command"].get<std::string>().substr(0, 80);
                            else if (parsed.contains("url") && parsed["url"].is_string()) arg_str = parsed["url"].get<std::string>();
                            else if (parsed.contains("query") && parsed["query"].is_string()) arg_str = parsed["query"].get<std::string>();
                        }
                    } catch (...) {}
                    std::string item = arg_str.empty() ? fn : (fn + "(" + arg_str + ")");
                    if (!item.empty() && std::find(evicted_breadcrumbs.begin(), evicted_breadcrumbs.end(), item) == evicted_breadcrumbs.end()) {
                        evicted_breadcrumbs.push_back(item);
                    }
                }
            }
        } else if (r == "tool" || r == "function") {
            std::string c = get_message_content_string(m);
            size_t fpos = c.find("File: ");
            if (fpos != std::string::npos && fpos < 220) {
                size_t nl = c.find('\n', fpos);
                std::string fline = (nl != std::string::npos) ? c.substr(fpos, nl - fpos) : c.substr(fpos, 160);
                if (!fline.empty() && fline.back() == '\r') fline.pop_back();
                // Extract up to 5 declaration line numbers/signatures so evicted files retain an exact symbol map
                if (nl != std::string::npos) {
                    std::vector<std::string> sigs;
                    size_t lstart = nl + 1;
                    while (lstart < c.size() && sigs.size() < 5) {
                        size_t lend = c.find('\n', lstart);
                        std::string sl = (lend != std::string::npos) ? c.substr(lstart, lend - lstart) : c.substr(lstart);
                        lstart = (lend != std::string::npos) ? (lend + 1) : c.size();
                        size_t colon = sl.find(": ");
                        if (colon != std::string::npos && colon <= 6) {
                            std::string lno = sl.substr(0, colon);
                            bool all_dig = !lno.empty();
                            for (char d : lno) if (d < '0' || d > '9') { all_dig = false; break; }
                            if (all_dig) {
                                size_t b = colon + 2;
                                while (b < sl.size() && (sl[b] == ' ' || sl[b] == '\t')) b++;
                                std::string body = sl.substr(b);
                                if ((body.rfind("public ", 0) == 0 || body.rfind("private ", 0) == 0 ||
                                     body.rfind("protected ", 0) == 0 || body.rfind("static ", 0) == 0 ||
                                     body.rfind("class ", 0) == 0 || body.rfind("def ", 0) == 0 ||
                                     body.rfind("func ", 0) == 0 || body.rfind("async function ", 0) == 0 ||
                                     body.rfind("function ", 0) == 0) &&
                                    (body.find('(') != std::string::npos || body.find("class ") != std::string::npos))
                                {
                                    size_t cut = body.find('{');
                                    if (cut != std::string::npos) body = body.substr(0, cut);
                                    while (!body.empty() && (body.back() == ' ' || body.back() == '\r')) body.pop_back();
                                    if (body.size() > 52) body = body.substr(0, 52) + "..";
                                    sigs.push_back("L" + lno + ":" + body);
                                }
                            }
                        }
                    }
                    if (!sigs.empty()) {
                        fline += " [";
                        for (size_t si = 0; si < sigs.size(); ++si) {
                            if (si > 0) fline += "; ";
                            fline += sigs[si];
                        }
                        fline += "]";
                    }
                }
                if (!fline.empty() && std::find(evicted_breadcrumbs.begin(), evicted_breadcrumbs.end(), fline) == evicted_breadcrumbs.end()) {
                    evicted_breadcrumbs.push_back(fline);
                }
            }
        }
    };

    size_t last_injected_bc_sz = 0;
    size_t last_injected_notes_sz = 0;
    auto inject_breadcrumbs_if_any = [&]() {
        if (evicted_breadcrumbs.size() == last_injected_bc_sz && evicted_finding_notes.size() == last_injected_notes_sz) return;
        last_injected_bc_sz = evicted_breadcrumbs.size();
        last_injected_notes_sz = evicted_finding_notes.size();

        std::string bc = "[Earlier inspected files/commands in this session:\n";
        size_t max_bc = 35;
        size_t start_i = evicted_breadcrumbs.size() > max_bc ? (evicted_breadcrumbs.size() - max_bc) : 0;
        for (size_t i = start_i; i < evicted_breadcrumbs.size(); ++i) {
            bc += "- " + evicted_breadcrumbs[i] + "\n";
        }
        if (!evicted_finding_notes.empty()) {
            bc += "\nAccumulated analysis notes from earlier rounds:\n";
            size_t max_notes = 24;
            size_t start_n = evicted_finding_notes.size() > max_notes ? (evicted_finding_notes.size() - max_notes) : 0;
            for (size_t i = start_n; i < evicted_finding_notes.size(); ++i) {
                bc += "* " + evicted_finding_notes[i] + "\n";
            }
        }
        bc += "\n(Internal context summary only — answer the user's message naturally without repeating or echoing this block.)]";
        size_t ins_pos = std::min(preserve_count, pruned.size());
        if (ins_pos < pruned.size() && get_message_content_string(pruned[ins_pos]).rfind("[Session Fact Ledger", 0) == 0) {
            ins_pos++;
        }
        if (ins_pos < pruned.size() && get_message_content_string(pruned[ins_pos]).rfind("[Earlier inspected files/commands", 0) == 0) {
            pruned[ins_pos]["role"] = "user";
            pruned[ins_pos]["content"] = bc;
        } else {
            pruned.insert(pruned.begin() + (ptrdiff_t)ins_pos, json{{"role", "user"}, {"content", bc}});
        }
    };

    // Fast O(1) character-budget pre-eviction pass to avoid O(N^2) BPE re-tokenization on 50K-100K token histories
    auto compute_total_chars = [&](const json& arr) -> size_t {
        size_t sum = 0;
        for (const auto& m : arr) {
            sum += message_full_char_size(m);
        }
        return sum;
    };
    const size_t fast_char_ceiling = target_tokens * 4;
    size_t cur_chars = compute_total_chars(pruned);
    if (cur_chars > fast_char_ceiling) {
        while (cur_chars > fast_char_ceiling && recent_protect_start > preserve_count) {
            const size_t active_start = calc_active_turn_start(pruned);
            size_t evict_idx = std::string::npos;
            for (size_t i = preserve_count; i < recent_protect_start; i++) {
                if (i == active_start || is_protected_summary_msg(pruned[i])) continue;
                std::string r = pruned[i].value("role", "");
                if (r == "tool" || r == "function" || (r == "assistant" && pruned[i].contains("tool_calls"))) {
                    evict_idx = i;
                    break;
                }
            }
            if (evict_idx == std::string::npos) break;
            record_tool_breadcrumbs(pruned[evict_idx]);
            size_t removed_sz = message_full_char_size(pruned[evict_idx]);
            cur_chars = (cur_chars > removed_sz) ? (cur_chars - removed_sz) : 0;
            pruned.erase(evict_idx);
            recent_protect_start = calc_recent_protect_start(pruned);
        }
        inject_breadcrumbs_if_any();
        condense_orphaned_initial_goal_if_needed();
        recent_protect_start = calc_recent_protect_start(pruned);
        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= target_tokens) {
            LOG_INFO("[Context] Fast pre-pruning complete: retained %zu messages, prompt length %zu / %d (target %zu)",
                     pruned.size(), test_prompt.size(), max_allowed_tokens, target_tokens);
            return pruned;
        }
    }

    // Step 1a: Compact oversized OLDER tool/function messages first (prior turns < active_start before older active-turn rounds)
    // without touching conversational user/assistant messages so prior turn summaries/reports stay intact!
    while (test_prompt.size() > target_tokens) {
        const size_t active_start = calc_active_turn_start(pruned);
        size_t largest_idx = 0;
        size_t largest_len = 0;
        const size_t prior_bound = std::min(active_start, recent_protect_start);
        for (size_t i = preserve_count; i < prior_bound; i++) {
            std::string r = pruned[i].value("role", "");
            if (r != "tool" && r != "function") continue;
            std::string content = get_message_content_string(pruned[i]);
            if (content.size() > largest_len) {
                largest_len = content.size();
                largest_idx = i;
            }
        }
        if (largest_len < 400) {
            for (size_t i = std::max(preserve_count, active_start + 1); i < recent_protect_start; i++) {
                std::string r = pruned[i].value("role", "");
                if (r != "tool" && r != "function") continue;
                std::string content = get_message_content_string(pruned[i]);
                if (content.size() > largest_len) {
                    largest_len = content.size();
                    largest_idx = i;
                }
            }
        }
        if (largest_len < 400) break;

        std::string content = get_message_content_string(pruned[largest_idx]);
        size_t keep_len = std::max((size_t)250, content.size() / 2);
        std::string notice = "\n[... Prior tool output compacted ...]\n";
        if (keep_len > notice.size()) {
            pruned[largest_idx]["content"] = content.substr(0, keep_len - notice.size()) + notice;
        } else {
            pruned[largest_idx]["content"] = notice;
        }
        test_prompt = measure_prompt(pruned);
    }

    if (test_prompt.size() <= target_tokens) {
        LOG_INFO("[Context] Pruning complete via prior tool compaction: retained %zu messages, prompt length %zu / %d",
                 pruned.size(), test_prompt.size(), max_allowed_tokens);
        return pruned;
    }

    // Step 1b: Evict oldest intermediate tool/tool-call messages BEFORE evicting substantive user/assistant turns
    while (test_prompt.size() > target_tokens && recent_protect_start > preserve_count) {
        const size_t active_start = calc_active_turn_start(pruned);
        size_t evict_idx = std::string::npos;
        for (size_t i = preserve_count; i < recent_protect_start; i++) {
            if (i == active_start || is_protected_summary_msg(pruned[i])) continue;
            std::string r = pruned[i].value("role", "");
            if (r == "tool" || r == "function" || (r == "assistant" && pruned[i].contains("tool_calls"))) {
                evict_idx = i;
                break;
            }
        }
        if (evict_idx == std::string::npos) break;
        record_tool_breadcrumbs(pruned[evict_idx]);
        pruned.erase(evict_idx);
        recent_protect_start = calc_recent_protect_start(pruned);
        test_prompt = measure_prompt(pruned);
    }
    if (!evicted_breadcrumbs.empty() || !evicted_finding_notes.empty()) {
        inject_breadcrumbs_if_any();
        condense_orphaned_initial_goal_if_needed();
        recent_protect_start = calc_recent_protect_start(pruned);
        test_prompt = measure_prompt(pruned);
    }

    if (test_prompt.size() <= target_tokens) {
        LOG_INFO("[Context] Pruning complete via intermediate tool eviction: retained %zu messages, prompt length %zu / %d (target %zu)",
                 pruned.size(), test_prompt.size(), max_allowed_tokens, target_tokens);
        return pruned;
    }

    // Step 1c: Condense lengthy PRIOR assistant messages while preserving opening/closing sections
    // (NEVER condense an active continuation assistant message at >= active_turn_start!)
    while (test_prompt.size() > target_tokens) {
        const size_t active_start = calc_active_turn_start(pruned);
        size_t largest_idx = 0;
        size_t largest_len = 0;
        for (size_t i = preserve_count; i < active_start && i < pruned.size(); i++) {
            if (pruned[i].value("role", "") != "assistant" || is_protected_summary_msg(pruned[i])) continue;
            std::string content = get_message_content_string(pruned[i]);
            if (content.size() > largest_len) {
                largest_len = content.size();
                largest_idx = i;
            }
        }
        if (largest_len < 1200) break;

        std::string content = get_message_content_string(pruned[largest_idx]);
        size_t keep_len = content.size() / 2;
        std::string notice = "\n[... Condensed ...]\n";
        if (keep_len > notice.size() + 200) {
            size_t half = (keep_len - notice.size()) / 2;
            pruned[largest_idx]["content"] = content.substr(0, half) + notice + content.substr(content.size() - half);
        } else {
            pruned[largest_idx]["content"] = content.substr(0, keep_len);
        }
        test_prompt = measure_prompt(pruned);
    }

    if (test_prompt.size() <= target_tokens) {
        LOG_INFO("[Context] Pruning complete via head/tail assistant condensation: retained %zu messages, prompt length %zu / %d (target %zu)",
                 pruned.size(), test_prompt.size(), max_allowed_tokens, target_tokens);
        return pruned;
    }

    // Step 1d: Evict oldest intermediate turns if still over budget (NEVER evict the active user turn + its multimodal attachments,
    // <security_audit_protocol>, or the protected summary block; harvest assistant notes first!)
    while (recent_protect_start > preserve_count && pruned.size() > preserve_count + 2) {
        const size_t active_start = calc_active_turn_start(pruned);
        size_t evict_pos = std::string::npos;
        for (size_t i = preserve_count; i < recent_protect_start; ++i) {
            if (i == active_start || is_protected_summary_msg(pruned[i])) continue;
            if (pruned[i].value("role", "") == "user" &&
                get_message_content_string(pruned[i]).find("<security_audit_protocol>") != std::string::npos) {
                continue;
            }
            evict_pos = i;
            break;
        }
        if (evict_pos == std::string::npos) break;
        record_tool_breadcrumbs(pruned[evict_pos]);
        pruned.erase(evict_pos);
        condense_orphaned_initial_goal_if_needed();
        recent_protect_start = calc_recent_protect_start(pruned);
        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= target_tokens) {
            inject_breadcrumbs_if_any();
            condense_orphaned_initial_goal_if_needed();
            test_prompt = measure_prompt(pruned);
            if (test_prompt.size() <= target_tokens) {
                LOG_INFO("[Context] Pruning complete via old-turn eviction (notes preserved): retained %zu messages, prompt length %zu / %d (target %zu)",
                         pruned.size(), test_prompt.size(), max_allowed_tokens, target_tokens);
                return pruned;
            }
        }
    }
    if (!evicted_breadcrumbs.empty() || !evicted_finding_notes.empty()) {
        inject_breadcrumbs_if_any();
    }
    condense_orphaned_initial_goal_if_needed();
    test_prompt = measure_prompt(pruned);
    if (test_prompt.size() <= (size_t)max_allowed_tokens) {
        LOG_INFO("[Context] Pruning complete via old-turn eviction (notes preserved): retained %zu messages, prompt length %zu / %d",
                 pruned.size(), test_prompt.size(), max_allowed_tokens);
        return pruned;
    }

    // Compute the exact start of the newest single tool round (or latest assistant code + follow-up user turn)
    // so we NEVER evict the code the user is asking to modify while older turns still exist!
    auto calc_newest_single_round_start = [&](const json& arr) -> size_t {
        size_t active_start = calc_active_turn_start(arr);
        size_t idx = arr.size();
        if (idx > preserve_count && arr[idx - 1].value("role", "") == "user") idx--;
        bool had_tools = false;
        while (idx > preserve_count) {
            std::string r = arr[idx - 1].value("role", "");
            if (r == "tool" || r == "function") { idx--; had_tools = true; }
            else break;
        }
        if (had_tools) {
            if (idx > preserve_count && arr[idx - 1].value("role", "") == "assistant") idx--;
            return std::max(preserve_count, idx);
        }
        if (!arr.empty() && active_start == arr.size() - 1 && active_start > preserve_count) {
            size_t prev_start = active_start;
            if (arr[prev_start - 1].value("role", "") == "assistant" &&
                (!arr[prev_start - 1].contains("tool_calls") || arr[prev_start - 1]["tool_calls"].empty())) {
                prev_start--;
                if (prev_start > preserve_count && arr[prev_start - 1].value("role", "") == "user") {
                    prev_start--;
                }
                return std::max(preserve_count, prev_start);
            }
        }
        return std::max(preserve_count, active_start);
    };

    // Step 1e-A: Evict older recent rounds (between preserve_count and newest_round_start, NEVER evicting active_start) BEFORE ever truncating the brand-new tool output!
    while (test_prompt.size() > (size_t)max_allowed_tokens) {
        const size_t active_start = calc_active_turn_start(pruned);
        size_t newest_start = calc_newest_single_round_start(pruned);
        size_t evict_pos = std::string::npos;
        for (size_t i = preserve_count; i < newest_start; ++i) {
            if (i == active_start || is_protected_summary_msg(pruned[i])) continue;
            if (pruned[i].value("role", "") == "user" &&
                get_message_content_string(pruned[i]).find("<security_audit_protocol>") != std::string::npos) {
                continue;
            }
            evict_pos = i;
            break;
        }
        if (evict_pos == std::string::npos) break;
        record_tool_breadcrumbs(pruned[evict_pos]);
        pruned.erase(evict_pos);
        inject_breadcrumbs_if_any();
        condense_orphaned_initial_goal_if_needed();
        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= (size_t)max_allowed_tokens) {
            LOG_INFO("[Context] Pruning complete by preserving newest round verbatim: retained %zu messages, prompt length %zu / %d",
                     pruned.size(), test_prompt.size(), max_allowed_tokens);
            return pruned;
        }
    }

    // Step 1e-B: Only if the newest round's TOOL outputs ALONE exceed context budget, truncate tool outputs on a clean line boundary!
    // (Strictly restricted to role == "tool"/"function" so an active assistant HTML/code prefix is NEVER tail-truncated here!)
    while (test_prompt.size() > (size_t)max_allowed_tokens) {
        size_t largest_idx = 0;
        size_t largest_len = 0;
        for (size_t i = preserve_count; i < pruned.size(); i++) {
            std::string r = pruned[i].value("role", "");
            if (r != "tool" && r != "function") continue;
            std::string content = get_message_content_string(pruned[i]);
            if (content.size() > largest_len) {
                largest_len = content.size();
                largest_idx = i;
            }
        }
        if (largest_len < 1000) break;

        std::string content = get_message_content_string(pruned[largest_idx]);
        size_t keep_len = (content.size() * 2) / 3;
        size_t nl_cut = content.rfind('\n', keep_len);
        if (nl_cut != std::string::npos && nl_cut > 200) {
            keep_len = nl_cut;
        }
        std::string kept = content.substr(0, keep_len);
        int last_line_num = -1;
        size_t prev_nl = kept.rfind('\n');
        size_t lstart = (prev_nl != std::string::npos) ? (prev_nl + 1) : 0;
        size_t colon = kept.find(": ", lstart);
        if (colon != std::string::npos && colon - lstart <= 6) {
            std::string num_s = kept.substr(lstart, colon - lstart);
            bool digits = !num_s.empty();
            for (char ch : num_s) if (ch < '0' || ch > '9') { digits = false; break; }
            if (digits) {
                try { last_line_num = std::stoi(num_s); } catch (...) {}
            }
        }
        if (last_line_num > 0) {
            size_t sh_pos = kept.find("(Showing lines ");
            size_t of_pos = (sh_pos != std::string::npos && sh_pos < 260) ? kept.find(" of ", sh_pos) : std::string::npos;
            size_t dash_pos = (sh_pos != std::string::npos && of_pos != std::string::npos) ? kept.find('-', sh_pos + 15) : std::string::npos;
            if (dash_pos != std::string::npos && dash_pos < of_pos) {
                kept = kept.substr(0, dash_pos + 1) + std::to_string(last_line_num) + kept.substr(of_pos);
            }
            pruned[largest_idx]["content"] = kept + "\n... [Content truncated to fit context window. Call read_file with start_line=" + std::to_string(last_line_num + 1) + " to view remaining lines]\n";
        } else {
            pruned[largest_idx]["content"] = kept + "\n[... Tool content truncated to fit context window ...]\n";
        }
        test_prompt = measure_prompt(pruned);
    }

    if (test_prompt.size() <= (size_t)max_allowed_tokens) {
        LOG_INFO("[Context] Pruning complete via tool output truncation: retained %zu messages, prompt length %zu / %d",
                 pruned.size(), test_prompt.size(), max_allowed_tokens);
        return pruned;
    }

    // Step 2a: Strip older remaining `reasoning_content` scratchpads BEFORE evicting the latest assistant code or initial goal,
    // while keeping a compact <=260-char tail on the single latest active-turn assistant round for thinking models so pruning
    // never turns every active-turn round into `<think></think>`.
    if (test_prompt.size() > (size_t)max_allowed_tokens) {
        const size_t active_start_2a = calc_active_turn_start(pruned);
        size_t latest_active_rc_idx = std::string::npos;
        if (enable_thinking && !engine.cfg_.is_nemotron()) {
            for (size_t i = active_start_2a + 1; i < pruned.size(); ++i) {
                if (pruned[i].value("role", "") == "assistant" &&
                    pruned[i].contains("reasoning_content") && pruned[i]["reasoning_content"].is_string() &&
                    !pruned[i]["reasoning_content"].get<std::string>().empty()) {
                    latest_active_rc_idx = i;
                }
            }
        }
        bool stripped_any_reasoning = false;
        for (size_t i = 0; i < pruned.size(); ++i) {
            if (pruned[i].contains("reasoning_content") && pruned[i]["reasoning_content"].is_string() &&
                !pruned[i]["reasoning_content"].get<std::string>().empty()) {
                if (i == latest_active_rc_idx) {
                    const std::string& rc_s = pruned[i]["reasoning_content"].get_ref<const std::string&>();
                    if (rc_s.size() > 260) {
                        size_t cut = rc_s.size() - 240;
                        while (cut < rc_s.size() && (static_cast<unsigned char>(rc_s[cut]) & 0xC0) == 0x80) ++cut;
                        pruned[i]["reasoning_content"] = "... " + rc_s.substr(cut);
                        stripped_any_reasoning = true;
                    }
                } else {
                    pruned[i].erase("reasoning_content");
                    stripped_any_reasoning = true;
                }
            }
        }
        if (stripped_any_reasoning) {
            test_prompt = measure_prompt(pruned);
            if (test_prompt.size() <= (size_t)max_allowed_tokens) {
                LOG_INFO("[Context] Pruning complete (stripped finished reasoning_content): retained %zu messages, prompt length %zu / %d",
                         pruned.size(), test_prompt.size(), max_allowed_tokens);
                return pruned;
            }
        }
    }

    // Step 2a-2: Compact oversized `tool_calls` arguments (e.g. 50KB write_file / edit_file / create_3d_model payloads
    // from completed or truncated tool calls) so a single giant write_file argument NEVER starves the next round!
    while (test_prompt.size() > (size_t)max_allowed_tokens) {
        size_t best_msg = std::string::npos;
        size_t best_tc = std::string::npos;
        size_t best_len = 0;
        for (size_t i = preserve_count; i < pruned.size(); ++i) {
            if (pruned[i].value("role", "") != "assistant" || !pruned[i].contains("tool_calls") || !pruned[i]["tool_calls"].is_array()) continue;
            const auto& tcs = pruned[i]["tool_calls"];
            for (size_t k = 0; k < tcs.size(); ++k) {
                std::string raw_args;
                if (tcs[k].contains("function") && tcs[k]["function"].is_object() && tcs[k]["function"].contains("arguments")) {
                    const auto& a = tcs[k]["function"]["arguments"];
                    raw_args = a.is_string() ? a.get<std::string>() : a.dump();
                } else if (tcs[k].contains("arguments")) {
                    const auto& a = tcs[k]["arguments"];
                    raw_args = a.is_string() ? a.get<std::string>() : a.dump();
                }
                if (raw_args.size() > best_len) {
                    best_len = raw_args.size();
                    best_msg = i;
                    best_tc = k;
                }
            }
        }
        if (best_len < 2200 || best_msg == std::string::npos) break;

        auto& tc_obj = pruned[best_msg]["tool_calls"][best_tc];
        bool has_fn_obj = (tc_obj.contains("function") && tc_obj["function"].is_object());
        std::string raw_args;
        if (has_fn_obj && tc_obj["function"].contains("arguments")) {
            const auto& a = tc_obj["function"]["arguments"];
            raw_args = a.is_string() ? a.get<std::string>() : a.dump();
        } else if (tc_obj.contains("arguments")) {
            const auto& a = tc_obj["arguments"];
            raw_args = a.is_string() ? a.get<std::string>() : a.dump();
        }

        std::string compacted_args;
        try {
            json parsed = json::parse(raw_args);
            if (parsed.is_object()) {
                for (const char* field : {"content", "new_content", "target_content", "code"}) {
                    if (parsed.contains(field) && parsed[field].is_string()) {
                        std::string v = parsed[field].get<std::string>();
                        if (v.size() > 1600) {
                            parsed[field] = v.substr(0, 700) +
                                "\n/* [... " + std::to_string(v.size()) + " chars compacted in history to fit context window; use read_file to inspect lines on disk ...] */\n" +
                                v.substr(v.size() - 700);
                        }
                    }
                }
                compacted_args = parsed.dump(-1, ' ', false, json::error_handler_t::replace);
            }
        } catch (...) {}

        if (compacted_args.empty() || compacted_args.size() + 200 >= raw_args.size()) {
            compacted_args = raw_args.substr(0, 700) +
                "\n/* [... " + std::to_string(raw_args.size()) + " chars of tool arguments compacted to fit context window ...] */\n" +
                raw_args.substr(raw_args.size() - 700);
        }

        if (has_fn_obj) tc_obj["function"]["arguments"] = compacted_args;
        else tc_obj["arguments"] = compacted_args;

        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= (size_t)max_allowed_tokens) {
            LOG_INFO("[Context] Pruning complete via bulky tool_calls argument compaction: retained %zu messages, prompt length %zu / %d",
                     pruned.size(), test_prompt.size(), max_allowed_tokens);
            return pruned;
        }
    }
    while (pruned.size() > preserve_count + 2 && calc_newest_single_round_start(pruned) > preserve_count) {
        const size_t active_start = calc_active_turn_start(pruned);
        const size_t newest_start = calc_newest_single_round_start(pruned);
        size_t evict_pos = std::string::npos;
        for (size_t i = preserve_count; i < newest_start; ++i) {
            if (i == active_start) continue;
            evict_pos = i;
            break;
        }
        if (evict_pos == std::string::npos) break;
        pruned.erase(evict_pos);
        condense_orphaned_initial_goal_if_needed();
        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= (size_t)max_allowed_tokens) {
            LOG_INFO("[Context] Pruning complete: retained %zu messages, prompt length %zu / %d",
                     pruned.size(), test_prompt.size(), max_allowed_tokens);
            return pruned;
        }
    }

    // Step 2c: If still over budget (e.g. initial_user + 11.5K-token prev_assistant + latest_user slightly exceeds 12,288),
    // first compact a lengthy PRIOR initial_user header to a short [Initial Project Goal] summary so user/assistant alternation stays valid
    // AND the active user prompt + latest assistant code stay intact!
    if (test_prompt.size() > (size_t)max_allowed_tokens && pruned.size() > sys_preserve + 2 &&
        calc_active_turn_start(pruned) > sys_preserve &&
        pruned[sys_preserve].value("role", "") == "user") {
        std::string init_c = get_message_content_string(pruned[sys_preserve]);
        if (init_c.size() > 360 && init_c.rfind("[Initial Project Goal", 0) != 0) {
            set_message_text_preserving_images(pruned[sys_preserve], "[Initial Project Goal]: " + init_c.substr(0, 320) + "...");
            test_prompt = measure_prompt(pruned);
            if (test_prompt.size() <= (size_t)max_allowed_tokens) {
                LOG_INFO("[Context] Pruning complete (compacted initial user goal): retained %zu messages, prompt length %zu / %d",
                         pruned.size(), test_prompt.size(), max_allowed_tokens);
                return pruned;
            }
        }
    }

    // Step 2d: Only evict from sys_preserve if doing so will NOT leave an orphan `assistant` message right after `system`!
    while (pruned.size() > sys_preserve + 1 && calc_active_turn_start(pruned) > sys_preserve && test_prompt.size() > (size_t)max_allowed_tokens) {
        if (pruned.size() > sys_preserve + 1 && pruned[sys_preserve + 1].value("role", "") == "assistant") {
            // Erase the user+assistant pair together only if there is ANOTHER user message after that assistant!
            if (pruned.size() > sys_preserve + 2 && pruned[sys_preserve + 2].value("role", "") == "user") {
                // Keep [Initial Project Goal] + prev_assistant intact for Step 3 middle-trimming rather than blinding the model!
                if (sys_preserve + 2 == pruned.size() - 1) {
                    break;
                }
                pruned.erase(sys_preserve + 1);
                pruned.erase(sys_preserve);
            } else {
                break;
            }
        } else {
            pruned.erase(sys_preserve);
        }
        test_prompt = measure_prompt(pruned);
        if (test_prompt.size() <= (size_t)max_allowed_tokens) {
            LOG_INFO("[Context] Pruning complete (evicted old turn pair): retained %zu messages, prompt length %zu / %d",
                     pruned.size(), test_prompt.size(), max_allowed_tokens);
            return pruned;
        }
    }
    preserve_count = std::min(preserve_count, sys_preserve);

    // Step 3: If still too long (e.g. a multi-pass 50KB+ HTML/code prefix ALONE exceeds max_allowed_tokens),
    // preserve the exact trailing continuation cursor on an assistant prefix (omitting from the early middle only)!
    while (test_prompt.size() > (size_t)max_allowed_tokens) {
        size_t largest_idx = 0;
        size_t largest_len = 0;
        for (size_t i = preserve_count; i < pruned.size(); i++) {
            std::string content = get_message_content_string(pruned[i]);
            if (content.size() > largest_len) {
                largest_len = content.size();
                largest_idx = i;
            }
        }
        if (largest_len < 300) break;

        std::string content = get_message_content_string(pruned[largest_idx]);
        const bool is_tail_prefix = (largest_idx + 1 == pruned.size() && pruned[largest_idx].value("role", "") == "assistant");
        size_t keep_len = (content.size() * 3) / 4;
        if (is_tail_prefix) {
            const std::string mid_notice = "\n/* [... earlier section omitted for context window ...] */\n";
            const size_t head_keep = std::min<size_t>(1200, keep_len / 5);
            if (keep_len > head_keep + mid_notice.size() + 200) {
                size_t tail_keep = keep_len - head_keep - mid_notice.size();
                set_message_text_preserving_images(
                    pruned[largest_idx],
                    content.substr(0, head_keep) + mid_notice + content.substr(content.size() - tail_keep));
            } else {
                set_message_text_preserving_images(
                    pruned[largest_idx],
                    content.substr(content.size() - std::min(content.size(), keep_len)));
            }
        } else {
            std::string notice = "\n[... Content truncated to fit context window ...]\n";
            if (keep_len > notice.size()) {
                set_message_text_preserving_images(pruned[largest_idx], content.substr(0, keep_len - notice.size()) + notice);
            } else {
                set_message_text_preserving_images(pruned[largest_idx], notice);
            }
        }
        test_prompt = measure_prompt(pruned);
    }

    LOG_INFO("[Context] Pruning finished: final prompt length %zu / %d",
             test_prompt.size(), max_allowed_tokens);
    return pruned;
}

// Returns the length of the longest prefix of str that contains only complete, valid UTF-8 sequences.
// If str ends with an incomplete multi-byte sequence, that trailing partial sequence is excluded.
inline size_t valid_utf8_prefix_len(const std::string& str) {
    size_t i = 0;
    size_t len = str.size();
    size_t last_valid = 0;
    while (i < len) {
        unsigned char c = (unsigned char)str[i];
        if (c < 0x80) {
            i += 1;
            last_valid = i;
        } else if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2) {
                i += 1;
                last_valid = i;
            } else if (i + 1 < len) {
                unsigned char c1 = (unsigned char)str[i + 1];
                if ((c1 & 0xC0) == 0x80) {
                    i += 2;
                    last_valid = i;
                } else {
                    i += 1;
                    last_valid = i;
                }
            } else {
                break;
            }
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 < len) {
                unsigned char c1 = (unsigned char)str[i + 1];
                unsigned char c2 = (unsigned char)str[i + 2];
                if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                    i += 3;
                    last_valid = i;
                } else {
                    i += 1;
                    last_valid = i;
                }
            } else if (i + 1 < len) {
                unsigned char c1 = (unsigned char)str[i + 1];
                if ((c1 & 0xC0) != 0x80) {
                    i += 1;
                    last_valid = i;
                } else {
                    break;
                }
            } else {
                break;
            }
        } else if ((c & 0xF8) == 0xF0) {
            if (c > 0xF4) {
                i += 1;
                last_valid = i;
            } else if (i + 3 < len) {
                unsigned char c1 = (unsigned char)str[i + 1];
                unsigned char c2 = (unsigned char)str[i + 2];
                unsigned char c3 = (unsigned char)str[i + 3];
                if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                    i += 4;
                    last_valid = i;
                } else {
                    i += 1;
                    last_valid = i;
                }
            } else {
                break;
            }
        } else {
            i += 1;
            last_valid = i;
        }
    }
    return last_valid;
}

// ─────────────────────────────────────────────────────────────────────────────
// ToolTagStreamFilter: On-demand lookahead interceptor for streaming tool calls
// ─────────────────────────────────────────────────────────────────────────────
struct ToolTagStreamFilter {
    enum class State {
        STREAMING,
        BUFFERING_TAG,
        BUFFERING_TOOL
    };

    State state = State::STREAMING;
    std::string tag_candidate;
    std::string tool_buffer;
    std::string streamed_clean_text;
    bool in_tool_calls_container = false;
    std::function<bool(const std::string&)> on_status = nullptr;
    std::string current_tool_name;
    size_t last_reported_size = 0;

    bool feed(const std::string& text, const std::function<bool(const std::string&)>& emit_cb) {
        std::string safe_chunk;
        for (char c : text) {
            if (state == State::STREAMING) {
                if (c == '<') {
                    state = State::BUFFERING_TAG;
                    tag_candidate.clear();
                    tag_candidate.push_back(c);
                } else {
                    safe_chunk.push_back(c);
                }
            } else if (state == State::BUFFERING_TAG) {
                tag_candidate.push_back(c);

                if (c == '>') {
                    // Tag candidate is complete
                    if (is_opening_tool_tag(tag_candidate)) {
                        state = State::BUFFERING_TOOL;
                        if (is_container_tool_tag(tag_candidate)) {
                            in_tool_calls_container = true;
                        }
                        tool_buffer = tag_candidate;
                        tag_candidate.clear();
                        current_tool_name.clear();
                        last_reported_size = 0;
                        if (on_status) {
                            on_status("Preparing tool call & arguments...");
                        }
                    } else if (is_closing_or_standalone_tool_tag(tag_candidate)) {
                        // Stray / standalone tool tag (e.g. </tool_call>, <｜tool sep｜>, </｜DSML...>)
                        state = State::STREAMING;
                        tag_candidate.clear();
                    } else if (is_tool_tag_prefix(tag_candidate)) {
                        // Matched tool syntax
                        state = State::BUFFERING_TOOL;
                        tool_buffer = tag_candidate;
                        tag_candidate.clear();
                        current_tool_name.clear();
                        last_reported_size = 0;
                        if (on_status) {
                            on_status("Preparing tool call & arguments...");
                        }
                    } else {
                        // Normal HTML tag that happened to complete
                        safe_chunk += tag_candidate;
                        tag_candidate.clear();
                        state = State::STREAMING;
                    }
                } else if (is_tool_tag_prefix(tag_candidate)) {
                    // Still potentially a tool call tag, continue buffering
                } else {
                    // Diverged from tool tag syntax (e.g. <div>, <html>, <=, <!DOCTYPE)
                    if (c == '<') {
                        std::string prev = tag_candidate.substr(0, tag_candidate.size() - 1);
                        safe_chunk += prev;
                        tag_candidate = "<";
                    } else {
                        safe_chunk += tag_candidate;
                        tag_candidate.clear();
                        state = State::STREAMING;
                    }
                }
            } else if (state == State::BUFFERING_TOOL) {
                tool_buffer.push_back(c);

                // Early detection of tool name inside JSON or Qwen/Nemotron XML <function=NAME> arguments
                if (current_tool_name.empty() && tool_buffer.size() > 12) {
                    size_t fn_xml = tool_buffer.find("<function=");
                    if (fn_xml != std::string::npos) {
                        size_t fn_gt = tool_buffer.find('>', fn_xml + 10);
                        if (fn_gt != std::string::npos) {
                            current_tool_name = tool_buffer.substr(fn_xml + 10, fn_gt - (fn_xml + 10));
                            while (!current_tool_name.empty() && (current_tool_name.front() == '"' || current_tool_name.front() == '\'' || current_tool_name.front() == ' ')) current_tool_name.erase(0, 1);
                            while (!current_tool_name.empty() && (current_tool_name.back() == '"' || current_tool_name.back() == '\'' || current_tool_name.back() == ' ')) current_tool_name.pop_back();
                            if (on_status && !current_tool_name.empty()) {
                                if (current_tool_name == "create_3d_model" || current_tool_name == "model_3d") {
                                    on_status("Generating 3D model geometry & Three.js code...");
                                } else {
                                    on_status("Generating tool call: " + current_tool_name + "...");
                                }
                            }
                        }
                    }
                    size_t npos = current_tool_name.empty() ? tool_buffer.find("\"name\"") : std::string::npos;
                    if (npos != std::string::npos) {
                        size_t colon = tool_buffer.find(':', npos);
                        if (colon != std::string::npos) {
                            size_t q1 = tool_buffer.find('"', colon);
                            if (q1 != std::string::npos) {
                                size_t q2 = tool_buffer.find('"', q1 + 1);
                                if (q2 != std::string::npos) {
                                    current_tool_name = tool_buffer.substr(q1 + 1, q2 - q1 - 1);
                                    if (on_status) {
                                        if (current_tool_name == "create_3d_model" || current_tool_name == "model_3d") {
                                            on_status("Generating 3D model geometry & Three.js code...");
                                        } else {
                                            on_status("Generating tool call: " + current_tool_name + "...");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Periodic live progress reporting while tool arguments stream in
                if (tool_buffer.size() - last_reported_size >= 120) {
                    last_reported_size = tool_buffer.size();
                    if (on_status) {
                        int approx_tokens = (int)(tool_buffer.size() / 4);
                        if (current_tool_name == "create_3d_model" || current_tool_name == "model_3d") {
                            on_status("Generating 3D model geometry & Three.js code (" + std::to_string(approx_tokens) + " tokens)...");
                        } else if (!current_tool_name.empty()) {
                            on_status("Generating arguments for " + current_tool_name + " (" + std::to_string(approx_tokens) + " tokens)...");
                        } else {
                            on_status("Generating tool call parameters (" + std::to_string(approx_tokens) + " tokens)...");
                        }
                    }
                }

                if (in_tool_calls_container) {
                    if (ends_with_container_closing(tool_buffer)) {
                        state = State::STREAMING;
                        tool_buffer.clear();
                        current_tool_name.clear();
                        last_reported_size = 0;
                        in_tool_calls_container = false;
                    }
                } else {
                    if (ends_with_tool_closing(tool_buffer)) {
                        state = State::STREAMING;
                        tool_buffer.clear();
                        current_tool_name.clear();
                        last_reported_size = 0;
                    }
                }
            }
        }
        if (!safe_chunk.empty()) {
            streamed_clean_text += safe_chunk;
            return emit_cb(safe_chunk);
        }
        return true;
    }

    bool flush_remaining(const std::function<bool(const std::string&)>& emit_cb) {
        if (state == State::BUFFERING_TAG && !tag_candidate.empty()) {
            std::string to_flush = tag_candidate;
            tag_candidate.clear();
            state = State::STREAMING;
            // If it's a lonely '<' or '</', flush it.
            // If it's an uncompleted tool/DSML tag (e.g. "<tool_call" or "<｜DSML" or "< DSML"), suppress it!
            if (to_flush == "<" || to_flush == "</" || !is_tool_tag_prefix(to_flush)) {
                streamed_clean_text += to_flush;
                return emit_cb(to_flush);
            }
        }
        state = State::STREAMING;
        tool_buffer.clear();
        in_tool_calls_container = false;
        return true;
    }

private:
    static std::string to_lower_ascii(const std::string& s) {
        std::string res = s;
        for (char& ch : res) {
            if (ch >= 'A' && ch <= 'Z') ch = ch + ('a' - 'A');
        }
        return res;
    }

    static bool is_tool_tag_prefix(const std::string& s) {
        if (s.empty()) return false;
        if (s[0] != '<') return false;

        size_t idx = 1;
        if (idx < s.size() && s[idx] == '/') idx++;
        while (idx < s.size() && s[idx] == ' ') idx++;

        std::string rem = s.substr(idx);
        if (rem.empty()) return true;

        std::string rem_lower = to_lower_ascii(rem);

        static const std::vector<std::string> roots = {
            "tool_call",
            "tool_calls",
            "function_call",
            "function=",
            "function name=",
            "function>",
            "\xef\xbd\x9ctool call begin\xef\xbd\x9c",
            "\xef\xbd\x9ctool call end\xef\xbd\x9c",
            "\xef\xbd\x9ctool sep\xef\xbd\x9c",
            "\xef\xbd\x9ctool outputs begin\xef\xbd\x9c",
            "\xef\xbd\x9ctool outputs end\xef\xbd\x9c",
            "|tool call begin|",
            "|tool call end|",
            "|tool sep|",
            "|tool outputs begin|",
            "|tool outputs end|",
            "\xef\xbd\x9c" "dsml\xef\xbd\x9c" "tool_calls",
            "\xef\xbd\x9c" "dsml\xef\xbd\x9c" "invoke",
            "\xef\xbd\x9c" "dsml\xef\xbd\x9c" "parameter",
            "\xef\xbd\x9c" "dsml",
            "|dsml|tool_calls",
            "|dsml|invoke",
            "|dsml|parameter",
            "|dsml",
            "dsml:tool_calls",
            "dsml_tool_calls",
            "dsml:invoke",
            "dsml invoke",
            "dsml:parameter",
            "dsml"
        };

        for (const auto& root : roots) {
            if (rem_lower.size() <= root.size()) {
                if (root.compare(0, rem_lower.size(), rem_lower) == 0) return true;
            } else {
                if (rem_lower.compare(0, root.size(), root) == 0) return true;
            }
        }

        if (rem.size() == 1 && (unsigned char)rem[0] == 0xEF) return true;
        if (rem.size() == 2 && (unsigned char)rem[0] == 0xEF && (unsigned char)rem[1] == 0xBD) return true;

        return false;
    }

    static bool is_opening_tool_tag(const std::string& s) {
        std::string lower = to_lower_ascii(s);
        if (lower.find("</") != std::string::npos) return false;
        if (lower.find("end") != std::string::npos) return false;
        if (lower.find("sep") != std::string::npos) return false;

        if (lower.find("tool_call") != std::string::npos) return true;
        if (lower.find("tool_calls") != std::string::npos) return true;
        if (lower.find("tool call begin") != std::string::npos) return true;
        if (lower.find("dsml") != std::string::npos) return true;
        if (lower.find("function_call") != std::string::npos) return true;
        if (lower.find("function=") != std::string::npos) return true;
        if (lower.find("function name=") != std::string::npos) return true;

        return false;
    }

    static bool is_container_tool_tag(const std::string& s) {
        std::string lower = to_lower_ascii(s);
        if (lower.find("tool_calls") != std::string::npos) return true;
        return false;
    }

    static bool is_closing_or_standalone_tool_tag(const std::string& s) {
        std::string lower = to_lower_ascii(s);
        if (lower.find("end") != std::string::npos) return true;
        if (lower.find("sep") != std::string::npos) return true;
        if (lower.find("</tool") != std::string::npos) return true;
        if (lower.find("</dsml") != std::string::npos) return true;
        if (lower.find("</\xef\xbd\x9c" "dsml") != std::string::npos) return true;
        if (lower.find("</|dsml") != std::string::npos) return true;
        if (lower.find("</call>") != std::string::npos) return true;
        if (lower.find("</function_call>") != std::string::npos) return true;
        if (lower.find("</function>") != std::string::npos) return true;
        return false;
    }

    static bool ends_with(const std::string& s, const std::string& suffix) {
        return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    static bool ends_with_container_closing(const std::string& s) {
        std::string lower = to_lower_ascii(s);
        static const std::vector<std::string> closings = {
            "</tool_calls>",
            "</tools>",
            "</\xef\xbd\x9c" "dsml\xef\xbd\x9c" "tool_calls>",
            "</|dsml|tool_calls>",
            "</dsml:tool_calls>",
            "</dsml_tool_calls>",
            "</dsml>",
            "</think>"
        };
        for (const auto& c : closings) {
            if (ends_with(lower, c)) return true;
        }
        return false;
    }

    static bool ends_with_tool_closing(const std::string& s) {
        std::string lower = to_lower_ascii(s);
        static const std::vector<std::string> closings = {
            "</tool_call>",
            "</tool_calls>",
            "</tools>",
            "</tool>",
            "</function_call>",
            "</function>",
            "</call>",
            "<\xef\xbd\x9ctool call end\xef\xbd\x9c>",
            "<|tool call end|>",
            "<\xef\xbd\x9ctool outputs end\xef\xbd\x9c>",
            "<|tool outputs end|>",
            "</\xef\xbd\x9c" "dsml\xef\xbd\x9c" "tool_calls>",
            "</|dsml|tool_calls>",
            "</\xef\xbd\x9c" "dsml\xef\xbd\x9c" "invoke>",
            "</|dsml|invoke>",
            "</\xef\xbd\x9c" "dsml\xef\xbd\x9c" "parameter>",
            "</|dsml|parameter>",
            "</dsml:tool_calls>",
            "</dsml_tool_calls>",
            "</dsml>",
            "</think>"
        };
        for (const auto& c : closings) {
            if (ends_with(lower, c)) return true;
        }
        return false;
    }
};

static bool is_conversational_greeting(const std::string& text) {
    std::string trimmed = text;
    while (!trimmed.empty() && (isspace((unsigned char)trimmed.front()) || ispunct((unsigned char)trimmed.front()))) trimmed.erase(0, 1);
    while (!trimmed.empty() && (isspace((unsigned char)trimmed.back()) || ispunct((unsigned char)trimmed.back()))) trimmed.pop_back();
    std::string lower;
    for (char c : trimmed) lower += (char)tolower((unsigned char)c);
    return (lower == "hello" || lower == "hi" || lower == "hey" || lower == "greetings" ||
            lower == "good morning" || lower == "good afternoon" || lower == "good evening" ||
            lower == "howdy" || lower == "yo" || lower == "sup" ||
            lower == "who are you" || lower == "what is your name" || lower == "how are you" ||
            lower == "help" || lower == "test");
}

static std::string convert_write_tool_call_to_markdown(const moecher::tooling::ToolCall& tc) {
    if (tc.name == "create_3d_model" || tc.name == "model_3d") {
        std::string model_name;
        std::string code;
        try {
            json args = json::parse(tc.arguments);
            model_name = args.value("name", "");
            code = args.value("code", "");
        } catch (...) {
            moecher::tooling::ToolCall parsed_tc;
            if (moecher::tooling::try_parse_xml_function_call(tc.arguments, parsed_tc, 1)) {
                try {
                    json args = json::parse(parsed_tc.arguments);
                    model_name = args.value("name", "");
                    code = args.value("code", "");
                } catch (...) {}
            }
            if (code.empty()) {
                code = moecher::tooling::extract_lenient_json_field(tc.arguments, "code", 0, true);
            }
        }
        if (code.empty()) return "";
        std::string md;
        if (!model_name.empty() && model_name != "create_3d_model" && model_name != "model_3d") {
            md += "### 3D Model: " + model_name + "\n\n";
        }
        if (code.find("```") != std::string::npos) {
            md += code + "\n";
        } else {
            md += "```javascript\n" + code + "\n```\n";
        }
        return md;
    }

    std::string path;
    std::string content;
    try {
        json args = json::parse(tc.arguments);
        path = args.value("path", "");
        content = args.value("content", "");
        if (content.empty() && args.contains("replacement_content")) {
            content = args.value("replacement_content", "");
        }
    } catch (...) {
        moecher::tooling::ToolCall parsed_xml;
        if (moecher::tooling::try_parse_xml_function_call(tc.arguments, parsed_xml, 1)) {
            try {
                json args = json::parse(parsed_xml.arguments);
                path = args.value("path", "");
                content = args.value("content", "");
                if (content.empty() && args.contains("replacement_content")) {
                    content = args.value("replacement_content", "");
                }
            } catch (...) {}
        }
        // Fallback robust string extraction for unclosed JSON
        if (path.empty()) path = moecher::tooling::extract_lenient_json_field(tc.arguments, "path", 0, false);
        if (content.empty()) content = moecher::tooling::extract_lenient_json_field(tc.arguments, "content", 0, true);
        if (content.empty()) content = moecher::tooling::extract_lenient_json_field(tc.arguments, "replacement_content", 0, true);
    }
    if (content.empty()) return "";

    std::string lang = "text";
    size_t dot = path.rfind('.');
    if (dot != std::string::npos) {
        std::string ext = path.substr(dot + 1);
        for (char& c : ext) c = (char)std::tolower((unsigned char)c);
        if (ext == "html" || ext == "htm") lang = "html";
        else if (ext == "js" || ext == "mjs") lang = "javascript";
        else if (ext == "ts" || ext == "tsx") lang = "typescript";
        else if (ext == "css") lang = "css";
        else if (ext == "py") lang = "python";
        else if (ext == "cpp" || ext == "c" || ext == "h" || ext == "hpp") lang = "cpp";
        else if (ext == "json") lang = "json";
        else if (ext == "md") lang = "markdown";
        else if (ext == "sh" || ext == "bash") lang = "bash";
        else if (ext == "bat" || ext == "cmd") lang = "batch";
        else if (ext == "ps1") lang = "powershell";
        else lang = ext;
    }

    if (lang == "markdown") {
        // Render markdown content directly so inner ```lang code blocks remain intact and verifiable
        return content;
    }
    std::string md;
    if (!path.empty()) {
        md += "### `" + path + "`\n\n";
    }
    md += "```" + lang + "\n" + content + "\n```\n";
    return md;
}

static std::string salvage_truncated_write_tool_call_to_markdown(const std::string& raw_round_content) {
    size_t tpos = raw_round_content.find("<tool_call>");
    std::string tail;
    if (tpos != std::string::npos) {
        tail = raw_round_content.substr(tpos + 11);
    } else {
        size_t fpos = raw_round_content.find("<function=");
        if (fpos == std::string::npos) return "";
        tail = raw_round_content.substr(fpos);
    }
    bool is_3d = (tail.find("create_3d_model") != std::string::npos || tail.find("model_3d") != std::string::npos);
    bool is_write = (tail.find("write_file") != std::string::npos || tail.find("edit_file") != std::string::npos);
    if (!is_3d && !is_write) {
        return "";
    }
    moecher::tooling::ToolCall dummy_tc;
    dummy_tc.name = is_3d ? "create_3d_model" : "write_file";
    dummy_tc.arguments = tail;
    return convert_write_tool_call_to_markdown(dummy_tc);
}

void run_server(MoecherEngine& engine, int port, int default_thinking_budget, int proxy_port, bool enable_forward_proxy, bool enable_system_proxy, bool prewarm_kv) {
    load_server_config("server_config.json");
    // Whenever the server is started, initialize dedicated Chat and Agentic sampling profiles from model recommendations
    const float fb_temp = engine.cfg_.default_temperature >= 0.0f ? engine.cfg_.default_temperature : 0.6f;
    const float fb_rep = engine.cfg_.default_repetition_penalty > 0.0f ? engine.cfg_.default_repetition_penalty : 1.00f;
    nlohmann::json rec_chat_sampling = engine.get_model_recommended_sampling(/*agentic_mode=*/false);
    nlohmann::json rec_agentic_sampling = engine.get_model_recommended_sampling(/*agentic_mode=*/true);
    g_server_config.chat_profile.init_from_recommended(rec_chat_sampling, default_thinking_budget, fb_temp, fb_rep);
    g_server_config.agentic_profile.init_from_recommended(rec_agentic_sampling, default_thinking_budget, fb_temp, fb_rep);
    g_server_config.operational_mode = g_intent_gating ? "chat" : "agentic";
    g_server_config.intent_gating = g_intent_gating;
    g_server_config.apply_active_mode_profile();
    g_server_config.max_tokens = 0;
    const bool supports_cpu_exp = engine.cfg_.is_qwen4_exp() || (engine.cfg_.is_qwen4() && !engine.qwen4_family_all_vram());
    g_server_config.cpu_experts = supports_cpu_exp ? engine.default_enable_cpu_experts_ : false;
    engine.enable_cpu_experts_ = g_server_config.cpu_experts;
    engine.default_enable_cpu_experts_ = g_server_config.cpu_experts;
    const bool model_anti_loop = g_server_config.active_profile().anti_loop;
    engine.enable_anti_loop_ = model_anti_loop;
    engine.default_enable_anti_loop_ = model_anti_loop;
    save_server_config("server_config.json");
    LOG_INFO("[Config] Initialized mode-specific model profiles (active=%s): chat[temp=%.2f, rep=%.2f, effort=%s] | agentic[temp=%.2f, rep=%.2f, effort=%s], budget=%d, anti_loop=%s",
             g_server_config.operational_mode.c_str(),
             g_server_config.chat_profile.temperature, g_server_config.chat_profile.repetition_penalty, g_server_config.chat_profile.reasoning_effort.c_str(),
             g_server_config.agentic_profile.temperature, g_server_config.agentic_profile.repetition_penalty, g_server_config.agentic_profile.reasoning_effort.c_str(),
             g_server_config.thinking_budget,
             model_anti_loop ? "enabled" : "disabled");

    // Pre-warm default system prompt & permitted tools AFTER mode profiles are finalized so the pinned System KV snapshot matches 1-for-1
    if (prewarm_kv) {
        if (g_enable_tools) {
            json default_tools = resolve_canonical_tools("default");
            json mcp_tools = moecher::mcp::MCPManager::instance().get_openai_tools_schema();
            for (const auto& mt : mcp_tools) {
                default_tools.push_back(mt);
            }
            rebuild_system_prefix(engine, g_base_system_prompt, default_tools);
        } else {
            rebuild_system_prefix(engine, g_base_system_prompt, json::array());
        }
    }
    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(32); };
    svr.set_tcp_nodelay(true);
    svr.set_read_timeout(1800, 0);
    svr.set_write_timeout(1800, 0);
    svr.set_keep_alive_timeout(15);
    svr.set_payload_max_length(64 * 1024 * 1024); // 64 MB
    svr.set_socket_options([](socket_t sock) {
        int opt = 1;
#ifdef _WIN32
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&opt), sizeof(opt));
#endif
    });

    if (enable_forward_proxy) {
        moecher::proxy::start_forward_proxy(proxy_port);
    }

    // Note: MCP (Model Context Protocol) Manager was initialized prior to pre-warming in main()

#ifdef _WIN32
    if (enable_system_proxy) {
        moecher::proxy::set_windows_system_proxy(true, "127.0.0.1:" + std::to_string(proxy_port));
        SetConsoleCtrlHandler([](DWORD) -> BOOL {
            moecher::proxy::set_windows_system_proxy(false, "");
            moecher::proxy::stop_forward_proxy();
            return FALSE;
        }, TRUE);
        std::atexit([]() {
            moecher::proxy::set_windows_system_proxy(false, "");
            moecher::proxy::stop_forward_proxy();
        });
    }
#endif

    // Ensure pre-routing 401/403 rejections cleanly close the HTTP/1.1 Keep-Alive connection
    // (because pre_routing_handler short-circuits before reading unread POST bodies)
    svr.set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 401 || res.status == 403) {
            res.headers.erase("Keep-Alive");
            res.set_header("Connection", "close");
        }
    });

    // Centralized Pre-Routing Security Gate: Strict Same-Origin CORS, CSRF, API-Key Auth & Forward-Proxy Block
    svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        // 1. Block open HTTP forward-proxy requests on the main API/UI port (FINDING-003)
        if (req.path.rfind("http://", 0) == 0 || req.path.rfind("https://", 0) == 0) {
            res.status = 403;
            res.set_content("{\"error\":\"Forward proxy requests are disabled on the main server port\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        auto to_lower_copy = [](std::string s) {
            for (char& c : s) c = (char)std::tolower((unsigned char)c);
            return s;
        };

        std::string origin = req.get_header_value("Origin");
        std::string origin_norm = to_lower_copy(origin);
        while (!origin_norm.empty() && origin_norm.back() == '/') origin_norm.pop_back();

        std::string host_hdr = to_lower_copy(req.get_header_value("Host"));
        std::string sec_fetch_site = to_lower_copy(req.get_header_value("Sec-Fetch-Site"));

        bool origin_allowed = false;
        if (!origin_norm.empty() && origin_norm != "null") {
            if (!host_hdr.empty() &&
                (origin_norm == ("http://" + host_hdr) || origin_norm == ("https://" + host_hdr))) {
                origin_allowed = true;
            } else if (moecher::tooling::is_explicitly_allowed_cors_origin(origin_norm)) {
                origin_allowed = true;
            }
        }

        if (origin_allowed) {
            res.set_header("Access-Control-Allow-Origin", origin);
            res.set_header("Vary", "Origin");
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, PUT, DELETE");
            res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key, X-Moecher-CSRF, X-Client-Tool-Execution, X-Client-User-Agent, X-Client-Accept-Language, X-Client-Cookie");
        }

        if (req.method == "OPTIONS") {
            if (!origin_norm.empty() && !origin_allowed) {
                res.status = 403;
                return httplib::Server::HandlerResponse::Handled;
            }
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }

        // 2. Allow static Web UI shell assets & /health on GET/HEAD (no wildcard CORS, so cross-origin JS cannot read CSRF meta)
        const bool is_safe_method = (req.method == "GET" || req.method == "HEAD");
        const bool is_public_ui_asset = is_safe_method && (
            req.path == "/" ||
            req.path == "/index.html" ||
            req.path == "/style.css" ||
            req.path == "/script.js" ||
            req.path == "/sw.js" ||
            req.path == "/dino.html" ||
            req.path == "/favicon.ico" ||
            req.path == "/health"
        );
        if (is_public_ui_asset) {
            return httplib::Server::HandlerResponse::Unhandled;
        }

        // 3. Extract optional Bearer / X-API-Key token
        std::string supplied_key = req.get_header_value("X-API-Key");
        if (supplied_key.empty()) {
            std::string auth_hdr = req.get_header_value("Authorization");
            if (auth_hdr.size() > 7 && to_lower_copy(auth_hdr.substr(0, 7)) == "bearer ") {
                supplied_key = auth_hdr.substr(7);
                while (!supplied_key.empty() && std::isspace((unsigned char)supplied_key.front())) supplied_key.erase(0, 1);
                while (!supplied_key.empty() && std::isspace((unsigned char)supplied_key.back())) supplied_key.pop_back();
            }
        }
        const bool api_key_configured = !moecher::tooling::g_server_api_key.empty();
        const bool has_valid_api_key = api_key_configured &&
            moecher::tooling::constant_time_equals(supplied_key, moecher::tooling::g_server_api_key);

        if (api_key_configured && !has_valid_api_key) {
            res.status = 401;
            res.set_header("WWW-Authenticate", "Bearer realm=\"MinnieTheMoEcher\"");
            res.set_content("{\"error\":\"Unauthorized: valid Server Access Key required\",\"auth_required\":true}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        // 4. Reject cross-origin & cross-site browser drive-by requests (FINDING-003)
        if (!origin_norm.empty() && !origin_allowed) {
            res.status = 403;
            res.set_content("{\"error\":\"Cross-origin request blocked by security policy\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (sec_fetch_site == "cross-site" && !origin_allowed) {
            res.status = 403;
            res.set_content("{\"error\":\"Cross-site browser request blocked by security policy\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        // 5. Enforce X-Moecher-CSRF token on interactive Web UI state changes & sensitive endpoints
        const std::string csrf_hdr = req.get_header_value("X-Moecher-CSRF");
        const bool has_valid_csrf = moecher::tooling::constant_time_equals(csrf_hdr, moecher::tooling::get_or_init_csrf_token());

        // /api/workspace/authorize strictly requires the Web UI CSRF token regardless of caller type
        if (req.path == "/api/workspace/authorize" && req.method != "GET" && !has_valid_csrf) {
            res.status = 403;
            res.set_content("{\"error\":\"External path authorization requires an interactive Web UI CSRF token\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        const bool is_browser_context = (!origin_norm.empty() || !sec_fetch_site.empty());
        const bool is_sensitive_get = (
            req.path.rfind("/api/settings/", 0) == 0 ||
            req.path.rfind("/api/proxy", 0) == 0 ||
            req.path.rfind("/api/workspace/", 0) == 0
        );
        if (is_browser_context && (!is_safe_method || is_sensitive_get)) {
            if (!has_valid_csrf && !(origin_allowed && has_valid_api_key)) {
                res.status = 403;
                res.set_content("{\"error\":\"Missing or invalid X-Moecher-CSRF header\"}", "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Web UI endpoints & reverse proxy (statically linked from src/web_ui.cpp)
    moecher::web::register_web_routes(svr);

    // Agentic & Tooling endpoints (statically linked from src/agentic.cpp)
    moecher::agentic::register_agentic_routes(svr);

    // Full Agentic Platform endpoints: Agents, Multi-Agent Apps, Scheduler & Hub (src/agent_platform.cpp)
    moecher::platform::register_platform_routes(svr, port);

    svr.Post("/api/kv/reset", [&engine](const httplib::Request&, httplib::Response& res) {
        bool restored = false;
        {
            std::lock_guard<std::mutex> lock(g_engine_mutex);
            s_last_conv_messages.clear();
            engine.turn_kv_snapshot_.valid = false;
            engine.pre_think_kv_snapshot_.valid = false;
            engine.pre_think_kv_snapshot_.tokens.clear();
            if (engine.system_kv_snapshot_.valid) {
                engine.restore_system_kv();
                restored = true;
                LOG_INFO("[KV RESET] Restored pinned System KV snapshot of %zu tokens (ready for fresh conversation with 0ms prefill).",
                         engine.system_kv_snapshot_.tokens.size());
            } else {
                engine.reset_all_kv_caches();
                engine.cached_tokens_.clear();
                LOG_INFO("[KV RESET] Reset all KV caches to empty.");
            }
        }
        json body = {
            {"status", "ok"},
            {"message", "KV cache reset successfully"},
            {"system_snapshot_restored", restored},
            {"cached_tokens", engine.live_context_tokens_.load(std::memory_order_relaxed)},
            {"kv_cache", engine.generate_kv_cache_status_json()}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/api/kv/reset", [&engine](const httplib::Request&, httplib::Response& res) {
        bool restored = false;
        {
            std::lock_guard<std::mutex> lock(g_engine_mutex);
            s_last_conv_messages.clear();
            engine.turn_kv_snapshot_.valid = false;
            engine.pre_think_kv_snapshot_.valid = false;
            engine.pre_think_kv_snapshot_.tokens.clear();
            if (engine.system_kv_snapshot_.valid) {
                engine.restore_system_kv();
                restored = true;
            } else {
                engine.reset_all_kv_caches();
                engine.cached_tokens_.clear();
            }
        }
        json body = {
            {"status", "ok"},
            {"system_snapshot_restored", restored},
            {"cached_tokens", engine.live_context_tokens_.load(std::memory_order_relaxed)},
            {"kv_cache", engine.generate_kv_cache_status_json()}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/api/kv/status", [&engine](const httplib::Request&, httplib::Response& res) {
        json kv_status = engine.generate_kv_cache_status_json();
        res.set_content(kv_status.dump(), "application/json");
    });

    svr.Options("/api/kv/reset", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // ── System Prompt & Tool Configuration Endpoints ────────────────────────
    svr.Get("/api/system/prompt", [&engine](const httplib::Request&, httplib::Response& res) {
        nlohmann::json rec_chat = engine.get_model_recommended_sampling(/*agentic_mode=*/false);
        nlohmann::json rec_agentic = engine.get_model_recommended_sampling(/*agentic_mode=*/true);
        nlohmann::json rec = g_intent_gating ? rec_chat : rec_agentic;
        json body = {
            {"status", "ok"},
            {"server_instance_id", g_server_instance_id},
            {"model_id", engine.get_model_id()},
            {"is_nemotron", engine.cfg_.is_nemotron()},
            {"tools_enabled", g_enable_tools},
            {"allow_file_write", g_allow_file_write},
            {"allow_host_exec", server_allows_host_exec()},
            {"operational_mode", g_intent_gating ? "chat" : "agentic"},
            {"intent_gating", g_intent_gating},
            {"base_prompt", g_base_system_prompt},
            {"system_prompt", g_current_system_prompt},
            {"active_tools", g_enable_tools ? g_current_active_tools : json::array()},
            {"temperature", g_server_config.temperature >= 0.0f ? g_server_config.temperature : rec.value("temperature", 0.6f)},
            {"repetition_penalty", g_server_config.repetition_penalty > 0.0f ? g_server_config.repetition_penalty : rec.value("repetition_penalty", 1.00f)},
            {"top_p", rec.value("top_p", engine.cfg_.default_top_p > 0.0f ? engine.cfg_.default_top_p : 0.95f)},
            {"top_k", rec.value("top_k", engine.cfg_.default_top_k > 0 ? engine.cfg_.default_top_k : 1024)},
            {"min_p", rec.value("min_p", engine.cfg_.default_min_p >= 0.0f ? engine.cfg_.default_min_p : 0.0f)},
            {"reasoning_effort", g_server_config.reasoning_effort},
            {"thinking_budget", g_server_config.thinking_budget},
            {"thinking_enabled", g_server_config.thinking_enabled},
            {"max_tokens", g_server_config.max_tokens},
            {"recommended_sampling", rec},
            {"recommended_sampling_chat", rec_chat},
            {"recommended_sampling_agentic", rec_agentic},
            {"chat_profile", g_server_config.chat_profile.to_json()},
            {"agentic_profile", g_server_config.agentic_profile.to_json()},
            {"anti_loop", engine.default_enable_anti_loop_},
            {"supports_cpu_experts", engine.cfg_.is_qwen4_exp() || (engine.cfg_.is_qwen4() && !engine.qwen4_family_all_vram())},
            {"cpu_experts", (engine.cfg_.is_qwen4_exp() || (engine.cfg_.is_qwen4() && !engine.qwen4_family_all_vram())) ? engine.default_enable_cpu_experts_ : false},
            {"tokens_count", engine.system_kv_snapshot_.valid ? engine.system_kv_snapshot_.tokens.size() : 0}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Options("/api/system/prompt", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // ── Persistent Configuration Endpoints ──────────────────────────────────
    svr.Get("/api/system/config", [&engine](const httplib::Request&, httplib::Response& res) {
        json body;
        {
            std::lock_guard<std::mutex> lock(g_server_config_mutex);
            body = g_server_config.to_json();
        }
        body["status"] = "ok";
        body["server_instance_id"] = g_server_instance_id;
        body["model_id"] = engine.get_model_id();
        body["tools_enabled"] = g_enable_tools;
        body["allow_file_write"] = g_allow_file_write;
        body["allow_host_exec"] = server_allows_host_exec();
        body["is_nemotron"] = engine.cfg_.is_nemotron();
        body["has_vision"] = engine.has_vision();
        body["system_prompt"] = g_current_system_prompt;
        body["base_prompt"] = g_base_system_prompt;
        body["tokens_count"] = engine.system_kv_snapshot_.valid ? engine.system_kv_snapshot_.tokens.size() : 0;
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/api/system/config", [&engine](const httplib::Request& req, httplib::Response& res) {
        try {
            json patch = json::parse(req.body);
            {
                std::lock_guard<std::mutex> lock(g_server_config_mutex);
                g_server_config.from_json(patch);
                engine.enable_cpu_experts_ = g_server_config.cpu_experts;
                engine.default_enable_cpu_experts_ = g_server_config.cpu_experts;
                g_intent_gating = g_server_config.intent_gating;
            }
            save_server_config("server_config.json");

            if (patch.contains("active_tools") || patch.contains("tools") || patch.contains("system_prompt") || patch.contains("base_prompt")) {
                std::string base_prompt = patch.value("base_prompt", g_base_system_prompt);
                std::string custom_full_prompt = patch.value("system_prompt", "");
                json tools = json::array();
                if (g_enable_tools) {
                    tools = patch.contains("active_tools") ? patch["active_tools"] : (patch.contains("tools") ? patch["tools"] : g_current_active_tools);
                }
                rebuild_system_prefix(engine, base_prompt, tools, custom_full_prompt);
            }

            json body;
            {
                std::lock_guard<std::mutex> lock(g_server_config_mutex);
                body = g_server_config.to_json();
            }
            body["status"] = "ok";
            body["server_instance_id"] = g_server_instance_id;
            body["tools_enabled"] = g_enable_tools;
            res.set_content(body.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"status", "error"}, {"message", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Options("/api/system/config", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get("/api/system/configure", [&engine](const httplib::Request&, httplib::Response& res) {
        json body = {
            {"status", "ok"},
            {"server_instance_id", g_server_instance_id},
            {"tools_enabled", g_enable_tools},
            {"allow_file_write", g_allow_file_write},
            {"allow_host_exec", server_allows_host_exec()},
            {"operational_mode", g_intent_gating ? "chat" : "agentic"},
            {"intent_gating", g_intent_gating},
            {"base_prompt", g_base_system_prompt},
            {"system_prompt", g_current_system_prompt},
            {"active_tools", g_enable_tools ? g_current_active_tools : json::array()},
            {"temperature", g_server_config.temperature >= 0.0f ? g_server_config.temperature : 1.00f},
            {"repetition_penalty", g_server_config.repetition_penalty > 0.0f ? g_server_config.repetition_penalty : 1.00f},
            {"anti_loop", engine.default_enable_anti_loop_},
            {"supports_cpu_experts", engine.cfg_.is_qwen4_exp() || (engine.cfg_.is_qwen4() && !engine.qwen4_family_all_vram())},
            {"cpu_experts", (engine.cfg_.is_qwen4_exp() || (engine.cfg_.is_qwen4() && !engine.qwen4_family_all_vram())) ? engine.default_enable_cpu_experts_ : false},
            {"tokens_count", engine.system_kv_snapshot_.valid ? engine.system_kv_snapshot_.tokens.size() : 0}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/api/system/configure", [&engine](const httplib::Request& req, httplib::Response& res) {
        try {
            json j = json::parse(req.body);
            std::string base_prompt = j.value("base_prompt", g_base_system_prompt);
            std::string custom_full_prompt = j.value("system_prompt", j.value("custom_system_prompt", ""));

            if (j.contains("operational_mode") || j.contains("mode") || j.contains("intent_gating")) {
                std::lock_guard<std::mutex> lock(g_server_config_mutex);
                const std::string prev_mode = g_server_config.operational_mode;
                if (j.contains("operational_mode") && j["operational_mode"].is_string()) {
                    g_server_config.operational_mode = (j["operational_mode"].get<std::string>() == "agentic") ? "agentic" : "chat";
                    g_server_config.intent_gating = (g_server_config.operational_mode == "chat");
                } else if (j.contains("mode") && j["mode"].is_string()) {
                    g_server_config.operational_mode = (j["mode"].get<std::string>() == "agentic") ? "agentic" : "chat";
                    g_server_config.intent_gating = (g_server_config.operational_mode == "chat");
                }
                if (j.contains("intent_gating") && j["intent_gating"].is_boolean()) {
                    g_server_config.intent_gating = j["intent_gating"].get<bool>();
                    g_server_config.operational_mode = g_server_config.intent_gating ? "chat" : "agentic";
                }
                g_intent_gating = g_server_config.intent_gating;
                if (g_server_config.operational_mode != prev_mode) {
                    g_server_config.apply_active_mode_profile();
                }
            }

            {
                std::lock_guard<std::mutex> lock(g_server_config_mutex);
                auto& prof = g_server_config.active_profile();
                if (j.contains("temperature") && j["temperature"].is_number()) {
                    g_server_config.temperature = j["temperature"].get<float>();
                    prof.temperature = g_server_config.temperature;
                }
                if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number()) {
                    g_server_config.repetition_penalty = j["repetition_penalty"].get<float>();
                    prof.repetition_penalty = g_server_config.repetition_penalty;
                }
                if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
                    g_server_config.reasoning_effort = j["reasoning_effort"].get<std::string>();
                    prof.reasoning_effort = g_server_config.reasoning_effort;
                }
                if (j.contains("thinking_budget") && j["thinking_budget"].is_number_integer()) {
                    g_server_config.thinking_budget = j["thinking_budget"].get<int>();
                    prof.thinking_budget = g_server_config.thinking_budget;
                }
                if (j.contains("thinking_enabled") && j["thinking_enabled"].is_boolean()) {
                    g_server_config.thinking_enabled = j["thinking_enabled"].get<bool>();
                    prof.thinking_enabled = g_server_config.thinking_enabled;
                }
            }

            json active_tools = json::array();
            if (g_enable_tools) {
                active_tools = g_current_active_tools;
                if (j.contains("tools")) {
                    active_tools = j["tools"];
                    if (active_tools.is_array() || active_tools.is_string()) {
                        active_tools = resolve_canonical_tools(active_tools);
                        // Retain discovered MCP tools unless caller explicitly passed an empty array []
                        if (!j["tools"].is_array() || !j["tools"].empty()) {
                            json mcp_tools = moecher::mcp::MCPManager::instance().get_openai_tools_schema();
                            for (const auto& mt : mcp_tools) {
                                active_tools.push_back(mt);
                            }
                        }
                    }
                    bool has_yt = false;
                    if (active_tools.is_array()) {
                        for (const auto& item : active_tools) {
                            if (item.is_string() && item.get<std::string>() == "youtube_search") has_yt = true;
                            else if (item.is_object() && item.contains("function") && item["function"].value("name", "") == "youtube_search") has_yt = true;
                        }
                    }
                    moecher::tooling::g_fast_media_search = has_yt;
                }
            }

            rebuild_system_prefix(engine, base_prompt, active_tools, custom_full_prompt);

            {
                std::lock_guard<std::mutex> lock(g_server_config_mutex);
                if (g_enable_tools && active_tools.is_array()) {
                    g_server_config.active_tools.clear();
                    for (const auto& t : active_tools) {
                        if (t.is_string()) g_server_config.active_tools.push_back(t.get<std::string>());
                        else if (t.is_object() && t.contains("function") && t["function"].contains("name"))
                            g_server_config.active_tools.push_back(t["function"]["name"].get<std::string>());
                    }
                }
            }
            save_server_config("server_config.json");

            json body = {
                {"status", "ok"},
                {"server_instance_id", g_server_instance_id},
                {"tools_enabled", g_enable_tools},
                {"allow_file_write", g_allow_file_write},
                {"allow_host_exec", server_allows_host_exec()},
                {"operational_mode", g_intent_gating ? "chat" : "agentic"},
                {"intent_gating", g_intent_gating},
                {"base_prompt", g_base_system_prompt},
                {"system_prompt", g_current_system_prompt},
                {"active_tools", g_enable_tools ? g_current_active_tools : json::array()},
                {"temperature", g_server_config.temperature},
                {"repetition_penalty", g_server_config.repetition_penalty > 0.0f ? g_server_config.repetition_penalty : 1.00f},
                {"reasoning_effort", g_server_config.reasoning_effort},
                {"thinking_budget", g_server_config.thinking_budget},
                {"thinking_enabled", g_server_config.thinking_enabled},
                {"chat_profile", g_server_config.chat_profile.to_json()},
                {"agentic_profile", g_server_config.agentic_profile.to_json()},
                {"recommended_sampling_chat", engine.get_model_recommended_sampling(false)},
                {"recommended_sampling_agentic", engine.get_model_recommended_sampling(true)},
                {"tokens_count", engine.system_kv_snapshot_.valid ? engine.system_kv_snapshot_.tokens.size() : 0}
            };
            res.set_content(body.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"status", "error"}, {"message", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Options("/api/system/configure", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    auto get_system_resource_telemetry = []() -> json {
        json sys;
        
        // 1. GPU VRAM (CUDA)
        size_t free_vram = 0, total_vram = 0;
        cudaError_t cuda_err = cudaMemGetInfo(&free_vram, &total_vram);
        if (cuda_err == cudaSuccess && total_vram > 0) {
            sys["vram"] = {
                {"free_bytes", free_vram},
                {"total_bytes", total_vram},
                {"used_bytes", total_vram > free_vram ? total_vram - free_vram : 0},
                {"free_gb", (double)free_vram / (1024.0 * 1024.0 * 1024.0)},
                {"total_gb", (double)total_vram / (1024.0 * 1024.0 * 1024.0)},
                {"used_gb", (double)(total_vram > free_vram ? total_vram - free_vram : 0) / (1024.0 * 1024.0 * 1024.0)}
            };
        } else {
            sys["vram"] = {
                {"free_bytes", 0}, {"total_bytes", 0}, {"used_bytes", 0},
                {"free_gb", 0.0}, {"total_gb", 0.0}, {"used_gb", 0.0}
            };
        }

        // 2. System RAM
        size_t ram_total_bytes = 0, ram_available_bytes = 0;
#ifndef _WIN32
        std::ifstream meminfo("/proc/meminfo");
        if (meminfo.is_open()) {
            std::string line;
            size_t total_kb = 0, avail_kb = 0;
            while (std::getline(meminfo, line)) {
                if (line.rfind("MemTotal:", 0) == 0) {
                    sscanf(line.c_str(), "MemTotal: %zu kB", &total_kb);
                } else if (line.rfind("MemAvailable:", 0) == 0) {
                    sscanf(line.c_str(), "MemAvailable: %zu kB", &avail_kb);
                }
            }
            ram_total_bytes = total_kb * 1024;
            ram_available_bytes = avail_kb * 1024;
        }
#else
        MEMORYSTATUSEX memStatus;
        memStatus.dwLength = sizeof(memStatus);
        if (GlobalMemoryStatusEx(&memStatus)) {
            ram_total_bytes = memStatus.ullTotalPhys;
            ram_available_bytes = memStatus.ullAvailPhys;
        }
#endif
        sys["ram"] = {
            {"available_bytes", ram_available_bytes},
            {"total_bytes", ram_total_bytes},
            {"available_gb", (double)ram_available_bytes / (1024.0 * 1024.0 * 1024.0)},
            {"total_gb", (double)ram_total_bytes / (1024.0 * 1024.0 * 1024.0)}
        };

        // 3. SSD / Disk Storage
        size_t storage_available_bytes = 0, storage_total_bytes = 0;
        try {
            auto si = std::filesystem::space(".");
            storage_available_bytes = si.available;
            storage_total_bytes = si.capacity;
        } catch (...) {}
        sys["storage"] = {
            {"available_bytes", storage_available_bytes},
            {"total_bytes", storage_total_bytes},
            {"available_gb", (double)storage_available_bytes / (1024.0 * 1024.0 * 1024.0)},
            {"total_gb", (double)storage_total_bytes / (1024.0 * 1024.0 * 1024.0)}
        };

#if defined(USE_CPU)
        {
            const auto ig = moecher::x86_igpu::X86IntegratedGpu::instance().get_info();
            sys["igpu"] = {
                {"available", ig.available},
                {"active", ig.active},
                {"device_name", ig.device_name},
                {"vendor_name", ig.vendor_name},
                {"driver_version", ig.driver_version},
                {"opencl_version", ig.opencl_version},
                {"compute_units", ig.compute_units},
                {"max_clock_mhz", ig.max_clock_mhz},
                {"unified_memory", ig.unified_memory},
                {"has_intel_subgroups", ig.has_intel_subgroups},
                {"has_dp4a", ig.has_dp4a},
                {"split_ratio", ig.split_ratio},
                {"calibrated_igpu_gops", ig.calibrated_igpu_gops},
                {"calibrated_cpu_gops", ig.calibrated_cpu_gops},
                {"dispatched_calls", ig.dispatched_calls},
                {"dispatched_rows", ig.dispatched_rows},
                {"status_message", ig.status_message}
            };
        }
#endif

        return sys;
    };

    svr.Get("/v1/models", [&engine, get_system_resource_telemetry](const httplib::Request&, httplib::Response& res) {
        std::string model_id = engine.get_model_id();
        std::string display_name = engine.get_model_display_name();
        std::string arch_desc = engine.cfg_.is_nemotron()
            ? "Hybrid Mamba-2 SSM + GQA Attention + Sparse MoE (NVFP4)"
            : (engine.cfg_.is_deepseek_v41()
                ? "Sparse MoE (15,360 Experts) + Single-Pass Mega-mHC (NVFP4)"
                : (engine.cfg_.is_qwen4()
                    ? "Hybrid 30x GDN + 10x QSA Sparse Attention + 256-Expert MoE + PLE + NextN MTP"
                : (engine.cfg_.is_qwen4_exp()
                    ? "Hybrid GDN + Query-Sparse Attention + 256-Expert MoE + 131K PLE N-Gram"
                    : ((engine.cfg_.architecture == ModelArch::QWEN)
                        ? "DeltaNet Linear Attention + MTP Speculative Decoding"
                    : (model_id.find("coder") != std::string::npos
                        ? "MoE Coder (64 Experts)"
                        : "Sparse MoE (11,008 Experts) + MLA Latent Attention")))));
        json sys_res = get_system_resource_telemetry();
        json rec_sampling_chat = engine.get_model_recommended_sampling(/*agentic_mode=*/false);
        json rec_sampling_agentic = engine.get_model_recommended_sampling(/*agentic_mode=*/true);
        json rec_sampling = g_intent_gating ? rec_sampling_chat : rec_sampling_agentic;
        json cloud_rec_chat = {
            {"temperature", 0.70f},
            {"top_p", 0.95f},
            {"repetition_penalty", 1.00f},
            {"reasoning_effort", "medium"},
            {"thinking_budget", 0},
            {"thinking_enabled", true},
            {"anti_loop", false}
        };
        json cloud_rec_agentic = {
            {"temperature", 0.20f},
            {"top_p", 0.95f},
            {"repetition_penalty", 1.00f},
            {"reasoning_effort", "high"},
            {"thinking_budget", 0},
            {"thinking_enabled", true},
            {"anti_loop", false}
        };
        json cloud_rec_active = g_intent_gating ? cloud_rec_chat : cloud_rec_agentic;
        json llm_cfg = moecher::tooling::get_llm_provider_settings();
        std::string active_prov = llm_cfg.value("llm_provider", "local");
        std::string default_sys = engine.get_model_default_system_prompt();

        const bool local_is_moe = !engine.cfg_.is_qwen() && (engine.cfg_.max_n_routed_experts() > 1);
        json model_entry = {
            {"id", model_id},
            {"name", display_name},
            {"display_name", display_name},
            {"provider", "local"},
            {"object", "model"},
            {"owned_by", "moecher"},
            {"architecture", arch_desc},
            {"is_moe", local_is_moe},
            {"n_routed_experts", local_is_moe ? engine.cfg_.max_n_routed_experts() : 0},
            {"max_context_length", engine.cfg_.max_seq_len},
            {"has_vision", engine.supports_vision()},
            {"has_vision_delegate", engine.has_vision_delegate()},
            {"default_system_prompt", default_sys},
            {"recommended_sampling", rec_sampling},
            {"recommended_sampling_chat", rec_sampling_chat},
            {"recommended_sampling_agentic", rec_sampling_agentic},
            {"active", active_prov == "local"},
            {"configured", true},
            {"resources", sys_res}
        };

        std::string g_mod = llm_cfg.value("gemini_model", "gemini-2.5-flash");
        json google_entry = {
            {"id", g_mod},
            {"name", "Google · " + g_mod},
            {"display_name", "Google · " + g_mod},
            {"provider", "google"},
            {"object", "model"},
            {"owned_by", "google"},
            {"architecture", "Hybrid Wrapper: Google Gemini Cloud API + Moecher Local Tools & ZDB"},
            {"is_moe", false},
            {"max_context_length", 1048576},
            {"has_vision", true},
            {"has_vision_delegate", false},
            {"default_system_prompt", default_sys},
            {"recommended_sampling", cloud_rec_active},
            {"recommended_sampling_chat", cloud_rec_chat},
            {"recommended_sampling_agentic", cloud_rec_agentic},
            {"active", (active_prov == "google" || active_prov == "gemini")},
            {"configured", llm_cfg.value("gemini_configured", false)},
            {"resources", sys_res}
        };

        std::string c_mod = llm_cfg.value("claude_model", "claude-sonnet-4-20250514");
        json claude_entry = {
            {"id", c_mod},
            {"name", "Claude · " + c_mod},
            {"display_name", "Claude · " + c_mod},
            {"provider", "claude"},
            {"object", "model"},
            {"owned_by", "anthropic"},
            {"architecture", "Hybrid Wrapper: Anthropic Claude API + Moecher Local Tools & ZDB"},
            {"is_moe", false},
            {"max_context_length", 200000},
            {"has_vision", true},
            {"has_vision_delegate", false},
            {"default_system_prompt", default_sys},
            {"recommended_sampling", cloud_rec_active},
            {"recommended_sampling_chat", cloud_rec_chat},
            {"recommended_sampling_agentic", cloud_rec_agentic},
            {"active", (active_prov == "claude" || active_prov == "anthropic")},
            {"configured", llm_cfg.value("claude_configured", false)},
            {"resources", sys_res}
        };

        std::string o_mod = llm_cfg.value("openai_model", "gpt-4o");
        json openai_entry = {
            {"id", o_mod},
            {"name", "OpenAI · " + o_mod},
            {"display_name", "OpenAI · " + o_mod},
            {"provider", "openai"},
            {"object", "model"},
            {"owned_by", "openai"},
            {"architecture", "Hybrid Wrapper: OpenAI Cloud API + Moecher Local Tools & ZDB"},
            {"is_moe", false},
            {"max_context_length", 128000},
            {"has_vision", true},
            {"has_vision_delegate", false},
            {"default_system_prompt", default_sys},
            {"recommended_sampling", cloud_rec_active},
            {"recommended_sampling_chat", cloud_rec_chat},
            {"recommended_sampling_agentic", cloud_rec_agentic},
            {"active", active_prov == "openai"},
            {"configured", llm_cfg.value("openai_configured", false)},
            {"resources", sys_res}
        };

        json body = {
            {"object", "list"},
            {"data", {model_entry, google_entry, claude_entry, openai_entry}},
            {"local_model", model_entry},
            {"llm_providers", llm_cfg},
            {"recommended_sampling", rec_sampling},
            {"recommended_sampling_chat", rec_sampling_chat},
            {"recommended_sampling_agentic", rec_sampling_agentic},
            {"resources", sys_res}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/api/model", [&engine, get_system_resource_telemetry](const httplib::Request&, httplib::Response& res) {
        std::string model_id = engine.get_model_id();
        std::string display_name = engine.get_model_display_name();
        std::string arch_desc = engine.cfg_.is_nemotron()
            ? "Hybrid Mamba-2 SSM + GQA Attention + Sparse MoE (NVFP4)"
            : (engine.cfg_.is_deepseek_v41()
                ? "Sparse MoE (15,360 Experts) + Single-Pass Mega-mHC (NVFP4)"
                : (engine.cfg_.is_qwen4()
                    ? "Hybrid 30x GDN + 10x QSA Sparse Attention + 256-Expert MoE + PLE + NextN MTP"
                : (engine.cfg_.is_qwen4_exp()
                    ? "Hybrid GDN + Query-Sparse Attention + 256-Expert MoE + 131K PLE N-Gram"
                    : ((engine.cfg_.architecture == ModelArch::QWEN)
                        ? "DeltaNet Linear Attention + MTP Speculative Decoding"
                    : (model_id.find("coder") != std::string::npos
                        ? "MoE Coder (64 Experts)"
                        : "Sparse MoE (11,008 Experts) + MLA Latent Attention")))));
        json sys_res = get_system_resource_telemetry();
        json rec_sampling_chat = engine.get_model_recommended_sampling(/*agentic_mode=*/false);
        json rec_sampling_agentic = engine.get_model_recommended_sampling(/*agentic_mode=*/true);
        json rec_sampling = g_intent_gating ? rec_sampling_chat : rec_sampling_agentic;
        json llm_cfg = moecher::tooling::get_llm_provider_settings();
        json body = {
            {"id", model_id},
            {"name", display_name},
            {"display_name", display_name},
            {"architecture", arch_desc},
            {"max_context_length", engine.cfg_.max_seq_len},
            {"vocab_size", engine.cfg_.vocab_size},
            {"max_tool_rounds", g_max_tool_rounds},
            {"has_vision", engine.supports_vision()},
            {"has_vision_delegate", engine.has_vision_delegate()},
            {"default_system_prompt", engine.get_model_default_system_prompt()},
            {"recommended_sampling", rec_sampling},
            {"recommended_sampling_chat", rec_sampling_chat},
            {"recommended_sampling_agentic", rec_sampling_agentic},
            {"active", true},
            {"llm_providers", llm_cfg},
            {"resources", sys_res},
            {"kv_cache", engine.generate_kv_cache_status_json()}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/api/system/resources", [get_system_resource_telemetry](const httplib::Request&, httplib::Response& res) {
        json sys_res = get_system_resource_telemetry();
        res.set_content(sys_res.dump(), "application/json");
    });

    // Expert Specialization & Profile endpoints
    svr.Get("/v1/experts/profile", [&engine](const httplib::Request&, httplib::Response& res) {
        json profile = engine.generate_expert_profile_json();
        profile["is_moe"] = !engine.cfg_.is_qwen() && (engine.cfg_.max_n_routed_experts() > 1);
        res.set_content(profile.dump(), "application/json");
    });
    svr.Get("/v1/experts/stats", [&engine](const httplib::Request&, httplib::Response& res) {
        json profile = engine.generate_expert_profile_json();
        profile["is_moe"] = !engine.cfg_.is_qwen() && (engine.cfg_.max_n_routed_experts() > 1);
        res.set_content(profile.dump(), "application/json");
    });


    // ── Zero Decode Bypass (ZDB) Endpoints ───────────────────────────────────
    auto handle_decide_request = [&engine](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");

        auto busy_guard = std::make_shared<EngineBusyGuard>();
        if (!busy_guard->is_locked()) {
            res.status = 429;
            res.set_content("{\"error\":\"Engine is currently busy processing another request.\"}", "application/json");
            return;
        }

        json request;
        try { request = json::parse(req.body); }
        catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"Invalid JSON\"}", "application/json");
            return;
        }

        std::vector<std::string> choices;
        if (request.contains("choices") && request["choices"].is_array()) {
            for (const auto& c : request["choices"]) {
                if (c.is_string()) choices.push_back(c.get<std::string>());
            }
        } else if (request.contains("decision_choices") && request["decision_choices"].is_array()) {
            for (const auto& c : request["decision_choices"]) {
                if (c.is_string()) choices.push_back(c.get<std::string>());
            }
        }

        if (choices.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"Missing or empty 'choices' array for Zero Decode Bypass\"}", "application/json");
            return;
        }

        float temperature = request.value("temperature", 1.0f);
        std::string format = request.value("format", "json");
        bool bypass_prefix_cache = request.value("bypass_prefix_cache", false);
        bool auto_fallback = request.value("auto_fallback", false);
        float min_confidence = request.value("min_confidence", 0.70f);
        float max_top1_gap = request.value("max_top1_gap", 1.5f);

        std::vector<int> prompt;
        if (request.contains("messages") && request["messages"].is_array()) {
            prompt = engine.apply_chat_template(request["messages"], /*enable_thinking=*/false, /*reasoning_effort=*/"none", json());
        } else if (request.contains("prompt") && request["prompt"].is_string()) {
            prompt = engine.tokenizer_.encode(request["prompt"].get<std::string>());
        }

        if (prompt.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"Missing or empty 'messages' or 'prompt'\"}", "application/json");
            return;
        }

        std::lock_guard<std::mutex> lock(g_engine_mutex);
        auto result = engine.execute_zero_decode_bypass(prompt, choices, temperature, format, bypass_prefix_cache, min_confidence, max_top1_gap);

        if (auto_fallback && !result.gate_passed) {
            LOG_INFO("[ZDB-Arbiter] /v1/decide: Gate REJECTED System 1 fast path (top1_gap=%.2f, conf=%.2f [min=%.2f]). Falling back to System 2 decode...",
                     result.top1_gap, result.confidence, min_confidence);
            std::string sys2_text = engine.generate(prompt, 512, temperature);
            while (!sys2_text.empty() && (sys2_text.front() == ' ' || sys2_text.front() == '\n' || sys2_text.front() == '\r')) sys2_text.erase(0, 1);
            while (!sys2_text.empty() && (sys2_text.back() == ' ' || sys2_text.back() == '\n' || sys2_text.back() == '\r')) sys2_text.pop_back();

            std::string matched_choice = result.winning_choice;
            for (const auto& ch : choices) {
                if (sys2_text.find(ch) != std::string::npos) {
                    matched_choice = ch;
                    break;
                }
            }

            if (format == "text" || format == "choice") {
                res.set_content(matched_choice, "text/plain");
            } else {
                json out_json = moecher::zdb::build_zdb_fallback_response_json(result, matched_choice, sys2_text, engine.completion_token_count_);
                res.set_content(out_json.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            }
            return;
        }

        if (format == "text" || format == "choice") {
            res.set_content(result.rendered_output, "text/plain");
        } else {
            res.set_content(result.rendered_output, "application/json");
        }
    };

    svr.Post("/v1/decide", handle_decide_request);
    svr.Post("/v1/classify", handle_decide_request);
    svr.Options("/v1/decide", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });
    svr.Options("/v1/classify", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // Chat completions
    svr.Post("/v1/chat/completions",
        [&engine, default_thinking_budget](const httplib::Request& req, httplib::Response& res) {
            const bool is_verified_internal_bg_job =
                (req.get_header_value("X-Moecher-Background-Job") == "1") &&
                moecher::tooling::constant_time_equals(
                    req.get_header_value("X-Moecher-CSRF"),
                    moecher::tooling::get_or_init_csrf_token());
            const std::string bg_run_id = is_verified_internal_bg_job ? req.get_header_value("X-Moecher-Run-Id") : "";
            const std::string bg_agent_id = is_verified_internal_bg_job ? req.get_header_value("X-Moecher-Agent-Id") : "";
            const std::string bg_agent_title = is_verified_internal_bg_job ? req.get_header_value("X-Moecher-Agent-Title") : "";
            auto busy_guard = std::make_shared<EngineBusyGuard>(!is_verified_internal_bg_job);
            if (!busy_guard->is_locked()) {
                LOG_WARN("Rejecting /v1/chat/completions: engine is currently busy processing another request");
                res.status = 429;
                res.set_content("{\"error\":{\"message\":\"Engine is currently busy processing another request. Please wait.\",\"type\":\"busy\",\"code\":429}}", "application/json");
                return;
            }

            g_stop_requested.store(false);
            auto start = std::chrono::steady_clock::now();

            json request;
            try { request = json::parse(req.body); }
            catch (...) {
                res.status = 400;
                res.set_content("{\"error\":\"Invalid JSON\"}", "application/json");
                return;
            }

            // Capture and propagate active client browser context (User-Agent, Accept-Language, Client Hints, Cookies)
            std::string client_ua = req.get_header_value("X-Client-User-Agent");
            if (client_ua.empty()) client_ua = req.get_header_value("User-Agent");
            if (client_ua.empty() && request.contains("client_context") && request["client_context"].contains("user_agent")) {
                client_ua = request["client_context"].value("user_agent", "");
            }

            std::string client_lang = req.get_header_value("X-Client-Accept-Language");
            if (client_lang.empty()) client_lang = req.get_header_value("Accept-Language");
            if (client_lang.empty() && request.contains("client_context") && request["client_context"].contains("languages")) {
                client_lang = request["client_context"].value("languages", "");
            }

            std::string client_sec_ua = req.get_header_value("Sec-Ch-Ua");
            if (client_sec_ua.empty() && request.contains("client_context") && request["client_context"].contains("sec_ch_ua")) {
                client_sec_ua = request["client_context"].value("sec_ch_ua", "");
            }

            std::string client_sec_mobile = req.get_header_value("Sec-Ch-Ua-Mobile");
            if (client_sec_mobile.empty() && request.contains("client_context") && request["client_context"].contains("mobile")) {
                client_sec_mobile = request["client_context"].value("mobile", "");
            }

            std::string client_sec_platform = req.get_header_value("Sec-Ch-Ua-Platform");
            if (client_sec_platform.empty() && request.contains("client_context") && request["client_context"].contains("platform")) {
                client_sec_platform = request["client_context"].value("platform", "");
            }

            std::string client_cookies = req.get_header_value("X-Client-Cookie");
            if (client_cookies.empty()) client_cookies = req.get_header_value("Cookie");
            if (client_cookies.empty() && request.contains("client_context") && request["client_context"].contains("cookies")) {
                client_cookies = request["client_context"].value("cookies", "");
            }

            if (!client_ua.empty() || !client_cookies.empty()) {
                moecher::tooling::set_client_browser_context(client_ua, client_lang, client_sec_ua, client_sec_mobile, client_sec_platform, client_cookies);
            }

            // Log request
            LOG_INFO("REQUEST: %s", req.body.c_str());
            {
                static std::mutex s_log_mutex;
                std::lock_guard<std::mutex> log_lock(s_log_mutex);
                std::ofstream log_file("client_request.log", std::ios::app);
                if (log_file.is_open()) {
                    auto now = std::chrono::system_clock::now();
                    std::time_t t = std::chrono::system_clock::to_time_t(now);
                    char time_buf[64];
                    std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", std::localtime(&t));
                    log_file << "[" << time_buf << "] " << req.body << std::endl;
                }
            }

            auto& messages = request["messages"];
            bool prelim_intent_gating = g_intent_gating;
            if (request.contains("mode") && request["mode"].is_string()) {
                prelim_intent_gating = (request["mode"].get<std::string>() == "chat");
            } else if (request.contains("operational_mode") && request["operational_mode"].is_string()) {
                prelim_intent_gating = (request["operational_mode"].get<std::string>() == "chat");
            } else if (request.contains("intent_gating") && request["intent_gating"].is_boolean()) {
                prelim_intent_gating = request["intent_gating"].get<bool>();
            }
            const bool req_agentic_profile = !prelim_intent_gating;
            nlohmann::json rec = engine.get_model_recommended_sampling(req_agentic_profile);
            const ModeSamplingProfile active_prof = req_agentic_profile ? g_server_config.agentic_profile : g_server_config.chat_profile;
            float default_temp = (active_prof.temperature >= 0.0f)
                ? active_prof.temperature
                : rec.value("temperature", engine.cfg_.default_temperature >= 0.0f ? engine.cfg_.default_temperature : 0.6f);
            float temperature = request.value("temperature", default_temp);
            float default_top_p = rec.value("top_p", (engine.cfg_.default_top_p > 0.0f) ? engine.cfg_.default_top_p : 0.95f);
            float top_p = request.value("top_p", default_top_p);
            float default_min_p = rec.value("min_p", (engine.cfg_.default_min_p >= 0.0f) ? engine.cfg_.default_min_p : (engine.cfg_.is_deepseek() ? 0.0f : 0.05f));
            float min_p = request.value("min_p", default_min_p);
            int default_top_k = rec.value("top_k", (engine.cfg_.default_top_k > 0) ? engine.cfg_.default_top_k : 1024);
            if (default_top_k <= 0) default_top_k = 1024;
            int top_k = request.value("top_k", default_top_k);
            if (top_k <= 0) top_k = 1024;
            int max_tokens = request.value("max_tokens", 0);
            bool stream = request.value("stream", false);
            float default_rep = (temperature <= 0.0f) ? 1.00f :
                (active_prof.repetition_penalty > 0.0f ? active_prof.repetition_penalty :
                rec.value("repetition_penalty", engine.cfg_.default_repetition_penalty > 0.0f ? engine.cfg_.default_repetition_penalty : 1.00f));
            float repetition_penalty = request.value("repetition_penalty", default_rep);
            const bool has_explicit_presence = request.contains("presence_penalty") && !request["presence_penalty"].is_null();
            float presence_penalty = has_explicit_presence
                ? request.value("presence_penalty", 0.0f)
                : (active_prof.presence_penalty >= 0.0f ? active_prof.presence_penalty : -1.0f);
            float frequency_penalty = request.value("frequency_penalty", 0.0f);
            if (!engine.cfg_.is_qwen4() && repetition_penalty <= 1.0f && ((presence_penalty > 0.0f) || frequency_penalty > 0.0f)) {
                repetition_penalty = 1.0f + std::max(std::max(0.0f, presence_penalty), frequency_penalty) * 0.1f;
            }
            std::vector<std::string> stop_words;
            if (request.contains("stop")) {
                if (request["stop"].is_string()) {
                    std::string s = request["stop"].get<std::string>();
                    if (!s.empty()) stop_words.push_back(s);
                } else if (request["stop"].is_array()) {
                    for (const auto& item : request["stop"]) {
                        if (item.is_string()) {
                            std::string s = item.get<std::string>();
                            if (!s.empty()) stop_words.push_back(s);
                        }
                    }
                }
            }
            if (messages.is_array() && !messages.empty() && messages[0].value("role", "") == "system") {
                std::string sys_txt = messages[0].value("content", "");
                if (sys_txt.empty()) {
                    messages.erase(0);
                }
            }
            std::string default_effort = !active_prof.reasoning_effort.empty()
                ? active_prof.reasoning_effort
                : rec.value("reasoning_effort", !engine.cfg_.default_reasoning_effort.empty() ? engine.cfg_.default_reasoning_effort : std::string("high"));
            std::string reasoning_effort = request.value("reasoning_effort", default_effort);
            bool enable_thinking = true;
            int max_thinking_tokens = default_thinking_budget;

            json tools = json::array();
            if (g_enable_tools) {
                if (request.contains("tools")) {
                    if (request["tools"].is_array()) {
                        tools = resolve_canonical_tools(request["tools"]);
                    } else if (request["tools"].is_string()) {
                        tools = resolve_canonical_tools(request["tools"]);
                    }
                    // If the request explicitly passed an empty array "tools": [], honor it (user disabled all tools)
                    if (!request["tools"].is_array() || !request["tools"].empty()) {
                        json mcp_tools = moecher::mcp::MCPManager::instance().get_openai_tools_schema();
                        for (const auto& mt : mcp_tools) {
                            tools.push_back(mt);
                        }
                    }
                } else if (request.contains("enable_tools") && request["enable_tools"].is_boolean()) {
                    if (request["enable_tools"].get<bool>()) {
                        tools = resolve_canonical_tools("default");
                        json mcp_tools = moecher::mcp::MCPManager::instance().get_openai_tools_schema();
                        for (const auto& mt : mcp_tools) {
                            tools.push_back(mt);
                        }
                    }
                } else {
                    // Fallback to active tools configured via /api/system/configure
                    tools = g_current_active_tools;
                }
            }

            const bool disable_security_audit_auto = request.value("disable_security_audit_auto", false);
            const bool explicit_empty_tools = (request.contains("tools") && request["tools"].is_array() && request["tools"].empty());
            bool is_security_audit_turn = false;

            if (!disable_security_audit_auto && g_enable_tools && messages.is_array() && !messages.empty()) {
                auto is_synthetic_helper_msg = [](const std::string& s) -> bool {
                    return s.rfind("Continue writing your response directly", 0) == 0 ||
                           s.rfind("Please synthesize and provide your comprehensive findings", 0) == 0 ||
                           s.rfind("[Citation & Snippet Verification Gate", 0) == 0 ||
                           s.rfind("[Mandatory Pre-Report Verification", 0) == 0 ||
                           s.rfind("[Context Window Limit Reached", 0) == 0 ||
                           s.rfind("[Audit Continuation", 0) == 0 ||
                           s.rfind("Please provide the answer directly", 0) == 0 ||
                           s.rfind("Please provide the complete answer", 0) == 0;
                };

                // Deterministically inject <security_audit_protocol> on V1 security-audit user messages (skip V2 <audit_slice> prompts which carry their own slice protocol)
                const bool compact_audit_proto = (engine.cfg_.max_seq_len <= 20480);
                for (size_t mi = 0; mi < messages.size(); ++mi) {
                    if (messages[mi].value("role", "") != "user") continue;
                    std::string u_txt = get_message_content_string(messages[mi]);
                    if (is_synthetic_helper_msg(u_txt)) continue;
                    if (u_txt.find("<audit_slice") != std::string::npos || u_txt.rfind("[MANDATORY SLICE ", 0) == 0) continue;
                    if (is_security_audit_intent(u_txt)) {
                        if (u_txt.find("<security_audit_protocol>") == std::string::npos && messages[mi]["content"].is_string()) {
                            messages[mi]["content"] = get_security_audit_protocol_prompt(compact_audit_proto) + "\n\nUser Request:\n" + u_txt;
                        }
                    }
                }

                // Check whether the latest real conversational user turn is a security/OPSEC audit
                for (int mi = (int)messages.size() - 1; mi >= 0; --mi) {
                    if (messages[mi].value("role", "") != "user") continue;
                    std::string u_txt = get_message_content_string(messages[mi]);
                    if (is_synthetic_helper_msg(u_txt)) continue;
                    is_security_audit_turn = is_security_audit_intent(u_txt);
                    break;
                }
            }

            bool enable_intent_gating = g_intent_gating;
            if (request.contains("mode") && request["mode"].is_string()) {
                enable_intent_gating = (request["mode"].get<std::string>() == "chat");
            } else if (request.contains("operational_mode") && request["operational_mode"].is_string()) {
                enable_intent_gating = (request["operational_mode"].get<std::string>() == "chat");
            } else if (request.contains("intent_gating") && request["intent_gating"].is_boolean()) {
                enable_intent_gating = request["intent_gating"].get<bool>();
            }

            if (is_security_audit_turn && g_enable_tools && !explicit_empty_tools) {
                // Auto-promote security & OPSEC audits to full Agentic mode so tools are active and match the pinned System KV Snapshot
                enable_intent_gating = false;
                if (tools.empty()) {
                    tools = !g_current_active_tools.empty() ? g_current_active_tools : resolve_canonical_tools("default");
                }
            }

            auto extract_raw_user_request = [&](const json& msgs) -> std::string {
                if (!msgs.is_array()) return "";
                for (int i = (int)msgs.size() - 1; i >= 0; --i) {
                    if (msgs[i].value("role", "") != "user") continue;
                    std::string s = get_message_content_string(msgs[i]);
                    if (s.rfind("Continue writing your response directly", 0) == 0 ||
                        s.rfind("Please synthesize and provide your comprehensive findings", 0) == 0 ||
                        s.rfind("[Citation & Snippet Verification Gate", 0) == 0 ||
                        s.rfind("[Mandatory Pre-Report Verification", 0) == 0 ||
                        s.rfind("[Context Window Limit Reached", 0) == 0 ||
                        s.rfind("[Audit Continuation", 0) == 0 ||
                        s.rfind("Please provide the answer directly", 0) == 0 ||
                        s.rfind("Please provide the complete answer", 0) == 0) {
                        continue;
                    }
                    const std::string marker = "\n\nUser Request:\n";
                    size_t mpos = s.find(marker);
                    if (mpos != std::string::npos) {
                        s = s.substr(mpos + marker.size());
                    }
                    return s;
                }
                return "";
            };

            bool is_v2_audit_slice_turn = false;
            if (messages.is_array()) {
                for (const auto& m : messages) {
                    if (m.value("role", "") != "user") continue;
                    std::string ut = get_message_content_string(m);
                    if (ut.find("<audit_slice") != std::string::npos || ut.rfind("[MANDATORY SLICE ", 0) == 0) {
                        is_v2_audit_slice_turn = true;
                        break;
                    }
                }
            }

            bool has_file_intent = false;
            if (!enable_intent_gating) {
                if (is_v2_audit_slice_turn) {
                    has_file_intent = false;
                    LOG_INFO("[Operational Mode: Agentic] V2 Security Audit Slice active (read-only repo guard: explicit_file_write_intent=false).");
                } else if (is_security_audit_turn) {
                    // Keep tools schema identical to pinned System KV Snapshot (<0.1ms prefix hit),
                    // while converting unrequested write_file/edit_file report dumps into chat Markdown!
                    std::string raw_audit_user_req = extract_raw_user_request(messages);
                    has_file_intent = user_prompt_requests_filesystem_write(raw_audit_user_req);
                    LOG_INFO("[Operational Mode: Agentic] Security audit active (explicit_file_write_intent=%s).",
                             has_file_intent ? "true" : "false");
                } else {
                    // Agentic mode: intent verification is bypassed; tools are unconditionally active
                    has_file_intent = true;
                    LOG_INFO("[Operational Mode: Agentic] Dynamic intent gating bypassed. write_file/edit_file tools active.");
                }
            } else if (g_enable_tools && tools.is_array() && !tools.empty()) {
                std::string latest_user_prompt = extract_raw_user_request(messages);
                has_file_intent = user_prompt_requests_filesystem_write(latest_user_prompt);
                if (!has_file_intent) {
                    json filtered_tools = json::array();
                    bool removed_any = false;
                    for (const auto& t : tools) {
                        std::string tname = "";
                        if (t.contains("function") && t["function"].contains("name")) {
                            tname = t["function"]["name"].get<std::string>();
                        } else if (t.contains("name")) {
                            tname = t["name"].get<std::string>();
                        }
                        if (tname == "write_file" || tname == "edit_file" || tname == "inspect_live_preview") {
                            removed_any = true;
                            continue; // Withhold filesystem/preview modification & probe tools unless explicitly requested
                        }
                        filtered_tools.push_back(t);
                    }
                    if (removed_any) {
                        LOG_INFO("[Tool Intent Arbiter] User prompt does not request filesystem/file creation ('%s'). Dynamic tool gating withheld write_file/edit_file (tools: %zu -> %zu).",
                                 (latest_user_prompt.size() > 60 ? latest_user_prompt.substr(0, 60) + "..." : latest_user_prompt).c_str(),
                                 tools.size(), filtered_tools.size());
                        tools = filtered_tools;
                    }
                } else {
                    LOG_INFO("[Tool Intent Arbiter] Explicit filesystem/file write intent detected in user prompt ('%s'). write_file/edit_file tools active.",
                             (latest_user_prompt.size() > 60 ? latest_user_prompt.substr(0, 60) + "..." : latest_user_prompt).c_str());
                }
            }

            if (request.contains("enable_thinking") && request["enable_thinking"].is_boolean()) {
                enable_thinking = request["enable_thinking"].get<bool>();
            }

            engine.enable_tree_mtp_ = engine.default_enable_tree_mtp_;
            engine.tree_nodes_ = engine.default_tree_nodes_;
            engine.enable_mtp_ = engine.default_enable_mtp_;
            engine.mtp_k_ = engine.default_mtp_k_;
            engine.enable_spec_ = engine.default_enable_spec_;
            engine.enable_pld_ = engine.default_enable_pld_;
            if (request.contains("enable_spec") && request["enable_spec"].is_boolean()) {
                engine.enable_spec_ = request["enable_spec"].get<bool>();
            }
            if (request.contains("enable_mtp") && request["enable_mtp"].is_boolean()) {
                engine.enable_mtp_ = request["enable_mtp"].get<bool>();
            } else if (request.contains("mtp") && request["mtp"].is_boolean()) {
                engine.enable_mtp_ = request["mtp"].get<bool>();
            }
            if (request.contains("enable_pld") && request["enable_pld"].is_boolean()) {
                engine.enable_pld_ = request["enable_pld"].get<bool>();
            } else if (request.contains("pld") && request["pld"].is_boolean()) {
                engine.enable_pld_ = request["pld"].get<bool>();
            }
            if (request.contains("mtp_k") && request["mtp_k"].is_number_integer()) {
                int req_k = request["mtp_k"].get<int>();
                engine.mtp_k_ = (req_k > 0) ? std::clamp(req_k, 1, 8) : engine.default_mtp_k_;
            }
            if (request.contains("tree_mtp") && request["tree_mtp"].is_boolean()) {
                engine.enable_tree_mtp_ = request["tree_mtp"].get<bool>();
            } else if (request.contains("enable_tree_mtp") && request["enable_tree_mtp"].is_boolean()) {
                engine.enable_tree_mtp_ = request["enable_tree_mtp"].get<bool>();
            }
            if (request.contains("tree_nodes") && request["tree_nodes"].is_number_integer()) {
                engine.tree_nodes_ = std::clamp(request["tree_nodes"].get<int>(), 1, 4);
            } else if (request.contains("tree_branches") && request["tree_branches"].is_number_integer()) {
                engine.tree_nodes_ = std::clamp(request["tree_branches"].get<int>(), 1, 4);
            }

            engine.enable_anti_loop_ = engine.default_enable_anti_loop_;
            if (request.contains("enable_anti_loop") && request["enable_anti_loop"].is_boolean()) {
                engine.enable_anti_loop_ = request["enable_anti_loop"].get<bool>();
            } else if (request.contains("anti_loop") && request["anti_loop"].is_boolean()) {
                engine.enable_anti_loop_ = request["anti_loop"].get<bool>();
            }
            engine.enable_cpu_experts_ = engine.default_enable_cpu_experts_;
            if (request.contains("enable_cpu_experts") && request["enable_cpu_experts"].is_boolean()) {
                engine.enable_cpu_experts_ = request["enable_cpu_experts"].get<bool>();
            } else if (request.contains("cpu_experts") && request["cpu_experts"].is_boolean()) {
                engine.enable_cpu_experts_ = request["cpu_experts"].get<bool>();
            }
            if (false) {
            }

            if (reasoning_effort == "none" || reasoning_effort == "off" || reasoning_effort == "disabled") {
                enable_thinking = false;
                max_thinking_tokens = 0;
            }

            if (request.contains("thinking")) {
                if (request["thinking"].is_boolean()) {
                    enable_thinking = request["thinking"].get<bool>();
                    if (!enable_thinking) max_thinking_tokens = 0;
                } else if (request["thinking"].is_object()) {
                    if (request["thinking"].contains("type") && request["thinking"]["type"] == "disabled") {
                        enable_thinking = false;
                        max_thinking_tokens = 0;
                    }
                    if (enable_thinking && request["thinking"].contains("budget_tokens") && request["thinking"]["budget_tokens"].is_number_integer()) {
                        max_thinking_tokens = std::max(0, request["thinking"]["budget_tokens"].get<int>());
                    }
                }
            }
            if (request.contains("chat_template_kwargs") && request["chat_template_kwargs"].is_object()) {
                if (request["chat_template_kwargs"].contains("thinking") && request["chat_template_kwargs"]["thinking"].is_boolean()) {
                    enable_thinking = request["chat_template_kwargs"]["thinking"].get<bool>();
                    if (!enable_thinking) max_thinking_tokens = 0;
                } else if (request["chat_template_kwargs"].contains("enable_thinking") && request["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
                    enable_thinking = request["chat_template_kwargs"]["enable_thinking"].get<bool>();
                    if (!enable_thinking) max_thinking_tokens = 0;
                }
            }
            if (enable_thinking && request.contains("max_thinking_tokens") && request["max_thinking_tokens"].is_number_integer()) {
                max_thinking_tokens = std::max(0, request["max_thinking_tokens"].get<int>());
            }
            if (enable_thinking && request.contains("thinking_budget") && request["thinking_budget"].is_number_integer()) {
                max_thinking_tokens = std::max(0, request["thinking_budget"].get<int>());
            }

            if (reasoning_effort == "none" || reasoning_effort == "off" || !enable_thinking) {
                enable_thinking = false;
                max_thinking_tokens = 0;
                reasoning_effort = "none";
            }

            std::string ext_provider = "local";
            std::string ext_model_id = engine.get_model_id();
            bool is_external_provider = moecher::tooling::resolve_external_provider_for_model(
                request.value("model", ""),
                request.value("llm_provider", ""),
                engine.get_model_id(),
                ext_provider,
                ext_model_id
            );

            bool req_has_image = false;
            if (messages.is_array()) {
                for (const auto& msg : messages) {
                    if (message_has_image(msg)) { req_has_image = true; break; }
                }
            }
            bool had_image_originally = req_has_image;

            if (!is_external_provider && engine.has_vision_delegate() && req_has_image && messages.is_array()) {
                std::lock_guard<std::mutex> lock(g_engine_mutex);
                for (size_t msg_idx = 0; msg_idx < messages.size(); ++msg_idx) {
                    auto& msg = messages[msg_idx];
                    if (message_has_image(msg)) {
                        std::string cur_text = get_message_content_string(msg);
                        bool already_has_perception = (cur_text.find("<visual_perception>") != std::string::npos);
                        bool is_historical_turn = (msg_idx + 1 < messages.size() && messages[msg_idx + 1].value("role", "") == "assistant");

                        if (!already_has_perception && !is_historical_turn) {
                            std::string img_b64 = extract_image_b64_from_message(msg);
                            if (!img_b64.empty()) {
                                LOG_INFO("[Vision Delegation] Delegating visual perception (%zu b64 bytes) to Qwen2.5-VL...", img_b64.size());
                                std::string perception = engine.describe_image(img_b64, cur_text);
                                if (!perception.empty()) {
                                    if (cur_text.empty()) {
                                        cur_text = "Please describe the image in detail.";
                                    }
                                    msg["content"] = "[Visual Perception Subsystem Analysis]:\n<visual_perception>\n" + perception + "\n</visual_perception>\n\nBased on the visual observation above, answer the user request:\n" + cur_text;
                                    if (msg.contains("image")) msg.erase("image");
                                    if (msg.contains("image_url")) msg.erase("image_url");
                                    LOG_INFO("[Vision Delegation] Injected perception (%zu chars)", perception.size());
                                }
                            }
                        } else {
                            // Historical message or already processed: strip raw image to prevent re-delegation and save memory/context
                            if (!cur_text.empty()) {
                                msg["content"] = cur_text;
                            }
                            if (msg.contains("image")) msg.erase("image");
                            if (msg.contains("image_url")) msg.erase("image_url");
                        }
                    }
                }
                // If a new image was analyzed in this turn, clean bulky <visual_perception> blocks
                // from prior historical turns to prevent earlier image context from competing with or
                // cross-contaminating the current turn's visual perception.
                if (had_image_originally) {
                    for (size_t msg_idx = 0; msg_idx + 1 < messages.size(); ++msg_idx) {
                        std::string prior_text = get_message_content_string(messages[msg_idx]);
                        if (prior_text.find("<visual_perception>") != std::string::npos) {
                            size_t vp_start = prior_text.find("<visual_perception>");
                            size_t vp_end = prior_text.find("</visual_perception>");
                            if (vp_start != std::string::npos && vp_end != std::string::npos) {
                                vp_end += 20; // length of </visual_perception>
                                std::string marker = "answer the user request:\n";
                                size_t q_pos = prior_text.find(marker, vp_end);
                                std::string user_q = "";
                                if (q_pos != std::string::npos) {
                                    user_q = prior_text.substr(q_pos + marker.size());
                                }
                                messages[msg_idx]["content"] = "[User attached an image in prior turn]\n" + (user_q.empty() ? "" : user_q);
                            }
                        }
                    }
                }
                // Re-evaluate req_has_image now that delegated images are in text format
                req_has_image = false;
                for (const auto& msg : messages) {
                    if (message_has_image(msg)) { req_has_image = true; break; }
                }
            }

            if (!is_external_provider && !engine.cfg_.is_qwen4() && (req_has_image || had_image_originally) && !request.contains("enable_thinking") && !request.contains("thinking") && !request.contains("reasoning_effort")) {
                enable_thinking = false;
                max_thinking_tokens = 0;
            }
            if (!is_external_provider && (req_has_image || had_image_originally) && !request.contains("tools")) {
                tools = json();
            }

            // Multimodal Tool Intent Arbiter: when the active user turn directly attaches an image
            // and does NOT mention URLs, web search, or workspace files, withhold fetch_url/web_search/fs tools
            // (in both Chat and Agentic modes) so Vision models never stall on fetch_url("placeholder") or minnie_express("think") preambles.
            if (!is_security_audit_turn && tools.is_array() && !tools.empty() && messages.is_array()) {
                bool current_turn_has_image = false;
                for (int mi = (int)messages.size() - 1; mi >= 0; --mi) {
                    std::string mrole = messages[mi].value("role", "");
                    if (mrole == "tool" || mrole == "function") continue;
                    if (mrole == "assistant" && messages[mi].contains("tool_calls")) continue;
                    if (mrole == "user") {
                        std::string mtxt = get_message_content_string(messages[mi]);
                        current_turn_has_image = message_has_image(messages[mi]) || (mtxt.find("<visual_perception>") != std::string::npos);
                        break;
                    }
                    break;
                }
                if (current_turn_has_image) {
                    std::string raw_up = extract_raw_user_request(messages);
                    bool explicit_fs_write = user_prompt_requests_filesystem_write(raw_up);
                    std::string lower_up = raw_up;
                    for (char& ch : lower_up) ch = (char)std::tolower((unsigned char)ch);
                    bool wants_url_or_web =
                        (lower_up.find("http://") != std::string::npos || lower_up.find("https://") != std::string::npos ||
                         lower_up.find("www.") != std::string::npos || lower_up.find("search") != std::string::npos ||
                         lower_up.find("google") != std::string::npos || lower_up.find("youtube") != std::string::npos ||
                         lower_up.find("online") != std::string::npos || lower_up.find("internet") != std::string::npos ||
                         lower_up.find("cerca") != std::string::npos || lower_up.find("price") != std::string::npos ||
                         lower_up.find("prezzo") != std::string::npos || lower_up.find("news") != std::string::npos);
                    bool has_active_workspace_session = false;
                    for (const auto& hm : messages) {
                        if (hm.value("role", "") == "assistant" && hm.contains("tool_calls") && hm["tool_calls"].is_array()) {
                            for (const auto& htc : hm["tool_calls"]) {
                                std::string hfn = htc.value("function", json::object()).value("name", "");
                                if (hfn == "write_file" || hfn == "edit_file" || hfn == "read_file" ||
                                    hfn == "search_files" || hfn == "list_directory" || hfn == "inspect_live_preview" ||
                                    hfn == "execute_command") {
                                    has_active_workspace_session = true;
                                    break;
                                }
                            }
                        }
                        if (has_active_workspace_session) break;
                    }
                    bool wants_local_fs =
                        (has_active_workspace_session || explicit_fs_write || lower_up.find("read_file") != std::string::npos ||
                         lower_up.find("workspace") != std::string::npos || lower_up.find("repository") != std::string::npos ||
                         lower_up.find("codebase") != std::string::npos || lower_up.find("execute_command") != std::string::npos ||
                         lower_up.find("terminal") != std::string::npos);
                    bool wants_3d =
                        (lower_up.find("3d") != std::string::npos || lower_up.find("three.js") != std::string::npos ||
                         lower_up.find("threejs") != std::string::npos || lower_up.find("createmodel") != std::string::npos ||
                         lower_up.find("mesh") != std::string::npos || lower_up.find("gltf") != std::string::npos ||
                         lower_up.find("glb") != std::string::npos);
                    if (wants_3d && !wants_url_or_web && !wants_local_fs) {
                        // Image-to-3D turn (Chat or Agentic): keep ONLY create_3d_model so Round 1 never stops early on minnie_express("think") or fetch_url!
                        json vision_3d_tools = json::array();
                        for (const auto& t : tools) {
                            std::string tname = t.contains("function") ? t["function"].value("name", "") : (t.is_string() ? t.get<std::string>() : t.value("name", ""));
                            if (tname == "create_3d_model" || tname == "model_3d") {
                                vision_3d_tools.push_back(t);
                            }
                        }
                        if (vision_3d_tools.size() != tools.size()) {
                            LOG_INFO("[Tool Intent Arbiter] Multimodal 3D reconstruction turn: focused tools (%zu -> %zu).",
                                     tools.size(), vision_3d_tools.size());
                            tools = vision_3d_tools;
                        }
                    } else if (enable_intent_gating && !wants_url_or_web && !wants_local_fs) {
                        json vision_tools = json::array();
                        for (const auto& t : tools) {
                            std::string tname = t.contains("function") ? t["function"].value("name", "") : (t.is_string() ? t.get<std::string>() : t.value("name", ""));
                            if (tname == "minnie_express") {
                                vision_tools.push_back(t);
                            }
                        }
                        if (vision_tools.size() != tools.size()) {
                            LOG_INFO("[Tool Intent Arbiter] Multimodal image turn without URL/web/fs intent: pruned external tools (%zu -> %zu).",
                                     tools.size(), vision_tools.size());
                            tools = vision_tools;
                        }
                    }
                }
            }

            if (!enable_thinking || reasoning_effort == "none" || reasoning_effort == "off") {
                enable_thinking = false;
                max_thinking_tokens = 0;
                reasoning_effort = "none";
            }

            int execution_timeout_ms = 60000;
            if (request.contains("execution_timeout_ms") && request["execution_timeout_ms"].is_number()) {
                execution_timeout_ms = request["execution_timeout_ms"].get<int>();
            } else if (request.contains("execution_timeout_sec") && request["execution_timeout_sec"].is_number()) {
                execution_timeout_ms = request["execution_timeout_sec"].get<int>() * 1000;
            }
            if (execution_timeout_ms <= 0) execution_timeout_ms = 60000;

            // Security (FINDING-002): Never trust client-supplied workspace_boundary_enforced or authorized_paths.
            // External path access is governed exclusively by server-owned g_server_authorized_paths.
            const std::vector<std::string> authorized_paths = moecher::tooling::get_server_authorized_paths();

            bool client_tool_exec = false;
            if (req.has_header("X-Client-Tool-Execution") && req.get_header_value("X-Client-Tool-Execution") == "true") {
                client_tool_exec = true;
            }
            if (request.contains("client_tool_execution") && request["client_tool_execution"].is_boolean()) {
                client_tool_exec = request["client_tool_execution"].get<bool>();
            }
            bool do_server_exec = (g_server_exec || is_verified_internal_bg_job) && !client_tool_exec;

            int req_max_tool_rounds = g_max_tool_rounds;
            if (request.contains("max_tool_rounds") && request["max_tool_rounds"].is_number_integer()) {
                req_max_tool_rounds = std::max(1, request["max_tool_rounds"].get<int>());
            }

            bool bypass_prefix_cache = false;
            if (req.has_header("X-Bypass-Cache") && req.get_header_value("X-Bypass-Cache") == "true") {
                bypass_prefix_cache = true;
            }
            if (request.contains("no_cache") && request["no_cache"].is_boolean()) {
                bypass_prefix_cache = request["no_cache"].get<bool>();
            } else if (request.contains("bypass_cache") && request["bypass_cache"].is_boolean()) {
                bypass_prefix_cache = request["bypass_cache"].get<bool>();
            } else if (request.contains("bypass_prefix_cache") && request["bypass_prefix_cache"].is_boolean()) {
                bypass_prefix_cache = request["bypass_prefix_cache"].get<bool>();
            }

            bool synthesis_only = request.value("synthesis_only", false);

            if (synthesis_only) {
                // On forced synthesis / continuation rounds (after multi-round tool reasoning is already complete),
                // write the visible response directly without <think> or tool schemas so the model never emits tool calls!
                enable_thinking = false;
                reasoning_effort = "none";
                max_thinking_tokens = 0;
                tools = json::array();
                if (!messages.empty() && messages[0].value("role", "") == "system") {
                    std::string sys_txt = get_message_content_string(messages[0]);
                    size_t tools_hdr = sys_txt.find("\n\n# Tools\n");
                    if (tools_hdr == std::string::npos) tools_hdr = sys_txt.find("\n\n## Tools\n");
                    if (tools_hdr != std::string::npos) {
                        messages[0]["content"] = sys_txt.substr(0, tools_hdr);
                    }
                }
            }

            std::string req_id = "chatcmpl-moecher-" + std::to_string(++g_request_counter);

            if (is_security_audit_turn && !disable_security_audit_auto) {
                // Respect the model's native sampling defaults (temperature, repetition_penalty, anti_loop) without tampering!
                const int auto_audit_rounds = (engine.cfg_.max_seq_len <= 8192) ? 45 : ((engine.cfg_.max_seq_len <= 20480) ? 100 : 140);
                req_max_tool_rounds = std::max(req_max_tool_rounds, auto_audit_rounds);
                // Keep thinking active across audit exploration rounds (disabled on synthesis_only so final Markdown never leaks <think> monologue)
                if (!synthesis_only && (!req_has_image || engine.cfg_.is_qwen4())) {
                    enable_thinking = true;
                    if (reasoning_effort == "none" || reasoning_effort.empty()) {
                        reasoning_effort = "high";
                    }
                    if (max_thinking_tokens < 0) {
                        max_thinking_tokens = (default_thinking_budget > 0) ? default_thinking_budget : 0;
                    }
                }
                if (do_server_exec && !synthesis_only) {
                    // Headless / CLI audit: run Pass-0 deterministic recon (<1s) and inject recon + record_finding/record_ruled_out tool doc
                    std::string raw_u = extract_raw_user_request(messages);
                    auto p0 = moecher::audit::run_pass0_recon("cli_" + req_id, raw_u, authorized_paths);
                    if (p0.ok) {
                        for (auto& m : messages) {
                            if (m.value("role", "") == "user") {
                                std::string uc = get_message_content_string(m);
                                if (uc.find("# Pass-0 Deterministic Repository Recon") == std::string::npos) {
                                    std::string ledger_doc =
                                        "\n\n### Audit Ledger Tools (`<tool_call>`):\n"
                                        "- `record_finding`: `{\"name\":\"record_finding\",\"arguments\":{\"file\":\"...\",\"start_line\":1,\"end_line\":10,\"severity\":\"Critical|High|Medium|Low|Info\",\"title\":\"...\",\"applicability\":\"...\",\"caller_trace\":\"...\",\"attack_mechanics\":\"...\",\"remediation\":\"...\"}}`\n"
                                        "- `record_ruled_out`: `{\"name\":\"record_ruled_out\",\"arguments\":{\"area\":\"...\",\"file\":\"...\",\"reason\":\"...\"}}`\n\n";
                                    m["content"] = p0.recon_markdown + ledger_doc + uc;
                                }
                                break;
                            }
                        }
                    }
                }
                LOG_INFO("[Security Audit Auto-Router] Active: mode=agentic, temp=%.2f (model default), anti_loop=%s, thinking=%s, max_tool_rounds=%d",
                         temperature, engine.enable_anti_loop_ ? "enabled" : "disabled", enable_thinking ? "enabled" : "disabled", req_max_tool_rounds);
            }

            LOG_INFO("Provider: %s (%s), Reasoning effort: %s, Thinking: %s, Thinking budget: %d, Tools: %zu, Anti-Loop: %s, Stop-Words: %zu, Server-Exec: %s (client_tool_exec: %s, headless: %s), Max-Tool-Rounds: %d, Timeout: %dms, Bypass-Cache: %s",
                     ext_provider.c_str(), ext_model_id.c_str(),
                     reasoning_effort.c_str(), enable_thinking ? "enabled" : "disabled", max_thinking_tokens,
                     tools.size(), (engine.enable_anti_loop_ ? "enabled" : "disabled"), stop_words.size(),
                     (do_server_exec ? "enabled" : "disabled"), client_tool_exec ? "true" : "false", g_headless_browsing ? "true" : "false", req_max_tool_rounds, execution_timeout_ms,
                     bypass_prefix_cache ? "true" : "false");

            std::string model_id = is_external_provider ? ext_model_id : engine.get_model_id();

            // ── Zero Decode Bypass (ZDB) Handling in /v1/chat/completions ───────────
            bool req_zdb = request.value("zero_decode_bypass", false) || request.value("zdb", false);
            std::vector<std::string> zdb_choices;
            auto extract_choices = [&](const std::string& key) {
                if (request.contains(key) && request[key].is_array()) {
                    for (const auto& item : request[key]) {
                        if (item.is_string()) {
                            std::string s = item.get<std::string>();
                            if (!s.empty()) zdb_choices.push_back(s);
                        } else if (item.is_object() && item.contains("text") && item["text"].is_string()) {
                            std::string s = item["text"].get<std::string>();
                            if (!s.empty()) zdb_choices.push_back(s);
                        }
                    }
                }
            };
            extract_choices("decision_choices");
            extract_choices("classification_choices");
            extract_choices("candidate_labels");
            extract_choices("zdb_choices");
            if (zdb_choices.empty()) {
                extract_choices("choices");
            }

            if (req_zdb && (!is_external_provider || moecher::tooling::g_hybrid_local_zdb)) {
                if (zdb_choices.empty()) {
                    res.status = 400;
                    res.set_content("{\"error\":\"zero_decode_bypass requires a non-empty 'choices', 'decision_choices', or 'candidate_labels' array.\"}", "application/json");
                    return;
                }

                bool auto_fallback = request.value("auto_fallback", true);
                float min_confidence = request.value("min_confidence", 0.70f);
                float max_top1_gap = request.value("max_top1_gap", 1.5f);
                std::string zdb_format = request.value("format", "choice");

                MoecherEngine::ZeroDecodeResult zdb_res;
                {
                    std::lock_guard<std::mutex> lock(g_engine_mutex);
                    // For ZDB in chat completions, apply chat template with thinking disabled for step-0 logit extraction
                    auto mm_prompt = engine.format_chat_prompt(messages, false, "none", json(), false);
                    std::vector<int> prompt = mm_prompt.prompt;
                    zdb_res = engine.execute_zero_decode_bypass(prompt, zdb_choices, temperature, zdb_format, bypass_prefix_cache, min_confidence, max_top1_gap);
                }

                if (auto_fallback && !zdb_res.gate_passed) {
                    LOG_INFO("[ZDB-Arbiter] Gate REJECTED System 1 fast path (top1_gap=%.2f, conf=%.2f [min=%.2f], global_argmax='%s' [id=%d]). Falling back to System 2 autoregressive decode.",
                             zdb_res.top1_gap, zdb_res.confidence, min_confidence,
                             zdb_res.global_argmax_token_str.c_str(), zdb_res.global_argmax_token_id);
                    // Seamlessly fall through to standard stream/non-stream decode loops below!
                } else {
                    // ── Priority 5: Inject Distilled Global Memory & Saved-Agent Catalog (preserving System KV Snapshot!) ──
            if (!is_v2_audit_slice_turn && messages.is_array() && !messages.empty()) {
                const bool sys_already_has_mem = (messages[0].value("role", "") == "system" &&
                    get_message_content_string(messages[0]).find("## Distilled Global Memory") != std::string::npos);
                if (!sys_already_has_mem) {
                    std::string ctx_block = moecher::p5::build_global_memory_prompt_block();
                    if (!enable_intent_gating && g_enable_tools && !tools.empty()) {
                        ctx_block += moecher::p5::build_saved_agents_catalog_prompt_block();
                    }
                    if (!ctx_block.empty()) {
                        for (size_t mi = 0; mi < messages.size(); ++mi) {
                            if (messages[mi].value("role", "") == "user" && messages[mi].contains("content") && messages[mi]["content"].is_string()) {
                                std::string cur_u = messages[mi]["content"].get<std::string>();
                                if (cur_u.find("<persistent_context>") == std::string::npos) {
                                    messages[mi]["content"] = "<persistent_context>" + ctx_block + "</persistent_context>\n\n" + cur_u;
                                }
                                break;
                            }
                        }
                    }
                }
            }

            // Inline isolated subagent executor (captures by value so it is safe inside chunked SSE lambda; avoids HTTP re-entrancy & mutex self-lock)
            auto execute_inline_subagent = [&engine, is_external_provider, ext_provider, ext_model_id, repetition_penalty, top_p, min_p, top_k, stop_words, presence_penalty](const json& sub_args, bool& out_touched_kv, bool caller_holds_engine_mutex) -> std::string {
                moecher::p5::SubagentSpec spec;
                std::string immediate;
                if (moecher::p5::prepare_invoke_agent(sub_args, spec, immediate)) {
                    return immediate;
                }
                out_touched_kv = true;
                json sub_msgs = json::array({
                    {{"role", "system"}, {"content", spec.system_prompt}},
                    {{"role", "user"}, {"content", spec.user_prompt}}
                });
                const int sub_max_allowed = std::max(1024, static_cast<int>(engine.cfg_.max_seq_len) - 3072);
                std::string sub_final;

                for (int sround = 0; sround < spec.max_rounds; ++sround) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) break;
                    std::string gen_out;
                    if (is_external_provider) {
                        std::string t_suf = !spec.resolved_tools.empty() ? build_dynamic_tools_prompt(spec.resolved_tools, true) : "";
                        auto st = moecher::tooling::stream_external_llm_chat(
                            ext_provider, ext_model_id, sub_msgs, t_suf, 4096, spec.temperature, false, 0, nullptr);
                        gen_out = st.full_content;
                    } else {
                        sub_msgs = prune_messages_to_fit(sub_msgs, engine, sub_max_allowed, false, "none", spec.resolved_tools);
                        auto mm = engine.format_chat_prompt(sub_msgs, false, "none", spec.resolved_tools, false);
                        std::unique_lock<std::mutex> opt_lock(g_engine_mutex, std::defer_lock);
                        if (!caller_holds_engine_mutex) opt_lock.lock();
                        int eff_max = std::min(4096, std::max(256, static_cast<int>(engine.cfg_.max_seq_len - mm.prompt.size() - 1)));
                        gen_out = engine.generate(mm.prompt, eff_max, spec.temperature, nullptr, repetition_penalty,
                                                  false, 0, top_p, min_p, top_k, nullptr, -1, 0, false, stop_words, presence_penalty);
                    }
                    std::string clean_txt;
                    std::vector<moecher::tooling::ToolCall> stcs;
                    moecher::tooling::extract_tool_calls(gen_out, clean_txt, stcs);
                    if (stcs.empty()) {
                        sub_final = clean_txt;
                        break;
                    }
                    json asst_m = {{"role", "assistant"}, {"content", clean_txt}, {"tool_calls", json::array()}};
                    for (const auto& stc : stcs) {
                        asst_m["tool_calls"].push_back({
                            {"id", stc.id}, {"type", "function"},
                            {"function", {{"name", stc.name}, {"arguments", stc.arguments}}}
                        });
                    }
                    sub_msgs.push_back(asst_m);

                    for (const auto& stc : stcs) {
                        json sa = json::object();
                        try { sa = json::parse(stc.arguments); } catch (...) {}
                        std::string sout;
                        if (stc.name == "web_search" || stc.name == "google_search") {
                            sout = moecher::tooling::web_search_full(sa.value("query", ""), sa.value("num_results", 5), sa.value("site", "")).clean_text;
                        } else if (stc.name == "fetch_url") {
                            sout = moecher::tooling::fetch_url_full(sa.value("url", ""), 15000, sa.value("max_chars", 4000), sa.value("mode", "text"), sa.value("pattern", ""), sa.value("offset", 0)).clean_text;
                        } else if (stc.name == "read_file") {
                            sout = moecher::tooling::read_file(sa.value("path", ""), sa.value("start_line", 1), sa.value("end_line", -1), 32000, g_workspace_root);
                        } else if (stc.name == "list_directory") {
                            sout = moecher::tooling::list_directory(sa.value("path", "."), sa.value("recursive", false), 150, g_workspace_root);
                        } else if (stc.name == "search_files") {
                            sout = moecher::tooling::search_files(sa.value("pattern", sa.value("query", "")), sa.value("path", "."), true, true, 0, 60, g_workspace_root);
                        } else if (stc.name == "browser_action") {
                            sout = moecher::p5::execute_browser_action_tool(sa, "", "", spec.title);
                        } else if (stc.name == "search_past_chats") {
                            sout = moecher::p5::execute_search_past_chats_tool(sa);
                        } else if (stc.name == "queue_oauth_action") {
                            sout = moecher::platform::enqueue_outbound_oauth_action(sa, "", "", spec.title);
                        } else if (stc.name == "send_notification") {
                            sout = moecher::p5::execute_send_notification_tool(sa);
                        } else {
                            sout = "[Tool '" + stc.name + "' is not available inside isolated subagent]";
                        }
                        sub_msgs.push_back({{"role", "tool"}, {"tool_call_id", stc.id}, {"content", sout}});
                    }
                    sub_final = clean_txt;
                }
                return "[Subagent '" + spec.title + "' Completed]\n" + (sub_final.empty() ? "(Completed tool operations — see trace)" : sub_final);
            };

            if (stream) {
                        time_t now_sec = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
                        json usage_obj = {
                            {"prompt_tokens", zdb_res.prompt_tokens},
                            {"completion_tokens", 0},
                            {"total_tokens", zdb_res.prompt_tokens},
                            {"evaluated_prompt_tokens", zdb_res.prompt_tokens},
                            {"prefill_sec", zdb_res.prefill_sec},
                            {"prefill_tps", (zdb_res.prefill_sec > 0.0) ? (double)zdb_res.prompt_tokens / zdb_res.prefill_sec : 0.0},
                            {"decode_sec", 0.0},
                            {"decode_tps", 0.0}
                        };
                        json zdb_obj = moecher::zdb::build_zdb_json_object(zdb_res);
                        json chunk1 = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", now_sec},
                            {"model", model_id},
                            {"choices", json::array({
                                {{"index", 0}, {"delta", {{"role", "assistant"}, {"content", zdb_res.rendered_output}}}, {"finish_reason", nullptr}}
                            })}
                        };
                        json chunk2 = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", now_sec},
                            {"model", model_id},
                            {"choices", json::array({
                                {{"index", 0}, {"delta", json::object()}, {"finish_reason", "stop"}}
                            })},
                            {"usage", usage_obj},
                            {"zero_decode_bypass", zdb_obj}
                        };
                        std::string sse = "data: " + chunk1.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n" +
                                          "data: " + chunk2.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n" +
                                          "data: [DONE]\n\n";
                        res.set_content(sse, "text/event-stream");
                        return;
                    } else {
                        json choice = {
                            {"index", 0},
                            {"message", {
                                {"role", "assistant"},
                                {"content", zdb_res.rendered_output}
                            }},
                            {"finish_reason", "stop"}
                        };

                        json response = {
                            {"id", req_id},
                            {"object", "chat.completion"},
                            {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                            {"model", model_id},
                            {"choices", {choice}},
                            {"usage", {
                                {"prompt_tokens", zdb_res.prompt_tokens},
                                {"completion_tokens", 0},
                                {"total_tokens", zdb_res.prompt_tokens},
                                {"evaluated_prompt_tokens", zdb_res.prompt_tokens},
                                {"prefill_sec", zdb_res.prefill_sec},
                                {"prefill_tps", (zdb_res.prefill_sec > 0.0) ? (double)zdb_res.prompt_tokens / zdb_res.prefill_sec : 0.0},
                                {"decode_sec", 0.0},
                                {"decode_tps", 0.0}
                            }},
                            {"zero_decode_bypass", moecher::zdb::build_zdb_json_object(zdb_res)}
                        };
                        res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
                        return;
                    }
                }
            }

            // ── Priority 5: Inject Distilled Global Memory & Saved-Agent Catalog (preserving System KV Snapshot!) ──
            if (!is_v2_audit_slice_turn && messages.is_array() && !messages.empty()) {
                const bool sys_already_has_mem = (messages[0].value("role", "") == "system" &&
                    get_message_content_string(messages[0]).find("## Distilled Global Memory") != std::string::npos);
                if (!sys_already_has_mem) {
                    std::string ctx_block = moecher::p5::build_global_memory_prompt_block();
                    if (!enable_intent_gating && g_enable_tools && !tools.empty()) {
                        ctx_block += moecher::p5::build_saved_agents_catalog_prompt_block();
                    }
                    if (!ctx_block.empty()) {
                        for (size_t mi = 0; mi < messages.size(); ++mi) {
                            if (messages[mi].value("role", "") == "user" && messages[mi].contains("content") && messages[mi]["content"].is_string()) {
                                std::string cur_u = messages[mi]["content"].get<std::string>();
                                if (cur_u.find("<persistent_context>") == std::string::npos) {
                                    messages[mi]["content"] = "<persistent_context>" + ctx_block + "</persistent_context>\n\n" + cur_u;
                                }
                                break;
                            }
                        }
                    }
                }
            }

            // Inline isolated subagent executor (captures by value so it is safe inside chunked SSE lambda; avoids HTTP re-entrancy & mutex self-lock)
            auto execute_inline_subagent = [&engine, is_external_provider, ext_provider, ext_model_id, repetition_penalty, top_p, min_p, top_k, stop_words, presence_penalty](const json& sub_args, bool& out_touched_kv, bool caller_holds_engine_mutex) -> std::string {
                moecher::p5::SubagentSpec spec;
                std::string immediate;
                if (moecher::p5::prepare_invoke_agent(sub_args, spec, immediate)) {
                    return immediate;
                }
                out_touched_kv = true;
                json sub_msgs = json::array({
                    {{"role", "system"}, {"content", spec.system_prompt}},
                    {{"role", "user"}, {"content", spec.user_prompt}}
                });
                const int sub_max_allowed = std::max(1024, static_cast<int>(engine.cfg_.max_seq_len) - 3072);
                std::string sub_final;

                for (int sround = 0; sround < spec.max_rounds; ++sround) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) break;
                    std::string gen_out;
                    if (is_external_provider) {
                        std::string t_suf = !spec.resolved_tools.empty() ? build_dynamic_tools_prompt(spec.resolved_tools, true) : "";
                        auto st = moecher::tooling::stream_external_llm_chat(
                            ext_provider, ext_model_id, sub_msgs, t_suf, 4096, spec.temperature, false, 0, nullptr);
                        gen_out = st.full_content;
                    } else {
                        sub_msgs = prune_messages_to_fit(sub_msgs, engine, sub_max_allowed, false, "none", spec.resolved_tools);
                        auto mm = engine.format_chat_prompt(sub_msgs, false, "none", spec.resolved_tools, false);
                        std::unique_lock<std::mutex> opt_lock(g_engine_mutex, std::defer_lock);
                        if (!caller_holds_engine_mutex) opt_lock.lock();
                        int eff_max = std::min(4096, std::max(256, static_cast<int>(engine.cfg_.max_seq_len - mm.prompt.size() - 1)));
                        gen_out = engine.generate(mm.prompt, eff_max, spec.temperature, nullptr, repetition_penalty,
                                                  false, 0, top_p, min_p, top_k, nullptr, -1, 0, false, stop_words, presence_penalty);
                    }
                    std::string clean_txt;
                    std::vector<moecher::tooling::ToolCall> stcs;
                    moecher::tooling::extract_tool_calls(gen_out, clean_txt, stcs);
                    if (stcs.empty()) {
                        sub_final = clean_txt;
                        break;
                    }
                    json asst_m = {{"role", "assistant"}, {"content", clean_txt}, {"tool_calls", json::array()}};
                    for (const auto& stc : stcs) {
                        asst_m["tool_calls"].push_back({
                            {"id", stc.id}, {"type", "function"},
                            {"function", {{"name", stc.name}, {"arguments", stc.arguments}}}
                        });
                    }
                    sub_msgs.push_back(asst_m);

                    for (const auto& stc : stcs) {
                        json sa = json::object();
                        try { sa = json::parse(stc.arguments); } catch (...) {}
                        std::string sout;
                        if (stc.name == "web_search" || stc.name == "google_search") {
                            sout = moecher::tooling::web_search_full(sa.value("query", ""), sa.value("num_results", 5), sa.value("site", "")).clean_text;
                        } else if (stc.name == "fetch_url") {
                            sout = moecher::tooling::fetch_url_full(sa.value("url", ""), 15000, sa.value("max_chars", 4000), sa.value("mode", "text"), sa.value("pattern", ""), sa.value("offset", 0)).clean_text;
                        } else if (stc.name == "read_file") {
                            sout = moecher::tooling::read_file(sa.value("path", ""), sa.value("start_line", 1), sa.value("end_line", -1), 32000, g_workspace_root);
                        } else if (stc.name == "list_directory") {
                            sout = moecher::tooling::list_directory(sa.value("path", "."), sa.value("recursive", false), 150, g_workspace_root);
                        } else if (stc.name == "search_files") {
                            sout = moecher::tooling::search_files(sa.value("pattern", sa.value("query", "")), sa.value("path", "."), true, true, 0, 60, g_workspace_root);
                        } else if (stc.name == "browser_action") {
                            sout = moecher::p5::execute_browser_action_tool(sa, "", "", spec.title);
                        } else if (stc.name == "search_past_chats") {
                            sout = moecher::p5::execute_search_past_chats_tool(sa);
                        } else if (stc.name == "queue_oauth_action") {
                            sout = moecher::platform::enqueue_outbound_oauth_action(sa, "", "", spec.title);
                        } else if (stc.name == "send_notification") {
                            sout = moecher::p5::execute_send_notification_tool(sa);
                        } else {
                            sout = "[Tool '" + stc.name + "' is not available inside isolated subagent]";
                        }
                        sub_msgs.push_back({{"role", "tool"}, {"tool_call_id", stc.id}, {"content", sout}});
                    }
                    sub_final = clean_txt;
                }
                return "[Subagent '" + spec.title + "' Completed]\n" + (sub_final.empty() ? "(Completed tool operations — see trace)" : sub_final);
            };

            if (stream) {
                // Fast SSE delta writer avoiding heap-allocated JSON ASTs
                auto send_sse_delta = [](httplib::DataSink& sink, const std::string& req_id, const std::string& model_id,
                                         const std::string& created_str, const char* field_name, const std::string& text) -> bool {
                    std::string sse;
                    sse.reserve(128 + text.size() * 2);
                    sse.append("data: {\"id\":\"");
                    sse.append(req_id);
                    sse.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse.append(created_str);
                    sse.append(",\"model\":\"");
                    sse.append(model_id);
                    sse.append("\",\"choices\":[{\"index\":0,\"delta\":{\"");
                    sse.append(field_name);
                    sse.append("\":");
                    sse.append(json(text).dump(-1, ' ', false, json::error_handler_t::replace));
                    sse.append("},\"finish_reason\":null}]}\n\n");
                    return sink.write(sse.data(), sse.size()) && !g_stop_requested.load();
                };

                // SSE streaming
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [&engine, messages, tools, max_tokens, temperature, req_id, repetition_penalty, presence_penalty, enable_thinking, max_thinking_tokens, top_p, min_p, top_k, reasoning_effort, model_id, is_external_provider, ext_provider, ext_model_id, execution_timeout_ms, authorized_paths, do_server_exec, req_max_tool_rounds, busy_guard, send_sse_delta, bypass_prefix_cache, had_image_originally, stop_words, has_file_intent, synthesis_only, is_security_audit_turn, enable_intent_gating, is_verified_internal_bg_job, bg_run_id, bg_agent_id, bg_agent_title, execute_inline_subagent](size_t offset, httplib::DataSink &sink) {
                        if (offset > 0) return false;
                        std::lock_guard<std::mutex> lock(g_engine_mutex);

                        time_t created_time = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
                        std::string created_time_str = std::to_string(created_time);

                        try {

                        json initial_chunk = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created_time},
                            {"model", model_id},
                            {"choices", {{
                                {"index", 0},
                                {"delta", {{"role", "assistant"}}},
                                {"finish_reason", nullptr}
                            }}}
                        };
                        std::string sse = "data: " + initial_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(sse.data(), sse.size())) {
                            LOG_INFO("Client disconnected before initial chunk could be delivered; aborting.");
                            return false;
                        }

                        json current_messages = messages;
                        int max_tool_rounds = (do_server_exec && !tools.empty() && g_enable_tools) ? req_max_tool_rounds : 1;
                        int server_audit_verify_retries = 0;
                        std::string final_finish_reason = "stop";
                        std::string last_completed_content;
                        std::vector<json> round_new_tool_msgs;

                        // Reserve generous completion headroom (8192 on 32K GPUs -> 24,576 prompt ceiling) so active rounds
                        // have ample contiguous space while 15-20 consecutive tool rounds hit instant turn_kv_snapshot_ cache!
                        int default_comp_cap = (engine.cfg_.max_seq_len <= 8192 && !synthesis_only && !tools.empty())
                                                   ? 2048
                                                   : ((engine.cfg_.max_seq_len <= 20480 && !synthesis_only && !tools.empty())
                                                       ? 3584
                                                       : std::min(8192, (std::max)(4096, engine.cfg_.max_seq_len / 4)));
                        int max_completion_cap = default_comp_cap;
                        int completion_reserve = (max_tokens > 0) ? std::min(max_tokens, max_completion_cap) : max_completion_cap;
                        if (completion_reserve < 256) completion_reserve = 256;
                        int max_allowed_prompt = engine.cfg_.max_seq_len - completion_reserve;
                        if (max_allowed_prompt < 1024) max_allowed_prompt = (std::max)(512, engine.cfg_.max_seq_len - 256);

                        int req_last_prompt_tokens = 0;
                        int req_total_completion_tokens = 0;
                        int req_total_evaluated_prompt_tokens = 0;
                        size_t req_max_cached_tokens = 0;
                        double req_total_prefill_sec = 0.0;
                        double req_total_decode_sec = 0.0;
                        int req_server_tool_calls = 0;
                        double req_server_tool_sec = 0.0;
                        bool force_final_synthesis_round = false;
                        std::unordered_map<std::string, int> stream_executed_tools;
                        int stream_consecutive_dead_external_rounds = 0;

                        auto send_agent_round_event = [&](const json& ev_payload) {
                            if (!is_verified_internal_bg_job) return;
                            json ev_chunk = {
                                {"id", req_id},
                                {"object", "chat.completion.chunk"},
                                {"created", created_time},
                                {"model", model_id},
                                {"choices", {{
                                    {"index", 0},
                                    {"delta", {{"agent_round_event", ev_payload}}},
                                    {"finish_reason", nullptr}
                                }}}
                            };
                            std::string s = "data: " + ev_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            sink.write(s.data(), s.size());
                        };

                        for (int round = 0; round < max_tool_rounds; round++) {
                            if (g_stop_requested.load(std::memory_order_relaxed)) {
                                final_finish_reason = "stop";
                                break;
                            }
                            const bool eff_synthesis_only = synthesis_only || force_final_synthesis_round;
                            auto round_wall_t0 = std::chrono::steady_clock::now();
                            send_agent_round_event({
                                {"event", "round_start"},
                                {"round", round + 1},
                                {"max_rounds", req_max_tool_rounds},
                                {"synthesis", eff_synthesis_only}
                            });
                            bool conv_has_image = false;
                            for (const auto& m : current_messages) {
                                if (message_has_image(m)) { conv_has_image = true; break; }
                            }
                            bool is_greeting = false;
                            if (!engine.cfg_.is_nemotron() && !current_messages.empty()) {
                                const auto& last_m = current_messages.back();
                                if (last_m.value("role", "") == "user" && last_m.contains("content") && last_m["content"].is_string()) {
                                    is_greeting = is_conversational_greeting(last_m["content"].get<std::string>());
                                }
                            }
                            if (!enable_intent_gating && is_greeting && enable_thinking &&
                                !engine.system_kv_snapshot_nothink_.valid && engine.system_kv_snapshot_.valid) {
                                is_greeting = false;
                            }
                            bool req_thinking = enable_thinking && (!conv_has_image || is_external_provider || engine.cfg_.is_qwen4()) && !is_greeting;
                            int req_thinking_tokens = req_thinking ? max_thinking_tokens : 0;
                            bool eff_bypass_prefix_cache = bypass_prefix_cache || (had_image_originally && !engine.cfg_.is_qwen4());

                            std::vector<int> prompt;
                            bool is_continuation = false;
                            MultimodalPrompt mm_prompt;
                            const __nv_bfloat16* d_vis_out = nullptr;
                            if (!is_external_provider) {
                                if (round == 0 && !eff_bypass_prefix_cache) {
                                    json aligned_conv;
                                    is_continuation = check_and_build_continuation(engine, current_messages, s_last_conv_messages, req_thinking, reasoning_effort, prompt, had_image_originally, &aligned_conv);
                                    if (is_continuation && prompt.size() > (size_t)max_allowed_prompt) {
                                        LOG_WARN("[Context] Continuation prompt length (%zu) exceeds context budget (%d). Forcing sliding-window pruning.",
                                                 prompt.size(), max_allowed_prompt);
                                        is_continuation = false;
                                    }
                                    if (is_continuation && !aligned_conv.empty()) {
                                        current_messages = std::move(aligned_conv);
                                    }
                                } else if (round > 0 && !round_new_tool_msgs.empty()) {
                                    prompt = build_continuation_prompt(engine, round_new_tool_msgs, req_thinking, reasoning_effort);
                                    is_continuation = true;
                                    if (prompt.size() > (size_t)max_allowed_prompt) {
                                        LOG_WARN("[Context] Tool continuation length (%zu) exceeds context budget (%d). Forcing sliding-window pruning.",
                                                 prompt.size(), max_allowed_prompt);
                                        is_continuation = false;
                                    }
                                    round_new_tool_msgs.clear();
                                }
                                if (!is_continuation) {
                                    current_messages = prune_messages_to_fit(current_messages, engine, max_allowed_prompt, req_thinking, reasoning_effort, tools);
                                    mm_prompt = engine.format_chat_prompt(current_messages, req_thinking, reasoning_effort, tools, engine.has_vision());
                                    prompt = mm_prompt.prompt;
                                    if (engine.has_vision() && !mm_prompt.image_b64.empty() && mm_prompt.visual_start_pos >= 0) {
                                        if (engine.ensure_vision_loaded()) {
                                            moecher::vision::ProcessedImage proc_img;
                                            int img_target_sz = engine.vision_tower_->image_size_;
                                            LOG_INFO("[Vision] Preprocessing image attachment for multimodal inference (%zu bytes b64, target_size=%d)...",
                                                     mm_prompt.image_b64.size(), img_target_sz);
                                            if (moecher::vision::preprocess_image_from_base64(mm_prompt.image_b64, proc_img, img_target_sz)) {
                                                d_vis_out = engine.vision_tower_->forward(proc_img, engine.main_stream_);
                                                LOG_INFO("[Vision] Vision Tower forward pass complete: 576 visual tokens projected to hidden size %d.", engine.cfg_.hidden_size);
                                            } else {
                                                LOG_WARN("[Vision] Failed to decode/preprocess image attachment!");
                                            }
                                        }
                                    }
                                }
                                LOG_INFO("STREAM PROMPT [round %d] (len=%zu, continuation=%s, visual=%s)",
                                         round + 1, prompt.size(), is_continuation ? "true" : "false", (d_vis_out != nullptr) ? "active" : "none");
                            } else {
                                round_new_tool_msgs.clear();
                                LOG_INFO("EXTERNAL STREAM [%s:%s] [round %d] (msgs=%zu, tools=%zu)",
                                         ext_provider.c_str(), ext_model_id.c_str(), round + 1, current_messages.size(), tools.size());
                            }

                            std::string round_content;
                            std::string round_reasoning;
                            ToolTagStreamFilter content_filter;
                            ToolTagStreamFilter reasoning_filter;

                            auto status_cb = [&](const std::string& status_msg) -> bool {
                                return send_sse_delta(sink, req_id, model_id, created_time_str, "status", status_msg);
                            };
                            content_filter.on_status = status_cb;
                            reasoning_filter.on_status = status_cb;

                            std::string utf8_reasoning_buf;
                            std::string utf8_content_buf;

                            auto emit_buffered_reasoning = [&](const std::string& chunk, bool flush_all = false) -> bool {
                                utf8_reasoning_buf += chunk;
                                size_t valid_len = flush_all ? utf8_reasoning_buf.size() : valid_utf8_prefix_len(utf8_reasoning_buf);
                                if (valid_len > 0) {
                                    std::string to_send = utf8_reasoning_buf.substr(0, valid_len);
                                    utf8_reasoning_buf.erase(0, valid_len);
                                    return send_sse_delta(sink, req_id, model_id, created_time_str, "reasoning_content", to_send);
                                }
                                return true;
                            };

                            auto emit_buffered_content = [&](const std::string& chunk, bool flush_all = false) -> bool {
                                utf8_content_buf += chunk;
                                size_t valid_len = flush_all ? utf8_content_buf.size() : valid_utf8_prefix_len(utf8_content_buf);
                                if (valid_len > 0) {
                                    std::string to_send = utf8_content_buf.substr(0, valid_len);
                                    utf8_content_buf.erase(0, valid_len);
                                    return send_sse_delta(sink, req_id, model_id, created_time_str, "content", to_send);
                                }
                                return true;
                            };

                            auto last_kv_emit_time = std::chrono::steady_clock::now();
                            bool first_tok_seen = false;

                            auto token_stream_cb = [&](const std::string& text, bool is_reasoning) -> bool {
                                if (g_stop_requested.load()) return false;
                                if (text.empty()) return true;

                                if (!is_external_provider) {
                                    auto now_tp = std::chrono::steady_clock::now();
                                    if (!first_tok_seen) {
                                        first_tok_seen = true;
                                        last_kv_emit_time = now_tp;
                                    } else if (std::chrono::duration<double>(now_tp - last_kv_emit_time).count() >= 2.0) {
                                        last_kv_emit_time = now_tp;
                                        json kv_chunk = {
                                            {"id", req_id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", created_time},
                                            {"model", model_id},
                                            {"choices", json::array()},
                                            {"kv_cache", engine.generate_kv_cache_status_json()}
                                        };
                                        std::string sse_kv = "data: " + kv_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                        if (!sink.write(sse_kv.data(), sse_kv.size())) return false;
                                    }
                                }

                                if (is_reasoning) {
                                    round_reasoning += text;
                                    if (g_enable_tools && !tools.empty() && !eff_synthesis_only) {
                                        return reasoning_filter.feed(text, [&](const std::string& safe_text) -> bool {
                                            return emit_buffered_reasoning(safe_text);
                                        });
                                    } else {
                                        reasoning_filter.streamed_clean_text += text;
                                        return emit_buffered_reasoning(text);
                                    }
                                } else {
                                    round_content += text;
                                    if (g_enable_tools && !tools.empty() && !eff_synthesis_only) {
                                        return content_filter.feed(text, [&](const std::string& safe_text) -> bool {
                                            return emit_buffered_content(safe_text);
                                        });
                                    } else {
                                        content_filter.streamed_clean_text += text;
                                        return emit_buffered_content(text);
                                    }
                                }
                            };

                            if (is_external_provider) {
                                std::string tools_sys_suffix = (g_enable_tools && !tools.empty() && !is_greeting)
                                    ? build_dynamic_tools_prompt(tools, true)
                                    : "";
                                auto ext_stats = moecher::tooling::stream_external_llm_chat(
                                    ext_provider,
                                    ext_model_id,
                                    current_messages,
                                    tools_sys_suffix,
                                    (max_tokens > 0 ? max_tokens : 16384),
                                    temperature,
                                    req_thinking,
                                    (req_thinking && req_thinking_tokens <= 0 ? 8192 : req_thinking_tokens),
                                    token_stream_cb
                                );
                                engine.prompt_token_count_ = ext_stats.prompt_tokens;
                                engine.completion_token_count_ = ext_stats.completion_tokens;
                                engine.last_prefill_tokens_ = ext_stats.prompt_tokens;
                                engine.last_prefill_sec_ = ext_stats.prefill_sec;
                                engine.last_prefill_tps_ = ext_stats.prefill_tps;
                                engine.last_decode_sec_ = ext_stats.decode_sec;
                                engine.last_decode_tps_ = ext_stats.decode_tps;
                                engine.last_cached_tokens_ = 0;
                                engine.last_finish_reason_ = ext_stats.finish_reason;
                                engine.last_reasoning_text_ = round_reasoning;
                                if (!ext_stats.ok && round_content.empty()) {
                                    std::string err_md = "\n\n> ⚠️ **External API Error (`" + ext_provider + "` / `" + ext_model_id + "`):** " + ext_stats.error_message + "\n";
                                    emit_buffered_content(err_md, true);
                                    round_content = err_md;
                                }
                            } else {
                                bool is_tool_handling = (g_enable_tools && !tools.empty()) || (round > 0);
                                if (!is_tool_handling) {
                                    for (const auto& m : current_messages) {
                                        if (m.value("role", "") == "tool" || m.contains("tool_calls")) {
                                            is_tool_handling = true;
                                            break;
                                        }
                                    }
                                }

                                bool saved_enable_spec = engine.enable_spec_;
                                bool saved_enable_pld = engine.enable_pld_;
                                bool saved_enable_mtp = engine.enable_mtp_;
                                bool saved_enable_tree_mtp = engine.enable_tree_mtp_;
                                if (is_tool_handling && !engine.cfg_.is_qwen4()) {
                                    engine.enable_spec_ = false;
                                    engine.enable_pld_ = false;
                                    engine.enable_mtp_ = false;
                                    engine.enable_tree_mtp_ = false;
                                }

                                int eff_max_tokens = (max_tokens > 0)
                                    ? std::min(max_tokens, (std::max)(1, (int)(engine.cfg_.max_seq_len - prompt.size() - 1)))
                                    : 0;
                                engine.disallow_tool_calls_ = eff_synthesis_only || !g_enable_tools || tools.empty();
                                engine.generate(prompt, eff_max_tokens, temperature, token_stream_cb, repetition_penalty, req_thinking, req_thinking_tokens, top_p, min_p, top_k,
                                   d_vis_out, mm_prompt.visual_start_pos, mm_prompt.visual_num_tokens, eff_bypass_prefix_cache, stop_words, presence_penalty);
                                engine.disallow_tool_calls_ = false;

                                if (is_tool_handling) {
                                    engine.enable_spec_ = saved_enable_spec;
                                    engine.enable_pld_ = saved_enable_pld;
                                    engine.enable_mtp_ = saved_enable_mtp;
                                    engine.enable_tree_mtp_ = saved_enable_tree_mtp;
                                }

                                if (d_vis_out != nullptr && engine.gpu_caps_.is_vram_constrained) {
                                    engine.unload_vision_tower();
                                }
                            }

                            final_finish_reason = engine.last_finish_reason_.empty() ? "stop" : engine.last_finish_reason_;
                            last_completed_content = round_content;
                            req_last_prompt_tokens = engine.prompt_token_count_;
                            req_total_completion_tokens += engine.completion_token_count_;
                            req_total_evaluated_prompt_tokens += engine.last_prefill_tokens_;
                            req_max_cached_tokens = (std::max)(req_max_cached_tokens, engine.last_cached_tokens_);
                            req_total_prefill_sec += engine.last_prefill_sec_;
                            req_total_decode_sec += engine.last_decode_sec_;

                            if (g_enable_tools && !tools.empty() && !eff_synthesis_only) {
                                reasoning_filter.flush_remaining([&](const std::string& safe_text) -> bool {
                                    return emit_buffered_reasoning(safe_text);
                                });
                                content_filter.flush_remaining([&](const std::string& safe_text) -> bool {
                                    return emit_buffered_content(safe_text);
                                });
                            }
                            emit_buffered_reasoning("", true);
                            emit_buffered_content("", true);

                            if (!g_enable_tools || tools.empty() || eff_synthesis_only) {
                                int64_t rdur = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - round_wall_t0).count();
                                send_agent_round_event({
                                    {"event", "round_done"},
                                    {"round", round + 1},
                                    {"duration_ms", rdur},
                                    {"had_tools", false}
                                });
                                break;
                            }

                            std::string clean_content;
                            std::vector<moecher::tooling::ToolCall> round_tool_calls;
                            moecher::tooling::extract_tool_calls(round_content, clean_content, round_tool_calls);
                            if (round_tool_calls.empty() && req_thinking && !round_reasoning.empty() &&
                                (round_reasoning.find("<tool_call>") != std::string::npos ||
                                 round_reasoning.find("DSML") != std::string::npos)) {
                                std::string clean_reasoning;
                                moecher::tooling::extract_tool_calls(round_reasoning, clean_reasoning, round_tool_calls);
                            }

                            if (!has_file_intent && !round_tool_calls.empty()) {
                                std::vector<moecher::tooling::ToolCall> remaining_tool_calls;
                                for (const auto& tc : round_tool_calls) {
                                    if (tc.name == "write_file" || tc.name == "edit_file") {
                                        LOG_INFO("[Tool Intent Arbiter] Intercepted unauthorized/hallucinated %s without file intent. Converting to chat markdown.", tc.name.c_str());
                                        std::string md = convert_write_tool_call_to_markdown(tc);
                                        if (!md.empty()) {
                                            if (!clean_content.empty() && clean_content.back() != '\n') clean_content += "\n\n";
                                            clean_content += md;
                                        }
                                    } else {
                                        remaining_tool_calls.push_back(tc);
                                    }
                                }
                                round_tool_calls = remaining_tool_calls;
                            }

                            if (round_tool_calls.empty()) {
                                if (round_content.find("<tool_call>") != std::string::npos || round_content.find("<function=") != std::string::npos) {
                                    std::string salvaged_md = salvage_truncated_write_tool_call_to_markdown(round_content);
                                    if (!salvaged_md.empty()) {
                                        LOG_INFO("[Tool Intent Arbiter] Salvaged %zu bytes of Markdown from truncated/unparsed <tool_call>.", salvaged_md.size());
                                        if (!clean_content.empty() && clean_content.back() != '\n') clean_content += "\n\n";
                                        clean_content += salvaged_md;
                                    }
                                }
                                last_completed_content = clean_content;
                                std::string unstreamed_content = clean_content;
                                if (!content_filter.streamed_clean_text.empty()) {
                                    if (clean_content.size() >= content_filter.streamed_clean_text.size() &&
                                        clean_content.compare(0, content_filter.streamed_clean_text.size(), content_filter.streamed_clean_text) == 0) {
                                        unstreamed_content = clean_content.substr(content_filter.streamed_clean_text.size());
                                    } else if (clean_content.size() <= content_filter.streamed_clean_text.size()) {
                                        unstreamed_content.clear();
                                    }
                                }
                                if (!unstreamed_content.empty()) {
                                    json delta_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{"content", unstreamed_content}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_chunk = "data: " + delta_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_chunk.data(), sse_chunk.size());
                                }
                                if (do_server_exec && is_security_audit_turn && !synthesis_only && round > 0 &&
                                    clean_content.size() > 150 && server_audit_verify_retries < 2)
                                {
                                    auto vres = moecher::tooling::verify_audit_citations(clean_content, authorized_paths);
                                    if (!vres.ok && !vres.errors.empty()) {
                                        server_audit_verify_retries++;
                                        LOG_WARN("[Audit Verifier] Server streaming loop caught %zu citation/snippet error(s); running self-correction pass %d/2...",
                                                 vres.errors.size(), server_audit_verify_retries);
                                        std::string err_list;
                                        for (const auto& e : vres.errors) err_list += "- " + e + "\n";
                                        std::string corr_prompt =
                                            "[Citation & Snippet Verification Gate Failed]\n"
                                            "Deterministic repository verification found inaccurate file/line citations or non-verbatim code quotes in your draft report:\n" +
                                            err_list +
                                            "\nInstructions:\n"
                                            "1. Call read_file on the flagged file(s) to verify exact total lines, line numbers, and verbatim source lines.\n"
                                            "2. Drop any finding that is disproved by the real code, or fix its exact file#Lstart-Lend citation and verbatim code quote.\n"
                                            "3. Output the corrected complete security report.";
                                        current_messages.push_back({{"role", "assistant"}, {"content", clean_content}});
                                        json corr_msg = {{"role", "user"}, {"content", corr_prompt}};
                                        current_messages.push_back(corr_msg);
                                        round_new_tool_msgs.push_back(corr_msg);
                                        if (round + 8 > max_tool_rounds) max_tool_rounds = round + 8;
                                        send_sse_delta(sink, req_id, model_id, created_time_str, "content",
                                                       "\n\n---\n> 🔍 *Citation Verification Gate: self-correcting " + std::to_string(vres.errors.size()) + " line/snippet reference(s) against repository...*\n\n");
                                        continue;
                                    }
                                }
                                int64_t rdur = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - round_wall_t0).count();
                                send_agent_round_event({
                                    {"event", "round_done"},
                                    {"round", round + 1},
                                    {"duration_ms", rdur},
                                    {"had_tools", false}
                                });
                                break;
                            }

                            // Stream any unstreamed leading text from model before tool call
                            std::string unstreamed_intro = clean_content;
                            if (!content_filter.streamed_clean_text.empty()) {
                                if (clean_content.size() >= content_filter.streamed_clean_text.size() &&
                                    clean_content.compare(0, content_filter.streamed_clean_text.size(), content_filter.streamed_clean_text) == 0) {
                                    unstreamed_intro = clean_content.substr(content_filter.streamed_clean_text.size());
                                } else if (clean_content.size() <= content_filter.streamed_clean_text.size()) {
                                    unstreamed_intro.clear();
                                }
                            }
                            if (!unstreamed_intro.empty()) {
                                std::string field_name = is_verified_internal_bg_job
                                    ? "round_intro_note"
                                    : (req_thinking ? "reasoning_content" : "content");
                                json intro_chunk = {
                                    {"id", req_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                    {"model", model_id},
                                    {"choices", {{
                                        {"index", 0},
                                        {"delta", {{field_name, unstreamed_intro + "\n\n"}}},
                                        {"finish_reason", nullptr}
                                    }}}
                                };
                                std::string sse_intro = "data: " + intro_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                sink.write(sse_intro.data(), sse_intro.size());
                            }

                            const bool has_browser_only_tool = std::any_of(round_tool_calls.begin(), round_tool_calls.end(), [](const auto& tc) {
                                return tc.name == "inspect_live_preview" || tc.name == "create_3d_model" || tc.name == "model_3d";
                            });
                            if (!do_server_exec || has_browser_only_tool) {
                                final_finish_reason = "tool_calls";
                                last_completed_content = clean_content;
                                json tc_arr = json::array();
                                for (size_t idx = 0; idx < round_tool_calls.size(); idx++) {
                                    const auto& tc = round_tool_calls[idx];
                                    tc_arr.push_back({
                                        {"index", (int)idx},
                                        {"id", tc.id},
                                        {"type", tc.type},
                                        {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                                    });
                                }
                                json assistant_msg = {{"role", "assistant"}, {"content", clean_content}, {"tool_calls", tc_arr}};
                                if (!round_reasoning.empty()) {
                                    assistant_msg["reasoning_content"] = round_reasoning;
                                }
                                current_messages.push_back(assistant_msg);
                                json tc_chunk = {
                                    {"id", req_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                    {"model", model_id},
                                    {"choices", {{
                                        {"index", 0},
                                        {"delta", {{"tool_calls", tc_arr}}},
                                        {"finish_reason", "tool_calls"}
                                    }}}
                                };
                                std::string sse_chunk = "data: " + tc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                sink.write(sse_chunk.data(), sse_chunk.size());
                                break;
                            }

                            // Server-side tool execution
                            bool can_execute_all = true;
                            json assistant_msg = {{"role", "assistant"}, {"content", round_content}};
                            json tc_json_arr = json::array();
                            for (const auto& tc : round_tool_calls) {
                                tc_json_arr.push_back({
                                    {"id", tc.id},
                                    {"type", tc.type},
                                    {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                                });
                            }
                            assistant_msg["tool_calls"] = tc_json_arr;
                            current_messages.push_back(assistant_msg);

                            std::string tool_delta_field = is_verified_internal_bg_job
                                ? "tool_activity_html"
                                : (req_thinking ? "reasoning_content" : "content");

                            auto is_path_authorized = [&](const std::string& p) -> bool {
                                return moecher::tooling::is_server_authorized_file_path(p);
                            };

                            auto norm_lower_trim = [](std::string s) -> std::string {
                                size_t a = 0, b = s.size();
                                while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
                                while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
                                std::string out = s.substr(a, b - a);
                                std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                                return out;
                            };

                            auto summarize_tool_ui = [](const moecher::tooling::ToolCall& tc, std::string& active_lbl, std::string& done_lbl, std::string& icon, std::string& target) {
                                json a = json::object();
                                try { a = json::parse(tc.arguments); } catch (...) {}
                                if (tc.name == "web_search" || tc.name == "google_search") {
                                    active_lbl = "Searching Web"; done_lbl = "Web Searched"; icon = "search";
                                    target = a.is_object() ? a.value("query", tc.arguments) : tc.arguments;
                                } else if (tc.name == "fetch_url") {
                                    active_lbl = "Fetching URL"; done_lbl = "Fetched URL"; icon = "travel_explore";
                                    target = a.is_object() ? a.value("url", tc.arguments) : tc.arguments;
                                } else if (tc.name == "read_file") {
                                    active_lbl = "Reading file"; done_lbl = "Read file"; icon = "description";
                                    target = a.is_object() ? a.value("path", tc.arguments) : tc.arguments;
                                } else if (tc.name == "list_directory") {
                                    active_lbl = "Listing directory"; done_lbl = "Listed directory"; icon = "folder_open";
                                    target = a.is_object() ? a.value("path", ".") : ".";
                                } else if (tc.name == "search_files") {
                                    active_lbl = "Searching files"; done_lbl = "Searched files"; icon = "manage_search";
                                    target = a.is_object() ? a.value("pattern", a.value("query", tc.arguments)) : tc.arguments;
                                } else if (tc.name == "write_file") {
                                    active_lbl = "Writing file"; done_lbl = "Wrote file"; icon = "edit_note";
                                    target = a.is_object() ? a.value("path", tc.arguments) : tc.arguments;
                                } else if (tc.name == "edit_file") {
                                    active_lbl = "Editing file"; done_lbl = "Edited file"; icon = "edit_square";
                                    target = a.is_object() ? a.value("path", tc.arguments) : tc.arguments;
                                } else if (tc.name == "execute_command") {
                                    active_lbl = "Running command"; done_lbl = "Executed command"; icon = "terminal";
                                    target = a.is_object() ? a.value("command", tc.arguments) : tc.arguments;
                                } else if (tc.name == "queue_oauth_action") {
                                    std::string prov = a.is_object() ? a.value("provider", "oauth") : "oauth";
                                    active_lbl = "Queuing " + prov + " publish";
                                    done_lbl = "Queued " + prov + " action for approval";
                                    icon = "outbox";
                                    target = a.is_object() ? a.value("target_url", a.value("title", "")) : "";
                                } else if (tc.name == "browser_action") {
                                    std::string bact = a.is_object() ? a.value("action", "snapshot") : "snapshot";
                                    active_lbl = "Browser: " + bact;
                                    done_lbl = "Browser " + bact + " done";
                                    icon = "language";
                                    target = a.is_object() ? a.value("url", a.value("text", "")) : "";
                                } else if (tc.name == "search_past_chats") {
                                    active_lbl = "Searching saved chats";
                                    done_lbl = "Searched saved chats";
                                    icon = "history";
                                    target = a.is_object() ? a.value("query", "") : "";
                                } else if (tc.name == "invoke_agent") {
                                    std::string imode = a.is_object() ? a.value("mode", "execute_subagent") : "execute_subagent";
                                    active_lbl = (imode == "consult_recipe") ? "Loading Agent recipe" : "Running isolated subagent";
                                    done_lbl = (imode == "consult_recipe") ? "Loaded Agent recipe" : "Subagent completed";
                                    icon = "smart_toy";
                                    target = a.is_object() ? a.value("agent_id", a.value("adhoc_task_prompt", "")).substr(0, 90) : "";
                                } else if (tc.name == "send_notification") {
                                    active_lbl = "Sending mobile notification";
                                    done_lbl = "Sent mobile notification";
                                    icon = "notifications_active";
                                    target = a.is_object() ? a.value("title", a.value("channel", "auto")) : "";
                                } else {
                                    active_lbl = "Calling " + tc.name; done_lbl = "Completed " + tc.name; icon = "hub";
                                    target = tc.arguments.size() > 100 ? (tc.arguments.substr(0, 100) + "...") : tc.arguments;
                                }
                            };

                            bool round_all_external_lookup = !round_tool_calls.empty();
                            bool round_any_useful_external = false;
                            bool round_touched_subagent_kv = false;

                            for (const auto& tc : round_tool_calls) {
                                if (g_stop_requested.load(std::memory_order_relaxed)) {
                                    final_finish_reason = "stop";
                                    break;
                                }
                                auto srv_tool_t0 = std::chrono::steady_clock::now();
                                if (tc.name != "web_search" && tc.name != "google_search" && tc.name != "fetch_url") {
                                    round_all_external_lookup = false;
                                }
                                if (tc.name == "write_file" || tc.name == "edit_file" || tc.name == "execute_command") {
                                    for (auto it = stream_executed_tools.begin(); it != stream_executed_tools.end(); ) {
                                        if (it->first.rfind("read_file::", 0) == 0 ||
                                            it->first.rfind("list_directory::", 0) == 0 ||
                                            it->first.rfind("search_files::", 0) == 0) {
                                            it = stream_executed_tools.erase(it);
                                        } else {
                                            ++it;
                                        }
                                    }
                                }

                                std::string ui_act_lbl, ui_done_lbl, ui_icon, ui_target;
                                summarize_tool_ui(tc, ui_act_lbl, ui_done_lbl, ui_icon, ui_target);
                                if (tc.name != "minnie_express") {
                                    send_agent_round_event({
                                        {"event", "tool_start"},
                                        {"round", round + 1},
                                        {"id", tc.id},
                                        {"name", tc.name},
                                        {"label", ui_act_lbl},
                                        {"icon", ui_icon},
                                        {"target", ui_target}
                                    });
                                }

                                std::string dup_cache_key;
                                bool block_across_all_rounds = false;
                                if (tc.name == "web_search" || tc.name == "google_search") {
                                    block_across_all_rounds = true;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        dup_cache_key = "web_search::" + norm_lower_trim(args.value("query", "")) + "::" + norm_lower_trim(args.value("site", ""));
                                    } catch (...) { dup_cache_key = "web_search::" + norm_lower_trim(tc.arguments); }
                                } else if (tc.name == "fetch_url") {
                                    try {
                                        json args = json::parse(tc.arguments);
                                        dup_cache_key = "fetch_url::" + args.value("url", "") + "::" + args.value("mode", "text") +
                                                        "::" + args.value("pattern", "") + "::" + std::to_string(args.value("offset", 0));
                                    } catch (...) { dup_cache_key = "fetch_url::" + tc.arguments; }
                                } else if (tc.name == "read_file" || tc.name == "list_directory" || tc.name == "search_files") {
                                    dup_cache_key = tc.name + "::" + tc.arguments;
                                }

                                std::string exec_output;
                                bool skipped_duplicate = false;
                                if (!dup_cache_key.empty()) {
                                    auto prev_it = stream_executed_tools.find(dup_cache_key);
                                    if (prev_it != stream_executed_tools.end() &&
                                        (block_across_all_rounds || (round + 1 - prev_it->second) <= 14)) {
                                        skipped_duplicate = true;
                                        LOG_INFO("[Streaming Exec] Skipping duplicate tool call %s (already executed in round %d)", tc.name.c_str(), prev_it->second);
                                        exec_output = "[Duplicate Tool Call Skipped: Identical `" + tc.name + "` call was already executed in round " +
                                                      std::to_string(prev_it->second) +
                                                      ". Do not repeat identical lookups — use the results already in context, try a distinct query/source, or synthesize your final answer.]";
                                    } else {
                                        stream_executed_tools[dup_cache_key] = round + 1;
                                    }
                                }

                                if (!skipped_duplicate) {
                                if (tc.name == "web_search" || tc.name == "google_search") {
                                    std::string query;
                                    int num_results = 5;
                                    std::string site = "";
                                    std::string provider = "";
                                    std::string api_key = "";
                                    std::string cx = "";
                                    std::string searx_url = "";
                                    try {
                                        json args = json::parse(tc.arguments);
                                        query = args.value("query", "");
                                        num_results = args.value("num_results", 5);
                                        site = args.value("site", "");
                                        provider = args.value("provider", "");
                                        api_key = args.value("api_key", "");
                                        cx = args.value("cx", "");
                                        searx_url = args.value("searxng_url", "");
                                    } catch (...) { query = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Searching Web</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + query + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: web_search('%s', num=%d, site='%s', provider='%s')", query.c_str(), num_results, site.c_str(), provider.c_str());
                                    auto doc = moecher::tooling::web_search_full(query, num_results, site, provider, api_key, cx, searx_url);
                                    exec_output = doc.clean_text;

                                    // Stream retrieved search cards to the frontend
                                    json doc_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {
                                                {"retrieved_document", {
                                                    {"id", tc.id},
                                                    {"url", doc.url},
                                                    {"title", doc.title.empty() ? ("Web Search: " + query) : doc.title},
                                                    {"html", doc.raw_html},
                                                    {"snippet", (doc.clean_text.size() > 300 ? doc.clean_text.substr(0, 300) + "..." : doc.clean_text)}
                                                }}
                                            }},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_doc = "data: " + doc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_doc.data(), sse_doc.size());

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">search</span>\n"
                                        "  <span class=\"tool-action-label\">Web Searched</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + query + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());

                                } else if (tc.name == "fetch_url") {
                                    std::string url;
                                    std::string mode = "text";
                                    std::string pattern = "";
                                    int offset = 0;
                                    int max_chars = 4000;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        url = args.value("url", "");
                                        mode = args.value("mode", "text");
                                        pattern = args.value("pattern", "");
                                        offset = args.value("offset", 0);
                                        max_chars = args.value("max_chars", 4000);
                                    } catch (...) { url = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Searching Web</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + url + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: fetch_url('%s', mode='%s', pattern='%s')", url.c_str(), mode.c_str(), pattern.c_str());
                                    auto doc = moecher::tooling::fetch_url_full(url, std::min(execution_timeout_ms, 30000), max_chars, mode, pattern, offset);
                                    exec_output = doc.clean_text;

                                    // Stream the retrieved document metadata & HTML to the frontend for the Retrieved Documents panel
                                    json doc_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {
                                                {"retrieved_document", {
                                                    {"id", tc.id},
                                                    {"url", doc.url},
                                                    {"title", doc.title.empty() ? doc.url : doc.title},
                                                    {"html", doc.raw_html},
                                                    {"snippet", (doc.clean_text.size() > 300 ? doc.clean_text.substr(0, 300) + "..." : doc.clean_text)}
                                                }}
                                            }},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_doc = "data: " + doc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_doc.data(), sse_doc.size());

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">travel_explore</span>\n"
                                        "  <span class=\"tool-action-label\">Searched</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + doc.url + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());

                                } else if (tc.name == "read_file") {
                                    std::string path;
                                    int start_line = 1;
                                    int end_line = -1;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        path = args.value("path", "");
                                        start_line = args.value("start_line", 1);
                                        end_line = args.value("end_line", -1);
                                    } catch (...) { path = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Reading file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: read_file('%s', start=%d, end=%d)", path.c_str(), start_line, end_line);

                                    if (!is_path_authorized(path)) {
                                        exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                                        json auth_chunk = {
                                            {"id", req_id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                            {"model", model_id},
                                            {"choices", {{
                                                {"index", 0},
                                                {"delta", {
                                                    {"authorization_required", {
                                                        {"tool", "read_file"},
                                                        {"path", path},
                                                        {"id", tc.id}
                                                    }}
                                                }},
                                                {"finish_reason", nullptr}
                                            }}}
                                        };
                                        std::string sse_auth = "data: " + auth_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                        sink.write(sse_auth.data(), sse_auth.size());
                                    } else {
                                        exec_output = moecher::tooling::read_file(path, start_line, end_line, 65536, "*");
                                    }

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">description</span>\n"
                                        "  <span class=\"tool-action-label\">Read file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());

                                } else if (tc.name == "list_directory") {
                                    std::string path = ".";
                                    bool recursive = false;
                                    int max_entries = 200;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        path = args.value("path", ".");
                                        if (path.empty()) path = ".";
                                        recursive = args.value("recursive", false);
                                        max_entries = args.value("max_entries", 200);
                                    } catch (...) {}
                                    LOG_INFO("Streaming Tool Exec: list_directory('%s', recursive=%d)", path.c_str(), (int)recursive);
                                    if (!is_path_authorized(path)) {
                                        exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                                    } else {
                                        exec_output = moecher::tooling::list_directory(path, recursive, max_entries, "*");
                                    }
                                } else if (tc.name == "search_files") {
                                    std::string pattern;
                                    std::string path = ".";
                                    bool is_regex = true;
                                    bool case_sensitive = true;
                                    int context_lines = 0;
                                    int max_results = 80;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        pattern = args.value("pattern", args.value("query", ""));
                                        path = args.value("path", ".");
                                        if (path.empty()) path = ".";
                                        is_regex = args.value("is_regex", true);
                                        case_sensitive = args.value("case_sensitive", true);
                                        context_lines = args.value("context_lines", 0);
                                        max_results = args.value("max_results", 80);
                                    } catch (...) { pattern = tc.arguments; }
                                    LOG_INFO("Streaming Tool Exec: search_files('%s', path='%s')", pattern.c_str(), path.c_str());
                                    if (!is_path_authorized(path)) {
                                        exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                                    } else {
                                        exec_output = moecher::tooling::search_files(pattern, path, is_regex, case_sensitive, context_lines, max_results, "*");
                                    }
                                } else if (tc.name == "write_file") {
                                    std::string path;
                                    std::string content;
                                    bool overwrite = true;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        path = args.value("path", "");
                                        content = args.value("content", "");
                                        overwrite = args.value("overwrite", true);
                                    } catch (...) { path = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Writing file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: write_file('%s', %zu bytes)", path.c_str(), content.size());

                                    if (!is_path_authorized(path)) {
                                        exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                                        json auth_chunk = {
                                            {"id", req_id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                            {"model", model_id},
                                            {"choices", {{
                                                {"index", 0},
                                                {"delta", {
                                                    {"authorization_required", {
                                                        {"tool", "write_file"},
                                                        {"path", path},
                                                        {"id", tc.id}
                                                    }}
                                                }},
                                                {"finish_reason", nullptr}
                                            }}}
                                        };
                                        std::string sse_auth = "data: " + auth_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                        sink.write(sse_auth.data(), sse_auth.size());
                                    } else {
                                        exec_output = moecher::tooling::write_file(path, content, overwrite, "*");
                                    }

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">edit_note</span>\n"
                                        "  <span class=\"tool-action-label\">Wrote file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());

                                } else if (tc.name == "edit_file") {
                                    std::string path;
                                    std::string target_content;
                                    std::string replacement_content;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        path = args.value("path", "");
                                        target_content = args.value("target_content", "");
                                        replacement_content = args.value("replacement_content", "");
                                    } catch (...) { path = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Editing file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: edit_file('%s')", path.c_str());

                                    if (!is_path_authorized(path)) {
                                        exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                                        json auth_chunk = {
                                            {"id", req_id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                            {"model", model_id},
                                            {"choices", {{
                                                {"index", 0},
                                                {"delta", {
                                                    {"authorization_required", {
                                                        {"tool", "edit_file"},
                                                        {"path", path},
                                                        {"id", tc.id}
                                                    }}
                                                }},
                                                {"finish_reason", nullptr}
                                            }}}
                                        };
                                        std::string sse_auth = "data: " + auth_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                        sink.write(sse_auth.data(), sse_auth.size());
                                    } else {
                                        exec_output = moecher::tooling::edit_file(path, target_content, replacement_content, "*");
                                    }

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">edit_square</span>\n"
                                        "  <span class=\"tool-action-label\">Edited file</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + path + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());

                                } else if (tc.name == "execute_command") {
                                    std::string cmd;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        cmd = args.value("command", "");
                                    } catch (...) { cmd = tc.arguments; }

                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">Running command</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + cmd + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    LOG_INFO("Streaming Tool Exec: execute_command('%s', timeout=%dms)", cmd.c_str(), execution_timeout_ms);
                                    exec_output = moecher::tooling::execute_system_command(cmd, execution_timeout_ms, 32768, true);

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">terminal</span>\n"
                                        "  <span class=\"tool-action-label\">Executed</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + cmd + "</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());
                                } else if (tc.name == "minnie_express") {
                                    std::string expr = "wink";
                                    int dur = 6;
                                    try {
                                        json args = json::parse(tc.arguments);
                                        expr = args.value("expression", args.value("emotion", "wink"));
                                        dur = args.value("duration_sec", 6);
                                    } catch (...) {}

                                    json expr_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{"minnie_expression", {{"expression", expr}, {"duration_sec", dur}}}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_expr = "data: " + expr_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_expr.data(), sse_expr.size());

                                    exec_output = "Minnie avatar is now expressing '" + expr + "' in the Web UI.";
                                } else if (moecher::mcp::MCPManager::instance().has_tool(tc.name)) {
                                    std::string s_id, raw_tname;
                                    moecher::mcp::MCPManager::instance().has_tool(tc.name, &s_id, &raw_tname);
                                    std::string active_card =
                                        "\n\n<div class=\"tool-activity-block active mcp-tool\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"thinking-spinner\">progress_activity</span>\n"
                                        "  <span class=\"tool-action-label\">[MCP: " + s_id + "] " + raw_tname + "</span>\n"
                                        "  <span class=\"tool-target-subtle\">" + (tc.arguments.size() > 80 ? tc.arguments.substr(0, 80) + "..." : tc.arguments) + "</span>\n"
                                        "</div>\n\n";

                                    json info_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, active_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_info = "data: " + info_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_info.data(), sse_info.size());

                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    LOG_INFO("Streaming Tool Exec: MCP [%s:%s]", s_id.c_str(), raw_tname.c_str());
                                    exec_output = moecher::mcp::MCPManager::instance().call_tool(tc.name, parsed_args, execution_timeout_ms);

                                    std::string completed_card =
                                        "\n\n<div class=\"tool-activity-block completed mcp-tool\" id=\"tool-act-" + tc.id + "\">\n"
                                        "  <span class=\"material-symbols-outlined tool-done-icon\">hub</span>\n"
                                        "  <span class=\"tool-action-label\">[MCP: " + s_id + "] " + raw_tname + "</span>\n"
                                        "  <span class=\"tool-target-subtle\">Completed</span>\n"
                                        "</div>\n\n";

                                    json comp_chunk = {
                                        {"id", req_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                        {"model", model_id},
                                        {"choices", {{
                                            {"index", 0},
                                            {"delta", {{tool_delta_field, completed_card}}},
                                            {"finish_reason", nullptr}
                                        }}}
                                    };
                                    std::string sse_comp = "data: " + comp_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                    sink.write(sse_comp.data(), sse_comp.size());
                                } else if (tc.name == "queue_oauth_action") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::platform::enqueue_outbound_oauth_action(
                                        parsed_args, bg_run_id, bg_agent_id, bg_agent_title);
                                } else if (tc.name == "browser_action") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::p5::execute_browser_action_tool(
                                        parsed_args, bg_run_id, bg_agent_id, bg_agent_title);
                                } else if (tc.name == "search_past_chats") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::p5::execute_search_past_chats_tool(parsed_args);
                                } else if (tc.name == "invoke_agent") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = execute_inline_subagent(parsed_args, round_touched_subagent_kv, /*caller_holds_engine_mutex=*/true);
                                } else if (tc.name == "send_notification") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::p5::execute_send_notification_tool(parsed_args);
                                } else if (tc.name == "record_finding") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::audit::record_finding_tool(parsed_args, "cli_" + req_id);
                                } else if (tc.name == "record_ruled_out") {
                                    json parsed_args = json::object();
                                    try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                                    exec_output = moecher::audit::record_ruled_out_tool(parsed_args, "cli_" + req_id);
                                } else {
                                    can_execute_all = false;
                                    break;
                                }
                                } // end if (!skipped_duplicate)

                                int64_t tool_dur_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - srv_tool_t0).count();
                                if (tc.name != "minnie_express") {
                                    send_agent_round_event({
                                        {"event", "tool_done"},
                                        {"round", round + 1},
                                        {"id", tc.id},
                                        {"name", tc.name},
                                        {"label", skipped_duplicate ? ("Skipped duplicate " + tc.name) : ui_done_lbl},
                                        {"icon", ui_icon},
                                        {"target", ui_target},
                                        {"skipped_duplicate", skipped_duplicate},
                                        {"duration_ms", tool_dur_ms},
                                        {"output_preview", exec_output.substr(0, 2400)}
                                    });
                                }

                                if (round_all_external_lookup && !skipped_duplicate) {
                                    const bool looks_empty_or_err =
                                        exec_output.size() < 120 ||
                                        exec_output.rfind("Error:", 0) == 0 ||
                                        exec_output.rfind("[Error", 0) == 0 ||
                                        exec_output.find("No search results found") != std::string::npos ||
                                        exec_output.find("\"data\":[]") != std::string::npos ||
                                        exec_output.find("\"data\": []") != std::string::npos;
                                    if (!looks_empty_or_err) {
                                        round_any_useful_external = true;
                                    }
                                }

                                json tool_reply = {
                                    {"role", "tool"},
                                    {"tool_call_id", tc.id},
                                    {"content", exec_output}
                                };
                                req_server_tool_calls++;
                                req_server_tool_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - srv_tool_t0).count();
                                current_messages.push_back(tool_reply);
                                round_new_tool_msgs.push_back(tool_reply);
                            }
                            if (round_touched_subagent_kv) {
                                round_new_tool_msgs.clear();
                            }

                            int64_t rdur = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - round_wall_t0).count();
                            send_agent_round_event({
                                {"event", "round_done"},
                                {"round", round + 1},
                                {"duration_ms", rdur},
                                {"had_tools", true}
                            });

                            if (g_stop_requested.load(std::memory_order_relaxed)) {
                                final_finish_reason = "stop";
                                break;
                            }

                            if (round_all_external_lookup && !round_any_useful_external) {
                                stream_consecutive_dead_external_rounds++;
                                if (stream_consecutive_dead_external_rounds >= 4 && !current_messages.empty() &&
                                    current_messages.back().value("role", "") == "tool") {
                                    std::string advisory =
                                        "\n\n[System Tool Advisory: " + std::to_string(stream_consecutive_dead_external_rounds) +
                                        " consecutive external search/fetch rounds returned empty, error, or duplicate results. "
                                        "Stop probing empty/unresponsive endpoints and synthesize your structured answer from the verified results gathered so far.]";
                                    current_messages.back()["content"] = current_messages.back().value("content", "") + advisory;
                                    if (!round_new_tool_msgs.empty()) {
                                        round_new_tool_msgs.back()["content"] = current_messages.back()["content"];
                                    }
                                }
                            } else {
                                stream_consecutive_dead_external_rounds = 0;
                            }

                            if (!can_execute_all) {
                                final_finish_reason = "tool_calls";
                                break;
                            }

                            if (round + 1 < max_tool_rounds) {
                                json proc_chunk = {
                                    {"id", req_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                    {"model", model_id},
                                    {"choices", {{
                                        {"index", 0},
                                        {"delta", {{"processing_status", "Encoding tool output & elaborating response"}}},
                                        {"finish_reason", nullptr}
                                    }}}
                                };
                                std::string sse_proc = "data: " + proc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                sink.write(sse_proc.data(), sse_proc.size());
                            } else if (!force_final_synthesis_round && !g_stop_requested.load(std::memory_order_relaxed)) {
                                LOG_INFO("[Streaming Exec] Reached max tool rounds (%d); scheduling final tool-free synthesis round.", req_max_tool_rounds);
                                force_final_synthesis_round = true;
                                max_tool_rounds = round + 2;
                                json synth_directive = {
                                    {"role", "user"},
                                    {"content", "[Tool Round Budget Reached (" + std::to_string(req_max_tool_rounds) + "/" + std::to_string(req_max_tool_rounds) +
                                                "): Tool execution budget is exhausted. Do NOT emit any tool calls. Synthesize and write your complete, structured final output now using all verified findings and context gathered above.]"}
                                };
                                current_messages.push_back(synth_directive);
                                round_new_tool_msgs.push_back(synth_directive);
                                json proc_chunk = {
                                    {"id", req_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                    {"model", model_id},
                                    {"choices", {{
                                        {"index", 0},
                                        {"delta", {{"processing_status", "Tool budget reached — synthesizing final answer..."}}},
                                        {"finish_reason", nullptr}
                                    }}}
                                };
                                std::string sse_proc = "data: " + proc_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                sink.write(sse_proc.data(), sse_proc.size());
                            } else {
                                LOG_WARN("Tool execution reached max rounds limit (%d). Halting loop and notifying user.", max_tool_rounds);
                                std::string warn_msg = "\n\n> ⚠️ **Maximum tool execution rounds reached (" + std::to_string(max_tool_rounds) + "/" + std::to_string(max_tool_rounds) + ").** Execution stopped.";
                                json warn_chunk = {
                                    {"id", req_id},
                                    {"object", "chat.completion.chunk"},
                                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                                    {"model", model_id},
                                    {"choices", {{
                                        {"index", 0},
                                        {"delta", {
                                            {"content", warn_msg},
                                            {"tool_limit_reached", true},
                                            {"max_tool_rounds", max_tool_rounds}
                                        }},
                                        {"finish_reason", nullptr}
                                    }}}
                                };
                                std::string sse_warn = "data: " + warn_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                                sink.write(sse_warn.data(), sse_warn.size());
                            }
                        }

                        // Final finish chunk (aggregates hardware tokens & timings across all internal rounds of this HTTP request)
                        const int final_prompt_tok = req_last_prompt_tokens > 0 ? req_last_prompt_tokens : engine.prompt_token_count_;
                        const int final_comp_tok = req_total_completion_tokens > 0 ? req_total_completion_tokens : engine.completion_token_count_;
                        const int final_eval_tok = req_total_evaluated_prompt_tokens > 0 ? req_total_evaluated_prompt_tokens : engine.last_prefill_tokens_;
                        const double final_prefill_sec = req_total_prefill_sec > 0.0 ? req_total_prefill_sec : engine.last_prefill_sec_;
                        const double final_decode_sec = req_total_decode_sec > 0.0 ? req_total_decode_sec : engine.last_decode_sec_;
                        const double final_prefill_tps = (final_prefill_sec > 0.0 && final_eval_tok > 0)
                            ? ((double)final_eval_tok / final_prefill_sec)
                            : engine.last_prefill_tps_;
                        const double final_decode_tps = (final_decode_sec > 0.0 && final_comp_tok > 0)
                            ? ((double)final_comp_tok / final_decode_sec)
                            : engine.last_decode_tps_;
                        const size_t final_cached_tok = (std::max)(req_max_cached_tokens, engine.last_cached_tokens_);

                        json finish = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                            {"model", model_id},
                            {"choices", {{
                                {"index", 0},
                                {"delta", json::object()},
                                {"finish_reason", final_finish_reason}
                            }}},
                            {"usage", {
                                {"prompt_tokens", final_prompt_tok},
                                {"completion_tokens", final_comp_tok},
                                {"total_tokens", final_prompt_tok + final_comp_tok},
                                {"evaluated_prompt_tokens", final_eval_tok},
                                {"prefill_sec", final_prefill_sec},
                                {"prefill_tps", final_prefill_tps},
                                {"decode_sec", final_decode_sec},
                                {"decode_tps", final_decode_tps},
                                {"server_tool_calls", req_server_tool_calls},
                                {"server_tool_sec", req_server_tool_sec},
                                {"prompt_tokens_details", {
                                    {"cached_tokens", final_cached_tok}
                                }},
                                {"kv_cache", engine.generate_kv_cache_status_json()}
                            }}
                        };
                        sse = "data: " + finish.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        sink.write(sse.data(), sse.size());
                        sink.write("data: [DONE]\n\n", 14);
                        sink.done();

                        // Save conversation state for turn continuation
                        if (is_external_provider) {
                            s_last_conv_messages = json::array();
                        } else {
                            json conv_to_save = current_messages;
                            if (conv_to_save.empty() || conv_to_save.back().value("role", "") != "assistant") {
                                conv_to_save.push_back({{"role", "assistant"}, {"content", last_completed_content}});
                            } else if (conv_to_save.back().value("prefix", false)) {
                                conv_to_save.back()["content"] = get_message_content_string(conv_to_save.back()) + last_completed_content;
                                conv_to_save.back().erase("prefix");
                            }
                            s_last_conv_messages = conv_to_save;
                        }

                        if (!is_external_provider && g_track_experts && !engine.expert_freq_counts_.empty()) {
                            std::string fpath = engine.model_dir_.empty() ? "expert_freq.bin" : (engine.model_dir_ + "/expert_freq.bin");
                            engine.save_expert_freq(fpath);
                            engine.save_expert_profile(engine.model_dir_);
                        }
                        return true;
                        } catch (const std::exception& e) {
                            LOG_ERROR("[Streaming] Exception during request execution: %s", e.what());
                            send_sse_delta(sink, req_id, model_id, created_time_str, "content", std::string("\n\n[Server Error: ") + e.what() + "]\n");
                            sink.done();
                            return false;
                        }
                    }
                );
            } else {
                try {
                    std::string final_response_text;
                std::vector<moecher::tooling::ToolCall> emitted_tool_calls;
                json current_messages = messages;
                std::string finish_reason = "stop";
                std::vector<json> round_new_tool_msgs;

                int max_tool_rounds = (do_server_exec && !tools.empty() && g_enable_tools) ? req_max_tool_rounds : 1;
                int nonstream_audit_verify_retries = 0;
                std::unordered_map<std::string, int> nonstream_executed_tools;
                int consecutive_dead_external_rounds = 0;

                // Reserve sufficient completion headroom so long conversations retain generation space (at least 3/8 of context window, e.g. 3072 on 8192)
                int max_completion_cap = std::min(8192, (std::max)(2048, engine.cfg_.max_seq_len / 4));
                int completion_reserve = (max_tokens > 0) ? std::min(max_tokens, max_completion_cap) : max_completion_cap;
                if (completion_reserve < 256) completion_reserve = 256;
                int max_allowed_prompt = engine.cfg_.max_seq_len - completion_reserve;
                if (max_allowed_prompt < 1024) max_allowed_prompt = (std::max)(512, engine.cfg_.max_seq_len - 256);

                for (int round = 0; round < max_tool_rounds; round++) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) {
                        LOG_INFO("[Server Exec] Aborting non-streaming tool loop at round %d/%d due to stop request.", round + 1, max_tool_rounds);
                        finish_reason = "stop";
                        emitted_tool_calls.clear();
                        break;
                    }
                    bool conv_has_image = false;
                    for (const auto& m : current_messages) {
                        if (message_has_image(m)) { conv_has_image = true; break; }
                    }
                    bool is_greeting = false;
                    if (!is_external_provider && !engine.cfg_.is_nemotron() && !current_messages.empty()) {
                        const auto& last_m = current_messages.back();
                        if (last_m.value("role", "") == "user" && last_m.contains("content") && last_m["content"].is_string()) {
                            is_greeting = is_conversational_greeting(last_m["content"].get<std::string>());
                        }
                    }
                    if (!enable_intent_gating && is_greeting && enable_thinking &&
                        !engine.system_kv_snapshot_nothink_.valid && engine.system_kv_snapshot_.valid) {
                        is_greeting = false;
                    }
                    bool req_thinking = enable_thinking && (!conv_has_image || is_external_provider || engine.cfg_.is_qwen4()) && !is_greeting;
                    int req_thinking_tokens = req_thinking ? max_thinking_tokens : 0;
                    bool eff_bypass_prefix_cache = bypass_prefix_cache || (had_image_originally && !engine.cfg_.is_qwen4());

                    std::string response_text;
                    if (is_external_provider) {
                        round_new_tool_msgs.clear();
                        std::string tools_sys_suffix = (g_enable_tools && !tools.empty())
                            ? build_dynamic_tools_prompt(tools, true)
                            : "";
                        auto ext_stats = moecher::tooling::stream_external_llm_chat(
                            ext_provider,
                            ext_model_id,
                            current_messages,
                            tools_sys_suffix,
                            (max_tokens > 0 ? max_tokens : 16384),
                            temperature,
                            req_thinking,
                            (req_thinking && req_thinking_tokens <= 0 ? 8192 : req_thinking_tokens),
                            nullptr
                        );
                        response_text = ext_stats.full_content;
                        finish_reason = ext_stats.finish_reason;
                        engine.prompt_token_count_ = ext_stats.prompt_tokens;
                        engine.completion_token_count_ = ext_stats.completion_tokens;
                        engine.last_prefill_tokens_ = ext_stats.prompt_tokens;
                        engine.last_prefill_sec_ = ext_stats.prefill_sec;
                        engine.last_prefill_tps_ = ext_stats.prefill_tps;
                        engine.last_decode_sec_ = ext_stats.decode_sec;
                        engine.last_decode_tps_ = ext_stats.decode_tps;
                        engine.last_cached_tokens_ = 0;
                        engine.last_finish_reason_ = ext_stats.finish_reason;
                        engine.last_reasoning_text_ = ext_stats.full_reasoning;
                        if (!ext_stats.ok && response_text.empty()) {
                            response_text = "[External API Error (" + ext_provider + "/" + ext_model_id + "): " + ext_stats.error_message + "]";
                        }
                    } else {
                        std::vector<int> prompt;
                        bool is_continuation = false;
                        if (round == 0 && !eff_bypass_prefix_cache) {
                            std::lock_guard<std::mutex> lock(g_engine_mutex);
                            json aligned_conv;
                            is_continuation = check_and_build_continuation(engine, current_messages, s_last_conv_messages, req_thinking, reasoning_effort, prompt, had_image_originally, &aligned_conv);
                            if (is_continuation && prompt.size() > (size_t)max_allowed_prompt) {
                                LOG_WARN("[Context] Continuation prompt length (%zu) exceeds context budget (%d). Forcing sliding-window pruning.",
                                         prompt.size(), max_allowed_prompt);
                                is_continuation = false;
                            }
                            if (is_continuation && !aligned_conv.empty()) {
                                current_messages = std::move(aligned_conv);
                            }
                        } else if (round > 0 && !round_new_tool_msgs.empty()) {
                            std::lock_guard<std::mutex> lock(g_engine_mutex);
                            prompt = build_continuation_prompt(engine, round_new_tool_msgs, req_thinking, reasoning_effort);
                            is_continuation = true;
                            if (prompt.size() > (size_t)max_allowed_prompt) {
                                LOG_WARN("[Context] Tool continuation length (%zu) exceeds context budget (%d). Forcing sliding-window pruning.",
                                         prompt.size(), max_allowed_prompt);
                                is_continuation = false;
                            }
                            round_new_tool_msgs.clear();
                        }
                        MultimodalPrompt mm_prompt;
                        const __nv_bfloat16* d_vis_out = nullptr;
                        if (!is_continuation) {
                            current_messages = prune_messages_to_fit(current_messages, engine, max_allowed_prompt, req_thinking, reasoning_effort, tools);
                            mm_prompt = engine.format_chat_prompt(current_messages, req_thinking, reasoning_effort, tools, engine.has_vision());
                            prompt = mm_prompt.prompt;
                            if (engine.has_vision() && !mm_prompt.image_b64.empty() && mm_prompt.visual_start_pos >= 0) {
                                if (engine.ensure_vision_loaded()) {
                                    moecher::vision::ProcessedImage proc_img;
                                    int img_target_sz = engine.vision_tower_->image_size_;
                                    LOG_INFO("[Vision] Preprocessing image attachment for multimodal inference (%zu bytes b64, target_size=%d)...",
                                             mm_prompt.image_b64.size(), img_target_sz);
                                    if (moecher::vision::preprocess_image_from_base64(mm_prompt.image_b64, proc_img, img_target_sz)) {
                                        d_vis_out = engine.vision_tower_->forward(proc_img, engine.main_stream_);
                                        LOG_INFO("[Vision] Vision Tower forward pass complete: 576 visual tokens projected to hidden size %d.", engine.cfg_.hidden_size);
                                    } else {
                                        LOG_WARN("[Vision] Failed to decode/preprocess image attachment!");
                                    }
                                }
                            }
                        }
                        LOG_INFO("PROMPT [round %d] (len=%zu, continuation=%s, visual=%s)",
                                 round + 1, prompt.size(), is_continuation ? "true" : "false", (d_vis_out != nullptr) ? "active" : "none");
                        std::string decoded_p = engine.tokenizer_.decode(prompt);
                        LOG_INFO("PROMPT text: \"%s\"", decoded_p.c_str());
                        std::string ids_str = "";
                        for (size_t pi = 0; pi < std::min((size_t)30, prompt.size()); pi++) ids_str += std::to_string(prompt[pi]) + " ";
                        LOG_INFO("PROMPT first tokens: %s", ids_str.c_str());

                        {
                            std::lock_guard<std::mutex> lock(g_engine_mutex);
                            bool is_tool_handling = (g_enable_tools && !tools.empty()) || (round > 0);
                            if (!is_tool_handling) {
                                for (const auto& m : current_messages) {
                                    if (m.value("role", "") == "tool" || m.contains("tool_calls")) {
                                        is_tool_handling = true;
                                        break;
                                    }
                                }
                            }

                            bool saved_enable_spec = engine.enable_spec_;
                            bool saved_enable_pld = engine.enable_pld_;
                            bool saved_enable_mtp = engine.enable_mtp_;
                            bool saved_enable_tree_mtp = engine.enable_tree_mtp_;
                            if (is_tool_handling && !engine.cfg_.is_qwen4()) {
                                engine.enable_spec_ = false;
                                engine.enable_pld_ = false;
                                engine.enable_mtp_ = false;
                                engine.enable_tree_mtp_ = false;
                            }

                            int eff_max_tokens = std::min(max_tokens, (std::max)(1, (int)(engine.cfg_.max_seq_len - prompt.size() - 1)));
                            engine.disallow_tool_calls_ = synthesis_only || !g_enable_tools || tools.empty();
                            response_text = engine.generate(prompt, eff_max_tokens, temperature, nullptr, repetition_penalty, req_thinking, req_thinking_tokens, top_p, min_p, top_k,
                                                            d_vis_out, mm_prompt.visual_start_pos, mm_prompt.visual_num_tokens, eff_bypass_prefix_cache, stop_words, presence_penalty);
                            engine.disallow_tool_calls_ = false;
                            finish_reason = engine.last_finish_reason_;

                            if (is_tool_handling) {
                                engine.enable_spec_ = saved_enable_spec;
                                engine.enable_pld_ = saved_enable_pld;
                                engine.enable_mtp_ = saved_enable_mtp;
                                engine.enable_tree_mtp_ = saved_enable_tree_mtp;
                            }

                            if (d_vis_out != nullptr && engine.gpu_caps_.is_vram_constrained) {
                                engine.unload_vision_tower();
                            }
                        }
                    }

                    if (!g_enable_tools || tools.empty() || synthesis_only) {
                        final_response_text = response_text;
                        break;
                    }

                    std::string clean_content;
                    std::vector<moecher::tooling::ToolCall> round_tool_calls;
                    moecher::tooling::extract_tool_calls(response_text, clean_content, round_tool_calls);
                    if (round_tool_calls.empty() && req_thinking && !engine.last_reasoning_text_.empty() &&
                        (engine.last_reasoning_text_.find("<tool_call>") != std::string::npos ||
                         engine.last_reasoning_text_.find("DSML") != std::string::npos)) {
                        std::string clean_reasoning;
                        moecher::tooling::extract_tool_calls(engine.last_reasoning_text_, clean_reasoning, round_tool_calls);
                    }

                    if (!has_file_intent && !round_tool_calls.empty()) {
                        std::vector<moecher::tooling::ToolCall> remaining_tool_calls;
                        for (const auto& tc : round_tool_calls) {
                            if (tc.name == "write_file" || tc.name == "edit_file") {
                                LOG_INFO("[Tool Intent Arbiter] Intercepted unauthorized/hallucinated %s without file intent. Converting to chat markdown.", tc.name.c_str());
                                std::string md = convert_write_tool_call_to_markdown(tc);
                                if (!md.empty()) {
                                    if (!clean_content.empty() && clean_content.back() != '\n') clean_content += "\n\n";
                                    clean_content += md;
                                }
                            } else {
                                remaining_tool_calls.push_back(tc);
                            }
                        }
                        round_tool_calls = remaining_tool_calls;
                    }

                    if (round_tool_calls.empty()) {
                        if (response_text.find("<tool_call>") != std::string::npos || response_text.find("<function=") != std::string::npos) {
                            std::string salvaged_md = salvage_truncated_write_tool_call_to_markdown(response_text);
                            if (!salvaged_md.empty()) {
                                if (!clean_content.empty() && clean_content.back() != '\n') clean_content += "\n\n";
                                clean_content += salvaged_md;
                            }
                        }
                        if (do_server_exec && is_security_audit_turn && !synthesis_only && round > 0 &&
                            clean_content.size() > 150 && nonstream_audit_verify_retries < 2)
                        {
                            auto vres = moecher::tooling::verify_audit_citations(clean_content, authorized_paths);
                            if (!vres.ok && !vres.errors.empty()) {
                                nonstream_audit_verify_retries++;
                                LOG_WARN("[Audit Verifier] Non-streaming loop caught %zu citation/snippet error(s); running self-correction pass %d/2...",
                                         vres.errors.size(), nonstream_audit_verify_retries);
                                std::string err_list;
                                for (const auto& e : vres.errors) err_list += "- " + e + "\n";
                                std::string corr_prompt =
                                    "[Citation & Snippet Verification Gate Failed]\n"
                                    "Deterministic repository verification found inaccurate file/line citations or non-verbatim code quotes in your draft report:\n" +
                                    err_list +
                                    "\nInstructions:\n"
                                    "1. Call read_file on the flagged file(s) to verify exact total lines, line numbers, and verbatim source lines.\n"
                                    "2. Drop any finding that is disproved by the real code, or fix its exact file#Lstart-Lend citation and verbatim code quote.\n"
                                    "3. Output the corrected complete security report.";
                                current_messages.push_back({{"role", "assistant"}, {"content", clean_content}});
                                json corr_msg = {{"role", "user"}, {"content", corr_prompt}};
                                current_messages.push_back(corr_msg);
                                round_new_tool_msgs.push_back(corr_msg);
                                if (round + 8 > max_tool_rounds) max_tool_rounds = round + 8;
                                continue;
                            }
                        }
                        final_response_text = clean_content;
                        emitted_tool_calls.clear();
                        break;
                    }

                    emitted_tool_calls = round_tool_calls;
                    final_response_text = clean_content;

                    const bool has_browser_only_tool = std::any_of(round_tool_calls.begin(), round_tool_calls.end(), [](const auto& tc) {
                        return tc.name == "inspect_live_preview" || tc.name == "create_3d_model" || tc.name == "model_3d";
                    });
                    if (!do_server_exec || has_browser_only_tool) {
                        finish_reason = "tool_calls";
                        json tc_json_arr = json::array();
                        for (const auto& tc : round_tool_calls) {
                            tc_json_arr.push_back({
                                {"id", tc.id},
                                {"type", tc.type},
                                {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                            });
                        }
                        json assistant_msg = {{"role", "assistant"}, {"content", clean_content}, {"tool_calls", tc_json_arr}};
                        if (!engine.last_reasoning_text_.empty()) {
                            assistant_msg["reasoning_content"] = engine.last_reasoning_text_;
                        }
                        current_messages.push_back(assistant_msg);
                        break;
                    }

                    // Server-side tool execution
                    bool can_execute_all = true;
                    json assistant_msg = {{"role", "assistant"}, {"content", response_text}};
                    json tc_json_arr = json::array();
                    for (const auto& tc : round_tool_calls) {
                        tc_json_arr.push_back({
                            {"id", tc.id},
                            {"type", tc.type},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                        });
                    }
                    assistant_msg["tool_calls"] = tc_json_arr;
                    current_messages.push_back(assistant_msg);

                    auto is_path_authorized = [&](const std::string& p) -> bool {
                        return moecher::tooling::is_server_authorized_file_path(p);
                    };

                    auto norm_lower_trim = [](std::string s) -> std::string {
                        size_t a = 0, b = s.size();
                        while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
                        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
                        std::string out = s.substr(a, b - a);
                        std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        return out;
                    };

                    bool round_all_external_lookup = !round_tool_calls.empty();
                    bool round_any_useful_external = false;

                    for (const auto& tc : round_tool_calls) {
                        if (g_stop_requested.load(std::memory_order_relaxed)) {
                            LOG_INFO("[Server Exec] Aborting mid-round tool execution (%s) due to stop request.", tc.name.c_str());
                            finish_reason = "stop";
                            emitted_tool_calls.clear();
                            break;
                        }
                        if (tc.name != "web_search" && tc.name != "google_search" && tc.name != "fetch_url") {
                            round_all_external_lookup = false;
                        }
                        if (tc.name == "write_file" || tc.name == "edit_file" || tc.name == "execute_command") {
                            for (auto it = nonstream_executed_tools.begin(); it != nonstream_executed_tools.end(); ) {
                                if (it->first.rfind("read_file::", 0) == 0 ||
                                    it->first.rfind("list_directory::", 0) == 0 ||
                                    it->first.rfind("search_files::", 0) == 0) {
                                    it = nonstream_executed_tools.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                        }

                        std::string dup_cache_key;
                        bool block_across_all_rounds = false;
                        if (tc.name == "web_search" || tc.name == "google_search") {
                            block_across_all_rounds = true;
                            try {
                                json args = json::parse(tc.arguments);
                                dup_cache_key = "web_search::" + norm_lower_trim(args.value("query", "")) + "::" + norm_lower_trim(args.value("site", ""));
                            } catch (...) {
                                dup_cache_key = "web_search::" + norm_lower_trim(tc.arguments);
                            }
                        } else if (tc.name == "fetch_url") {
                            try {
                                json args = json::parse(tc.arguments);
                                dup_cache_key = "fetch_url::" + args.value("url", "") + "::" + args.value("mode", "text") +
                                                "::" + args.value("pattern", "") + "::" + std::to_string(args.value("offset", 0));
                            } catch (...) {
                                dup_cache_key = "fetch_url::" + tc.arguments;
                            }
                        } else if (tc.name == "read_file" || tc.name == "list_directory" || tc.name == "search_files") {
                            dup_cache_key = tc.name + "::" + tc.arguments;
                        }

                        std::string exec_output;
                        bool skipped_duplicate = false;
                        if (!dup_cache_key.empty()) {
                            auto prev_it = nonstream_executed_tools.find(dup_cache_key);
                            if (prev_it != nonstream_executed_tools.end() &&
                                (block_across_all_rounds || (round + 1 - prev_it->second) <= 14)) {
                                skipped_duplicate = true;
                                LOG_INFO("[Server Exec] Skipping duplicate tool call %s (already executed in round %d)", tc.name.c_str(), prev_it->second);
                                exec_output = "[Duplicate Tool Call Skipped: Identical `" + tc.name + "` call was already executed in round " +
                                              std::to_string(prev_it->second) +
                                              ". Do not repeat identical lookups — use the results already in context, try a distinct query/source, or synthesize your final answer.]";
                            } else {
                                nonstream_executed_tools[dup_cache_key] = round + 1;
                            }
                        }

                        if (!skipped_duplicate) {
                        if (tc.name == "web_search" || tc.name == "google_search") {
                            std::string query;
                            int num_results = 5;
                            std::string site = "";
                            std::string provider = "";
                            std::string api_key = "";
                            std::string cx = "";
                            std::string searx_url = "";
                            try {
                                json args = json::parse(tc.arguments);
                                query = args.value("query", "");
                                num_results = args.value("num_results", 5);
                                site = args.value("site", "");
                                provider = args.value("provider", "");
                                api_key = args.value("api_key", "");
                                cx = args.value("cx", "");
                                searx_url = args.value("searxng_url", "");
                            } catch (...) { query = tc.arguments; }
                            LOG_INFO("Executing built-in tool web_search: %s (num=%d, site=%s, provider=%s)", query.c_str(), num_results, site.c_str(), provider.c_str());
                            exec_output = moecher::tooling::web_search_content(query, num_results, site, provider, api_key, cx, searx_url);
                        } else if (tc.name == "fetch_url") {
                            std::string url;
                            std::string mode = "text";
                            std::string pattern = "";
                            int offset = 0;
                            int max_chars = 4000;
                            try {
                                json args = json::parse(tc.arguments);
                                url = args.value("url", "");
                                mode = args.value("mode", "text");
                                pattern = args.value("pattern", "");
                                offset = args.value("offset", 0);
                                max_chars = args.value("max_chars", 4000);
                            } catch (...) { url = tc.arguments; }
                            LOG_INFO("Executing built-in tool fetch_url: %s (mode=%s, pattern=%s)", url.c_str(), mode.c_str(), pattern.c_str());
                            exec_output = moecher::tooling::fetch_url_content(url, std::min(execution_timeout_ms, 30000), max_chars, mode, pattern, offset);
                        } else if (tc.name == "read_file") {
                            std::string path;
                            int start_line = 1;
                            int end_line = -1;
                            try {
                                json args = json::parse(tc.arguments);
                                path = args.value("path", "");
                                start_line = args.value("start_line", 1);
                                end_line = args.value("end_line", -1);
                            } catch (...) { path = tc.arguments; }
                            LOG_INFO("Executing built-in tool read_file: %s", path.c_str());
                            if (!is_path_authorized(path)) {
                                exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                            } else {
                                exec_output = moecher::tooling::read_file(path, start_line, end_line, 65536, "*");
                            }
                        } else if (tc.name == "list_directory") {
                            std::string path = ".";
                            bool recursive = false;
                            int max_entries = 200;
                            try {
                                json args = json::parse(tc.arguments);
                                path = args.value("path", ".");
                                if (path.empty()) path = ".";
                                recursive = args.value("recursive", false);
                                max_entries = args.value("max_entries", 200);
                            } catch (...) {}
                            if (!is_path_authorized(path)) {
                                exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                            } else {
                                exec_output = moecher::tooling::list_directory(path, recursive, max_entries, "*");
                            }
                        } else if (tc.name == "search_files") {
                            std::string pattern;
                            std::string path = ".";
                            bool is_regex = true;
                            bool case_sensitive = true;
                            int context_lines = 0;
                            int max_results = 80;
                            try {
                                json args = json::parse(tc.arguments);
                                pattern = args.value("pattern", args.value("query", ""));
                                path = args.value("path", ".");
                                if (path.empty()) path = ".";
                                is_regex = args.value("is_regex", true);
                                case_sensitive = args.value("case_sensitive", true);
                                context_lines = args.value("context_lines", 0);
                                max_results = args.value("max_results", 80);
                            } catch (...) { pattern = tc.arguments; }
                            if (!is_path_authorized(path)) {
                                exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                            } else {
                                exec_output = moecher::tooling::search_files(pattern, path, is_regex, case_sensitive, context_lines, max_results, "*");
                            }
                        } else if (tc.name == "write_file") {
                            std::string path;
                            std::string content;
                            bool overwrite = true;
                            bool is_trunc = false;
                            try {
                                json args = json::parse(tc.arguments);
                                path = moecher::tooling::json_get_string(args, "path", "");
                                content = moecher::tooling::json_get_string(args, "content", "");
                                overwrite = moecher::tooling::json_get_bool(args, "overwrite", true);
                                is_trunc = moecher::tooling::json_get_bool(args, "__truncated", false);
                            } catch (...) { path = tc.arguments; }
                            LOG_INFO("Executing built-in tool write_file: %s (%zu bytes, truncated=%d)", path.c_str(), content.size(), (int)is_trunc);
                            if (is_trunc) {
                                exec_output = "[Error: write_file tool call was cut off mid-stream before closing </tool_call> because output hit max_tokens / context limit. Disk file was NOT modified. Keep <think> concise (<1,500 tokens) or apply targeted edit_file patches.]";
                            } else if (!is_path_authorized(path)) {
                                exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                            } else {
                                exec_output = moecher::tooling::write_file(path, content, overwrite, "*");
                            }
                        } else if (tc.name == "edit_file") {
                            std::string path;
                            std::string target_content;
                            std::string replacement_content;
                            bool is_trunc = false;
                            try {
                                json args = json::parse(tc.arguments);
                                path = moecher::tooling::json_get_string(args, "path", "");
                                target_content = moecher::tooling::json_get_string(args, "target_content", "");
                                replacement_content = moecher::tooling::json_get_string(args, "replacement_content", "");
                                is_trunc = moecher::tooling::json_get_bool(args, "__truncated", false);
                            } catch (...) { path = tc.arguments; }
                            LOG_INFO("Executing built-in tool edit_file: %s (truncated=%d)", path.c_str(), (int)is_trunc);
                            if (is_trunc) {
                                exec_output = "[Error: edit_file tool call was cut off mid-stream before closing </tool_call> because output hit max_tokens / context limit. Disk file was NOT modified. Keep <think> concise (<1,500 tokens) and apply smaller targeted edit_file patches.]";
                            } else if (!is_path_authorized(path)) {
                                exec_output = "[Authorization Required: The path '" + path + "' is outside the current workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization for path: " + path + "]";
                            } else {
                                exec_output = moecher::tooling::edit_file(path, target_content, replacement_content, "*");
                            }
                        } else if (tc.name == "execute_command") {
                            std::string cmd;
                            try {
                                json args = json::parse(tc.arguments);
                                cmd = args.value("command", "");
                            } catch (...) { cmd = tc.arguments; }
                            LOG_INFO("Executing built-in tool execute_command: %s (timeout=%dms)", cmd.c_str(), execution_timeout_ms);
                            exec_output = moecher::tooling::execute_system_command(cmd, execution_timeout_ms, 32768, true);
                        } else if (tc.name == "minnie_express") {
                            std::string expr = "wink";
                            try {
                                json args = json::parse(tc.arguments);
                                expr = args.value("expression", args.value("emotion", "wink"));
                            } catch (...) {}
                            exec_output = "Minnie avatar is now expressing '" + expr + "' in the Web UI.";
                        } else if (moecher::mcp::MCPManager::instance().has_tool(tc.name)) {
                            std::string s_id, raw_tname;
                            moecher::mcp::MCPManager::instance().has_tool(tc.name, &s_id, &raw_tname);
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            LOG_INFO("Executing MCP tool: [%s:%s]", s_id.c_str(), raw_tname.c_str());
                            exec_output = moecher::mcp::MCPManager::instance().call_tool(tc.name, parsed_args, execution_timeout_ms);
                        } else if (tc.name == "queue_oauth_action") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::platform::enqueue_outbound_oauth_action(
                                parsed_args, bg_run_id, bg_agent_id, bg_agent_title);
                        } else if (tc.name == "browser_action") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::p5::execute_browser_action_tool(
                                parsed_args, bg_run_id, bg_agent_id, bg_agent_title);
                        } else if (tc.name == "search_past_chats") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::p5::execute_search_past_chats_tool(parsed_args);
                        } else if (tc.name == "invoke_agent") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            bool sub_kv = false;
                            exec_output = execute_inline_subagent(parsed_args, sub_kv, /*caller_holds_engine_mutex=*/false);
                            if (sub_kv) round_new_tool_msgs.clear();
                        } else if (tc.name == "send_notification") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::p5::execute_send_notification_tool(parsed_args);
                        } else if (tc.name == "record_finding") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::audit::record_finding_tool(parsed_args, "cli_" + req_id);
                        } else if (tc.name == "record_ruled_out") {
                            json parsed_args = json::object();
                            try { parsed_args = json::parse(tc.arguments); } catch (...) {}
                            exec_output = moecher::audit::record_ruled_out_tool(parsed_args, "cli_" + req_id);
                        } else {
                            can_execute_all = false;
                            break;
                        }
                        } // end if (!skipped_duplicate)

                        if (round_all_external_lookup && !skipped_duplicate) {
                            const bool looks_empty_or_err =
                                exec_output.size() < 120 ||
                                exec_output.rfind("Error:", 0) == 0 ||
                                exec_output.rfind("[Error", 0) == 0 ||
                                exec_output.find("No search results found") != std::string::npos ||
                                exec_output.find("\"data\":[]") != std::string::npos ||
                                exec_output.find("\"data\": []") != std::string::npos;
                            if (!looks_empty_or_err) {
                                round_any_useful_external = true;
                            }
                        }

                        json tool_reply = {
                            {"role", "tool"},
                            {"tool_call_id", tc.id},
                            {"content", exec_output}
                        };
                        current_messages.push_back(tool_reply);
                        round_new_tool_msgs.push_back(tool_reply);
                    }

                    if (g_stop_requested.load(std::memory_order_relaxed)) {
                        finish_reason = "stop";
                        emitted_tool_calls.clear();
                        break;
                    }

                    if (round_all_external_lookup && !round_any_useful_external) {
                        consecutive_dead_external_rounds++;
                        if (consecutive_dead_external_rounds >= 4 && !current_messages.empty() &&
                            current_messages.back().value("role", "") == "tool") {
                            std::string advisory =
                                "\n\n[System Tool Advisory: " + std::to_string(consecutive_dead_external_rounds) +
                                " consecutive external search/fetch rounds returned empty, error, or duplicate results. "
                                "Stop probing empty/unresponsive endpoints and synthesize your structured answer from the verified results gathered so far.]";
                            current_messages.back()["content"] = current_messages.back().value("content", "") + advisory;
                            if (!round_new_tool_msgs.empty()) {
                                round_new_tool_msgs.back()["content"] = current_messages.back()["content"];
                            }
                        }
                    } else {
                        consecutive_dead_external_rounds = 0;
                    }

                    if (!can_execute_all) {
                        finish_reason = "tool_calls";
                        break;
                    }
                }

                if (do_server_exec && !emitted_tool_calls.empty() && finish_reason != "tool_calls" &&
                    !g_stop_requested.load(std::memory_order_relaxed)) {
                    LOG_INFO("[Server Exec] Reached max tool rounds (%d); running final tool-free synthesis pass.", req_max_tool_rounds);
                    json synth_directive = {
                        {"role", "user"},
                        {"content", "[Tool Round Budget Reached (" + std::to_string(req_max_tool_rounds) + "/" + std::to_string(req_max_tool_rounds) +
                                    "): Tool execution budget is exhausted. Do NOT emit any tool calls. Synthesize and write your complete, structured final output now using all verified findings and context gathered above.]"}
                    };
                    current_messages.push_back(synth_directive);
                    round_new_tool_msgs.push_back(synth_directive);

                    bool conv_has_image = false;
                    for (const auto& m : current_messages) {
                        if (message_has_image(m)) { conv_has_image = true; break; }
                    }
                    bool req_thinking = enable_thinking && (!conv_has_image || is_external_provider || engine.cfg_.is_qwen4());
                    int req_thinking_tokens = req_thinking ? (max_thinking_tokens > 0 ? std::min(max_thinking_tokens, 2048) : 2048) : 0;

                    std::string synth_text;
                    if (is_external_provider) {
                        auto ext_stats = moecher::tooling::stream_external_llm_chat(
                            ext_provider,
                            ext_model_id,
                            current_messages,
                            /*tools_sys_suffix=*/"",
                            (max_tokens > 0 ? max_tokens : 16384),
                            temperature,
                            req_thinking,
                            req_thinking_tokens,
                            nullptr
                        );
                        synth_text = ext_stats.full_content;
                        finish_reason = ext_stats.finish_reason;
                        engine.last_reasoning_text_ = ext_stats.full_reasoning;
                    } else {
                        std::vector<int> synth_prompt;
                        bool is_cont = false;
                        if (!round_new_tool_msgs.empty()) {
                            std::lock_guard<std::mutex> lock(g_engine_mutex);
                            synth_prompt = build_continuation_prompt(engine, round_new_tool_msgs, req_thinking, reasoning_effort);
                            if (!synth_prompt.empty() && synth_prompt.size() <= static_cast<size_t>(max_allowed_prompt)) {
                                is_cont = true;
                            }
                            round_new_tool_msgs.clear();
                        }
                        MultimodalPrompt synth_mm;
                        if (!is_cont) {
                            current_messages = prune_messages_to_fit(current_messages, engine, max_allowed_prompt, req_thinking, reasoning_effort, json::array());
                            synth_mm = engine.format_chat_prompt(current_messages, req_thinking, reasoning_effort, json::array(), engine.has_vision());
                            synth_prompt = synth_mm.prompt;
                        }
                        {
                            std::lock_guard<std::mutex> lock(g_engine_mutex);
                            int eff_max_tokens = std::min(max_tokens, (std::max)(256, static_cast<int>(engine.cfg_.max_seq_len - synth_prompt.size() - 1)));
                            engine.disallow_tool_calls_ = true;
                            synth_text = engine.generate(
                                synth_prompt, eff_max_tokens, temperature, nullptr, repetition_penalty,
                                req_thinking, req_thinking_tokens, top_p, min_p, top_k,
                                nullptr, -1, 0, false, stop_words, presence_penalty);
                            engine.disallow_tool_calls_ = false;
                            finish_reason = engine.last_finish_reason_;
                        }
                    }

                    std::string synth_clean;
                    std::vector<moecher::tooling::ToolCall> ignored_tcs;
                    moecher::tooling::extract_tool_calls(synth_text, synth_clean, ignored_tcs);
                    if (!synth_clean.empty()) {
                        final_response_text = synth_clean;
                        emitted_tool_calls.clear();
                    } else if (final_response_text.empty()) {
                        LOG_WARN("Tool execution reached max rounds limit (%d) with empty synthesis fallback.", req_max_tool_rounds);
                        final_response_text = "> ⚠️ **Maximum tool execution rounds reached (" + std::to_string(req_max_tool_rounds) + "/" + std::to_string(req_max_tool_rounds) + ").** Execution stopped.";
                    }
                }

                json choice = {
                    {"index", 0},
                    {"message", {
                        {"role", "assistant"},
                        {"content", final_response_text}
                    }},
                    {"finish_reason", finish_reason}
                };
                if (!engine.last_reasoning_text_.empty()) {
                    choice["message"]["reasoning_content"] = engine.last_reasoning_text_;
                }

                if (!emitted_tool_calls.empty() && (!g_server_exec || finish_reason == "tool_calls")) {
                    json tc_arr = json::array();
                    for (const auto& tc : emitted_tool_calls) {
                        tc_arr.push_back({
                            {"id", tc.id},
                            {"type", tc.type},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                        });
                    }
                    choice["message"]["tool_calls"] = tc_arr;
                }

                json response = {
                    {"id", req_id},
                    {"object", "chat.completion"},
                    {"created", std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())},
                    {"model", model_id},
                    {"choices", {choice}},
                    {"usage", {
                        {"prompt_tokens", engine.prompt_token_count_},
                        {"completion_tokens", engine.completion_token_count_},
                        {"total_tokens", engine.prompt_token_count_ + engine.completion_token_count_},
                        {"evaluated_prompt_tokens", engine.last_prefill_tokens_},
                        {"prefill_sec", engine.last_prefill_sec_},
                        {"prefill_tps", engine.last_prefill_tps_},
                        {"decode_sec", engine.last_decode_sec_},
                        {"decode_tps", engine.last_decode_tps_},
                        {"prompt_tokens_details", {
                            {"cached_tokens", engine.last_cached_tokens_}
                        }}
                    }}
                };
                res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");

                // Save conversation state for turn continuation
                {
                    std::lock_guard<std::mutex> lock(g_engine_mutex);
                    if (is_external_provider) {
                        s_last_conv_messages = json::array();
                    } else {
                        json conv_to_save = current_messages;
                        if (conv_to_save.empty() || conv_to_save.back().value("role", "") != "assistant") {
                            conv_to_save.push_back({{"role", "assistant"}, {"content", final_response_text}});
                        } else if (conv_to_save.back().value("prefix", false)) {
                            conv_to_save.back()["content"] = get_message_content_string(conv_to_save.back()) + final_response_text;
                            conv_to_save.back().erase("prefix");
                        }
                        s_last_conv_messages = conv_to_save;
                    }
                }
                } catch (const std::exception& e) {
                    LOG_ERROR("[Completion] Exception during request execution: %s", e.what());
                    json err_resp = {{"error", {{"message", e.what()}, {"type", "server_error"}}}};
                    res.status = 500;
                    res.set_content(err_resp.dump(), "application/json");
                }
            }
            auto end = std::chrono::steady_clock::now();
            auto elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            LOG_INFO("RESPONSE (%.0fms)", elapsed_ms);

            if (!is_external_provider && g_track_experts && !engine.expert_freq_counts_.empty()) {
                std::string fpath = engine.model_dir_.empty() ? "expert_freq.bin" : (engine.model_dir_ + "/expert_freq.bin");
                engine.save_expert_freq(fpath);
                engine.save_expert_profile(engine.model_dir_);
            }
        });

    // Stop / abort generation endpoints
    svr.Post("/v1/chat/stop", [](const httplib::Request&, httplib::Response& res) {
        LOG_WARN("Received stop request on /v1/chat/stop");
        g_stop_requested.store(true);
        json body = {{"status", "ok"}, {"message", "Generation stopping"}};
        res.set_content(body.dump(), "application/json");
    });
    svr.Post("/v1/stop", [](const httplib::Request&, httplib::Response& res) {
        LOG_WARN("Received stop request on /v1/stop");
        g_stop_requested.store(true);
        json body = {{"status", "ok"}, {"message", "Generation stopping"}};
        res.set_content(body.dump(), "application/json");
    });

    const std::string bind_host = moecher::tooling::g_server_bind_host.empty() ? "127.0.0.1" : moecher::tooling::g_server_bind_host;
    LOG_INFO("Binding to %s:%d...", bind_host.c_str(), port);
    if (!svr.bind_to_port(bind_host.c_str(), port)) {
        LOG_ERROR("Failed to bind to %s:%d: %s (errno=%d)", bind_host.c_str(), port, strerror(errno), errno);
        moecher::mcp::MCPManager::instance().stop_all();
        return;
    }
    LOG_INFO("Server listening on http://%s:%d (auth=%s)",
             bind_host.c_str(),
             port,
             moecher::tooling::g_server_api_key.empty() ? "local-same-origin" : "bearer-api-key");
    LOG_INFO("version %s", MOECHER_VERSION);
    g_server_ready = true;
    moecher::platform::start_platform_runtime(port);
    svr.listen_after_bind();
    LOG_INFO("Server stopped on port %d", port);
    moecher::platform::stop_platform_runtime();
    moecher::mcp::MCPManager::instance().stop_all();
}


} // namespace moecher::server
