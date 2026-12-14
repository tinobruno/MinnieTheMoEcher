#pragma once

#include <string>
#include <vector>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include "../../tokenizer.hpp"
#include "../../multimodal.hpp"
#include "../../agentic.hpp"

namespace moecher {
namespace qwen4 {

// ============================================================================
// Official Qwen4 Chat Protocol Encoder & Producer Sampling Defaults
// ============================================================================
// Exact C++ port of Alibaba's `encoding_qwen4.py` (`Qwen4ChatEncoder`):
//   1. Normalizes `(enable_thinking, reasoning_effort)` -> {"xhigh","high","low","off"}
//      and prepends `<|im_start|>system\nReasoning effort is set to {level}.`
//   2. Attaches `# Tools ... <tools>...</tools>` to the leading `system` turn (`msgs[0]`).
//   3. Reorders consecutive `tool` turns by `tool_call_id` to match preceding
//      assistant `tool_calls`, rendering `<|im_start|>tool\n{content}\n<|im_end|>\n`
//      (legacy `<tool_response>` is NOT used in Qwen4).
//   4. Renders historical assistant turns with `<think>{reasoning}</think>{content}`
//      + XML `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`
//      + `<|im_end|>\n`.
//   5. Appends generation prompt `<|im_start|>assistant\n<think>` (or
//      `<|im_start|>assistant\n<think></think>` when `reasoning_effort == "off"`).
//   6. Enforces anti-injection segment tokenization: `allow_special = true` ONLY
//      on protocol scaffolding; `encode_ordinary` (`allow_special = false`) on
//      all user/system/tool/reasoning/content data segments.
// ============================================================================

struct Qwen4Segment {
    std::string text;
    bool allow_special = false;
    bool is_vision_pad = false;
    int vision_pad_count = 0;
};

inline std::string normalize_qwen4_reasoning_effort(
    bool enable_thinking,
    const std::string& raw_effort)
{
    if (!enable_thinking) {
        return "off";
    }
    std::string eff = raw_effort;
    std::transform(eff.begin(), eff.end(), eff.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (eff == "off" || eff == "none" || eff == "disabled") return "off";
    if (eff == "xhigh" || eff == "max") return "xhigh";
    if (eff == "low") return "low";
    if (eff == "medium" || eff == "high" || eff.empty()) return "high";
    return "high";
}

inline std::string trim_outer_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) b++;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) e--;
    return s.substr(b, e - b);
}

inline std::string trim_leading_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) b++;
    return s.substr(b);
}

inline std::string dump_python_json(const nlohmann::json& j, int schema_depth = 0) {
    if (j.is_null()) return "null";
    if (j.is_boolean()) return j.get<bool>() ? "true" : "false";
    if (j.is_number() || j.is_string()) return j.dump();
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) s += ", ";
            s += dump_python_json(j[i], schema_depth);
        }
        s += "]";
        return s;
    }
    if (j.is_object()) {
        // Preserve standard OpenAI tool-schema key ordering when serializing nlohmann::json objects
        static const char* const kTopOrder[]   = {"type", "function"};
        static const char* const kFnOrder[]    = {"name", "description", "parameters", "strict"};
        static const char* const kParamOrder[] = {"type", "description", "properties", "required", "additionalProperties", "enum"};

        std::vector<std::string> keys;
        keys.reserve(j.size());
        auto push_preferred = [&](const char* const* arr, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                if (j.contains(arr[i])) keys.push_back(arr[i]);
            }
        };
        if (schema_depth == 1)      push_preferred(kTopOrder, sizeof(kTopOrder) / sizeof(kTopOrder[0]));
        else if (schema_depth == 2) push_preferred(kFnOrder, sizeof(kFnOrder) / sizeof(kFnOrder[0]));
        else if (schema_depth == 3) push_preferred(kParamOrder, sizeof(kParamOrder) / sizeof(kParamOrder[0]));

        for (auto it = j.begin(); it != j.end(); ++it) {
            if (std::find(keys.begin(), keys.end(), it.key()) == keys.end()) {
                keys.push_back(it.key());
            }
        }
        std::string s = "{";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) s += ", ";
            const auto& k = keys[i];
            int next_depth = 0;
            if (schema_depth == 1 && k == "function") next_depth = 2;
            else if (schema_depth == 2 && k == "parameters") next_depth = 3;
            else if (schema_depth == 3 && k == "properties") next_depth = 4;
            else if (schema_depth == 4) next_depth = 3;
            s += nlohmann::json(k).dump() + ": " + dump_python_json(j[k], next_depth);
        }
        s += "}";
        return s;
    }
    return j.dump();
}

inline std::string dump_python_ordered_json(const nlohmann::ordered_json& j) {
    if (j.is_null()) return "null";
    if (j.is_boolean()) return j.get<bool>() ? "true" : "false";
    if (j.is_number() || j.is_string()) return j.dump();
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) s += ", ";
            s += dump_python_ordered_json(j[i]);
        }
        s += "]";
        return s;
    }
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            s += nlohmann::json(it.key()).dump() + ": " + dump_python_ordered_json(it.value());
        }
        s += "}";
        return s;
    }
    return j.dump();
}

inline std::string json_val_as_text(const nlohmann::json& v) {
    if (v.is_string()) return v.get<std::string>();
    return dump_python_json(v);
}

inline std::string ordered_json_val_as_text(const nlohmann::ordered_json& v) {
    if (v.is_string()) return v.get<std::string>();
    return dump_python_ordered_json(v);
}

inline nlohmann::json normalize_qwen4_tools(const nlohmann::json& tools) {
    nlohmann::json out = nlohmann::json::array();
    if (tools.is_null() || !tools.is_array() || tools.empty()) return out;
    nlohmann::json resolved = moecher::agentic::resolve_canonical_tools(tools);
    if (!resolved.is_array()) return out;
    for (const auto& t : resolved) {
        if (!t.is_object()) continue;
        if (t.value("type", "") == "function" && t.contains("function")) {
            out.push_back(t);
        } else if (t.contains("function")) {
            out.push_back({{"type", "function"}, {"function", t["function"]}});
        } else {
            out.push_back({{"type", "function"}, {"function", t}});
        }
    }
    return out;
}

inline std::vector<nlohmann::json> reorder_qwen4_tool_results(const nlohmann::json& messages) {
    std::vector<nlohmann::json> out;
    if (!messages.is_array()) return out;
    std::unordered_map<std::string, int> id_pos;
    const size_t n = messages.size();
    size_t i = 0;
    while (i < n) {
        const auto& m = messages[i];
        std::string role = m.value("role", "user");
        if (role == "function") role = "tool";

        if (role == "assistant") {
            id_pos.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                int pos = 1;
                for (const auto& tc : m["tool_calls"]) {
                    if (tc.is_object() && tc.contains("id") && !tc["id"].is_null()) {
                        std::string cid = json_val_as_text(tc["id"]);
                        if (!cid.empty() && !id_pos.count(cid)) {
                            id_pos[cid] = pos;
                        }
                    }
                    pos++;
                }
            }
            out.push_back(m);
            i++;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            i++;
            continue;
        }

        struct PendingTool {
            int matched_pos = 0;
            size_t orig_off = 0;
            nlohmann::json msg;
        };
        std::vector<PendingTool> run;
        size_t off = 0;
        bool unresolved = false;
        while (i < n) {
            std::string r2 = messages[i].value("role", "");
            if (r2 != "tool" && r2 != "function") break;
            const auto& tm = messages[i];
            std::string cid;
            if (tm.contains("tool_call_id") && !tm["tool_call_id"].is_null()) cid = json_val_as_text(tm["tool_call_id"]);
            else if (tm.contains("id") && !tm["id"].is_null()) cid = json_val_as_text(tm["id"]);
            auto it = (!cid.empty()) ? id_pos.find(cid) : id_pos.end();
            if (it == id_pos.end()) {
                unresolved = true;
                run.push_back({0, off, tm});
            } else {
                run.push_back({it->second, off, tm});
            }
            off++;
            i++;
        }
        if (!unresolved && run.size() > 1) {
            std::sort(run.begin(), run.end(), [](const PendingTool& a, const PendingTool& b) {
                if (a.matched_pos != b.matched_pos) return a.matched_pos < b.matched_pos;
                return a.orig_off < b.orig_off;
            });
        }
        for (auto& pt : run) {
            nlohmann::json copy_m = pt.msg;
            copy_m["role"] = "tool";
            out.push_back(std::move(copy_m));
        }
    }
    return out;
}

inline void append_qwen4_tools_block(std::vector<Qwen4Segment>& segs, const nlohmann::json& tools_norm) {
    segs.push_back({
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n",
        /*allow_special=*/true
    });
    for (const auto& t : tools_norm) {
        segs.push_back({dump_python_json(t, /*schema_depth=*/1), /*allow_special=*/false});
        segs.push_back({"\n", /*allow_special=*/true});
    }
    segs.push_back({
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        /*allow_special=*/true
    });
    segs.push_back({"<tool_call>\n", /*allow_special=*/true});
    segs.push_back({
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n",
        /*allow_special=*/false
    });
    segs.push_back({"</tool_call>", /*allow_special=*/true});
}

inline void append_qwen4_tool_call_segments(std::vector<Qwen4Segment>& segs, const nlohmann::json& tc) {
    std::string fn_name;
    nlohmann::json fn_args = nlohmann::json::object();
    if (tc.contains("function") && tc["function"].is_object()) {
        fn_name = tc["function"].value("name", "");
        if (tc["function"].contains("arguments")) fn_args = tc["function"]["arguments"];
    } else {
        fn_name = tc.value("name", "");
        if (tc.contains("arguments")) fn_args = tc["arguments"];
    }

    std::vector<std::pair<std::string, std::string>> pairs;
    if (fn_args.is_string()) {
        std::string s = trim_outer_ws(fn_args.get<std::string>());
        if (!s.empty()) {
            try {
                nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(s);
                if (parsed.is_object()) {
                    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
                        pairs.push_back({it.key(), ordered_json_val_as_text(it.value())});
                    }
                }
            } catch (...) {
                pairs.push_back({"", s});
            }
        }
    } else if (fn_args.is_object()) {
        for (auto it = fn_args.begin(); it != fn_args.end(); ++it) {
            pairs.push_back({it.key(), json_val_as_text(it.value())});
        }
    }

    std::string body = "<function=" + fn_name + ">\n";
    for (const auto& kv : pairs) {
        body += "<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n";
    }
    body += "</function>\n";

    segs.push_back({"<tool_call>\n", /*allow_special=*/true});
    segs.push_back({std::move(body), /*allow_special=*/false});
    segs.push_back({"</tool_call>", /*allow_special=*/true});
}

inline MultimodalPrompt format_chat_prompt_qwen4_family(
    const BPETokenizer& tokenizer,
    const nlohmann::json& messages,
    bool enable_thinking = true,
    const std::string& reasoning_effort = "high",
    const nlohmann::json& tools = nlohmann::json(),
    bool model_has_vision = false,
    int vision_num_tokens = 576,
    bool preserve_thinking = false)
{
    MultimodalPrompt out;
    const std::string eff_level = normalize_qwen4_reasoning_effort(enable_thinking, reasoning_effort);
    const bool thinking_off = (eff_level == "off");

    std::vector<nlohmann::json> msgs = reorder_qwen4_tool_results(messages);
    for (auto& m : msgs) {
        if (m.value("role", "") == "developer") {
            m["role"] = "system";
        }
        if (!m.contains("reasoning_content") && m.contains("reasoning")) {
            m["reasoning_content"] = m["reasoning"];
        }
    }
    if (!preserve_thinking) {
        int last_user = -1;
        for (int i = (int)msgs.size() - 1; i >= 0; --i) {
            if (msgs[i].value("role", "") == "user") { last_user = i; break; }
        }
        for (int i = 0; i < last_user; ++i) {
            if (msgs[i].value("role", "") == "assistant") {
                msgs[i]["reasoning_content"] = "";
            }
        }
    }

    nlohmann::json tools_norm = normalize_qwen4_tools(tools);
    const bool has_tools = !tools_norm.empty();

    // Inject default system prompt (+ dynamic tool workflow instructions when tools are active)
    // if caller supplied no system message, matching rebuild_system_prefix() 1-for-1
    bool caller_has_system = false;
    for (const auto& m : msgs) {
        if (m.value("role", "") == "system") { caller_has_system = true; break; }
    }
    if (!caller_has_system) {
        std::string default_sys = moecher::agentic::g_base_system_prompt;
        if (has_tools) {
            default_sys += moecher::agentic::build_dynamic_tools_prompt(tools_norm, /*is_qwen=*/false, /*emit_schema_block=*/false);
        }
        default_sys = trim_outer_ws(default_sys);
        if (!default_sys.empty()) {
            msgs.insert(msgs.begin(), nlohmann::json{{"role", "system"}, {"content", default_sys}});
        }
    }

    // Qwen4ChatEncoder.encode (encoding_qwen4.py L276-288):
    // Prepend leading reasoning-effort system turn -> becomes msgs[0], and tools attach to msgs[0]
    const std::string effort_instruction = "Reasoning effort is set to " + eff_level + ".";
    msgs.insert(msgs.begin(), nlohmann::json{{"role", "system"}, {"content", effort_instruction}});

    std::vector<Qwen4Segment> segs;
    segs.reserve(msgs.size() * 6 + 8);

    int last_image_msg_idx = -1;
    if (model_has_vision) {
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].value("role", "user") == "user" && message_has_image(msgs[i])) {
                last_image_msg_idx = static_cast<int>(i);
            }
        }
    }

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = m.value("role", "user");

        if (role == "system") {
            segs.push_back({"<|im_start|>system\n", true});
            std::string content = get_message_content_string(m);
            if (!content.empty()) {
                segs.push_back({content, false});
            }
            if (has_tools && i == 0) {
                if (!content.empty()) {
                    segs.push_back({"\n\n", true});
                }
                append_qwen4_tools_block(segs, tools_norm);
            }
            segs.push_back({"<|im_end|>\n", true});
        } else if (role == "user") {
            segs.push_back({"<|im_start|>user\n", true});
            std::string content = get_message_content_string(m);
            if (model_has_vision && message_has_image(m)) {
                if (static_cast<int>(i) == last_image_msg_idx) {
                    out.image_b64 = extract_image_b64_from_message(m);
                    segs.push_back({"<|vision_start|>", true});
                    Qwen4Segment vpad;
                    vpad.allow_special = true;
                    vpad.is_vision_pad = true;
                    vpad.vision_pad_count = vision_num_tokens;
                    segs.push_back(std::move(vpad));
                    segs.push_back({"<|vision_end|>", true});
                } else if (content.find("[User attached an image") == std::string::npos) {
                    content = "[User attached an image in prior turn]\n" + content;
                }
            }
            if (!content.empty()) {
                segs.push_back({content, false});
            }
            segs.push_back({"<|im_end|>\n", true});
        } else if (role == "tool") {
            segs.push_back({"<|im_start|>tool\n", true});
            std::string content = get_message_content_string(m);
            if (!content.empty()) {
                segs.push_back({content, false});
            }
            segs.push_back({"\n<|im_end|>\n", true});
        } else if (role == "assistant") {
            segs.push_back({"<|im_start|>assistant\n", true});

            std::string raw_content = get_message_content_string(m);
            std::string reasoning_str;
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                reasoning_str = m["reasoning_content"].get<std::string>();
            } else {
                // Extract embedded <think>...</think> if historical content included it
                size_t ts = raw_content.find("<think>");
                size_t te = raw_content.find("</think>");
                if (ts != std::string::npos && te != std::string::npos && te > ts) {
                    reasoning_str = raw_content.substr(ts + 7, te - (ts + 7));
                    raw_content = raw_content.substr(0, ts) + raw_content.substr(te + 8);
                }
            }
            const bool is_assistant_prefix = (i + 1 == msgs.size() && m.value("prefix", false));
            reasoning_str = trim_outer_ws(reasoning_str);
            std::string clean_content = is_assistant_prefix ? trim_leading_ws(raw_content) : trim_outer_ws(raw_content);

            segs.push_back({"<think>", true});
            if (!reasoning_str.empty()) {
                segs.push_back({reasoning_str, false});
            }
            segs.push_back({"</think>", true});

            if (!clean_content.empty()) {
                segs.push_back({clean_content, false});
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (tc.is_object()) append_qwen4_tool_call_segments(segs, tc);
                }
            }
            if (!is_assistant_prefix) {
                segs.push_back({"<|im_end|>\n", true});
            }
        }
    }

    // Generation prompt (encoding_qwen4.py L309-318):
    if (!messages.empty()) {
        std::string last_role = messages.back().value("role", "user");
        if (last_role == "user" || last_role == "tool" || last_role == "function" || last_role == "system") {
            segs.push_back({"<|im_start|>assistant\n", true});
            segs.push_back({"<think>", true});
            if (thinking_off) {
                segs.push_back({"</think>", true});
            }
        }
    }

    // Convert segments to token IDs respecting allow_special anti-injection rules
    int image_pad_id = tokenizer.get_token_id("<|image_pad|>");
    if (image_pad_id < 0) image_pad_id = 248056;

    std::vector<int> ids;
    ids.reserve(512);
    for (const auto& s : segs) {
        if (s.is_vision_pad) {
            out.visual_start_pos = (int)ids.size();
            out.visual_num_tokens = s.vision_pad_count;
            ids.insert(ids.end(), (size_t)s.vision_pad_count, image_pad_id);
        } else if (!s.text.empty()) {
            std::vector<int> sub = s.allow_special
                ? tokenizer.encode(s.text)
                : tokenizer.encode_ordinary(s.text);
            ids.insert(ids.end(), sub.begin(), sub.end());
        }
    }

    out.prompt = std::move(ids);
    return out;
}

inline std::string get_default_system_prompt_qwen4_family() {
    return "";
}

// Mode-specific recommended sampling profiles for Qwen4 Family:
// - Chat Mode (conversational / general Q&A): temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, rep_penalty=1.0
// - Agentic / Coding Mode (tool calls & large codebases): temp=0.60, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, rep_penalty=1.0
// - Non-Thinking Mode (reasoning_effort="off"): temp=0.7 (chat) / 0.45 (agentic), top_p=0.80, top_k=20
inline nlohmann::json get_recommended_sampling_qwen4_family(bool agentic_mode = false) {
    if (agentic_mode) {
        return {
            {"temperature", 0.60f},
            {"top_p", 0.95f},
            {"top_k", 20},
            {"min_p", 0.0f},
            {"repetition_penalty", 1.0f},
            {"presence_penalty", 0.0f},
            {"non_thinking_temperature", 0.45f},
            {"non_thinking_top_p", 0.80f},
            {"non_thinking_presence_penalty", 1.0f},
            {"reasoning_effort", "high"},
            {"thinking_budget", 0},
            {"thinking_enabled", true},
            {"anti_loop", false}
        };
    }
    return {
        {"temperature", 1.0f},
        {"top_p", 0.95f},
        {"top_k", 20},
        {"min_p", 0.0f},
        {"repetition_penalty", 1.0f},
        {"presence_penalty", 0.0f},
        {"non_thinking_temperature", 0.7f},
        {"non_thinking_top_p", 0.80f},
        {"non_thinking_presence_penalty", 1.5f},
        {"reasoning_effort", "high"},
        {"thinking_budget", 0},
        {"thinking_enabled", true},
        {"anti_loop", false}
    };
}

} // namespace qwen4
} // namespace moecher
