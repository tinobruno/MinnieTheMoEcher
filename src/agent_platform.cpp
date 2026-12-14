#include "agent_platform.hpp"
#include "agent_browser_memory.hpp"
#include "agentic.hpp"
#include "logging.hpp"
#include "tool_exec.hpp"

#if defined(_WIN32) || defined(_WIN64)
#include <wincrypt.h>
#endif

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;

namespace moecher::platform {

std::atomic<int> g_active_interactive_streams{0};
std::atomic<bool> g_engine_any_busy{false};
bool g_allow_loopback_oauth_for_tests = false;

namespace {

// ════════════════════════════════════════════════════════════════════════════════
//  Time, ID Validation & Atomic JSON Persistence Helpers
// ════════════════════════════════════════════════════════════════════════════════

int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

bool is_safe_entity_id(const std::string& id) {
    if (id.empty() || id.size() > 80) return false;
    for (unsigned char c : id) {
        if (!(std::isalnum(c) || c == '_' || c == '-')) return false;
    }
    return true;
}

std::string random_short_suffix(size_t len = 5) {
    static const char kChars[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    thread_local std::mt19937 rng(static_cast<unsigned int>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_int_distribution<size_t> dist(0, sizeof(kChars) - 2);
    std::string out;
    out.reserve(len);
    for (size_t i = 0; i < len; ++i) out.push_back(kChars[dist(rng)]);
    return out;
}

std::string make_entity_id(const std::string& prefix) {
    return prefix + "_" + std::to_string(now_epoch_ms()) + "_" + random_short_suffix(5);
}

std::filesystem::path ensure_dir(const std::string& rel_name) {
    std::error_code ec;
    std::filesystem::path p(rel_name);
    if (!std::filesystem::exists(p, ec)) {
        std::filesystem::create_directories(p, ec);
    }
    return p;
}

bool write_json_atomic(const std::filesystem::path& dst, const json& doc) {
    std::string serialized = doc.dump(2, ' ', false, json::error_handler_t::replace);
    std::filesystem::path tmp = dst;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        out.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
        out.flush();
        if (!out.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::copy_file(tmp, dst, std::filesystem::copy_options::overwrite_existing, ec);
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return !ec;
    }
    return true;
}

bool read_json_file(const std::filesystem::path& p, json& out_doc) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return false;
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return false;
    try {
        out_doc = json::parse(in, nullptr, true, true);
        return true;
    } catch (...) {
        return false;
    }
}

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

void replace_all_inplace(std::string& target, const std::string& needle, const std::string& repl) {
    if (needle.empty()) return;
    size_t pos = 0;
    while ((pos = target.find(needle, pos)) != std::string::npos) {
        target.replace(pos, needle.size(), repl);
        pos += repl.size();
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  Secret, PII & Local-Path Scrubber (Pre-Publish & Distillation Hygiene)
// ════════════════════════════════════════════════════════════════════════════════

void scrub_string_value(std::string& s, const std::string& key_hint, ScrubResult& stats) {
    // Do not corrupt embedded image data URLs (thumbnails)
    if (key_hint == "thumbnail" && s.rfind("data:image/", 0) == 0) {
        return;
    }

    // 1. Secret / API Key tokens
    static const std::regex kSecretRe(
        R"(\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[A-Za-z0-9-]{16,})\b)"
    );
    static const std::regex kBearerRe(R"(\b(Bearer\s+)[A-Za-z0-9._~+/=-]{18,}\b)", std::regex::icase);

    {
        std::string out;
        std::sregex_iterator it(s.begin(), s.end(), kSecretRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            out.append(s, last, static_cast<size_t>(it->position()) - last);
            out.append("[REDACTED_API_KEY]");
            last = static_cast<size_t>(it->position() + it->length());
            stats.redacted_secrets++;
        }
        if (last > 0) {
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }
    {
        std::string out;
        std::sregex_iterator it(s.begin(), s.end(), kBearerRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            out.append(s, last, static_cast<size_t>(it->position()) - last);
            out.append("Bearer [REDACTED_TOKEN]");
            last = static_cast<size_t>(it->position() + it->length());
            stats.redacted_secrets++;
        }
        if (last > 0) {
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }

    // 2. Local filesystem user/dev paths (Windows C:\Users\user\..., D:\projects\..., macOS /Users/user/..., Linux /home/user/...)
    static const std::regex kLocalPathRe(
        R"((?:[A-Za-z]:[\\/]+(?:Users|Documents and Settings|dev|projects|repos)[\\/]+[^\s"'`<>|*?]+|/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s"'`<>|*?]+)?))",
        std::regex::icase
    );
    {
        std::string out;
        std::sregex_iterator it(s.begin(), s.end(), kLocalPathRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            out.append(s, last, static_cast<size_t>(it->position()) - last);
            std::string matched = it->str();
            // Preserve basename if it looks like a relative workspace filename
            size_t slash = matched.find_last_of("/\\");
            std::string tail = (slash != std::string::npos && slash + 1 < matched.size())
                ? matched.substr(slash + 1)
                : "";
            if (!tail.empty() && tail.find('.') != std::string::npos) {
                out.append("./" + tail);
            } else {
                out.append("./workspace");
            }
            last = static_cast<size_t>(it->position() + it->length());
            stats.redacted_paths++;
        }
        if (last > 0) {
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }

    // 3. Email addresses
    static const std::regex kEmailRe(R"(\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)");
    {
        std::string out;
        std::sregex_iterator it(s.begin(), s.end(), kEmailRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            out.append(s, last, static_cast<size_t>(it->position()) - last);
            out.append("[REDACTED_EMAIL]");
            last = static_cast<size_t>(it->position() + it->length());
            stats.redacted_emails++;
        }
        if (last > 0) {
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }

    // 4. Private RFC1918 LAN IPv4 addresses
    static const std::regex kPrivateIpRe(
        R"(\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b)"
    );
    {
        std::string out;
        std::sregex_iterator it(s.begin(), s.end(), kPrivateIpRe), end;
        size_t last = 0;
        for (; it != end; ++it) {
            out.append(s, last, static_cast<size_t>(it->position()) - last);
            out.append("127.0.0.1");
            last = static_cast<size_t>(it->position() + it->length());
            stats.redacted_ips++;
        }
        if (last > 0) {
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }
}

json scrub_json_recursive(const json& node, const std::string& key_hint, ScrubResult& stats) {
    if (node.is_string()) {
        std::string s = node.get<std::string>();
        scrub_string_value(s, key_hint, stats);
        return s;
    }
    if (node.is_array()) {
        json arr = json::array();
        for (const auto& item : node) {
            arr.push_back(scrub_json_recursive(item, key_hint, stats));
        }
        return arr;
    }
    if (node.is_object()) {
        json obj = json::object();
        for (auto it = node.begin(); it != node.end(); ++it) {
            if (it.key() == "source_session_id") continue; // Strip internal session ID on publish
            obj[it.key()] = scrub_json_recursive(it.value(), it.key(), stats);
        }
        return obj;
    }
    return node;
}

} // anonymous namespace

ScrubResult scrub_sensitive_json(const json& input) {
    ScrubResult res;
    res.scrubbed = scrub_json_recursive(input, "", res);
    return res;
}

namespace {

// ════════════════════════════════════════════════════════════════════════════════
//  Standard 5-Field Local-Time Cron Evaluator (`min hour dom mon dow`)
// ════════════════════════════════════════════════════════════════════════════════

bool parse_cron_field(const std::string& token, int min_v, int max_v, std::vector<bool>& allowed) {
    allowed.assign(static_cast<size_t>(max_v + 1), false);
    std::stringstream ss(token);
    std::string part;
    bool any = false;
    while (std::getline(ss, part, ',')) {
        part = trim_str(part);
        if (part.empty()) continue;
        int step = 1;
        size_t slash = part.find('/');
        if (slash != std::string::npos) {
            try { step = std::max(1, std::stoi(part.substr(slash + 1))); } catch (...) { return false; }
            part = part.substr(0, slash);
        }
        int range_lo = min_v;
        int range_hi = max_v;
        if (part != "*") {
            size_t dash = part.find('-');
            try {
                if (dash != std::string::npos) {
                    range_lo = std::stoi(part.substr(0, dash));
                    range_hi = std::stoi(part.substr(dash + 1));
                } else {
                    range_lo = std::stoi(part);
                    range_hi = (slash != std::string::npos) ? max_v : range_lo;
                }
            } catch (...) {
                return false;
            }
        }
        if (max_v == 6 && range_hi == 7) {
            // Support 7 as Sunday in day-of-week field
            if (range_lo == 7) { range_lo = 0; range_hi = 0; }
            else { allowed[0] = true; range_hi = 6; }
        }
        range_lo = std::clamp(range_lo, min_v, max_v);
        range_hi = std::clamp(range_hi, min_v, max_v);
        if (range_lo > range_hi) return false;
        for (int v = range_lo; v <= range_hi; v += step) {
            allowed[static_cast<size_t>(v)] = true;
            any = true;
        }
    }
    return any;
}

int64_t compute_next_cron_ms(const std::string& expr, int64_t after_ms) {
    std::istringstream iss(expr);
    std::vector<std::string> fields;
    std::string f;
    while (iss >> f) fields.push_back(f);
    if (fields.size() != 5) return 0;

    std::vector<bool> mins, hours, doms, mons, dows;
    if (!parse_cron_field(fields[0], 0, 59, mins)) return 0;
    if (!parse_cron_field(fields[1], 0, 23, hours)) return 0;
    if (!parse_cron_field(fields[2], 1, 31, doms)) return 0;
    if (!parse_cron_field(fields[3], 1, 12, mons)) return 0;
    if (!parse_cron_field(fields[4], 0, 6, dows)) return 0;

    const bool dom_wild = (fields[2] == "*");
    const bool dow_wild = (fields[4] == "*");

    // Advance to the start of the next whole minute
    std::time_t start_sec = static_cast<std::time_t>(after_ms / 1000);
    start_sec = (start_sec / 60 + 1) * 60;

    // Search up to 366 days ahead (527,040 minutes)
    constexpr int kMaxMinutes = 366 * 24 * 60;
    for (int step = 0; step < kMaxMinutes; ++step) {
        std::time_t cand = start_sec + static_cast<std::time_t>(step) * 60;
        std::tm lt{};
#ifdef _WIN32
        localtime_s(&lt, &cand);
#else
        localtime_r(&cand, &lt);
#endif
        int mon = lt.tm_mon + 1;
        int dom = lt.tm_mday;
        int dow = lt.tm_wday;
        int hr  = lt.tm_hour;
        int mn  = lt.tm_min;

        if (!mons[static_cast<size_t>(mon)]) continue;
        bool day_ok = false;
        if (!dom_wild && !dow_wild) {
            day_ok = doms[static_cast<size_t>(dom)] || dows[static_cast<size_t>(dow)];
        } else {
            day_ok = doms[static_cast<size_t>(dom)] && dows[static_cast<size_t>(dow)];
        }
        if (!day_ok) continue;
        if (!hours[static_cast<size_t>(hr)]) continue;
        if (!mins[static_cast<size_t>(mn)]) continue;

        return static_cast<int64_t>(cand) * 1000;
    }
    return 0;
}

int64_t compute_schedule_next_run(const json& sch, int64_t ref_ms) {
    if (!sch.value("enabled", true)) return 0;
    std::string kind = sch.value("schedule_kind", "interval");
    if (kind == "once") {
        int64_t run_at = sch.value("run_at_ms", static_cast<int64_t>(0));
        int run_count = sch.value("run_count", 0);
        if (run_count > 0 && sch.value("last_run_at", static_cast<int64_t>(0)) >= run_at) {
            return 0; // Already fired
        }
        return run_at;
    }
    if (kind == "cron") {
        std::string cron_expr = sch.value("cron_expr", "0 * * * *");
        return compute_next_cron_ms(cron_expr, ref_ms);
    }
    // Default: recurring interval
    int64_t interval_sec = std::max<int64_t>(30, sch.value("interval_seconds", static_cast<int64_t>(3600)));
    return ref_ms + interval_sec * 1000;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Canonical Normalization for Agents & Multi-Agent Applications
// ════════════════════════════════════════════════════════════════════════════════

json sanitize_agent_tools(const json& raw_tools, bool strip_host_exec) {
    static const std::unordered_set<std::string> kAllowedBuiltins = {
        "web_search", "youtube_search", "google_search", "fetch_url",
        "create_3d_model", "minnie_express", "read_file", "list_directory",
        "search_files", "write_file", "edit_file", "inspect_live_preview",
        "execute_command", "queue_oauth_action"
    };
    json arr = json::array();
    if (!raw_tools.is_array()) {
        for (const char* d : {"read_file", "list_directory", "search_files", "write_file", "edit_file", "web_search", "fetch_url"}) {
            arr.push_back(d);
        }
        return arr;
    }
    std::unordered_set<std::string> seen;
    for (const auto& t : raw_tools) {
        if (!t.is_string()) continue;
        std::string name = trim_str(t.get<std::string>());
        if (name.empty() || seen.count(name)) continue;
        if (strip_host_exec && name == "execute_command") continue;
        if (kAllowedBuiltins.count(name) || name.rfind("mcp__", 0) == 0 || name.rfind("tinobruno-", 0) == 0) {
            seen.insert(name);
            arr.push_back(name);
        }
    }
    return arr;
}

json normalize_agent_doc(const json& in, const std::string& forced_id = "", bool strip_host_exec = false) {
    int64_t ts = now_epoch_ms();
    std::string id = !forced_id.empty() ? forced_id : in.value("id", "");
    if (!is_safe_entity_id(id)) id = make_entity_id("agt");

    std::string role_type = in.value("role_type", "worker");
    if (role_type != "worker" && role_type != "orchestrator" && role_type != "self_iterating") {
        role_type = "worker";
    }
    std::string op_mode = (in.value("operational_mode", "agentic") == "chat") ? "chat" : "agentic";

    json self_loop = in.contains("self_loop") && in["self_loop"].is_object() ? in["self_loop"] : json::object();
    bool sl_enabled = self_loop.value("enabled", role_type == "self_iterating");
    int sl_max = std::clamp(self_loop.value("max_iterations", 3), 1, 20);
    std::string sl_stop_type = self_loop.value("stop_condition_type", "token");
    std::string sl_stop_tok = self_loop.value("stop_token", "[[AGENT_DONE]]");
    if (sl_stop_tok.empty()) sl_stop_tok = "[[AGENT_DONE]]";
    std::string sl_feedback = self_loop.value("feedback_template", "");

    json in_contract = in.contains("input_contract") && in["input_contract"].is_object()
        ? in["input_contract"]
        : json::object();
    json out_contract = in.contains("output_contract") && in["output_contract"].is_object()
        ? in["output_contract"]
        : json::object();

    json sampling = in.contains("sampling") && in["sampling"].is_object()
        ? in["sampling"]
        : json::object();

    json tags = json::array();
    if (in.contains("tags") && in["tags"].is_array()) {
        for (const auto& tg : in["tags"]) {
            if (tg.is_string() && !trim_str(tg.get<std::string>()).empty()) {
                tags.push_back(trim_str(tg.get<std::string>()));
            }
        }
    }

    json oauth_in = in.contains("oauth_capabilities") && in["oauth_capabilities"].is_object()
        ? in["oauth_capabilities"]
        : json::object();
    bool oauth_enabled = oauth_in.value("enabled", false);
    std::string oauth_policy = oauth_in.value("execution_policy", "queue_for_review");
    if (oauth_policy != "queue_for_review" && oauth_policy != "prompt_immediately") {
        oauth_policy = "queue_for_review";
    }
    static const std::unordered_set<std::string> kKnownOAuthProviders = {
        "reddit", "github", "x", "linkedin", "discord", "slack", "custom_oauth2"
    };
    json oauth_provs = json::array();
    if (oauth_in.contains("providers") && oauth_in["providers"].is_array()) {
        std::unordered_set<std::string> seen_p;
        for (const auto& pv : oauth_in["providers"]) {
            if (!pv.is_string()) continue;
            std::string p = to_lower_str(trim_str(pv.get<std::string>()));
            if (kKnownOAuthProviders.count(p) && !seen_p.count(p)) {
                seen_p.insert(p);
                oauth_provs.push_back(p);
            }
        }
    }
    if (oauth_enabled && oauth_provs.empty()) {
        oauth_provs.push_back("reddit");
    }

    json norm_tools = sanitize_agent_tools(in.contains("tools") ? in["tools"] : json(), strip_host_exec);
    if (oauth_enabled) {
        bool has_q_tool = false;
        for (const auto& t : norm_tools) {
            if (t.is_string() && t.get<std::string>() == "queue_oauth_action") {
                has_q_tool = true;
                break;
            }
        }
        if (!has_q_tool) norm_tools.push_back("queue_oauth_action");
    }

    return {
        {"schema", "moecher.agent.v1"},
        {"id", id},
        {"title", in.value("title", "Untitled Agent")},
        {"description", in.value("description", "")},
        {"tags", tags},
        {"thumbnail", in.value("thumbnail", "")},
        {"thumbnail_color", in.value("thumbnail_color", "#6366f1")},
        {"thumbnail_icon", in.value("thumbnail_icon", role_type == "orchestrator" ? "hub" : (sl_enabled ? "autorenew" : "smart_toy"))},
        {"role_type", sl_enabled && role_type == "worker" ? "self_iterating" : role_type},
        {"operational_mode", op_mode},
        {"master_prompt", in.value("master_prompt", "")},
        {"input_contract", {
            {"name", in_contract.value("name", "input")},
            {"type", in_contract.value("type", "text")},
            {"description", in_contract.value("description", "Primary task input or data payload")},
            {"default_value", in_contract.value("default_value", "")}
        }},
        {"output_contract", {
            {"name", out_contract.value("name", "output")},
            {"type", out_contract.value("type", "text")},
            {"description", out_contract.value("description", "Produced agent result or artifact summary")},
            {"state_write_key", out_contract.value("state_write_key", "")}
        }},
        {"tools", norm_tools},
        {"oauth_capabilities", {
            {"enabled", oauth_enabled},
            {"providers", oauth_provs},
            {"execution_policy", oauth_policy}
        }},
        {"sampling", {
            {"temperature", sampling.value("temperature", op_mode == "agentic" ? 0.25f : 0.60f)},
            {"top_p", sampling.value("top_p", 0.95f)},
            {"repetition_penalty", sampling.value("repetition_penalty", 1.0f)},
            {"thinking_enabled", sampling.value("thinking_enabled", true)},
            {"reasoning_effort", sampling.value("reasoning_effort", "high")},
            {"max_tool_rounds", std::clamp(sampling.value("max_tool_rounds", 35), 1, 150)}
        }},
        {"self_loop", {
            {"enabled", sl_enabled},
            {"max_iterations", sl_max},
            {"stop_condition_type", sl_stop_type},
            {"stop_token", sl_stop_tok},
            {"feedback_template", sl_feedback}
        }},
        {"source_session_id", in.value("source_session_id", "")},
        {"author", in.value("author", "local")},
        {"version", in.value("version", "1.0.0")},
        {"created_at", in.value("created_at", ts)},
        {"updated_at", ts}
    };
}

json normalize_app_doc(const json& in, const std::string& forced_id = "") {
    int64_t ts = now_epoch_ms();
    std::string id = !forced_id.empty() ? forced_id : in.value("id", "");
    if (!is_safe_entity_id(id)) id = make_entity_id("app");

    json nodes = json::array();
    if (in.contains("nodes") && in["nodes"].is_array()) {
        int idx = 0;
        for (const auto& n : in["nodes"]) {
            if (!n.is_object()) continue;
            ++idx;
            std::string nid = n.value("node_id", "node_" + std::to_string(idx));
            if (!is_safe_entity_id(nid)) nid = "node_" + std::to_string(idx);
            nodes.push_back({
                {"node_id", nid},
                {"agent_id", n.value("agent_id", "")},
                {"label", n.value("label", "Node " + std::to_string(idx))},
                {"x", n.value("x", 80 + (idx - 1) * 260)},
                {"y", n.value("y", 110 + ((idx - 1) % 2) * 120)},
                {"is_orchestrator", n.value("is_orchestrator", false)},
                {"self_loop_enabled", n.value("self_loop_enabled", false)},
                {"self_loop_max", std::clamp(n.value("self_loop_max", 3), 1, 20)},
                {"state_write_key", n.value("state_write_key", "")},
                {"input_template", n.value("input_template", "")}
            });
        }
    }

    json edges = json::array();
    if (in.contains("edges") && in["edges"].is_array()) {
        int eidx = 0;
        for (const auto& e : in["edges"]) {
            if (!e.is_object()) continue;
            std::string fn = e.value("from_node", "");
            std::string tn = e.value("to_node", "");
            if (fn.empty() || tn.empty()) continue;
            ++eidx;
            edges.push_back({
                {"edge_id", e.value("edge_id", "edge_" + std::to_string(eidx))},
                {"from_node", fn},
                {"to_node", tn},
                {"condition", e.value("condition", "always")},
                {"label", e.value("label", "")}
            });
        }
    }

    std::string entry = in.value("entry_node_id", "");
    if (entry.empty() && !nodes.empty()) {
        entry = nodes[0].value("node_id", "");
    }

    json init_state = (in.contains("initial_global_state") && in["initial_global_state"].is_object())
        ? in["initial_global_state"]
        : json::object();

    json tags = json::array();
    if (in.contains("tags") && in["tags"].is_array()) {
        for (const auto& tg : in["tags"]) {
            if (tg.is_string() && !trim_str(tg.get<std::string>()).empty()) tags.push_back(trim_str(tg.get<std::string>()));
        }
    }

    return {
        {"schema", "moecher.app.v1"},
        {"id", id},
        {"title", in.value("title", "Untitled Agentic Application")},
        {"description", in.value("description", "")},
        {"tags", tags},
        {"thumbnail", in.value("thumbnail", "")},
        {"thumbnail_color", in.value("thumbnail_color", "#0ea5e9")},
        {"entry_node_id", entry},
        {"max_graph_steps", std::clamp(in.value("max_graph_steps", 20), 1, 64)},
        {"initial_global_state", init_state},
        {"nodes", nodes},
        {"edges", edges},
        {"author", in.value("author", "local")},
        {"version", in.value("version", "1.0.0")},
        {"created_at", in.value("created_at", ts)},
        {"updated_at", ts}
    };
}

// ════════════════════════════════════════════════════════════════════════════════
//  Built-in Curated Starter Catalog (Offline-Ready Community Hub Seed)
// ════════════════════════════════════════════════════════════════════════════════

json get_builtin_hub_catalog() {
    json agents = json::array({
        {
            {"schema", "moecher.agent.v1"},
            {"id", "hub_agt_self_iter_webgl_builder"},
            {"title", "Self-Iterating HTML5 / WebGL App Builder"},
            {"description", "Builds a complete self-contained single-file HTML5/Canvas/Three.js app in workspace, then self-iterates (Output -> Own Input) auditing its own code for missing edge cases, coordinate/index bugs, and UI polish until [[AGENT_DONE]]."},
            {"tags", json::array({"webgl", "html5", "self-iterating", "coding"})},
            {"thumbnail_color", "#8b5cf6"},
            {"thumbnail_icon", "autorenew"},
            {"role_type", "self_iterating"},
            {"operational_mode", "agentic"},
            {"master_prompt",
                "You are an autonomous HTML5 / Canvas / Three.js application engineer.\n"
                "## Primary Goal:\n{{input}}\n\n"
                "## Engineering Standards:\n"
                "1. Create a complete, self-contained `.html` file in the workspace using `write_file` (and `edit_file` for targeted refinements — never rewrite a >300-line file for small fixes).\n"
                "2. Verify coordinate handedness (`det = +1`), buffer index offsets across multi-segment meshes, finite-number (`NaN`/`Infinity`) guards, and responsive keyboard/mouse controls.\n"
                "3. On refinement iterations (`iteration > 1`), inspect the actual file lines with `read_file`, fix every remaining defect with `edit_file`, and only output `[[AGENT_DONE]]` once all requirements and edge cases are verified complete."},
            {"input_contract", {{"name", "app_spec"}, {"type", "text"}, {"description", "Specification of the interactive HTML/3D app or game to create"}, {"default_value", "Build an interactive procedural 3D canyon flyer game saved to canyon-flyer.html with WebAudio synth sound effects and score HUD."}}},
            {"output_contract", {{"name", "build_summary"}, {"type", "text"}, {"description", "Summary of created workspace file and verified features"}, {"state_write_key", "latest_build"}}},
            {"tools", json::array({"list_directory", "read_file", "search_files", "write_file", "edit_file"})},
            {"self_loop", {{"enabled", true}, {"max_iterations", 3}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        },
        {
            {"schema", "moecher.agent.v1"},
            {"id", "hub_agt_orchestrator_lead"},
            {"title", "Software Architect & Workflow Orchestrator"},
            {"description", "Orchestrator node that maintains Global Application State, decomposes engineering goals, dispatches sub-tasks to Implementation and QA Critic worker Agents, and converges on verified output."},
            {"tags", json::array({"orchestrator", "architecture", "multi-agent"})},
            {"thumbnail_color", "#f59e0b"},
            {"thumbnail_icon", "hub"},
            {"role_type", "orchestrator"},
            {"operational_mode", "chat"},
            {"master_prompt",
                "You are the Lead Software Architect & Workflow Orchestrator.\n"
                "Inspect the user's objective, the current Global Application State, and any latest worker outputs.\n"
                "- First, record a clean modular plan in Global State (`set_state`) and dispatch implementation work to the Builder/Coder worker node.\n"
                "- Once implementation returns, dispatch verification to the Critic/QA worker node (if connected).\n"
                "- If QA reports defects, dispatch targeted fixes back to the Builder.\n"
                "- When quality criteria are satisfied, emit `<orchestrator_action>{\"done\": true, \"set_state\": {\"status\": \"completed\"}, \"final_output\": \"...\"}</orchestrator_action>`."},
            {"input_contract", {{"name", "project_goal"}, {"type", "text"}, {"description", "High-level project objective"}, {"default_value", ""}}},
            {"output_contract", {{"name", "final_deliverable"}, {"type", "text"}, {"description", "Final synthesized deliverable"}, {"state_write_key", "orchestrator_summary"}}},
            {"tools", json::array({"list_directory", "read_file", "search_files"})},
            {"self_loop", {{"enabled", false}, {"max_iterations", 1}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        },
        {
            {"schema", "moecher.agent.v1"},
            {"id", "hub_agt_code_implementer"},
            {"title", "Workspace Code Implementer"},
            {"description", "Focused implementation worker Agent that writes and patches production files in the workspace according to an Architect or upstream node's specification."},
            {"tags", json::array({"worker", "coding", "implementation"})},
            {"thumbnail_color", "#10b981"},
            {"thumbnail_icon", "terminal"},
            {"role_type", "worker"},
            {"operational_mode", "agentic"},
            {"master_prompt",
                "You are a senior implementation engineer.\n"
                "Execute the assigned engineering task inside the workspace using `read_file`, `write_file`, and `edit_file`:\n"
                "{{input}}\n\n"
                "Return a concise technical report listing every file created/modified and key implementation decisions."},
            {"input_contract", {{"name", "task_brief"}, {"type", "text"}, {"description", "Concrete implementation or bug-fix brief"}, {"default_value", ""}}},
            {"output_contract", {{"name", "change_report"}, {"type", "text"}, {"description", "Files modified and implementation notes"}, {"state_write_key", "last_implementation"}}},
            {"tools", json::array({"list_directory", "read_file", "search_files", "write_file", "edit_file"})},
            {"self_loop", {{"enabled", false}, {"max_iterations", 1}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        },
        {
            {"schema", "moecher.agent.v1"},
            {"id", "hub_agt_qa_reviewer"},
            {"title", "Adversarial QA & Edge-Case Critic"},
            {"description", "Audits workspace files produced by upstream Agents for logic bugs, unhandled edge cases, security issues, and spec regressions, updating `qa_passed` in Global State."},
            {"tags", json::array({"qa", "review", "security", "worker"})},
            {"thumbnail_color", "#ec4899"},
            {"thumbnail_icon", "verified"},
            {"role_type", "worker"},
            {"operational_mode", "agentic"},
            {"master_prompt",
                "You are an adversarial QA & Code Review Agent.\n"
                "Inspect the files described below using `read_file` and `search_files`:\n"
                "{{input}}\n\n"
                "Check for runtime exceptions, off-by-one/index errors, missing edge cases, and security flaws. "
                "Emit `<state_update>{\"qa_passed\": true}</state_update>` if clean, or `<state_update>{\"qa_passed\": false}</state_update>` plus exact line-level bug descriptions if fixes are needed."},
            {"input_contract", {{"name", "artifact_to_review"}, {"type", "text"}, {"description", "Summary or path of artifacts to audit"}, {"default_value", ""}}},
            {"output_contract", {{"name", "qa_verdict"}, {"type", "text"}, {"description", "Structured PASS/FAIL verdict with line-level findings"}, {"state_write_key", "qa_report"}}},
            {"tools", json::array({"list_directory", "read_file", "search_files"})},
            {"self_loop", {{"enabled", false}, {"max_iterations", 1}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        },
        {
            {"schema", "moecher.agent.v1"},
            {"id", "hub_agt_scheduled_research_brief"},
            {"title", "Scheduled Web & Tech Digest Researcher"},
            {"description", "Designed for daily or interval Scheduler runs: searches the web on a given topic, synthesizes key developments with citations, and appends/writes a dated Markdown digest in workspace."},
            {"tags", json::array({"research", "scheduler", "digest", "web"})},
            {"thumbnail_color", "#06b6d4"},
            {"thumbnail_icon", "schedule_send"},
            {"role_type", "worker"},
            {"operational_mode", "agentic"},
            {"master_prompt",
                "You are an autonomous research & briefing Agent.\n"
                "Topic / Watchlist:\n{{input}}\n\n"
                "1. Run targeted `web_search` and `fetch_url` calls to gather concrete, up-to-date facts and primary links.\n"
                "2. Synthesize a crisp, well-structured Markdown briefing with clickable source links and save a copy to `daily-tech-digest.md` via `write_file`."},
            {"input_contract", {{"name", "watchlist_topic"}, {"type", "text"}, {"description", "Topics, repos, or domains to monitor"}, {"default_value", "Latest open-weights MoE LLM quantization, CUDA/Metal inference kernels, and agentic harness releases."}}},
            {"output_contract", {{"name", "digest_markdown"}, {"type", "text"}, {"description", "Synthesized briefing markdown"}, {"state_write_key", "latest_digest"}}},
            {"tools", json::array({"web_search", "fetch_url", "read_file", "write_file"})},
            {"self_loop", {{"enabled", false}, {"max_iterations", 1}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        }
    });

    json apps = json::array({
        {
            {"schema", "moecher.app.v1"},
            {"id", "hub_app_architect_coder_qa"},
            {"title", "Architect → Coder → QA Orchestrated Studio"},
            {"description", "Full 3-Agent Application: an Orchestrator Architect maintains Global State and dynamically dispatches tasks between a Workspace Code Implementer and an Adversarial QA Critic until verification passes."},
            {"tags", json::array({"multi-agent", "orchestrator", "software-engineering"})},
            {"thumbnail_color", "#f59e0b"},
            {"entry_node_id", "node_orch"},
            {"max_graph_steps", 12},
            {"initial_global_state", {{"status", "initialized"}, {"qa_passed", false}, {"iteration", 0}}},
            {"nodes", json::array({
                {{"node_id", "node_orch"}, {"agent_id", "hub_agt_orchestrator_lead"}, {"label", "Architect Orchestrator"}, {"x", 70}, {"y", 130}, {"is_orchestrator", true}, {"self_loop_enabled", false}, {"self_loop_max", 1}, {"state_write_key", "arch_notes"}, {"input_template", ""}},
                {{"node_id", "node_coder"}, {"agent_id", "hub_agt_code_implementer"}, {"label", "Code Implementer"}, {"x", 390}, {"y", 55}, {"is_orchestrator", false}, {"self_loop_enabled", false}, {"self_loop_max", 1}, {"state_write_key", "last_build"}, {"input_template", ""}},
                {{"node_id", "node_qa"}, {"agent_id", "hub_agt_qa_reviewer"}, {"label", "QA Critic"}, {"x", 390}, {"y", 220}, {"is_orchestrator", false}, {"self_loop_enabled", false}, {"self_loop_max", 1}, {"state_write_key", "last_qa"}, {"input_template", ""}}
            })},
            {"edges", json::array({
                {{"edge_id", "e1"}, {"from_node", "node_orch"}, {"to_node", "node_coder"}, {"condition", "on_dispatch"}, {"label", "dispatch build"}},
                {{"edge_id", "e2"}, {"from_node", "node_orch"}, {"to_node", "node_qa"}, {"condition", "on_dispatch"}, {"label", "dispatch audit"}},
                {{"edge_id", "e3"}, {"from_node", "node_coder"}, {"to_node", "node_orch"}, {"condition", "always"}, {"label", "return build"}},
                {{"edge_id", "e4"}, {"from_node", "node_qa"}, {"to_node", "node_orch"}, {"condition", "always"}, {"label", "return verdict"}}
            })},
            {"author", "Minnie Official Hub"},
            {"version", "1.0.0"}
        }
    });

    return {{"agents", agents}, {"apps", apps}};
}

// ════════════════════════════════════════════════════════════════════════════════
//  Platform Runtime State (Agents, Apps, Runs & Background Scheduler Worker)
// ════════════════════════════════════════════════════════════════════════════════

struct QueuedPlatformTask {
    std::string kind;        // "agent" | "app" | "schedule"
    std::string target_id;   // agent_id | app_id | schedule_id
    std::string run_id;
    std::string session_id;
    std::string input_text;
    json initial_state = json::object();
    std::string op_mode = "agentic";
    int max_rounds = 35;
};

class PlatformManager {
public:
    std::mutex data_mutex_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<QueuedPlatformTask> queue_;
    std::unordered_set<std::string> cancelled_runs_;
    std::string active_task_run_id_;
    std::string active_task_schedule_id_;
    std::string in_flight_http_run_id_;
    std::atomic<bool> running_{false};
    std::atomic<int> active_bg_runs_{0};
    int server_port_ = 8001;
    std::thread worker_;

    void start(int port) {
        server_port_ = port;
        ensure_dir("agents");
        ensure_dir("agent_apps");
        ensure_dir("agent_runs");
        ensure_dir("schedules");
        ensure_dir("published_agents");
        seed_default_agents_if_empty();

        if (running_.exchange(true)) return;
        worker_ = std::thread([this]() { this->worker_loop(); });
        LOG_INFO("[Agent Platform] Background Scheduler & Multi-Agent Runtime started on port %d.", port);
    }

    void stop() {
        if (!running_.exchange(false)) return;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!in_flight_http_run_id_.empty() &&
                g_active_interactive_streams.load(std::memory_order_relaxed) <= 0) {
                g_stop_requested.store(true, std::memory_order_relaxed);
            }
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        LOG_INFO("[Agent Platform] Background Scheduler & Multi-Agent Runtime stopped.");
    }

    void seed_default_agents_if_empty() {
        std::lock_guard<std::mutex> lock(data_mutex_);
        std::filesystem::path ag_dir = ensure_dir("agents");
        std::error_code ec;
        bool has_any = false;
        for (const auto& entry : std::filesystem::directory_iterator(ag_dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".json") {
                has_any = true;
                break;
            }
        }
        if (!has_any) {
            json builtin = get_builtin_hub_catalog();
            for (const auto& ag : builtin["agents"]) {
                json norm = normalize_agent_doc(ag, ag.value("id", ""), /*strip_host_exec=*/true);
                write_json_atomic(ag_dir / (norm["id"].get<std::string>() + ".json"), norm);
            }
            std::filesystem::path app_dir = ensure_dir("agent_apps");
            for (const auto& ap : builtin["apps"]) {
                json norm = normalize_app_doc(ap, ap.value("id", ""));
                write_json_atomic(app_dir / (norm["id"].get<std::string>() + ".json"), norm);
            }
            LOG_INFO("[Agent Platform] Seeded starter Agents & Multi-Agent Application templates.");
        }
    }

    bool is_run_cancelled(const std::string& run_id) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        return cancelled_runs_.count(run_id) > 0 || !running_.load();
    }

    void cancel_run(const std::string& run_id) {
        if (run_id.empty()) return;
        bool should_signal_engine_stop = false;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            cancelled_runs_.insert(run_id);
            for (auto it = queue_.begin(); it != queue_.end(); ) {
                if (it->run_id == run_id) it = queue_.erase(it);
                else ++it;
            }
            if (in_flight_http_run_id_ == run_id &&
                g_active_interactive_streams.load(std::memory_order_relaxed) <= 0) {
                should_signal_engine_stop = true;
            }
        }
        if (should_signal_engine_stop) {
            LOG_INFO("[Agent Platform] Signalling engine stop for active background run '%s'.", run_id.c_str());
            g_stop_requested.store(true, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> dlock(data_mutex_);
        std::filesystem::path rp = ensure_dir("agent_runs") / (run_id + ".json");
        json rdoc;
        if (read_json_file(rp, rdoc)) {
            if (rdoc.value("status", "") == "queued" || rdoc.value("status", "") == "running") {
                rdoc["status"] = "cancelled";
                rdoc["status_note"] = "Cancelled by user.";
                rdoc["updated_at"] = now_epoch_ms();
                write_json_atomic(rp, rdoc);
            }
        }
    }

    void cancel_schedule_runs(const std::string& schedule_id) {
        if (schedule_id.empty()) return;
        std::vector<std::string> runs_to_cancel;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            for (const auto& qt : queue_) {
                if (qt.kind == "schedule" && qt.target_id == schedule_id && !qt.run_id.empty()) {
                    runs_to_cancel.push_back(qt.run_id);
                }
            }
            if (active_task_schedule_id_ == schedule_id && !active_task_run_id_.empty()) {
                runs_to_cancel.push_back(active_task_run_id_);
            }
        }
        for (const auto& rid : runs_to_cancel) {
            cancel_run(rid);
        }
    }

    json load_schedules_unlocked() {
        std::filesystem::path sp = ensure_dir("schedules") / "schedules.json";
        json doc;
        if (read_json_file(sp, doc) && doc.is_array()) return doc;
        return json::array();
    }

    void save_schedules_unlocked(const json& arr) {
        std::filesystem::path sp = ensure_dir("schedules") / "schedules.json";
        write_json_atomic(sp, arr);
    }

    void enqueue_task(QueuedPlatformTask task) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_.push_back(std::move(task));
        }
        queue_cv_.notify_one();
    }

    // Wait politely while any interactive chat stream or other GPU request holds the engine
    bool wait_for_gpu_idle(const std::string& run_id) {
        bool marked_waiting = false;
        while (running_.load()) {
            if (!run_id.empty() && is_run_cancelled(run_id)) return false;
            const bool interactive_busy = g_active_interactive_streams.load(std::memory_order_relaxed) > 0;
            const bool any_busy = g_engine_any_busy.load(std::memory_order_acquire);
            if (!interactive_busy && !any_busy) {
                return true;
            }
            if (!marked_waiting && !run_id.empty()) {
                marked_waiting = true;
                std::lock_guard<std::mutex> dlock(data_mutex_);
                std::filesystem::path rp = ensure_dir("agent_runs") / (run_id + ".json");
                json rdoc;
                if (read_json_file(rp, rdoc)) {
                    rdoc["gpu_wait"] = true;
                    rdoc["status_note"] = interactive_busy
                        ? "Queued behind active interactive GPU stream..."
                        : "Queued behind active GPU operation...";
                    rdoc["updated_at"] = now_epoch_ms();
                    write_json_atomic(rp, rdoc);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
        return false;
    }

    // Invoke local /v1/chat/completions over loopback with live SSE streaming + server tool exec
    struct LlmTurnResult {
        bool ok = false;
        std::string content;
        std::string reasoning;
        std::string error;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        int tool_calls_count = 0;
        json rounds_ui = json::array();
    };

    using LiveProgressCallback = std::function<void(
        const json& rounds_ui,
        const std::string& live_content,
        const std::string& activity_summary,
        int cur_round,
        int max_rounds,
        int tool_calls_count,
        int64_t elapsed_ms)>;

    LlmTurnResult invoke_local_chat_completion(
        const std::string& run_id,
        const json& messages,
        const json& allowed_tools,
        const std::string& operational_mode,
        float temperature,
        float top_p,
        float rep_penalty,
        bool thinking_enabled,
        const std::string& reasoning_effort,
        int max_tool_rounds,
        int timeout_sec = 3600,
        const LiveProgressCallback& on_progress = nullptr,
        const std::string& meta_agent_id = "",
        const std::string& meta_agent_title = "")
    {
        LlmTurnResult out;
        if (!wait_for_gpu_idle(run_id)) {
            out.error = "Run cancelled while waiting for GPU.";
            return out;
        }

        httplib::Client cli("127.0.0.1", server_port_);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(std::max(60, timeout_sec), 0);
        cli.set_write_timeout(30, 0);

        auto clean_hdr_val = [](std::string v) {
            for (char& c : v) {
                if (c == '\r' || c == '\n') c = ' ';
            }
            return v;
        };

        httplib::Headers hdrs = {
            {"X-Moecher-CSRF", moecher::tooling::get_or_init_csrf_token()},
            {"X-Moecher-Background-Job", "1"},
            {"Content-Type", "application/json"}
        };
        if (!run_id.empty()) hdrs.emplace("X-Moecher-Run-Id", clean_hdr_val(run_id));
        if (!meta_agent_id.empty()) hdrs.emplace("X-Moecher-Agent-Id", clean_hdr_val(meta_agent_id));
        if (!meta_agent_title.empty()) hdrs.emplace("X-Moecher-Agent-Title", clean_hdr_val(meta_agent_title));
        if (!moecher::tooling::g_server_api_key.empty()) {
            hdrs.emplace("Authorization", "Bearer " + moecher::tooling::g_server_api_key);
        }

        json resolved_tools = (operational_mode == "chat" && allowed_tools.empty())
            ? json::array()
            : moecher::agentic::resolve_canonical_tools(allowed_tools);

        // Filter out browser-only tools in headless server-side runs
        json headless_tools = json::array();
        if (resolved_tools.is_array()) {
            for (const auto& t : resolved_tools) {
                std::string fn = t.value("function", json::object()).value("name", "");
                if (fn == "inspect_live_preview" || fn == "create_3d_model" || fn == "model_3d") continue;
                headless_tools.push_back(t);
            }
        }

        // Tailor system prompt strictly to this Agent's actual headless_tools (no stray youtube_search / 3D / disabled tool instructions)
        json effective_messages = messages;
        if (effective_messages.is_array() && !effective_messages.empty() &&
            effective_messages[0].value("role", "") == "system" &&
            effective_messages[0].value("content", "") == moecher::agentic::g_current_system_prompt) {
            const bool had_embedded_schema = (
                moecher::agentic::g_current_system_prompt.find("<tools>") != std::string::npos ||
                moecher::agentic::g_current_system_prompt.find("Available Tool Schemas") != std::string::npos
            );
            const bool is_dsml = (moecher::agentic::g_current_system_prompt.find("DSML") != std::string::npos);
            std::string tailored_sys = moecher::agentic::g_base_system_prompt + moecher::p5::build_global_memory_prompt_block();
            if (!headless_tools.empty()) {
                tailored_sys += moecher::agentic::build_dynamic_tools_prompt(headless_tools, /*is_qwen=*/!is_dsml, /*emit_schema_block=*/had_embedded_schema);
            }
            effective_messages[0]["content"] = tailored_sys;
        }

        const bool use_stream = !run_id.empty();
        const int clamped_max_rounds = std::clamp(max_tool_rounds, 1, 150);
        json req_body = {
            {"messages", effective_messages},
            {"stream", use_stream},
            {"client_tool_execution", false},
            {"operational_mode", operational_mode},
            {"mode", operational_mode},
            {"intent_gating", operational_mode == "chat"},
            {"temperature", temperature},
            {"top_p", top_p},
            {"repetition_penalty", rep_penalty},
            {"max_tokens", 16384},
            {"enable_thinking", thinking_enabled},
            {"reasoning_effort", reasoning_effort},
            {"max_tool_rounds", clamped_max_rounds},
            {"tools", headless_tools}
        };

        std::string serialized_req = req_body.dump(-1, ' ', false, json::error_handler_t::replace);
        httplib::Result res;
        int resp_status = 0;
        bool is_sse_stream = false;
        std::string raw_non_sse_body;
        std::string sse_line_buf;

        std::vector<json> rounds_vec;
        int cur_round = 1;
        int cur_max_rounds = clamped_max_rounds;
        bool cur_round_had_tools = false;
        std::string cur_round_content;
        std::string last_nonempty_content;
        std::string activity_summary = "Round 1/" + std::to_string(clamped_max_rounds) + " · Starting...";
        int total_tool_calls = 0;
        const int64_t turn_t0_ms = now_epoch_ms();
        int64_t last_flush_ms = 0;

        auto ensure_round_entry = [&](int rnum) -> json& {
            if (rnum < 1) rnum = 1;
            for (auto& rv : rounds_vec) {
                if (rv.value("round", 0) == rnum) return rv;
            }
            rounds_vec.push_back({
                {"round", rnum},
                {"status", "running"},
                {"title", "Reasoning & planning..."},
                {"durationMs", 0},
                {"thinking", ""},
                {"note", ""},
                {"tools", json::array()}
            });
            return rounds_vec.back();
        };

        auto emit_progress_snapshot = [&](bool force) {
            if (!on_progress) return;
            const int64_t now_ms = now_epoch_ms();
            if (!force && (now_ms - last_flush_ms) < 420) return;
            last_flush_ms = now_ms;
            json r_arr = json::array();
            for (const auto& rv : rounds_vec) r_arr.push_back(rv);
            on_progress(
                r_arr,
                cur_round_had_tools ? "" : cur_round_content,
                activity_summary,
                std::max(1, cur_round),
                cur_max_rounds,
                total_tool_calls,
                now_ms - turn_t0_ms);
        };

        auto process_sse_data_line = [&](const std::string& payload_str) {
            if (payload_str.empty() || payload_str == "[DONE]") return;
            json chunk;
            try { chunk = json::parse(payload_str); } catch (...) { return; }
            if (!chunk.is_object()) return;

            if (chunk.contains("usage") && chunk["usage"].is_object()) {
                out.prompt_tokens = chunk["usage"].value("prompt_tokens", out.prompt_tokens);
                out.completion_tokens = chunk["usage"].value("completion_tokens", out.completion_tokens);
            }
            if (!chunk.contains("choices") || !chunk["choices"].is_array() || chunk["choices"].empty()) {
                return;
            }
            const auto& delta = chunk["choices"][0].value("delta", json::object());
            if (!delta.is_object()) return;

            bool force_flush = false;
            if (delta.contains("agent_round_event") && delta["agent_round_event"].is_object()) {
                const auto& ev = delta["agent_round_event"];
                const std::string etype = ev.value("event", "");
                const int rnum = ev.value("round", std::max(1, cur_round));
                if (etype == "round_start") {
                    cur_round = rnum;
                    cur_max_rounds = ev.value("max_rounds", cur_max_rounds);
                    cur_round_had_tools = false;
                    cur_round_content.clear();
                    json& rcard = ensure_round_entry(rnum);
                    const bool is_synth = ev.value("synthesis", false);
                    if (is_synth) {
                        rcard["title"] = "Synthesizing final response...";
                        activity_summary = "Synthesizing final response...";
                    } else {
                        rcard["title"] = "Reasoning & planning...";
                        activity_summary = "Round " + std::to_string(rnum) + "/" + std::to_string(cur_max_rounds) + " · Thinking...";
                    }
                    force_flush = true;
                } else if (etype == "tool_start") {
                    cur_round = rnum;
                    json& rcard = ensure_round_entry(rnum);
                    if (!cur_round_had_tools && !trim_str(cur_round_content).empty()) {
                        std::string prev_note = rcard.value("note", "");
                        rcard["note"] = prev_note.empty() ? trim_str(cur_round_content) : (prev_note + "\n" + trim_str(cur_round_content));
                        cur_round_content.clear();
                    }
                    cur_round_had_tools = true;
                    total_tool_calls++;
                    std::string lbl = ev.value("label", "Running tool");
                    std::string tgt = ev.value("target", "");
                    std::string short_tgt = tgt.size() > 72 ? (tgt.substr(0, 72) + "...") : tgt;
                    rcard["title"] = short_tgt.empty() ? lbl : (lbl + ": " + short_tgt);
                    rcard["tools"].push_back({
                        {"id", ev.value("id", "")},
                        {"name", ev.value("name", "")},
                        {"label", lbl},
                        {"icon", ev.value("icon", "build")},
                        {"target", tgt},
                        {"status", "active"},
                        {"outputPreview", ""}
                    });
                    activity_summary = "Round " + std::to_string(rnum) + "/" + std::to_string(cur_max_rounds) + " · " + rcard["title"].get<std::string>();
                    force_flush = true;
                } else if (etype == "tool_done") {
                    cur_round = rnum;
                    json& rcard = ensure_round_entry(rnum);
                    std::string tid = ev.value("id", "");
                    std::string done_lbl = ev.value("label", "Completed");
                    std::string tgt = ev.value("target", "");
                    std::string short_tgt = tgt.size() > 72 ? (tgt.substr(0, 72) + "...") : tgt;
                    for (auto& tr : rcard["tools"]) {
                        if (tr.value("id", "") == tid) {
                            tr["status"] = "completed";
                            tr["label"] = done_lbl;
                            tr["durationMs"] = ev.value("duration_ms", 0);
                            tr["outputPreview"] = ev.value("output_preview", "");
                            break;
                        }
                    }
                    rcard["title"] = short_tgt.empty() ? done_lbl : (done_lbl + ": " + short_tgt);
                    activity_summary = "Round " + std::to_string(rnum) + "/" + std::to_string(cur_max_rounds) + " · " + rcard["title"].get<std::string>();
                    force_flush = true;
                } else if (etype == "round_done") {
                    json& rcard = ensure_round_entry(rnum);
                    rcard["status"] = "done";
                    rcard["durationMs"] = ev.value("duration_ms", 0);
                    if (!ev.value("had_tools", false) &&
                        rcard.value("title", "") == "Reasoning & planning...") {
                        rcard["title"] = "Synthesized response";
                    }
                    force_flush = true;
                }
            }

            if (delta.contains("round_intro_note") && delta["round_intro_note"].is_string()) {
                json& rcard = ensure_round_entry(std::max(1, cur_round));
                std::string prev_n = rcard.value("note", "");
                rcard["note"] = trim_str(prev_n + delta["round_intro_note"].get<std::string>());
            }

            if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                const std::string& rt = delta["reasoning_content"].get_ref<const std::string&>();
                if (!rt.empty()) {
                    out.reasoning += rt;
                    json& rcard = ensure_round_entry(std::max(1, cur_round));
                    std::string cur_th = rcard.value("thinking", "") + rt;
                    if (cur_th.size() > 12000) {
                        cur_th = cur_th.substr(cur_th.size() - 12000);
                    }
                    rcard["thinking"] = std::move(cur_th);
                }
            }

            if (delta.contains("content") && delta["content"].is_string()) {
                const std::string& ct = delta["content"].get_ref<const std::string&>();
                if (!ct.empty()) {
                    cur_round_content += ct;
                    last_nonempty_content = cur_round_content;
                    if (!cur_round_had_tools) {
                        activity_summary = "Round " + std::to_string(std::max(1, cur_round)) + "/" + std::to_string(cur_max_rounds) + " · Writing response...";
                    }
                }
            }

            emit_progress_snapshot(force_flush);
        };

        for (int attempt = 0; attempt < 600; ++attempt) {
            if (!wait_for_gpu_idle(run_id)) {
                out.error = "Run cancelled while waiting for GPU.";
                return out;
            }
            resp_status = 0;
            is_sse_stream = false;
            raw_non_sse_body.clear();
            sse_line_buf.clear();
            rounds_vec.clear();
            cur_round = 1;
            cur_round_had_tools = false;
            cur_round_content.clear();
            last_nonempty_content.clear();
            total_tool_calls = 0;
            out.reasoning.clear();

            httplib::Request http_req;
            http_req.method = "POST";
            http_req.path = "/v1/chat/completions";
            http_req.headers = hdrs;
            http_req.body = serialized_req;
            http_req.response_handler = [&](const httplib::Response& response) -> bool {
                resp_status = response.status;
                std::string ctype = response.get_header_value("Content-Type");
                is_sse_stream = (ctype.find("text/event-stream") != std::string::npos);
                return true;
            };
            http_req.content_receiver = [&](const char* data, size_t data_length, uint64_t /*offset*/, uint64_t /*total_length*/) -> bool {
                if (!run_id.empty() && is_run_cancelled(run_id)) {
                    if (g_active_interactive_streams.load(std::memory_order_relaxed) <= 0) {
                        g_stop_requested.store(true, std::memory_order_relaxed);
                    }
                    return false;
                }
                if (!is_sse_stream || resp_status != 200) {
                    raw_non_sse_body.append(data, data_length);
                    return true;
                }
                sse_line_buf.append(data, data_length);
                size_t nl_pos = 0;
                while ((nl_pos = sse_line_buf.find('\n')) != std::string::npos) {
                    std::string line = sse_line_buf.substr(0, nl_pos);
                    sse_line_buf.erase(0, nl_pos + 1);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.rfind("data: ", 0) == 0) {
                        process_sse_data_line(line.substr(6));
                    }
                }
                return true;
            };

            {
                std::lock_guard<std::mutex> qlock(queue_mutex_);
                in_flight_http_run_id_ = run_id;
            }
            res = cli.send(http_req);
            {
                std::lock_guard<std::mutex> qlock(queue_mutex_);
                if (in_flight_http_run_id_ == run_id) {
                    in_flight_http_run_id_.clear();
                }
            }
            int eff_status = res ? res->status : resp_status;
            if (eff_status == 429) {
                std::this_thread::sleep_for(std::chrono::milliseconds(400));
                continue;
            }
            break;
        }
        if (!res) {
            // Never leave an orphaned server-side request holding the GPU engine after a client timeout/abort
            if (g_engine_any_busy.load(std::memory_order_acquire) &&
                g_active_interactive_streams.load(std::memory_order_relaxed) <= 0) {
                LOG_WARN("[Agent Platform] Loopback HTTP disconnected while engine still busy; signalling stop to prevent orphan.");
                g_stop_requested.store(true, std::memory_order_relaxed);
                for (int w = 0; w < 100 && g_engine_any_busy.load(std::memory_order_acquire); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
            out.error = (!run_id.empty() && is_run_cancelled(run_id))
                ? "Run cancelled."
                : "Loopback HTTP request to /v1/chat/completions failed or timed out.";
            return out;
        }
        if (!run_id.empty() && is_run_cancelled(run_id)) {
            out.error = "Run cancelled.";
            return out;
        }
        const int final_http_status = res->status > 0 ? res->status : resp_status;
        if (final_http_status != 200) {
            std::string err_body = !raw_non_sse_body.empty() ? raw_non_sse_body : res->body;
            out.error = "HTTP " + std::to_string(final_http_status) + ": " + err_body.substr(0, 300);
            return out;
        }
        if (is_sse_stream) {
            if (!sse_line_buf.empty()) {
                std::string tail = sse_line_buf;
                if (!tail.empty() && tail.back() == '\r') tail.pop_back();
                if (tail.rfind("data: ", 0) == 0) process_sse_data_line(tail.substr(6));
            }
            out.content = !cur_round_content.empty() ? cur_round_content : last_nonempty_content;
            out.tool_calls_count = total_tool_calls;
            for (auto& rv : rounds_vec) {
                if (rv.value("status", "") == "running") rv["status"] = "done";
                out.rounds_ui.push_back(std::move(rv));
            }
            out.ok = true;
            return out;
        }
        try {
            std::string body_str = !raw_non_sse_body.empty() ? raw_non_sse_body : res->body;
            json rj = json::parse(body_str);
            if (rj.contains("choices") && rj["choices"].is_array() && !rj["choices"].empty()) {
                const auto& msg = rj["choices"][0].value("message", json::object());
                out.content = msg.value("content", "");
                out.reasoning = msg.value("reasoning_content", "");
                out.ok = true;
            } else {
                out.error = "Malformed completion response (no choices).";
            }
            if (rj.contains("usage") && rj["usage"].is_object()) {
                out.prompt_tokens = rj["usage"].value("prompt_tokens", 0);
                out.completion_tokens = rj["usage"].value("completion_tokens", 0);
            }
        } catch (const std::exception& e) {
            out.error = std::string("JSON parse error: ") + e.what();
        }
        return out;
    }

    // Build prompt for a single Agent step (injecting {{input}}, {{state}}, {{prev_output}}, {{iteration}})
    static std::string build_agent_user_prompt(
        const json& agent_doc,
        const std::string& input_val,
        const json& global_state,
        int iteration,
        int max_iterations,
        const std::string& prev_output,
        const std::string& custom_input_tpl = "",
        const json& connected_workers = json::array())
    {
        std::string master = agent_doc.value("master_prompt", "");
        std::string state_str = global_state.empty() ? "{}" : global_state.dump(2);
        std::string eff_input = input_val;
        if (eff_input.empty()) {
            eff_input = agent_doc.value("input_contract", json::object()).value("default_value", "");
        }
        if (!custom_input_tpl.empty()) {
            std::string tpl = custom_input_tpl;
            replace_all_inplace(tpl, "{{input}}", eff_input);
            replace_all_inplace(tpl, "{{state}}", state_str);
            replace_all_inplace(tpl, "{{prev_output}}", prev_output);
            replace_all_inplace(tpl, "{{iteration}}", std::to_string(iteration));
            eff_input = tpl;
        }

        bool used_input_placeholder = (master.find("{{input}}") != std::string::npos);
        bool used_state_placeholder = (master.find("{{state}}") != std::string::npos);
        bool used_prev_placeholder  = (master.find("{{prev_output}}") != std::string::npos);

        replace_all_inplace(master, "{{input}}", eff_input);
        replace_all_inplace(master, "{{state}}", state_str);
        replace_all_inplace(master, "{{prev_output}}", prev_output);
        replace_all_inplace(master, "{{iteration}}", std::to_string(iteration));

        std::ostringstream oss;
        if (!master.empty()) {
            oss << master << "\n\n";
        }
        if (!used_input_placeholder && !eff_input.empty()) {
            std::string in_name = agent_doc.value("input_contract", json::object()).value("name", "input");
            oss << "## Agent Input (`" << in_name << "`):\n" << eff_input << "\n\n";
        }
        if (!used_state_placeholder && !global_state.empty()) {
            oss << "## Shared Global Application State:\n```json\n" << state_str << "\n```\n\n";
        }
        if (iteration > 1) {
            std::string stop_tok = agent_doc.value("self_loop", json::object()).value("stop_token", "[[AGENT_DONE]]");
            std::string fb_tpl = agent_doc.value("self_loop", json::object()).value("feedback_template", "");
            if (!fb_tpl.empty()) {
                replace_all_inplace(fb_tpl, "{{prev_output}}", prev_output);
                replace_all_inplace(fb_tpl, "{{iteration}}", std::to_string(iteration));
                replace_all_inplace(fb_tpl, "{{input}}", eff_input);
                oss << fb_tpl << "\n\n";
            } else if (!used_prev_placeholder) {
                oss << "## Self-Iteration Feedback Loop (Cycle " << iteration << " of " << max_iterations << "):\n"
                    << "Your previous cycle produced the following output:\n"
                    << "---\n" << prev_output << "\n---\n"
                    << "Critically verify your work (inspect workspace files/outputs if applicable), apply concrete improvements or fixes, "
                    << "and include `" << stop_tok << "` at the end of your response once every requirement is verified complete.\n\n";
            }
        }
        const json oauth_cap = agent_doc.value("oauth_capabilities", json::object());
        if (oauth_cap.is_object() && oauth_cap.value("enabled", false)) {
            std::string prov_list;
            if (oauth_cap.contains("providers") && oauth_cap["providers"].is_array()) {
                for (const auto& pv : oauth_cap["providers"]) {
                    if (pv.is_string() && !pv.get<std::string>().empty()) {
                        if (!prov_list.empty()) prov_list += ", ";
                        prov_list += "`" + pv.get<std::string>() + "`";
                    }
                }
            }
            if (prov_list.empty()) prov_list = "`reddit`";
            oss << "## OAuth External Publishing Capability (ACTIVE for " << prov_list << "):\n"
                << "- You HAVE native OAuth publishing capability via the `queue_oauth_action` tool.\n"
                << "- Do NOT state that you cannot post to " << prov_list << ". For EVERY post, comment, reply, or issue you want to publish, invoke `queue_oauth_action` with:\n"
                << "  - `provider`: target service id (e.g. `\"reddit\"` or `\"github\"`)\n"
                << "  - `action_type`: `\"post_comment\"`, `\"submit_post\"`, `\"create_issue\"`, `\"comment_issue\"`, or `\"post_message\"`\n"
                << "  - `target_url`: exact full URL of the target thread, repository, or issue\n"
                << "  - `title`: post/issue title or short thread label\n"
                << "  - `content`: exact ready-to-publish body text\n"
                << "- Each `queue_oauth_action` call places the action in Minnie's Outbound OAuth Approval & Batch Commit Queue so the user can review, edit inline, authenticate via OAuth2, and commit in one click without blocking this workflow.\n"
                << "- After queuing all actions via `queue_oauth_action`, also present a clear summary of all queued items in your final response.\n\n";
        }
        if (connected_workers.is_array() && !connected_workers.empty()) {
            oss << "## Connected Downstream Worker Agents (Orchestrator Dispatch Roster):\n";
            for (const auto& w : connected_workers) {
                oss << "- **`" << w.value("node_id", "") << "`** (" << w.value("label", "")
                    << " — Agent: *" << w.value("agent_title", "") << "*): expects `"
                    << w.value("input_name", "input") << "` — " << w.value("description", "") << "\n";
            }
            oss << "\n## Orchestrator Control Protocol:\n"
                << "Emit an `<orchestrator_action>` JSON block at the end of your reply to update Global State, dispatch tasks to worker nodes, or finalize the application:\n"
                << "```xml\n"
                << "<orchestrator_action>\n"
                << "{\n"
                << "  \"set_state\": {\"key\": \"value\"},\n"
                << "  \"dispatch\": [{\"target_node\": \"<node_id>\", \"input\": \"<specific instructions & context>\"}],\n"
                << "  \"done\": false,\n"
                << "  \"final_output\": \"<complete synthesized answer when done=true>\"\n"
                << "}\n"
                << "</orchestrator_action>\n"
                << "```\n";
        }
        return oss.str();
    }

    // Parse `<state_update>{...}</state_update>` from any worker Agent output
    static void apply_inline_state_updates(const std::string& text, json& global_state) {
        size_t pos = 0;
        while ((pos = text.find("<state_update>", pos)) != std::string::npos) {
            size_t end = text.find("</state_update>", pos + 14);
            if (end == std::string::npos) break;
            std::string body = trim_str(text.substr(pos + 14, end - (pos + 14)));
            try {
                json patch = json::parse(body);
                if (patch.is_object()) {
                    for (auto it = patch.begin(); it != patch.end(); ++it) {
                        global_state[it.key()] = it.value();
                    }
                }
            } catch (...) {}
            pos = end + 15;
        }
    }

    // Parse `<orchestrator_action>{...}</orchestrator_action>` (or fallback JSON block with dispatch/done)
    static bool parse_orchestrator_action(const std::string& text, json& out_action) {
        size_t open = text.rfind("<orchestrator_action>");
        if (open != std::string::npos) {
            size_t close = text.find("</orchestrator_action>", open + 21);
            std::string body = (close != std::string::npos)
                ? text.substr(open + 21, close - (open + 21))
                : text.substr(open + 21);
            body = trim_str(body);
            // Strip optional markdown ```json fences inside tag
            if (body.rfind("```", 0) == 0) {
                size_t nl = body.find('\n');
                if (nl != std::string::npos) body = body.substr(nl + 1);
                size_t end_f = body.rfind("```");
                if (end_f != std::string::npos) body = body.substr(0, end_f);
            }
            try {
                json parsed = json::parse(trim_str(body));
                if (parsed.is_object()) {
                    out_action = std::move(parsed);
                    return true;
                }
            } catch (...) {}
        }
        // Fallback: look for ```json { ... "dispatch" or "final_output" ... } ```
        size_t fence = text.rfind("```json");
        if (fence != std::string::npos) {
            size_t start = text.find('{', fence);
            size_t end_f = text.find("```", fence + 7);
            if (start != std::string::npos && end_f != std::string::npos && start < end_f) {
                try {
                    json parsed = json::parse(text.substr(start, end_f - start));
                    if (parsed.is_object() && (parsed.contains("dispatch") || parsed.contains("final_output") || parsed.contains("set_state"))) {
                        out_action = std::move(parsed);
                        return true;
                    }
                } catch (...) {}
            }
        }
        return false;
    }

    static bool check_self_loop_converged(const json& self_loop_cfg, const std::string& output_text) {
        std::string stype = self_loop_cfg.value("stop_condition_type", "token");
        if (stype == "max_only") return false;
        std::string stop_tok = self_loop_cfg.value("stop_token", "[[AGENT_DONE]]");
        if (!stop_tok.empty() && output_text.find(stop_tok) != std::string::npos) {
            return true;
        }
        if (stype == "json_done") {
            if (output_text.find("\"done\":true") != std::string::npos ||
                output_text.find("\"done\": true") != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    static bool evaluate_edge_condition(const std::string& cond_raw, const std::string& node_output, const json& global_state) {
        std::string cond = trim_str(cond_raw);
        if (cond.empty() || cond == "always") return true;
        if (cond == "on_dispatch") return false; // Handled exclusively by Orchestrator dispatch
        if (cond.rfind("contains:", 0) == 0) {
            std::string needle = to_lower_str(trim_str(cond.substr(9)));
            return !needle.empty() && to_lower_str(node_output).find(needle) != std::string::npos;
        }
        if (cond.rfind("not_contains:", 0) == 0) {
            std::string needle = to_lower_str(trim_str(cond.substr(13)));
            return needle.empty() || to_lower_str(node_output).find(needle) == std::string::npos;
        }
        if (cond.rfind("state_eq:", 0) == 0) {
            std::string expr = trim_str(cond.substr(9));
            size_t eq = expr.find('=');
            if (eq == std::string::npos) return false;
            std::string k = trim_str(expr.substr(0, eq));
            std::string v = trim_str(expr.substr(eq + 1));
            if (!global_state.contains(k)) return false;
            if (global_state[k].is_string()) return global_state[k].get<std::string>() == v;
            if (global_state[k].is_boolean()) return (global_state[k].get<bool>() ? "true" : "false") == to_lower_str(v);
            return global_state[k].dump() == v;
        }
        return true;
    }

    void update_run_doc(const std::string& run_id, const std::function<void(json&)>& mutator) {
        std::lock_guard<std::mutex> dlock(data_mutex_);
        std::filesystem::path rp = ensure_dir("agent_runs") / (run_id + ".json");
        json rdoc;
        if (!read_json_file(rp, rdoc)) {
            rdoc = {{"id", run_id}, {"created_at", now_epoch_ms()}, {"steps", json::array()}};
        }
        mutator(rdoc);
        rdoc["updated_at"] = now_epoch_ms();
        write_json_atomic(rp, rdoc);
    }

    void persist_run_as_chat_session(
        const std::string& session_id,
        const std::string& title,
        const json& chat_history,
        const json& turns_ui,
        const std::string& status,
        const std::string& active_run_id = "")
    {
        if (!is_safe_entity_id(session_id)) return;
        std::lock_guard<std::mutex> dlock(data_mutex_);
        int64_t ts = now_epoch_ms();
        int64_t created_ts = ts;
        std::filesystem::path sp = ensure_dir("sessions") / (session_id + ".json");
        json existing;
        if (read_json_file(sp, existing) && existing.is_object()) {
            created_ts = existing.value("created_at", ts);
        }
        int total_rounds = 0;
        int total_tools = 0;
        if (turns_ui.is_array()) {
            for (const auto& t : turns_ui) {
                const auto& asst = t.value("assistant", json::object());
                if (asst.contains("rounds") && asst["rounds"].is_array()) {
                    total_rounds += static_cast<int>(asst["rounds"].size());
                    for (const auto& r : asst["rounds"]) {
                        if (r.contains("tools") && r["tools"].is_array()) {
                            total_tools += static_cast<int>(r["tools"].size());
                        }
                    }
                }
            }
        }
        json sdoc = {
            {"id", session_id},
            {"title", title},
            {"status", status},
            {"active_run_id", active_run_id},
            {"created_at", created_ts},
            {"updated_at", ts},
            {"round", std::max(1, total_rounds)},
            {"max_rounds", 150},
            {"tool_calls_count", total_tools},
            {"files_inspected_count", 0},
            {"chat_history", chat_history},
            {"turns_ui", turns_ui},
            {"fact_ledger", json::array()}
        };
        write_json_atomic(sp, sdoc);
    }

    // Execute a single Agent (including Self-Iterating Output -> Own Input loop!)
    bool execute_single_agent_task(
        const std::string& run_id,
        const std::string& session_id,
        const json& agent_doc,
        const std::string& initial_input,
        json& io_global_state,
        std::string& out_final_text,
        bool save_standalone_session = true,
        json* ext_sess_chat = nullptr,
        json* ext_sess_turns = nullptr,
        const std::string& ext_session_title = "",
        const std::string& node_id = "",
        const std::string& node_label = "")
    {
        const json self_loop = agent_doc.value("self_loop", json::object());
        const bool loop_enabled = self_loop.value("enabled", false);
        const int max_iters = loop_enabled ? std::clamp(self_loop.value("max_iterations", 3), 1, 20) : 1;
        const json sampling = agent_doc.value("sampling", json::object());
        const std::string op_mode = agent_doc.value("operational_mode", "agentic");
        const json tools = agent_doc.value("tools", json::array());

        std::string prev_output;
        json local_sess_chat = json::array();
        json local_sess_turns = json::array();
        json& sess_chat = ext_sess_chat ? *ext_sess_chat : local_sess_chat;
        json& sess_turns = ext_sess_turns ? *ext_sess_turns : local_sess_turns;
        const std::string eff_sess_title = !ext_session_title.empty()
            ? ext_session_title
            : ("⚡ " + agent_doc.value("title", "Agent Run"));

        for (int iter = 1; iter <= max_iters; ++iter) {
            if (is_run_cancelled(run_id)) return false;

            std::string prompt = build_agent_user_prompt(
                agent_doc, initial_input, io_global_state, iter, max_iters, prev_output);

            const std::string base_actor_label = !node_label.empty()
                ? ("✦ Node: " + node_label + " (" + agent_doc.value("title", "Agent") + ")")
                : ("🤖 Agent: " + agent_doc.value("title", "Agent"));
            const std::string user_label = loop_enabled
                ? (base_actor_label + " — Self-Iteration " + std::to_string(iter) + "/" + std::to_string(max_iters) +
                   "\n" + (iter == 1 ? (initial_input.empty() ? "(Default Input)" : initial_input) : ("Self-Iteration Feedback from Cycle " + std::to_string(iter - 1))))
                : (base_actor_label + (initial_input.empty() ? "" : ("\n" + initial_input)));

            const std::string step_prefix = !node_label.empty()
                ? (node_label + (loop_enabled ? (" (Cycle " + std::to_string(iter) + "/" + std::to_string(max_iters) + ")") : ""))
                : (agent_doc.value("title", "Agent") + (loop_enabled ? (" (Cycle " + std::to_string(iter) + "/" + std::to_string(max_iters) + ")") : ""));

            update_run_doc(run_id, [&](json& rd) {
                rd["status"] = "running";
                rd["gpu_wait"] = false;
                rd["current_iteration"] = iter;
                rd["max_iterations"] = max_iters;
                rd["status_note"] = "Running " + step_prefix + " · Starting...";
                rd["live_turn"] = {
                    {"active", true},
                    {"node_id", node_id},
                    {"node_label", node_label},
                    {"agent_title", agent_doc.value("title", "Agent")},
                    {"iteration", iter},
                    {"max_iterations", max_iters},
                    {"userText", user_label.substr(0, 2400)},
                    {"mode", op_mode},
                    {"round", 1},
                    {"max_rounds", sampling.value("max_tool_rounds", 35)},
                    {"tool_calls_count", 0},
                    {"elapsed_ms", 0},
                    {"content", ""},
                    {"rounds", json::array()}
                };
            });

            if (!session_id.empty()) {
                json live_chat = sess_chat;
                live_chat.push_back({{"role", "user"}, {"content", prompt}});
                json live_turns = sess_turns;
                live_turns.push_back({
                    {"userText", user_label.substr(0, 2400)},
                    {"wasVoice", false},
                    {"assistant", {
                        {"mode", op_mode},
                        {"finalContent", ""},
                        {"content", ""},
                        {"elapsedSec", 0.0},
                        {"rounds", json::array({{
                            {"round", 1},
                            {"status", "running"},
                            {"title", "Starting..."},
                            {"durationMs", 0},
                            {"thinking", ""},
                            {"note", ""},
                            {"tools", json::array()}
                        }})}
                    }}
                });
                persist_run_as_chat_session(session_id, eff_sess_title, live_chat, live_turns, "in_progress", run_id);
            }

            int64_t t0 = now_epoch_ms();
            int64_t last_sess_disk_ms = 0;
            json msgs = json::array({
                {{"role", "system"}, {"content", moecher::agentic::g_current_system_prompt}},
                {{"role", "user"}, {"content", prompt}}
            });

            auto live_cb = [&](const json& rounds_ui, const std::string& live_content, const std::string& activity_summary,
                               int cur_round, int max_rounds, int tool_calls_count, int64_t elapsed_ms) {
                update_run_doc(run_id, [&](json& rd) {
                    rd["gpu_wait"] = false;
                    rd["status_note"] = step_prefix + " · " + activity_summary;
                    rd["live_turn"] = {
                        {"active", true},
                        {"node_id", node_id},
                        {"node_label", node_label},
                        {"agent_title", agent_doc.value("title", "Agent")},
                        {"iteration", iter},
                        {"max_iterations", max_iters},
                        {"userText", user_label.substr(0, 2400)},
                        {"mode", op_mode},
                        {"round", cur_round},
                        {"max_rounds", max_rounds},
                        {"tool_calls_count", tool_calls_count},
                        {"elapsed_ms", elapsed_ms},
                        {"content", live_content},
                        {"rounds", rounds_ui}
                    };
                });

                const int64_t now_ms = now_epoch_ms();
                if (!session_id.empty() && (now_ms - last_sess_disk_ms) >= 1100) {
                    last_sess_disk_ms = now_ms;
                    json live_chat = sess_chat;
                    live_chat.push_back({{"role", "user"}, {"content", prompt}});
                    if (!live_content.empty()) {
                        live_chat.push_back({{"role", "assistant"}, {"content", live_content}});
                    }
                    json live_turns = sess_turns;
                    live_turns.push_back({
                        {"userText", user_label.substr(0, 2400)},
                        {"wasVoice", false},
                        {"assistant", {
                            {"mode", op_mode},
                            {"finalContent", live_content},
                            {"content", live_content},
                            {"elapsedSec", elapsed_ms / 1000.0},
                            {"rounds", rounds_ui}
                        }}
                    });
                    persist_run_as_chat_session(session_id, eff_sess_title, live_chat, live_turns, "in_progress", run_id);
                }
            };

            auto res = invoke_local_chat_completion(
                run_id,
                msgs,
                tools,
                op_mode,
                sampling.value("temperature", 0.25f),
                sampling.value("top_p", 0.95f),
                sampling.value("repetition_penalty", 1.0f),
                sampling.value("thinking_enabled", true),
                sampling.value("reasoning_effort", "high"),
                sampling.value("max_tool_rounds", 35),
                3600,
                live_cb,
                agent_doc.value("id", ""),
                agent_doc.value("title", ""));

            int64_t dur_ms = now_epoch_ms() - t0;
            if (!res.ok) {
                const bool was_cancelled = !run_id.empty() && is_run_cancelled(run_id);
                out_final_text = was_cancelled
                    ? "[Run cancelled by user]"
                    : ("[Agent Execution Error: " + res.error + "]");
                update_run_doc(run_id, [&](json& rd) {
                    rd["status"] = was_cancelled ? "cancelled" : "failed";
                    rd["error"] = res.error;
                    rd["live_turn"] = {{"active", false}};
                    rd["steps"].push_back({
                        {"step", static_cast<int>(rd["steps"].size()) + 1},
                        {"node_id", node_id},
                        {"node_label", node_label},
                        {"agent_id", agent_doc.value("id", "")},
                        {"agent_title", agent_doc.value("title", "")},
                        {"iteration", iter},
                        {"status", was_cancelled ? "cancelled" : "failed"},
                        {"duration_ms", dur_ms},
                        {"input", iter == 1 ? initial_input.substr(0, 2000) : prev_output.substr(0, 1200)},
                        {"output", out_final_text},
                        {"rounds", res.rounds_ui}
                    });
                });
                if (save_standalone_session && !session_id.empty()) {
                    persist_run_as_chat_session(session_id, eff_sess_title, sess_chat, sess_turns, was_cancelled ? "interrupted" : "completed", "");
                }
                return false;
            }

            apply_inline_state_updates(res.content, io_global_state);
            std::string write_key = agent_doc.value("output_contract", json::object()).value("state_write_key", "");
            std::string cleaned_out = res.content;
            std::string stop_tok = self_loop.value("stop_token", "[[AGENT_DONE]]");
            bool converged = loop_enabled && check_self_loop_converged(self_loop, res.content);
            if (!stop_tok.empty()) {
                replace_all_inplace(cleaned_out, stop_tok, "");
                cleaned_out = trim_str(cleaned_out);
            }
            if (!write_key.empty()) {
                io_global_state[write_key] = cleaned_out;
            }

            prev_output = cleaned_out;
            out_final_text = cleaned_out;

            json finalized_rounds = res.rounds_ui;
            if (!finalized_rounds.is_array() || finalized_rounds.empty()) {
                finalized_rounds = json::array({{
                    {"round", iter},
                    {"status", "done"},
                    {"title", loop_enabled ? ("Self-Iteration " + std::to_string(iter) + (converged ? " (Converged)" : "")) : "Agent Execution"},
                    {"durationMs", dur_ms},
                    {"thinking", res.reasoning.substr(0, 8000)},
                    {"note", ""},
                    {"tools", json::array()}
                }});
            }

            sess_chat.push_back({{"role", "user"}, {"content", prompt}});
            sess_chat.push_back({{"role", "assistant"}, {"content", cleaned_out}});
            sess_turns.push_back({
                {"userText", user_label.substr(0, 2400)},
                {"wasVoice", false},
                {"assistant", {
                    {"mode", op_mode},
                    {"finalContent", cleaned_out},
                    {"content", cleaned_out},
                    {"elapsedSec", dur_ms / 1000.0},
                    {"rounds", finalized_rounds}
                }}
            });

            update_run_doc(run_id, [&](json& rd) {
                rd["global_state"] = io_global_state;
                rd["final_output"] = out_final_text;
                rd["live_turn"] = {{"active", false}};
                rd["steps"].push_back({
                    {"step", static_cast<int>(rd["steps"].size()) + 1},
                    {"node_id", node_id},
                    {"node_label", node_label},
                    {"agent_id", agent_doc.value("id", "")},
                    {"agent_title", agent_doc.value("title", "")},
                    {"iteration", iter},
                    {"converged", converged},
                    {"status", "done"},
                    {"duration_ms", dur_ms},
                    {"tool_calls_count", res.tool_calls_count},
                    {"user_label", user_label.substr(0, 2400)},
                    {"mode", op_mode},
                    {"input", (iter == 1 ? initial_input : "[Self-feedback from Cycle " + std::to_string(iter - 1) + "]").substr(0, 2000)},
                    {"output", cleaned_out.substr(0, 16000)},
                    {"reasoning_preview", res.reasoning.substr(0, 2000)},
                    {"rounds", finalized_rounds}
                });
            });

            if (!session_id.empty()) {
                persist_run_as_chat_session(
                    session_id,
                    eff_sess_title,
                    sess_chat,
                    sess_turns,
                    (!save_standalone_session || (iter < max_iters && !converged)) ? "in_progress" : "completed",
                    (!save_standalone_session || (iter < max_iters && !converged)) ? run_id : "");
            }

            if (converged) break;
        }

        if (save_standalone_session) {
            if (!session_id.empty()) {
                persist_run_as_chat_session(
                    session_id,
                    eff_sess_title,
                    sess_chat,
                    sess_turns,
                    "completed",
                    "");
            }
            moecher::p5::notify_mobile_gateway_event(
                "run_complete",
                "Agent Finished: " + agent_doc.value("title", "Agent"),
                out_final_text.substr(0, 500));
        }
        return true;
    }

    // Execute a Multi-Agent Graph & Orchestrator Application (.moecher-app.json)
    bool execute_multi_agent_app_task(
        const std::string& run_id,
        const std::string& session_id,
        const json& app_doc,
        const std::string& app_input,
        const json& extra_initial_state,
        std::string& out_final_text)
    {
        json global_state = app_doc.value("initial_global_state", json::object());
        if (!global_state.is_object()) global_state = json::object();
        if (extra_initial_state.is_object()) {
            for (auto it = extra_initial_state.begin(); it != extra_initial_state.end(); ++it) {
                global_state[it.key()] = it.value();
            }
        }
        global_state["_app_input"] = app_input;

        const json nodes = app_doc.value("nodes", json::array());
        const json edges = app_doc.value("edges", json::array());
        const int max_steps = std::clamp(app_doc.value("max_graph_steps", 20), 1, 64);
        std::string entry_id = app_doc.value("entry_node_id", "");
        if (entry_id.empty() && !nodes.empty()) entry_id = nodes[0].value("node_id", "");

        std::unordered_map<std::string, json> node_map;
        std::unordered_map<std::string, json> agent_cache;
        json node_statuses = json::object();

        {
            std::lock_guard<std::mutex> dlock(data_mutex_);
            std::filesystem::path ag_dir = ensure_dir("agents");
            for (const auto& n : nodes) {
                std::string nid = n.value("node_id", "");
                std::string aid = n.value("agent_id", "");
                node_map[nid] = n;
                node_statuses[nid] = "idle";
                if (!aid.empty() && !agent_cache.count(aid) && is_safe_entity_id(aid)) {
                    json ag;
                    if (read_json_file(ag_dir / (aid + ".json"), ag)) {
                        agent_cache[aid] = ag;
                    }
                }
            }
        }

        if (entry_id.empty() || !node_map.count(entry_id)) {
            out_final_text = "[Multi-Agent App Error: Entry node not found in graph.]";
            update_run_doc(run_id, [&](json& rd) {
                rd["status"] = "failed";
                rd["error"] = out_final_text;
            });
            return false;
        }

        struct GraphActivation {
            std::string node_id;
            std::string input_payload;
            std::string caller_orchestrator_id;
        };
        std::deque<GraphActivation> work_q;
        work_q.push_back({entry_id, app_input, ""});

        json sess_chat = json::array();
        json sess_turns = json::array();
        int step_num = 0;

        while (!work_q.empty() && step_num < max_steps) {
            if (is_run_cancelled(run_id)) return false;
            GraphActivation act = std::move(work_q.front());
            work_q.pop_front();

            auto nit = node_map.find(act.node_id);
            if (nit == node_map.end()) continue;
            const json& gnode = nit->second;
            std::string aid = gnode.value("agent_id", "");
            json agent_doc = agent_cache.count(aid)
                ? agent_cache[aid]
                : normalize_agent_doc({{"title", gnode.value("label", act.node_id)}, {"operational_mode", "agentic"}});

            // Apply node-level overrides (orchestrator role, self-loop / graph self-edge, state_write_key)
            bool has_graph_self_edge = false;
            for (const auto& e : edges) {
                if (e.value("from_node", "") == act.node_id && e.value("to_node", "") == act.node_id) {
                    has_graph_self_edge = true;
                    break;
                }
            }
            if (gnode.value("self_loop_enabled", false) || has_graph_self_edge) {
                agent_doc["self_loop"]["enabled"] = true;
                agent_doc["self_loop"]["max_iterations"] = std::clamp(gnode.value("self_loop_max", 3), 1, 20);
            }
            const bool is_orch = gnode.value("is_orchestrator", false) || agent_doc.value("role_type", "") == "orchestrator";
            std::string node_state_key = gnode.value("state_write_key", "");
            if (node_state_key.empty()) {
                node_state_key = agent_doc.value("output_contract", json::object()).value("state_write_key", "");
            }

            // Build connected worker roster if this node is an Orchestrator
            json worker_roster = json::array();
            if (is_orch) {
                for (const auto& e : edges) {
                    if (e.value("from_node", "") == act.node_id && e.value("to_node", "") != act.node_id) {
                        std::string wnid = e.value("to_node", "");
                        if (node_map.count(wnid)) {
                            const auto& wn = node_map[wnid];
                            std::string waid = wn.value("agent_id", "");
                            const json wag = agent_cache.count(waid) ? agent_cache[waid] : json::object();
                            worker_roster.push_back({
                                {"node_id", wnid},
                                {"label", wn.value("label", wnid)},
                                {"agent_title", wag.value("title", wn.value("label", wnid))},
                                {"input_name", wag.value("input_contract", json::object()).value("name", "input")},
                                {"description", wag.value("description", "")}
                            });
                        }
                    }
                }
            }

            ++step_num;
            node_statuses[act.node_id] = "running";
            update_run_doc(run_id, [&](json& rd) {
                rd["status"] = "running";
                rd["gpu_wait"] = false;
                rd["active_node_id"] = act.node_id;
                rd["node_statuses"] = node_statuses;
                rd["global_state"] = global_state;
                rd["status_note"] = "Step " + std::to_string(step_num) + "/" + std::to_string(max_steps) + ": " + gnode.value("label", act.node_id);
            });

            std::string node_output;
            int64_t step_t0 = now_epoch_ms();
            bool node_ok = true;
            const std::string app_sess_title = "🕸️ " + app_doc.value("title", "Agentic App Run");
            const std::string gnode_lbl = gnode.value("label", act.node_id);

            if (is_orch) {
                std::string orch_prompt = build_agent_user_prompt(
                    agent_doc, act.input_payload, global_state, 1, 1, "",
                    gnode.value("input_template", ""), worker_roster);
                const json sampling = agent_doc.value("sampling", json::object());
                const std::string orch_mode = agent_doc.value("operational_mode", "chat");
                const std::string orch_user_lbl = "✦ Orchestrator: " + gnode_lbl + (act.input_payload.empty() ? "" : ("\n" + act.input_payload.substr(0, 1200)));
                json msgs = json::array({
                    {{"role", "system"}, {"content", moecher::agentic::g_current_system_prompt}},
                    {{"role", "user"}, {"content", orch_prompt}}
                });
                int64_t last_orch_sess_ms = 0;
                auto orch_live_cb = [&](const json& rounds_ui, const std::string& live_content, const std::string& activity_summary,
                                        int cur_round, int max_rounds, int tool_calls_count, int64_t elapsed_ms) {
                    update_run_doc(run_id, [&](json& rd) {
                        rd["status_note"] = "Step " + std::to_string(step_num) + "/" + std::to_string(max_steps) + ": " + gnode_lbl + " · " + activity_summary;
                        rd["live_turn"] = {
                            {"active", true},
                            {"node_id", act.node_id},
                            {"node_label", gnode_lbl},
                            {"agent_title", agent_doc.value("title", "")},
                            {"iteration", 1},
                            {"max_iterations", 1},
                            {"userText", orch_user_lbl},
                            {"mode", orch_mode},
                            {"round", cur_round},
                            {"max_rounds", max_rounds},
                            {"tool_calls_count", tool_calls_count},
                            {"elapsed_ms", elapsed_ms},
                            {"content", live_content},
                            {"rounds", rounds_ui}
                        };
                    });
                    const int64_t now_ms = now_epoch_ms();
                    if (!session_id.empty() && (now_ms - last_orch_sess_ms) >= 1100) {
                        last_orch_sess_ms = now_ms;
                        json live_chat = sess_chat;
                        live_chat.push_back({{"role", "user"}, {"content", orch_prompt}});
                        if (!live_content.empty()) live_chat.push_back({{"role", "assistant"}, {"content", live_content}});
                        json live_turns = sess_turns;
                        live_turns.push_back({
                            {"userText", orch_user_lbl},
                            {"wasVoice", false},
                            {"assistant", {
                                {"mode", orch_mode},
                                {"finalContent", live_content},
                                {"content", live_content},
                                {"elapsedSec", elapsed_ms / 1000.0},
                                {"rounds", rounds_ui}
                            }}
                        });
                        persist_run_as_chat_session(session_id, app_sess_title, live_chat, live_turns, "in_progress", run_id);
                    }
                };
                auto ores = invoke_local_chat_completion(
                    run_id, msgs, agent_doc.value("tools", json::array()),
                    orch_mode,
                    sampling.value("temperature", 0.25f),
                    sampling.value("top_p", 0.95f),
                    sampling.value("repetition_penalty", 1.0f),
                    sampling.value("thinking_enabled", true),
                    sampling.value("reasoning_effort", "high"),
                    sampling.value("max_tool_rounds", 20),
                    3600,
                    orch_live_cb);
                int64_t orch_dur = now_epoch_ms() - step_t0;
                if (!ores.ok) {
                    node_ok = false;
                    node_output = "[Orchestrator Error: " + ores.error + "]";
                } else {
                    node_output = ores.content;
                    json orch_rounds = (!ores.rounds_ui.empty()) ? ores.rounds_ui : json::array({{
                        {"round", 1},
                        {"status", "done"},
                        {"title", gnode_lbl},
                        {"durationMs", orch_dur},
                        {"thinking", ores.reasoning.substr(0, 8000)},
                        {"note", ""},
                        {"tools", json::array()}
                    }});
                    sess_chat.push_back({{"role", "user"}, {"content", "[" + gnode_lbl + " Input]\n" + act.input_payload}});
                    sess_chat.push_back({{"role", "assistant"}, {"content", node_output}});
                    sess_turns.push_back({
                        {"userText", orch_user_lbl},
                        {"wasVoice", false},
                        {"assistant", {
                            {"mode", orch_mode},
                            {"finalContent", node_output},
                            {"content", node_output},
                            {"elapsedSec", orch_dur / 1000.0},
                            {"rounds", orch_rounds}
                        }}
                    });
                }
            } else {
                json agent_copy = agent_doc;
                if (!node_state_key.empty()) {
                    agent_copy["output_contract"]["state_write_key"] = node_state_key;
                }
                std::string formatted_in = act.input_payload;
                std::string in_tpl = gnode.value("input_template", "");
                if (!in_tpl.empty()) {
                    replace_all_inplace(in_tpl, "{{input}}", act.input_payload);
                    replace_all_inplace(in_tpl, "{{state}}", global_state.dump(2));
                    formatted_in = in_tpl;
                }
                node_ok = execute_single_agent_task(
                    run_id, session_id, agent_copy, formatted_in, global_state, node_output,
                    /*save_standalone_session=*/false,
                    &sess_chat, &sess_turns, app_sess_title,
                    act.node_id, gnode_lbl);
            }

            int64_t step_dur = now_epoch_ms() - step_t0;
            if (!node_ok) {
                const bool was_cancelled = !run_id.empty() && is_run_cancelled(run_id);
                node_statuses[act.node_id] = was_cancelled ? "cancelled" : "failed";
                out_final_text = node_output;
                update_run_doc(run_id, [&](json& rd) {
                    rd["status"] = was_cancelled ? "cancelled" : "failed";
                    rd["active_node_id"] = "";
                    rd["live_turn"] = {{"active", false}};
                    rd["node_statuses"] = node_statuses;
                    rd["error"] = node_output;
                });
                if (!session_id.empty()) {
                    persist_run_as_chat_session(session_id, app_sess_title, sess_chat, sess_turns, was_cancelled ? "interrupted" : "completed", "");
                }
                return false;
            }

            apply_inline_state_updates(node_output, global_state);
            if (!node_state_key.empty()) {
                global_state[node_state_key] = node_output;
            }
            node_statuses[act.node_id] = "done";
            out_final_text = node_output;

            json orch_action;
            bool had_orch_dispatch = false;
            bool orch_done = false;
            if (is_orch && parse_orchestrator_action(node_output, orch_action)) {
                if (orch_action.contains("set_state") && orch_action["set_state"].is_object()) {
                    for (auto it = orch_action["set_state"].begin(); it != orch_action["set_state"].end(); ++it) {
                        global_state[it.key()] = it.value();
                    }
                }
                if (orch_action.value("done", false)) {
                    orch_done = true;
                    std::string fo = orch_action.value("final_output", "");
                    if (!fo.empty()) out_final_text = fo;
                } else if (orch_action.contains("dispatch") && orch_action["dispatch"].is_array()) {
                    for (const auto& d : orch_action["dispatch"]) {
                        if (!d.is_object()) continue;
                        std::string tgt = d.value("target_node", "");
                        std::string din = d.value("input", act.input_payload);
                        if (node_map.count(tgt)) {
                            work_q.push_back({tgt, din, act.node_id});
                            had_orch_dispatch = true;
                        }
                    }
                }
            }

            if (is_orch) {
                update_run_doc(run_id, [&](json& rd) {
                    rd["global_state"] = global_state;
                    rd["node_statuses"] = node_statuses;
                    rd["final_output"] = out_final_text;
                    rd["live_turn"] = {{"active", false}};
                    rd["steps"].push_back({
                        {"step", static_cast<int>(rd["steps"].size()) + 1},
                        {"node_id", act.node_id},
                        {"node_label", gnode_lbl},
                        {"agent_id", aid},
                        {"agent_title", agent_doc.value("title", "")},
                        {"is_orchestrator", true},
                        {"user_label", "✦ Orchestrator: " + gnode_lbl},
                        {"mode", agent_doc.value("operational_mode", "chat")},
                        {"status", "done"},
                        {"duration_ms", step_dur},
                        {"input", act.input_payload.substr(0, 2000)},
                        {"output", out_final_text.substr(0, 16000)}
                    });
                });
            } else {
                update_run_doc(run_id, [&](json& rd) {
                    rd["node_statuses"] = node_statuses;
                    rd["global_state"] = global_state;
                });
            }

            if (orch_done) {
                work_q.clear();
                break;
            }

            if (!had_orch_dispatch) {
                bool followed_any_edge = false;
                for (const auto& e : edges) {
                    if (e.value("from_node", "") != act.node_id) continue;
                    std::string to_id = e.value("to_node", "");
                    if (to_id == act.node_id) continue; // Self-edges already handled inside execute_single_agent_task
                    if (evaluate_edge_condition(e.value("condition", "always"), node_output, global_state)) {
                        work_q.push_back({to_id, node_output, ""});
                        followed_any_edge = true;
                    }
                }
                // If a dispatched worker finished and had no explicit return edge, return its result back to caller Orchestrator
                if (!followed_any_edge && !act.caller_orchestrator_id.empty() && work_q.empty()) {
                    work_q.push_back({
                        act.caller_orchestrator_id,
                        "Worker node `" + act.node_id + "` (" + gnode.value("label", act.node_id) + ") completed with output:\n" + node_output,
                        ""
                    });
                }
            }
        }

        update_run_doc(run_id, [&](json& rd) {
            rd["status"] = "succeeded";
            rd["active_node_id"] = "";
            rd["live_turn"] = {{"active", false}};
            rd["node_statuses"] = node_statuses;
            rd["global_state"] = global_state;
            rd["final_output"] = out_final_text;
            rd["status_note"] = "Completed in " + std::to_string(step_num) + " graph step(s).";
        });

        if (!session_id.empty()) {
            persist_run_as_chat_session(
                session_id,
                "🕸️ " + app_doc.value("title", "Agentic App Run"),
                sess_chat,
                sess_turns,
                "completed",
                "");
        }
        moecher::p5::notify_mobile_gateway_event(
            "run_complete",
            "App Finished: " + app_doc.value("title", "Multi-Agent App"),
            out_final_text.substr(0, 500));
        return true;
    }

    void process_queued_task(const QueuedPlatformTask& task) {
        if (!task.run_id.empty() && is_run_cancelled(task.run_id)) {
            return;
        }
        active_bg_runs_.fetch_add(1);
        {
            std::lock_guard<std::mutex> qlock(queue_mutex_);
            active_task_run_id_ = task.run_id;
            active_task_schedule_id_ = (task.kind == "schedule") ? task.target_id : "";
        }
        struct ActiveTaskScope {
            PlatformManager& mgr;
            std::string run_id;
            ~ActiveTaskScope() {
                {
                    std::lock_guard<std::mutex> qlock(mgr.queue_mutex_);
                    if (mgr.active_task_run_id_ == run_id) {
                        mgr.active_task_run_id_.clear();
                        mgr.active_task_schedule_id_.clear();
                    }
                }
                mgr.active_bg_runs_.fetch_sub(1);
            }
        } active_scope{*this, task.run_id};

        int64_t t_start = now_epoch_ms();
        std::string final_out;
        bool ok = false;

        if (task.kind == "agent") {
            json agent_doc;
            {
                std::lock_guard<std::mutex> dlock(data_mutex_);
                read_json_file(ensure_dir("agents") / (task.target_id + ".json"), agent_doc);
            }
            if (agent_doc.is_object() && !agent_doc.empty()) {
                json gstate = task.initial_state.is_object() ? task.initial_state : json::object();
                ok = execute_single_agent_task(task.run_id, task.session_id, agent_doc, task.input_text, gstate, final_out, true);
                if (ok) {
                    update_run_doc(task.run_id, [&](json& rd) {
                        rd["status"] = "succeeded";
                        rd["status_note"] = "Completed.";
                        rd["duration_ms"] = now_epoch_ms() - t_start;
                    });
                }
            } else {
                update_run_doc(task.run_id, [&](json& rd) {
                    rd["status"] = "failed";
                    rd["error"] = "Agent not found: " + task.target_id;
                });
            }
        } else if (task.kind == "app") {
            json app_doc;
            {
                std::lock_guard<std::mutex> dlock(data_mutex_);
                read_json_file(ensure_dir("agent_apps") / (task.target_id + ".json"), app_doc);
            }
            if (app_doc.is_object() && !app_doc.empty()) {
                ok = execute_multi_agent_app_task(task.run_id, task.session_id, app_doc, task.input_text, task.initial_state, final_out);
                update_run_doc(task.run_id, [&](json& rd) {
                    rd["duration_ms"] = now_epoch_ms() - t_start;
                });
            } else {
                update_run_doc(task.run_id, [&](json& rd) {
                    rd["status"] = "failed";
                    rd["error"] = "Agentic Application not found: " + task.target_id;
                });
            }
        } else if (task.kind == "schedule") {
            json sch_item;
            {
                std::lock_guard<std::mutex> dlock(data_mutex_);
                json arr = load_schedules_unlocked();
                for (auto& s : arr) {
                    if (s.value("id", "") == task.target_id) {
                        s["last_status"] = "running";
                        s["last_run_at"] = t_start;
                        sch_item = s;
                        break;
                    }
                }
                save_schedules_unlocked(arr);
            }

            if (sch_item.is_object() && !sch_item.empty()) {
                std::string ttype = sch_item.value("target_type", "prompt");
                std::string tid = sch_item.value("target_id", "");
                std::string prompt = sch_item.value("prompt", "");
                json init_st = sch_item.value("initial_state", json::object());

                if (ttype == "agent" && is_safe_entity_id(tid)) {
                    json ag;
                    {
                        std::lock_guard<std::mutex> dlock(data_mutex_);
                        read_json_file(ensure_dir("agents") / (tid + ".json"), ag);
                    }
                    if (ag.is_object() && !ag.empty()) {
                        ok = execute_single_agent_task(task.run_id, task.session_id, ag, prompt, init_st, final_out, true);
                    } else {
                        final_out = "[Scheduled Agent not found: " + tid + "]";
                    }
                } else if (ttype == "app" && is_safe_entity_id(tid)) {
                    json ap;
                    {
                        std::lock_guard<std::mutex> dlock(data_mutex_);
                        read_json_file(ensure_dir("agent_apps") / (tid + ".json"), ap);
                    }
                    if (ap.is_object() && !ap.empty()) {
                        ok = execute_multi_agent_app_task(task.run_id, task.session_id, ap, prompt, init_st, final_out);
                    } else {
                        final_out = "[Scheduled Application not found: " + tid + "]";
                    }
                } else {
                    // Standalone scheduled Prompt / Agentic Loop
                    json temp_agent = normalize_agent_doc({
                        {"id", "sch_prompt_runner"},
                        {"title", sch_item.value("title", "Scheduled Task")},
                        {"operational_mode", sch_item.value("operational_mode", "agentic")},
                        {"master_prompt", "{{input}}"},
                        {"sampling", {{"max_tool_rounds", sch_item.value("max_rounds", 30)}}}
                    });
                    ok = execute_single_agent_task(task.run_id, task.session_id, temp_agent, prompt, init_st, final_out, true);
                }

                int64_t dur = now_epoch_ms() - t_start;
                const bool was_cancelled = !task.run_id.empty() && is_run_cancelled(task.run_id);
                const std::string final_status = ok ? "succeeded" : (was_cancelled ? "cancelled" : "failed");
                update_run_doc(task.run_id, [&](json& rd) {
                    rd["status"] = final_status;
                    rd["duration_ms"] = dur;
                    rd["final_output"] = final_out;
                });

                std::lock_guard<std::mutex> dlock(data_mutex_);
                json arr = load_schedules_unlocked();
                int64_t fin_ms = now_epoch_ms();
                for (auto& s : arr) {
                    if (s.value("id", "") == task.target_id) {
                        int rc = s.value("run_count", 0) + 1;
                        s["run_count"] = rc;
                        s["last_run_at"] = fin_ms;
                        s["last_duration_ms"] = dur;
                        s["last_status"] = final_status;
                        s["last_run_id"] = task.run_id;
                        s["last_session_id"] = task.session_id;
                        s["last_output_preview"] = final_out.substr(0, 360);
                        if (!s.value("enabled", true) || s.value("schedule_kind", "") == "once") {
                            if (s.value("schedule_kind", "") == "once") s["enabled"] = false;
                            s["next_run_at"] = 0;
                        } else {
                            s["next_run_at"] = compute_schedule_next_run(s, fin_ms);
                        }
                        break;
                    }
                }
                save_schedules_unlocked(arr);
            }
        }
    }

    void check_due_schedules() {
        if (!g_server_ready) return;
        int64_t now = now_epoch_ms();
        std::vector<QueuedPlatformTask> due_tasks;
        {
            std::lock_guard<std::mutex> dlock(data_mutex_);
            json arr = load_schedules_unlocked();
            bool mutated = false;
            for (auto& s : arr) {
                if (!s.is_object() || !s.value("enabled", true)) continue;
                int64_t next_ms = s.value("next_run_at", static_cast<int64_t>(0));
                if (next_ms <= 0) {
                    next_ms = compute_schedule_next_run(s, now);
                    s["next_run_at"] = next_ms;
                    mutated = true;
                }
                if (next_ms > 0 && now >= next_ms) {
                    // Advance next_run_at immediately so it isn't double-enqueued
                    std::string sid = s.value("id", "");
                    std::string run_id = make_entity_id("run");
                    std::string sess_id = make_entity_id("sess");
                    s["last_status"] = "queued";
                    if (s.value("schedule_kind", "") == "once") {
                        s["next_run_at"] = 0;
                    } else {
                        s["next_run_at"] = compute_schedule_next_run(s, now);
                    }
                    mutated = true;

                    json rdoc = {
                        {"id", run_id},
                        {"kind", "schedule"},
                        {"schedule_id", sid},
                        {"title", "⏰ " + s.value("title", "Scheduled Job")},
                        {"session_id", sess_id},
                        {"status", "queued"},
                        {"created_at", now},
                        {"updated_at", now},
                        {"steps", json::array()},
                        {"global_state", json::object()}
                    };
                    write_json_atomic(ensure_dir("agent_runs") / (run_id + ".json"), rdoc);

                    QueuedPlatformTask qt;
                    qt.kind = "schedule";
                    qt.target_id = sid;
                    qt.run_id = run_id;
                    qt.session_id = sess_id;
                    due_tasks.push_back(std::move(qt));
                }
            }
            if (mutated) save_schedules_unlocked(arr);
        }
        for (auto& dt : due_tasks) {
            LOG_INFO("[Scheduler] Triggering due schedule '%s' (run_id=%s)", dt.target_id.c_str(), dt.run_id.c_str());
            enqueue_task(std::move(dt));
        }
    }

    void worker_loop() {
        while (running_.load()) {
            check_due_schedules();

            QueuedPlatformTask task;
            bool has_task = false;
            {
                std::unique_lock<std::mutex> qlock(queue_mutex_);
                queue_cv_.wait_for(qlock, std::chrono::milliseconds(1000), [this]() {
                    return !running_.load() || !queue_.empty();
                });
                if (!running_.load()) break;
                if (!queue_.empty()) {
                    task = std::move(queue_.front());
                    queue_.pop_front();
                    has_task = true;
                }
            }
            if (has_task) {
                process_queued_task(task);
            }
        }
    }
};

PlatformManager& platform_mgr() {
    static PlatformManager s_mgr;
    return s_mgr;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Multi-Turn Saved Chat → Distilled Agent Blueprint Compaction (`4.3`)
// ════════════════════════════════════════════════════════════════════════════════

json distill_chat_trajectory_to_agent(
    int /*server_port*/,
    const std::string& session_title,
    const std::string& source_session_id,
    const json& chat_history)
{
    std::vector<std::string> user_prompts;
    std::set<std::string> used_tools;
    std::set<std::string> touched_files;
    std::string last_substantive_assistant;

    auto extract_text = [](const json& m) -> std::string {
        if (!m.contains("content")) return "";
        const auto& c = m["content"];
        if (c.is_string()) return c.get<std::string>();
        if (c.is_array()) {
            std::string acc;
            for (const auto& p : c) {
                if (p.is_object() && p.value("type", "") == "text") {
                    acc += p.value("text", "") + "\n";
                }
            }
            return acc;
        }
        return "";
    };

    if (chat_history.is_array()) {
        for (const auto& m : chat_history) {
            if (!m.is_object()) continue;
            std::string role = m.value("role", "");
            if (role == "user") {
                std::string txt = trim_str(extract_text(m));
                if (txt.empty()) continue;
                // Skip internal synthetic gate/reminder messages
                if (txt.rfind("[Workspace & Tool Activity", 0) == 0 ||
                    txt.rfind("[Mandatory Pre-Report", 0) == 0 ||
                    txt.rfind("[Citation & Snippet", 0) == 0 ||
                    txt.rfind("[System Tool Reminder", 0) == 0 ||
                    txt.rfind("Continue writing your response", 0) == 0) {
                    continue;
                }
                user_prompts.push_back(txt.substr(0, 1800));
            } else if (role == "assistant") {
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        std::string fn = tc.value("function", json::object()).value("name", tc.value("name", ""));
                        if (!fn.empty() && fn != "minnie_express") {
                            used_tools.insert(fn);
                        }
                        std::string raw_a = tc.value("function", json::object()).value("arguments", "");
                        try {
                            json pa = json::parse(raw_a);
                            if (pa.is_object() && pa.contains("path") && pa["path"].is_string()) {
                                std::string fp = trim_str(pa["path"].get<std::string>());
                                if (!fp.empty() && fp != "." && fp[0] != '_') touched_files.insert(fp);
                            }
                        } catch (...) {}
                    }
                } else {
                    std::string atxt = trim_str(extract_text(m));
                    if (atxt.size() >= 80) {
                        last_substantive_assistant = atxt.substr(0, 1600);
                    }
                }
            }
        }
    }

    const bool had_tools = !used_tools.empty();
    json tools_arr = json::array();
    if (had_tools) {
        for (const auto& t : used_tools) {
            if (t != "execute_command") tools_arr.push_back(t);
        }
        if (tools_arr.empty()) {
            tools_arr = json::array({"read_file", "list_directory", "search_files", "write_file", "edit_file"});
        }
    }

    // Build compact trajectory digest for LLM distillation
    std::ostringstream traj;
    traj << "Session Title: " << session_title << "\n";
    if (!touched_files.empty()) {
        traj << "Primary Artifacts Created/Refined: ";
        bool first = true;
        for (const auto& f : touched_files) {
            if (!first) traj << ", ";
            traj << f;
            first = false;
        }
        traj << "\n";
    }
    traj << "\nChronological User Prompts & Refinements (" << user_prompts.size() << " turn(s)):\n";
    for (size_t i = 0; i < user_prompts.size() && i < 16; ++i) {
        traj << "--- Turn " << (i + 1) << (i == 0 ? " (Initial Goal)" : " (User Refinement / Bug Fix)") << " ---\n"
             << user_prompts[i] << "\n";
    }
    if (!last_substantive_assistant.empty()) {
        traj << "\n--- Final Verified Assistant Outcome Summary ---\n" << last_substantive_assistant << "\n";
    }

    // Deterministic clean baseline blueprint (instant fallback & schema anchor)
    std::string clean_title = trim_str(session_title);
    if (clean_title.empty() || clean_title == "Chat Session") clean_title = "Distilled Workspace Agent";
    if (clean_title.size() > 56) clean_title = trim_str(clean_title.substr(0, 56));

    std::ostringstream fallback_master;
    fallback_master << "You are a specialized autonomous Agent distilled from a verified multi-turn workflow.\n\n";
    fallback_master << "## Core Objective:\n";
    fallback_master << (!user_prompts.empty() ? user_prompts[0] : "Execute the user's request thoroughly.") << "\n\n";
    fallback_master << "## Customization / Runtime Input:\n{{input}}\n\n";
    if (user_prompts.size() > 1) {
        fallback_master << "## Mandatory Refinements, Fixes & Quality Constraints (Distilled from Prior Iterations):\n";
        int rnum = 0;
        for (size_t i = 1; i < user_prompts.size() && i < 14; ++i) {
            if (user_prompts[i].size() < 10 || to_lower_str(user_prompts[i]) == "continue please" || to_lower_str(user_prompts[i]) == "continue") {
                continue;
            }
            ++rnum;
            fallback_master << rnum << ". Incorporate directly on the first pass: " << user_prompts[i] << "\n";
        }
        fallback_master << "\n";
    }
    if (had_tools) {
        fallback_master << "## Execution Protocol:\n"
                        << "- Build and verify all deliverables directly in the workspace using native file/preview tools (`write_file`, `edit_file`, `read_file`, `inspect_live_preview`).\n"
                        << "- Satisfy every refinement constraint above upfront so zero multi-turn bug-fix rounds are needed.";
    }

    json draft = normalize_agent_doc({
        {"title", clean_title},
        {"description", "Reusable Agent distilled from " + std::to_string(std::max<size_t>(1, user_prompts.size())) + "-turn session refinements."},
        {"tags", json::array({had_tools ? "agentic" : "chat", "distilled"})},
        {"role_type", "worker"},
        {"operational_mode", had_tools ? "agentic" : "chat"},
        {"master_prompt", fallback_master.str()},
        {"input_contract", {
            {"name", "adaptation_instructions"},
            {"type", "text"},
            {"description", "Optional customization, theme override, or target filename"},
            {"default_value", !touched_files.empty() ? ("Save output to " + *touched_files.begin() + " with full feature parity.") : ""}
        }},
        {"output_contract", {
            {"name", "result"},
            {"type", "text"},
            {"description", "Completed artifact summary"},
            {"state_write_key", "agent_output"}
        }},
        {"tools", tools_arr},
        {"source_session_id", source_session_id}
    });

    // If the GPU engine is currently completely idle, ask the LLM to synthesize an even sharper, unified Master Prompt JSON
    if (g_active_interactive_streams.load(std::memory_order_relaxed) == 0 &&
        !g_engine_any_busy.load(std::memory_order_acquire) &&
        !user_prompts.empty()) {
        std::string distill_sys =
            "You convert a multi-turn human-AI chat trajectory into a single reusable, self-contained Agent specification JSON. "
            "Fold the initial goal AND every subsequent user correction, bug fix, visual/physics/logic refinement, and architectural constraint "
            "into ONE cohesive, crystal-clear `master_prompt` (including `{{input}}` where future users can pass custom variations), "
            "discarding conversational filler, raw error traces, and dead-end detours. "
            "Output ONLY valid JSON with keys: `title` (<=55 chars), `description` (1-2 sentences), `tags` (array of 2-5 lowercase strings), "
            "`master_prompt` (comprehensive markdown instructions), `input_description`, and `default_input`.";

        json msgs = json::array({
            {{"role", "system"}, {"content", distill_sys}},
            {{"role", "user"}, {"content", "Distill this session trajectory into a reusable Agent JSON:\n\n" + traj.str()}}
        });

        auto llm_res = platform_mgr().invoke_local_chat_completion(
            "", msgs, json::array(), "chat", 0.20f, 0.95f, 1.0f, false, "none", 1, 90);

        if (llm_res.ok && !llm_res.content.empty()) {
            std::string raw = trim_str(llm_res.content);
            size_t b0 = raw.find('{');
            size_t b1 = raw.rfind('}');
            if (b0 != std::string::npos && b1 != std::string::npos && b1 > b0) {
                try {
                    json parsed = json::parse(raw.substr(b0, b1 - b0 + 1));
                    if (parsed.is_object()) {
                        if (parsed.contains("title") && parsed["title"].is_string() && !trim_str(parsed["title"].get<std::string>()).empty()) {
                            draft["title"] = trim_str(parsed["title"].get<std::string>());
                        }
                        if (parsed.contains("description") && parsed["description"].is_string()) {
                            draft["description"] = trim_str(parsed["description"].get<std::string>());
                        }
                        if (parsed.contains("tags") && parsed["tags"].is_array() && !parsed["tags"].empty()) {
                            draft["tags"] = parsed["tags"];
                        }
                        if (parsed.contains("master_prompt") && parsed["master_prompt"].is_string() &&
                            parsed["master_prompt"].get<std::string>().size() >= 80) {
                            std::string mp = trim_str(parsed["master_prompt"].get<std::string>());
                            if (mp.find("{{input}}") == std::string::npos) {
                                mp += "\n\n## Runtime Customization / Input:\n{{input}}";
                            }
                            draft["master_prompt"] = mp;
                        }
                        if (parsed.contains("input_description") && parsed["input_description"].is_string()) {
                            draft["input_contract"]["description"] = parsed["input_description"];
                        }
                        if (parsed.contains("default_input") && parsed["default_input"].is_string()) {
                            draft["input_contract"]["default_value"] = parsed["default_input"];
                        }
                        draft["distilled_by"] = "llm";
                    }
                } catch (...) {
                    draft["distilled_by"] = "deterministic_fallback";
                }
            }
        } else {
            draft["distilled_by"] = "deterministic_fallback";
        }
    } else {
        draft["distilled_by"] = "deterministic_fast";
    }

    auto scrubbed = scrub_sensitive_json(draft);
    scrubbed.scrubbed["source_session_id"] = source_session_id;
    return scrubbed.scrubbed;
}

// ════════════════════════════════════════════════════════════════════════════════
//  4.5: PKCE S256 Crypto, DPAPI Token Vault & Outbound OAuth Approval Queue
// ════════════════════════════════════════════════════════════════════════════════

// Self-contained RFC 6234 SHA-256 for OAuth2 PKCE S256 code_challenge
std::array<uint8_t, 32> sha256_bytes(const std::string& input) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::vector<uint8_t> msg(input.begin(), input.end());
    uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu));
    }
    for (size_t chunk = 0; chunk < msg.size(); chunk += 64u) {
        uint32_t w[64] = {};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[chunk + i * 4]) << 24) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
    return out;
}

std::string b64_encode(const uint8_t* data, size_t len) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) n |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) n |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(n >> 18) & 0x3fu]);
        out.push_back(kTbl[(n >> 12) & 0x3fu]);
        out.push_back((i + 1 < len) ? kTbl[(n >> 6) & 0x3fu] : '=');
        out.push_back((i + 2 < len) ? kTbl[n & 0x3fu] : '=');
    }
    return out;
}

std::vector<uint8_t> b64_decode(const std::string& in) {
    std::vector<int> T(256, -1);
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(kTbl[i])] = i;
    std::vector<uint8_t> out;
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xff));
            valb -= 8;
        }
    }
    return out;
}

std::string b64url_encode_nopad(const uint8_t* data, size_t len) {
    std::string s = b64_encode(data, len);
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '+') out.push_back('-');
        else if (c == '/') out.push_back('_');
        else if (c != '=') out.push_back(c);
    }
    return out;
}

std::string generate_crypto_token_url(size_t num_bytes = 32) {
    std::random_device rd;
    std::vector<uint8_t> buf(num_bytes);
    for (size_t i = 0; i < num_bytes; ++i) {
        buf[i] = static_cast<uint8_t>(rd() & 0xffu);
    }
    return b64url_encode_nopad(buf.data(), buf.size());
}

std::string url_encode_form(const std::string& value) {
    std::ostringstream escaped;
    escaped.fill('0');
    escaped << std::hex << std::uppercase;
    for (unsigned char c : value) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            escaped << static_cast<char>(c);
        } else {
            escaped << '%' << std::setw(2) << static_cast<int>(c);
        }
    }
    return escaped.str();
}

// Local OS-encrypted secret storage (Windows DPAPI CryptProtectData)
std::string encrypt_vault_secret(const std::string& plain) {
    if (plain.empty()) return "";
#if defined(_WIN32) || defined(_WIN64)
    DATA_BLOB in_blob{};
    in_blob.pbData = reinterpret_cast<BYTE*>(const_cast<char*>(plain.data()));
    in_blob.cbData = static_cast<DWORD>(plain.size());
    DATA_BLOB out_blob{};
    if (CryptProtectData(&in_blob, L"MoecherOAuthVault", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
        std::string enc = "dpapi:" + b64_encode(out_blob.pbData, out_blob.cbData);
        LocalFree(out_blob.pbData);
        return enc;
    }
#endif
    return "b64:" + b64_encode(reinterpret_cast<const uint8_t*>(plain.data()), plain.size());
}

std::string decrypt_vault_secret(const std::string& stored) {
    if (stored.empty()) return "";
#if defined(_WIN32) || defined(_WIN64)
    if (stored.rfind("dpapi:", 0) == 0) {
        std::vector<uint8_t> raw = b64_decode(stored.substr(6));
        if (raw.empty()) return "";
        DATA_BLOB in_blob{};
        in_blob.pbData = raw.data();
        in_blob.cbData = static_cast<DWORD>(raw.size());
        DATA_BLOB out_blob{};
        if (CryptUnprotectData(&in_blob, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
            std::string plain(reinterpret_cast<const char*>(out_blob.pbData), out_blob.cbData);
            SecureZeroMemory(out_blob.pbData, out_blob.cbData);
            LocalFree(out_blob.pbData);
            return plain;
        }
        return "";
    }
#endif
    if (stored.rfind("b64:", 0) == 0) {
        std::vector<uint8_t> raw = b64_decode(stored.substr(4));
        return std::string(reinterpret_cast<const char*>(raw.data()), raw.size());
    }
    return "";
}

struct OAuthHttpResponse {
    int status = 0;
    std::string body;
    std::string error;
};

OAuthHttpResponse oauth_http_request(
    const std::string& method,
    const std::string& url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& body = "",
    bool check_ssrf = false,
    int timeout_ms = 25000)
{
    OAuthHttpResponse out;
    if (check_ssrf && !g_allow_loopback_oauth_for_tests) {
        std::string ssrf_err;
        if (!moecher::tooling::validate_outbound_url_not_private(url, &ssrf_err)) {
            out.error = "Blocked private/unsafe URL: " + ssrf_err;
            return out;
        }
    }
#if defined(_WIN32) || defined(_WIN64)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url.c_str(), -1, nullptr, 0);
    if (wlen <= 0) { out.error = "Invalid URL encoding"; return out; }
    std::vector<wchar_t> wurl(static_cast<size_t>(wlen));
    MultiByteToWideChar(CP_UTF8, 0, url.c_str(), -1, wurl.data(), wlen);

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.data(), static_cast<DWORD>(wurl.size() - 1), 0, &uc)) {
        out.error = "Invalid URL: " + url;
        return out;
    }
    std::wstring w_host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring w_path(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) w_path += std::wstring(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (w_path.empty()) w_path = L"/";
    const bool is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);

    HINTERNET h_sess = WinHttpOpen(L"MinnieTheMoEcher/2.10 (Local Agentic Runtime)",
                                   WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                   WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!h_sess) { out.error = "WinHttpOpen failed"; return out; }
    WinHttpSetTimeouts(h_sess, 10000, 10000, 20000, timeout_ms);

    HINTERNET h_conn = WinHttpConnect(h_sess, w_host.c_str(), uc.nPort, 0);
    if (!h_conn) {
        WinHttpCloseHandle(h_sess);
        out.error = "Failed to connect to host";
        return out;
    }
    int mwlen = MultiByteToWideChar(CP_UTF8, 0, method.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wmethod(static_cast<size_t>(std::max(1, mwlen)));
    MultiByteToWideChar(CP_UTF8, 0, method.c_str(), -1, wmethod.data(), mwlen);

    HINTERNET h_req = WinHttpOpenRequest(h_conn, wmethod.data(), w_path.c_str(),
                                         nullptr, WINHTTP_NO_REFERER,
                                         WINHTTP_DEFAULT_ACCEPT_TYPES,
                                         is_https ? WINHTTP_FLAG_SECURE : 0);
    if (!h_req) {
        WinHttpCloseHandle(h_conn);
        WinHttpCloseHandle(h_sess);
        out.error = "WinHttpOpenRequest failed";
        return out;
    }
    for (const auto& kv : headers) {
        std::string h_line = kv.first + ": " + kv.second + "\r\n";
        int hwlen = MultiByteToWideChar(CP_UTF8, 0, h_line.c_str(), -1, nullptr, 0);
        if (hwlen > 0) {
            std::vector<wchar_t> whdr(static_cast<size_t>(hwlen));
            MultiByteToWideChar(CP_UTF8, 0, h_line.c_str(), -1, whdr.data(), hwlen);
            WinHttpAddRequestHeaders(h_req, whdr.data(), static_cast<DWORD>(-1L), WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
        }
    }
    BOOL ok = WinHttpSendRequest(
        h_req, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
        body.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(body.data()),
        static_cast<DWORD>(body.size()), static_cast<DWORD>(body.size()), 0);
    if (ok) ok = WinHttpReceiveResponse(h_req, nullptr);
    if (!ok) {
        out.error = "HTTP transport error (" + std::to_string(GetLastError()) + ")";
        WinHttpCloseHandle(h_req);
        WinHttpCloseHandle(h_conn);
        WinHttpCloseHandle(h_sess);
        return out;
    }
    DWORD sc = 0, sc_sz = sizeof(sc);
    WinHttpQueryHeaders(h_req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &sc, &sc_sz, WINHTTP_NO_HEADER_INDEX);
    out.status = static_cast<int>(sc);

    DWORD avail = 0;
    while (WinHttpQueryDataAvailable(h_req, &avail) && avail > 0) {
        std::vector<char> buf(avail);
        DWORD rd = 0;
        if (WinHttpReadData(h_req, buf.data(), avail, &rd) && rd > 0) {
            out.body.append(buf.data(), rd);
            if (out.body.size() > 2000000) break;
        } else {
            break;
        }
    }
    WinHttpCloseHandle(h_req);
    WinHttpCloseHandle(h_conn);
    WinHttpCloseHandle(h_sess);
    return out;
#else
    auto doc = moecher::tooling::fetch_url_full(url, timeout_ms, 200000, "raw", "", 0, method, body, "application/json");
    out.body = !doc.raw_html.empty() ? doc.raw_html : doc.clean_text;
    out.status = (!out.body.empty() && out.body.rfind("Error:", 0) != 0 && out.body.rfind("[Error", 0) != 0) ? 200 : 500;
    return out;
#endif
}

struct OAuthProviderPreset {
    std::string id;
    std::string label;
    std::string authorize_url;
    std::string token_url;
    std::string default_scopes;
    std::string docs_url;
    bool basic_auth_token_exchange = false;
    bool supports_webhook = false;
};

std::vector<OAuthProviderPreset> get_oauth_provider_presets() {
    return {
        {"reddit", "Reddit", "https://www.reddit.com/api/v1/authorize", "https://www.reddit.com/api/v1/access_token",
         "identity submit", "https://www.reddit.com/prefs/apps", true, false},
        {"github", "GitHub", "https://github.com/login/oauth/authorize", "https://github.com/login/oauth/access_token",
         "public_repo read:user", "https://github.com/settings/developers", false, false},
        {"x", "X (Twitter)", "https://twitter.com/i/oauth2/authorize", "https://api.x.com/2/oauth2/token",
         "tweet.read tweet.write users.read offline.access", "https://developer.x.com/en/portal/dashboard", true, false},
        {"linkedin", "LinkedIn", "https://www.linkedin.com/oauth/v2/authorization", "https://www.linkedin.com/oauth/v2/accessToken",
         "openid profile w_member_social", "https://www.linkedin.com/developers/apps", false, false},
        {"discord", "Discord", "https://discord.com/oauth2/authorize", "https://discord.com/api/oauth2/token",
         "identify webhook.incoming", "https://discord.com/developers/applications", false, true},
        {"slack", "Slack", "https://slack.com/oauth/v2/authorize", "https://slack.com/api/oauth.v2.access",
         "chat:write", "https://api.slack.com/apps", false, true},
        {"custom_oauth2", "Custom OAuth2", "", "", "", "", false, false}
    };
}

bool find_oauth_preset(const std::string& provider_id, OAuthProviderPreset& out_p) {
    for (const auto& p : get_oauth_provider_presets()) {
        if (p.id == provider_id) {
            out_p = p;
            return true;
        }
    }
    return false;
}

struct PendingPkceFlow {
    std::string provider;
    std::string code_verifier;
    std::string redirect_uri;
    int64_t expires_at_ms = 0;
};

std::mutex g_oauth_mutex;
std::unordered_map<std::string, PendingPkceFlow> g_pending_pkce_flows;

json load_oauth_vault_unlocked() {
    std::filesystem::path vp = ensure_dir("oauth_vault") / "vault.json";
    json doc;
    if (read_json_file(vp, doc) && doc.is_object()) return doc;
    return json::object();
}

void save_oauth_vault_unlocked(const json& doc) {
    std::filesystem::path vp = ensure_dir("oauth_vault") / "vault.json";
    write_json_atomic(vp, doc);
}

// Parse Reddit thread/comment fullname (`t3_<id>` or `t1_<id>`) & subreddit from URL
void parse_reddit_target(const std::string& url, std::string& io_thing_id, std::string& io_subreddit) {
    std::regex sub_re(R"(/r/([A-Za-z0-9_]{2,40}))");
    std::smatch sm;
    if (io_subreddit.empty() && std::regex_search(url, sm, sub_re)) {
        io_subreddit = sm[1].str();
    }
    if (!io_thing_id.empty() && (io_thing_id.rfind("t3_", 0) == 0 || io_thing_id.rfind("t1_", 0) == 0)) {
        return;
    }
    // Check comment permalink first: /comments/<post_id>/<slug>/<comment_id>
    std::regex cmt_re(R"(/comments/([A-Za-z0-9]+)/[^/?#]+/([A-Za-z0-9]+))");
    if (std::regex_search(url, sm, cmt_re) && sm.size() >= 3 && !sm[2].str().empty()) {
        io_thing_id = "t1_" + sm[2].str();
        return;
    }
    std::regex post_re(R"(/comments/([A-Za-z0-9]+))");
    if (std::regex_search(url, sm, post_re) && sm.size() >= 2) {
        io_thing_id = "t3_" + sm[1].str();
    }
}

void parse_github_target(const std::string& url, std::string& out_repo, int& out_issue_num) {
    out_issue_num = 0;
    std::regex gh_re(R"(github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/(?:issues|pull)/([0-9]+))?)");
    std::smatch sm;
    if (std::regex_search(url, sm, gh_re)) {
        out_repo = sm[1].str();
        if (out_repo.size() > 4 && out_repo.substr(out_repo.size() - 4) == ".git") {
            out_repo.resize(out_repo.size() - 4);
        }
        if (sm.size() >= 3 && sm[2].matched) {
            try { out_issue_num = std::stoi(sm[2].str()); } catch (...) {}
        }
    }
}

int count_pending_oauth_queue_unlocked() {
    std::error_code ec;
    int cnt = 0;
    for (const auto& entry : std::filesystem::directory_iterator(ensure_dir("oauth_queue"), ec)) {
        if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
        json qdoc;
        if (read_json_file(entry.path(), qdoc) && qdoc.is_object() && qdoc.value("status", "") == "pending") {
            cnt++;
        }
    }
    return cnt;
}

// Refresh expired OAuth2 access token if a refresh_token is available
bool ensure_fresh_oauth_token_unlocked(const std::string& provider, json& vault, std::string& out_access_token, std::string& out_err) {
    if (!vault.contains(provider) || !vault[provider].is_object()) {
        out_err = "Provider '" + provider + "' is not configured or authenticated yet.";
        return false;
    }
    json& pentry = vault[provider];
    std::string access_tok = decrypt_vault_secret(pentry.value("access_token_enc", ""));
    std::string refresh_tok = decrypt_vault_secret(pentry.value("refresh_token_enc", ""));
    int64_t expires_at = pentry.value("expires_at", static_cast<int64_t>(0));
    const int64_t now_ms = now_epoch_ms();

    if (!access_tok.empty() && (expires_at <= 0 || now_ms + 45000 < expires_at)) {
        out_access_token = access_tok;
        return true;
    }
    if (refresh_tok.empty()) {
        if (!access_tok.empty() && expires_at > 0) {
            out_err = "OAuth session for '" + provider + "' expired. Please re-authenticate.";
        } else {
            out_err = "Not signed in to '" + provider + "' yet.";
        }
        return false;
    }

    OAuthProviderPreset preset;
    find_oauth_preset(provider, preset);
    std::string token_url = pentry.value("token_url", preset.token_url);
    std::string client_id = pentry.value("client_id", "");
    std::string client_secret = decrypt_vault_secret(pentry.value("client_secret_enc", ""));
    if (token_url.empty() || client_id.empty()) {
        out_err = "Missing token_url or client_id to refresh OAuth token.";
        return false;
    }

    std::ostringstream form;
    form << "grant_type=refresh_token&refresh_token=" << url_encode_form(refresh_tok);
    std::vector<std::pair<std::string, std::string>> hdrs = {
        {"Content-Type", "application/x-www-form-urlencoded"},
        {"Accept", "application/json"},
        {"User-Agent", "MinnieTheMoEcher/2.10"}
    };
    if (preset.basic_auth_token_exchange) {
        std::string creds = client_id + ":" + client_secret;
        hdrs.emplace_back("Authorization", "Basic " + b64_encode(reinterpret_cast<const uint8_t*>(creds.data()), creds.size()));
    } else {
        form << "&client_id=" << url_encode_form(client_id);
        if (!client_secret.empty()) form << "&client_secret=" << url_encode_form(client_secret);
    }

    auto resp = oauth_http_request("POST", token_url, hdrs, form.str(), provider == "custom_oauth2");
    if (resp.status != 200 || resp.body.empty()) {
        out_err = "Token refresh failed (HTTP " + std::to_string(resp.status) + "): " + resp.body.substr(0, 180);
        return false;
    }
    try {
        json tj = json::parse(resp.body);
        std::string new_acc = tj.value("access_token", "");
        if (new_acc.empty()) {
            out_err = "Refresh response missing access_token.";
            return false;
        }
        pentry["access_token_enc"] = encrypt_vault_secret(new_acc);
        if (tj.contains("refresh_token") && tj["refresh_token"].is_string() && !tj["refresh_token"].get<std::string>().empty()) {
            pentry["refresh_token_enc"] = encrypt_vault_secret(tj["refresh_token"].get<std::string>());
        }
        int64_t exp_in = tj.value("expires_in", static_cast<int64_t>(3600));
        pentry["expires_at"] = now_ms + exp_in * 1000;
        pentry["updated_at"] = now_ms;
        save_oauth_vault_unlocked(vault);
        out_access_token = new_acc;
        return true;
    } catch (const std::exception& e) {
        out_err = std::string("Token refresh JSON error: ") + e.what();
        return false;
    }
}

struct PublishOutcome {
    bool ok = false;
    bool needs_auth = false;
    bool needs_config = false;
    bool needs_browser_login = false;
    std::string remote_url;
    std::string error;
};

PublishOutcome commit_queued_oauth_item(json& qitem) {
    PublishOutcome out;
    const std::string provider = to_lower_str(trim_str(qitem.value("provider", "reddit")));
    const std::string action_type = qitem.value("action_type", "post_comment");
    const std::string target_url = trim_str(qitem.value("target_url", ""));
    const std::string title = trim_str(qitem.value("title", ""));
    const std::string content = qitem.value("content", "");
    const bool force_browser = qitem.value("use_browser_session", false);

    if (trim_str(content).empty()) {
        out.error = "Cannot publish empty content.";
        return out;
    }

    if (force_browser || provider == "browser_session" || provider == "teams" || provider == "whatsapp") {
        auto bres = moecher::p5::commit_browser_session_item(qitem);
        out.ok = bres.ok;
        out.needs_browser_login = bres.needs_login_takeover;
        out.needs_auth = bres.needs_login_takeover;
        out.remote_url = bres.remote_url;
        out.error = bres.error;
        return out;
    }

    std::string access_token;
    std::string webhook_url;
    std::string custom_publish_url;
    std::string author_urn;
    {
        std::lock_guard<std::mutex> olock(g_oauth_mutex);
        json vault = load_oauth_vault_unlocked();
        json pcfg = vault.value(provider, json::object());
        webhook_url = decrypt_vault_secret(pcfg.value("webhook_url_enc", ""));
        custom_publish_url = trim_str(pcfg.value("publish_url", ""));
        author_urn = pcfg.value("author_urn", "");

        const bool uses_direct_webhook = (provider == "discord" || provider == "slack") && !webhook_url.empty();
        if (!uses_direct_webhook) {
            std::string client_id = trim_str(pcfg.value("client_id", ""));
            std::string tok_err;
            if (!ensure_fresh_oauth_token_unlocked(provider, vault, access_token, tok_err)) {
                out.needs_auth = true;
                out.needs_config = client_id.empty() && webhook_url.empty();
                out.error = tok_err;
                return out;
            }
        }
    }

    if (provider == "reddit") {
        std::string thing_id = trim_str(qitem.value("target_id", ""));
        std::string subreddit = trim_str(qitem.value("subreddit_or_repo", ""));
        parse_reddit_target(target_url, thing_id, subreddit);

        std::vector<std::pair<std::string, std::string>> hdrs = {
            {"Authorization", "Bearer " + access_token},
            {"Content-Type", "application/x-www-form-urlencoded"},
            {"Accept", "application/json"},
            {"User-Agent", "MinnieTheMoEcher/2.10"}
        };

        if (action_type == "submit_post" && thing_id.empty()) {
            if (subreddit.empty()) {
                out.error = "Subreddit missing for Reddit post submission (include /r/<subreddit> in target_url).";
                return out;
            }
            std::string form = "api_type=json&kind=self&resubmit=true&sr=" + url_encode_form(subreddit) +
                               "&title=" + url_encode_form(title.empty() ? "Discussion" : title) +
                               "&text=" + url_encode_form(content);
            auto resp = oauth_http_request("POST", "https://oauth.reddit.com/api/submit", hdrs, form);
            if (resp.status == 401 || resp.status == 403) {
                out.needs_auth = (resp.status == 401);
                out.error = "Reddit API HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 220);
                return out;
            }
            if (resp.status < 200 || resp.status >= 300) {
                out.error = "Reddit submit failed (HTTP " + std::to_string(resp.status) + "): " + resp.body.substr(0, 220);
                return out;
            }
            try {
                json rj = json::parse(resp.body);
                auto errs = rj.value("json", json::object()).value("errors", json::array());
                if (errs.is_array() && !errs.empty()) {
                    out.error = "Reddit API rejected post: " + errs.dump();
                    return out;
                }
                out.remote_url = rj.value("json", json::object()).value("data", json::object()).value("url", target_url);
            } catch (...) {}
            out.ok = true;
            return out;
        } else {
            if (thing_id.empty()) {
                out.error = "Could not determine Reddit thread/comment ID (t3_... / t1_...) from target_url '" + target_url + "'.";
                return out;
            }
            std::string form = "api_type=json&thing_id=" + url_encode_form(thing_id) +
                               "&text=" + url_encode_form(content);
            auto resp = oauth_http_request("POST", "https://oauth.reddit.com/api/comment", hdrs, form);
            if (resp.status == 401) {
                out.needs_auth = true;
                out.error = "Reddit token unauthorized (401) — please re-authenticate.";
                return out;
            }
            if (resp.status < 200 || resp.status >= 300) {
                out.error = "Reddit comment failed (HTTP " + std::to_string(resp.status) + "): " + resp.body.substr(0, 220);
                return out;
            }
            try {
                json rj = json::parse(resp.body);
                auto errs = rj.value("json", json::object()).value("errors", json::array());
                if (errs.is_array() && !errs.empty()) {
                    out.error = "Reddit API error: " + errs.dump();
                    return out;
                }
                auto things = rj.value("json", json::object()).value("data", json::object()).value("things", json::array());
                if (things.is_array() && !things.empty()) {
                    std::string perm = things[0].value("data", json::object()).value("permalink", "");
                    if (!perm.empty()) out.remote_url = "https://www.reddit.com" + perm;
                }
            } catch (...) {}
            if (out.remote_url.empty()) out.remote_url = target_url;
            out.ok = true;
            return out;
        }
    }

    if (provider == "github") {
        std::string repo = trim_str(qitem.value("subreddit_or_repo", ""));
        int issue_num = 0;
        parse_github_target(target_url, repo, issue_num);
        if (repo.empty()) {
            out.error = "Could not extract owner/repo from GitHub target_url '" + target_url + "'.";
            return out;
        }
        std::vector<std::pair<std::string, std::string>> hdrs = {
            {"Authorization", "Bearer " + access_token},
            {"Content-Type", "application/json"},
            {"Accept", "application/vnd.github+json"},
            {"User-Agent", "MinnieTheMoEcher/2.10"}
        };
        std::string api_url;
        json payload;
        if (issue_num > 0 || action_type == "comment_issue" || action_type == "post_comment") {
            if (issue_num <= 0) {
                out.error = "GitHub comment requires an /issues/<num> or /pull/<num> URL.";
                return out;
            }
            api_url = "https://api.github.com/repos/" + repo + "/issues/" + std::to_string(issue_num) + "/comments";
            payload = {{"body", content}};
        } else {
            api_url = "https://api.github.com/repos/" + repo + "/issues";
            payload = {{"title", title.empty() ? "Automated Agent Report" : title}, {"body", content}};
        }
        auto resp = oauth_http_request("POST", api_url, hdrs, payload.dump(-1, ' ', false, json::error_handler_t::replace));
        if (resp.status == 401) { out.needs_auth = true; out.error = "GitHub token unauthorized (401)."; return out; }
        if (resp.status < 200 || resp.status >= 300) {
            out.error = "GitHub API HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 220);
            return out;
        }
        try {
            json rj = json::parse(resp.body);
            out.remote_url = rj.value("html_url", target_url);
        } catch (...) { out.remote_url = target_url; }
        out.ok = true;
        return out;
    }

    if (provider == "x") {
        json payload = {{"text", content}};
        std::regex tw_re(R"(/status/([0-9]{5,25}))");
        std::smatch sm;
        if (std::regex_search(target_url, sm, tw_re)) {
            payload["reply"] = {{"in_reply_to_tweet_id", sm[1].str()}};
        }
        auto resp = oauth_http_request(
            "POST", "https://api.x.com/2/tweets",
            {{"Authorization", "Bearer " + access_token}, {"Content-Type", "application/json"}, {"User-Agent", "MinnieTheMoEcher/2.10"}},
            payload.dump(-1, ' ', false, json::error_handler_t::replace));
        if (resp.status == 401) { out.needs_auth = true; out.error = "X OAuth token unauthorized (401)."; return out; }
        if (resp.status < 200 || resp.status >= 300) {
            out.error = "X API HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 220);
            return out;
        }
        try {
            json rj = json::parse(resp.body);
            std::string tid = rj.value("data", json::object()).value("id", "");
            if (!tid.empty()) out.remote_url = "https://x.com/i/web/status/" + tid;
        } catch (...) {}
        out.ok = true;
        return out;
    }

    if (provider == "linkedin") {
        if (author_urn.empty()) author_urn = "urn:li:person:me";
        json payload = {
            {"author", author_urn},
            {"lifecycleState", "PUBLISHED"},
            {"specificContent", {{"com.linkedin.ugc.ShareContent", {
                {"shareCommentary", {{"text", content}}},
                {"shareMediaCategory", "NONE"}
            }}}},
            {"visibility", {{"com.linkedin.ugc.MemberNetworkVisibility", "PUBLIC"}}}
        };
        auto resp = oauth_http_request(
            "POST", "https://api.linkedin.com/v2/ugcPosts",
            {{"Authorization", "Bearer " + access_token}, {"Content-Type", "application/json"}, {"X-Restli-Protocol-Version", "2.0.0"}},
            payload.dump(-1, ' ', false, json::error_handler_t::replace));
        if (resp.status == 401) { out.needs_auth = true; out.error = "LinkedIn token unauthorized (401)."; return out; }
        if (resp.status < 200 || resp.status >= 300) {
            out.error = "LinkedIn API HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 220);
            return out;
        }
        out.remote_url = target_url;
        out.ok = true;
        return out;
    }

    if (provider == "discord" || provider == "slack") {
        if (!webhook_url.empty()) {
            json payload = (provider == "discord") ? json({{"content", content}}) : json({{"text", content}});
            auto resp = oauth_http_request(
                "POST", webhook_url,
                {{"Content-Type", "application/json"}, {"User-Agent", "MinnieTheMoEcher/2.10"}},
                payload.dump(-1, ' ', false, json::error_handler_t::replace), /*check_ssrf=*/true);
            if (!resp.error.empty()) { out.error = resp.error; return out; }
            if (resp.status < 200 || resp.status >= 300) {
                out.error = "Webhook HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 200);
                return out;
            }
            out.ok = true;
            return out;
        }
        if (provider == "slack") {
            std::string channel = trim_str(qitem.value("target_id", target_url));
            json payload = {{"channel", channel}, {"text", content}};
            auto resp = oauth_http_request(
                "POST", "https://slack.com/api/chat.postMessage",
                {{"Authorization", "Bearer " + access_token}, {"Content-Type", "application/json"}},
                payload.dump(-1, ' ', false, json::error_handler_t::replace));
            if (resp.status < 200 || resp.status >= 300) {
                out.error = "Slack API HTTP " + std::to_string(resp.status);
                return out;
            }
            out.ok = true;
            return out;
        }
    }

    if (provider == "custom_oauth2") {
        std::string pub_url = !custom_publish_url.empty() ? custom_publish_url : target_url;
        if (pub_url.empty()) {
            out.error = "Custom OAuth2 provider requires a configured publish_url or target_url.";
            return out;
        }
        json payload = {
            {"action_type", action_type},
            {"target_url", target_url},
            {"title", title},
            {"content", content}
        };
        auto resp = oauth_http_request(
            "POST", pub_url,
            {{"Authorization", "Bearer " + access_token}, {"Content-Type", "application/json"}, {"User-Agent", "MinnieTheMoEcher/2.10"}},
            payload.dump(-1, ' ', false, json::error_handler_t::replace), /*check_ssrf=*/true);
        if (!resp.error.empty()) { out.error = resp.error; return out; }
        if (resp.status == 401) { out.needs_auth = true; out.error = "Custom OAuth2 endpoint returned 401."; return out; }
        if (resp.status < 200 || resp.status >= 300) {
            out.error = "Custom OAuth2 publish HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 220);
            return out;
        }
        try {
            json rj = json::parse(resp.body);
            out.remote_url = rj.value("url", target_url);
        } catch (...) { out.remote_url = target_url; }
        out.ok = true;
        return out;
    }

    out.error = "Unsupported OAuth provider '" + provider + "'.";
    return out;
}

} // anonymous namespace

std::string enqueue_outbound_oauth_action(
    const nlohmann::json& args,
    const std::string& run_id,
    const std::string& agent_id,
    const std::string& agent_title)
{
    if (!args.is_object()) {
        return "[Error: queue_oauth_action expects a JSON object with provider, action_type, target_url, and content.]";
    }
    std::string provider = to_lower_str(trim_str(args.value("provider", "reddit")));
    if (provider == "twitter") provider = "x";
    OAuthProviderPreset preset;
    if (!find_oauth_preset(provider, preset) &&
        provider != "browser_session" && provider != "teams" && provider != "whatsapp") {
        provider = "custom_oauth2";
    }

    std::string action_type = trim_str(args.value("action_type", "post_comment"));
    if (action_type.empty()) action_type = "post_comment";
    std::string target_url = trim_str(args.value("target_url", args.value("url", "")));
    std::string target_id = trim_str(args.value("target_id", ""));
    std::string sub_or_repo = trim_str(args.value("subreddit_or_repo", args.value("subreddit", args.value("repo", ""))));
    std::string title = trim_str(args.value("title", ""));
    std::string content = args.value("content", args.value("body", args.value("text", "")));

    if (trim_str(content).empty()) {
        return "[Error: queue_oauth_action requires non-empty `content` (the drafted message/comment/post body to publish).]";
    }

    if (provider == "reddit") {
        parse_reddit_target(target_url, target_id, sub_or_repo);
    } else if (provider == "github") {
        int dummy_issue = 0;
        if (sub_or_repo.empty()) parse_github_target(target_url, sub_or_repo, dummy_issue);
    }

    int64_t ts = now_epoch_ms();
    std::string act_id = make_entity_id("act");
    json qdoc = {
        {"id", act_id},
        {"provider", provider},
        {"action_type", action_type},
        {"target_url", target_url},
        {"target_id", target_id},
        {"subreddit_or_repo", sub_or_repo},
        {"title", title},
        {"content", content},
        {"status", "pending"},
        {"run_id", run_id},
        {"agent_id", agent_id},
        {"agent_title", agent_title},
        {"remote_post_url", ""},
        {"error", ""},
        {"created_at", ts},
        {"updated_at", ts},
        {"committed_at", 0}
    };

    {
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        write_json_atomic(ensure_dir("oauth_queue") / (act_id + ".json"), qdoc);
    }
    LOG_INFO("[OAuth Queue] Enqueued outbound %s action '%s' (target=%s, agent=%s)",
             provider.c_str(), act_id.c_str(), target_url.c_str(), agent_title.c_str());

    moecher::p5::notify_mobile_gateway_event(
        "approval_queued",
        "New Draft in Approval Queue (" + provider + ")",
        (title.empty() ? target_url : title) + "\n" + content.substr(0, 260));

    return "[Queued Outbound OAuth Action `" + act_id + "` for `" + provider + "` (" + action_type +
           (target_url.empty() ? "" : (" -> " + target_url)) +
           "). Status: pending_user_review — ready in Minnie's Approval & Batch Commit Queue for user confirmation, inline editing, OAuth2 sign-in, and publishing.]";
}

// ════════════════════════════════════════════════════════════════════════════════
//  Public Lifecycle & HTTP Route Registration
// ════════════════════════════════════════════════════════════════════════════════

void start_platform_runtime(int server_port) {
    platform_mgr().start(server_port);
    moecher::p5::start_p5_runtime(server_port);
}

void stop_platform_runtime() {
    moecher::p5::stop_p5_runtime();
    platform_mgr().stop();
}

void register_platform_routes(httplib::Server& svr, int server_port) {

    // ── Platform Live Status Summary (for Sidebar & Tab Badges) ─────────────────
    svr.Get("/api/platform/status", [](const httplib::Request&, httplib::Response& res) {
        auto& mgr = platform_mgr();
        int enabled_schedules = 0;
        int64_t next_due = 0;
        int agents_count = 0;
        int apps_count = 0;
        int pending_oauth_actions = 0;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(ensure_dir("agents"), ec)) {
                if (e.is_regular_file(ec) && e.path().extension() == ".json") agents_count++;
            }
            for (const auto& e : std::filesystem::directory_iterator(ensure_dir("agent_apps"), ec)) {
                if (e.is_regular_file(ec) && e.path().extension() == ".json") apps_count++;
            }
            pending_oauth_actions = count_pending_oauth_queue_unlocked();
            json schs = mgr.load_schedules_unlocked();
            for (const auto& s : schs) {
                if (s.is_object() && s.value("enabled", true)) {
                    enabled_schedules++;
                    int64_t nr = s.value("next_run_at", static_cast<int64_t>(0));
                    if (nr > 0 && (next_due == 0 || nr < next_due)) next_due = nr;
                }
            }
        }
        int queued_count = 0;
        {
            std::lock_guard<std::mutex> qlock(mgr.queue_mutex_);
            queued_count = static_cast<int>(mgr.queue_.size());
        }
        json resp = {
            {"ok", true},
            {"agents_count", agents_count},
            {"apps_count", apps_count},
            {"enabled_schedules", enabled_schedules},
            {"next_due_schedule_ms", next_due},
            {"active_bg_runs", mgr.active_bg_runs_.load()},
            {"queued_bg_runs", queued_count},
            {"pending_oauth_actions", pending_oauth_actions},
            {"gpu_interactive_busy", g_active_interactive_streams.load(std::memory_order_relaxed) > 0},
            {"gpu_any_busy", g_engine_any_busy.load(std::memory_order_acquire)}
        };
        res.set_content(resp.dump(), "application/json");
    });

    // ── 4.1 & 4.3: Agents CRUD, Run & Chat-to-Agent Distillation ────────────────
    svr.Get("/api/agents", [](const httplib::Request&, httplib::Response& res) {
        auto& mgr = platform_mgr();
        std::lock_guard<std::mutex> lock(mgr.data_mutex_);
        std::filesystem::path dir = ensure_dir("agents");
        std::error_code ec;
        std::vector<json> list;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            json doc;
            if (read_json_file(entry.path(), doc) && doc.is_object()) {
                list.push_back(std::move(doc));
            }
        }
        std::sort(list.begin(), list.end(), [](const json& a, const json& b) {
            return a.value("updated_at", static_cast<int64_t>(0)) > b.value("updated_at", static_cast<int64_t>(0));
        });
        json arr = json::array();
        for (auto& item : list) arr.push_back(std::move(item));
        res.set_content(json({{"ok", true}, {"agents", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Get(R"(/api/agents/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        json doc;
        if (!read_json_file(ensure_dir("agents") / (id + ".json"), doc)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Agent not found\"}", "application/json");
            return;
        }
        res.set_content(json({{"ok", true}, {"agent", std::move(doc)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/agents", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            if (!body.is_object()) throw std::runtime_error("Expected JSON object");
            json norm = normalize_agent_doc(body);
            std::string id = norm["id"].get<std::string>();
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            if (!write_json_atomic(ensure_dir("agents") / (id + ".json"), norm)) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":\"Failed to persist agent definition\"}", "application/json");
                return;
            }
            res.set_content(json({{"ok", true}, {"agent", std::move(norm)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Delete(R"(/api/agents/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::error_code ec;
        bool existed = std::filesystem::remove(ensure_dir("agents") / (id + ".json"), ec);
        res.set_content(json({{"ok", true}, {"deleted", existed}}).dump(), "application/json");
    });

    svr.Post(R"(/api/agents/([A-Za-z0-9_-]{1,80})/run)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        json body = json::object();
        if (!req.body.empty()) {
            try { body = json::parse(req.body); } catch (...) {}
        }
        auto& mgr = platform_mgr();
        json ag;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            if (!read_json_file(ensure_dir("agents") / (id + ".json"), ag)) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Agent not found\"}", "application/json");
                return;
            }
        }
        std::string run_id = make_entity_id("run");
        std::string sess_id = make_entity_id("sess");
        std::string input_txt = body.value("input", ag.value("input_contract", json::object()).value("default_value", ""));
        json init_state = body.value("initial_state", json::object());
        int64_t ts = now_epoch_ms();

        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json rdoc = {
                {"id", run_id},
                {"kind", "agent"},
                {"agent_id", id},
                {"title", ag.value("title", id)},
                {"session_id", sess_id},
                {"status", "queued"},
                {"created_at", ts},
                {"updated_at", ts},
                {"steps", json::array()},
                {"global_state", init_state}
            };
            write_json_atomic(ensure_dir("agent_runs") / (run_id + ".json"), rdoc);
        }

        QueuedPlatformTask task;
        task.kind = "agent";
        task.target_id = id;
        task.run_id = run_id;
        task.session_id = sess_id;
        task.input_text = input_txt;
        task.initial_state = init_state;
        mgr.enqueue_task(std::move(task));

        res.set_content(json({{"ok", true}, {"run_id", run_id}, {"session_id", sess_id}}).dump(), "application/json");
    });

    svr.Post("/api/agents/distill", [server_port](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string sid = body.value("session_id", "");
            std::string title = body.value("title", "");
            json chat_hist = body.value("chat_history", json::array());

            if (!sid.empty() && is_safe_entity_id(sid) && chat_hist.empty()) {
                json sdoc;
                if (read_json_file(ensure_dir("sessions") / (sid + ".json"), sdoc) && sdoc.is_object()) {
                    chat_hist = sdoc.value("chat_history", json::array());
                    if (title.empty()) title = sdoc.value("title", "Saved Session");
                }
            }
            if (!chat_hist.is_array() || chat_hist.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"Session has no conversation messages to distill.\"}", "application/json");
                return;
            }
            json blueprint = distill_chat_trajectory_to_agent(server_port, title, sid, chat_hist);
            res.set_content(json({{"ok", true}, {"agent", std::move(blueprint)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    // ── 4.2: Multi-Agent Graph & Orchestrator Applications CRUD & Run ───────────
    svr.Get("/api/agent-apps", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::filesystem::path dir = ensure_dir("agent_apps");
        std::error_code ec;
        std::vector<json> list;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            json doc;
            if (read_json_file(entry.path(), doc) && doc.is_object()) list.push_back(std::move(doc));
        }
        std::sort(list.begin(), list.end(), [](const json& a, const json& b) {
            return a.value("updated_at", static_cast<int64_t>(0)) > b.value("updated_at", static_cast<int64_t>(0));
        });
        json arr = json::array();
        for (auto& item : list) arr.push_back(std::move(item));
        res.set_content(json({{"ok", true}, {"apps", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Get(R"(/api/agent-apps/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        json doc;
        if (!read_json_file(ensure_dir("agent_apps") / (id + ".json"), doc)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Application not found\"}", "application/json");
            return;
        }
        res.set_content(json({{"ok", true}, {"app", std::move(doc)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/agent-apps", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            if (!body.is_object()) throw std::runtime_error("Expected JSON object");
            json norm = normalize_app_doc(body);
            std::string id = norm["id"].get<std::string>();
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            if (!write_json_atomic(ensure_dir("agent_apps") / (id + ".json"), norm)) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":\"Failed to persist application graph\"}", "application/json");
                return;
            }
            res.set_content(json({{"ok", true}, {"app", std::move(norm)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Delete(R"(/api/agent-apps/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::error_code ec;
        bool existed = std::filesystem::remove(ensure_dir("agent_apps") / (id + ".json"), ec);
        res.set_content(json({{"ok", true}, {"deleted", existed}}).dump(), "application/json");
    });

    svr.Post(R"(/api/agent-apps/([A-Za-z0-9_-]{1,80})/run)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        json body = json::object();
        if (!req.body.empty()) {
            try { body = json::parse(req.body); } catch (...) {}
        }
        auto& mgr = platform_mgr();
        json ap;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            if (!read_json_file(ensure_dir("agent_apps") / (id + ".json"), ap)) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Application not found\"}", "application/json");
                return;
            }
        }
        std::string run_id = make_entity_id("run");
        std::string sess_id = make_entity_id("sess");
        std::string input_txt = body.value("input", "");
        json init_state = body.value("initial_state", ap.value("initial_global_state", json::object()));
        int64_t ts = now_epoch_ms();

        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json rdoc = {
                {"id", run_id},
                {"kind", "app"},
                {"app_id", id},
                {"title", ap.value("title", id)},
                {"session_id", sess_id},
                {"status", "queued"},
                {"created_at", ts},
                {"updated_at", ts},
                {"steps", json::array()},
                {"node_statuses", json::object()},
                {"global_state", init_state}
            };
            write_json_atomic(ensure_dir("agent_runs") / (run_id + ".json"), rdoc);
        }

        QueuedPlatformTask task;
        task.kind = "app";
        task.target_id = id;
        task.run_id = run_id;
        task.session_id = sess_id;
        task.input_text = input_txt;
        task.initial_state = init_state;
        mgr.enqueue_task(std::move(task));

        res.set_content(json({{"ok", true}, {"run_id", run_id}, {"session_id", sess_id}}).dump(), "application/json");
    });

    // ── Execution Runs Live Inspection & Cancellation ───────────────────────────
    svr.Get("/api/agent-runs", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::filesystem::path dir = ensure_dir("agent_runs");
        std::error_code ec;
        std::vector<json> list;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            json doc;
            if (read_json_file(entry.path(), doc) && doc.is_object()) {
                list.push_back({
                    {"id", doc.value("id", "")},
                    {"kind", doc.value("kind", "")},
                    {"title", doc.value("title", "")},
                    {"status", doc.value("status", "")},
                    {"status_note", doc.value("status_note", "")},
                    {"session_id", doc.value("session_id", "")},
                    {"steps_count", doc.contains("steps") && doc["steps"].is_array() ? static_cast<int>(doc["steps"].size()) : 0},
                    {"created_at", doc.value("created_at", static_cast<int64_t>(0))},
                    {"updated_at", doc.value("updated_at", static_cast<int64_t>(0))},
                    {"duration_ms", doc.value("duration_ms", static_cast<int64_t>(0))}
                });
            }
        }
        std::sort(list.begin(), list.end(), [](const json& a, const json& b) {
            return a.value("updated_at", static_cast<int64_t>(0)) > b.value("updated_at", static_cast<int64_t>(0));
        });
        if (list.size() > 50) list.resize(50);
        json arr = json::array();
        for (auto& it : list) arr.push_back(std::move(it));
        res.set_content(json({{"ok", true}, {"runs", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Get(R"(/api/agent-runs/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        json doc;
        if (!read_json_file(ensure_dir("agent_runs") / (id + ".json"), doc)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Run not found\"}", "application/json");
            return;
        }
        res.set_content(json({{"ok", true}, {"run", std::move(doc)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post(R"(/api/agent-runs/([A-Za-z0-9_-]{1,80})/cancel)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        platform_mgr().cancel_run(id);
        res.set_content("{\"ok\":true}", "application/json");
    });

    // ── 4.4: Scheduler Endpoints (Una Tantum, Interval & 5-Field Cron) ──────────
    svr.Get("/api/schedules", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        json arr = platform_mgr().load_schedules_unlocked();
        res.set_content(json({{"ok", true}, {"schedules", std::move(arr)}, {"now_ms", now_epoch_ms()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/schedules", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            if (!body.is_object()) throw std::runtime_error("Expected JSON object");

            int64_t ts = now_epoch_ms();
            std::string id = body.value("id", "");
            if (!is_safe_entity_id(id)) id = make_entity_id("sch");

            std::string kind = body.value("schedule_kind", "interval");
            if (kind != "once" && kind != "interval" && kind != "cron") kind = "interval";

            std::string ttype = body.value("target_type", "agent");
            if (ttype != "prompt" && ttype != "agent" && ttype != "app") ttype = "prompt";

            if (kind == "cron") {
                std::string cexpr = trim_str(body.value("cron_expr", ""));
                if (compute_next_cron_ms(cexpr, ts) <= 0) {
                    res.status = 400;
                    res.set_content("{\"ok\":false,\"error\":\"Invalid 5-field cron expression (expected: min hour dom mon dow)\"}", "application/json");
                    return;
                }
            }

            auto& mgr = platform_mgr();
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json arr = mgr.load_schedules_unlocked();

            json existing = json::object();
            int found_idx = -1;
            for (size_t i = 0; i < arr.size(); ++i) {
                if (arr[i].is_object() && arr[i].value("id", "") == id) {
                    existing = arr[i];
                    found_idx = static_cast<int>(i);
                    break;
                }
            }

            json item = {
                {"id", id},
                {"title", body.value("title", "Scheduled Task")},
                {"enabled", body.value("enabled", true)},
                {"schedule_kind", kind},
                {"run_at_ms", body.value("run_at_ms", static_cast<int64_t>(0))},
                {"interval_seconds", std::max<int64_t>(30, body.value("interval_seconds", static_cast<int64_t>(3600)))},
                {"cron_expr", trim_str(body.value("cron_expr", "0 9 * * *"))},
                {"target_type", ttype},
                {"target_id", body.value("target_id", "")},
                {"prompt", body.value("prompt", "")},
                {"initial_state", body.contains("initial_state") && body["initial_state"].is_object() ? body["initial_state"] : json::object()},
                {"operational_mode", body.value("operational_mode", "agentic") == "chat" ? "chat" : "agentic"},
                {"max_rounds", std::clamp(body.value("max_rounds", 30), 1, 150)},
                {"run_count", existing.value("run_count", 0)},
                {"last_run_at", existing.value("last_run_at", static_cast<int64_t>(0))},
                {"last_duration_ms", existing.value("last_duration_ms", static_cast<int64_t>(0))},
                {"last_status", existing.value("last_status", "idle")},
                {"last_run_id", existing.value("last_run_id", "")},
                {"last_session_id", existing.value("last_session_id", "")},
                {"last_output_preview", existing.value("last_output_preview", "")},
                {"created_at", existing.value("created_at", ts)},
                {"updated_at", ts}
            };
            // Reset run_count if re-arming a one-shot schedule for a future timestamp
            if (kind == "once" && item["enabled"].get<bool>() && item["run_at_ms"].get<int64_t>() > ts) {
                item["run_count"] = 0;
            }
            item["next_run_at"] = compute_schedule_next_run(item, ts);

            if (found_idx >= 0) arr[static_cast<size_t>(found_idx)] = item;
            else arr.push_back(item);

            mgr.save_schedules_unlocked(arr);
            res.set_content(json({{"ok", true}, {"schedule", std::move(item)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Delete(R"(/api/schedules/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        auto& mgr = platform_mgr();
        bool removed = false;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json arr = mgr.load_schedules_unlocked();
            json filtered = json::array();
            for (const auto& s : arr) {
                if (s.is_object() && s.value("id", "") == id) removed = true;
                else filtered.push_back(s);
            }
            mgr.save_schedules_unlocked(filtered);
        }
        if (removed) {
            mgr.cancel_schedule_runs(id);
        }
        res.set_content(json({{"ok", true}, {"deleted", removed}}).dump(), "application/json");
    });

    svr.Post(R"(/api/schedules/([A-Za-z0-9_-]{1,80})/toggle)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        json body = json::object();
        if (!req.body.empty()) { try { body = json::parse(req.body); } catch (...) {} }
        auto& mgr = platform_mgr();
        json updated = json::object();
        bool new_enabled = true;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json arr = mgr.load_schedules_unlocked();
            int64_t ts = now_epoch_ms();
            for (auto& s : arr) {
                if (s.is_object() && s.value("id", "") == id) {
                    new_enabled = body.contains("enabled") ? body.value("enabled", true) : !s.value("enabled", true);
                    s["enabled"] = new_enabled;
                    s["next_run_at"] = new_enabled ? compute_schedule_next_run(s, ts) : 0;
                    s["updated_at"] = ts;
                    updated = s;
                    break;
                }
            }
            if (updated.empty()) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Schedule not found\"}", "application/json");
                return;
            }
            mgr.save_schedules_unlocked(arr);
        }
        if (!new_enabled) {
            mgr.cancel_schedule_runs(id);
        }
        res.set_content(json({{"ok", true}, {"schedule", std::move(updated)}}).dump(), "application/json");
    });

    svr.Post(R"(/api/schedules/([A-Za-z0-9_-]{1,80})/run-now)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        auto& mgr = platform_mgr();
        std::string run_id = make_entity_id("run");
        std::string sess_id = make_entity_id("sess");
        int64_t ts = now_epoch_ms();
        std::string title;
        {
            std::lock_guard<std::mutex> lock(mgr.data_mutex_);
            json arr = mgr.load_schedules_unlocked();
            bool found = false;
            for (auto& s : arr) {
                if (s.is_object() && s.value("id", "") == id) {
                    s["last_status"] = "queued";
                    title = s.value("title", id);
                    found = true;
                    break;
                }
            }
            if (!found) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Schedule not found\"}", "application/json");
                return;
            }
            mgr.save_schedules_unlocked(arr);
            json rdoc = {
                {"id", run_id},
                {"kind", "schedule"},
                {"schedule_id", id},
                {"title", "⏰ " + title},
                {"session_id", sess_id},
                {"status", "queued"},
                {"created_at", ts},
                {"updated_at", ts},
                {"steps", json::array()},
                {"global_state", json::object()}
            };
            write_json_atomic(ensure_dir("agent_runs") / (run_id + ".json"), rdoc);
        }
        QueuedPlatformTask qt;
        qt.kind = "schedule";
        qt.target_id = id;
        qt.run_id = run_id;
        qt.session_id = sess_id;
        mgr.enqueue_task(std::move(qt));
        res.set_content(json({{"ok", true}, {"run_id", run_id}, {"session_id", sess_id}}).dump(), "application/json");
    });

    // ── 4.3: Scrubber, Public Agent Repository Catalog, Safe Import & Publish ───
    svr.Post("/api/agents/scrub", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            auto sr = scrub_sensitive_json(body);
            res.set_content(json({
                {"ok", true},
                {"scrubbed", std::move(sr.scrubbed)},
                {"stats", {
                    {"total", sr.total()},
                    {"secrets", sr.redacted_secrets},
                    {"paths", sr.redacted_paths},
                    {"emails", sr.redacted_emails},
                    {"ips", sr.redacted_ips}
                }}
            }).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Get("/api/agent-hub/catalog", [](const httplib::Request& req, httplib::Response& res) {
        json catalog = get_builtin_hub_catalog();
        std::string remote_err;
        bool remote_loaded = false;

        if (req.has_param("registry_url")) {
            std::string reg_url = trim_str(req.get_param_value("registry_url"));
            if (!reg_url.empty()) {
                if (!moecher::tooling::validate_outbound_url_not_private(reg_url, &remote_err)) {
                    remote_err = "Blocked registry URL: " + remote_err;
                } else {
                    auto doc = moecher::tooling::fetch_url_full(reg_url, 12000, 2000000, "raw");
                    std::string body = !doc.raw_html.empty() ? doc.raw_html : doc.clean_text;
                    if (!body.empty()) {
                        try {
                            json remote = json::parse(body);
                            if (remote.is_object()) {
                                if (remote.contains("agents") && remote["agents"].is_array()) {
                                    for (const auto& a : remote["agents"]) catalog["agents"].push_back(a);
                                }
                                if (remote.contains("apps") && remote["apps"].is_array()) {
                                    for (const auto& ap : remote["apps"]) catalog["apps"].push_back(ap);
                                }
                                remote_loaded = true;
                            }
                        } catch (const std::exception& e) {
                            remote_err = std::string("Registry JSON parse error: ") + e.what();
                        }
                    } else {
                        remote_err = "Remote registry unreachable or empty (showing built-in starter catalog).";
                    }
                }
            }
        }
        // Also include locally published bundles from published_agents/
        {
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(ensure_dir("published_agents"), ec)) {
                if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
                json pdoc;
                if (read_json_file(entry.path(), pdoc) && pdoc.is_object()) {
                    pdoc["local_published"] = true;
                    if (pdoc.value("schema", "") == "moecher.app.v1") catalog["apps"].push_back(std::move(pdoc));
                    else catalog["agents"].push_back(std::move(pdoc));
                }
            }
        }

        res.set_content(json({
            {"ok", true},
            {"agents", std::move(catalog["agents"])},
            {"apps", std::move(catalog["apps"])},
            {"remote_loaded", remote_loaded},
            {"remote_notice", remote_err}
        }).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/agent-hub/import", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            bool allow_host_exec = body.value("allow_host_exec", false);
            json payload = body.value("manifest", json::object());

            if (body.contains("url") && body["url"].is_string() && !trim_str(body["url"].get<std::string>()).empty()) {
                std::string url = trim_str(body["url"].get<std::string>());
                std::string ssrf_err;
                if (!moecher::tooling::validate_outbound_url_not_private(url, &ssrf_err)) {
                    res.status = 403;
                    res.set_content(json({{"ok", false}, {"error", ssrf_err}}).dump(), "application/json");
                    return;
                }
                auto doc = moecher::tooling::fetch_url_full(url, 15000, 2000000, "raw");
                std::string raw = !doc.raw_html.empty() ? doc.raw_html : doc.clean_text;
                payload = json::parse(raw);
            }

            if (!payload.is_object() || payload.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"Empty or invalid manifest JSON\"}", "application/json");
                return;
            }

            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            if (payload.value("schema", "") == "moecher.app.v1" || payload.contains("nodes")) {
                std::string new_id = make_entity_id("app");
                json norm = normalize_app_doc(payload, new_id);
                write_json_atomic(ensure_dir("agent_apps") / (new_id + ".json"), norm);
                res.set_content(json({{"ok", true}, {"kind", "app"}, {"app", std::move(norm)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            } else {
                std::string new_id = make_entity_id("agt");
                // Safe-by-default: strip execute_command unless user explicitly opted in
                json norm = normalize_agent_doc(payload, new_id, /*strip_host_exec=*/!allow_host_exec);
                write_json_atomic(ensure_dir("agents") / (new_id + ".json"), norm);
                res.set_content(json({{"ok", true}, {"kind", "agent"}, {"agent", std::move(norm)}, {"host_exec_stripped", !allow_host_exec}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/api/agent-hub/publish", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json raw_manifest = body.value("manifest", json::object());
            if (!raw_manifest.is_object() || raw_manifest.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"Missing manifest to publish\"}", "application/json");
                return;
            }
            // Enforce mandatory pre-publish secret, PII, and local-path scrubbing
            auto sr = scrub_sensitive_json(raw_manifest);
            json clean_manifest = sr.scrubbed;
            // Also strip host shell exec from published manifests for safe community defaults
            if (clean_manifest.contains("tools") && clean_manifest["tools"].is_array()) {
                clean_manifest["tools"] = sanitize_agent_tools(clean_manifest["tools"], /*strip_host_exec=*/true);
            }
            clean_manifest["published_at"] = now_epoch_ms();

            std::string id = clean_manifest.value("id", make_entity_id("pub"));
            if (!is_safe_entity_id(id)) id = make_entity_id("pub");

            {
                std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
                write_json_atomic(ensure_dir("published_agents") / (id + ".json"), clean_manifest);
            }

            bool remote_pushed = false;
            std::string remote_msg = "Saved scrubbed package to local Public Hub catalog & ready for download/sharing.";
            std::string publish_url = trim_str(body.value("publish_endpoint_url", ""));
            std::string publish_token = trim_str(body.value("publish_token", ""));

            if (!publish_url.empty()) {
                std::string ssrf_err;
                if (!moecher::tooling::validate_outbound_url_not_private(publish_url, &ssrf_err)) {
                    res.status = 403;
                    res.set_content(json({{"ok", false}, {"error", "Blocked publish endpoint: " + ssrf_err}}).dump(), "application/json");
                    return;
                }
                std::string ctype = "application/json";
                std::string payload_str = !publish_token.empty()
                    ? json({{"manifest", clean_manifest}, {"token", publish_token}}).dump()
                    : clean_manifest.dump();
                auto push_res = moecher::tooling::fetch_url_full(
                    publish_url, 15000, 200000, "raw", "", 0, "POST", payload_str, ctype);
                std::string resp_body = !push_res.raw_html.empty() ? push_res.raw_html : push_res.clean_text;
                remote_pushed = !resp_body.empty() &&
                                resp_body.rfind("Error:", 0) != 0 &&
                                resp_body.rfind("[Error", 0) != 0;
                remote_msg = remote_pushed
                    ? "Published to remote registry successfully."
                    : ("Remote registry push failed (" + resp_body.substr(0, 120) + "); saved locally in published_agents/.");
            }

            res.set_content(json({
                {"ok", true},
                {"manifest", std::move(clean_manifest)},
                {"remote_pushed", remote_pushed},
                {"message", remote_msg},
                {"scrub_stats", {
                    {"total", sr.total()},
                    {"secrets", sr.redacted_secrets},
                    {"paths", sr.redacted_paths},
                    {"emails", sr.redacted_emails},
                    {"ips", sr.redacted_ips}
                }}
            }).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    // ── 4.5: OAuth2 PKCE Connectors, DPAPI Vault & Outbound Approval / Batch Commit Queue ──
    svr.Get("/api/oauth/providers", [server_port](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> olock(g_oauth_mutex);
        json vault = load_oauth_vault_unlocked();
        const std::string redirect_uri = "http://127.0.0.1:" + std::to_string(server_port) + "/api/oauth/callback";
        const int64_t now_ms = now_epoch_ms();
        json list = json::array();
        for (const auto& p : get_oauth_provider_presets()) {
            json cfg = vault.value(p.id, json::object());
            std::string client_id = cfg.value("client_id", "");
            bool has_secret = !cfg.value("client_secret_enc", "").empty();
            bool has_webhook = !cfg.value("webhook_url_enc", "").empty();
            bool has_access = !cfg.value("access_token_enc", "").empty();
            bool has_refresh = !cfg.value("refresh_token_enc", "").empty();
            int64_t expires_at = cfg.value("expires_at", static_cast<int64_t>(0));
            bool token_valid = has_access && (expires_at <= 0 || now_ms < expires_at || has_refresh);
            list.push_back({
                {"id", p.id},
                {"label", p.label},
                {"configured", !client_id.empty() || has_webhook},
                {"authenticated", token_valid || (p.supports_webhook && has_webhook)},
                {"has_client_secret", has_secret},
                {"has_webhook", has_webhook},
                {"supports_webhook", p.supports_webhook},
                {"account_label", cfg.value("account_label", "")},
                {"client_id", client_id},
                {"scopes", cfg.value("scopes", p.default_scopes)},
                {"authorize_url", cfg.value("authorize_url", p.authorize_url)},
                {"token_url", cfg.value("token_url", p.token_url)},
                {"publish_url", cfg.value("publish_url", "")},
                {"docs_url", p.docs_url},
                {"redirect_uri", redirect_uri},
                {"expires_at", expires_at}
            });
        }
        res.set_content(json({{"ok", true}, {"redirect_uri", redirect_uri}, {"providers", std::move(list)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post(R"(/api/oauth/providers/([a-z0-9_]{1,32})/config)", [](const httplib::Request& req, httplib::Response& res) {
        std::string pid = req.matches[1].str();
        OAuthProviderPreset preset;
        if (!find_oauth_preset(pid, preset)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Unknown OAuth provider\"}", "application/json");
            return;
        }
        try {
            json body = json::parse(req.body);
            if (pid == "custom_oauth2" && !g_allow_loopback_oauth_for_tests) {
                for (const char* uk : {"token_url", "publish_url"}) {
                    std::string u = trim_str(body.value(uk, ""));
                    std::string ssrf_err;
                    if (!u.empty() && !moecher::tooling::validate_outbound_url_not_private(u, &ssrf_err)) {
                        res.status = 403;
                        res.set_content(json({{"ok", false}, {"error", std::string("Blocked ") + uk + ": " + ssrf_err}}).dump(), "application/json");
                        return;
                    }
                }
            }
            if (preset.supports_webhook && body.contains("webhook_url") && body["webhook_url"].is_string()) {
                std::string wh = trim_str(body["webhook_url"].get<std::string>());
                std::string ssrf_err;
                if (!wh.empty() && !g_allow_loopback_oauth_for_tests &&
                    !moecher::tooling::validate_outbound_url_not_private(wh, &ssrf_err)) {
                    res.status = 403;
                    res.set_content(json({{"ok", false}, {"error", "Blocked webhook URL: " + ssrf_err}}).dump(), "application/json");
                    return;
                }
            }

            std::lock_guard<std::mutex> olock(g_oauth_mutex);
            json vault = load_oauth_vault_unlocked();
            json cur = vault.value(pid, json::object());
            if (body.contains("client_id") && body["client_id"].is_string()) {
                cur["client_id"] = trim_str(body["client_id"].get<std::string>());
            }
            if (body.contains("client_secret") && body["client_secret"].is_string()) {
                std::string sec = trim_str(body["client_secret"].get<std::string>());
                if (!sec.empty()) cur["client_secret_enc"] = encrypt_vault_secret(sec);
                else if (body.value("clear_secret", false)) cur["client_secret_enc"] = "";
            }
            if (body.contains("webhook_url") && body["webhook_url"].is_string()) {
                std::string wh = trim_str(body["webhook_url"].get<std::string>());
                cur["webhook_url_enc"] = wh.empty() ? "" : encrypt_vault_secret(wh);
                if (!wh.empty()) cur["account_label"] = "Webhook Connected";
            }
            if (body.contains("scopes") && body["scopes"].is_string()) {
                cur["scopes"] = trim_str(body["scopes"].get<std::string>());
            }
            if (pid == "custom_oauth2") {
                if (body.contains("authorize_url")) cur["authorize_url"] = trim_str(body.value("authorize_url", ""));
                if (body.contains("token_url")) cur["token_url"] = trim_str(body.value("token_url", ""));
                if (body.contains("publish_url")) cur["publish_url"] = trim_str(body.value("publish_url", ""));
            }
            // Optional direct personal access token / bot token entry for advanced users
            if (body.contains("manual_access_token") && body["manual_access_token"].is_string()) {
                std::string mtok = trim_str(body["manual_access_token"].get<std::string>());
                if (!mtok.empty()) {
                    cur["access_token_enc"] = encrypt_vault_secret(mtok);
                    cur["expires_at"] = 0;
                    if (cur.value("account_label", "").empty()) cur["account_label"] = "Personal Token";
                }
            }
            cur["updated_at"] = now_epoch_ms();
            vault[pid] = cur;
            save_oauth_vault_unlocked(vault);
            res.set_content("{\"ok\":true}", "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post(R"(/api/oauth/providers/([a-z0-9_]{1,32})/start)", [server_port](const httplib::Request& req, httplib::Response& res) {
        std::string pid = req.matches[1].str();
        OAuthProviderPreset preset;
        if (!find_oauth_preset(pid, preset)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Unknown OAuth provider\"}", "application/json");
            return;
        }
        std::lock_guard<std::mutex> olock(g_oauth_mutex);
        json vault = load_oauth_vault_unlocked();
        json cfg = vault.value(pid, json::object());
        std::string client_id = trim_str(cfg.value("client_id", ""));
        std::string auth_url = trim_str(cfg.value("authorize_url", preset.authorize_url));
        std::string scopes = trim_str(cfg.value("scopes", preset.default_scopes));

        if (client_id.empty() || auth_url.empty()) {
            res.status = 400;
            res.set_content(json({
                {"ok", false},
                {"needs_config", true},
                {"error", "Configure Client ID for " + preset.label + " first."}
            }).dump(), "application/json");
            return;
        }

        const int64_t now_ms = now_epoch_ms();
        for (auto it = g_pending_pkce_flows.begin(); it != g_pending_pkce_flows.end(); ) {
            if (it->second.expires_at_ms < now_ms) it = g_pending_pkce_flows.erase(it);
            else ++it;
        }

        std::string state = generate_crypto_token_url(18);
        std::string verifier = generate_crypto_token_url(32);
        auto digest = sha256_bytes(verifier);
        std::string challenge = b64url_encode_nopad(digest.data(), digest.size());
        std::string redirect_uri = "http://127.0.0.1:" + std::to_string(server_port) + "/api/oauth/callback";

        g_pending_pkce_flows[state] = PendingPkceFlow{pid, verifier, redirect_uri, now_ms + 10 * 60 * 1000};

        std::ostringstream url;
        url << auth_url << (auth_url.find('?') == std::string::npos ? "?" : "&")
            << "response_type=code"
            << "&client_id=" << url_encode_form(client_id)
            << "&redirect_uri=" << url_encode_form(redirect_uri)
            << "&state=" << url_encode_form(state)
            << "&code_challenge=" << url_encode_form(challenge)
            << "&code_challenge_method=S256";
        if (!scopes.empty()) {
            url << "&scope=" << url_encode_form(scopes);
        }
        if (pid == "reddit") {
            url << "&duration=permanent";
        }

        res.set_content(json({
            {"ok", true},
            {"provider", pid},
            {"authorize_url", url.str()},
            {"redirect_uri", redirect_uri}
        }).dump(), "application/json");
    });

    svr.Get("/api/oauth/callback", [](const httplib::Request& req, httplib::Response& res) {
        auto render_popup_html = [&](bool ok, const std::string& provider, const std::string& msg) {
            std::string safe_p = provider;
            std::ostringstream html;
            html << "<!doctype html><html><head><meta charset='utf-8'><title>Minnie OAuth</title>"
                 << "<style>body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#f8fafc;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}"
                 << ".card{max-width:420px;padding:26px 28px;border-radius:14px;background:#1e293b;border:1px solid " << (ok ? "#10b981" : "#ef4444") << ";text-align:center;box-shadow:0 18px 40px rgba(0,0,0,0.45);}"
                 << "h2{margin:0 0 8px;font-size:18px;color:" << (ok ? "#34d399" : "#f87171") << ";}"
                 << "p{margin:0 0 16px;font-size:13.5px;color:#cbd5e1;line-height:1.5;}"
                 << "button{background:#4f46e5;color:#fff;border:none;padding:8px 18px;border-radius:8px;cursor:pointer;font-weight:600;}</style></head><body>"
                 << "<div class='card'><h2>" << (ok ? "✓ Authentication Complete" : "✕ Authentication Failed") << "</h2>"
                 << "<p>" << msg << "</p>"
                 << "<button onclick='window.close()'>Return to Minnie</button></div>"
                 << "<script>try{if(window.opener){window.opener.postMessage({type:'moecher_oauth_complete',ok:" << (ok ? "true" : "false")
                 << ",provider:" << json(safe_p).dump() << "},'*');}}catch(e){}setTimeout(function(){window.close();},1400);</script></body></html>";
            res.set_content(html.str(), "text/html; charset=utf-8");
        };

        if (req.has_param("error")) {
            render_popup_html(false, "", "Provider returned error: " + req.get_param_value("error"));
            return;
        }
        std::string code = req.get_param_value("code");
        std::string state = req.get_param_value("state");
        if (code.empty() || state.empty()) {
            render_popup_html(false, "", "Missing authorization code or state parameter.");
            return;
        }

        PendingPkceFlow flow;
        std::string client_id, client_secret, token_url;
        OAuthProviderPreset preset;
        {
            std::lock_guard<std::mutex> olock(g_oauth_mutex);
            auto it = g_pending_pkce_flows.find(state);
            if (it == g_pending_pkce_flows.end() || it->second.expires_at_ms < now_epoch_ms()) {
                if (it != g_pending_pkce_flows.end()) g_pending_pkce_flows.erase(it);
                render_popup_html(false, "", "OAuth state expired or invalid. Please start sign-in again.");
                return;
            }
            flow = it->second;
            g_pending_pkce_flows.erase(it);

            find_oauth_preset(flow.provider, preset);
            json vault = load_oauth_vault_unlocked();
            json cfg = vault.value(flow.provider, json::object());
            client_id = trim_str(cfg.value("client_id", ""));
            client_secret = decrypt_vault_secret(cfg.value("client_secret_enc", ""));
            token_url = trim_str(cfg.value("token_url", preset.token_url));
        }

        std::ostringstream form;
        form << "grant_type=authorization_code"
             << "&code=" << url_encode_form(code)
             << "&redirect_uri=" << url_encode_form(flow.redirect_uri)
             << "&code_verifier=" << url_encode_form(flow.code_verifier);

        std::vector<std::pair<std::string, std::string>> hdrs = {
            {"Content-Type", "application/x-www-form-urlencoded"},
            {"Accept", "application/json"},
            {"User-Agent", "MinnieTheMoEcher/2.10"}
        };
        if (preset.basic_auth_token_exchange) {
            std::string creds = client_id + ":" + client_secret;
            hdrs.emplace_back("Authorization", "Basic " + b64_encode(reinterpret_cast<const uint8_t*>(creds.data()), creds.size()));
        } else {
            form << "&client_id=" << url_encode_form(client_id);
            if (!client_secret.empty()) form << "&client_secret=" << url_encode_form(client_secret);
        }

        auto tresp = oauth_http_request("POST", token_url, hdrs, form.str(), flow.provider == "custom_oauth2");
        if (tresp.status != 200 || tresp.body.empty()) {
            render_popup_html(false, flow.provider, "Token exchange failed (HTTP " + std::to_string(tresp.status) + "). Check Client ID / Secret & Redirect URI.");
            return;
        }

        std::string access_token, refresh_token;
        int64_t expires_in = 3600;
        try {
            json tj = json::parse(tresp.body);
            access_token = tj.value("access_token", "");
            refresh_token = tj.value("refresh_token", "");
            expires_in = tj.value("expires_in", static_cast<int64_t>(0));
        } catch (...) {
            render_popup_html(false, flow.provider, "Failed to parse OAuth token JSON response.");
            return;
        }
        if (access_token.empty()) {
            render_popup_html(false, flow.provider, "Provider did not return an access_token.");
            return;
        }

        std::string account_label = preset.label + " Connected";
        std::string author_urn;
        if (flow.provider == "reddit") {
            auto me = oauth_http_request("GET", "https://oauth.reddit.com/api/v1/me",
                                         {{"Authorization", "Bearer " + access_token}, {"User-Agent", "MinnieTheMoEcher/2.10"}});
            if (me.status == 200) {
                try {
                    json mj = json::parse(me.body);
                    std::string uname = mj.value("name", "");
                    if (!uname.empty()) account_label = "u/" + uname;
                } catch (...) {}
            }
        } else if (flow.provider == "github") {
            auto me = oauth_http_request("GET", "https://api.github.com/user",
                                         {{"Authorization", "Bearer " + access_token}, {"User-Agent", "MinnieTheMoEcher/2.10"}, {"Accept", "application/vnd.github+json"}});
            if (me.status == 200) {
                try {
                    json mj = json::parse(me.body);
                    std::string login = mj.value("login", "");
                    if (!login.empty()) account_label = "@" + login;
                } catch (...) {}
            }
        } else if (flow.provider == "linkedin") {
            auto me = oauth_http_request("GET", "https://api.linkedin.com/v2/userinfo",
                                         {{"Authorization", "Bearer " + access_token}});
            if (me.status == 200) {
                try {
                    json mj = json::parse(me.body);
                    std::string sub = mj.value("sub", "");
                    if (!sub.empty()) author_urn = "urn:li:person:" + sub;
                    std::string nm = mj.value("name", "");
                    if (!nm.empty()) account_label = nm;
                } catch (...) {}
            }
        }

        {
            std::lock_guard<std::mutex> olock(g_oauth_mutex);
            json vault = load_oauth_vault_unlocked();
            json cfg = vault.value(flow.provider, json::object());
            const int64_t now_ms = now_epoch_ms();
            cfg["access_token_enc"] = encrypt_vault_secret(access_token);
            if (!refresh_token.empty()) cfg["refresh_token_enc"] = encrypt_vault_secret(refresh_token);
            cfg["expires_at"] = (expires_in > 0) ? (now_ms + expires_in * 1000) : 0;
            cfg["account_label"] = account_label;
            if (!author_urn.empty()) cfg["author_urn"] = author_urn;
            cfg["updated_at"] = now_ms;
            vault[flow.provider] = cfg;
            save_oauth_vault_unlocked(vault);
        }

        render_popup_html(true, flow.provider, "Signed in as " + account_label + ". Your queued actions are ready to publish!");
    });

    svr.Post(R"(/api/oauth/providers/([a-z0-9_]{1,32})/disconnect)", [](const httplib::Request& req, httplib::Response& res) {
        std::string pid = req.matches[1].str();
        std::lock_guard<std::mutex> olock(g_oauth_mutex);
        json vault = load_oauth_vault_unlocked();
        if (vault.contains(pid) && vault[pid].is_object()) {
            vault[pid]["access_token_enc"] = "";
            vault[pid]["refresh_token_enc"] = "";
            vault[pid]["webhook_url_enc"] = "";
            vault[pid]["account_label"] = "";
            vault[pid]["expires_at"] = 0;
            save_oauth_vault_unlocked(vault);
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Get("/api/oauth/queue", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::error_code ec;
        std::vector<json> items;
        int pending_cnt = 0;
        for (const auto& entry : std::filesystem::directory_iterator(ensure_dir("oauth_queue"), ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            json doc;
            if (read_json_file(entry.path(), doc) && doc.is_object()) {
                if (doc.value("status", "") == "pending") pending_cnt++;
                items.push_back(std::move(doc));
            }
        }
        std::sort(items.begin(), items.end(), [](const json& a, const json& b) {
            return a.value("created_at", static_cast<int64_t>(0)) > b.value("created_at", static_cast<int64_t>(0));
        });
        json arr = json::array();
        for (auto& it : items) arr.push_back(std::move(it));
        res.set_content(json({{"ok", true}, {"pending_count", pending_cnt}, {"items", std::move(arr)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/oauth/queue", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string msg = enqueue_outbound_oauth_action(
                body,
                body.value("run_id", ""),
                body.value("agent_id", ""),
                body.value("agent_title", "Manual Draft"));
            bool ok = msg.rfind("[Error", 0) != 0;
            res.status = ok ? 200 : 400;
            res.set_content(json({{"ok", ok}, {"message", msg}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Put(R"(/api/oauth/queue/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        try {
            json body = json::parse(req.body);
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            std::filesystem::path qp = ensure_dir("oauth_queue") / (id + ".json");
            json doc;
            if (!read_json_file(qp, doc) || !doc.is_object()) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Queued action not found\"}", "application/json");
                return;
            }
            for (const char* k : {"provider", "action_type", "target_url", "target_id", "subreddit_or_repo", "title", "content", "status"}) {
                if (body.contains(k) && body[k].is_string()) {
                    doc[k] = body[k];
                }
            }
            if (doc.value("provider", "") == "reddit") {
                std::string tid = doc.value("target_id", "");
                std::string sr = doc.value("subreddit_or_repo", "");
                parse_reddit_target(doc.value("target_url", ""), tid, sr);
                doc["target_id"] = tid;
                doc["subreddit_or_repo"] = sr;
            }
            doc["updated_at"] = now_epoch_ms();
            write_json_atomic(qp, doc);
            res.set_content(json({{"ok", true}, {"item", std::move(doc)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Delete(R"(/api/oauth/queue/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
        std::error_code ec;
        if (id == "clear_finished") {
            int removed = 0;
            for (const auto& entry : std::filesystem::directory_iterator(ensure_dir("oauth_queue"), ec)) {
                if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
                json doc;
                if (read_json_file(entry.path(), doc) && doc.is_object()) {
                    std::string st = doc.value("status", "");
                    if (st == "committed" || st == "rejected" || st == "manual_copied") {
                        if (std::filesystem::remove(entry.path(), ec)) removed++;
                    }
                }
            }
            res.set_content(json({{"ok", true}, {"removed", removed}}).dump(), "application/json");
            return;
        }
        bool existed = std::filesystem::remove(ensure_dir("oauth_queue") / (id + ".json"), ec);
        res.set_content(json({{"ok", true}, {"deleted", existed}}).dump(), "application/json");
    });

    svr.Post(R"(/api/oauth/queue/([A-Za-z0-9_-]{1,80})/commit)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        json doc;
        std::filesystem::path qp = ensure_dir("oauth_queue") / (id + ".json");
        {
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            if (!read_json_file(qp, doc) || !doc.is_object()) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Queued action not found\"}", "application/json");
                return;
            }
            if (!req.body.empty()) {
                try {
                    json edits = json::parse(req.body);
                    for (const char* k : {"target_url", "title", "content", "action_type", "provider"}) {
                        if (edits.contains(k) && edits[k].is_string()) doc[k] = edits[k];
                    }
                    if (edits.contains("use_browser_session") && edits["use_browser_session"].is_boolean()) {
                        doc["use_browser_session"] = edits["use_browser_session"].get<bool>();
                    }
                } catch (...) {}
            }
        }

        auto outcome = commit_queued_oauth_item(doc);
        doc.erase("use_browser_session");
        {
            std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
            int64_t ts = now_epoch_ms();
            doc["updated_at"] = ts;
            if (outcome.ok) {
                doc["status"] = "committed";
                doc["committed_at"] = ts;
                doc["remote_post_url"] = outcome.remote_url;
                doc["error"] = "";
            } else if (!outcome.needs_auth) {
                doc["status"] = "failed";
                doc["error"] = outcome.error;
            } else {
                doc["error"] = outcome.error;
            }
            write_json_atomic(qp, doc);
        }

        res.set_content(json({
            {"ok", outcome.ok},
            {"needs_auth", outcome.needs_auth},
            {"needs_config", outcome.needs_config},
            {"needs_browser_login", outcome.needs_browser_login},
            {"provider", doc.value("provider", "reddit")},
            {"remote_url", outcome.remote_url},
            {"error", outcome.error},
            {"item", std::move(doc)}
        }).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/oauth/queue/batch-commit", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json ids = body.value("ids", json::array());
            int delay_ms = std::clamp(body.value("delay_ms", 2500), 0, 30000);
            if (!ids.is_array() || ids.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"No action IDs supplied\"}", "application/json");
                return;
            }
            json results = json::array();
            int committed = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (!ids[i].is_string()) continue;
                std::string id = ids[i].get<std::string>();
                if (!is_safe_entity_id(id)) continue;
                if (i > 0 && delay_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                }
                std::filesystem::path qp = ensure_dir("oauth_queue") / (id + ".json");
                json doc;
                {
                    std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
                    if (!read_json_file(qp, doc) || !doc.is_object()) continue;
                }
                auto outcome = commit_queued_oauth_item(doc);
                {
                    std::lock_guard<std::mutex> lock(platform_mgr().data_mutex_);
                    int64_t ts = now_epoch_ms();
                    doc["updated_at"] = ts;
                    if (outcome.ok) {
                        doc["status"] = "committed";
                        doc["committed_at"] = ts;
                        doc["remote_post_url"] = outcome.remote_url;
                        doc["error"] = "";
                        committed++;
                    } else if (!outcome.needs_auth) {
                        doc["status"] = "failed";
                        doc["error"] = outcome.error;
                    }
                    write_json_atomic(qp, doc);
                }
                results.push_back({
                    {"id", id},
                    {"ok", outcome.ok},
                    {"needs_auth", outcome.needs_auth},
                    {"needs_config", outcome.needs_config},
                    {"provider", doc.value("provider", "")},
                    {"remote_url", outcome.remote_url},
                    {"error", outcome.error}
                });
                if (outcome.needs_auth) break; // Pause batch so user can sign in once and resume
            }
            res.set_content(json({{"ok", true}, {"committed", committed}, {"results", std::move(results)}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    moecher::p5::register_p5_routes(svr, server_port);
}

} // namespace moecher::platform
