// tool_exec.hpp — Cross-platform system command execution and URL retrieval
// Supports both Windows (Win32 CreateProcess, WinHTTP) and Linux (POSIX fork/exec, curl/httplib)

#pragma once

#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <unordered_set>
#include <unordered_map>
#include <functional>
#include <atomic>
#include <thread>
#include <regex>
#include <random>
#include <nlohmann/json.hpp>
#include "audit_v2.hpp"
#include "logging.hpp"

#if defined(_WIN32) || defined(_WIN64)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <windows.h>
    #include <winhttp.h>
    #include <bcrypt.h>
    #pragma comment(lib, "ws2_32.lib")
    #pragma comment(lib, "winhttp.lib")
    #pragma comment(lib, "bcrypt.lib")
#else
    #include <unistd.h>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <sys/stat.h>
    #include <sys/socket.h>
    #include <netdb.h>
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <fcntl.h>
    #include <poll.h>
    #include <signal.h>
#endif

namespace moecher {
namespace tooling {

using json = nlohmann::json;

// ════════════════════════════════════════════════════════════════════════════════
//  Server Network Binding, Auth, CSRF, CORS & Outbound SSRF Security State
// ════════════════════════════════════════════════════════════════════════════════

inline std::mutex g_security_mutex;
inline std::string g_server_bind_host = "127.0.0.1";
inline std::string g_server_api_key = "";
inline bool g_lan_no_auth = false;
inline bool g_unsafe_no_workspace_boundary = false;
inline bool g_allow_private_fetch = false;
inline std::unordered_set<std::string> g_allowed_cors_origins;
inline std::string g_ui_csrf_token = "";

inline std::mutex g_auth_paths_mutex;
inline std::vector<std::string> g_session_authorized_paths;
inline std::vector<std::string> g_persistent_authorized_paths;

inline void set_owner_only_file_permissions(const std::string& path) {
#if !defined(_WIN32) && !defined(_WIN64)
    ::chmod(path.c_str(), 0600);
#else
    (void)path;
#endif
}

inline std::string generate_secure_hex_token(size_t num_bytes = 32) {
    std::vector<unsigned char> buf(num_bytes, 0);
    bool ok = false;
#if defined(_WIN32) || defined(_WIN64)
    if (BCryptGenRandom(NULL, buf.data(), (ULONG)buf.size(), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0) {
        ok = true;
    }
#else
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t r = ::read(fd, buf.data(), buf.size());
        ::close(fd);
        if (r == (ssize_t)buf.size()) ok = true;
    }
#endif
    if (!ok) {
        std::random_device rd;
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<unsigned char>(rd() & 0xFF);
        }
    }
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(num_bytes * 2);
    for (unsigned char b : buf) {
        out.push_back(hex[(b >> 4) & 0xF]);
        out.push_back(hex[b & 0xF]);
    }
    return out;
}

inline std::string get_or_init_csrf_token() {
    std::lock_guard<std::mutex> lock(g_security_mutex);
    if (g_ui_csrf_token.empty()) {
        g_ui_csrf_token = generate_secure_hex_token(32);
    }
    return g_ui_csrf_token;
}

inline bool constant_time_equals(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty() || a.size() != b.size()) return false;
    volatile unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

inline void add_allowed_cors_origin(std::string origin) {
    while (!origin.empty() && (origin.back() == '/' || origin.back() == ' ' || origin.back() == '\t')) {
        origin.pop_back();
    }
    for (char& c : origin) c = (char)std::tolower((unsigned char)c);
    if (!origin.empty()) {
        std::lock_guard<std::mutex> lock(g_security_mutex);
        g_allowed_cors_origins.insert(origin);
    }
}

inline bool is_explicitly_allowed_cors_origin(std::string origin) {
    while (!origin.empty() && origin.back() == '/') origin.pop_back();
    for (char& c : origin) c = (char)std::tolower((unsigned char)c);
    std::lock_guard<std::mutex> lock(g_security_mutex);
    return g_allowed_cors_origins.count(origin) > 0;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Client Browser Context & Persistent Domain Cookie Jar
// ════════════════════════════════════════════════════════════════════════════════

inline std::mutex g_cookie_mutex;
inline std::string g_client_user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36 Edg/133.0.0.0";
inline std::string g_client_accept_language = "en-US,en;q=0.9,it;q=0.8";
inline std::string g_client_sec_ch_ua = "\"Not(A:Brand\";v=\"99\", \"Microsoft Edge\";v=\"133\", \"Chromium\";v=\"133\"";
inline std::string g_client_sec_ch_ua_mobile = "?0";
inline std::string g_client_sec_ch_ua_platform = "\"Windows\"";

// Map: domain -> map of cookie_name -> cookie_value
inline std::unordered_map<std::string, std::unordered_map<std::string, std::string>> g_cookie_jar;
inline bool g_cookie_jar_loaded = false;

inline std::string normalize_domain(const std::string& host_or_domain) {
    std::string d = host_or_domain;
    for (auto& c : d) c = (char)tolower((unsigned char)c);
    while (!d.empty() && d.front() == '.') d.erase(0, 1);
    size_t colon = d.find(':');
    if (colon != std::string::npos) d = d.substr(0, colon);
    return d;
}

inline void save_cookie_jar_to_disk() {
    std::lock_guard<std::mutex> lock(g_cookie_mutex);
    try {
        json j = json::object();
        for (const auto& kv : g_cookie_jar) {
            j[kv.first] = kv.second;
        }
        std::string serialized = j.dump(2);
        std::ofstream f(".moecher_cookies.json");
        if (f.is_open()) {
            f << serialized;
            f.close();
            set_owner_only_file_permissions(".moecher_cookies.json");
        }
        std::ofstream f2("cookie_jar.json");
        if (f2.is_open()) {
            f2 << serialized;
            f2.close();
            set_owner_only_file_permissions("cookie_jar.json");
        }
    } catch (...) {}
}

// ════════════════════════════════════════════════════════════════════════════════
//  Universal Web Search API Configuration (Tavily, Brave, SearXNG, Serper, Google)
// ════════════════════════════════════════════════════════════════════════════════

inline std::mutex g_config_mutex;
inline std::string g_search_provider = "tavily"; // "tavily", "brave", "searxng", "serper", "google"
inline std::string g_tavily_api_key = "";
inline std::string g_brave_api_key = "";
inline std::string g_serper_api_key = "";
inline std::string g_searxng_url = "https://searx.be";
inline std::string g_google_search_api_key = "";
inline std::string g_google_search_cx = "";
inline bool g_fast_media_search = true;

// ── Hybrid External LLM Provider Configuration (Google Gemini, Claude, OpenAI) ──
inline std::string g_llm_provider = "local"; // "local", "google", "claude", "openai"
inline std::string g_google_auth_mode = "api_key"; // "api_key" or "gemini_cli"
inline std::string g_gemini_api_key = "";
inline std::string g_gemini_model = "gemini-3.8-flash";
inline std::string g_claude_api_key = "";
inline std::string g_claude_model = "claude-sonnet-4-20250514";
inline std::string g_openai_api_key = "";
inline std::string g_openai_model = "gpt-4o";
inline std::string g_openai_base_url = "https://api.openai.com/v1/chat/completions";
inline bool g_hybrid_local_zdb = true;

inline bool is_gemini_cli_runtime_installed() {
    namespace fs = std::filesystem;
#if defined(_WIN32) || defined(_WIN64)
    return fs::exists(".moecher_runtime/agy/agy.exe");
#else
    return fs::exists(".moecher_runtime/agy/agy");
#endif
}

inline bool is_gemini_cli_oauth_authenticated(std::string* out_email = nullptr) {
    if (out_email) out_email->clear();
    namespace fs = std::filesystem;
    bool has_token = false;

    // 1. Check Antigravity CLI state in USERPROFILE/.gemini/antigravity-cli or .gemini/antigravity
    const char* user_prof = std::getenv("USERPROFILE");
    if (!user_prof) user_prof = std::getenv("HOME");
    if (user_prof && strlen(user_prof) > 0) {
        fs::path up(user_prof);
        if (fs::exists(up / ".gemini" / "antigravity-cli" / "jetski_state.pbtxt") ||
            fs::exists(up / ".gemini" / "antigravity" / "antigravity_state.pbtxt")) {
            has_token = true;
        }
    }

    // 2. Also check sandboxed .moecher_runtime/home/.gemini/oauth_creds.json
    if (fs::exists(".moecher_runtime/home/.gemini/oauth_creds.json")) {
        try {
            std::ifstream f(".moecher_runtime/home/.gemini/oauth_creds.json");
            if (f.is_open()) {
                json j = json::parse(f);
                if ((j.contains("refresh_token") && j["refresh_token"].is_string() && !j["refresh_token"].get<std::string>().empty()) ||
                    (j.contains("access_token") && j["access_token"].is_string() && !j["access_token"].get<std::string>().empty())) {
                    has_token = true;
                }
            }
        } catch (...) {}
    }

    if (has_token && out_email) {
        try {
            std::ifstream af(".moecher_runtime/home/.gemini/google_accounts.json");
            if (af.is_open()) {
                json aj = json::parse(af);
                if (aj.contains("active") && aj["active"].is_string()) {
                    *out_email = aj["active"].get<std::string>();
                }
            }
        } catch (...) {}
        if (out_email->empty() && user_prof) {
            fs::path up(user_prof);
            if (fs::exists(up / ".gemini" / "google_accounts.json")) {
                try {
                    std::ifstream gaf(up / ".gemini" / "google_accounts.json");
                    if (gaf.is_open()) {
                        json gaj = json::parse(gaf);
                        if (gaj.contains("active") && gaj["active"].is_string()) {
                            *out_email = gaj["active"].get<std::string>();
                        }
                    }
                } catch (...) {}
            }
        }
        if (out_email->empty()) {
            *out_email = "Google AI Ultra (agy)";
        }
    }
    return has_token;
}

inline bool g_config_loaded = false;

inline void load_config_from_disk() {
    std::lock_guard<std::mutex> lock(g_config_mutex);
    if (g_config_loaded) return;
    g_config_loaded = true;

    // 1. Check environment variables
    const char* env_provider = std::getenv("SEARCH_PROVIDER");
    if (env_provider && strlen(env_provider) > 0) g_search_provider = env_provider;

    const char* env_tavily = std::getenv("TAVILY_API_KEY");
    if (env_tavily && strlen(env_tavily) > 0) g_tavily_api_key = env_tavily;

    const char* env_brave = std::getenv("BRAVE_API_KEY");
    if (env_brave && strlen(env_brave) > 0) g_brave_api_key = env_brave;

    const char* env_serper = std::getenv("SERPER_API_KEY");
    if (env_serper && strlen(env_serper) > 0) g_serper_api_key = env_serper;

    const char* env_searx = std::getenv("SEARXNG_URL");
    if (env_searx && strlen(env_searx) > 0) g_searxng_url = env_searx;

    const char* env_key = std::getenv("GOOGLE_SEARCH_API_KEY");
    if (!env_key) env_key = std::getenv("GOOGLE_API_KEY");
    if (env_key && strlen(env_key) > 0) g_google_search_api_key = env_key;

    const char* env_cx = std::getenv("GOOGLE_SEARCH_CX");
    if (!env_cx) env_cx = std::getenv("GOOGLE_CX");
    if (env_cx && strlen(env_cx) > 0) g_google_search_cx = env_cx;

    const char* env_gemini = std::getenv("GEMINI_API_KEY");
    if (!env_gemini) env_gemini = std::getenv("GOOGLE_GENAI_API_KEY");
    if (!env_gemini) env_gemini = std::getenv("GOOGLE_API_KEY");
    if (env_gemini && strlen(env_gemini) > 0) g_gemini_api_key = env_gemini;

    const char* env_claude = std::getenv("ANTHROPIC_API_KEY");
    if (!env_claude) env_claude = std::getenv("CLAUDE_API_KEY");
    if (env_claude && strlen(env_claude) > 0) g_claude_api_key = env_claude;

    const char* env_openai = std::getenv("OPENAI_API_KEY");
    if (env_openai && strlen(env_openai) > 0) g_openai_api_key = env_openai;

    // 2. Check config file .moecher_config.json
    try {
        std::ifstream f(".moecher_config.json");
        if (f.is_open()) {
            json j = json::parse(f);
            if (j.contains("search_provider") && j["search_provider"].is_string()) {
                g_search_provider = j["search_provider"].get<std::string>();
            }
            if (j.contains("tavily_api_key") && j["tavily_api_key"].is_string() && !j["tavily_api_key"].get<std::string>().empty()) {
                g_tavily_api_key = j["tavily_api_key"].get<std::string>();
            }
            if (j.contains("brave_api_key") && j["brave_api_key"].is_string() && !j["brave_api_key"].get<std::string>().empty()) {
                g_brave_api_key = j["brave_api_key"].get<std::string>();
            }
            if (j.contains("fast_media_search") && j["fast_media_search"].is_boolean()) {
                g_fast_media_search = j["fast_media_search"].get<bool>();
            }
            if (j.contains("serper_api_key") && j["serper_api_key"].is_string() && !j["serper_api_key"].get<std::string>().empty()) {
                g_serper_api_key = j["serper_api_key"].get<std::string>();
            }
            if (j.contains("searxng_url") && j["searxng_url"].is_string()) {
                g_searxng_url = j["searxng_url"].get<std::string>();
            }
            if (j.contains("google_search_api_key") && j["google_search_api_key"].is_string() && !j["google_search_api_key"].get<std::string>().empty()) {
                g_google_search_api_key = j["google_search_api_key"].get<std::string>();
            }
            if (j.contains("google_search_cx") && j["google_search_cx"].is_string() && !j["google_search_cx"].get<std::string>().empty()) {
                g_google_search_cx = j["google_search_cx"].get<std::string>();
            }
            if (j.contains("llm_provider") && j["llm_provider"].is_string()) {
                g_llm_provider = j["llm_provider"].get<std::string>();
            }
            if (j.contains("google_auth_mode") && j["google_auth_mode"].is_string() && !j["google_auth_mode"].get<std::string>().empty()) {
                g_google_auth_mode = j["google_auth_mode"].get<std::string>();
            }
            if (j.contains("gemini_api_key") && j["gemini_api_key"].is_string() && !j["gemini_api_key"].get<std::string>().empty()) {
                g_gemini_api_key = j["gemini_api_key"].get<std::string>();
            }
            if (j.contains("gemini_model") && j["gemini_model"].is_string() && !j["gemini_model"].get<std::string>().empty()) {
                g_gemini_model = j["gemini_model"].get<std::string>();
            }
            if (j.contains("claude_api_key") && j["claude_api_key"].is_string() && !j["claude_api_key"].get<std::string>().empty()) {
                g_claude_api_key = j["claude_api_key"].get<std::string>();
            }
            if (j.contains("claude_model") && j["claude_model"].is_string() && !j["claude_model"].get<std::string>().empty()) {
                g_claude_model = j["claude_model"].get<std::string>();
            }
            if (j.contains("openai_api_key") && j["openai_api_key"].is_string() && !j["openai_api_key"].get<std::string>().empty()) {
                g_openai_api_key = j["openai_api_key"].get<std::string>();
            }
            if (j.contains("openai_model") && j["openai_model"].is_string() && !j["openai_model"].get<std::string>().empty()) {
                g_openai_model = j["openai_model"].get<std::string>();
            }
            if (j.contains("openai_base_url") && j["openai_base_url"].is_string() && !j["openai_base_url"].get<std::string>().empty()) {
                g_openai_base_url = j["openai_base_url"].get<std::string>();
            }
            if (j.contains("hybrid_local_zdb") && j["hybrid_local_zdb"].is_boolean()) {
                g_hybrid_local_zdb = j["hybrid_local_zdb"].get<bool>();
            }
            if (j.contains("authorized_paths") && j["authorized_paths"].is_array()) {
                std::lock_guard<std::mutex> ap_lock(g_auth_paths_mutex);
                g_persistent_authorized_paths.clear();
                for (const auto& item : j["authorized_paths"]) {
                    if (item.is_string()) {
                        std::string raw_ap = item.get<std::string>();
                        if (!raw_ap.empty() && raw_ap != "*") {
                            std::error_code ec;
                            std::filesystem::path cp = std::filesystem::canonical(raw_ap, ec);
                            if (!ec && cp != cp.root_path()) {
                                std::string cs = cp.lexically_normal().string();
                                if (std::find(g_persistent_authorized_paths.begin(), g_persistent_authorized_paths.end(), cs) == g_persistent_authorized_paths.end()) {
                                    g_persistent_authorized_paths.push_back(cs);
                                }
                            }
                        }
                    }
                }
            }
        }
    } catch (...) {}
}

inline void save_config_to_disk() {
    std::lock_guard<std::mutex> lock(g_config_mutex);
    try {
        json j = json::object();
        std::ifstream rf(".moecher_config.json");
        if (rf.is_open()) {
            try { j = json::parse(rf); } catch (...) {}
            rf.close();
        }
        j["search_provider"] = g_search_provider;
        j["tavily_api_key"] = g_tavily_api_key;
        j["brave_api_key"] = g_brave_api_key;
        j["serper_api_key"] = g_serper_api_key;
        j["searxng_url"] = g_searxng_url;
        j["google_search_api_key"] = g_google_search_api_key;
        j["google_search_cx"] = g_google_search_cx;
        j["fast_media_search"] = g_fast_media_search;
        j["llm_provider"] = g_llm_provider;
        j["google_auth_mode"] = g_google_auth_mode;
        j["gemini_api_key"] = g_gemini_api_key;
        j["gemini_model"] = g_gemini_model;
        j["claude_api_key"] = g_claude_api_key;
        j["claude_model"] = g_claude_model;
        j["openai_api_key"] = g_openai_api_key;
        j["openai_model"] = g_openai_model;
        j["openai_base_url"] = g_openai_base_url;
        j["hybrid_local_zdb"] = g_hybrid_local_zdb;
        {
            std::lock_guard<std::mutex> ap_lock(g_auth_paths_mutex);
            j["authorized_paths"] = g_persistent_authorized_paths;
        }
        std::ofstream wf(".moecher_config.json");
        if (wf.is_open()) {
            wf << j.dump(2);
            wf.close();
            set_owner_only_file_permissions(".moecher_config.json");
        }
    } catch (...) {}
}

inline std::string mask_secret_key(const std::string& k) {
    if (k.empty()) return "";
    // UTF-8 bullet "••••••••" (\xE2\x80\xA2 repeated 8 times)
    static const std::string kBullets = "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2";
    if (k.size() <= 8) return kBullets;
    return kBullets + k.substr(k.size() - 4);
}

inline bool is_masked_secret_placeholder(const std::string& candidate, const std::string& current_secret = "") {
    if (candidate.empty()) return true;
    if (candidate == "****" || candidate.rfind("****", 0) == 0) return true;
    // UTF-8 bullet prefix "•" (\xE2\x80\xA2)
    if (candidate.rfind("\xE2\x80\xA2\xE2\x80\xA2", 0) == 0) return true;
    if (!current_secret.empty() && candidate == mask_secret_key(current_secret)) return true;
    if (!current_secret.empty() && current_secret.size() > 8 &&
        candidate == (current_secret.substr(0, 4) + "..." + current_secret.substr(current_secret.size() - 4))) {
        return true;
    }
    return false;
}

inline void apply_incoming_secret_key(std::string& target, const std::string& incoming) {
    if (incoming == "__CLEAR__") {
        target.clear();
        return;
    }
    if (!incoming.empty() && !is_masked_secret_placeholder(incoming, target)) {
        target = incoming;
    }
}

inline void set_llm_provider_settings(const json& body) {
    load_config_from_disk();
    {
        std::lock_guard<std::mutex> lock(g_config_mutex);
        std::string p_val = "";
        if (body.contains("llm_provider") && body["llm_provider"].is_string()) {
            p_val = body["llm_provider"].get<std::string>();
        } else if (body.contains("active_provider") && body["active_provider"].is_string()) {
            p_val = body["active_provider"].get<std::string>();
        }
        if (!p_val.empty()) {
            if (p_val == "anthropic") p_val = "claude";
            if (p_val == "gemini") p_val = "google";
            g_llm_provider = p_val;
        }
        if (body.contains("google_auth_mode") && body["google_auth_mode"].is_string()) {
            std::string mode = body["google_auth_mode"].get<std::string>();
            if (mode == "api_key" || mode == "gemini_cli") {
                g_google_auth_mode = mode;
            }
        }
        if (body.contains("gemini_api_key") && body["gemini_api_key"].is_string()) {
            apply_incoming_secret_key(g_gemini_api_key, body["gemini_api_key"].get<std::string>());
        }
        if (body.contains("gemini_model") && body["gemini_model"].is_string() && !body["gemini_model"].get<std::string>().empty()) {
            g_gemini_model = body["gemini_model"].get<std::string>();
        }
        if (body.contains("claude_api_key") && body["claude_api_key"].is_string()) {
            apply_incoming_secret_key(g_claude_api_key, body["claude_api_key"].get<std::string>());
        }
        if (body.contains("claude_model") && body["claude_model"].is_string() && !body["claude_model"].get<std::string>().empty()) {
            g_claude_model = body["claude_model"].get<std::string>();
        }
        if (body.contains("openai_api_key") && body["openai_api_key"].is_string()) {
            apply_incoming_secret_key(g_openai_api_key, body["openai_api_key"].get<std::string>());
        }
        if (body.contains("openai_model") && body["openai_model"].is_string() && !body["openai_model"].get<std::string>().empty()) {
            g_openai_model = body["openai_model"].get<std::string>();
        }
        if (body.contains("openai_base_url") && body["openai_base_url"].is_string() && !body["openai_base_url"].get<std::string>().empty()) {
            g_openai_base_url = body["openai_base_url"].get<std::string>();
        }
        if (body.contains("hybrid_local_zdb") && body["hybrid_local_zdb"].is_boolean()) {
            g_hybrid_local_zdb = body["hybrid_local_zdb"].get<bool>();
        }
    }
    save_config_to_disk();
}

inline json get_llm_provider_settings() {
    load_config_from_disk();
    std::lock_guard<std::mutex> lock(g_config_mutex);
    json j;
    std::string active = g_llm_provider.empty() ? "local" : g_llm_provider;
    std::string auth_mode = g_google_auth_mode.empty() ? "api_key" : g_google_auth_mode;
    std::string cli_email;
    bool cli_installed = is_gemini_cli_runtime_installed();
    bool cli_authed = is_gemini_cli_oauth_authenticated(&cli_email);

    j["llm_provider"] = active;
    j["active_provider"] = active;
    j["google_auth_mode"] = auth_mode;
    j["gemini_cli_installed"] = cli_installed;
    j["gemini_cli_authenticated"] = cli_authed;
    j["gemini_cli_email"] = cli_email;
    // Never return cleartext API keys over HTTP; return masked preview + boolean status only
    j["gemini_api_key"] = "";
    j["gemini_configured"] = (auth_mode == "gemini_cli") ? cli_authed : (!g_gemini_api_key.empty());
    j["gemini_api_key_set"] = !g_gemini_api_key.empty();
    j["gemini_api_key_masked"] = mask_secret_key(g_gemini_api_key);
    j["gemini_model"] = g_gemini_model.empty() ? "gemini-3.8-flash" : g_gemini_model;
    j["claude_api_key"] = "";
    j["claude_configured"] = !g_claude_api_key.empty();
    j["claude_api_key_set"] = !g_claude_api_key.empty();
    j["claude_api_key_masked"] = mask_secret_key(g_claude_api_key);
    j["claude_model"] = g_claude_model.empty() ? "claude-sonnet-4-20250514" : g_claude_model;
    j["openai_api_key"] = "";
    j["openai_configured"] = !g_openai_api_key.empty();
    j["openai_api_key_set"] = !g_openai_api_key.empty();
    j["openai_api_key_masked"] = mask_secret_key(g_openai_api_key);
    j["openai_model"] = g_openai_model.empty() ? "gpt-4o" : g_openai_model;
    j["openai_base_url"] = g_openai_base_url.empty() ? "https://api.openai.com/v1/chat/completions" : g_openai_base_url;
    j["hybrid_local_zdb"] = g_hybrid_local_zdb;
    return j;
}

inline void set_search_settings(
    const std::string& provider,
    const std::string& tavily_key,
    const std::string& brave_key,
    const std::string& serper_key,
    const std::string& searxng_url,
    const std::string& google_key,
    const std::string& google_cx,
    int fast_media = -1
) {
    load_config_from_disk();
    {
        std::lock_guard<std::mutex> lock(g_config_mutex);
        if (!provider.empty()) g_search_provider = provider;
        apply_incoming_secret_key(g_tavily_api_key, tavily_key);
        apply_incoming_secret_key(g_brave_api_key, brave_key);
        apply_incoming_secret_key(g_serper_api_key, serper_key);
        if (!searxng_url.empty()) g_searxng_url = searxng_url;
        apply_incoming_secret_key(g_google_search_api_key, google_key);
        if (!google_cx.empty()) g_google_search_cx = google_cx;
        if (fast_media != -1) g_fast_media_search = (fast_media != 0);
    }
    save_config_to_disk();
}

inline json get_search_settings() {
    load_config_from_disk();
    std::lock_guard<std::mutex> lock(g_config_mutex);
    json j;
    j["provider"] = g_search_provider;
    j["search_provider"] = g_search_provider;
    // Never return cleartext API keys over HTTP; return masked preview + boolean status only
    j["tavily_api_key"] = "";
    j["tavily_api_key_set"] = !g_tavily_api_key.empty();
    j["tavily_api_key_masked"] = mask_secret_key(g_tavily_api_key);
    j["brave_api_key"] = "";
    j["brave_api_key_set"] = !g_brave_api_key.empty();
    j["brave_api_key_masked"] = mask_secret_key(g_brave_api_key);
    j["serper_api_key"] = "";
    j["serper_api_key_set"] = !g_serper_api_key.empty();
    j["serper_api_key_masked"] = mask_secret_key(g_serper_api_key);
    j["searxng_url"] = g_searxng_url.empty() ? "https://searx.be" : g_searxng_url;
    j["google_search_api_key"] = "";
    j["google_search_api_key_set"] = !g_google_search_api_key.empty();
    j["google_search_api_key_masked"] = mask_secret_key(g_google_search_api_key);
    j["google_search_cx"] = g_google_search_cx;
    j["fast_media_search"] = g_fast_media_search;
    
    // Status indicator
    bool is_ready = false;
    if (g_search_provider == "tavily") is_ready = !g_tavily_api_key.empty();
    else if (g_search_provider == "brave") is_ready = !g_brave_api_key.empty();
    else if (g_search_provider == "serper") is_ready = !g_serper_api_key.empty();
    else if (g_search_provider == "searxng") is_ready = true; // No key needed!
    else if (g_search_provider == "google") is_ready = !g_google_search_api_key.empty() && !g_google_search_cx.empty();
    j["configured"] = is_ready;
    return j;
}

inline void set_google_search_credentials(const std::string& key, const std::string& cx) {
    {
        std::lock_guard<std::mutex> lock(g_config_mutex);
        if (!key.empty()) g_google_search_api_key = key;
        if (!cx.empty()) g_google_search_cx = cx;
    }
    save_config_to_disk();
}

inline std::pair<std::string, std::string> get_google_search_credentials() {
    load_config_from_disk();
    std::lock_guard<std::mutex> lock(g_config_mutex);
    return { g_google_search_api_key, g_google_search_cx };
}

inline void ensure_cookie_jar_loaded() {
    std::lock_guard<std::mutex> lock(g_cookie_mutex);
    if (g_cookie_jar_loaded) return;
    g_cookie_jar_loaded = true;

    // Default consent cookies for Google Search / YouTube to avoid bot/consent walls
    static const std::vector<std::string> google_domains = {
        "google.com", "google.it", "google.be", "google.co.uk", "google.de", "google.fr", "google.es", "youtube.com"
    };
    for (const auto& gd : google_domains) {
        g_cookie_jar[gd]["SOCS"] = "CAESHAgBEhJnd3NfMjAyNDA4MjAtMF9SQzIaAmVuIAEaBgiA_L20Bg";
        g_cookie_jar[gd]["CONSENT"] = "PENDING+999";
    }

    auto load_from_file = [](const std::string& filename) {
        try {
            std::ifstream f(filename);
            if (f.is_open()) {
                json j = json::parse(f);
                if (j.is_object()) {
                    for (auto it = j.begin(); it != j.end(); ++it) {
                        if (it.value().is_object()) {
                            for (auto cit = it.value().begin(); cit != it.value().end(); ++cit) {
                                if (cit.value().is_string()) {
                                    g_cookie_jar[it.key()][cit.key()] = cit.value().get<std::string>();
                                }
                            }
                        }
                    }
                }
            }
        } catch (...) {}
    };

    load_from_file(".moecher_cookies.json");
    load_from_file("cookie_jar.json");
}

inline void store_cookie(const std::string& domain, const std::string& name, const std::string& value) {
    if (domain.empty() || name.empty()) return;
    ensure_cookie_jar_loaded();
    std::string nd = normalize_domain(domain);
    {
        std::lock_guard<std::mutex> lock(g_cookie_mutex);
        g_cookie_jar[nd][name] = value;
    }
    save_cookie_jar_to_disk();
}

inline void parse_and_store_set_cookie_header(const std::string& target_url, const std::string& set_cookie_str) {
    if (set_cookie_str.empty()) return;
    ensure_cookie_jar_loaded();

    std::string host = "";
    if (!target_url.empty()) {
        size_t scheme_pos = target_url.find("://");
        if (scheme_pos != std::string::npos) {
            size_t host_start = scheme_pos + 3;
            size_t slash_pos = target_url.find('/', host_start);
            host = (slash_pos != std::string::npos) ? target_url.substr(host_start, slash_pos - host_start) : target_url.substr(host_start);
        } else {
            size_t slash_pos = target_url.find('/');
            host = (slash_pos != std::string::npos) ? target_url.substr(0, slash_pos) : target_url;
        }
    }
    host = normalize_domain(host);

    std::istringstream stream(set_cookie_str);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        bool is_set_cookie = false;
        if (line.rfind("Set-Cookie:", 0) == 0 || line.rfind("set-cookie:", 0) == 0) {
            line = line.substr(11);
            is_set_cookie = true;
        } else if (line.rfind("Cookie:", 0) == 0 || line.rfind("cookie:", 0) == 0) {
            line = line.substr(7);
        }

        while (!line.empty() && line.front() == ' ') line.erase(0, 1);
        if (line.empty()) continue;

        if (is_set_cookie || line.find("domain=") != std::string::npos || line.find("Domain=") != std::string::npos ||
            line.find("path=") != std::string::npos || line.find("Path=") != std::string::npos ||
            line.find("expires=") != std::string::npos || line.find("Expires=") != std::string::npos) {
            // Set-Cookie single header format with attributes
            size_t first_semi = line.find(';');
            std::string name_value = (first_semi != std::string::npos) ? line.substr(0, first_semi) : line;
            size_t eq = name_value.find('=');
            if (eq == std::string::npos) continue;

            std::string name = name_value.substr(0, eq);
            std::string value = name_value.substr(eq + 1);
            while (!name.empty() && (name.front() == ' ' || name.front() == '\t')) name.erase(0, 1);
            while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.pop_back();

            std::string domain = host;
            if (first_semi != std::string::npos) {
                std::string attrs = line.substr(first_semi + 1);
                std::string lower_attrs = attrs;
                for (auto& c : lower_attrs) c = (char)tolower((unsigned char)c);
                size_t d_pos = lower_attrs.find("domain=");
                if (d_pos != std::string::npos) {
                    size_t d_start = d_pos + 7;
                    size_t d_end = attrs.find(';', d_start);
                    domain = (d_end != std::string::npos) ? attrs.substr(d_start, d_end - d_start) : attrs.substr(d_start);
                    while (!domain.empty() && (domain.front() == ' ' || domain.front() == '.' || domain.front() == '\t')) domain.erase(0, 1);
                    while (!domain.empty() && (domain.back() == ' ' || domain.back() == '\t')) domain.pop_back();
                }
            }
            if (!domain.empty() && !name.empty()) {
                store_cookie(domain, name, value);
            }
        } else {
            // Standard Cookie header format: key1=val1; key2=val2; ...
            std::istringstream semi_stream(line);
            std::string pair_token;
            while (std::getline(semi_stream, pair_token, ';')) {
                while (!pair_token.empty() && (pair_token.front() == ' ' || pair_token.front() == '\t')) pair_token.erase(0, 1);
                while (!pair_token.empty() && (pair_token.back() == ' ' || pair_token.back() == '\t')) pair_token.pop_back();
                if (pair_token.empty()) continue;

                size_t eq = pair_token.find('=');
                if (eq == std::string::npos) continue;

                std::string k = pair_token.substr(0, eq);
                std::string v = pair_token.substr(eq + 1);
                while (!k.empty() && (k.front() == ' ' || k.front() == '\t')) k.erase(0, 1);
                while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();

                std::string lk = k;
                for (auto& c : lk) c = (char)tolower((unsigned char)c);
                if (lk == "path" || lk == "domain" || lk == "expires" || lk == "max-age" || lk == "samesite" || lk == "secure" || lk == "httponly" || lk == "priority") {
                    continue;
                }
                if (!host.empty() && !k.empty()) {
                    store_cookie(host, k, v);
                }
            }
        }
    }
}

inline std::string get_cookies_for_url(const std::string& url) {
    ensure_cookie_jar_loaded();
    std::string host = "";
    size_t scheme_pos = url.find("://");
    if (scheme_pos != std::string::npos) {
        size_t host_start = scheme_pos + 3;
        size_t slash_pos = url.find('/', host_start);
        host = (slash_pos != std::string::npos) ? url.substr(host_start, slash_pos - host_start) : url.substr(host_start);
    } else {
        size_t slash_pos = url.find('/');
        host = (slash_pos != std::string::npos) ? url.substr(0, slash_pos) : url;
    }
    host = normalize_domain(host);

    std::lock_guard<std::mutex> lock(g_cookie_mutex);
    std::unordered_map<std::string, std::string> matched_cookies;

    for (const auto& kv : g_cookie_jar) {
        const std::string& domain = kv.first;
        if (domain.empty()) continue;
        if (host == domain || (host.size() > domain.size() && host.compare(host.size() - domain.size(), domain.size(), domain) == 0 && host[host.size() - domain.size() - 1] == '.')) {
            for (const auto& ckv : kv.second) {
                matched_cookies[ckv.first] = ckv.second;
            }
        }
    }

    std::string cookie_header;
    for (const auto& kv : matched_cookies) {
        if (!cookie_header.empty()) cookie_header += "; ";
        cookie_header += kv.first + "=" + kv.second;
    }

    if ((host.find("google.") != std::string::npos || host.find("youtube.com") != std::string::npos) && matched_cookies.find("SOCS") == matched_cookies.end()) {
        if (!cookie_header.empty()) cookie_header += "; ";
        cookie_header += "SOCS=CAESHAgBEhJnd3NfMjAyNDA4MjAtMF9SQzIaAmVuIAEaBgiA_L20Bg; CONSENT=PENDING+999; 1P_JAR=2024-09-08-15";
    }

    return cookie_header;
}

inline void set_client_browser_context(const std::string& ua, const std::string& lang = "", const std::string& sec_ch_ua = "", const std::string& sec_ch_ua_mobile = "", const std::string& sec_ch_ua_platform = "", const std::string& raw_cookies = "") {
    if (!ua.empty()) g_client_user_agent = ua;
    if (!lang.empty()) g_client_accept_language = lang;
    if (!sec_ch_ua.empty()) g_client_sec_ch_ua = sec_ch_ua;
    if (!sec_ch_ua_mobile.empty()) g_client_sec_ch_ua_mobile = sec_ch_ua_mobile;
    if (!sec_ch_ua_platform.empty()) g_client_sec_ch_ua_platform = sec_ch_ua_platform;
    if (!raw_cookies.empty()) {
        parse_and_store_set_cookie_header("", raw_cookies);
    }
}

inline std::string get_client_user_agent() {
    return g_client_user_agent;
}

inline std::string get_client_accept_language() {
    return g_client_accept_language;
}


// ════════════════════════════════════════════════════════════════════════════════
//  HTML-to-Text Stripper (Cross-Platform)
// ════════════════════════════════════════════════════════════════════════════════

inline std::string strip_html_to_text(const std::string& html, size_t max_chars = 4000) {
    std::string text;
    text.reserve(std::min(html.size(), max_chars * 2));

    bool in_tag = false;
    bool in_script = false;
    bool in_style = false;
    std::string current_tag;

    for (size_t i = 0; i < html.size() && text.size() < max_chars; ++i) {
        char c = html[i];

        if (c == '<') {
            in_tag = true;
            current_tag.clear();
            continue;
        }

        if (in_tag) {
            if (c == '>') {
                in_tag = false;
                std::string lower_tag = current_tag;
                std::transform(lower_tag.begin(), lower_tag.end(), lower_tag.begin(),
                               [](unsigned char ch) { return (char)::tolower(ch); });

                if (lower_tag == "script" || lower_tag.rfind("script ", 0) == 0) {
                    in_script = true;
                } else if (lower_tag == "/script") {
                    in_script = false;
                } else if (lower_tag == "style" || lower_tag.rfind("style ", 0) == 0) {
                    in_style = true;
                } else if (lower_tag == "/style") {
                    in_style = false;
                } else if (lower_tag == "p" || lower_tag == "br" || lower_tag == "div" ||
                           lower_tag == "h1" || lower_tag == "h2" || lower_tag == "h3" ||
                           lower_tag == "li" || lower_tag == "tr") {
                    if (!text.empty() && text.back() != '\n') {
                        text.push_back('\n');
                    }
                }
            } else {
                current_tag.push_back(c);
            }
            continue;
        }

        if (in_script || in_style) {
            continue;
        }

        // Entity replacement
        if (c == '&') {
            if (html.compare(i, 4, "&lt;") == 0) { text.push_back('<'); i += 3; continue; }
            if (html.compare(i, 4, "&gt;") == 0) { text.push_back('>'); i += 3; continue; }
            if (html.compare(i, 5, "&amp;") == 0) { text.push_back('&'); i += 4; continue; }
            if (html.compare(i, 6, "&quot;") == 0) { text.push_back('"'); i += 5; continue; }
            if (html.compare(i, 6, "&nbsp;") == 0) { text.push_back(' '); i += 5; continue; }
        }

        if (c == '\r') continue;

        if (std::isspace((unsigned char)c)) {
            if (c == '\n') {
                if (!text.empty() && text.back() != '\n') {
                    text.push_back('\n');
                }
            } else {
                if (!text.empty() && text.back() != ' ' && text.back() != '\n') {
                    text.push_back(' ');
                }
            }
        } else {
            text.push_back(c);
        }
    }

    // Trim trailing whitespace
    while (!text.empty() && std::isspace((unsigned char)text.back())) {
        text.pop_back();
    }

    return text;
}

// ════════════════════════════════════════════════════════════════════════════════
//  System Command Execution & Security Guardrails (Cross-Platform)
// ════════════════════════════════════════════════════════════════════════════════

inline bool is_dangerous_command(const std::string& cmd, std::string& reason) {
    std::string lower = cmd;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return (char)::tolower(c); });

    auto contains_word = [&](const std::string& word) -> bool {
        size_t pos = 0;
        while ((pos = lower.find(word, pos)) != std::string::npos) {
            bool start_bound = (pos == 0 || (!std::isalnum((unsigned char)lower[pos - 1]) && lower[pos - 1] != '_' && lower[pos - 1] != '-'));
            size_t end_idx = pos + word.size();
            bool end_bound = (end_idx >= lower.size() || (!std::isalnum((unsigned char)lower[end_idx]) && lower[end_idx] != '_' && lower[end_idx] != '-'));
            if (start_bound && end_bound) return true;
            pos += word.size();
        }
        return false;
    };

    // Destructive disk / formatting
    if (contains_word("format") || contains_word("diskpart") || contains_word("fdisk") || contains_word("mkfs") || contains_word("dd")) {
        reason = "Disk partitioning or formatting commands are blocked by security policy.";
        return true;
    }

    // File deletion / directory destruction
    if (contains_word("shred") || contains_word("wipe")) {
        reason = "File shredding/wiping commands are blocked by security policy.";
        return true;
    }
    if (contains_word("del") || contains_word("erase") || contains_word("rmdir") || contains_word("rd") ||
        contains_word("rm") || contains_word("unlink") ||
        contains_word("remove-item") || contains_word("clear-content")) {
        if (!g_allow_file_write) {
            reason = "File or directory deletion commands are blocked in read-only mode.";
            return true;
        }
        // When workspace file writing is enabled, allow cleaning up relative or /tmp subdirectories
        // while strictly blocking parent traversal (..), home/root/system paths, or broad wildcards.
        bool has_unsafe_target =
            lower.find("..") != std::string::npos ||
            lower.find("~") != std::string::npos ||
            lower.find("$home") != std::string::npos ||
            lower.find("%userprofile%") != std::string::npos ||
            lower.find("%systemroot%") != std::string::npos ||
            lower.find("%windir%") != std::string::npos ||
            lower.find("c:\\") != std::string::npos ||
            lower.find("c:/") != std::string::npos ||
            lower.find("/etc") != std::string::npos ||
            lower.find("/usr") != std::string::npos ||
            lower.find("/var") != std::string::npos ||
            lower.find("/bin") != std::string::npos ||
            lower.find("/sbin") != std::string::npos ||
            lower.find("/home") != std::string::npos ||
            lower.find("/root") != std::string::npos ||
            lower.find(" *") != std::string::npos ||
            lower.find("/*") != std::string::npos ||
            lower.find("\\*") != std::string::npos ||
            lower.find(" / ") != std::string::npos ||
            (lower.size() >= 2 && lower.substr(lower.size() - 2) == " /");
        if (has_unsafe_target) {
            reason = "File or directory deletion outside the workspace or using wildcards/traversal is blocked by security policy.";
            return true;
        }
    }

    // System power / reboot
    if (contains_word("shutdown") || contains_word("reboot") || contains_word("poweroff") ||
        contains_word("stop-computer") || contains_word("restart-computer")) {
        reason = "System shutdown and reboot commands are blocked by security policy.";
        return true;
    }

    // Registry / account / security modification
    if (lower.find("reg add") != std::string::npos || lower.find("reg delete") != std::string::npos ||
        lower.find("net user") != std::string::npos || lower.find("net localgroup") != std::string::npos ||
        contains_word("takeown") || contains_word("icacls") || contains_word("bcdedit")) {
        reason = "System registry, user accounts, and security policy modifications are blocked.";
        return true;
    }

    return false;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Workspace Directory & Dedicated File Operations (Cross-Platform)
// ════════════════════════════════════════════════════════════════════════════════

namespace fs = std::filesystem;

inline std::string normalize_path_for_prefix_match(std::string s) {
#if defined(_WIN32) || defined(_WIN64)
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)::tolower(c); });
#endif
    std::replace(s.begin(), s.end(), '\\', '/');
    while (s.size() > 1 && s.back() == '/') {
        if (s.size() == 3 && s[1] == ':') break; // preserve "c:/"
        s.pop_back();
    }
    return s;
}

inline bool is_path_within_or_equal_dir(const std::string& candidate_norm, const std::string& base_norm, bool base_is_dir) {
    if (candidate_norm == base_norm) return true;
    if (!base_is_dir) return false;
    if (candidate_norm.size() > base_norm.size() && candidate_norm.rfind(base_norm, 0) == 0) {
        if (base_norm.back() == '/' || candidate_norm[base_norm.size()] == '/') {
            return true;
        }
    }
    return false;
}

inline bool is_forbidden_external_auth_target(const fs::path& canon_path, std::string& reason) {
    if (canon_path.empty() || canon_path == canon_path.root_path()) {
        reason = "Authorizing a filesystem root directory is forbidden by security policy.";
        return true;
    }
    std::string norm = normalize_path_for_prefix_match(canon_path.string());
    static const char* kBlockedSystemPrefixes[] = {
        "c:/windows", "c:/program files/windows defender",
        "/etc", "/proc", "/sys", "/dev", "/boot", "/root", "/var/run"
    };
    for (const char* bp : kBlockedSystemPrefixes) {
        std::string b(bp);
        if (norm == b || (norm.size() > b.size() && norm.rfind(b, 0) == 0 && norm[b.size()] == '/')) {
            reason = "Authorizing critical OS system directory '" + canon_path.string() + "' is forbidden.";
            return true;
        }
    }
    for (const auto& comp : canon_path) {
        std::string part = comp.string();
        std::transform(part.begin(), part.end(), part.begin(), [](unsigned char c) { return (char)::tolower(c); });
        if (part == ".env" || part.rfind(".env.", 0) == 0 || part == ".ssh" || part == ".aws" ||
            part == ".moecher_config.json" || part == ".moecher_cookies.json" ||
            part == "cookie_jar.json" || part == "mcp_servers.json" || part == "server_config.json" ||
            part == "oauth_creds.json") {
            reason = "Authorizing credential or server configuration file '" + part + "' is forbidden.";
            return true;
        }
    }
    return false;
}

inline std::vector<std::string> get_server_authorized_paths() {
    load_config_from_disk();
    std::lock_guard<std::mutex> lock(g_auth_paths_mutex);
    std::vector<std::string> combined = g_persistent_authorized_paths;
    for (const auto& sp : g_session_authorized_paths) {
        if (std::find(combined.begin(), combined.end(), sp) == combined.end()) {
            combined.push_back(sp);
        }
    }
    return combined;
}

inline bool authorize_external_path(const std::string& raw_path, bool persist, std::string& out_canonical, std::string& err_msg) {
    load_config_from_disk();
    std::string trimmed = raw_path;
    while (!trimmed.empty() && std::isspace((unsigned char)trimmed.front())) trimmed.erase(0, 1);
    while (!trimmed.empty() && std::isspace((unsigned char)trimmed.back())) trimmed.pop_back();
    if (trimmed.empty() || trimmed == "*") {
        err_msg = "Wildcard or empty external path authorization is forbidden.";
        return false;
    }
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(trimmed), ec);
    if (ec) {
        err_msg = "Invalid path syntax: " + trimmed;
        return false;
    }
    fs::path canon;
    if (fs::exists(p, ec)) {
        canon = fs::canonical(p, ec);
    } else if (p.has_parent_path() && fs::exists(p.parent_path(), ec)) {
        canon = fs::canonical(p.parent_path(), ec) / p.filename();
    } else {
        err_msg = "Target path does not exist on disk: " + trimmed;
        return false;
    }
    if (ec || canon.empty()) {
        err_msg = "Failed to canonicalize path: " + trimmed;
        return false;
    }
    canon = canon.lexically_normal();
    if (is_forbidden_external_auth_target(canon, err_msg)) {
        return false;
    }
    out_canonical = canon.string();
    {
        std::lock_guard<std::mutex> lock(g_auth_paths_mutex);
        if (persist) {
            if (std::find(g_persistent_authorized_paths.begin(), g_persistent_authorized_paths.end(), out_canonical) == g_persistent_authorized_paths.end()) {
                g_persistent_authorized_paths.push_back(out_canonical);
            }
        } else {
            if (std::find(g_session_authorized_paths.begin(), g_session_authorized_paths.end(), out_canonical) == g_session_authorized_paths.end()) {
                g_session_authorized_paths.push_back(out_canonical);
            }
        }
    }
    if (persist) {
        save_config_to_disk();
    }
    return true;
}

inline bool revoke_external_path(const std::string& raw_path) {
    load_config_from_disk();
    std::string raw_norm = normalize_path_for_prefix_match(raw_path);
    std::string canon_norm = raw_norm;
    std::error_code ec;
    if (fs::exists(raw_path, ec)) {
        fs::path cp = fs::canonical(raw_path, ec);
        if (!ec) canon_norm = normalize_path_for_prefix_match(cp.lexically_normal().string());
    }
    bool removed = false;
    {
        std::lock_guard<std::mutex> lock(g_auth_paths_mutex);
        auto match_rm = [&](const std::string& item) {
            std::string inorm = normalize_path_for_prefix_match(item);
            return inorm == raw_norm || inorm == canon_norm || item == raw_path;
        };
        auto it1 = std::remove_if(g_session_authorized_paths.begin(), g_session_authorized_paths.end(), match_rm);
        if (it1 != g_session_authorized_paths.end()) {
            g_session_authorized_paths.erase(it1, g_session_authorized_paths.end());
            removed = true;
        }
        auto it2 = std::remove_if(g_persistent_authorized_paths.begin(), g_persistent_authorized_paths.end(), match_rm);
        if (it2 != g_persistent_authorized_paths.end()) {
            g_persistent_authorized_paths.erase(it2, g_persistent_authorized_paths.end());
            removed = true;
        }
    }
    if (removed) {
        save_config_to_disk();
    }
    return removed;
}

inline bool is_canonical_path_in_server_authorized_list(const fs::path& final_path) {
    if (g_unsafe_no_workspace_boundary) return true;
    std::vector<std::string> allowed = get_server_authorized_paths();
    if (allowed.empty()) return false;
    std::string cand_norm = normalize_path_for_prefix_match(final_path.string());
    std::error_code ec;
    for (const auto& ap : allowed) {
        if (ap.empty() || ap == "*") continue;
        std::string ap_norm = normalize_path_for_prefix_match(ap);
        bool ap_is_dir = fs::is_directory(fs::path(ap), ec);
        if (is_path_within_or_equal_dir(cand_norm, ap_norm, ap_is_dir)) {
            return true;
        }
    }
    return false;
}

inline std::string get_workspace_directory() {
    try {
        fs::path ws = g_workspace_root.empty() ? (fs::current_path() / "workspace") : fs::path(g_workspace_root);
        if (!fs::exists(ws)) {
            std::error_code ec;
            fs::create_directories(ws, ec);
        }
        return fs::canonical(ws).lexically_normal().string();
    } catch (...) {
        return g_workspace_root.empty() ? "./workspace" : g_workspace_root;
    }
}

inline bool validate_workspace_path(const std::string& raw_path, bool is_write, fs::path& out_safe_path, std::string& err_msg, const std::string& override_workspace_root = "") {
    if (raw_path.empty()) {
        err_msg = "[Security Error: Empty file path provided]";
        return false;
    }

    if (is_write && !g_allow_file_write) {
        err_msg = "[Security Error: File write/edit operations are disabled. Launch server with --allow-file-write to permit modifications in workspace.]";
        return false;
    }

    try {
        bool allow_server_authorized_external = (override_workspace_root == "*");
        std::string ws_target_str = (!override_workspace_root.empty() && !allow_server_authorized_external) ? override_workspace_root : g_workspace_root;
        fs::path ws_root = ws_target_str.empty() ? (fs::current_path() / "workspace") : fs::path(ws_target_str);
        if (!fs::exists(ws_root)) {
            std::error_code ec;
            fs::create_directories(ws_root, ec);
        }
        fs::path root = fs::canonical(ws_root).lexically_normal();

        std::string norm_raw = raw_path;
#if defined(_WIN32) || defined(_WIN64)
        if (norm_raw == "/tmp" || norm_raw == "\\tmp") {
            norm_raw = root.string();
        } else if (norm_raw.rfind("/tmp/", 0) == 0 || norm_raw.rfind("\\tmp\\", 0) == 0) {
            norm_raw = (root / norm_raw.substr(5)).string();
        }
#endif

        fs::path p(norm_raw);
        fs::path candidate;
        if (p.is_relative()) {
            candidate = fs::absolute(root / p).lexically_normal();
        } else {
            candidate = fs::absolute(p).lexically_normal();
        }

        fs::path final_path;
        if (fs::exists(candidate)) {
            final_path = fs::canonical(candidate).lexically_normal();
        } else if (candidate.has_parent_path() && fs::exists(candidate.parent_path())) {
            final_path = (fs::canonical(candidate.parent_path()) / candidate.filename()).lexically_normal();
        } else {
            final_path = candidate.lexically_normal();
        }

        // 1. Strict credential & sensitive file pattern blocking
        for (const auto& comp : final_path) {
            std::string part = comp.string();
            std::string part_lower = part;
            std::transform(part_lower.begin(), part_lower.end(), part_lower.begin(), [](unsigned char c){ return (char)::tolower(c); });

            if (part_lower == ".env" || part_lower.rfind(".env.", 0) == 0 ||
                part_lower == ".git" || part_lower == ".ssh" || part_lower == ".aws" ||
                part_lower == "id_rsa" || part_lower == "id_ed25519" || part_lower == "id_ecdsa" ||
                part_lower == "id_dsa" || part_lower == "cookie_jar.json" ||
                part_lower == ".moecher_config.json" || part_lower == ".moecher_cookies.json" ||
                part_lower == "mcp_servers.json" || part_lower == "server_config.json" ||
                part_lower == "oauth_creds.json" ||
                part_lower == "authorized_keys" || part_lower == "known_hosts" ||
                part_lower == ".bashrc" || part_lower == ".zshrc" || part_lower == ".netrc" ||
                part_lower == ".bash_history" || part_lower == ".history") {
                err_msg = "[Security Error: Access to sensitive file or pattern is forbidden: " + part + "]";
                return false;
            }
        }

        // 2. Strict boundary check against sandbox root or server-owned authorized external paths
        if (!g_unsafe_no_workspace_boundary) {
            std::string final_str = normalize_path_for_prefix_match(final_path.string());
            std::string root_str = normalize_path_for_prefix_match(root.string());
            bool is_inside = is_path_within_or_equal_dir(final_str, root_str, /*base_is_dir=*/true);

            if (!is_inside && allow_server_authorized_external) {
                is_inside = is_canonical_path_in_server_authorized_list(final_path);
            }

            if (!is_inside) {
                err_msg = "[Security Error: Path traversal blocked. Path '" + raw_path + 
                          "' resolves outside the designated workspace sandbox (" + root.string() + ")]";
                return false;
            }
        }

        out_safe_path = final_path;
        return true;
    } catch (const std::exception& e) {
        err_msg = std::string("[Security Error: Path validation exception: ") + e.what() + "]";
        return false;
    } catch (...) {
        err_msg = "[Security Error: Unknown exception validating path: " + raw_path + "]";
        return false;
    }
}

inline bool is_path_inside_workspace(const std::string& raw_path, const std::string& workspace_root = "") {
    try {
        if (raw_path.empty()) return true;
        fs::path out_safe_path;
        std::string err_msg;
        return validate_workspace_path(raw_path, /*is_write=*/false, out_safe_path, err_msg, workspace_root);
    } catch (...) {
        return false;
    }
}

inline bool is_server_authorized_file_path(const std::string& raw_path) {
    if (g_unsafe_no_workspace_boundary) return true;
    if (is_path_inside_workspace(raw_path)) return true;
    try {
        fs::path out_safe_path;
        std::string err_msg;
        return validate_workspace_path(raw_path, /*is_write=*/false, out_safe_path, err_msg, "*");
    } catch (...) {
        return false;
    }
}

inline std::string read_file(const std::string& path, int start_line = 1, int end_line = -1, size_t max_bytes = 64000, const std::string& override_workspace_root = "") {
    if (path.empty()) return "[Error: Empty file path]";
    if (!moecher::audit::get_active_audit_session_id().empty() && moecher::audit::is_blind_excluded_audit_path(path)) {
        return "[Error: File is excluded from blind target repository audit scope: " + path + "]";
    }
    fs::path safe_p;
    std::string err_msg;
    if (!validate_workspace_path(path, /*is_write=*/false, safe_p, err_msg, override_workspace_root)) {
        return err_msg;
    }

    try {
        std::string resolved_note;
        if (!fs::exists(safe_p)) {
            // Smart workspace auto-discovery when model omits repo subdirectory prefix or guesses package path
            std::string ws_root_str = get_workspace_directory();
            fs::path ws_root = ws_root_str.empty() ? (fs::current_path() / "workspace") : fs::path(ws_root_str);
            std::string target_fname = safe_p.filename().string();
            std::vector<fs::path> matches;

            // Determine if an active security audit repository is set OR if the requested path explicitly targets
            // a top-level subdirectory (e.g. "my-service-1.0.0/...") so auto-discovery NEVER leaks into sibling repos in workspace/!
            fs::path scoped_root = ws_root;
            bool lock_to_scoped_repo = false;
            std::string active_audit_abs = moecher::audit::get_active_audit_repo_abs();
            if (!active_audit_abs.empty()) {
                std::error_code aec;
                fs::path ap(active_audit_abs);
                if (fs::exists(ap, aec) && fs::is_directory(ap, aec)) {
                    scoped_root = ap;
                    lock_to_scoped_repo = true;
                    // Direct relative lookup inside active audit repo when model omits repo folder prefix (e.g. "src/server.cpp")
                    fs::path direct_in_audit = ap / fs::path(path);
                    if (fs::exists(direct_in_audit, aec) && fs::is_regular_file(direct_in_audit, aec)) {
                        matches.push_back(direct_in_audit);
                    }
                }
            }
            if (!lock_to_scoped_repo) {
                std::error_code rel_ec;
                fs::path req_rel = fs::relative(safe_p, ws_root, rel_ec);
                if (!rel_ec && !req_rel.empty()) {
                    auto it_comp = req_rel.begin();
                    if (it_comp != req_rel.end() && it_comp->string() != "." && it_comp->string() != "..") {
                        fs::path candidate_sub = ws_root / *it_comp;
                        std::error_code sub_ec;
                        if (fs::exists(candidate_sub, sub_ec) && fs::is_directory(candidate_sub, sub_ec)) {
                            scoped_root = candidate_sub;
                            lock_to_scoped_repo = true;
                        }
                    }
                }
            }

            auto scan_for_filename = [&](const fs::path& search_base) {
                std::error_code ec;
                if (!fs::exists(search_base, ec) || !fs::is_directory(search_base, ec) || target_fname.empty()) return;
                fs::recursive_directory_iterator it(search_base, fs::directory_options::skip_permission_denied, ec);
                fs::recursive_directory_iterator end_it;
                for (; it != end_it; it.increment(ec)) {
                    if (ec) { ec.clear(); continue; }
                    if (it.depth() > 10) { it.disable_recursion_pending(); continue; }
                    std::string dname = it->path().filename().string();
                    if (it->is_directory(ec)) {
                        if (dname == ".git" || dname == "node_modules" || dname == "target" || dname == "build" || dname == "__pycache__") {
                            it.disable_recursion_pending();
                        }
                        continue;
                    }
                    if (dname == target_fname) {
                        matches.push_back(it->path());
                        if (matches.size() >= 10) break;
                    }
                }
            };

            if (matches.empty()) {
                scan_for_filename(scoped_root);
            }
            if (matches.empty() && !lock_to_scoped_repo && scoped_root != ws_root) {
                scan_for_filename(ws_root);
            }

            if (matches.size() == 1) {
                std::error_code rel_ec;
                fs::path rel = fs::relative(matches[0], ws_root, rel_ec);
                std::string rel_str = rel_ec ? matches[0].string() : rel.generic_string();
                safe_p = matches[0];
                resolved_note = "[Resolved workspace path '" + path + "' -> '" + rel_str + "']\n";
            } else if (matches.size() > 1) {
                std::string msg = "[Error: File does not exist at '" + path + "'. Multiple matching files found in workspace — specify one of these exact relative paths:]\n";
                for (const auto& m : matches) {
                    std::error_code rel_ec;
                    fs::path rel = fs::relative(m, ws_root, rel_ec);
                    msg += "- " + (rel_ec ? m.generic_string() : rel.generic_string()) + "\n";
                }
                return msg;
            } else {
                std::string msg = "[Error: File does not exist: " + path + "]";
                // Walk upward to the closest existing parent directory (staying inside scoped_root / ws_root)
                // so the model sees actual sibling files/packages instead of unrelated loose files at workspace root!
                std::error_code ec;
                fs::path hint_dir = safe_p.parent_path();
                fs::path stop_root = fs::weakly_canonical(scoped_root, ec);
                while (!hint_dir.empty()) {
                    std::error_code ex_ec;
                    if (fs::exists(hint_dir, ex_ec) && fs::is_directory(hint_dir, ex_ec)) {
                        break;
                    }
                    fs::path parent = hint_dir.parent_path();
                    if (parent == hint_dir) { hint_dir = scoped_root; break; }
                    hint_dir = parent;
                }
                std::error_code wc_ec;
                fs::path canon_hint = fs::weakly_canonical(hint_dir, wc_ec);
                if (!wc_ec && !ec && canon_hint.generic_string().find(stop_root.generic_string()) != 0) {
                    hint_dir = scoped_root;
                }
                if (fs::exists(hint_dir, ec) && fs::is_directory(hint_dir, ec)) {
                    std::vector<std::string> dir_entries;
                    for (const auto& entry : fs::directory_iterator(hint_dir, ec)) {
                        std::string ename = entry.path().filename().string();
                        if (!ename.empty() && ename[0] == '.') continue;
                        dir_entries.push_back(entry.is_directory(ec) ? (ename + "/") : ename);
                    }
                    std::sort(dir_entries.begin(), dir_entries.end());
                    if (!dir_entries.empty()) {
                        std::error_code rel_ec;
                        fs::path hint_rel = fs::relative(hint_dir, ws_root, rel_ec);
                        std::string hint_label = (rel_ec || hint_rel.empty()) ? "." : hint_rel.generic_string();
                        msg += "\n[Nearest existing directory '" + hint_label + "' contains: ";
                        for (size_t i = 0; i < std::min((size_t)20, dir_entries.size()); ++i) {
                            if (i > 0) msg += ", ";
                            msg += dir_entries[i];
                        }
                        if (dir_entries.size() > 20) msg += ", ...";
                        msg += "]";
                    }
                }
                return msg;
            }
        }
        if (fs::is_directory(safe_p)) {
            return "[Error: Path is a directory, not a file: " + path + "]";
        }

        std::ifstream file(safe_p, std::ios::in | std::ios::binary);
        if (!file.is_open()) {
            return "[Error: Could not open file for reading: " + path + "]";
        }

        // Compute clean workspace-relative path for canonical File header
        std::string ws_root_str = get_workspace_directory();
        fs::path ws_root = ws_root_str.empty() ? (fs::current_path() / "workspace") : fs::path(ws_root_str);
        std::error_code rel_ec;
        fs::path rel_disp = fs::relative(safe_p, ws_root, rel_ec);
        std::string display_path;
        if (!rel_ec && !rel_disp.empty() && rel_disp.generic_string().rfind("..", 0) != 0) {
            display_path = rel_disp.generic_string();
        } else {
            display_path = safe_p.generic_string();
        }

        if (start_line < 1) start_line = 1;

        std::error_code sz_ec;
        uintmax_t raw_fsize = fs::file_size(safe_p, sz_ec);
        const bool count_full_lines = sz_ec || (raw_fsize <= 16ULL * 1024ULL * 1024ULL);

        std::ostringstream ss;
        std::string line;
        int current_line = 1;
        int shown_start = 0;
        int shown_end = 0;
        bool truncated_by_bytes = false;
        size_t total_bytes = 0;

        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            if (!truncated_by_bytes && current_line >= start_line && (end_line == -1 || current_line <= end_line)) {
                std::string formatted_line = std::to_string(current_line) + ": " + line + "\n";
                if (total_bytes + formatted_line.size() > max_bytes) {
                    int next_line = (shown_end > 0) ? (shown_end + 1) : current_line;
                    ss << "\n... [Content truncated at " << max_bytes << " bytes. Call read_file with start_line=" << next_line << " to view remaining lines]";
                    truncated_by_bytes = true;
                    if (!count_full_lines) {
                        current_line++;
                        break;
                    }
                } else {
                    if (shown_start == 0) shown_start = current_line;
                    shown_end = current_line;
                    ss << formatted_line;
                    total_bytes += formatted_line.size();
                }
            } else if ((truncated_by_bytes || (end_line != -1 && current_line > end_line)) && !count_full_lines) {
                break;
            }
            current_line++;
        }

        int total_lines = current_line - 1;
        if (total_lines == 0) {
            return resolved_note + "File: " + display_path + " (0 lines — file is empty)";
        }

        std::string result = ss.str();
        if (shown_start == 0 || result.empty()) {
            std::string req_end_str = (end_line > 0) ? std::to_string(end_line) : "end";
            return resolved_note + "[Error: Requested line range " + std::to_string(start_line) + "-" + req_end_str +
                   " is out of bounds for File: " + display_path + " (file has " + std::to_string(total_lines) + " lines)]";
        }

        std::string total_str = count_full_lines ? std::to_string(total_lines) : (std::to_string(total_lines) + "+");
        std::string header = "File: " + display_path + " (Showing lines " + std::to_string(shown_start) + "-" +
                             std::to_string(shown_end) + " of " + total_str + ")\n";
        return resolved_note + header + result;
    } catch (const std::exception& e) {
        return std::string("[Error reading file: ") + e.what() + "]";
    } catch (...) {
        return "[Error: Unknown exception while reading file: " + path + "]";
    }
}

inline bool is_skipped_search_dir_name(const std::string& dname) {
    return dname == ".git" || dname == "node_modules" || dname == "target" ||
           dname == "build" || dname == "__pycache__" || dname == ".venv" ||
           dname == "venv" || dname == "dist" || dname == ".next" || dname == ".cache";
}

inline bool has_binary_extension_for_search(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    static const std::unordered_set<std::string> kBinExts = {
        ".bin", ".exe", ".dll", ".so", ".dylib", ".lib", ".a", ".obj", ".o", ".pdb",
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".pdf",
        ".zip", ".gz", ".tar", ".7z", ".rar", ".xz", ".zst",
        ".woff", ".woff2", ".ttf", ".otf", ".mp3", ".mp4", ".wav", ".ogg", ".webm",
        ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".pyc", ".class", ".jar"
    };
    return kBinExts.count(ext) > 0;
}

inline std::string format_human_bytes(uintmax_t bytes) {
    char buf[64];
    if (bytes < 1024) {
        std::snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)bytes);
    } else if (bytes < 1024ULL * 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", (double)bytes / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f MB", (double)bytes / (1024.0 * 1024.0));
    }
    return std::string(buf);
}

inline std::string list_directory(const std::string& raw_path = ".", bool recursive = false, int max_entries = 200, const std::string& override_workspace_root = "") {
    std::string eff_path = raw_path.empty() ? "." : raw_path;
    if (!moecher::audit::get_active_audit_session_id().empty() && moecher::audit::is_blind_excluded_audit_path(eff_path)) {
        return "[Error: Path is excluded from blind target repository audit scope: " + eff_path + "]";
    }
    fs::path safe_p;
    std::string err_msg;
    if (!validate_workspace_path(eff_path, /*is_write=*/false, safe_p, err_msg, override_workspace_root)) {
        return err_msg;
    }

    try {
        std::error_code ec;
        if (!fs::exists(safe_p, ec)) {
            return "[Error: Directory does not exist: " + eff_path + "]";
        }
        if (fs::is_regular_file(safe_p, ec)) {
            uintmax_t fsz = fs::file_size(safe_p, ec);
            return "[Note: '" + eff_path + "' is a file (" + format_human_bytes(ec ? 0 : fsz) + "), not a directory. Call read_file to view its contents.]";
        }
        if (!fs::is_directory(safe_p, ec)) {
            return "[Error: Path is not a directory: " + eff_path + "]";
        }

        const int clamped_max = std::clamp(max_entries, 10, 500);
        std::vector<std::string> dirs;
        std::vector<std::string> files;
        size_t total_seen = 0;

        if (recursive) {
            fs::recursive_directory_iterator it(safe_p, fs::directory_options::skip_permission_denied, ec), end_it;
            for (; it != end_it; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                if (it.depth() > 8) { it.disable_recursion_pending(); continue; }
                std::string dname = it->path().filename().string();
                if (!moecher::audit::get_active_audit_session_id().empty() &&
                    moecher::audit::is_blind_excluded_audit_path(it->path().generic_string())) {
                    if (it->is_directory(ec)) it.disable_recursion_pending();
                    continue;
                }
                std::error_code rel_ec;
                fs::path rel = fs::relative(it->path(), safe_p, rel_ec);
                std::string disp = (!rel_ec && !rel.empty()) ? rel.generic_string() : dname;
                if (it->is_directory(ec)) {
                    if (is_skipped_search_dir_name(dname)) {
                        it.disable_recursion_pending();
                        continue;
                    }
                    total_seen++;
                    if ((int)(dirs.size() + files.size()) < clamped_max * 2) {
                        dirs.push_back(disp + "/");
                    }
                } else if (it->is_regular_file(ec)) {
                    total_seen++;
                    if ((int)(dirs.size() + files.size()) < clamped_max * 2) {
                        std::error_code sz_ec;
                        uintmax_t sz = fs::file_size(it->path(), sz_ec);
                        files.push_back(disp + " (" + format_human_bytes(sz_ec ? 0 : sz) + ")");
                    }
                }
                if (total_seen >= 5000) break;
            }
        } else {
            fs::directory_iterator it(safe_p, fs::directory_options::skip_permission_denied, ec), end_it;
            for (; it != end_it; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                std::string dname = it->path().filename().string();
                if (!moecher::audit::get_active_audit_session_id().empty() &&
                    moecher::audit::is_blind_excluded_audit_path(it->path().generic_string())) {
                    continue;
                }
                total_seen++;
                if (it->is_directory(ec)) {
                    dirs.push_back(dname + "/");
                } else if (it->is_regular_file(ec)) {
                    std::error_code sz_ec;
                    uintmax_t sz = fs::file_size(it->path(), sz_ec);
                    files.push_back(dname + " (" + format_human_bytes(sz_ec ? 0 : sz) + ")");
                }
            }
        }

        std::sort(dirs.begin(), dirs.end());
        std::sort(files.begin(), files.end());

        std::ostringstream oss;
        oss << "Directory: " << eff_path << (recursive ? " (recursive)" : "") << "\n";
        if (dirs.empty() && files.empty()) {
            oss << "(empty directory)";
            return oss.str();
        }
        int emitted = 0;
        for (const auto& d : dirs) {
            if (emitted >= clamped_max) break;
            oss << "  [dir]  " << d << "\n";
            emitted++;
        }
        for (const auto& f : files) {
            if (emitted >= clamped_max) break;
            oss << "  [file] " << f << "\n";
            emitted++;
        }
        if (total_seen > (size_t)emitted) {
            oss << "[Showing " << emitted << " of " << total_seen << " entries — pass a more specific subdirectory path for deeper inspection]\n";
        }
        return oss.str();
    } catch (const std::exception& e) {
        return std::string("[Error listing directory: ") + e.what() + "]";
    }
}

inline std::string search_files(
    const std::string& pattern,
    const std::string& raw_path = ".",
    bool is_regex = true,
    bool case_sensitive = true,
    int context_lines = 0,
    int max_results = 80,
    const std::string& override_workspace_root = "")
{
    if (pattern.empty()) return "[Error: Empty search pattern]";
    std::string eff_path = raw_path.empty() ? "." : raw_path;
    if (!moecher::audit::get_active_audit_session_id().empty() && moecher::audit::is_blind_excluded_audit_path(eff_path)) {
        return "[Error: Path is excluded from blind target repository audit scope: " + eff_path + "]";
    }
    fs::path safe_p;
    std::string err_msg;
    if (!validate_workspace_path(eff_path, /*is_write=*/false, safe_p, err_msg, override_workspace_root)) {
        return err_msg;
    }

    try {
        std::error_code ec;
        if (!fs::exists(safe_p, ec)) {
            return "[Error: Path does not exist: " + eff_path + "]";
        }

        // Normalize GNU grep BRE `\|` alternation into standard ECMAScript `|` when regex mode is active
        std::string norm_pat = pattern;
        if (is_regex) {
            std::string tmp;
            tmp.reserve(norm_pat.size());
            for (size_t i = 0; i < norm_pat.size(); ++i) {
                if (norm_pat[i] == '\\' && i + 1 < norm_pat.size() && norm_pat[i + 1] == '|') {
                    tmp.push_back('|');
                    i++;
                } else {
                    tmp.push_back(norm_pat[i]);
                }
            }
            norm_pat.swap(tmp);
        }

        bool use_compiled_regex = false;
        std::regex compiled_re;
        if (is_regex) {
            try {
                auto flags = std::regex_constants::ECMAScript;
                if (!case_sensitive) flags |= std::regex_constants::icase;
                compiled_re = std::regex(norm_pat, flags);
                use_compiled_regex = true;
            } catch (...) {
                // Gracefully fall back to literal substring match if model passed unescaped regex metacharacters
                use_compiled_regex = false;
            }
        }

        std::string lower_pat = pattern;
        if (!case_sensitive && !use_compiled_regex) {
            for (char& c : lower_pat) c = (char)std::tolower((unsigned char)c);
        }

        auto line_matches = [&](const std::string& line) -> bool {
            if (use_compiled_regex) {
                return std::regex_search(line, compiled_re);
            }
            if (case_sensitive) {
                return line.find(pattern) != std::string::npos;
            }
            std::string low = line;
            for (char& c : low) c = (char)std::tolower((unsigned char)c);
            return low.find(lower_pat) != std::string::npos;
        };

        std::string ws_root_str = get_workspace_directory();
        fs::path ws_root = ws_root_str.empty() ? (fs::current_path() / "workspace") : fs::path(ws_root_str);

        std::vector<fs::path> target_files;
        const bool single_file_mode = fs::is_regular_file(safe_p, ec);
        if (single_file_mode) {
            target_files.push_back(safe_p);
        } else if (fs::is_directory(safe_p, ec)) {
            fs::recursive_directory_iterator it(safe_p, fs::directory_options::skip_permission_denied, ec), end_it;
            for (; it != end_it; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                if (it.depth() > 10) { it.disable_recursion_pending(); continue; }
                std::string dname = it->path().filename().string();
                if (it->is_directory(ec)) {
                    if (is_skipped_search_dir_name(dname)) it.disable_recursion_pending();
                    continue;
                }
                if (!it->is_regular_file(ec)) continue;
                if (has_binary_extension_for_search(it->path())) continue;
                if (!moecher::audit::get_active_audit_session_id().empty() &&
                    moecher::audit::is_blind_excluded_audit_path(it->path().generic_string())) {
                    continue;
                }
                std::error_code sz_ec;
                uintmax_t sz = fs::file_size(it->path(), sz_ec);
                if (sz_ec || sz == 0 || sz > 8ULL * 1024ULL * 1024ULL) continue;
                target_files.push_back(it->path());
                if (target_files.size() >= 4000) break;
            }
            std::sort(target_files.begin(), target_files.end());
        } else {
            return "[Error: Path is neither a regular file nor a directory: " + eff_path + "]";
        }

        const int clamped_max = std::clamp(max_results, 5, 200);
        const int clamped_ctx = std::clamp(context_lines, 0, 5);
        int total_matches = 0;
        int files_with_matches = 0;
        bool hit_cap = false;
        std::ostringstream oss;

        for (const auto& fp : target_files) {
            if (hit_cap) break;
            std::ifstream in(fp, std::ios::binary);
            if (!in.is_open()) continue;

            // Quick binary-file sniff on first 512 bytes
            char sniff[512];
            in.read(sniff, sizeof(sniff));
            std::streamsize sniff_n = in.gcount();
            bool has_nul = false;
            for (std::streamsize k = 0; k < sniff_n; ++k) {
                if (sniff[k] == '\0') { has_nul = true; break; }
            }
            if (has_nul) continue;
            in.clear();
            in.seekg(0, std::ios::beg);

            std::vector<std::string> lines;
            std::string ln;
            while (std::getline(in, ln)) {
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                lines.push_back(std::move(ln));
            }
            if (lines.empty()) continue;

            std::error_code rel_ec;
            fs::path rel = fs::relative(fp, ws_root, rel_ec);
            std::string disp = (!rel_ec && !rel.empty() && rel.generic_string().rfind("..", 0) != 0)
                                   ? rel.generic_string()
                                   : fp.generic_string();

            bool matched_this_file = false;
            int last_printed_line = -1;
            for (int i = 0; i < (int)lines.size(); ++i) {
                if (!line_matches(lines[i])) continue;
                total_matches++;
                if (!matched_this_file) {
                    matched_this_file = true;
                    files_with_matches++;
                }
                if (total_matches > clamped_max) {
                    hit_cap = true;
                    break;
                }
                int from_l = std::max(0, i - clamped_ctx);
                int to_l = std::min((int)lines.size() - 1, i + clamped_ctx);
                if (clamped_ctx > 0 && last_printed_line >= 0 && from_l > last_printed_line + 1) {
                    oss << "--\n";
                }
                for (int c = std::max(from_l, last_printed_line + 1); c <= to_l; ++c) {
                    std::string snippet = lines[c];
                    if (snippet.size() > 240) snippet = snippet.substr(0, 240) + "...";
                    const char sep = (c == i) ? ':' : '-';
                    if (single_file_mode) {
                        oss << (c + 1) << sep << " " << snippet << "\n";
                    } else {
                        oss << disp << sep << (c + 1) << sep << " " << snippet << "\n";
                    }
                    last_printed_line = c;
                }
            }
        }

        if (total_matches == 0) {
            return "[No matches found for pattern '" + pattern + "' in " + eff_path + "]";
        }

        std::ostringstream header;
        header << "Found " << (hit_cap ? (std::to_string(clamped_max) + "+") : std::to_string(total_matches))
               << " match(es) across " << files_with_matches << " file(s) in " << eff_path << ":\n"
               << oss.str();
        if (hit_cap) {
            header << "[Showing first " << clamped_max << " matches — refine pattern or specify a file path for more]\n";
        }
        return header.str();
    } catch (const std::exception& e) {
        return std::string("[Error searching files: ") + e.what() + "]";
    }
}

inline std::string write_file(const std::string& path, const std::string& content, bool overwrite = true, const std::string& override_workspace_root = "", bool allow_shrink = false) {
    if (path.empty()) return "[Error: Empty file path]";
    fs::path safe_p;
    std::string err_msg;
    if (!validate_workspace_path(path, /*is_write=*/true, safe_p, err_msg, override_workspace_root)) {
        return err_msg;
    }

    try {
        if (fs::exists(safe_p)) {
            if (!overwrite) {
                return "[Error: File already exists and overwrite is false: " + path + "]";
            }
            if (!allow_shrink) {
                std::error_code sz_ec;
                auto existing_sz = fs::file_size(safe_p, sz_ec);
                if (!sz_ec && existing_sz >= 16000 && content.size() * 100 < existing_sz * 62) {
                    return "[Error: Refusing destructive write_file overwrite of '" + path + "' because new content (" +
                           std::to_string(content.size()) + " bytes) is less than 62% of the existing file on disk (" +
                           std::to_string(existing_sz) + " bytes) and would wipe working code. Use edit_file(path, target_content, replacement_content) to patch the specific broken lines instead (or pass \"allow_shrink\": true only if intentionally replacing the whole file with a smaller implementation).]";
                }
            }
        }
        if (safe_p.has_parent_path()) {
            std::error_code ec;
            fs::create_directories(safe_p.parent_path(), ec);
        }

        std::ofstream file(safe_p, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!file.is_open()) {
            return "[Error: Could not open file for writing: " + path + "]";
        }

        file.write(content.data(), content.size());
        file.close();

        return "[Success: Successfully wrote " + std::to_string(content.size()) + " bytes to " + path + "]";
    } catch (const std::exception& e) {
        return std::string("[Error writing file: ") + e.what() + "]";
    } catch (...) {
        return "[Error: Unknown exception while writing file: " + path + "]";
    }
}

inline std::string edit_file(const std::string& path, const std::string& target_content, const std::string& replacement_content, const std::string& override_workspace_root = "") {
    if (path.empty()) return "[Error: Empty file path]";
    if (target_content.empty()) return "[Error: Target content to replace cannot be empty]";
    fs::path safe_p;
    std::string err_msg;
    if (!validate_workspace_path(path, /*is_write=*/true, safe_p, err_msg, override_workspace_root)) {
        return err_msg;
    }

    try {
        if (!fs::exists(safe_p)) {
            return "[Error: File does not exist: " + path + "]";
        }

        std::ifstream in(safe_p, std::ios::in | std::ios::binary);
        if (!in.is_open()) {
            return "[Error: Could not open file for reading: " + path + "]";
        }
        std::ostringstream sstr;
        sstr << in.rdbuf();
        in.close();

        std::string full_text = sstr.str();

        size_t first_pos = full_text.find(target_content);
        if (first_pos == std::string::npos) {
            return "[Error: Target content not found in " + path + ". Ensure exact match including whitespace/indentation.]";
        }

        size_t second_pos = full_text.find(target_content, first_pos + target_content.size());
        if (second_pos != std::string::npos) {
            return "[Error: Target content is ambiguous (found multiple matches in " + path + "). Provide more surrounding context to make it unique.]";
        }

        full_text.replace(first_pos, target_content.size(), replacement_content);

        std::ofstream out(safe_p, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            return "[Error: Could not open file for writing replacement: " + path + "]";
        }
        out.write(full_text.data(), full_text.size());
        out.close();

        return "[Success: Successfully replaced target chunk in " + path + "]";
    } catch (const std::exception& e) {
        return std::string("[Error editing file: ") + e.what() + "]";
    } catch (...) {
        return "[Error: Unknown exception while editing file: " + path + "]";
    }
}

inline std::string execute_system_command(const std::string& command, int timeout_ms = 60000, size_t max_output_bytes = 32768, bool use_workspace_cwd = false) {
#ifndef ENABLE_UNSAFE_HOST_EXEC
    (void)timeout_ms;
    (void)max_output_bytes;
    (void)use_workspace_cwd;
    return "[Security Error: Host system command execution is disabled at compile time for security. To enable, recompile with -DENABLE_UNSAFE_HOST_EXEC=ON.]";
#else
    if (!g_server_exec) {
        return "[Security Error: Server-side host command execution is disabled by runtime configuration. Launch with --allow-host-exec to enable.]";
    }
    if (command.empty()) return "[Error: Empty command]";

    std::string block_reason;
    if (is_dangerous_command(command, block_reason)) {
        return "[Security Error: Execution blocked] " + block_reason;
    }

#if defined(_WIN32) || defined(_WIN64)
    std::string eff_cmd = command;
    std::string ws_dir = get_workspace_directory();
    std::string ws_posix = ws_dir;
    for (char& c : ws_posix) {
        if (c == '\\') c = '/';
    }

    auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
        if (from.empty()) return;
        size_t start_pos = 0;
        while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
            str.replace(start_pos, from.length(), to);
            start_pos += to.length();
        }
    };

    // Detect if Git Bash is available on Windows so POSIX/Linux commands (find, grep, ls, head, tail, rm -rf, 2>/dev/null) work natively
    std::string git_bash_path;
    if (fs::exists("C:\\Program Files\\Git\\bin\\bash.exe")) {
        git_bash_path = "C:\\Program Files\\Git\\bin\\bash.exe";
    } else if (fs::exists("C:\\Program Files (x86)\\Git\\bin\\bash.exe")) {
        git_bash_path = "C:\\Program Files (x86)\\Git\\bin\\bash.exe";
    }

    std::string lower_cmd = eff_cmd;
    std::transform(lower_cmd.begin(), lower_cmd.end(), lower_cmd.begin(), [](unsigned char c) { return (char)::tolower(c); });
    size_t first_non_ws = lower_cmd.find_first_not_of(" \t\r\n");
    std::string trimmed_cmd = (first_non_ws != std::string::npos) ? lower_cmd.substr(first_non_ws) : std::string();

    bool has_posix_syntax =
        lower_cmd.find("2>/dev/null") != std::string::npos ||
        lower_cmd.find(">/dev/null") != std::string::npos ||
        lower_cmd.find("ls -") != std::string::npos ||
        lower_cmd.find("ls ") != std::string::npos ||
        lower_cmd.find("grep ") != std::string::npos ||
        lower_cmd.find("find ") != std::string::npos ||
        lower_cmd.find("wc -") != std::string::npos ||
        lower_cmd.find("head ") != std::string::npos ||
        lower_cmd.find("tail ") != std::string::npos ||
        lower_cmd.find("sed ") != std::string::npos ||
        lower_cmd.find("awk ") != std::string::npos ||
        lower_cmd.find("for ") != std::string::npos ||
        lower_cmd.find("if [") != std::string::npos ||
        lower_cmd.find("; ") != std::string::npos;

    bool starts_with_win_dir =
        !has_posix_syntax &&
        (trimmed_cmd == "dir" ||
         trimmed_cmd.rfind("dir ", 0) == 0 ||
         trimmed_cmd.rfind("dir/", 0) == 0);

    bool is_win_cmd_specific =
        starts_with_win_dir ||
        trimmed_cmd.rfind("powershell", 0) == 0 ||
        trimmed_cmd.rfind("pwsh", 0) == 0 ||
        trimmed_cmd.rfind("cmd.exe", 0) == 0 ||
        trimmed_cmd.rfind("cmd /c", 0) == 0 ||
        lower_cmd.find("%temp%") != std::string::npos ||
        lower_cmd.find("%userprofile%") != std::string::npos ||
        lower_cmd.find("%cd%") != std::string::npos ||
        lower_cmd.find("xcopy ") != std::string::npos ||
        lower_cmd.find("robocopy ") != std::string::npos ||
        lower_cmd.find("findstr ") != std::string::npos ||
        lower_cmd.find("get-childitem") != std::string::npos ||
        lower_cmd.find("get-content") != std::string::npos ||
        lower_cmd.find("cd /d ") != std::string::npos;

    bool use_git_bash = (!git_bash_path.empty() && !is_win_cmd_specific);
    std::string temp_sh_win;

    if (use_workspace_cwd && !ws_dir.empty()) {
        if (use_git_bash) {
            replace_all(eff_cmd, "/tmp/", ws_posix + "/");
            replace_all(eff_cmd, "cd /tmp", "cd \"" + ws_posix + "\"");
            // When shallow-cloning with --depth 1 and then running git checkout <tag/branch>,
            // add --no-single-branch so tags and non-default branches are fetched.
            if (eff_cmd.find("git clone --depth 1 ") != std::string::npos &&
                eff_cmd.find("--branch") == std::string::npos &&
                eff_cmd.find("-b ") == std::string::npos &&
                eff_cmd.find("--no-single-branch") == std::string::npos &&
                eff_cmd.find("git checkout ") != std::string::npos) {
                replace_all(eff_cmd, "git clone --depth 1 ", "git clone --depth 1 --no-single-branch ");
            }
        } else {
            replace_all(eff_cmd, "cd /tmp/", "cd /d " + ws_dir + "\\");
            replace_all(eff_cmd, "cd /tmp", "cd /d \"" + ws_dir + "\"");
            replace_all(eff_cmd, "/tmp/", ws_dir + "\\");
            replace_all(eff_cmd, "2>/dev/null", "2>NUL");
            replace_all(eff_cmd, ">/dev/null", ">NUL");
        }
    }

    std::string full_cmd;
    if (use_git_bash) {
        static std::atomic<uint64_t> s_sh_counter{0};
        uint64_t seq = ++s_sh_counter;
        std::string sh_name = ".moecher_cmd_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(seq) + ".sh";
        fs::path sh_path = (!ws_dir.empty() ? fs::path(ws_dir) : fs::temp_directory_path()) / sh_name;
        temp_sh_win = sh_path.string();
        std::string temp_sh_posix = temp_sh_win;
        for (char& c : temp_sh_posix) {
            if (c == '\\') c = '/';
        }
        {
            std::ofstream ofs(sh_path, std::ios::binary | std::ios::trunc);
            std::string clean_script;
            clean_script.reserve(eff_cmd.size() + 2);
            for (char c : eff_cmd) {
                if (c != '\r') clean_script.push_back(c);
            }
            clean_script.push_back('\n');
            ofs.write(clean_script.data(), (std::streamsize)clean_script.size());
        }
        full_cmd = "\"" + git_bash_path + "\" --noprofile --norc \"" + temp_sh_posix + "\"";
    } else {
        full_cmd = "cmd.exe /c " + eff_cmd;
    }

    auto cleanup_temp_sh = [&]() {
        if (!temp_sh_win.empty()) {
            std::error_code ec;
            fs::remove(temp_sh_win, ec);
            temp_sh_win.clear();
        }
    };

    HANDLE h_read_pipe = NULL;
    HANDLE h_write_pipe = NULL;

    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = NULL;

    // Allocate a 1 MB kernel pipe buffer and drain continuously to prevent 4 KB pipe deadlocks
    if (!CreatePipe(&h_read_pipe, &h_write_pipe, &sa, 1048576)) {
        cleanup_temp_sh();
        return "[Error: Failed to create pipe for command execution]";
    }
    SetHandleInformation(h_read_pipe, HANDLE_FLAG_INHERIT, 0);

    HANDLE h_nul_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);

    STARTUPINFOW si;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.hStdInput = (h_nul_in != INVALID_HANDLE_VALUE) ? h_nul_in : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = h_write_pipe;
    si.hStdError = h_write_pipe;
    si.dwFlags |= STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof(pi));

    int wlen = MultiByteToWideChar(CP_UTF8, 0, full_cmd.c_str(), -1, NULL, 0);
    std::vector<wchar_t> wcmd(wlen);
    MultiByteToWideChar(CP_UTF8, 0, full_cmd.c_str(), -1, wcmd.data(), wlen);

    std::vector<wchar_t> w_cwd;
    LPCWSTR lp_cwd = NULL;
    if (use_workspace_cwd && !ws_dir.empty()) {
        int cwd_len = MultiByteToWideChar(CP_UTF8, 0, ws_dir.c_str(), -1, NULL, 0);
        if (cwd_len > 0) {
            w_cwd.resize(cwd_len);
            MultiByteToWideChar(CP_UTF8, 0, ws_dir.c_str(), -1, w_cwd.data(), cwd_len);
            lp_cwd = w_cwd.data();
        }
    }

    if (!CreateProcessW(NULL, wcmd.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, lp_cwd, &si, &pi)) {
        if (h_nul_in != INVALID_HANDLE_VALUE && h_nul_in != NULL) CloseHandle(h_nul_in);
        CloseHandle(h_read_pipe);
        CloseHandle(h_write_pipe);
        cleanup_temp_sh();
        return "[Error: Failed to create process]";
    }

    // Close child handles in parent process so read pipe will signal EOF
    if (h_nul_in != INVALID_HANDLE_VALUE && h_nul_in != NULL) CloseHandle(h_nul_in);
    CloseHandle(h_write_pipe);

    std::string output;
    bool truncated_flag = false;
    char buffer[4096];

    auto drain_pipe = [&]() -> bool {
        bool read_any = false;
        DWORD avail = 0;
        while (PeekNamedPipe(h_read_pipe, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            DWORD to_read = (avail < sizeof(buffer)) ? avail : (DWORD)sizeof(buffer);
            DWORD bytes_read = 0;
            if (!ReadFile(h_read_pipe, buffer, to_read, &bytes_read, NULL) || bytes_read == 0) {
                break;
            }
            read_any = true;
            if (output.size() < max_output_bytes) {
                size_t remaining = max_output_bytes - output.size();
                if (bytes_read <= remaining) {
                    output.append(buffer, bytes_read);
                } else {
                    output.append(buffer, remaining);
                    if (!truncated_flag) {
                        output += "\n... [Output truncated at " + std::to_string(max_output_bytes) + " bytes]";
                        truncated_flag = true;
                    }
                }
            } else if (!truncated_flag) {
                output += "\n... [Output truncated at " + std::to_string(max_output_bytes) + " bytes]";
                truncated_flag = true;
            }
        }
        return read_any;
    };

    auto start_tp = std::chrono::steady_clock::now();
    bool timed_out = false;

    while (true) {
        bool got_data = drain_pipe();
        DWORD wait_slice = got_data ? 0 : 10;
        DWORD wait_result = WaitForSingleObject(pi.hProcess, wait_slice);
        if (wait_result == WAIT_OBJECT_0) {
            drain_pipe();
            break;
        }
        auto elapsed_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_tp).count();
        if (elapsed_ms >= timeout_ms) {
            timed_out = true;
            break;
        }
    }

    if (timed_out) {
        TerminateProcess(pi.hProcess, 1);
        drain_pipe();
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        CloseHandle(h_read_pipe);
        cleanup_temp_sh();
        if (!output.empty()) {
            return output + "\n[Error: Command execution timed out after " + std::to_string(timeout_ms / 1000) + "s]";
        }
        return "[Error: Command execution timed out after " + std::to_string(timeout_ms / 1000) + "s]";
    }

    DWORD exit_code = 0;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(h_read_pipe);
    cleanup_temp_sh();

    // If the model passed /tmp/ paths and we rewrote them to ws_posix/, normalize ws_posix/ back to /tmp/ in stdout so path prefixes stay consistent
    if (use_workspace_cwd && !ws_posix.empty() && command.find("/tmp/") != std::string::npos && !output.empty()) {
        replace_all(output, ws_posix + "/", "/tmp/");
    }

    if (output.empty()) {
        output = (exit_code == 0) ? "[Command completed with no output]" : "[Command exited with code " + std::to_string(exit_code) + "]";
    }
    return output;

#else
    // POSIX / Linux Implementation
    int pipefd[2];
    if (pipe(pipefd) == -1) {
        return "[Error: Failed to create pipe for command execution]";
    }

    pid_t pid = fork();
    if (pid == -1) {
        close(pipefd[0]);
        close(pipefd[1]);
        return "[Error: Failed to fork process]";
    }

    if (pid == 0) {
        // Child process
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);

        execl("/bin/sh", "sh", "-c", command.c_str(), (char*)NULL);
        _exit(127);
    }

    // Parent process
    close(pipefd[1]);

    // Set non-blocking on read pipe
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    std::string output;
    auto start_time = std::chrono::steady_clock::now();
    bool timed_out = false;

    while (true) {
        struct pollfd pfd;
        pfd.fd = pipefd[0];
        pfd.events = POLLIN | POLLHUP;

        int elapsed = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_time).count();
        int remaining_timeout = timeout_ms - elapsed;

        if (remaining_timeout <= 0) {
            timed_out = true;
            break;
        }

        int ret = poll(&pfd, 1, std::min(remaining_timeout, 200));
        if (ret > 0) {
            char buffer[1024];
            ssize_t n = read(pipefd[0], buffer, sizeof(buffer));
            if (n > 0) {
                if (output.size() + (size_t)n <= max_output_bytes) {
                    output.append(buffer, n);
                } else {
                    size_t rem = max_output_bytes - output.size();
                    if (rem > 0) output.append(buffer, rem);
                    output += "\n... [Output truncated at " + std::to_string(max_output_bytes) + " bytes]";
                    break;
                }
            } else if (n == 0) {
                break; // EOF
            }
        }

        int status;
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            // Child exited, read remaining bytes
            char buffer[1024];
            while (true) {
                ssize_t n = read(pipefd[0], buffer, sizeof(buffer));
                if (n > 0 && output.size() + (size_t)n <= max_output_bytes) {
                    output.append(buffer, n);
                } else {
                    break;
                }
            }
            break;
        }
    }

    close(pipefd[0]);

    if (timed_out) {
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
        return "[Error: Command execution timed out after " + std::to_string(timeout_ms / 1000) + "s]";
    }

    if (output.empty()) {
        output = "[Command completed with no output]";
    }
    return output;
#endif
#endif
}

inline std::string base64_decode(const std::string& in) {
    static const std::string b64_table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::vector<int> T(256, -1);
    for (int i = 0; i < 64; i++) T[(unsigned char)b64_table[i]] = i;

    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=' || T[c] == -1) break;
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(char((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

inline std::string url_encode(const std::string& in) {
    std::string out;
    out.reserve(in.size() * 3);
    for (char c : in) {
        if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += c;
        } else {
            char buf[8];
            snprintf(buf, sizeof(buf), "%%%02X", (unsigned char)c);
            out += buf;
        }
    }
    return out;
}

inline std::string resolve_redirect_url(const std::string& current_url, const std::string& location) {
    if (location.empty()) return current_url;
    if (location.rfind("http://", 0) == 0 || location.rfind("https://", 0) == 0) {
        return location;
    }
    if (location.rfind("//", 0) == 0) {
        std::string scheme = "https:";
        if (current_url.rfind("http://", 0) == 0) scheme = "http:";
        return scheme + location;
    }
    std::string origin = "";
    std::string dir = "";
    size_t proto = current_url.find("://");
    if (proto != std::string::npos) {
        size_t slash = current_url.find('/', proto + 3);
        if (slash != std::string::npos) {
            origin = current_url.substr(0, slash);
        } else {
            origin = current_url;
        }
    } else {
        origin = "https://www.linkedin.com";
    }
    if (location.front() == '/') {
        return origin + location;
    }
    size_t q_pos = current_url.find('?');
    std::string clean = (q_pos != std::string::npos) ? current_url.substr(0, q_pos) : current_url;
    size_t last_slash = clean.find_last_of('/');
    if (last_slash != std::string::npos && last_slash >= 8) {
        dir = clean.substr(0, last_slash + 1);
    } else {
        dir = origin + "/";
    }
    return dir + location;
}

inline std::string sanitize_and_normalize_url(const std::string& raw_url) {
    std::string url = raw_url;
    // Trim whitespace and quotes/backticks
    size_t u_first = url.find_first_not_of(" \t\n\r\"'`");
    size_t u_last = url.find_last_not_of(" \t\n\r\"'`");
    if (u_first != std::string::npos && u_last != std::string::npos) {
        url = url.substr(u_first, u_last - u_first + 1);
    } else {
        return "";
    }

    // Support search prefixes: "youtube: ...", "yt: ...", "search: ...", "google: ..."
    if (url.rfind("youtube:", 0) == 0 || url.rfind("yt:", 0) == 0) {
        size_t colon = url.find(':');
        std::string query = url.substr(colon + 1);
        while (!query.empty() && (query.front() == ' ' || query.front() == '\t')) query.erase(0, 1);
        std::string enc_query;
        for (char c : query) {
            if (c == ' ') enc_query += '+';
            else if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') enc_query += c;
            else {
                char buf[8];
                snprintf(buf, sizeof(buf), "%%%02X", (unsigned char)c);
                enc_query += buf;
            }
        }
        return "https://www.youtube.com/results?search_query=" + enc_query;
    }

    if (url.rfind("search:", 0) == 0 || url.rfind("google:", 0) == 0) {
        size_t colon = url.find(':');
        std::string query = url.substr(colon + 1);
        while (!query.empty() && (query.front() == ' ' || query.front() == '\t')) query.erase(0, 1);
        std::string lower_query = query;
        std::transform(lower_query.begin(), lower_query.end(), lower_query.begin(), [](unsigned char c){ return (char)::tolower(c); });
        std::string enc_query;
        for (char c : query) {
            if (c == ' ') enc_query += '+';
            else if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') enc_query += c;
            else {
                char buf[8];
                snprintf(buf, sizeof(buf), "%%%02X", (unsigned char)c);
                enc_query += buf;
            }
        }
        if (lower_query.find("youtube") != std::string::npos || lower_query.find("video") != std::string::npos ||
            lower_query.find("song") != std::string::npos || lower_query.find("music") != std::string::npos ||
            lower_query.find("audio") != std::string::npos || lower_query.find("canzone") != std::string::npos ||
            lower_query.find("brano") != std::string::npos || lower_query.find("de andre") != std::string::npos ||
            lower_query.find("play") != std::string::npos || lower_query.find("listen") != std::string::npos) {
            return "https://www.youtube.com/results?search_query=" + enc_query;
        }
        return "https://www.google.com/search?q=" + enc_query + "&hl=en&gl=us&gbv=1";
    }

    // If input is purely search keywords without scheme or domain dot
    if (url.find("://") == std::string::npos && url.find('.') == std::string::npos && url.find('/') == std::string::npos) {
        std::string lower_url = url;
        std::transform(lower_url.begin(), lower_url.end(), lower_url.begin(), [](unsigned char c){ return (char)::tolower(c); });
        std::string enc_query;
        for (char c : url) {
            if (c == ' ') enc_query += '+';
            else if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') enc_query += c;
            else {
                char buf[8];
                snprintf(buf, sizeof(buf), "%%%02X", (unsigned char)c);
                enc_query += buf;
            }
        }
        if (lower_url.find("youtube") != std::string::npos || lower_url.find("video") != std::string::npos ||
            lower_url.find("song") != std::string::npos || lower_url.find("music") != std::string::npos ||
            lower_url.find("audio") != std::string::npos || lower_url.find("canzone") != std::string::npos ||
            lower_url.find("brano") != std::string::npos || lower_url.find("de andre") != std::string::npos ||
            lower_url.find("play") != std::string::npos || lower_url.find("listen") != std::string::npos) {
            return "https://www.youtube.com/results?search_query=" + enc_query;
        }
        return "https://www.google.com/search?q=" + enc_query + "&hl=en&gl=us&gbv=1";
    }

    // Ensure scheme (preserve explicit non-HTTP schemes like file:// or ftp:// so SSRF guard rejects them cleanly)
    {
        size_t scheme_sep = url.find("://");
        bool has_any_scheme = false;
        if (scheme_sep != std::string::npos && scheme_sep > 0) {
            has_any_scheme = true;
            for (size_t i = 0; i < scheme_sep; ++i) {
                unsigned char c = (unsigned char)url[i];
                if (!std::isalnum(c) && c != '+' && c != '-' && c != '.') {
                    has_any_scheme = false;
                    break;
                }
            }
        } else if (url.rfind("javascript:", 0) == 0 || url.rfind("data:", 0) == 0 || url.rfind("file:", 0) == 0) {
            has_any_scheme = true;
        }
        if (!has_any_scheme) {
            url = "https://" + url;
        }
    }

    if (url.find("google.") != std::string::npos && url.find("/search") != std::string::npos) {
        if (url.find("hl=") == std::string::npos) {
            url += (url.find('?') == std::string::npos ? "?" : "&");
            url += "hl=en&gl=us";
        }
        if (url.find("gbv=") == std::string::npos) {
            url += (url.find('?') == std::string::npos ? "?" : "&");
            url += "gbv=1";
        }
    }

    return url;
}

inline std::string unescape_json_string(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            char next = in[i + 1];
            if (next == '"') { out.push_back('"'); i++; }
            else if (next == '\\') { out.push_back('\\'); i++; }
            else if (next == '/') { out.push_back('/'); i++; }
            else if (next == 'n') { out.push_back('\n'); i++; }
            else if (next == 'r') { out.push_back('\r'); i++; }
            else if (next == 't') { out.push_back('\t'); i++; }
            else if (next == 'u' && i + 5 < in.size()) {
                std::string hex_str = in.substr(i + 2, 4);
                try {
                    unsigned int cp = (unsigned int)std::stoul(hex_str, nullptr, 16);
                    if (cp < 0x80) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    i += 5;
                } catch (...) {
                    out.push_back(in[i]);
                }
            } else {
                out.push_back(in[i]);
            }
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

inline std::string extract_json_ld_structured_data(const std::string& html, size_t max_chars = 3000) {
    std::string out;
    size_t pos = 0;
    while (pos < html.size() && out.size() < max_chars) {
        size_t ld_pos = html.find("type=\"application/ld+json\"", pos);
        if (ld_pos == std::string::npos) ld_pos = html.find("type='application/ld+json'", pos);
        if (ld_pos == std::string::npos) break;

        size_t tag_close = html.find('>', ld_pos);
        if (tag_close == std::string::npos) break;

        size_t script_end = html.find("</script>", tag_close);
        if (script_end == std::string::npos) break;

        std::string json_body = html.substr(tag_close + 1, script_end - (tag_close + 1));
        size_t f = json_body.find_first_not_of(" \t\r\n");
        size_t l = json_body.find_last_not_of(" \t\r\n");
        if (f != std::string::npos && l != std::string::npos && l >= f) {
            std::string trimmed = json_body.substr(f, l - f + 1);
            try {
                auto parsed = json::parse(trimmed);
                if (parsed.is_object()) {
                    std::string headline = parsed.value("headline", parsed.value("name", ""));
                    std::string desc = parsed.value("description", "");
                    std::string body = parsed.value("articleBody", parsed.value("text", ""));
                    if (!headline.empty() || !desc.empty() || !body.empty()) {
                        out += "[Structured Article / Page Data]\n";
                        if (!headline.empty()) out += "Headline: " + headline + "\n";
                        if (!desc.empty()) out += "Description: " + desc + "\n";
                        if (!body.empty()) out += "Content:\n" + body + "\n";
                        out += "\n";
                    }
                }
            } catch (...) {}
        }
        pos = script_end + 9;
    }
    return out;
}

inline std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            auto hex_val = [](int c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int v1 = hex_val(in[i + 1]);
            int v2 = hex_val(in[i + 2]);
            if (v1 >= 0 && v2 >= 0) {
                out.push_back((char)((v1 << 4) | v2));
                i += 2;
                continue;
            }
        } else if (in[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

inline std::string extract_pattern_contexts(const std::string& content, const std::string& pattern, size_t max_chars = 4000, size_t context_radius = 250) {
    if (pattern.empty()) {
        if (content.size() > max_chars) {
            return content.substr(0, max_chars) + "\n\n... [Content truncated to " + std::to_string(max_chars) + " characters. Full content cached to .moecher_web_cache.html]";
        }
        return content;
    }
    std::string lower_content = content;
    std::string lower_pattern = pattern;
    std::transform(lower_content.begin(), lower_content.end(), lower_content.begin(), [](unsigned char c){ return (char)::tolower(c); });
    std::transform(lower_pattern.begin(), lower_pattern.end(), lower_pattern.begin(), [](unsigned char c){ return (char)::tolower(c); });

    std::vector<size_t> matches;
    size_t pos = 0;
    while ((pos = lower_content.find(lower_pattern, pos)) != std::string::npos) {
        matches.push_back(pos);
        pos += lower_pattern.size();
    }

    if (matches.empty()) {
        return "[Pattern '" + pattern + "' not found in " + std::to_string(content.size()) + " bytes of document content. Full document cached to .moecher_web_cache.html]";
    }

    std::string out = "[Found " + std::to_string(matches.size()) + " occurrences of '" + pattern + "' in " + std::to_string(content.size()) + " bytes]:\n\n";
    size_t count = 0;
    for (size_t idx : matches) {
        count++;
        size_t start = (idx > context_radius) ? (idx - context_radius) : 0;
        size_t end = std::min(content.size(), idx + pattern.size() + context_radius);
        std::string snippet = content.substr(start, end - start);
        out += "--- [Match #" + std::to_string(count) + " (Byte offset " + std::to_string(idx) + ")] ---\n";
        out += snippet + "\n\n";
        if (out.size() >= max_chars) {
            out += "... [Truncated at " + std::to_string(max_chars) + " characters. Full content cached to .moecher_web_cache.html. Use execute_command with python/grep to inspect specific data.]";
            break;
        }
    }
    return out;
}

inline std::string extract_detected_resource_links(const std::string& html, const std::string& base_url, size_t max_links = 10) {
    std::string out;
    std::unordered_set<std::string> seen;
    size_t count = 0;

    // Detect YouTube video links
    size_t pos = 0;
    while (count < max_links && (pos = html.find("watch?v=", pos)) != std::string::npos) {
        size_t id_start = pos + 8;
        if (id_start + 11 <= html.size()) {
            std::string vid = html.substr(id_start, 11);
            bool valid = true;
            for (char c : vid) {
                if (!isalnum((unsigned char)c) && c != '-' && c != '_') { valid = false; break; }
            }
            if (valid && seen.insert(vid).second) {
                count++;
                if (out.empty()) out = "\n[Detected Video / Media Links]:\n";
                out += std::to_string(count) + ". https://www.youtube.com/watch?v=" + vid + "\n";
            }
        }
        pos += 8;
    }
    return out;
}

inline std::string extract_meta_tag(const std::string& html, const std::string& property_or_name) {
    std::string key_lower = property_or_name;
    std::transform(key_lower.begin(), key_lower.end(), key_lower.begin(), [](unsigned char c) { return (char)::tolower(c); });

    size_t pos = 0;
    while (pos < html.size()) {
        size_t meta_pos = html.find("<meta", pos);
        if (meta_pos == std::string::npos) meta_pos = html.find("<META", pos);
        if (meta_pos == std::string::npos) break;

        size_t tag_end = html.find('>', meta_pos);
        if (tag_end == std::string::npos) break;

        std::string tag = html.substr(meta_pos, tag_end - meta_pos + 1);
        std::string tag_lower = tag;
        std::transform(tag_lower.begin(), tag_lower.end(), tag_lower.begin(), [](unsigned char c) { return (char)::tolower(c); });

        if (tag_lower.find(key_lower) != std::string::npos) {
            size_t c_pos = tag_lower.find("content=");
            if (c_pos != std::string::npos) {
                size_t val_start = c_pos + 8;
                if (val_start < tag.size()) {
                    char quote = tag[val_start];
                    if (quote == '"' || quote == '\'') {
                        val_start++;
                        size_t val_end = tag.find(quote, val_start);
                        if (val_end != std::string::npos) {
                            return tag.substr(val_start, val_end - val_start);
                        }
                    } else {
                        size_t val_end = tag.find_first_of(" >", val_start);
                        if (val_end != std::string::npos) {
                            return tag.substr(val_start, val_end - val_start);
                        }
                    }
                }
            }
        }
        pos = tag_end + 1;
    }
    return "";
}

inline std::string extract_html_title(const std::string& html) {
    size_t t_open = html.find("<title");
    if (t_open == std::string::npos) t_open = html.find("<TITLE");
    if (t_open != std::string::npos) {
        size_t t_close_bracket = html.find('>', t_open);
        if (t_close_bracket != std::string::npos) {
            size_t t_end = html.find("</title>", t_close_bracket);
            if (t_end == std::string::npos) t_end = html.find("</TITLE>", t_close_bracket);
            if (t_end != std::string::npos && t_end > t_close_bracket + 1) {
                std::string title = html.substr(t_close_bracket + 1, t_end - t_close_bracket - 1);
                size_t f = title.find_first_not_of(" \t\n\r");
                size_t l = title.find_last_not_of(" \t\n\r");
                if (f != std::string::npos && l != std::string::npos) {
                    title = title.substr(f, l - f + 1);
                }
                if (!title.empty()) return title;
            }
        }
    }
    std::string og_title = extract_meta_tag(html, "og:title");
    if (!og_title.empty()) return og_title;
    std::string twitter_title = extract_meta_tag(html, "twitter:title");
    if (!twitter_title.empty()) return twitter_title;
    return "";
}

inline std::string extract_youtube_video_id(const std::string& url) {
    size_t v_pos = url.find("v=");
    if (v_pos != std::string::npos) {
        std::string id = url.substr(v_pos + 2);
        size_t amp = id.find_first_of("&#? /");
        if (amp != std::string::npos) id = id.substr(0, amp);
        if (!id.empty()) return id;
    }
    size_t youtu_be = url.find("youtu.be/");
    if (youtu_be != std::string::npos) {
        std::string id = url.substr(youtu_be + 9);
        size_t amp = id.find_first_of("&#? /");
        if (amp != std::string::npos) id = id.substr(0, amp);
        if (!id.empty()) return id;
    }
    size_t embed_pos = url.find("youtube.com/embed/");
    if (embed_pos != std::string::npos) {
        std::string id = url.substr(embed_pos + 18);
        size_t amp = id.find_first_of("&#? /");
        if (amp != std::string::npos) id = id.substr(0, amp);
        if (!id.empty()) return id;
    }
    return "";
}

inline std::string generate_youtube_preview_html(const std::string& video_id, const std::string& title, const std::string& desc, const std::string& author, const std::string& url) {
    std::string safe_title = title.empty() ? "YouTube Video" : title;
    std::ostringstream ss;
    ss << "<!DOCTYPE html>\n<html>\n<head>\n"
       << "  <meta charset=\"UTF-8\">\n"
       << "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
       << "  <title>" << safe_title << "</title>\n"
       << "  <style>\n"
       << "    * { box-sizing: border-box; }\n"
       << "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 24px; background: #0f0f0f; color: #f1f1f1; line-height: 1.5; }\n"
       << "    .yt-container { max-width: 900px; margin: 0 auto; }\n"
       << "    .video-wrapper { position: relative; padding-bottom: 56.25%; height: 0; overflow: hidden; border-radius: 12px; box-shadow: 0 8px 32px rgba(0,0,0,0.7); background: #000; margin-bottom: 20px; border: 1px solid rgba(255,255,255,0.1); }\n"
       << "    .video-wrapper iframe, .video-wrapper #player { position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; }\n"
       << "    .video-title { font-size: 1.35rem; font-weight: 600; margin-bottom: 10px; line-height: 1.35; color: #ffffff; }\n"
       << "    .video-meta-bar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; font-size: 0.9rem; color: #aaa; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid rgba(255,255,255,0.12); }\n"
       << "    .video-author-badge { display: inline-flex; align-items: center; gap: 8px; font-weight: 500; color: #3ea6ff; }\n"
       << "    .video-actions a { display: inline-flex; align-items: center; gap: 6px; color: #fff; background: rgba(255,255,255,0.1); padding: 6px 14px; border-radius: 18px; text-decoration: none; font-size: 0.85rem; transition: background 0.2s; }\n"
       << "    .video-actions a:hover { background: rgba(255,255,255,0.25); }\n"
       << "    .video-desc-box { font-size: 0.92rem; line-height: 1.6; color: #e1e1e1; background: rgba(255,255,255,0.06); padding: 18px 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.08); white-space: pre-wrap; word-break: break-word; }\n"
       << "    .video-desc-header { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.5px; color: #aaa; margin-bottom: 10px; font-weight: 600; }\n"
       << "  </style>\n"
       << "</head>\n<body>\n"
       << "  <div class=\"yt-container\">\n"
       << "    <div class=\"video-wrapper\">\n"
       << "      <iframe id=\"player\" src=\"https://www.youtube-nocookie.com/embed/" << video_id << "?autoplay=1&enablejsapi=1&rel=0\" allow=\"accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share\" allowfullscreen style=\"position:absolute;top:0;left:0;width:100%;height:100%;border:none;\"></iframe>\n"
       << "    </div>\n"
       << "    <div class=\"video-title\">" << safe_title << "</div>\n"
       << "    <div class=\"video-meta-bar\">\n"
       << (!author.empty() ? ("      <div class=\"video-author-badge\">&#x1F464; " + author + "</div>\n") : "      <div></div>\n")
       << "      <div class=\"video-actions\">\n"
       << "        <a href=\"" << url << "\" target=\"_blank\">Watch on YouTube &#x2197;</a>\n"
       << "      </div>\n"
       << "    </div>\n"
       << (!desc.empty() ? ("    <div class=\"video-desc-box\">\n      <div class=\"video-desc-header\">Description</div>\n" + desc + "\n    </div>\n") : "")
       << "  </div>\n"
       << "  <script src=\"https://www.youtube.com/iframe_api\"></script>\n"
       << "  <script>\n"
       << "    var player;\n"
       << "    function onYouTubeIframeAPIReady() {\n"
       << "      try {\n"
       << "        player = new YT.Player('player', {\n"
       << "          events: {\n"
       << "            'onReady': function(e) {\n"
       << "              try { e.target.unMute(); e.target.setVolume(100); e.target.playVideo(); } catch(err) {}\n"
       << "            }\n"
       << "          }\n"
       << "        });\n"
       << "      } catch(e) {}\n"
       << "    }\n"
       << "  </script>\n"
       << "</body>\n</html>";
    return ss.str();
}

struct RetrievedDocument {
    std::string url;
    std::string title;
    std::string clean_text;
    std::string raw_html;
};

inline std::string rewrite_github_blob_url(const std::string& url) {
    // Convert https://github.com/<owner>/<repo>/blob/<ref>/<path> or /raw/<ref>/<path>
    // to https://raw.githubusercontent.com/<owner>/<repo>/<ref>/<path>
    std::string prefix = "https://github.com/";
    if (url.rfind(prefix, 0) != 0) {
        prefix = "http://github.com/";
        if (url.rfind(prefix, 0) != 0) return url;
    }
    std::string rest = url.substr(prefix.size());
    size_t s1 = rest.find('/');
    if (s1 == std::string::npos) return url;
    size_t s2 = rest.find('/', s1 + 1);
    if (s2 == std::string::npos) return url;
    std::string owner_repo = rest.substr(0, s2);
    std::string after_repo = rest.substr(s2);
    if (after_repo.rfind("/blob/", 0) == 0) {
        return "https://raw.githubusercontent.com/" + owner_repo + "/" + after_repo.substr(6);
    }
    if (after_repo.rfind("/raw/", 0) == 0) {
        return "https://raw.githubusercontent.com/" + owner_repo + "/" + after_repo.substr(5);
    }
    return url;
}

inline bool is_raw_code_url(const std::string& url) {
    std::string lower = url;
    for (auto& c : lower) c = (char)tolower(c);
    if (lower.find("://api.github.com/") != std::string::npos ||
        lower.find("://raw.githubusercontent.com/") != std::string::npos) {
        return true;
    }
    // HTML pages on github.com (even if ending in .md or .java before rewrite) are not raw code
    if (lower.find("://github.com/") != std::string::npos) {
        return false;
    }
    size_t q = lower.find('?');
    if (q != std::string::npos) lower = lower.substr(0, q);
    size_t hash = lower.find('#');
    if (hash != std::string::npos) lower = lower.substr(0, hash);

    static const std::vector<std::string> exts = {
        ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json", ".css", ".scss",
        ".py", ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx", ".rs", ".go",
        ".java", ".cs", ".php", ".rb", ".sh", ".bash", ".bat", ".cmd", ".ps1",
        ".xml", ".yaml", ".yml", ".toml", ".sql", ".txt", ".md", ".log", ".ini", ".cfg"
    };
    for (const auto& ext : exts) {
        if (lower.size() >= ext.size() && lower.compare(lower.size() - ext.size(), ext.size(), ext) == 0) {
            return true;
        }
    }
    return false;
}

inline std::string extract_scripts_from_html(const std::string& html, const std::string& pattern = "", size_t offset = 0, size_t max_chars = 8000) {
    std::string result;
    size_t pos = 0;
    int count = 0;
    int matched_count = 0;

    std::string lower_pattern = pattern;
    std::transform(lower_pattern.begin(), lower_pattern.end(), lower_pattern.begin(), [](unsigned char c){ return (char)::tolower(c); });

    while (pos < html.size()) {
        size_t script_start = html.find("<script", pos);
        if (script_start == std::string::npos) break;
        size_t tag_end = html.find('>', script_start);
        if (tag_end == std::string::npos) break;

        std::string tag_header = html.substr(script_start, tag_end - script_start + 1);
        size_t script_end = html.find("</script>", tag_end);
        if (script_end == std::string::npos) break;

        std::string script_body = html.substr(tag_end + 1, script_end - (tag_end + 1));
        size_t first = script_body.find_first_not_of(" \t\r\n");
        size_t last = script_body.find_last_not_of(" \t\r\n");
        if (first != std::string::npos && last != std::string::npos && last >= first) {
            std::string trimmed = script_body.substr(first, last - first + 1);
            if (trimmed.size() > 5) {
                count++;
                bool matches = true;
                if (!lower_pattern.empty()) {
                    std::string lower_body = trimmed;
                    std::transform(lower_body.begin(), lower_body.end(), lower_body.begin(), [](unsigned char c){ return (char)::tolower(c); });
                    std::string lower_head = tag_header;
                    std::transform(lower_head.begin(), lower_head.end(), lower_head.begin(), [](unsigned char c){ return (char)::tolower(c); });
                    matches = (lower_body.find(lower_pattern) != std::string::npos || lower_head.find(lower_pattern) != std::string::npos);
                }

                if (matches) {
                    matched_count++;
                    if (matched_count > (int)offset) {
                        result += "--- [Script #" + std::to_string(count) + " (" + tag_header + ")] (length: " + std::to_string(trimmed.size()) + " chars) ---\n";
                        if (trimmed.size() > max_chars && pattern.empty()) {
                            result += trimmed.substr(0, max_chars) + "\n... [Script truncated. Use pattern filter or execute_command on .moecher_web_cache.html]\n\n";
                        } else {
                            result += trimmed + "\n\n";
                        }
                        if (result.size() >= max_chars) {
                            result = result.substr(0, max_chars) + "\n... [Scripts output reached " + std::to_string(max_chars) + " characters. Use execute_command on .moecher_web_cache.html for full data access]";
                            break;
                        }
                    }
                }
            }
        }
        pos = script_end + 9;
    }
    if (result.empty()) {
        if (!pattern.empty()) {
            return "[No script or data blocks matching pattern '" + pattern + "' found in document. Full document cached to .moecher_web_cache.html]";
        }
        return "[No inline script or data blocks found in document. Full document cached to .moecher_web_cache.html]";
    }
    return result;
}

inline std::string extract_links_from_html(const std::string& html, const std::string& base_url, const std::string& pattern = "", size_t offset = 0, size_t max_chars = 6000) {
    std::string result = "Links found on page (" + base_url + "):\n";
    size_t pos = 0;
    int count = 0;
    int matched_count = 0;

    std::string lower_pattern = pattern;
    std::transform(lower_pattern.begin(), lower_pattern.end(), lower_pattern.begin(), [](unsigned char c){ return (char)::tolower(c); });

    while (pos < html.size()) {
        size_t a_start = html.find("<a ", pos);
        if (a_start == std::string::npos) a_start = html.find("<a\t", pos);
        if (a_start == std::string::npos) a_start = html.find("<a\n", pos);
        if (a_start == std::string::npos) break;

        size_t tag_end = html.find('>', a_start);
        if (tag_end == std::string::npos) break;

        std::string tag_header = html.substr(a_start, tag_end - a_start + 1);
        size_t a_end = html.find("</a>", tag_end);
        std::string link_text;
        if (a_end != std::string::npos && a_end - tag_end < 300) {
            link_text = html.substr(tag_end + 1, a_end - (tag_end + 1));
            std::string clean_link_text;
            bool inside = false;
            for (char c : link_text) {
                if (c == '<') inside = true;
                else if (c == '>') inside = false;
                else if (!inside) clean_link_text += c;
            }
            link_text = clean_link_text;
            pos = a_end + 4;
        } else {
            pos = tag_end + 1;
        }

        size_t href_pos = tag_header.find("href=");
        if (href_pos != std::string::npos) {
            char quote = tag_header[href_pos + 5];
            size_t val_start = href_pos + 5;
            if (quote == '"' || quote == '\'') {
                val_start++;
                size_t val_end = tag_header.find(quote, val_start);
                if (val_end != std::string::npos) {
                    std::string href = tag_header.substr(val_start, val_end - val_start);
                    if (!href.empty() && href != "#" && href.find("javascript:") != 0) {
                        count++;
                        size_t f = link_text.find_first_not_of(" \t\r\n");
                        size_t l = link_text.find_last_not_of(" \t\r\n");
                        std::string t = (f != std::string::npos) ? link_text.substr(f, l - f + 1) : "";
                        if (t.empty()) t = "[No Anchor Text]";

                        bool matches = true;
                        if (!lower_pattern.empty()) {
                            std::string lower_href = href;
                            std::string lower_t = t;
                            std::transform(lower_href.begin(), lower_href.end(), lower_href.begin(), [](unsigned char c){ return (char)::tolower(c); });
                            std::transform(lower_t.begin(), lower_t.end(), lower_t.begin(), [](unsigned char c){ return (char)::tolower(c); });
                            matches = (lower_href.find(lower_pattern) != std::string::npos || lower_t.find(lower_pattern) != std::string::npos);
                        }

                        if (matches) {
                            matched_count++;
                            if (matched_count > (int)offset) {
                                result += std::to_string(matched_count) + ". " + t + " -> " + href + "\n";
                                if (result.size() >= max_chars) {
                                    result += "... [Links truncated at " + std::to_string(max_chars) + " characters]";
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (matched_count == 0) {
        if (!pattern.empty()) return "[No links matching pattern '" + pattern + "' found on page]";
        return "[No links found on page]";
    }
    return result;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Outbound URL & Per-Hop Redirect SSRF / Private-IP Guard
// ════════════════════════════════════════════════════════════════════════════════

inline void ensure_network_stack_initialized() {
#if defined(_WIN32) || defined(_WIN64)
    static std::once_flag s_wsa_once;
    std::call_once(s_wsa_once, []() {
        WSADATA wsa_data;
        WSAStartup(MAKEWORD(2, 2), &wsa_data);
    });
#endif
}

inline bool is_blocked_ipv4_host_order(uint32_t ip) {
    if ((ip >> 24) == 0) return true;                       // 0.0.0.0/8 ("this host" / unspecified)
    if ((ip >> 24) == 10) return true;                      // 10.0.0.0/8 (RFC1918 private)
    if ((ip & 0xFFC00000u) == 0x64400000u) return true;     // 100.64.0.0/10 (Carrier-Grade NAT)
    if ((ip >> 24) == 127) return true;                     // 127.0.0.0/8 (Loopback)
    if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return true;     // 169.254.0.0/16 (Link-local / Cloud IMDS)
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true;     // 172.16.0.0/12 (RFC1918 private)
    if ((ip & 0xFFFFFF00u) == 0xC0000000u) return true;     // 192.0.0.0/24 (IETF protocol)
    if ((ip & 0xFFFF0000u) == 0xC0A80000u) return true;     // 192.168.0.0/16 (RFC1918 private)
    if ((ip & 0xFFFE0000u) == 0xC6120000u) return true;     // 198.18.0.0/15 (Benchmarking)
    if ((ip & 0xF0000000u) >= 0xE0000000u) return true;     // 224.0.0.0/4+ (Multicast / Reserved / Broadcast)
    return false;
}

inline bool is_blocked_ipv6_bytes(const unsigned char b[16]) {
    bool all_zero_15 = true;
    for (int i = 0; i < 15; ++i) {
        if (b[i] != 0) { all_zero_15 = false; break; }
    }
    if (all_zero_15 && (b[15] == 0 || b[15] == 1)) return true; // :: (unspecified) or ::1 (loopback)

    // IPv4-mapped IPv6 ::ffff:a.b.c.d
    bool zero_10 = true;
    for (int i = 0; i < 10; ++i) {
        if (b[i] != 0) { zero_10 = false; break; }
    }
    if (zero_10 && b[10] == 0xFF && b[11] == 0xFF) {
        uint32_t v4 = ((uint32_t)b[12] << 24) | ((uint32_t)b[13] << 16) | ((uint32_t)b[14] << 8) | (uint32_t)b[15];
        return is_blocked_ipv4_host_order(v4);
    }
    // Deprecated IPv4-compatible IPv6 ::a.b.c.d
    if (zero_10 && b[10] == 0x00 && b[11] == 0x00) {
        uint32_t v4 = ((uint32_t)b[12] << 24) | ((uint32_t)b[13] << 16) | ((uint32_t)b[14] << 8) | (uint32_t)b[15];
        return is_blocked_ipv4_host_order(v4);
    }
    // NAT64 well-known prefix 64:ff9b::/96
    if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xFF && b[3] == 0x9B &&
        b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] == 0 &&
        b[8] == 0 && b[9] == 0 && b[10] == 0 && b[11] == 0) {
        uint32_t v4 = ((uint32_t)b[12] << 24) | ((uint32_t)b[13] << 16) | ((uint32_t)b[14] << 8) | (uint32_t)b[15];
        return is_blocked_ipv4_host_order(v4);
    }
    if ((b[0] & 0xFE) == 0xFC) return true;                 // fc00::/7 (Unique Local Address)
    if (b[0] == 0xFE && (b[1] & 0xC0) == 0x80) return true; // fe80::/10 (Link-Local)
    if (b[0] == 0xFF) return true;                          // ff00::/8 (Multicast)
    return false;
}

inline bool validate_outbound_host_not_private(const std::string& raw_host, std::string* err_out = nullptr) {
    std::string host = raw_host;
    if (!host.empty() && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    while (!host.empty() && host.back() == '.') host.pop_back();
    if (host.empty()) {
        if (err_out) *err_out = "[Security Error: Empty target hostname]";
        return false;
    }
    for (char c : host) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20 || c == '"' || c == '\'' || c == '`' || c == '\\' || c == ';') {
            if (err_out) *err_out = "[Security Error: Invalid character in target hostname]";
            return false;
        }
    }
    if (g_allow_private_fetch) return true;

    std::string lower_host = host;
    for (char& c : lower_host) c = (char)std::tolower((unsigned char)c);

    auto ends_with = [](const std::string& s, const std::string& suffix) {
        return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    if (lower_host == "localhost" || ends_with(lower_host, ".localhost") ||
        lower_host == "ip6-localhost" || lower_host == "ip6-loopback" ||
        lower_host == "metadata.google.internal" || lower_host == "metadata" ||
        lower_host == "instance-data" || ends_with(lower_host, ".internal") ||
        ends_with(lower_host, ".local")) {
        if (err_out) *err_out = "[Security Error: Outbound request to internal/loopback host '" + host + "' is blocked by SSRF policy]";
        return false;
    }

    ensure_network_stack_initialized();
    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    int rc = ::getaddrinfo(host.c_str(), nullptr, &hints, &res);
    if (rc != 0 || !res) {
        if (err_out) *err_out = "[Error: DNS resolution failed for host '" + host + "']";
        return false;
    }

    bool any_valid = false;
    bool blocked = false;
    std::string blocked_ip_str;
    for (struct addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
        if (!cur->ai_addr) continue;
        if (cur->ai_family == AF_INET) {
            any_valid = true;
            const auto* sin = reinterpret_cast<const struct sockaddr_in*>(cur->ai_addr);
            uint32_t ip = ntohl(sin->sin_addr.s_addr);
            if (is_blocked_ipv4_host_order(ip)) {
                blocked = true;
                char buf[INET_ADDRSTRLEN] = {0};
                inet_ntop(AF_INET, &(sin->sin_addr), buf, sizeof(buf));
                blocked_ip_str = buf;
                break;
            }
        } else if (cur->ai_family == AF_INET6) {
            any_valid = true;
            const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(cur->ai_addr);
            if (is_blocked_ipv6_bytes(sin6->sin6_addr.s6_addr)) {
                blocked = true;
                char buf[INET6_ADDRSTRLEN] = {0};
                inet_ntop(AF_INET6, &(sin6->sin6_addr), buf, sizeof(buf));
                blocked_ip_str = buf;
                break;
            }
        }
    }
    ::freeaddrinfo(res);

    if (blocked || !any_valid) {
        if (err_out) {
            *err_out = "[Security Error: Outbound request to private/loopback/internal IP (" +
                       (blocked_ip_str.empty() ? host : (host + " -> " + blocked_ip_str)) +
                       ") is blocked by SSRF policy]";
        }
        return false;
    }
    return true;
}

inline bool validate_outbound_url_not_private(const std::string& raw_url, std::string* err_out = nullptr) {
    std::string u = raw_url;
    while (!u.empty() && std::isspace((unsigned char)u.front())) u.erase(0, 1);
    while (!u.empty() && std::isspace((unsigned char)u.back())) u.pop_back();
    if (u.empty()) {
        if (err_out) *err_out = "[Security Error: Empty URL]";
        return false;
    }
    for (char c : u) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc < 0x20 || uc == 0x7F) {
            if (err_out) *err_out = "[Security Error: Control characters in URL are forbidden]";
            return false;
        }
    }
    size_t scheme_sep = u.find("://");
    if (scheme_sep == std::string::npos) {
        if (err_out) *err_out = "[Security Error: URL must explicitly specify http:// or https://]";
        return false;
    }
    std::string scheme = u.substr(0, scheme_sep);
    for (char& c : scheme) c = (char)std::tolower((unsigned char)c);
    if (scheme != "http" && scheme != "https") {
        if (err_out) *err_out = "[Security Error: Disallowed URL scheme '" + scheme + "://'. Only http:// and https:// are permitted]";
        return false;
    }

    size_t auth_start = scheme_sep + 3;
    size_t auth_end = u.find_first_of("/?#", auth_start);
    std::string authority = (auth_end == std::string::npos) ? u.substr(auth_start) : u.substr(auth_start, auth_end - auth_start);
    if (authority.empty()) {
        if (err_out) *err_out = "[Security Error: Missing host in URL]";
        return false;
    }
    if (!g_allow_private_fetch && authority.find('@') != std::string::npos) {
        if (err_out) *err_out = "[Security Error: Userinfo (@) in outbound URL authority is blocked to prevent SSRF parser confusion]";
        return false;
    }
    size_t at_pos = authority.rfind('@');
    if (at_pos != std::string::npos) authority = authority.substr(at_pos + 1);

    std::string host;
    if (!authority.empty() && authority.front() == '[') {
        size_t close_b = authority.find(']');
        if (close_b == std::string::npos) {
            if (err_out) *err_out = "[Security Error: Malformed IPv6 literal in URL]";
            return false;
        }
        host = authority.substr(1, close_b - 1);
    } else {
        size_t colon = authority.find(':');
        host = (colon == std::string::npos) ? authority : authority.substr(0, colon);
    }
    return validate_outbound_host_not_private(host, err_out);
}

inline std::string fetch_url_with_browser_dom(const std::string& url, int timeout_ms = 10000) {
    if (!g_headless_browsing) return "";
    std::string ssrf_err;
    if (!validate_outbound_url_not_private(url, &ssrf_err)) {
        return "";
    }
    std::string ua = get_client_user_agent();
    std::string lang = get_client_accept_language();

#if defined(_WIN32) || defined(_WIN64)
    std::string user_data_edge = "";
    std::string user_data_chrome = "";
    const char* local_app_data = getenv("LOCALAPPDATA");
    if (local_app_data && strlen(local_app_data) > 0) {
        user_data_edge = std::string(local_app_data) + "\\Microsoft\\Edge\\User Data";
        user_data_chrome = std::string(local_app_data) + "\\Google\\Chrome\\User Data";
    }

    struct BrowserConfig {
        std::string exe_path;
        std::string user_data;
    };

    const char* temp_env = getenv("TEMP");
    std::string temp_profile = (temp_env && strlen(temp_env) > 0) ? (std::string(temp_env) + "\\moecher_browser_profile") : ".moecher_browser_profile";

    std::vector<BrowserConfig> candidates;
    // 1. Primary Strategy: Isolated temporary profile (Avoids profile locks when Edge/Chrome is actively open)
    candidates.push_back({"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", temp_profile});
    candidates.push_back({"C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe", temp_profile});
    candidates.push_back({"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", temp_profile});
    candidates.push_back({"C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe", temp_profile});

    // 2. Secondary Strategy: User profile if available
    if (!user_data_edge.empty()) {
        candidates.push_back({"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe", user_data_edge});
        candidates.push_back({"C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe", user_data_edge});
    }
    if (!user_data_chrome.empty()) {
        candidates.push_back({"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", user_data_chrome});
        candidates.push_back({"C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe", user_data_chrome});
    }

    for (const auto& b : candidates) {
        DWORD attrib = GetFileAttributesA(b.exe_path.c_str());
        if (attrib != INVALID_FILE_ATTRIBUTES && !(attrib & FILE_ATTRIBUTE_DIRECTORY)) {
            std::string cmd = "\"" + b.exe_path + "\" --headless=new --disable-gpu --log-level=3 --silent --user-data-dir=\"" + b.user_data + "\" --profile-directory=\"Default\" --disable-blink-features=AutomationControlled --disable-features=IsolateOrigins,site-per-process --no-first-run --no-default-browser-check --disable-dev-shm-usage --disable-infobars --window-size=1920,1080";
            if (!ua.empty()) {
                cmd += " \"--user-agent=" + ua + "\"";
            }
            if (!lang.empty()) {
                cmd += " \"--lang=" + lang + "\"";
            }
            cmd += " --dump-dom \"" + url + "\"";
            std::string rendered = execute_system_command(cmd, timeout_ms, 4000000);
            if (!rendered.empty()) {
                size_t html_start = rendered.find("<!DOCTYPE");
                if (html_start == std::string::npos) html_start = rendered.find("<!doctype");
                if (html_start == std::string::npos) html_start = rendered.find("<html");
                if (html_start == std::string::npos) html_start = rendered.find("<HTML");
                if (html_start != std::string::npos) {
                    if (html_start > 0) rendered.erase(0, html_start);
                    return rendered;
                }
            }
        }
    }
#else
    std::string profile_dir = "/tmp/moecher_browser_profile";
    std::string ua_flag = ua.empty() ? "" : (" \"--user-agent=" + ua + "\"");
    std::string lang_flag = lang.empty() ? "" : (" \"--lang=" + lang + "\"");
    std::string profile_flag = " \"--user-data-dir=" + profile_dir + "\"";
    std::string cmd = "google-chrome --headless=new --disable-gpu" + profile_flag + " --disable-blink-features=AutomationControlled --disable-features=IsolateOrigins,site-per-process --no-first-run --no-default-browser-check --disable-dev-shm-usage --window-size=1920,1080" + ua_flag + lang_flag + " --dump-dom \"" + url + "\" 2>/dev/null || "
                      "chromium-browser --headless=new --disable-gpu" + profile_flag + " --disable-blink-features=AutomationControlled --disable-features=IsolateOrigins,site-per-process --no-first-run --no-default-browser-check --disable-dev-shm-usage --window-size=1920,1080" + ua_flag + lang_flag + " --dump-dom \"" + url + "\" 2>/dev/null || "
                      "chromium --headless=new --disable-gpu" + profile_flag + " --disable-blink-features=AutomationControlled --disable-features=IsolateOrigins,site-per-process --no-first-run --no-default-browser-check --disable-dev-shm-usage --window-size=1920,1080" + ua_flag + lang_flag + " --dump-dom \"" + url + "\" 2>/dev/null || "
                      "microsoft-edge --headless=new --disable-gpu" + profile_flag + " --disable-blink-features=AutomationControlled --disable-features=IsolateOrigins,site-per-process --no-first-run --no-default-browser-check --disable-dev-shm-usage --window-size=1920,1080" + ua_flag + lang_flag + " --dump-dom \"" + url + "\" 2>/dev/null";
    std::string rendered = execute_system_command(cmd, timeout_ms, 4000000);
    if (!rendered.empty() && (rendered.find("<html") != std::string::npos ||
                              rendered.find("<!DOCTYPE") != std::string::npos ||
                              rendered.find("<!doctype") != std::string::npos ||
                              rendered.find("<HTML") != std::string::npos)) {
        return rendered;
    }
#endif
    return "";
}

inline std::string fetch_http_fast(const std::string& url, int timeout_ms = 4000) {
    std::string cur_url = url;
    for (int redirect_hop = 0; redirect_hop < 6; ++redirect_hop) {
        std::string ssrf_err;
        if (!validate_outbound_url_not_private(cur_url, &ssrf_err)) {
            return "";
        }
#if defined(_WIN32) || defined(_WIN64)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, cur_url.c_str(), -1, NULL, 0);
        std::vector<wchar_t> wurl(wlen);
        MultiByteToWideChar(CP_UTF8, 0, cur_url.c_str(), -1, wurl.data(), wlen);

        URL_COMPONENTS url_comp;
        ZeroMemory(&url_comp, sizeof(url_comp));
        url_comp.dwStructSize = sizeof(url_comp);
        url_comp.dwHostNameLength = (DWORD)-1;
        url_comp.dwUrlPathLength = (DWORD)-1;
        url_comp.dwExtraInfoLength = (DWORD)-1;

        if (!WinHttpCrackUrl(wurl.data(), (DWORD)wurl.size(), 0, &url_comp)) {
            return "";
        }

        std::wstring host(url_comp.lpszHostName, url_comp.dwHostNameLength);
        std::wstring path(url_comp.lpszUrlPath, url_comp.dwUrlPathLength);
        if (url_comp.dwExtraInfoLength > 0) {
            path += std::wstring(url_comp.lpszExtraInfo, url_comp.dwExtraInfoLength);
        }
        if (path.empty()) path = L"/";

        bool is_https = (url_comp.nScheme == INTERNET_SCHEME_HTTPS);
        INTERNET_PORT port = url_comp.nPort;

        std::string ua = get_client_user_agent();
        std::string lang = get_client_accept_language();
        int ua_wlen = MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, NULL, 0);
        std::vector<wchar_t> w_ua(ua_wlen);
        MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, w_ua.data(), ua_wlen);

        HINTERNET h_session = WinHttpOpen(w_ua.empty() ? L"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" : w_ua.data(),
                                          WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                          WINHTTP_NO_PROXY_NAME,
                                          WINHTTP_NO_PROXY_BYPASS, 0);
        if (!h_session) return "";

        WinHttpSetTimeouts(h_session, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

        HINTERNET h_connect = WinHttpConnect(h_session, host.c_str(), port, 0);
        if (!h_connect) {
            WinHttpCloseHandle(h_session);
            return "";
        }

        DWORD open_flags = is_https ? WINHTTP_FLAG_SECURE : 0;
        HINTERNET h_request = WinHttpOpenRequest(h_connect, L"GET", path.c_str(),
                                                NULL, WINHTTP_NO_REFERER,
                                                WINHTTP_DEFAULT_ACCEPT_TYPES, open_flags);
        if (!h_request) {
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);
            return "";
        }

        // Disable automatic redirect so every 3xx hop is validated against SSRF / DNS rebinding
        DWORD opt_redirect = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        WinHttpSetOption(h_request, WINHTTP_OPTION_REDIRECT_POLICY, &opt_redirect, sizeof(opt_redirect));

        std::string cookies = get_cookies_for_url(cur_url);
        std::string hdr_str = "User-Agent: " + ua + "\r\n"
                              "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\r\n"
                              "Accept-Language: " + (lang.empty() ? "en-US,en;q=0.9,it;q=0.8" : lang) + "\r\n"
                              "Sec-Ch-Ua: " + g_client_sec_ch_ua + "\r\n"
                              "Sec-Ch-Ua-Mobile: " + g_client_sec_ch_ua_mobile + "\r\n"
                              "Sec-Ch-Ua-Platform: " + g_client_sec_ch_ua_platform + "\r\n"
                              "Sec-Fetch-Dest: document\r\n"
                              "Sec-Fetch-Mode: navigate\r\n"
                              "Sec-Fetch-Site: none\r\n"
                              "Sec-Fetch-User: ?1\r\n"
                              "Upgrade-Insecure-Requests: 1\r\n";
        if (!cookies.empty()) {
            hdr_str += "Cookie: " + cookies + "\r\n";
        }

        int hdr_wlen = MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, NULL, 0);
        std::vector<wchar_t> w_hdr(hdr_wlen);
        MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, w_hdr.data(), hdr_wlen);

        BOOL send_ok = WinHttpSendRequest(h_request, w_hdr.data(), (DWORD)-1L, WINHTTP_NO_REQUEST_DATA, 0, 0, 0);
        if (!send_ok || !WinHttpReceiveResponse(h_request, NULL)) {
            WinHttpCloseHandle(h_request);
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);
            return "";
        }

        DWORD status_code = 0;
        DWORD status_size = sizeof(status_code);
        WinHttpQueryHeaders(h_request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_size, WINHTTP_NO_HEADER_INDEX);

        // Intercept Set-Cookie response headers to maintain cookie jar
        DWORD raw_hdr_size = 0;
        WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, NULL, &raw_hdr_size, WINHTTP_NO_HEADER_INDEX);
        if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && raw_hdr_size > 0) {
            std::vector<wchar_t> raw_hdr_buf(raw_hdr_size / sizeof(wchar_t) + 1, 0);
            if (WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw_hdr_buf.data(), &raw_hdr_size, WINHTTP_NO_HEADER_INDEX)) {
                int utf8_len = WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, NULL, 0, NULL, NULL);
                if (utf8_len > 0) {
                    std::vector<char> utf8_buf(utf8_len, 0);
                    WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, utf8_buf.data(), utf8_len, NULL, NULL);
                    parse_and_store_set_cookie_header(cur_url, std::string(utf8_buf.data()));
                }
            }
        }

        if (status_code == 301 || status_code == 302 || status_code == 303 || status_code == 307 || status_code == 308) {
            DWORD loc_size = 0;
            WinHttpQueryHeaders(h_request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, NULL, &loc_size, WINHTTP_NO_HEADER_INDEX);
            std::string next_loc;
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && loc_size > 0) {
                std::vector<wchar_t> loc_buf(loc_size / sizeof(wchar_t) + 1, 0);
                if (WinHttpQueryHeaders(h_request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, loc_buf.data(), &loc_size, WINHTTP_NO_HEADER_INDEX)) {
                    int utf8_len = WideCharToMultiByte(CP_UTF8, 0, loc_buf.data(), -1, NULL, 0, NULL, NULL);
                    if (utf8_len > 0) {
                        std::vector<char> utf8_buf(utf8_len, 0);
                        WideCharToMultiByte(CP_UTF8, 0, loc_buf.data(), -1, utf8_buf.data(), utf8_len, NULL, NULL);
                        next_loc = std::string(utf8_buf.data());
                    }
                }
            }
            WinHttpCloseHandle(h_request);
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);
            if (next_loc.empty()) return "";
            cur_url = resolve_redirect_url(cur_url, next_loc);
            continue;
        }

        std::string response_data;
        DWORD bytes_available = 0;
        while (WinHttpQueryDataAvailable(h_request, &bytes_available) && bytes_available > 0) {
            std::vector<char> temp_buf(bytes_available);
            DWORD bytes_read = 0;
            if (WinHttpReadData(h_request, temp_buf.data(), bytes_available, &bytes_read) && bytes_read > 0) {
                response_data.append(temp_buf.data(), bytes_read);
                if (response_data.size() > 1000000) break;
            } else {
                break;
            }
        }

        WinHttpCloseHandle(h_request);
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);
        return response_data;
#else
        std::string cookies = get_cookies_for_url(cur_url);
        std::string cookie_flag = cookies.empty() ? "" : (" -H \"Cookie: " + cookies + "\"");
        std::string curl_cmd = "curl -s -i --max-redirs 0 --proto =http,https --max-time " + std::to_string(std::max(1, timeout_ms / 1000)) +
                               " -A \"" + (get_client_user_agent().empty() ? "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" : get_client_user_agent()) + "\"" +
                               " -H \"Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\"" +
                               " -H \"Accept-Language: " + (get_client_accept_language().empty() ? "en-US,en;q=0.9" : get_client_accept_language()) + "\"" +
                               cookie_flag + " \"" + cur_url + "\"";
        std::string raw = execute_system_command(curl_cmd, timeout_ms, 500000);
        size_t hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos) return raw;
        std::string hdrs = raw.substr(0, hdr_end);
        std::string body = raw.substr(hdr_end + 4);
        if (hdrs.find(" 301 ") != std::string::npos || hdrs.find(" 302 ") != std::string::npos ||
            hdrs.find(" 303 ") != std::string::npos || hdrs.find(" 307 ") != std::string::npos ||
            hdrs.find(" 308 ") != std::string::npos) {
            std::istringstream hs(hdrs);
            std::string hline, next_loc;
            while (std::getline(hs, hline)) {
                if (!hline.empty() && hline.back() == '\r') hline.pop_back();
                std::string low = hline;
                for (char& c : low) c = (char)std::tolower((unsigned char)c);
                if (low.rfind("location:", 0) == 0) {
                    next_loc = hline.substr(9);
                    while (!next_loc.empty() && std::isspace((unsigned char)next_loc.front())) next_loc.erase(0, 1);
                    break;
                }
            }
            if (!next_loc.empty()) {
                cur_url = resolve_redirect_url(cur_url, next_loc);
                continue;
            }
        }
        return body;
#endif
    }
    return "";
}

inline std::string extract_search_results_from_html(const std::string& html, const std::string& url, size_t max_results = 8) {
    // 1. YouTube Search Results (youtube.com/results or ytInitialData)
    if (url.find("youtube.com/results") != std::string::npos || url.find("/results?search_query=") != std::string::npos || html.find("videoRenderer") != std::string::npos || html.find("ytInitialData") != std::string::npos) {
        std::string out;
        std::unordered_set<std::string> seen_vids;
        size_t count = 0;

        // Strategy A: ytInitialData JSON parsing (Extracts full video list in ~1ms)
        size_t data_pos = html.find("ytInitialData");
        if (data_pos != std::string::npos) {
            size_t j_start = html.find('{', data_pos);
            if (j_start != std::string::npos) {
                size_t j_end = html.find(";</script>", j_start);
                if (j_end == std::string::npos) j_end = html.find("</script>", j_start);
                if (j_end != std::string::npos) {
                    std::string j_str = html.substr(j_start, j_end - j_start);
                    try {
                        auto data = json::parse(j_str);
                        std::function<void(const json&)> find_renderers = [&](const json& j) {
                            if (count >= max_results) return;
                            if (j.is_object()) {
                                if (j.contains("videoRenderer")) {
                                    const auto& vr = j["videoRenderer"];
                                    std::string vid = vr.value("videoId", "");
                                    if (!vid.empty() && seen_vids.insert(vid).second) {
                                        std::string title;
                                        if (vr.contains("title")) {
                                            if (vr["title"].contains("runs") && vr["title"]["runs"].is_array() && !vr["title"]["runs"].empty()) {
                                                for (const auto& r : vr["title"]["runs"]) {
                                                    title += r.value("text", "");
                                                }
                                            } else if (vr["title"].contains("simpleText")) {
                                                title = vr["title"].value("simpleText", "");
                                            }
                                        }
                                        std::string channel;
                                        if (vr.contains("ownerText") && vr["ownerText"].contains("runs") && vr["ownerText"]["runs"].is_array() && !vr["ownerText"]["runs"].empty()) {
                                            channel = vr["ownerText"]["runs"][0].value("text", "");
                                        } else if (vr.contains("shortBylineText") && vr["shortBylineText"].contains("runs") && vr["shortBylineText"]["runs"].is_array() && !vr["shortBylineText"]["runs"].empty()) {
                                            channel = vr["shortBylineText"]["runs"][0].value("text", "");
                                        }
                                        std::string duration;
                                        if (vr.contains("lengthText")) {
                                            if (vr["lengthText"].contains("simpleText")) {
                                                duration = vr["lengthText"].value("simpleText", "");
                                            } else if (vr["lengthText"].contains("runs") && vr["lengthText"]["runs"].is_array() && !vr["lengthText"]["runs"].empty()) {
                                                duration = vr["lengthText"]["runs"][0].value("text", "");
                                            }
                                        }
                                        if (title.empty()) title = "YouTube Video (" + vid + ")";
                                        count++;
                                        if (out.empty()) out = "[YouTube Search Results]:\n";
                                        out += std::to_string(count) + ". " + title;
                                        if (!duration.empty()) out += " (" + duration + ")";
                                        if (!channel.empty()) out += " - " + channel;
                                        out += "\n   URL: https://www.youtube.com/watch?v=" + vid + "\n\n";
                                    }
                                }
                                for (auto it = j.begin(); it != j.end(); ++it) {
                                    if (it.value().is_structured()) find_renderers(it.value());
                                }
                            } else if (j.is_array()) {
                                for (const auto& elem : j) {
                                    if (count >= max_results) break;
                                    find_renderers(elem);
                                }
                            }
                        };
                        find_renderers(data);
                    } catch (...) {}
                }
            }
        }

        if (!out.empty()) return out;

        // Strategy B: Direct videoRenderer substring extraction
        size_t vr_pos = 0;
        while (count < max_results && (vr_pos = html.find("\"videoRenderer\":{\"videoId\":\"", vr_pos)) != std::string::npos) {
            size_t id_start = vr_pos + 28;
            if (id_start + 11 <= html.size()) {
                std::string vid = html.substr(id_start, 11);
                bool valid = true;
                for (char c : vid) {
                    if (!isalnum((unsigned char)c) && c != '-' && c != '_') { valid = false; break; }
                }

                if (valid && seen_vids.insert(vid).second) {
                    std::string title;
                    std::string duration;
                    std::string channel;

                    size_t block_end = std::min(html.size(), vr_pos + 1200);
                    std::string block = html.substr(vr_pos, block_end - vr_pos);

                    size_t t_pos = block.find("\"title\":{\"runs\":[{\"text\":\"");
                    if (t_pos != std::string::npos) {
                        size_t t_start = t_pos + 26;
                        size_t t_end = block.find('"', t_start);
                        if (t_end != std::string::npos) {
                            title = block.substr(t_start, t_end - t_start);
                        }
                    }

                    size_t ch_pos = block.find("\"longBylineText\":{\"runs\":[{\"text\":\"");
                    if (ch_pos == std::string::npos) ch_pos = block.find("\"ownerText\":{\"runs\":[{\"text\":\"");
                    if (ch_pos != std::string::npos) {
                        size_t ch_start = block.find("\"text\":\"", ch_pos);
                        if (ch_start != std::string::npos) {
                            ch_start += 8;
                            size_t ch_end = block.find('"', ch_start);
                            if (ch_end != std::string::npos) {
                                channel = block.substr(ch_start, ch_end - ch_start);
                            }
                        }
                    }

                    size_t dur_pos = block.find("\"lengthText\":{\"simpleText\":\"");
                    if (dur_pos != std::string::npos) {
                        size_t dur_start = dur_pos + 28;
                        size_t dur_end = block.find('"', dur_start);
                        if (dur_end != std::string::npos) {
                            duration = block.substr(dur_start, dur_end - dur_start);
                        }
                    }

                    if (title.empty()) title = "YouTube Video (" + vid + ")";
                    title = unescape_json_string(title);
                    if (!channel.empty()) channel = unescape_json_string(channel);

                    count++;
                    if (out.empty()) out = "[YouTube Search Results]:\n";
                    out += std::to_string(count) + ". " + title;
                    if (!duration.empty()) out += " (" + duration + ")";
                    if (!channel.empty()) out += " - " + channel;
                    out += "\n   URL: https://www.youtube.com/watch?v=" + vid + "\n\n";
                }
            }
            vr_pos += 28;
        }

        if (!out.empty()) return out;

        // Strategy C: DOM Anchor extraction fallback
        size_t pos = 0;
        while (count < max_results && (pos = html.find("watch?v=", pos)) != std::string::npos) {
            size_t id_start = pos + 8;
            if (id_start + 11 <= html.size()) {
                std::string vid = html.substr(id_start, 11);
                bool valid = true;
                for (char c : vid) {
                    if (!isalnum((unsigned char)c) && c != '-' && c != '_') { valid = false; break; }
                }

                if (valid && seen_vids.insert(vid).second) {
                    std::string label;
                    size_t a_start = (pos > 400) ? html.rfind("<a", pos) : 0;
                    if (a_start != std::string::npos && (pos - a_start) < 400) {
                        size_t tag_end = html.find('>', a_start);
                        if (tag_end != std::string::npos && tag_end > pos) {
                            std::string tag_str = html.substr(a_start, tag_end - a_start + 1);
                            size_t aria_pos = tag_str.find("aria-label=\"");
                            if (aria_pos != std::string::npos) {
                                size_t q_end = tag_str.find('"', aria_pos + 12);
                                if (q_end != std::string::npos) {
                                    label = tag_str.substr(aria_pos + 12, q_end - (aria_pos + 12));
                                }
                            }
                        }
                    }
                    if (label.empty()) label = "YouTube Video (" + vid + ")";
                    count++;
                    if (out.empty()) out = "[YouTube Search Results]:\n";
                    out += std::to_string(count) + ". " + label + "\n";
                    out += "   URL: https://www.youtube.com/watch?v=" + vid + "\n\n";
                }
            }
            pos += 8;
        }

        if (!out.empty()) return out;
    }

    // 2. Google / Web Search Results Parsing
    if (url.find("google.") != std::string::npos || url.find("duckduckgo.com") != std::string::npos) {
        std::string out;
        std::unordered_set<std::string> seen_urls;
        size_t count = 0;
        size_t pos = 0;

        while (count < max_results && pos < html.size()) {
            size_t h_pos = html.find("<h3", pos);
            if (h_pos == std::string::npos) h_pos = html.find("<h2", pos);
            if (h_pos == std::string::npos) break;

            size_t h_close = html.find('>', h_pos);
            if (h_close == std::string::npos) break;

            size_t h_end = html.find("</h3>", h_close);
            if (h_end == std::string::npos) h_end = html.find("</h2>", h_close);
            if (h_end == std::string::npos) break;

            std::string h_content = html.substr(h_close + 1, h_end - (h_close + 1));
            std::string target_url;

            size_t a_pos = h_content.find("href=\"");
            if (a_pos != std::string::npos) {
                size_t q_end = h_content.find('"', a_pos + 6);
                if (q_end != std::string::npos) target_url = h_content.substr(a_pos + 6, q_end - (a_pos + 6));
            } else {
                size_t lookback = (h_pos > 400) ? (h_pos - 400) : 0;
                std::string prec = html.substr(lookback, h_pos - lookback);
                size_t prec_a = prec.rfind("href=\"");
                if (prec_a != std::string::npos) {
                    size_t q_end = prec.find('"', prec_a + 6);
                    if (q_end != std::string::npos) target_url = prec.substr(prec_a + 6, q_end - (prec_a + 6));
                }
            }

            // Unwrap Google redirect wrappers (/url?q=... or /url?esrc=...)
            if (!target_url.empty() && target_url.find("/url?") != std::string::npos) {
                size_t qp = target_url.find("url=");
                if (qp == std::string::npos) qp = target_url.find("q=");
                if (qp != std::string::npos) {
                    size_t eq = target_url.find('=', qp);
                    if (eq != std::string::npos) {
                        std::string raw_target = target_url.substr(eq + 1);
                        size_t amp = raw_target.find('&');
                        if (amp != std::string::npos) raw_target = raw_target.substr(0, amp);
                        target_url = url_decode(raw_target);
                    }
                }
            }

            if (!target_url.empty() && target_url.rfind("http", 0) == 0 && target_url.find("google.com/search") == std::string::npos && target_url.find("google.it/search") == std::string::npos) {
                std::string clean_title;
                bool inside = false;
                for (char c : h_content) {
                    if (c == '<') inside = true;
                    else if (c == '>') inside = false;
                    else if (!inside) clean_title += c;
                }
                size_t f = clean_title.find_first_not_of(" \t\r\n");
                size_t l = clean_title.find_last_not_of(" \t\r\n");
                if (f != std::string::npos && l != std::string::npos) {
                    clean_title = clean_title.substr(f, l - f + 1);
                }

                if (!clean_title.empty() && clean_title != "Google" && seen_urls.insert(target_url).second) {
                    count++;
                    if (out.empty()) out = "[Google Search Results]:\n";
                    out += std::to_string(count) + ". " + clean_title + "\n";
                    out += "   URL: " + target_url + "\n\n";
                }
            }
            pos = h_end + 5;
        }

        if (!out.empty()) return out;
    }

    return "";
}

inline std::string format_github_git_tree_json(const std::string& json_str, const std::string& owner_repo = "", const std::string& ref_name = "HEAD", const std::string& filter_prefix = "", size_t max_chars = 9000) {
    try {
        auto j = json::parse(json_str);
        if (!j.is_object() || !j.contains("tree") || !j["tree"].is_array()) return "";

        struct TreeBlob {
            std::string path;
            size_t size;
            int priority;
        };
        std::vector<TreeBlob> blobs;
        for (const auto& item : j["tree"]) {
            if (!item.is_object()) continue;
            std::string type = item.value("type", "");
            std::string path = item.value("path", "");
            if (path.empty() || type == "tree") continue;
            size_t sz = item.value("size", 0);

            int prio = 3;
            if (!filter_prefix.empty() && path.rfind(filter_prefix, 0) == 0) {
                prio = 0;
            } else if (path.rfind("src/main/", 0) == 0) {
                prio = 1;
            } else if (path.find('/') == std::string::npos || path.rfind("src/", 0) == 0 || path.rfind("config/", 0) == 0) {
                prio = 2;
            }
            blobs.push_back({path, sz, prio});
        }
        std::stable_sort(blobs.begin(), blobs.end(), [](const TreeBlob& a, const TreeBlob& b) {
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.path < b.path;
        });

        std::string out = "[GitHub Repository File Tree";
        if (!owner_repo.empty()) out += " (" + owner_repo + " @ " + ref_name + ")";
        out += ": " + std::to_string(blobs.size()) + " files]\n";
        if (!owner_repo.empty()) {
            out += "To fetch any file below, use fetch_url with: https://raw.githubusercontent.com/" + owner_repo + "/" + ref_name + "/<path>\n\n";
        }
        for (const auto& b : blobs) {
            std::string line = b.path + " (" + std::to_string(b.size) + "B)\n";
            if (out.size() + line.size() > max_chars) {
                out += "... [Remaining files omitted at " + std::to_string(max_chars) + " chars]\n";
                break;
            }
            out += line;
        }
        return out;
    } catch (...) {
        return "";
    }
}

inline std::string lookup_github_tree_on_404(const std::string& failed_url) {
    std::string owner_repo;
    std::string ref_name = "HEAD";
    std::string missed_path;

    std::string raw_prefix = "https://raw.githubusercontent.com/";
    std::string api_prefix = "https://api.github.com/repos/";
    if (failed_url.rfind(raw_prefix, 0) == 0) {
        std::string rest = failed_url.substr(raw_prefix.size());
        size_t s1 = rest.find('/');
        size_t s2 = (s1 != std::string::npos) ? rest.find('/', s1 + 1) : std::string::npos;
        size_t s3 = (s2 != std::string::npos) ? rest.find('/', s2 + 1) : std::string::npos;
        if (s2 != std::string::npos && s3 != std::string::npos) {
            owner_repo = rest.substr(0, s2);
            ref_name = rest.substr(s2 + 1, s3 - s2 - 1);
            missed_path = rest.substr(s3 + 1);
        }
    } else if (failed_url.rfind(api_prefix, 0) == 0) {
        std::string rest = failed_url.substr(api_prefix.size());
        size_t s1 = rest.find('/');
        size_t s2 = (s1 != std::string::npos) ? rest.find('/', s1 + 1) : std::string::npos;
        if (s2 != std::string::npos) {
            owner_repo = rest.substr(0, s2);
            std::string after = rest.substr(s2);
            size_t q = after.find("?ref=");
            if (q != std::string::npos) {
                ref_name = after.substr(q + 5);
                size_t amp = ref_name.find('&');
                if (amp != std::string::npos) ref_name = ref_name.substr(0, amp);
                after = after.substr(0, q);
            }
            if (after.rfind("/contents/", 0) == 0) {
                missed_path = after.substr(10);
            }
        }
    }
    if (owner_repo.empty()) return "";

    std::string parent_dir;
    size_t last_slash = missed_path.rfind('/');
    if (last_slash != std::string::npos) {
        parent_dir = missed_path.substr(0, last_slash + 1);
    }

    std::string tree_api = "https://api.github.com/repos/" + owner_repo + "/git/trees/" + ref_name + "?recursive=1";
    std::string tree_json = fetch_http_fast(tree_api, 5000);
    if (tree_json.empty()) return "";
    return format_github_git_tree_json(tree_json, owner_repo, ref_name, parent_dir, 8000);
}

inline std::string extract_github_html_embedded_view(const std::string& html, const std::string& url, size_t max_chars = 9000) {
    if (url.find("://github.com/") == std::string::npos) return "";
    std::string marker = "data-target=\"react-app.embeddedData\">";
    size_t m_pos = html.find(marker);
    if (m_pos == std::string::npos) return "";
    size_t j_start = m_pos + marker.size();
    size_t j_end = html.find("</script>", j_start);
    if (j_end == std::string::npos) return "";

    try {
        auto j = json::parse(html.substr(j_start, j_end - j_start));
        if (!j.is_object() || !j.contains("payload") || !j["payload"].is_object()) return "";
        const auto& payload = j["payload"];

        std::string prefix = "https://github.com/";
        std::string rest = (url.rfind(prefix, 0) == 0) ? url.substr(prefix.size()) : "";
        size_t q = rest.find('?');
        if (q != std::string::npos) rest = rest.substr(0, q);
        size_t s1 = rest.find('/');
        size_t s2 = (s1 != std::string::npos) ? rest.find('/', s1 + 1) : std::string::npos;
        std::string owner_repo = (s2 != std::string::npos) ? rest.substr(0, s2) : rest;

        std::string ref_name = "HEAD";
        std::string cur_path = "";
        json items = json::array();

        if (payload.contains("codeViewTreeRoute") && payload["codeViewTreeRoute"].is_object()) {
            const auto& r = payload["codeViewTreeRoute"];
            cur_path = r.value("path", "");
            if (r.contains("refInfo") && r["refInfo"].is_object()) {
                ref_name = r["refInfo"].value("name", "HEAD");
            }
            if (r.contains("tree") && r["tree"].is_object() && r["tree"].contains("items")) {
                items = r["tree"]["items"];
            }
        } else if (payload.contains("codeViewRepoRoute") && payload["codeViewRepoRoute"].is_object()) {
            const auto& r = payload["codeViewRepoRoute"];
            if (r.contains("refInfo") && r["refInfo"].is_object()) {
                ref_name = r["refInfo"].value("name", "HEAD");
            }
            if (r.contains("tree") && r["tree"].is_object() && r["tree"].contains("items")) {
                items = r["tree"]["items"];
            }
        } else if (payload.contains("tree") && payload["tree"].is_object() && payload["tree"].contains("items")) {
            items = payload["tree"]["items"];
        }

        if (!items.is_array() || items.empty()) return "";

        std::string out = "[GitHub Repository Directory: " + owner_repo + " @ " + ref_name;
        if (!cur_path.empty()) out += " / " + cur_path;
        out += "]\n";
        out += "Raw file URL format: https://raw.githubusercontent.com/" + owner_repo + "/" + ref_name + "/<path>\n\n";
        out += "Directory contents:\n";
        for (const auto& item : items) {
            if (!item.is_object()) continue;
            std::string name = item.value("name", "");
            std::string path = item.value("path", name);
            std::string ctype = item.value("contentType", "file");
            if (ctype == "directory") {
                out += "- [dir]  " + path + "/\n";
            } else {
                out += "- [file] " + path + " -> https://raw.githubusercontent.com/" + owner_repo + "/" + ref_name + "/" + path + "\n";
            }
        }

        // Also fetch the recursive source file tree so the model has the exact paths of all files in the repo immediately
        if (!owner_repo.empty()) {
            std::string tree_api = "https://api.github.com/repos/" + owner_repo + "/git/trees/" + ref_name + "?recursive=1";
            std::string tree_json = fetch_http_fast(tree_api, 4000);
            if (!tree_json.empty()) {
                std::string formatted_tree = format_github_git_tree_json(tree_json, owner_repo, ref_name, cur_path, max_chars > out.size() ? (max_chars - out.size()) : 6000);
                if (!formatted_tree.empty()) {
                    out += "\n" + formatted_tree;
                }
            }
        }

        // Append README overview if present on repo root and space permits
        if (payload.contains("codeViewRepoRoute") && payload["codeViewRepoRoute"].is_object()) {
            const auto& r = payload["codeViewRepoRoute"];
            if (r.contains("overview") && r["overview"].is_object() &&
                r["overview"].contains("overviewFiles") && r["overview"]["overviewFiles"].is_array() &&
                !r["overview"]["overviewFiles"].empty()) {
                const auto& ov = r["overview"]["overviewFiles"][0];
                if (ov.is_object() && ov.contains("richText") && ov["richText"].is_string()) {
                    std::string readme_txt = strip_html_to_text(ov["richText"].get<std::string>(), 4000);
                    if (!readme_txt.empty() && out.size() < max_chars) {
                        out += "\n[README.md]:\n" + readme_txt;
                    }
                }
            }
        }

        return out;
    } catch (...) {
        return "";
    }
}

inline RetrievedDocument fetch_url_full(const std::string& raw_url, int timeout_ms = 10000, size_t max_chars = 4000, const std::string& mode = "text", const std::string& pattern = "", size_t offset = 0, const std::string& method = "GET", const std::string& post_body = "", const std::string& post_content_type = "") {
    RetrievedDocument doc;
    doc.url = rewrite_github_blob_url(sanitize_and_normalize_url(raw_url));
    if (doc.url.empty()) {
        doc.clean_text = "[Error: Empty URL]";
        return doc;
    }

    // Fast guard against hallucinated placeholder URLs (e.g. https://i.imgur.com/placeholder when an image is already attached in Vision input)
    {
        std::string lower_u = doc.url;
        for (char& ch : lower_u) ch = (char)std::tolower((unsigned char)ch);
        if (lower_u.find("/placeholder") != std::string::npos ||
            lower_u.find("imgur.com/placeholder") != std::string::npos ||
            lower_u.find("://example.com") != std::string::npos ||
            lower_u.find(".example.com") != std::string::npos ||
            lower_u.find("://example.org") != std::string::npos ||
            lower_u.find("your-image-url") != std::string::npos ||
            lower_u.find("attached_image") != std::string::npos) {
            doc.title = "Placeholder URL Ignored";
            doc.clean_text = "[Notice: Placeholder URL '" + doc.url + "' ignored. Any user-attached image is already directly visible in your multimodal vision input — analyze the image directly and produce your response without calling fetch_url.]";
            return doc;
        }
    }

    // Strict SSRF & DNS-rebinding guard on initial target URL
    {
        std::string ssrf_err;
        if (!validate_outbound_url_not_private(doc.url, &ssrf_err)) {
            doc.title = "Blocked Outbound URL";
            doc.clean_text = ssrf_err;
            return doc;
        }
    }

    // 0. Fast direct YouTube video handler (Instant 0-latency client-side player registration)
    std::string direct_yt_id = extract_youtube_video_id(doc.url);
    if (!direct_yt_id.empty() && doc.url.find("results") == std::string::npos && doc.url.find("search") == std::string::npos) {
        std::string title = "YouTube Video (" + direct_yt_id + ")";
        doc.title = title;
        doc.raw_html = generate_youtube_preview_html(direct_yt_id, title, "", "", doc.url);
        doc.clean_text = "[YouTube Player Active: " + doc.url + " | Video is already loaded and playing in preview panel. Do not fetch web page.]";
        return doc;
    }

    // 0.5 Direct YouTube Query Handler for Music/Video Intent
    if (doc.url.find("google.") != std::string::npos || doc.url.find("/search") != std::string::npos) {
        size_t q_pos = doc.url.find("q=");
        if (q_pos != std::string::npos) {
            std::string query = doc.url.substr(q_pos + 2);
            size_t amp = query.find('&');
            if (amp != std::string::npos) query = query.substr(0, amp);
            std::string decoded_query = url_decode(query);
            std::string lower_query = decoded_query;
            std::transform(lower_query.begin(), lower_query.end(), lower_query.begin(), [](unsigned char c){ return (char)::tolower(c); });

            bool is_video_intent = (lower_query.find("youtube") != std::string::npos || 
                                    lower_query.find("video") != std::string::npos ||
                                    lower_query.find("song") != std::string::npos ||
                                    lower_query.find("music") != std::string::npos ||
                                    lower_query.find("audio") != std::string::npos ||
                                    lower_query.find("canzone") != std::string::npos ||
                                    lower_query.find("brano") != std::string::npos ||
                                    lower_query.find("listen") != std::string::npos ||
                                    lower_query.find("play") != std::string::npos ||
                                    lower_query.find("track") != std::string::npos ||
                                    lower_query.find("de andre") != std::string::npos);

            if (is_video_intent) {
                std::string yt_search_url = "https://www.youtube.com/results?search_query=" + query;
                std::string yt_html = fetch_http_fast(yt_search_url, 5000);
                if (yt_html.empty() || yt_html.find("videoRenderer") == std::string::npos) {
                    yt_html = fetch_url_with_browser_dom(yt_search_url, std::min(timeout_ms, 8000));
                }
                if (!yt_html.empty()) {
                    std::string yt_res = extract_search_results_from_html(yt_html, yt_search_url, 8);
                    if (!yt_res.empty()) {
                        doc.raw_html = yt_html;
                        doc.title = "YouTube Search Results (" + decoded_query + ")";
                        doc.clean_text = yt_res;
                        return doc;
                    }
                }
            }
        }
    }

    std::string raw_html;

    // 1. Primary Strategy: Native Per-Hop SSRF-Validated WinHTTP / curl with Modern Desktop Chrome Headers and Cookie Jar
    //    (Validates every 3xx redirect hop against private/loopback/IMDS/DNS-rebinding BEFORE connecting or launching headless DOM)
    if (doc.url.find("youtube.com/results") != std::string::npos) {
        raw_html = fetch_http_fast(doc.url, 5000);
        if (g_headless_browsing && (raw_html.empty() || raw_html.find("videoRenderer") == std::string::npos)) {
            raw_html = fetch_url_with_browser_dom(doc.url, std::min(timeout_ms, 8000));
        }
    }

    if (raw_html.empty()) {
#if defined(_WIN32) || defined(_WIN64)
    std::string cur_url = doc.url;
    std::string cur_method = method;
    std::string cur_post_body = post_body;
    std::string cur_post_ct = post_content_type;
    int max_redirects = 7;
    int redirect_count = 0;

    while (redirect_count < max_redirects) {
        std::string hop_ssrf_err;
        if (!validate_outbound_url_not_private(cur_url, &hop_ssrf_err)) {
            doc.title = "Blocked Redirect URL";
            doc.clean_text = hop_ssrf_err;
            return doc;
        }

        int wlen = MultiByteToWideChar(CP_UTF8, 0, cur_url.c_str(), -1, NULL, 0);
        std::vector<wchar_t> wurl(wlen);
        MultiByteToWideChar(CP_UTF8, 0, cur_url.c_str(), -1, wurl.data(), wlen);

        URL_COMPONENTS url_comp;
        ZeroMemory(&url_comp, sizeof(url_comp));
        url_comp.dwStructSize = sizeof(url_comp);
        url_comp.dwHostNameLength = (DWORD)-1;
        url_comp.dwUrlPathLength = (DWORD)-1;
        url_comp.dwExtraInfoLength = (DWORD)-1;

        if (!WinHttpCrackUrl(wurl.data(), (DWORD)wurl.size(), 0, &url_comp)) {
            doc.clean_text = "[Error: Invalid URL format: " + cur_url + "]";
            return doc;
        }

        std::wstring host(url_comp.lpszHostName, url_comp.dwHostNameLength);
        std::wstring path(url_comp.lpszUrlPath, url_comp.dwUrlPathLength);
        if (url_comp.dwExtraInfoLength > 0) {
            path += std::wstring(url_comp.lpszExtraInfo, url_comp.dwExtraInfoLength);
        }
        if (path.empty()) path = L"/";

        bool is_https = (url_comp.nScheme == INTERNET_SCHEME_HTTPS);
        INTERNET_PORT port = url_comp.nPort;

        std::string ua = get_client_user_agent();
        std::string lang = get_client_accept_language();
        int ua_wlen = MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, NULL, 0);
        std::vector<wchar_t> w_ua(ua_wlen);
        MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, w_ua.data(), ua_wlen);

        HINTERNET h_session = WinHttpOpen(w_ua.empty() ? L"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" : w_ua.data(),
                                          WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                          WINHTTP_NO_PROXY_NAME,
                                          WINHTTP_NO_PROXY_BYPASS, 0);
        if (!h_session) {
            doc.clean_text = "[Error: WinHttpOpen failed]";
            return doc;
        }

        WinHttpSetTimeouts(h_session, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

        HINTERNET h_connect = WinHttpConnect(h_session, host.c_str(), port, 0);
        if (!h_connect) {
            WinHttpCloseHandle(h_session);
            doc.clean_text = "[Error: WinHttpConnect failed to connect to " + cur_url + "]";
            return doc;
        }

        DWORD open_flags = is_https ? WINHTTP_FLAG_SECURE : 0;
        std::wstring w_method = L"GET";
        if (cur_method == "POST" || cur_method == "post") w_method = L"POST";
        else if (cur_method == "HEAD" || cur_method == "head") w_method = L"HEAD";

        HINTERNET h_request = WinHttpOpenRequest(h_connect, w_method.c_str(), path.c_str(),
                                                NULL, WINHTTP_NO_REFERER,
                                                WINHTTP_DEFAULT_ACCEPT_TYPES, open_flags);
        if (!h_request) {
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);
            doc.clean_text = "[Error: WinHttpOpenRequest failed]";
            return doc;
        }

        // Disable automatic redirect so we can intercept all intermediate Set-Cookie and Location headers
        DWORD opt_redirect = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        WinHttpSetOption(h_request, WINHTTP_OPTION_REDIRECT_POLICY, &opt_redirect, sizeof(opt_redirect));

        std::string cookies = get_cookies_for_url(cur_url);
        std::string hdr_str = "User-Agent: " + ua + "\r\n"
                              "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\r\n"
                              "Accept-Language: " + (lang.empty() ? "en-US,en;q=0.9,it;q=0.8" : lang) + "\r\n"
                              "Sec-Ch-Ua: " + g_client_sec_ch_ua + "\r\n"
                              "Sec-Ch-Ua-Mobile: " + g_client_sec_ch_ua_mobile + "\r\n"
                              "Sec-Ch-Ua-Platform: " + g_client_sec_ch_ua_platform + "\r\n"
                              "Sec-Fetch-Dest: document\r\n"
                              "Sec-Fetch-Mode: navigate\r\n"
                              "Sec-Fetch-Site: same-origin\r\n"
                              "Sec-Fetch-User: ?1\r\n"
                              "Upgrade-Insecure-Requests: 1\r\n";
        if (!cookies.empty()) {
            hdr_str += "Cookie: " + cookies + "\r\n";
        }
        if (!cur_post_ct.empty()) {
            hdr_str += "Content-Type: " + cur_post_ct + "\r\n";
        } else if (!cur_post_body.empty() && hdr_str.find("Content-Type:") == std::string::npos) {
            hdr_str += "Content-Type: application/x-www-form-urlencoded\r\n";
        }

        int hdr_wlen = MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, NULL, 0);
        std::vector<wchar_t> w_hdr(hdr_wlen);
        MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, w_hdr.data(), hdr_wlen);

        void* p_data = cur_post_body.empty() ? WINHTTP_NO_REQUEST_DATA : (void*)cur_post_body.data();
        DWORD dw_data_len = (DWORD)cur_post_body.size();

        BOOL send_ok = WinHttpSendRequest(h_request,
                                          w_hdr.data(), (DWORD)-1L,
                                          p_data, dw_data_len, dw_data_len, 0);
        if (!send_ok || !WinHttpReceiveResponse(h_request, NULL)) {
            WinHttpCloseHandle(h_request);
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);
            doc.clean_text = "[Error: Failed to receive HTTP response from " + cur_url + "]";
            return doc;
        }

        DWORD status_code = 0;
        DWORD status_size = sizeof(status_code);
        WinHttpQueryHeaders(h_request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_size, WINHTTP_NO_HEADER_INDEX);

        // Save Set-Cookie response headers to cookie jar
        DWORD raw_hdr_size = 0;
        WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, NULL, &raw_hdr_size, WINHTTP_NO_HEADER_INDEX);
        if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && raw_hdr_size > 0) {
            std::vector<wchar_t> raw_hdr_buf(raw_hdr_size / sizeof(wchar_t) + 1, 0);
            if (WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw_hdr_buf.data(), &raw_hdr_size, WINHTTP_NO_HEADER_INDEX)) {
                int utf8_len = WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, NULL, 0, NULL, NULL);
                if (utf8_len > 0) {
                    std::vector<char> utf8_buf(utf8_len, 0);
                    WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, utf8_buf.data(), utf8_len, NULL, NULL);
                    parse_and_store_set_cookie_header(cur_url, std::string(utf8_buf.data()));
                }
            }
        }

        // Check for redirects (301, 302, 303, 307, 308)
        if (status_code == 301 || status_code == 302 || status_code == 303 || status_code == 307 || status_code == 308) {
            DWORD loc_size = 0;
            WinHttpQueryHeaders(h_request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, NULL, &loc_size, WINHTTP_NO_HEADER_INDEX);
            std::string next_loc = "";
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && loc_size > 0) {
                std::vector<wchar_t> loc_buf(loc_size / sizeof(wchar_t) + 1, 0);
                if (WinHttpQueryHeaders(h_request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, loc_buf.data(), &loc_size, WINHTTP_NO_HEADER_INDEX)) {
                    int utf8_len = WideCharToMultiByte(CP_UTF8, 0, loc_buf.data(), -1, NULL, 0, NULL, NULL);
                    if (utf8_len > 0) {
                        std::vector<char> utf8_buf(utf8_len, 0);
                        WideCharToMultiByte(CP_UTF8, 0, loc_buf.data(), -1, utf8_buf.data(), utf8_len, NULL, NULL);
                        next_loc = std::string(utf8_buf.data());
                    }
                }
            }
            WinHttpCloseHandle(h_request);
            WinHttpCloseHandle(h_connect);
            WinHttpCloseHandle(h_session);

            if (!next_loc.empty()) {
                cur_url = resolve_redirect_url(cur_url, next_loc);
                doc.url = cur_url;
                if (status_code == 301 || status_code == 302 || status_code == 303) {
                    cur_method = "GET";
                    cur_post_body.clear();
                    cur_post_ct.clear();
                }
                redirect_count++;
                continue;
            }
            break;
        }

        // Read body content for final response
        raw_html.clear();
        DWORD bytes_available = 0;
        while (WinHttpQueryDataAvailable(h_request, &bytes_available) && bytes_available > 0) {
            std::vector<char> temp_buf(bytes_available);
            DWORD bytes_read = 0;
            if (WinHttpReadData(h_request, temp_buf.data(), bytes_available, &bytes_read) && bytes_read > 0) {
                raw_html.append(temp_buf.data(), bytes_read);
                if (raw_html.size() > 4000000) break;
            } else {
                break;
            }
        }

        WinHttpCloseHandle(h_request);
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);

        // If LinkedIn returned 999, follow the authwall redirect with the stored trkCode cookie
        if (status_code == 999 && cur_url.find("linkedin.com") != std::string::npos && cur_url.find("/authwall") == std::string::npos) {
            std::string authwall_url = "https://www.linkedin.com/authwall?trk=bf&trkInfo=bf&original_referer=&sessionRedirect=" + url_encode(cur_url);
            return fetch_url_full(authwall_url, timeout_ms, max_chars, mode, pattern, offset, cur_method, cur_post_body, cur_post_ct);
        }

        if (status_code >= 400 && status_code != 429 && status_code != 999) {
            bool recovered_via_dom = false;
            if (g_headless_browsing && (status_code == 401 || status_code == 403 || status_code == 503) &&
                !is_raw_code_url(cur_url) && cur_method == "GET") {
                std::string dom_html = fetch_url_with_browser_dom(cur_url, std::min(std::max(timeout_ms, 8000), 12000));
                if (dom_html.size() > 256) {
                    raw_html = std::move(dom_html);
                    recovered_via_dom = true;
                }
            }
            if (!recovered_via_dom) {
                doc.raw_html = raw_html.empty() ? ("<!DOCTYPE html><html><body><h3>HTTP Error " + std::to_string(status_code) + "</h3><p>Could not load " + cur_url + "</p></body></html>") : raw_html;
                doc.title = extract_html_title(raw_html);
                doc.clean_text = "[HTTP Error " + std::to_string(status_code) + " when fetching " + cur_url + "]";
                if (status_code == 404) {
                    std::string gh_tree_hint = lookup_github_tree_on_404(cur_url);
                    if (!gh_tree_hint.empty()) {
                        doc.clean_text += "\nNote: The guessed file path does not exist in this repository. Use one of the actual repository file paths below:\n" + gh_tree_hint;
                    }
                }
                return doc;
            }
        }

        break;
    }

#else
    std::string cur_url = doc.url;
    for (int redirect_count = 0; redirect_count < 7; ++redirect_count) {
        std::string hop_ssrf_err;
        if (!validate_outbound_url_not_private(cur_url, &hop_ssrf_err)) {
            doc.title = "Blocked Redirect URL";
            doc.clean_text = hop_ssrf_err;
            return doc;
        }
        std::string ua = get_client_user_agent();
        std::string lang = get_client_accept_language();
        std::string cookies = get_cookies_for_url(cur_url);
        std::string cookie_flag = cookies.empty() ? "" : (" -H \"Cookie: " + cookies + "\"");
        std::string ua_flag = ua.empty() ? "" : (" -A \"" + ua + "\"");
        std::string lang_flag = lang.empty() ? "" : (" -H \"Accept-Language: " + lang + "\"");
        std::string curl_cmd = "curl -s -i --max-redirs 0 --proto =http,https --max-time " + std::to_string(std::max(1, timeout_ms / 1000)) +
                               ua_flag + lang_flag + cookie_flag +
                               " -H \"Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\"" +
                               " -H \"Sec-Ch-Ua: \\\"Google Chrome\\\";v=\\\"133\\\", \\\"Chromium\\\";v=\\\"133\\\", \\\"Not_A Brand\\\";v=\\\"24\\\"\"" +
                               " -H \"Sec-Ch-Ua-Mobile: ?0\"" +
                               " -H \"Sec-Ch-Ua-Platform: \\\"Windows\\\"\"" +
                               " -H \"Sec-Fetch-Dest: document\"" +
                               " -H \"Sec-Fetch-Mode: navigate\"" +
                               " -H \"Sec-Fetch-Site: cross-site\"" +
                               " -H \"Sec-Fetch-User: ?1\"" +
                               " -H \"Upgrade-Insecure-Requests: 1\"" +
                               " \"" + cur_url + "\"";
        std::string resp = execute_system_command(curl_cmd, timeout_ms, 4000000);
        if (resp.rfind("[Error", 0) == 0 || resp.rfind("[Security Error", 0) == 0) {
            doc.clean_text = resp;
            return doc;
        }
        size_t hdr_end = resp.find("\r\n\r\n");
        if (hdr_end == std::string::npos) {
            raw_html = resp;
            break;
        }
        std::string hdrs = resp.substr(0, hdr_end);
        std::string body = resp.substr(hdr_end + 4);
        if (hdrs.find(" 301 ") != std::string::npos || hdrs.find(" 302 ") != std::string::npos ||
            hdrs.find(" 303 ") != std::string::npos || hdrs.find(" 307 ") != std::string::npos ||
            hdrs.find(" 308 ") != std::string::npos) {
            std::istringstream hs(hdrs);
            std::string hline, next_loc;
            while (std::getline(hs, hline)) {
                if (!hline.empty() && hline.back() == '\r') hline.pop_back();
                std::string low = hline;
                for (char& c : low) c = (char)std::tolower((unsigned char)c);
                if (low.rfind("location:", 0) == 0) {
                    next_loc = hline.substr(9);
                    while (!next_loc.empty() && std::isspace((unsigned char)next_loc.front())) next_loc.erase(0, 1);
                    break;
                }
            }
            if (!next_loc.empty()) {
                cur_url = resolve_redirect_url(cur_url, next_loc);
                doc.url = cur_url;
                continue;
            }
        }
        raw_html = body;
        break;
    }
#endif
    } // End of if (raw_html.empty()) native HTTP block

    // Optional headless DOM fallback when explicitly enabled via --headless-browsing and post-redirect URL is verified safe
    auto is_unrendered_spa_shell = [](const std::string& h) -> bool {
        if (h.empty()) return true;
        if (h.size() > 16000) return false;
        return h.find("<div id=\"root\"></div>") != std::string::npos ||
               h.find("<div id=\"app\"></div>") != std::string::npos ||
               h.find("You need to enable JavaScript") != std::string::npos ||
               h.find("JavaScript is disabled") != std::string::npos ||
               h.find("enable JavaScript to run this app") != std::string::npos;
    };
    if (g_headless_browsing && is_unrendered_spa_shell(raw_html) && !is_raw_code_url(doc.url) && method == "GET") {
        std::string dom_html = fetch_url_with_browser_dom(doc.url, std::min(std::max(timeout_ms, 8000), 12000));
        if (!dom_html.empty()) {
            raw_html = std::move(dom_html);
        }
    }

    // Cache raw document to .moecher_web_cache.html for LLM execute_command access
    try {
        std::ofstream cache_file(".moecher_web_cache.html", std::ios::binary | std::ios::trunc);
        if (cache_file.is_open()) {
            cache_file.write(raw_html.data(), raw_html.size());
            cache_file.close();
        }
    } catch (...) {}

    // Special handling for GitHub REST API (/git/trees/ and /contents/) and GitHub repository tree/root pages
    if (doc.url.find("://api.github.com/repos/") != std::string::npos) {
        if (doc.url.find("/git/trees/") != std::string::npos) {
            std::string rest = doc.url.substr(doc.url.find("://api.github.com/repos/") + 24);
            size_t s1 = rest.find('/');
            size_t s2 = (s1 != std::string::npos) ? rest.find('/', s1 + 1) : std::string::npos;
            std::string owner_repo = (s2 != std::string::npos) ? rest.substr(0, s2) : "";
            std::string ref_name = "HEAD";
            size_t t_pos = rest.find("/git/trees/");
            if (t_pos != std::string::npos) {
                ref_name = rest.substr(t_pos + 11);
                size_t q = ref_name.find('?');
                if (q != std::string::npos) ref_name = ref_name.substr(0, q);
            }
            std::string formatted = format_github_git_tree_json(raw_html, owner_repo, ref_name, "", std::max(max_chars, (size_t)9000));
            if (!formatted.empty()) {
                doc.raw_html = raw_html;
                doc.title = "GitHub Tree: " + owner_repo + " @ " + ref_name;
                doc.clean_text = formatted;
                return doc;
            }
        } else if (doc.url.find("/contents/") != std::string::npos) {
            try {
                auto j = json::parse(raw_html);
                if (j.is_array()) {
                    std::string out = "[GitHub Directory Contents (" + doc.url + ")]:\n";
                    for (const auto& item : j) {
                        if (!item.is_object()) continue;
                        std::string type = item.value("type", "file");
                        std::string path = item.value("path", item.value("name", ""));
                        size_t sz = item.value("size", 0);
                        std::string dl = item.value("download_url", "");
                        if (type == "dir") {
                            out += "- [dir]  " + path + "/\n";
                        } else {
                            out += "- [file] " + path + " (" + std::to_string(sz) + "B)";
                            if (!dl.empty()) out += " -> " + dl;
                            out += "\n";
                        }
                    }
                    doc.raw_html = raw_html;
                    doc.title = "GitHub Contents: " + doc.url;
                    doc.clean_text = out;
                    return doc;
                } else if (j.is_object() && j.value("type", "") == "file" && j.contains("download_url") && j["download_url"].is_string()) {
                    std::string dl_url = j["download_url"].get<std::string>();
                    if (!dl_url.empty()) {
                        return fetch_url_full(dl_url, timeout_ms, max_chars, mode, pattern, offset);
                    }
                }
            } catch (...) {}
        }
    } else if (doc.url.find("://github.com/") != std::string::npos && mode == "text") {
        std::string gh_view = extract_github_html_embedded_view(raw_html, doc.url, std::max(max_chars, (size_t)9000));
        if (!gh_view.empty()) {
            doc.raw_html = raw_html;
            doc.title = extract_html_title(raw_html);
            doc.clean_text = gh_view;
            return doc;
        }
    }

    // Check if URL directly targets raw code/data or raw mode was requested
    bool is_code = is_raw_code_url(doc.url);
    if (is_code || mode == "raw") {
        doc.raw_html = raw_html;
        doc.title = is_code ? ("Source: " + doc.url) : extract_html_title(raw_html);
        if (!pattern.empty()) {
            doc.clean_text = extract_pattern_contexts(raw_html, pattern, max_chars * 2);
        } else if (raw_html.size() > max_chars * 2) {
            size_t start = std::min(offset, raw_html.size());
            size_t len = std::min(max_chars * 2, raw_html.size() - start);
            doc.clean_text = raw_html.substr(start, len) + "\n\n... [Source content truncated. Full content cached to .moecher_web_cache.html. Use execute_command with python/grep to inspect.]";
        } else {
            doc.clean_text = raw_html;
        }
        return doc;
    }

    if (mode == "scripts") {
        doc.raw_html = raw_html;
        doc.title = extract_html_title(raw_html);
        doc.clean_text = extract_scripts_from_html(raw_html, pattern, offset, max_chars * 2);
        return doc;
    }

    if (mode == "links") {
        doc.raw_html = raw_html;
        doc.title = extract_html_title(raw_html);
        doc.clean_text = extract_links_from_html(raw_html, doc.url, pattern, offset, max_chars * 2);
        return doc;
    }

    // Check if this is a Search Engine or YouTube search results page
    std::string search_results = extract_search_results_from_html(raw_html, doc.url, 8);
    if (!search_results.empty()) {
        doc.raw_html = raw_html;
        doc.title = extract_html_title(raw_html);
        doc.clean_text = search_results;
        return doc;
    }

    // Check if target requires interactive authentication / CAPTCHA challenge
    std::string lower_html = raw_html;
    std::transform(lower_html.begin(), lower_html.end(), lower_html.begin(), [](unsigned char c){ return (char)::tolower(c); });
    bool is_bot_challenge = (lower_html.find("unusual traffic") != std::string::npos || 
                             lower_html.find("traffico insolito") != std::string::npos ||
                             lower_html.find("enablejs?sei=") != std::string::npos || 
                             lower_html.find("solvesimplechallenge") != std::string::npos ||
                             lower_html.find("knitsail") != std::string::npos ||
                             lower_html.find("emsg=sg_rel") != std::string::npos ||
                             lower_html.find("having trouble accessing google search") != std::string::npos ||
                             (doc.url.find("google.") != std::string::npos && raw_html.size() < 20000 && raw_html.find("rso") == std::string::npos && raw_html.find("MjjYud") == std::string::npos && raw_html.find("<h3") == std::string::npos));

    if (is_bot_challenge) {
        doc.raw_html = raw_html;
        doc.title = "Authentication / Verification Required (" + doc.url + ")";
        doc.clean_text = "[Interactive Verification Required for " + doc.url + "]\n"
                         "Notice: Google or the target site presented a verification challenge / CAPTCHA.\n"
                         "The interactive verification page has been loaded into the client preview panel.\n"
                         "Once completed in the preview, authentication cookies will be captured automatically for subsequent requests.";
        return doc;
    }

    // Metadata extraction (Title, OpenGraph, Description, Author)
    std::string yt_id = extract_youtube_video_id(doc.url);
    std::string meta_desc = extract_meta_tag(raw_html, "og:description");
    if (meta_desc.empty()) meta_desc = extract_meta_tag(raw_html, "description");
    if (meta_desc.empty()) meta_desc = extract_meta_tag(raw_html, "twitter:description");

    std::string meta_author = extract_meta_tag(raw_html, "author");
    if (meta_author.empty()) meta_author = extract_meta_tag(raw_html, "og:site_name");

    doc.title = extract_html_title(raw_html);
    if (doc.title.empty() && !yt_id.empty()) {
        doc.title = "YouTube Video (" + yt_id + ")";
    }

    if (!yt_id.empty()) {
        doc.raw_html = generate_youtube_preview_html(yt_id, doc.title, meta_desc, meta_author, doc.url);

        std::string text_summary = "[Retrieved YouTube Video]\n";
        if (!doc.title.empty()) text_summary += "Title: " + doc.title + "\n";
        if (!meta_author.empty()) text_summary += "Channel/Author: " + meta_author + "\n";
        if (!meta_desc.empty()) text_summary += "Description: " + meta_desc + "\n";
        text_summary += "Video URL: " + doc.url + "\n";
        text_summary += "[Note: Video player and full page preview are available in the client preview.]";
        doc.clean_text = text_summary;
        return doc;
    }

    // Standard Web Page / Generic Mode (Clean Text extraction, Structured Data, Detected Resource Links)
    doc.raw_html = raw_html;
    std::string body_text = strip_html_to_text(raw_html, max_chars);
    std::string structured_data = extract_json_ld_structured_data(raw_html, max_chars);
    std::string detected_links = extract_detected_resource_links(raw_html, doc.url, 10);

    std::string combined_text;
    if (!doc.title.empty()) {
        combined_text += "Title: " + doc.title + "\n";
    }
    if (!meta_desc.empty() && (body_text.empty() || body_text.find(meta_desc.substr(0, std::min((size_t)30, meta_desc.size()))) == std::string::npos)) {
        combined_text += "Summary: " + meta_desc + "\n\n";
    }
    if (!body_text.empty()) {
        combined_text += body_text;
    }
    if (!structured_data.empty() && (body_text.size() < 200 || body_text.find(structured_data.substr(0, std::min((size_t)30, structured_data.size()))) == std::string::npos)) {
        if (!combined_text.empty()) combined_text += "\n\n";
        combined_text += structured_data;
    }
    if (!detected_links.empty()) {
        if (!combined_text.empty()) combined_text += "\n";
        combined_text += detected_links;
    }

    if (combined_text.empty()) {
        if (!doc.title.empty()) {
            doc.clean_text = "[Page Loaded: " + doc.title + "]\n[Note: Dynamic JavaScript content. Raw content cached to .moecher_web_cache.html. Use mode='scripts' or mode='links' to inspect.]";
        } else {
            doc.clean_text = "[Web page loaded: " + doc.url + "]\n[Note: Dynamic JavaScript content. Raw content cached to .moecher_web_cache.html. Use mode='scripts' or mode='links' to inspect.]";
        }
    } else {
        doc.clean_text = combined_text;
    }
    return doc;
}

inline std::string fetch_url_content(const std::string& raw_url, int timeout_ms = 10000, size_t max_chars = 4000, const std::string& mode = "text", const std::string& pattern = "", size_t offset = 0) {
    RetrievedDocument doc = fetch_url_full(raw_url, timeout_ms, max_chars, mode, pattern, offset);
    return doc.clean_text;
}

inline std::string escape_shell_arg(const std::string& arg) {
    std::string res = "'";
    for (char c : arg) {
        if (c == '\'') res += "'\\''";
        else res += c;
    }
    res += "'";
    return res;
}

inline std::string http_request_native(
    const std::string& method,
    const std::string& url_str,
    const std::string& body_data = "",
    const std::vector<std::string>& headers = {},
    int timeout_ms = 10000
) {
    std::string resp = "";
#if defined(_WIN32) || defined(_WIN64)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url_str.c_str(), -1, NULL, 0);
    if (wlen <= 0) return resp;
    std::vector<wchar_t> wurl(wlen);
    MultiByteToWideChar(CP_UTF8, 0, url_str.c_str(), -1, wurl.data(), wlen);

    URL_COMPONENTS url_comp;
    ZeroMemory(&url_comp, sizeof(url_comp));
    url_comp.dwStructSize = sizeof(url_comp);
    url_comp.dwHostNameLength = (DWORD)-1;
    url_comp.dwUrlPathLength = (DWORD)-1;
    url_comp.dwExtraInfoLength = (DWORD)-1;

    if (WinHttpCrackUrl(wurl.data(), (DWORD)wurl.size(), 0, &url_comp)) {
        std::wstring host(url_comp.lpszHostName, url_comp.dwHostNameLength);
        std::wstring path(url_comp.lpszUrlPath, url_comp.dwUrlPathLength);
        if (url_comp.dwExtraInfoLength > 0) path += std::wstring(url_comp.lpszExtraInfo, url_comp.dwExtraInfoLength);

        HINTERNET h_session = WinHttpOpen(L"MoecherSearch/2.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (h_session) {
            WinHttpSetTimeouts(h_session, timeout_ms, timeout_ms, timeout_ms, timeout_ms);
            HINTERNET h_connect = WinHttpConnect(h_session, host.c_str(), url_comp.nPort, 0);
            if (h_connect) {
                std::wstring wmethod = (method == "POST") ? L"POST" : L"GET";
                DWORD flags = (url_comp.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
                HINTERNET h_request = WinHttpOpenRequest(h_connect, wmethod.c_str(), path.c_str(), NULL, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
                if (h_request) {
                    for (const auto& h : headers) {
                        int h_len = MultiByteToWideChar(CP_UTF8, 0, h.c_str(), -1, NULL, 0);
                        if (h_len > 0) {
                            std::vector<wchar_t> wh(h_len);
                            MultiByteToWideChar(CP_UTF8, 0, h.c_str(), -1, wh.data(), h_len);
                            WinHttpAddRequestHeaders(h_request, wh.data(), (ULONG)-1, WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
                        }
                    }

                    BOOL sent = FALSE;
                    if (method == "POST" && !body_data.empty()) {
                        sent = WinHttpSendRequest(h_request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, (LPVOID)body_data.data(), (DWORD)body_data.size(), (DWORD)body_data.size(), 0);
                    } else {
                        sent = WinHttpSendRequest(h_request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0);
                    }

                    if (sent && WinHttpReceiveResponse(h_request, NULL)) {
                        DWORD bytes_avail = 0;
                        while (WinHttpQueryDataAvailable(h_request, &bytes_avail) && bytes_avail > 0) {
                            std::vector<char> buf(bytes_avail);
                            DWORD bytes_read = 0;
                            if (WinHttpReadData(h_request, buf.data(), bytes_avail, &bytes_read) && bytes_read > 0) {
                                resp.append(buf.data(), bytes_read);
                            } else break;
                        }
                    }
                    WinHttpCloseHandle(h_request);
                }
                WinHttpCloseHandle(h_connect);
            }
            WinHttpCloseHandle(h_session);
        }
    }
#else
    std::string header_flags = "";
    for (const auto& h : headers) {
        header_flags += " -H \"" + h + "\"";
    }
    std::string curl_cmd;
    if (method == "POST") {
        curl_cmd = "curl -sL -X POST " + header_flags + " -d " + escape_shell_arg(body_data) + " --max-time 10 \"" + url_str + "\"";
    } else {
        curl_cmd = "curl -sL " + header_flags + " --max-time 10 \"" + url_str + "\"";
    }
    resp = execute_system_command(curl_cmd, 10000, 2000000);
#endif
    return resp;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Search Provider Handlers (Tavily, Brave, SearXNG, Serper, Google)
// ════════════════════════════════════════════════════════════════════════════════

inline bool is_media_search_query(const std::string& query) {
    if (query.empty()) return false;
    // Strict word-boundary matching on unambiguous media keywords (matching web/script.js)
    // so substrings like "bigcountryhomepage.com" ("ep"), "table" ("tab"), or "ObjectInputStream" ("stream")
    // NEVER hijack web_search into YouTube video playback!
    try {
        static const std::regex kMediaRe(
            R"(\b(?:youtube|youtu\.be|videos?|songs?|music|soundtrack|canto|canzone|canzoni|musica|suona|ascolta|videoclip|trailer|teaser|podcast|concert|concerto|remix|lyrics|cantante|cantautore|orchestra|symphony|discography|chords|vlog|gameplay|music\s+video|official\s+video|play\s+song|play\s+music|play\s+video)\b)",
            std::regex_constants::ECMAScript | std::regex_constants::icase
        );
        return std::regex_search(query, kMediaRe);
    } catch (...) {
        return false;
    }
}

inline RetrievedDocument search_youtube_direct(const std::string& clean_q, int max_results = 3) {
    RetrievedDocument doc;
    if (max_results < 1) max_results = 1;
    if (max_results > 5) max_results = 5;

    std::string enc = url_encode(clean_q);
    std::string url = "https://www.youtube.com/results?search_query=" + enc;
    std::vector<std::string> headers = {
        "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language: en-US,en;q=0.9"
    };

    std::string html = http_request_native("GET", url, "", headers, 6000);
    if (html.empty() || html.find("[Error") != std::string::npos) {
        return doc;
    }

    struct YtItem {
        std::string vid;
        std::string title;
        std::string channel;
        std::string duration;
    };
    std::vector<YtItem> videos;
    std::unordered_set<std::string> seen;

    // Strategy A: ytInitialData JSON
    size_t data_pos = html.find("ytInitialData");
    if (data_pos != std::string::npos) {
        size_t j_start = html.find('{', data_pos);
        if (j_start != std::string::npos) {
            size_t j_end = html.find(";</script>", j_start);
            if (j_end == std::string::npos) j_end = html.find("</script>", j_start);
            if (j_end != std::string::npos) {
                std::string j_str = html.substr(j_start, j_end - j_start);
                try {
                    auto data = json::parse(j_str);
                    std::function<void(const json&)> find_renderers = [&](const json& j) {
                        if (videos.size() >= (size_t)max_results) return;
                        if (j.is_object()) {
                            if (j.contains("videoRenderer")) {
                                const auto& vr = j["videoRenderer"];
                                std::string vid = vr.value("videoId", "");
                                if (!vid.empty() && seen.insert(vid).second) {
                                    std::string title;
                                    if (vr.contains("title")) {
                                        if (vr["title"].contains("runs") && vr["title"]["runs"].is_array() && !vr["title"]["runs"].empty()) {
                                            for (const auto& r : vr["title"]["runs"]) {
                                                title += r.value("text", "");
                                            }
                                        } else if (vr["title"].contains("simpleText")) {
                                            title = vr["title"].value("simpleText", "");
                                        }
                                    }
                                    std::string channel;
                                    if (vr.contains("ownerText") && vr["ownerText"].contains("runs") && vr["ownerText"]["runs"].is_array() && !vr["ownerText"]["runs"].empty()) {
                                        channel = vr["ownerText"]["runs"][0].value("text", "");
                                    } else if (vr.contains("shortBylineText") && vr["shortBylineText"].contains("runs") && vr["shortBylineText"]["runs"].is_array() && !vr["shortBylineText"]["runs"].empty()) {
                                        channel = vr["shortBylineText"]["runs"][0].value("text", "");
                                    }
                                    std::string duration;
                                    if (vr.contains("lengthText")) {
                                        if (vr["lengthText"].contains("simpleText")) {
                                            duration = vr["lengthText"].value("simpleText", "");
                                        } else if (vr["lengthText"].contains("runs") && vr["lengthText"]["runs"].is_array() && !vr["lengthText"]["runs"].empty()) {
                                            duration = vr["lengthText"]["runs"][0].value("text", "");
                                        }
                                    }
                                    if (title.empty()) title = "YouTube Video (" + vid + ")";
                                    videos.push_back({vid, title, channel, duration});
                                }
                            }
                            for (auto it = j.begin(); it != j.end(); ++it) {
                                if (it.value().is_structured()) find_renderers(it.value());
                            }
                        } else if (j.is_array()) {
                            for (const auto& elem : j) {
                                if (videos.size() >= (size_t)max_results) break;
                                find_renderers(elem);
                            }
                        }
                    };
                    find_renderers(data);
                } catch (...) {}
            }
        }
    }

    // Strategy B: substring fallback
    if (videos.empty()) {
        size_t vr_pos = 0;
        while (videos.size() < (size_t)max_results && (vr_pos = html.find("\"videoRenderer\":{\"videoId\":\"", vr_pos)) != std::string::npos) {
            size_t id_start = vr_pos + 28;
            if (id_start + 11 <= html.size()) {
                std::string vid = html.substr(id_start, 11);
                bool valid = true;
                for (char c : vid) {
                    if (!isalnum((unsigned char)c) && c != '-' && c != '_') { valid = false; break; }
                }
                if (valid && seen.insert(vid).second) {
                    std::string title;
                    std::string duration;
                    std::string channel;
                    size_t block_end = std::min(html.size(), vr_pos + 1200);
                    std::string block = html.substr(vr_pos, block_end - vr_pos);

                    size_t t_pos = block.find("\"title\":{\"runs\":[{\"text\":\"");
                    if (t_pos != std::string::npos) {
                        size_t t_start = t_pos + 26;
                        size_t t_end = block.find('"', t_start);
                        if (t_end != std::string::npos) title = block.substr(t_start, t_end - t_start);
                    }
                    if (title.empty()) title = "YouTube Video (" + vid + ")";
                    title = unescape_json_string(title);
                    videos.push_back({vid, title, channel, duration});
                }
            }
            vr_pos += 28;
        }
    }

    if (videos.empty()) {
        return doc;
    }

    const auto& top = videos[0];
    doc.url = "https://www.youtube.com/watch?v=" + top.vid;
    doc.title = top.title;

    std::string text_out = "[YouTube Playback Started]\n"
                           "Playing: \"" + top.title + "\"\n"
                           "Channel: " + (top.channel.empty() ? "YouTube" : top.channel) + (top.duration.empty() ? "" : " | Duration: " + top.duration) + "\n"
                           "Direct URL: https://www.youtube.com/watch?v=" + top.vid + "\n\n"
                           "Status: The interactive video player is already loaded and playing in the user's preview panel with autoplay.\n"
                           "CRITICAL: DO NOT invoke fetch_url or any other tool on this YouTube link. The video is already active.\n"
                           "Simply answer the user conversationally and confirm that the video is now playing in the preview panel.\n";
    if (videos.size() > 1) {
        text_out += "\nAlternative Matches Found:\n";
        for (size_t i = 1; i < videos.size(); ++i) {
            text_out += std::to_string(i + 1) + ". " + videos[i].title + (!videos[i].channel.empty() ? (" (" + videos[i].channel + ")") : "") + "\n";
        }
    }

    doc.clean_text = text_out;
    doc.raw_html = generate_youtube_preview_html(top.vid, top.title, text_out, top.channel, doc.url);

    return doc;
}

inline RetrievedDocument search_wikipedia(const std::string& clean_q, int num_results = 5) {
    RetrievedDocument doc;
    std::string q = clean_q;
    size_t site_pos = q.find("site:");
    if (site_pos != std::string::npos) {
        size_t space_pos = q.find(' ', site_pos);
        if (space_pos != std::string::npos) {
            q.erase(site_pos, space_pos - site_pos + 1);
        } else {
            q.erase(site_pos);
        }
    }
    while (!q.empty() && (q.back() == ' ' || q.back() == '\t')) q.pop_back();

    doc.url = "https://en.wikipedia.org/wiki/Special:Search?search=" + url_encode(q);
    doc.title = "Wikipedia Search: " + q;

    std::string api_url = "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=" +
                          url_encode(q) + "&utf8=&format=json&srlimit=" + std::to_string(std::min(num_results, 5));
    std::string resp = http_request_native("GET", api_url, "", {"User-Agent: MinnieTheMoecher/1.0", "Accept: application/json"}, 5000);
    if (resp.empty()) return doc;

    try {
        json j = json::parse(resp);
        if (!j.contains("query") || !j["query"].contains("search") || !j["query"]["search"].is_array()) {
            return doc;
        }
        const auto& results = j["query"]["search"];
        if (results.empty()) return doc;

        std::string text_out = "[Wikipedia Search: \"" + q + "\"]\n\n";
        std::string html_cards = "<div style=\"display:flex; flex-direction:column; gap:12px;\">\n";

        for (const auto& item : results) {
            std::string title = item.value("title", "");
            std::string snippet = item.value("snippet", "");
            std::string clean_snippet;
            bool in_tag = false;
            for (char c : snippet) {
                if (c == '<') in_tag = true;
                else if (c == '>') in_tag = false;
                else if (!in_tag) clean_snippet += c;
            }
            std::string page_url = "https://en.wikipedia.org/wiki/" + url_encode(title);
            text_out += "### " + title + "\n";
            text_out += "Source: " + page_url + "\n";
            text_out += clean_snippet + "\n\n";

            html_cards += "<div style=\"padding:12px; background:rgba(255,255,255,0.05); border-radius:8px;\">";
            html_cards += "<a href=\"" + page_url + "\" target=\"_blank\" style=\"color:#38bdf8; font-weight:600;\">" + title + "</a>";
            html_cards += "<p style=\"margin:6px 0 0 0; color:#cbd5e1; font-size:13px;\">" + clean_snippet + "</p>";
            html_cards += "</div>\n";
        }
        html_cards += "</div>";

        doc.clean_text = text_out;
        doc.raw_html = html_cards;
        return doc;
    } catch (...) {
        return doc;
    }
}

inline RetrievedDocument search_duckduckgo_lite(const std::string& clean_q, int num_results = 5) {
    RetrievedDocument doc;
    doc.url = "https://duckduckgo.com/?q=" + url_encode(clean_q);
    doc.title = "Web Search: " + clean_q;

    std::string post_data = "q=" + url_encode(clean_q);
    std::string resp = http_request_native("POST", "https://lite.duckduckgo.com/lite/", post_data,
        {"Content-Type: application/x-www-form-urlencoded",
         "User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
         "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
         "Accept-Language: en-US,en;q=0.9"}, 6000);

    if (resp.empty()) {
        return doc;
    }

    try {
        std::string text_out = "[Web Search Results: \"" + clean_q + "\"]\n\n";
        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,\x27Segoe UI\x27,Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">Web Search: " + clean_q + "</h2>";

        std::regex link_re(R"(<a\s+[^>]*href=[\x27\"]([^\x27\"]+)[\x27\"][^>]*class=[\x27\"]result-link[\x27\"][^>]*>([\s\S]*?)<\/a>|<a\s+[^>]*class=[\x27\"]result-link[\x27\"][^>]*href=[\x27\"]([^\x27\"]+)[\x27\"][^>]*>([\s\S]*?)<\/a>)", std::regex_constants::icase);
        std::regex snip_re(R"(<td\s+[^>]*class=[\x27\"]result-snippet[\x27\"][^>]*>([\s\S]*?)<\/td>)", std::regex_constants::icase);
        std::regex strip_tags(R"(<[^>]+>)");

        std::vector<std::pair<std::string, std::string>> links;
        for (std::sregex_iterator it(resp.begin(), resp.end(), link_re), end; it != end; ++it) {
            std::smatch m = *it;
            std::string href = m[1].matched ? m[1].str() : m[3].str();
            std::string raw_title = m[2].matched ? m[2].str() : m[4].str();
            std::string title = std::regex_replace(raw_title, strip_tags, "");
            size_t tf = title.find_first_not_of(" \t\r\n");
            size_t tl = title.find_last_not_of(" \t\r\n");
            if (tf != std::string::npos && tl != std::string::npos) title = title.substr(tf, tl - tf + 1);
            links.push_back({href, title});
        }

        std::vector<std::string> snips;
        for (std::sregex_iterator it(resp.begin(), resp.end(), snip_re), end; it != end; ++it) {
            std::smatch m = *it;
            std::string raw_snip = m[1].str();
            std::string snip = std::regex_replace(raw_snip, strip_tags, "");
            size_t sf = snip.find_first_not_of(" \t\r\n");
            size_t sl = snip.find_last_not_of(" \t\r\n");
            if (sf != std::string::npos && sl != std::string::npos) snip = snip.substr(sf, sl - sf + 1);
            snips.push_back(snip);
        }

        int count = 0;
        for (size_t i = 0; i < links.size() && count < num_results; ++i) {
            count++;
            std::string item_link = links[i].first;
            std::string item_title = links[i].second;
            std::string item_content = (i < snips.size()) ? snips[i] : "";

            if (count == 1 && !item_link.empty()) {
                doc.url = item_link;
                doc.title = item_title;
            }

            text_out += std::to_string(count) + ". **" + item_title + "**\n";
            text_out += "   URL: " + item_link + "\n";
            text_out += "   Snippet: " + item_content + "\n\n";

            html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
            html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
            html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_content + "</p>";
            html_cards += "</div>";
        }

        if (count == 0) {
            std::string html_resp = http_request_native("GET", "https://html.duckduckgo.com/html/?q=" + url_encode(clean_q), "",
                {"User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                 "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                 "Accept-Language: en-US,en;q=0.9"}, 6000);
            if (!html_resp.empty()) {
                std::regex h_link_re(R"(<a\s+[^>]*class=[\x27\"][^\x27\"]*result__a[^\x27\"]*[\x27\"][^>]*href=[\x27\"]([^\x27\"]+)[\x27\"][^>]*>([\s\S]*?)<\/a>)", std::regex_constants::icase);
                std::regex h_snip_re(R"(<a\s+[^>]*class=[\x27\"][^\x27\"]*result__snippet[^\x27\"]*[\x27\"][^>]*>([\s\S]*?)<\/a>)", std::regex_constants::icase);
                std::vector<std::string> h_snips;
                for (std::sregex_iterator it(html_resp.begin(), html_resp.end(), h_snip_re), end; it != end; ++it) {
                    std::string s = std::regex_replace((*it)[1].str(), strip_tags, "");
                    size_t sf = s.find_first_not_of(" \t\r\n"), sl = s.find_last_not_of(" \t\r\n");
                    h_snips.push_back((sf != std::string::npos && sl != std::string::npos) ? s.substr(sf, sl - sf + 1) : "");
                }
                size_t hi = 0;
                for (std::sregex_iterator it(html_resp.begin(), html_resp.end(), h_link_re), end; it != end && count < num_results; ++it, ++hi) {
                    std::string href = (*it)[1].str();
                    std::string title = std::regex_replace((*it)[2].str(), strip_tags, "");
                    size_t tf = title.find_first_not_of(" \t\r\n"), tl = title.find_last_not_of(" \t\r\n");
                    if (tf != std::string::npos && tl != std::string::npos) title = title.substr(tf, tl - tf + 1);
                    std::string snip = (hi < h_snips.size()) ? h_snips[hi] : "";
                    count++;
                    if (count == 1 && !href.empty()) { doc.url = href; doc.title = title; }
                    text_out += std::to_string(count) + ". **" + title + "**\n   URL: " + href + "\n   Snippet: " + snip + "\n\n";
                    html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">"
                                  "<a href=\"" + href + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + title + " &rarr;</a>"
                                  "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + snip + "</p></div>";
                }
            }
        }

        html_cards += "</div>";

        if (count > 0) {
            doc.clean_text = text_out;
            doc.raw_html = html_cards;
        }
    } catch (...) {}

    return doc;
}

inline RetrievedDocument search_searxng(const std::string& clean_q, int num_results, const std::string& custom_instance_url);

inline RetrievedDocument search_tavily(const std::string& clean_q, int num_results, const std::string& api_key) {
    RetrievedDocument doc;
    doc.url = "https://tavily.com";
    doc.title = "Tavily Search: " + clean_q;

    if (api_key.empty()) {
        doc.clean_text = "Search provider error: Tavily API key is not configured. Please configure your Tavily API key in settings or select another search provider.";
        doc.raw_html = "<div style=\"padding:20px; font-family:sans-serif; color:#e2e8f0; background:#1e293b; border-radius:8px;\">"
                       "<h3>Web Search: " + clean_q + "</h3>"
                       "<p>Tavily API key is not configured.</p>"
                       "</div>";
        return doc;
    }

    bool is_media = g_fast_media_search && is_media_search_query(clean_q);
    int effective_results = is_media ? std::min(num_results, 3) : num_results;
    std::string query_to_send = clean_q;
    std::string q_lower = clean_q;
    for (char &c : q_lower) c = ::tolower((unsigned char)c);
    if (is_media && q_lower.find("youtube") == std::string::npos && q_lower.find("video") == std::string::npos) {
        query_to_send += " youtube";
    }

    json req_body = {
        {"api_key", api_key},
        {"query", query_to_send},
        {"max_results", effective_results},
        {"search_depth", "basic"},
        {"include_answer", !is_media}
    };

    std::string resp = http_request_native("POST", "https://api.tavily.com/search", req_body.dump(), {"Content-Type: application/json"});
    if (resp.empty()) {
        doc.clean_text = "[Error: No response received from Tavily API]";
        return doc;
    }

    try {
        json j = json::parse(resp);
        if (j.contains("error")) {
            doc.clean_text = "[Tavily Error: " + j["error"].dump() + "]";
            return doc;
        }

        std::string top_yt_id = "";
        std::string top_yt_title = "";

        if (is_media) {
            std::string text_out = "[YouTube Media Search: \"" + clean_q + "\"]\n\n";
            int count = 0;
            if (j.contains("results") && j["results"].is_array()) {
                for (const auto& item : j["results"]) {
                    count++;
                    std::string item_title = item.value("title", "YouTube Video");
                    std::string item_link = item.value("url", "");
                    if (count == 1 && !item_link.empty()) {
                        doc.url = item_link;
                        doc.title = item_title;
                    }
                    if (top_yt_id.empty() && !item_link.empty()) {
                        std::string vid = extract_youtube_video_id(item_link);
                        if (!vid.empty()) {
                            top_yt_id = vid;
                            top_yt_title = item_title;
                        }
                    }
                    text_out += std::to_string(count) + ". [" + item_title + "](" + item_link + ")\n";
                    if (count >= 3) break;
                }
            }
            if (count == 0) {
                text_out += "No YouTube videos found for query: \"" + clean_q + "\"";
            }
            doc.clean_text = text_out;
            if (!top_yt_id.empty()) {
                doc.raw_html = generate_youtube_preview_html(top_yt_id, top_yt_title, "", "", doc.url);
            }
            return doc;
        }

        std::string direct_answer = j.value("answer", "");
        std::string text_out = "[Web Search Results (Tavily AI): \"" + clean_q + "\"]\n\n";
        if (!direct_answer.empty()) {
            text_out += "Direct AI Summary: " + direct_answer + "\n\n";
        }

        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">Tavily AI Search: " + clean_q + "</h2>";
        if (!direct_answer.empty()) {
            html_cards += "<div style=\"background:rgba(59,130,246,0.15); border:1px solid rgba(59,130,246,0.3); border-radius:8px; padding:12px 14px; margin-bottom:16px; font-size:14px; color:#93c5fd;\"><strong>AI Summary:</strong> " + direct_answer + "</div>";
        }

        int count = 0;
        if (j.contains("results") && j["results"].is_array()) {
            for (const auto& item : j["results"]) {
                count++;
                std::string item_title = item.value("title", "");
                std::string item_link = item.value("url", "");
                std::string item_content = item.value("content", "");

                if (count == 1 && !item_link.empty()) {
                    doc.url = item_link;
                    doc.title = item_title;
                }

                if (top_yt_id.empty() && !item_link.empty()) {
                    std::string vid = extract_youtube_video_id(item_link);
                    if (!vid.empty()) {
                        top_yt_id = vid;
                        top_yt_title = item_title;
                    }
                }

                text_out += std::to_string(count) + ". **" + item_title + "**\n";
                text_out += "   URL: " + item_link + "\n";
                text_out += "   Snippet: " + item_content + "\n\n";

                html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
                html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
                html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_content + "</p>";
                html_cards += "</div>";
                if (count >= num_results) break;
            }
        }
        html_cards += "</div>";

        if (count == 0) {
            text_out += "No search results found for query: \"" + clean_q + "\"";
        }

        doc.clean_text = text_out;
        if (!top_yt_id.empty()) {
            doc.raw_html = generate_youtube_preview_html(top_yt_id, top_yt_title, "", "", doc.url);
        } else {
            doc.raw_html = html_cards;
        }
        return doc;
    } catch (const std::exception& e) {
        doc.clean_text = "[Error parsing Tavily response: " + std::string(e.what()) + "]";
        return doc;
    }
}

inline RetrievedDocument search_brave(const std::string& clean_q, int num_results, const std::string& api_key) {
    RetrievedDocument doc;
    doc.url = "https://search.brave.com/search?q=" + url_encode(clean_q);
    doc.title = "Brave Search: " + clean_q;

    if (api_key.empty()) {
        doc.clean_text = "Search provider error: Brave API key is not configured. Please configure your Brave API key in settings or select another search provider.";
        return doc;
    }

    std::string api_url = "https://api.brave.com/res/v1/web/search?q=" + url_encode(clean_q) + "&count=" + std::to_string(num_results);
    std::string resp = http_request_native("GET", api_url, "", {"Accept: application/json", "X-Subscription-Token: " + api_key});

    if (resp.empty()) {
        doc.clean_text = "[Error: No response received from Brave Search API]";
        return doc;
    }

    try {
        json j = json::parse(resp);
        std::string text_out = "[Web Search Results (Brave): \"" + clean_q + "\"]\n\n";
        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">Brave Search: " + clean_q + "</h2>";

        int count = 0;
        if (j.contains("web") && j["web"].is_object() && j["web"].contains("results") && j["web"]["results"].is_array()) {
            for (const auto& item : j["web"]["results"]) {
                count++;
                std::string item_title = item.value("title", "");
                std::string item_link = item.value("url", "");
                std::string item_desc = item.value("description", "");

                text_out += std::to_string(count) + ". **" + item_title + "**\n";
                text_out += "   URL: " + item_link + "\n";
                text_out += "   Snippet: " + item_desc + "\n\n";

                html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
                html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
                html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_desc + "</p>";
                html_cards += "</div>";
                if (count >= num_results) break;
            }
        }
        html_cards += "</div>";

        if (count == 0) {
            text_out += "No search results found for query: \"" + clean_q + "\"";
        }

        doc.clean_text = text_out;
        doc.raw_html = html_cards;
        return doc;
    } catch (const std::exception& e) {
        doc.clean_text = "[Error parsing Brave response: " + std::string(e.what()) + "]";
        return doc;
    }
}

inline RetrievedDocument search_searxng(const std::string& clean_q, int num_results, const std::string& custom_instance_url) {
    RetrievedDocument doc;
    std::string base_url = !custom_instance_url.empty() ? custom_instance_url : (!g_searxng_url.empty() ? g_searxng_url : "");
    while (!base_url.empty() && base_url.back() == '/') base_url.pop_back();

    std::string resp = "";
    if (!base_url.empty() && base_url != "https://searx.be") {
        std::string api_url = base_url + "/search?q=" + url_encode(clean_q) + "&format=json&categories=general";
        std::string candidate_resp = http_request_native("GET", api_url, "", {"Accept: application/json", "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, 3000);
        if (!candidate_resp.empty() && candidate_resp.find("\"results\"") != std::string::npos) {
            resp = std::move(candidate_resp);
            doc.url = base_url + "/search?q=" + url_encode(clean_q);
            doc.title = "SearXNG Search: " + clean_q;
        }
    }

    if (resp.empty()) {
        doc.clean_text = "Search provider error: Unable to connect to SearXNG instance (" + (base_url.empty() ? "unconfigured" : base_url) + "). Please configure a valid instance URL or select another search provider in settings.";
        return doc;
    }

    try {
        json j = json::parse(resp);
        std::string text_out = "[Web Search Results (SearXNG Metasearch): \"" + clean_q + "\"]\n\n";
        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">SearXNG Metasearch: " + clean_q + "</h2>";

        int count = 0;
        if (j.contains("results") && j["results"].is_array()) {
            for (const auto& item : j["results"]) {
                count++;
                std::string item_title = item.value("title", "");
                std::string item_link = item.value("url", "");
                std::string item_content = item.value("content", "");

                text_out += std::to_string(count) + ". **" + item_title + "**\n";
                text_out += "   URL: " + item_link + "\n";
                text_out += "   Snippet: " + item_content + "\n\n";

                html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
                html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
                html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_content + "</p>";
                html_cards += "</div>";
                if (count >= num_results) break;
            }
        }
        html_cards += "</div>";

        if (count == 0) {
            text_out += "No search results found for query: \"" + clean_q + "\"";
        }

        doc.clean_text = text_out;
        doc.raw_html = html_cards;
        return doc;
    } catch (const std::exception& e) {
        doc.clean_text = "[Error parsing SearXNG response: " + std::string(e.what()) + "]";
        return doc;
    }
}

inline RetrievedDocument search_serper(const std::string& clean_q, int num_results, const std::string& api_key) {
    RetrievedDocument doc;
    doc.url = "https://google.com/search?q=" + url_encode(clean_q);
    doc.title = "Serper (Google Search): " + clean_q;

    if (api_key.empty()) {
        doc.clean_text = "Search provider error: Serper API key is not configured. Please configure your Serper API key in settings or select another search provider.";
        return doc;
    }

    json req_body = {
        {"q", clean_q},
        {"num", num_results}
    };

    std::string resp = http_request_native("POST", "https://google.serper.dev/search", req_body.dump(), {"Content-Type: application/json", "X-API-KEY: " + api_key});
    if (resp.empty()) {
        doc.clean_text = "[Error: No response received from Serper API]";
        return doc;
    }

    try {
        json j = json::parse(resp);
        std::string text_out = "[Google Search Results (Serper.dev): \"" + clean_q + "\"]\n\n";
        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">Google Search: " + clean_q + "</h2>";

        int count = 0;
        if (j.contains("organic") && j["organic"].is_array()) {
            for (const auto& item : j["organic"]) {
                count++;
                std::string item_title = item.value("title", "");
                std::string item_link = item.value("link", "");
                std::string item_snippet = item.value("snippet", "");

                text_out += std::to_string(count) + ". **" + item_title + "**\n";
                text_out += "   URL: " + item_link + "\n";
                text_out += "   Snippet: " + item_snippet + "\n\n";

                html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
                html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
                html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_snippet + "</p>";
                html_cards += "</div>";
                if (count >= num_results) break;
            }
        }
        html_cards += "</div>";

        if (count == 0) {
            text_out += "No search results found for query: \"" + clean_q + "\"";
        }

        doc.clean_text = text_out;
        doc.raw_html = html_cards;
        return doc;
    } catch (const std::exception& e) {
        doc.clean_text = "[Error parsing Serper response: " + std::string(e.what()) + "]";
        return doc;
    }
}

inline RetrievedDocument search_google(const std::string& clean_q, int num_results, const std::string& custom_key, const std::string& custom_cx) {
    RetrievedDocument doc;
    std::string api_key = !custom_key.empty() ? custom_key : g_google_search_api_key;
    std::string cx = !custom_cx.empty() ? custom_cx : g_google_search_cx;

    doc.url = "https://www.google.com/search?q=" + url_encode(clean_q);
    doc.title = "Google Search: " + clean_q;

    if (api_key.empty() || cx.empty()) {
        doc.clean_text = "Search provider error: Google Search API key or Search Engine ID (CX) is not configured. Please configure them in settings or select another search provider.";
        doc.raw_html = "<div style=\"padding:20px; font-family:sans-serif; color:#e2e8f0; background:#1e293b; border-radius:8px;\">"
                       "<h3>Google Search: " + clean_q + "</h3>"
                       "<p>Google Search API key or Search Engine ID (CX) is not configured.</p>"
                       "</div>";
        return doc;
    }

    std::string api_url = "https://www.googleapis.com/customsearch/v1?key=" + url_encode(api_key) +
                          "&cx=" + url_encode(cx) +
                          "&q=" + url_encode(clean_q) +
                          "&num=" + std::to_string(num_results);

    std::string json_resp = http_request_native("GET", api_url);
    if (json_resp.empty()) {
        doc.clean_text = "[Error: No response received from Google Custom Search API]";
        return doc;
    }

    try {
        json j = json::parse(json_resp);
        if (j.contains("error")) {
            std::string err_msg = j["error"].is_object() ? j["error"].value("message", "Unknown error") : j["error"].dump();
            doc.clean_text = "[Google Search API Error: " + err_msg + "]";
            return doc;
        }

        std::string text_out = "[Google Search Results for: \"" + clean_q + "\"]\n\n";
        std::string html_cards = "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;\">";
        html_cards += "<h2 style=\"margin:0 0 16px 0; font-size:18px; color:#60a5fa;\">Google Search: " + clean_q + "</h2>";

        int count = 0;
        if (j.contains("items") && j["items"].is_array()) {
            for (const auto& item : j["items"]) {
                count++;
                std::string item_title = item.value("title", "");
                std::string item_link = item.value("link", "");
                std::string item_snippet = item.value("snippet", "");

                text_out += std::to_string(count) + ". **" + item_title + "**\n";
                text_out += "   URL: " + item_link + "\n";
                text_out += "   Snippet: " + item_snippet + "\n\n";

                html_cards += "<div style=\"background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;\">";
                html_cards += "<a href=\"" + item_link + "\" target=\"_blank\" style=\"font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;\">" + item_title + " &rarr;</a>";
                html_cards += "<p style=\"font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;\">" + item_snippet + "</p>";
                html_cards += "</div>";
                if (count >= num_results) break;
            }
        }
        html_cards += "</div>";

        if (count == 0) {
            text_out += "No search results found for query: \"" + clean_q + "\"";
        }

        doc.clean_text = text_out;
        doc.raw_html = html_cards;
        return doc;
    } catch (const std::exception& e) {
        doc.clean_text = "[Error parsing Google Search API response: " + std::string(e.what()) + "]";
        return doc;
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  Universal Web Search Dispatcher
// ════════════════════════════════════════════════════════════════════════════════

inline RetrievedDocument web_search_full(
    const std::string& query,
    int num_results = 5,
    const std::string& site = "",
    const std::string& custom_provider = "",
    const std::string& custom_key = "",
    const std::string& custom_cx = "",
    const std::string& custom_searx_url = ""
) {
    load_config_from_disk();
    if (num_results < 1) num_results = 1;
    if (num_results > 10) num_results = 10;

    std::string clean_q = query;
    size_t f = clean_q.find_first_not_of(" \t\r\n");
    size_t l = clean_q.find_last_not_of(" \t\r\n");
    if (f != std::string::npos && l != std::string::npos) clean_q = clean_q.substr(f, l - f + 1);
    if (!site.empty()) clean_q += " site:" + site;

    // 1. Direct YouTube Search First for media/video queries (0 API cost, instant response)
    if (g_fast_media_search && is_media_search_query(clean_q)) {
        RetrievedDocument yt_doc = search_youtube_direct(clean_q, std::min(num_results, 3));
        if (!yt_doc.clean_text.empty() && !yt_doc.url.empty()) {
            return yt_doc;
        }
        // Direct YouTube search failed or yielded 0 results -> seamlessly proceed to configured provider fallback below!
    }

    std::string provider = !custom_provider.empty() ? custom_provider : g_search_provider;
    if (provider.empty()) provider = "tavily";

    RetrievedDocument res_doc;
    if (provider == "duckduckgo" || provider == "ddg") {
        res_doc = search_duckduckgo_lite(clean_q, num_results);
    } else if (provider == "tavily") {
        std::string key = !custom_key.empty() ? custom_key : g_tavily_api_key;
        if (!key.empty()) {
            res_doc = search_tavily(clean_q, num_results, key);
        }
    } else if (provider == "brave") {
        std::string key = !custom_key.empty() ? custom_key : g_brave_api_key;
        if (!key.empty()) {
            res_doc = search_brave(clean_q, num_results, key);
        }
    } else if (provider == "searxng" || provider == "searx") {
        std::string s_url = !custom_searx_url.empty() ? custom_searx_url : g_searxng_url;
        res_doc = search_searxng(clean_q, num_results, s_url);
    } else if (provider == "serper") {
        std::string key = !custom_key.empty() ? custom_key : g_serper_api_key;
        if (!key.empty()) {
            res_doc = search_serper(clean_q, num_results, key);
        }
    } else if (provider == "google") {
        res_doc = search_google(clean_q, num_results, custom_key, custom_cx);
    }

    bool has_valid_results = !res_doc.clean_text.empty() &&
                             res_doc.clean_text.find("Search provider error") == std::string::npos &&
                             res_doc.clean_text.find("[Tavily Error:") == std::string::npos &&
                             res_doc.clean_text.find("[Brave Error:") == std::string::npos &&
                             res_doc.clean_text.find("[Serper Error:") == std::string::npos &&
                             res_doc.clean_text.find("[Google Search Error:") == std::string::npos &&
                             res_doc.clean_text.find("Error:") == std::string::npos;
    if (has_valid_results) {
        return res_doc;
    }

    // Zero-config automatic fallback: DuckDuckGo Lite -> Wikipedia API -> explicit non-empty notice
    RetrievedDocument fallback_doc = search_duckduckgo_lite(clean_q, num_results);
    if (!fallback_doc.clean_text.empty()) {
        return fallback_doc;
    }

    RetrievedDocument wiki_doc = search_wikipedia(clean_q, num_results);
    if (!wiki_doc.clean_text.empty()) {
        return wiki_doc;
    }

    if (!res_doc.clean_text.empty()) {
        return res_doc;
    }

    fallback_doc.clean_text =
        "[Web Search Results: \"" + clean_q + "\"]\n"
        "No matching web results were returned for this query (0 hits or search engine rate-limited repeated queries). "
        "Do NOT repeat similar web_search calls — synthesize your answer now using any results already retrieved above and your general knowledge.";
    return fallback_doc;
}

inline std::string web_search_content(
    const std::string& query,
    int num_results = 5,
    const std::string& site = "",
    const std::string& provider = "",
    const std::string& key = "",
    const std::string& cx = "",
    const std::string& searx_url = ""
) {
    RetrievedDocument doc = web_search_full(query, num_results, site, provider, key, cx, searx_url);
    return doc.clean_text;
}

// Backwards-compatible aliases
inline RetrievedDocument google_search_full(
    const std::string& query,
    int num_results = 5,
    const std::string& site = "",
    const std::string& custom_key = "",
    const std::string& custom_cx = ""
) {
    return web_search_full(query, num_results, site, "google", custom_key, custom_cx);
}

inline std::string google_search_content(
    const std::string& query,
    int num_results = 5,
    const std::string& site = "",
    const std::string& api_key = "",
    const std::string& cx = ""
) {
    return web_search_content(query, num_results, site, "google", api_key, cx);
}

// ════════════════════════════════════════════════════════════════════════════════
//  Built-in Tool Schemas & Definitions
// ════════════════════════════════════════════════════════════════════════════════

inline std::string get_builtin_tools_json() {
    return R"JSON([
  {
    "type": "function",
    "function": {
      "name": "web_search",
      "description": "Search the web to find relevant web pages, articles, documentation, research, and current information across the Internet using the active search provider (Tavily, Brave, SearXNG, Serper, or Google).",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "The search query string (e.g. 'latest quantum computing breakthroughs', 'Tino Bruno GitHub', 'llama.cpp documentation')."
          },
          "num_results": {
            "type": "integer",
            "description": "Optional number of search results to return (1-10, default: 5)."
          },
          "site": {
            "type": "string",
            "description": "Optional domain filter to restrict search to a specific website (e.g. 'github.com', 'wikipedia.org', 'arxiv.org')."
          }
        },
        "required": ["query"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "google_search",
      "description": "Search the web to find relevant web pages, articles, documentation, research, and current information (alias for web_search).",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "The search query string (e.g. 'latest quantum computing breakthroughs', 'Tino Bruno GitHub', 'llama.cpp documentation')."
          },
          "num_results": {
            "type": "integer",
            "description": "Optional number of search results to return (1-10, default: 5)."
          },
          "site": {
            "type": "string",
            "description": "Optional domain filter to restrict search to a specific website (e.g. 'github.com', 'wikipedia.org', 'arxiv.org')."
          }
        },
        "required": ["query"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "fetch_url",
      "description": "Fetch web content, inspect raw source code, or extract JavaScript/links from a public web URL (HTTP/HTTPS). Raw responses are cached to '.moecher_web_cache.html' for dynamic script/JSON parsing.",
      "parameters": {
        "type": "object",
        "properties": {
          "url": {
            "type": "string",
            "description": "The complete HTTP or HTTPS URL or search query to fetch (e.g. https://www.youtube.com/results?search_query=topic, https://www.google.com/search?q=quantum+computing, https://en.wikipedia.org/wiki/Special:Search?search=Topic, or https://raw.githubusercontent.com/...)"
          },
          "mode": {
            "type": "string",
            "enum": ["text", "raw", "scripts", "links"],
            "description": "Optional extraction mode: 'text' (default: clean readable article text, metadata, detected links), 'raw' (unmodified raw HTML/source code), 'scripts' (extracts inline JavaScript, script tags, and JSON-LD data), or 'links' (extracts all hyperlinks)."
          },
          "pattern": {
            "type": "string",
            "description": "Optional case-insensitive substring or keyword filter. In 'raw' mode, extracts surrounding context windows around matches; in 'scripts' mode, extracts scripts containing this keyword; in 'links' mode, extracts URLs/anchors containing this keyword."
          },
          "offset": {
            "type": "integer",
            "description": "Optional pagination offset for matches/scripts/links (default: 0)."
          },
          "max_chars": {
            "type": "integer",
            "description": "Optional maximum character length for the output (default: 4000)."
          }
        },
        "required": ["url"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "Read the text contents of a file on the local file system. Supports line numbering and viewing line ranges.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "The relative or absolute file path to read (e.g. 'src/main.cpp' or 'config.json')."
          },
          "start_line": {
            "type": "integer",
            "description": "Optional 1-indexed starting line number (default: 1)."
          },
          "end_line": {
            "type": "integer",
            "description": "Optional 1-indexed ending line number (default: -1 for entire file)."
          }
        },
        "required": ["path"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "write_file",
      "description": "Create a new file or completely overwrite an existing file with the provided text content.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "The relative or absolute file path to write."
          },
          "content": {
            "type": "string",
            "description": "The complete text content to write to the file."
          },
          "overwrite": {
            "type": "boolean",
            "description": "Whether to overwrite if file already exists (default: true)."
          }
        },
        "required": ["path", "content"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "edit_file",
      "description": "Perform a precise search-and-replace on a unique block of text within an existing file.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "The relative or absolute file path to modify."
          },
          "target_content": {
            "type": "string",
            "description": "The exact unique substring within the file to replace (must match exactly including whitespace)."
          },
          "replacement_content": {
            "type": "string",
            "description": "The new replacement text to insert in place of target_content."
          }
        },
        "required": ["path", "target_content", "replacement_content"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "inspect_live_preview",
      "description": "Inspect live runtime state, console logs/warnings, DOM elements, and simulate user interactions (click, key press/hold, input, frame wait) inside the Live Browser & WebGL2 Preview iframe.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {
            "type": "string",
            "description": "Optional workspace .html file path to load into Live Preview if not already active."
          },
          "actions": {
            "type": "array",
            "description": "Optional ordered UI interactions to perform before evaluating expression, e.g. [{\"type\":\"click\",\"selector\":\"#start\"}, {\"type\":\"key\",\"key\":\"ArrowUp\",\"duration_ms\":250}, {\"type\":\"wait\",\"duration_ms\":200}].",
            "items": { "type": "object" }
          },
          "expression": {
            "type": "string",
            "description": "Optional JavaScript expression evaluated in the live preview global scope to inspect runtime variables, DOM state, or computed values."
          }
        }
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "execute_command",
      "description": "Execute a safe terminal or shell command on the local host system (e.g. dir, python script.py, git status, ninja -C build, cargo test) and return its output.",
      "parameters": {
        "type": "object",
        "properties": {
          "command": {
            "type": "string",
            "description": "The exact shell command line to execute."
          }
        },
        "required": ["command"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "record_finding",
      "description": "Persist a confirmed security vulnerability or Git history OPSEC leak immediately upon verification. Slices exact verbatim lines from disk into findings_ledger.jsonl.",
      "parameters": {
        "type": "object",
        "properties": {
          "file": { "type": "string" },
          "start_line": { "type": "integer" },
          "end_line": { "type": "integer" },
          "additional_locations": { "type": "array" },
          "git_commit_sha": { "type": "string" },
          "severity": { "type": "string", "enum": ["Critical", "High", "Medium", "Low", "Info"] },
          "title": { "type": "string" },
          "cwe": { "type": "string" },
          "applicability": { "type": "string" },
          "caller_trace": { "type": "string" },
          "attack_mechanics": { "type": "string" },
          "remediation": { "type": "string" }
        },
        "required": ["file", "start_line", "end_line", "severity", "title", "applicability", "caller_trace", "attack_mechanics", "remediation"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "record_ruled_out",
      "description": "Persist a verified non-issue, dead-code helper (0 callers), or already-mitigated security control into ruled_out_ledger.jsonl.",
      "parameters": {
        "type": "object",
        "properties": {
          "area": { "type": "string" },
          "file": { "type": "string" },
          "start_line": { "type": "integer" },
          "end_line": { "type": "integer" },
          "reason": { "type": "string" }
        },
        "required": ["area", "file", "reason"]
      }
    }
  }
])JSON";
}

// ════════════════════════════════════════════════════════════════════════════════
//  Tool Call Extraction & Parsing (Omnivorous & Resilient)
// ════════════════════════════════════════════════════════════════════════════════

struct ToolCall {
    std::string id;
    std::string type = "function";
    std::string name;
    std::string arguments; // serialized JSON string
};

inline std::string canonicalize_and_validate_tool_name(std::string fn_name) {
    while (!fn_name.empty() && (fn_name.front() == ' ' || fn_name.front() == '\t' || fn_name.front() == '\n' || fn_name.front() == '\r' || fn_name.front() == '"' || fn_name.front() == '\'')) {
        fn_name.erase(0, 1);
    }
    while (!fn_name.empty() && (fn_name.back() == ' ' || fn_name.back() == '\t' || fn_name.back() == '\n' || fn_name.back() == '\r' || fn_name.back() == '"' || fn_name.back() == '\'')) {
        fn_name.pop_back();
    }
    if (fn_name.empty()) return "";

    if (fn_name == "fetch" || fn_name == "fetch_page" || fn_name == "browse" || fn_name == "curl" || fn_name == "get_url") fn_name = "fetch_url";
    else if (fn_name == "search" || fn_name == "google_search") fn_name = "web_search";
    else if (fn_name == "bash" || fn_name == "sh" || fn_name == "shell" || fn_name == "cmd" || fn_name == "exec" || fn_name == "run_command") fn_name = "execute_command";
    else if (fn_name == "read" || fn_name == "view_file" || fn_name == "cat") fn_name = "read_file";
    else if (fn_name == "ls" || fn_name == "dir" || fn_name == "list_files" || fn_name == "list_dir") fn_name = "list_directory";
    else if (fn_name == "grep" || fn_name == "grep_search" || fn_name == "ripgrep" || fn_name == "rg" || fn_name == "find_in_files" || fn_name == "search_code") fn_name = "search_files";
    else if (fn_name == "write" || fn_name == "create_file") fn_name = "write_file";
    else if (fn_name == "edit" || fn_name == "modify_file") fn_name = "edit_file";
    else if (fn_name == "browser_eval" || fn_name == "eval_preview" || fn_name == "inspect_preview" || fn_name == "preview_eval" || fn_name == "browser_console") fn_name = "inspect_live_preview";
    else if (fn_name == "set_expression" || fn_name == "avatar_expression" || fn_name == "express_emotion" || fn_name == "minnie_emotion") fn_name = "minnie_express";

    bool is_valid_tool_name =
        (fn_name == "web_search" || fn_name == "youtube_search" || fn_name == "fetch_url" ||
         fn_name == "read_file" || fn_name == "list_directory" || fn_name == "search_files" ||
         fn_name == "write_file" || fn_name == "edit_file" || fn_name == "inspect_live_preview" ||
         fn_name == "execute_command" || fn_name == "record_finding" || fn_name == "record_ruled_out" ||
         fn_name == "create_3d_model" || fn_name == "model_3d" || fn_name == "minnie_express" ||
         fn_name.rfind("mcp__", 0) == 0 || fn_name.rfind("tinobruno-", 0) == 0);
    return is_valid_tool_name ? fn_name : "";
}

inline std::string unescape_lenient_json_string(const std::string& raw) {
    // If raw already contains real newlines and very few escaped \n sequences, treat raw newlines literally
    // while still unescaping explicit \" and \n sequences where present.
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            char next = raw[i + 1];
            if (next == 'n') { out += '\n'; i++; }
            else if (next == 'r') { out += '\r'; i++; }
            else if (next == 't') { out += '\t'; i++; }
            else if (next == '"') { out += '"'; i++; }
            else if (next == '\\') { out += '\\'; i++; }
            else if (next == '/') { out += '/'; i++; }
            else { out += raw[i]; }
        } else {
            out += raw[i];
        }
    }
    return out;
}

inline std::string extract_lenient_json_field(const std::string& str, const std::string& key, size_t search_from = 0, bool greedy_to_end = false) {
    std::string pat = "\"" + key + "\"";
    size_t kpos = str.find(pat, search_from);
    if (kpos == std::string::npos) return "";
    size_t colon = str.find(':', kpos + pat.size());
    if (colon == std::string::npos) return "";
    size_t q1 = colon + 1;
    while (q1 < str.size() && (str[q1] == ' ' || str[q1] == '\t' || str[q1] == '\n' || str[q1] == '\r')) q1++;
    if (q1 >= str.size() || str[q1] != '"') return "";
    size_t val_start = q1 + 1;

    if (!greedy_to_end) {
        bool esc = false;
        for (size_t i = val_start; i < str.size(); ++i) {
            if (esc) { esc = false; continue; }
            if (str[i] == '\\') { esc = true; continue; }
            if (str[i] == '"') {
                return unescape_lenient_json_string(str.substr(val_start, i - val_start));
            }
        }
        return unescape_lenient_json_string(str.substr(val_start));
    }

    // Greedy extraction for large code/content fields where inner JS/HTML may have unescaped quotes or truncation.
    // First clamp scan_end BEFORE any subsequent adjacent JSON tool object (e.g. `"}} {"name": "write_file", ...`).
    size_t scan_end = str.size();
    {
        static const std::regex next_tool_re(R"re("\s*\}\s*\}\s*,?\s*\{\s*"(?:name|tool|tool_name|function|action)"\s*:)re", std::regex_constants::icase);
        std::smatch m_next;
        std::string tail_view = str.substr(val_start);
        if (std::regex_search(tail_view, m_next, next_tool_re)) {
            scan_end = val_start + static_cast<size_t>(m_next.position()) + 1; // include closing `"` of current field
        }
    }

    size_t end_quote = std::string::npos;
    // Walk backwards from scan_end skipping whitespace and closing braces `}`
    size_t scan = scan_end;
    while (scan > val_start && (str[scan - 1] == ' ' || str[scan - 1] == '\t' || str[scan - 1] == '\n' || str[scan - 1] == '\r' || str[scan - 1] == '}')) {
        scan--;
    }
    if (scan > val_start && str[scan - 1] == '"') {
        end_quote = scan - 1;
    } else {
        size_t rq = str.rfind('"', scan_end - 1);
        if (rq != std::string::npos && rq > val_start) {
            // Only use rfind('"') if what follows looks like another JSON key `, "key":` or closing braces
            std::string after = str.substr(rq + 1, scan_end - (rq + 1));
            size_t af = after.find_first_not_of(" \t\n\r");
            if (af == std::string::npos || after[af] == '}' || after[af] == ',') {
                end_quote = rq;
            }
        }
    }
    std::string slice = (end_quote != std::string::npos && end_quote >= val_start)
        ? str.substr(val_start, end_quote - val_start)
        : str.substr(val_start, scan_end - val_start);
    return unescape_lenient_json_string(slice);
}

// Parse Qwen3 / Qwen3.5 / Qwen3.8 / Nemotron XML tool format:
//   <function=create_3d_model>
//   <parameter=name>Three Ripening Bananas</parameter>
//   <parameter=code>function createModel(...) { ... }</parameter>
//   </function>
// Supports both closed and truncated/unclosed <parameter=...> and <function=...> blocks.
inline std::string to_lower_ascii(const std::string& s);

inline std::string json_get_string(const nlohmann::json& j, const char* key, const std::string& def_val = "") {
    if (!j.is_object() || !j.contains(key) || j[key].is_null()) return def_val;
    const auto& v = j[key];
    if (v.is_string()) return v.get<std::string>();
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    if (v.is_number()) return v.dump();
    return def_val;
}

inline bool json_get_bool(const nlohmann::json& j, const char* key, bool def_val = false) {
    if (!j.is_object() || !j.contains(key) || j[key].is_null()) return def_val;
    const auto& v = j[key];
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = c + ('a' - 'A');
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(0, 1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
        if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
        if (s == "false" || s == "0" || s == "no" || s == "off") return false;
    }
    return def_val;
}

inline int json_get_int(const nlohmann::json& j, const char* key, int def_val = 0) {
    if (!j.is_object() || !j.contains(key) || j[key].is_null()) return def_val;
    const auto& v = j[key];
    if (v.is_number_integer()) return v.get<int>();
    if (v.is_number()) return (int)v.get<double>();
    if (v.is_string()) {
        try { return std::stoi(v.get<std::string>()); } catch (...) {}
    }
    return def_val;
}

inline bool try_parse_xml_function_call(const std::string& str, ToolCall& tc, int idx) {
    size_t fn_open = std::string::npos;
    std::string lower = str;
    for (char& ch : lower) if (ch >= 'A' && ch <= 'Z') ch = ch + ('a' - 'A');

    fn_open = lower.find("<function");
    if (fn_open == std::string::npos) return false;
    // Ensure it's <function=... or <function name=...
    size_t gt = str.find('>', fn_open + 9);
    if (gt == std::string::npos) return false;

    std::string header = str.substr(fn_open + 9, gt - (fn_open + 9));
    std::string raw_fn_name;
    size_t eq = header.find('=');
    if (eq != std::string::npos) {
        std::string lhs = header.substr(0, eq);
        std::string rhs = header.substr(eq + 1);
        while (!lhs.empty() && (lhs.front() == ' ' || lhs.front() == '\t')) lhs.erase(0, 1);
        while (!lhs.empty() && (lhs.back() == ' ' || lhs.back() == '\t')) lhs.pop_back();
        if (lhs.empty() || lhs == "name" || lhs == "Name") {
            raw_fn_name = rhs;
        }
    }
    std::string fn_name = canonicalize_and_validate_tool_name(raw_fn_name);
    if (fn_name.empty()) return false;

    size_t fn_body_start = gt + 1;
    size_t fn_close = lower.find("</function", fn_body_start);
    std::string fn_body = (fn_close != std::string::npos)
        ? str.substr(fn_body_start, fn_close - fn_body_start)
        : str.substr(fn_body_start);

    std::string lower_body = fn_body;
    for (char& ch : lower_body) if (ch >= 'A' && ch <= 'Z') ch = ch + ('a' - 'A');

    nlohmann::json args = nlohmann::json::object();
    size_t p_search = 0;
    bool found_any_param = false;
    bool any_unclosed_param = false;
    while (p_search < lower_body.size()) {
        size_t p_open = lower_body.find("<parameter", p_search);
        if (p_open == std::string::npos) break;
        size_t p_gt = fn_body.find('>', p_open + 10);
        if (p_gt == std::string::npos) break;

        std::string p_hdr = fn_body.substr(p_open + 10, p_gt - (p_open + 10));
        std::string p_name;
        size_t peq = p_hdr.find('=');
        if (peq != std::string::npos) {
            p_name = p_hdr.substr(peq + 1);
            // Strip optional quotes and trailing attributes like string="true"
            while (!p_name.empty() && (p_name.front() == ' ' || p_name.front() == '\t')) p_name.erase(0, 1);
            if (!p_name.empty() && (p_name.front() == '"' || p_name.front() == '\'')) {
                char q = p_name.front();
                size_t qend = p_name.find(q, 1);
                p_name = (qend != std::string::npos) ? p_name.substr(1, qend - 1) : p_name.substr(1);
            } else {
                size_t sp = p_name.find_first_of(" \t\r\n");
                if (sp != std::string::npos) p_name = p_name.substr(0, sp);
            }
        }

        size_t val_start = p_gt + 1;
        size_t p_close = lower_body.find("</parameter", val_start);
        size_t next_p_open = lower_body.find("<parameter", val_start);
        size_t val_end = fn_body.size();
        if (p_close != std::string::npos && (next_p_open == std::string::npos || p_close <= next_p_open)) {
            val_end = p_close;
            size_t p_close_gt = fn_body.find('>', p_close);
            p_search = (p_close_gt != std::string::npos) ? (p_close_gt + 1) : fn_body.size();
        } else if (next_p_open != std::string::npos) {
            val_end = next_p_open;
            p_search = next_p_open;
        } else {
            any_unclosed_param = true;
            p_search = fn_body.size();
        }

        std::string p_val = fn_body.substr(val_start, val_end - val_start);
        // Qwen XML wraps parameter values with a single leading and trailing newline:
        // <parameter=code>\nfunction createModel...\n</parameter>
        if (!p_val.empty() && p_val.front() == '\r') p_val.erase(0, 1);
        if (!p_val.empty() && p_val.front() == '\n') p_val.erase(0, 1);
        if (!p_val.empty() && p_val.back() == '\n') p_val.pop_back();
        if (!p_val.empty() && p_val.back() == '\r') p_val.pop_back();

        if (!p_name.empty()) {
            found_any_param = true;
            bool force_string = (p_name == "code" || p_name == "content" || p_name == "replacement_content" ||
                                 p_name == "target_content" || p_name == "old_content" || p_name == "path" ||
                                 p_name == "command" || p_name == "query" || p_name == "url" ||
                                 p_name == "name" || p_name == "expression" || p_name == "mode" || p_name == "pattern");
            if (force_string) {
                args[p_name] = p_val;
            } else {
                std::string p_low = p_val;
                for (char& c : p_low) if (c >= 'A' && c <= 'Z') c = c + ('a' - 'A');
                if (p_low == "true") {
                    args[p_name] = true;
                } else if (p_low == "false") {
                    args[p_name] = false;
                } else if (p_low == "null" || p_low == "none") {
                    args[p_name] = nullptr;
                } else {
                    try {
                        if (!p_val.empty() && (p_val[0] == '{' || p_val[0] == '[' || std::isdigit((unsigned char)p_val[0]) || (p_val[0] == '-' && p_val.size() > 1 && std::isdigit((unsigned char)p_val[1])))) {
                            args[p_name] = nlohmann::json::parse(p_val);
                        } else {
                            args[p_name] = p_val;
                        }
                    } catch (...) {
                        args[p_name] = p_val;
                    }
                }
            }
        }
    }

    if (!found_any_param) {
        size_t fb = fn_body.find_first_not_of(" \t\n\r");
        size_t lb = fn_body.find_last_not_of(" \t\n\r");
        if (fb != std::string::npos && lb != std::string::npos) {
            std::string trimmed_body = fn_body.substr(fb, lb - fb + 1);
            if (!trimmed_body.empty() && trimmed_body.front() == '{') {
                try { args = nlohmann::json::parse(trimmed_body); } catch (...) {}
            }
        }
    }

    if ((fn_name == "write_file" || fn_name == "edit_file") && (fn_close == std::string::npos || any_unclosed_param)) {
        args["__truncated"] = true;
    }

    tc.name = fn_name;
    tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
    tc.type = "function";
    tc.arguments = args.dump();
    return true;
}

inline bool try_parse_tool_json(const std::string& str, ToolCall& tc, int idx) {
    if (try_parse_xml_function_call(str, tc, idx)) {
        return true;
    }
    try {
        nlohmann::json j = nlohmann::json::parse(str);
        if (!j.is_object()) return false;

        std::string fn_name;
        if (j.contains("action") && j["action"].is_string()) {
            fn_name = j["action"].get<std::string>();
        } else if (j.contains("tool") && j["tool"].is_string()) {
            fn_name = j["tool"].get<std::string>();
        } else if (j.contains("tool_name") && j["tool_name"].is_string()) {
            fn_name = j["tool_name"].get<std::string>();
        } else if (j.contains("function") && j["function"].is_string()) {
            fn_name = j["function"].get<std::string>();
        } else if (j.contains("function") && j["function"].is_object() && j["function"].contains("name")) {
            fn_name = j["function"]["name"].get<std::string>();
        } else if (j.contains("name") && j["name"].is_string()) {
            // Require explicit tool/function signature so standard data objects like {"name": "John", "age": 23} are never mistaken for tool invocations
            if (j.contains("arguments") || j.contains("parameters") || j.contains("args") ||
                j.value("type", "") == "function" ||
                j.contains("code") || j.contains("content") ||
                j.contains("url") || j.contains("query") || j.contains("command") || j.contains("path") ||
                j.contains("file") || j.contains("area") || j.contains("expression") || j.contains("emotion")) {
                fn_name = j["name"].get<std::string>();
            }
        }

        fn_name = canonicalize_and_validate_tool_name(fn_name);
        if (fn_name.empty()) return false;

        tc.name = fn_name;
        tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
        tc.type = "function";

        if (j.contains("arguments")) {
            if (j["arguments"].is_string()) tc.arguments = j["arguments"].get<std::string>();
            else tc.arguments = j["arguments"].dump();
        } else if (j.contains("parameters")) {
            if (j["parameters"].is_string()) tc.arguments = j["parameters"].get<std::string>();
            else tc.arguments = j["parameters"].dump();
        } else if (j.contains("function") && j["function"].is_object() && j["function"].contains("arguments")) {
            if (j["function"]["arguments"].is_string()) tc.arguments = j["function"]["arguments"].get<std::string>();
            else tc.arguments = j["function"]["arguments"].dump();
        } else {
            // Collect all other keys into arguments (flat schema support like {"name": "fetch_url", "url": "..."})
            nlohmann::json args = nlohmann::json::object();
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.key() != "name" && it.key() != "function" && it.key() != "type") {
                    args[it.key()] = it.value();
                }
            }
            tc.arguments = args.dump();
        }
        return true;
    } catch (...) {
        // Lenient recovery for multiline code/text tool calls where raw newlines, unescaped quotes,
        // or max_tokens truncation caused strict json::parse() to throw!
        std::string raw_fn = extract_lenient_json_field(str, "name", 0, false);
        if (raw_fn.empty()) raw_fn = extract_lenient_json_field(str, "tool", 0, false);
        if (raw_fn.empty()) raw_fn = extract_lenient_json_field(str, "function", 0, false);
        std::string fn_name = canonicalize_and_validate_tool_name(raw_fn);

        if (fn_name == "create_3d_model" || fn_name == "model_3d") {
            size_t args_pos = str.find("\"arguments\"");
            if (args_pos == std::string::npos) args_pos = str.find("\"parameters\"");
            std::string model_title = (args_pos != std::string::npos)
                ? extract_lenient_json_field(str, "name", args_pos, false)
                : "";
            if (model_title.empty() || model_title == fn_name) model_title = "3D Model";
            std::string code = extract_lenient_json_field(str, "code", (args_pos != std::string::npos ? args_pos : 0), true);
            if (!code.empty()) {
                nlohmann::json args = {{"name", model_title}, {"code", code}};
                tc.name = fn_name;
                tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
                tc.type = "function";
                tc.arguments = args.dump();
                return true;
            }
        }
        auto is_json_unclosed = [](const std::string& raw) -> bool {
            size_t l = raw.find_last_not_of(" \t\r\n");
            return l == std::string::npos || raw[l] != '}';
        };
        if (fn_name == "write_file" || str.find("\"write_file\"") != std::string::npos || str.find("'write_file'") != std::string::npos) {
            tc.name = "write_file";
            tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
            tc.type = "function";
            std::string p = extract_lenient_json_field(str, "path", 0, false);
            std::string c = extract_lenient_json_field(str, "content", 0, true);
            nlohmann::json args = {{"path", p}, {"content", c}};
            if (is_json_unclosed(str)) args["__truncated"] = true;
            tc.arguments = args.dump();
            return true;
        }
        if (fn_name == "edit_file" || str.find("\"edit_file\"") != std::string::npos || str.find("'edit_file'") != std::string::npos) {
            tc.name = "edit_file";
            tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
            tc.type = "function";
            if (is_json_unclosed(str)) {
                std::string p = extract_lenient_json_field(str, "path", 0, false);
                nlohmann::json args = {{"path", p}, {"__truncated", true}};
                tc.arguments = args.dump();
            } else {
                tc.arguments = str;
            }
            return true;
        }
        if (!fn_name.empty()) {
            nlohmann::json args = nlohmann::json::object();
            for (const char* k : {"query", "url", "path", "command", "expression", "mode", "pattern"}) {
                std::string v = extract_lenient_json_field(str, k, 0, false);
                if (!v.empty()) args[k] = v;
            }
            if (!args.empty()) {
                tc.name = fn_name;
                tc.id = "call_" + std::to_string(idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
                tc.type = "function";
                tc.arguments = args.dump();
                return true;
            }
        }
        return false;
    }
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string res = s;
    for (char& ch : res) {
        if (ch >= 'A' && ch <= 'Z') ch = ch + ('a' - 'A');
    }
    return res;
}

inline std::string scrub_dsml_and_tool_tags(const std::string& text) {
    std::string out = text;

    // 1. Remove known container blocks: <tag>...</tag>
    static const std::vector<std::pair<std::string, std::string>> container_blocks = {
        {"<\xef\xbd\x9c" "dsml\xef\xbd\x9c" "tool_calls>", "</\xef\xbd\x9c" "dsml\xef\xbd\x9c" "tool_calls>"},
        {"<|dsml|tool_calls>", "</|dsml|tool_calls>"},
        {"<dsml:tool_calls>", "</dsml:tool_calls>"},
        {"<dsml_tool_calls>", "</dsml_tool_calls>"},
        {"<dsml>", "</dsml>"},
        {"<tool_call>", "</tool_call>"},
        {"<tool_calls>", "</tool_calls>"},
        {"<function=", "</function>"},
        {"<function name=", "</function>"},
        {"<\xef\xbd\x9c" "tool call begin\xef\xbd\x9c>", "<\xef\xbd\x9c" "tool call end\xef\xbd\x9c>"},
        {"<|tool call begin|>", "<|tool call end|>"}
    };

    for (const auto& pair : container_blocks) {
        size_t pos = 0;
        while (true) {
            std::string lower = to_lower_ascii(out);
            size_t start = lower.find(pair.first, pos);
            if (start == std::string::npos) break;
            size_t end = lower.find(pair.second, start + pair.first.size());
            if (end != std::string::npos) {
                out.erase(start, (end + pair.second.size()) - start);
            } else {
                out.erase(start);
                break;
            }
            pos = start;
        }
    }

    // 2. Remove any remaining DSML or tool tags (e.g. <｜DSML｜invoke...>, </｜DSML｜invoke>, < DSML...>, <｜tool sep｜>, etc.)
    size_t i = 0;
    while (i < out.size()) {
        if (out[i] == '<') {
            size_t close = out.find('>', i);
            if (close != std::string::npos) {
                std::string tag = out.substr(i, close - i + 1);
                std::string tag_lower = to_lower_ascii(tag);
                if (tag_lower.find("dsml") != std::string::npos ||
                    tag_lower.find("tool_call") != std::string::npos ||
                    tag_lower.find("tool call") != std::string::npos ||
                    tag_lower.find("tool sep") != std::string::npos ||
                    tag_lower.find("tool outputs") != std::string::npos ||
                    tag_lower.rfind("<function=", 0) == 0 ||
                    tag_lower.rfind("<function name=", 0) == 0 ||
                    tag_lower == "</function>" ||
                    tag_lower.rfind("<parameter=", 0) == 0 ||
                    tag_lower.rfind("<parameter name=", 0) == 0 ||
                    tag_lower == "</parameter>") {
                    out.erase(i, close - i + 1);
                    continue;
                }
            }
        }
        i++;
    }

    // Trim leading/trailing whitespace without corrupting valid Markdown code fences or JS/JSON blocks!
    size_t f = out.find_first_not_of(" \t\n\r");
    size_t l = out.find_last_not_of(" \t\n\r");
    if (f != std::string::npos && l != std::string::npos) {
        std::string trimmed = out.substr(f, l - f + 1);
        bool has_code_fence = (trimmed.find("```") != std::string::npos);
        if (!has_code_fence) {
            int open_braces = 0, close_braces = 0;
            for (char ch : trimmed) {
                if (ch == '{') open_braces++;
                else if (ch == '}') close_braces++;
            }
            while (!trimmed.empty() && trimmed.back() == '}' && close_braces > open_braces) {
                trimmed.pop_back();
                close_braces--;
                size_t nb = trimmed.find_last_not_of(" \t\n\r");
                if (nb != std::string::npos) trimmed = trimmed.substr(0, nb + 1);
                else { trimmed.clear(); break; }
            }
        }
        return trimmed;
    }
    return "";
}

inline bool parse_dsml_tool_calls(
    const std::string& text,
    std::string& out_clean,
    std::vector<ToolCall>& out_calls,
    int& call_idx
) {
    try {
        std::regex invoke_re(
            "<[\\s\xef\xbd\x9c|]*DSML[\xef\xbd\x9c|]*invoke[^>]*name=[\"']([^\"']+)[\"'][^>]*>([\\s\\S]*?)<\\/[\\s\xef\xbd\x9c|]*DSML[\xef\xbd\x9c|]*invoke>",
            std::regex_constants::icase
        );

        std::regex param_re(
            "<[\\s\xef\xbd\x9c|]*DSML[\xef\xbd\x9c|]*parameter[^>]*name=[\"']([^\"']+)[\"'][^>]*>([\\s\\S]*?)<\\/[\\s\xef\xbd\x9c|]*DSML[\xef\xbd\x9c|]*parameter>",
            std::regex_constants::icase
        );

        auto words_begin = std::sregex_iterator(text.begin(), text.end(), invoke_re);
        auto words_end = std::sregex_iterator();

        for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
            std::smatch match = *i;
            std::string fn_name = match[1].str();
            std::string invoke_body = match[2].str();

            nlohmann::json args = nlohmann::json::object();
            auto p_begin = std::sregex_iterator(invoke_body.begin(), invoke_body.end(), param_re);
            auto p_end = std::sregex_iterator();
            bool found_param = false;

            for (std::sregex_iterator p = p_begin; p != p_end; ++p) {
                found_param = true;
                std::smatch p_match = *p;
                std::string p_name = p_match[1].str();
                std::string p_val = p_match[2].str();

                if (p_val == "true") args[p_name] = true;
                else if (p_val == "false") args[p_name] = false;
                else if (p_val == "null") args[p_name] = nullptr;
                else {
                    try {
                        if (!p_val.empty() && (p_val[0] == '{' || p_val[0] == '[' || isdigit(p_val[0]) || (p_val[0] == '-' && p_val.size() > 1 && isdigit(p_val[1])))) {
                            args[p_name] = nlohmann::json::parse(p_val);
                        } else {
                            args[p_name] = p_val;
                        }
                    } catch (...) {
                        args[p_name] = p_val;
                    }
                }
            }

            if (!found_param) {
                std::string trimmed_body = invoke_body;
                size_t fb = trimmed_body.find_first_not_of(" \t\n\r");
                size_t lb = trimmed_body.find_last_not_of(" \t\n\r");
                if (fb != std::string::npos && lb != std::string::npos) {
                    trimmed_body = trimmed_body.substr(fb, lb - fb + 1);
                }
                if (!trimmed_body.empty() && trimmed_body.front() == '{' && trimmed_body.back() == '}') {
                    try {
                        args = nlohmann::json::parse(trimmed_body);
                    } catch (...) {
                        args = nlohmann::json::object();
                    }
                }
            }

            ToolCall tc;
            tc.id = "call_" + std::to_string(++call_idx) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
            tc.type = "function";
            tc.name = fn_name;
            tc.arguments = args.dump();
            out_calls.push_back(tc);
        }

        if (!out_calls.empty()) {
            out_clean = scrub_dsml_and_tool_tags(text);
            return true;
        }
    } catch (...) {}

    return false;
}

inline void extract_tool_calls(
    const std::string& response_text,
    std::string& out_clean_content,
    std::vector<ToolCall>& out_tool_calls
) {
    out_tool_calls.clear();
    out_clean_content = response_text;

    int call_idx = 0;

    // 1. Check <tool_call> ... </tool_call>
    std::string start_tag = "<tool_call>";
    std::string end_tag = "</tool_call>";
    size_t tag_pos = response_text.find(start_tag);

    if (tag_pos != std::string::npos) {
        std::string clean_acc;
        size_t last_end = 0;
        size_t search_pos = 0;
        bool had_unparsed_salvage = false;

        while (true) {
            size_t start = response_text.find(start_tag, search_pos);
            if (start == std::string::npos) break;

            size_t end = response_text.find(end_tag, start + start_tag.size());
            if (end == std::string::npos) end = response_text.size();

            clean_acc.append(response_text, last_end, start - last_end);
            size_t c_start = start + start_tag.size();
            size_t c_len = (end > c_start) ? (end - c_start) : 0;
            std::string raw_block = response_text.substr(c_start, c_len);

            // Split raw_block if the LLM placed multiple JSON tool objects or <function=...> calls inside one <tool_call>...</tool_call>
            std::vector<std::string> sub_blocks;
            {
                std::string lb = to_lower_ascii(raw_block);
                if (lb.find("<function") != std::string::npos) {
                    size_t fp = 0;
                    while (true) {
                        size_t fo = lb.find("<function", fp);
                        if (fo == std::string::npos) break;
                        size_t fc = lb.find("</function>", fo + 9);
                        if (fc != std::string::npos) {
                            sub_blocks.push_back(raw_block.substr(fo, (fc + 11) - fo));
                            fp = fc + 11;
                        } else {
                            sub_blocks.push_back(raw_block.substr(fo));
                            break;
                        }
                    }
                } else {
                    // Scan for top-level JSON `{ ... }` objects inside raw_block
                    bool in_str = false, esc = false;
                    int depth = 0;
                    size_t obj_start = std::string::npos;
                    for (size_t bi = 0; bi < raw_block.size(); ++bi) {
                        char ch = raw_block[bi];
                        if (esc) { esc = false; continue; }
                        if (in_str) {
                            if (ch == '\\') esc = true;
                            else if (ch == '"') in_str = false;
                            continue;
                        }
                        if (ch == '"') { in_str = true; continue; }
                        if (ch == '{') {
                            if (depth == 0) obj_start = bi;
                            depth++;
                        } else if (ch == '}') {
                            if (depth > 0) {
                                depth--;
                                if (depth == 0 && obj_start != std::string::npos) {
                                    sub_blocks.push_back(raw_block.substr(obj_start, bi - obj_start + 1));
                                    obj_start = std::string::npos;
                                }
                            }
                        }
                    }
                    if (depth > 0 && obj_start != std::string::npos && !sub_blocks.empty()) {
                        // Trailing truncated second/third JSON tool call inside same <tool_call>
                        sub_blocks.push_back(raw_block.substr(obj_start));
                    }
                    // Fallback regex split if unescaped inner quotes prevented brace depth from returning to 0 between two tool calls
                    if (sub_blocks.size() <= 1) {
                        static const std::regex multi_tool_split_re(R"re(("\s*\}\s*\})\s*,?\s*(\{\s*"(?:name|tool|tool_name|function|action)"\s*:))re", std::regex_constants::icase);
                        std::smatch sm;
                        if (std::regex_search(raw_block, sm, multi_tool_split_re)) {
                            sub_blocks.clear();
                            size_t split_at = static_cast<size_t>(sm.position(1)) + static_cast<size_t>(sm.length(1));
                            size_t second_at = static_cast<size_t>(sm.position(2));
                            sub_blocks.push_back(raw_block.substr(0, split_at));
                            sub_blocks.push_back(raw_block.substr(second_at));
                        }
                    }
                }
            }

            bool parsed_any_in_block = false;
            if (sub_blocks.size() >= 2) {
                for (const auto& sb : sub_blocks) {
                    ToolCall sub_tc;
                    if (try_parse_tool_json(sb, sub_tc, ++call_idx)) {
                        out_tool_calls.push_back(sub_tc);
                        parsed_any_in_block = true;
                    }
                }
            }
            if (!parsed_any_in_block) {
                ToolCall tc;
                if (try_parse_tool_json(raw_block, tc, ++call_idx)) {
                    out_tool_calls.push_back(tc);
                    parsed_any_in_block = true;
                }
            }
            if (!parsed_any_in_block) {
                // Zero-data-loss invariant: NEVER silently erase unparsed <tool_call> payloads!
                // If it contains Three.js / HTML / code, salvage into a fenced Markdown code block.
                had_unparsed_salvage = true;
                size_t rb_f = raw_block.find_first_not_of(" \t\n\r");
                size_t rb_l = raw_block.find_last_not_of(" \t\n\r");
                std::string rb_trim = (rb_f != std::string::npos && rb_l != std::string::npos)
                    ? raw_block.substr(rb_f, rb_l - rb_f + 1)
                    : "";
                if (!rb_trim.empty()) {
                    if (!clean_acc.empty() && clean_acc.back() != '\n') clean_acc += "\n\n";
                    if (rb_trim.find("```") != std::string::npos) {
                        clean_acc += rb_trim + "\n";
                    } else if (rb_trim.find("function createModel") != std::string::npos || rb_trim.find("new THREE.") != std::string::npos) {
                        clean_acc += "```javascript\n" + rb_trim + "\n```\n";
                    } else if (rb_trim.find("<!DOCTYPE html") != std::string::npos || rb_trim.find("<html") != std::string::npos) {
                        clean_acc += "```html\n" + rb_trim + "\n```\n";
                    } else {
                        clean_acc += rb_trim + "\n";
                    }
                }
            }

            last_end = (end < response_text.size()) ? (end + end_tag.size()) : response_text.size();
            search_pos = last_end;
        }

        clean_acc.append(response_text, last_end, response_text.size() - last_end);
        out_clean_content = had_unparsed_salvage ? clean_acc : scrub_dsml_and_tool_tags(clean_acc);
        if (!out_tool_calls.empty() || had_unparsed_salvage) return;
    }

    // 1.5 Check standalone Qwen/Nemotron <function=NAME> ... </function> (supports 1 or more calls) without <tool_call> wrapper
    {
        std::string lower_resp = to_lower_ascii(response_text);
        size_t search_from = 0;
        std::string clean_acc;
        size_t last_kept = 0;
        while (search_from < lower_resp.size()) {
            size_t fn_eq = lower_resp.find("<function=", search_from);
            size_t fn_nm = lower_resp.find("<function name=", search_from);
            size_t fn_pos = std::string::npos;
            if (fn_eq != std::string::npos && fn_nm != std::string::npos) fn_pos = std::min(fn_eq, fn_nm);
            else if (fn_eq != std::string::npos) fn_pos = fn_eq;
            else fn_pos = fn_nm;
            if (fn_pos == std::string::npos) break;

            size_t fn_end = lower_resp.find("</function>", fn_pos);
            std::string fn_block = (fn_end != std::string::npos)
                ? response_text.substr(fn_pos, (fn_end + 11) - fn_pos)
                : response_text.substr(fn_pos);
            ToolCall tc;
            if (try_parse_xml_function_call(fn_block, tc, ++call_idx)) {
                out_tool_calls.push_back(tc);
                clean_acc.append(response_text, last_kept, fn_pos - last_kept);
                last_kept = (fn_end != std::string::npos) ? (fn_end + 11) : response_text.size();
                search_from = last_kept;
            } else {
                search_from = fn_pos + 9;
            }
        }
        if (!out_tool_calls.empty()) {
            clean_acc.append(response_text, last_kept, response_text.size() - last_kept);
            out_clean_content = scrub_dsml_and_tool_tags(clean_acc);
            return;
        }
    }

    // 2. Check DeepSeek DSML tokens: <｜tool call begin｜> ... <｜tool call end｜> (or ASCII pipes)
    std::string dsml_start = "<｜tool call begin｜>";
    std::string dsml_end = "<｜tool call end｜>";
    size_t dsml_pos = response_text.find(dsml_start);
    if (dsml_pos == std::string::npos) {
        dsml_start = "<|tool call begin|>";
        dsml_end = "<|tool call end|>";
        dsml_pos = response_text.find(dsml_start);
    }
    if (dsml_pos != std::string::npos) {
        size_t dsml_pos_end = response_text.find(dsml_end, dsml_pos);
        if (dsml_pos_end != std::string::npos) {
            std::string dsml_block = response_text.substr(dsml_pos + dsml_start.size(), dsml_pos_end - (dsml_pos + dsml_start.size()));
            std::string sep = "<｜tool sep｜>";
            size_t sep1 = dsml_block.find(sep);
            if (sep1 == std::string::npos) {
                sep = "<|tool sep|>";
                sep1 = dsml_block.find(sep);
            }
            if (sep1 != std::string::npos) {
                size_t sep2 = dsml_block.find(sep, sep1 + sep.size());
                if (sep2 != std::string::npos) {
                    std::string fn_name = dsml_block.substr(sep1 + sep.size(), sep2 - (sep1 + sep.size()));
                    std::string fn_args = dsml_block.substr(sep2 + sep.size());
                    ToolCall tc;
                    tc.id = "call_1_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
                    tc.type = "function";
                    tc.name = fn_name;
                    tc.arguments = fn_args;
                    out_tool_calls.push_back(tc);
                    out_clean_content = scrub_dsml_and_tool_tags(response_text.substr(0, dsml_pos));
                    return;
                }
            }
        }
    }

    // 3. Check DeepSeek DSML <[｜|]?DSML[｜|]?invoke name="...">
    if (parse_dsml_tool_calls(response_text, out_clean_content, out_tool_calls, call_idx)) {
        out_clean_content = scrub_dsml_and_tool_tags(out_clean_content);
        return;
    }

    // 4. Bare JSON fallback: ONLY when the response itself is a standalone JSON tool call (not prose/markdown with embedded code blocks)
    std::string trimmed_resp = response_text;
    size_t tf = trimmed_resp.find_first_not_of(" \t\n\r");
    if (tf != std::string::npos) trimmed_resp.erase(0, tf);
    if (trimmed_resp.rfind("```json", 0) == 0) {
        trimmed_resp.erase(0, 7);
        size_t tf2 = trimmed_resp.find_first_not_of(" \t\n\r");
        if (tf2 != std::string::npos) trimmed_resp.erase(0, tf2);
    }
    if (trimmed_resp.empty() || trimmed_resp[0] != '{') {
        out_clean_content = scrub_dsml_and_tool_tags(out_clean_content);
        return;
    }

    std::string text = response_text;
    std::string remaining;
    size_t scan_idx = 0;
    size_t text_len = text.size();

    while (scan_idx < text_len) {
        size_t open_brace = text.find('{', scan_idx);
        if (open_brace == std::string::npos) {
            remaining.append(text, scan_idx, text_len - scan_idx);
            break;
        }

        // Check if there is a matching closing brace
        int depth = 0;
        bool in_str = false;
        bool escape = false;
        size_t close_brace = std::string::npos;

        for (size_t i = open_brace; i < text_len; ++i) {
            char c = text[i];
            if (escape) {
                escape = false;
                continue;
            }
            if (c == '\\' && in_str) {
                escape = true;
                continue;
            }
            if (c == '"') {
                in_str = !in_str;
                continue;
            }
            if (!in_str) {
                if (c == '{') depth++;
                else if (c == '}') {
                    depth--;
                    if (depth == 0) {
                        close_brace = i;
                        break;
                    }
                }
            }
        }

        if (close_brace != std::string::npos) {
            std::string candidate = text.substr(open_brace, close_brace - open_brace + 1);
            ToolCall tc;
            if (try_parse_tool_json(candidate, tc, ++call_idx)) {
                out_tool_calls.push_back(tc);
                remaining.append(text, scan_idx, open_brace - scan_idx);
                scan_idx = close_brace + 1;
                // Skip trailing noise like extra closing braces or markdown fences
                while (scan_idx < text_len && (text[scan_idx] == '}' || text[scan_idx] == '`' || text[scan_idx] == ' ' || text[scan_idx] == '\n' || text[scan_idx] == '\r')) {
                    scan_idx++;
                }
                continue;
            }
        }

        // Not a valid tool json, advance by 1
        remaining.push_back(text[open_brace]);
        scan_idx = open_brace + 1;
    }

    if (!out_tool_calls.empty()) {
        // Clean leading and trailing whitespace
        size_t f = remaining.find_first_not_of(" \t\n\r");
        size_t l = remaining.find_last_not_of(" \t\n\r");
        if (f != std::string::npos && l != std::string::npos) {
            out_clean_content = remaining.substr(f, l - f + 1);
        } else {
            out_clean_content.clear();
        }
    }
    out_clean_content = scrub_dsml_and_tool_tags(out_clean_content);
}

// ════════════════════════════════════════════════════════════════════════════════
//  Hybrid External Cloud LLM Streaming Client (Google Gemini, Anthropic Claude, OpenAI)
// ════════════════════════════════════════════════════════════════════════════════

struct ExternalLLMStats {
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    double prefill_sec = 0.0;
    double prefill_tps = 0.0;
    double decode_sec = 0.0;
    double decode_tps = 0.0;
    std::string finish_reason = "stop";
    std::string full_content;
    std::string full_reasoning;
    std::vector<ToolCall> native_tool_calls;
    bool ok = false;
    std::string error_message;
};

inline bool resolve_external_provider_for_model(
    const std::string& requested_model,
    const std::string& requested_provider,
    const std::string& local_model_id,
    std::string& out_provider,
    std::string& out_model_id
) {
    load_config_from_disk();
    std::lock_guard<std::mutex> lock(g_config_mutex);

    std::string req_p = requested_provider;
    for (auto& c : req_p) c = (char)std::tolower((unsigned char)c);
    if (req_p == "local") {
        out_provider = "local";
        out_model_id = local_model_id;
        return false;
    }

    std::string req_m = requested_model;
    std::string lower_m = req_m;
    for (auto& c : lower_m) c = (char)std::tolower((unsigned char)c);

    // Explicit provider in request
    if (req_p == "google" || req_p == "gemini") {
        out_provider = "google";
        if (req_m.rfind("google/", 0) == 0) req_m = req_m.substr(7);
        out_model_id = (!req_m.empty() && req_m != local_model_id) ? req_m : (g_gemini_model.empty() ? "gemini-2.5-flash" : g_gemini_model);
        return true;
    }
    if (req_p == "claude" || req_p == "anthropic") {
        out_provider = "claude";
        if (req_m.rfind("anthropic/", 0) == 0) req_m = req_m.substr(10);
        if (req_m.rfind("claude/", 0) == 0) req_m = req_m.substr(7);
        out_model_id = (!req_m.empty() && req_m != local_model_id) ? req_m : (g_claude_model.empty() ? "claude-sonnet-4-20250514" : g_claude_model);
        return true;
    }
    if (req_p == "openai") {
        out_provider = "openai";
        if (req_m.rfind("openai/", 0) == 0) req_m = req_m.substr(7);
        out_model_id = (!req_m.empty() && req_m != local_model_id) ? req_m : (g_openai_model.empty() ? "gpt-4o" : g_openai_model);
        return true;
    }

    // Check model ID prefixes
    if (lower_m.rfind("google/", 0) == 0 || lower_m.rfind("gemini-", 0) == 0) {
        out_provider = "google";
        out_model_id = (lower_m.rfind("google/", 0) == 0) ? req_m.substr(7) : req_m;
        return true;
    }
    if (lower_m.rfind("anthropic/", 0) == 0 || lower_m.rfind("claude/", 0) == 0 || lower_m.rfind("claude-", 0) == 0) {
        out_provider = "claude";
        if (lower_m.rfind("anthropic/", 0) == 0) out_model_id = req_m.substr(10);
        else if (lower_m.rfind("claude/", 0) == 0) out_model_id = req_m.substr(7);
        else out_model_id = req_m;
        return true;
    }
    if (lower_m.rfind("openai/", 0) == 0 || lower_m.rfind("gpt-", 0) == 0 || lower_m.rfind("chatgpt-", 0) == 0 ||
        lower_m == "o1" || lower_m.rfind("o1-", 0) == 0 || lower_m == "o3" || lower_m.rfind("o3-", 0) == 0 ||
        lower_m == "o4" || lower_m.rfind("o4-", 0) == 0) {
        out_provider = "openai";
        out_model_id = (lower_m.rfind("openai/", 0) == 0) ? req_m.substr(7) : req_m;
        return true;
    }

    // Otherwise check persistent server-level active provider
    if (g_llm_provider == "google" || g_llm_provider == "gemini") {
        out_provider = "google";
        out_model_id = g_gemini_model.empty() ? "gemini-2.5-flash" : g_gemini_model;
        return true;
    }
    if (g_llm_provider == "claude" || g_llm_provider == "anthropic") {
        out_provider = "claude";
        out_model_id = g_claude_model.empty() ? "claude-sonnet-4-20250514" : g_claude_model;
        return true;
    }
    if (g_llm_provider == "openai") {
        out_provider = "openai";
        out_model_id = g_openai_model.empty() ? "gpt-4o" : g_openai_model;
        return true;
    }

    out_provider = "local";
    out_model_id = local_model_id;
    return false;
}

inline bool stream_https_post(
    const std::string& url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& body,
    std::function<bool(const std::string& line)> on_line,
    int* out_status_code = nullptr,
    std::string* out_error_body = nullptr,
    int timeout_ms = 120000
) {
    if (out_status_code) *out_status_code = 0;
    if (out_error_body) out_error_body->clear();

#if defined(_WIN32) || defined(_WIN64)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url.c_str(), -1, NULL, 0);
    if (wlen <= 0) return false;
    std::vector<wchar_t> wurl(wlen);
    MultiByteToWideChar(CP_UTF8, 0, url.c_str(), -1, wurl.data(), wlen);

    URL_COMPONENTS url_comp;
    ZeroMemory(&url_comp, sizeof(url_comp));
    url_comp.dwStructSize = sizeof(url_comp);
    url_comp.dwHostNameLength = (DWORD)-1;
    url_comp.dwUrlPathLength = (DWORD)-1;
    url_comp.dwExtraInfoLength = (DWORD)-1;

    if (!WinHttpCrackUrl(wurl.data(), (DWORD)(wurl.size() - 1), 0, &url_comp)) {
        if (out_error_body) *out_error_body = "Invalid URL: " + url;
        return false;
    }

    std::wstring w_host(url_comp.lpszHostName, url_comp.dwHostNameLength);
    std::wstring w_path(url_comp.lpszUrlPath, url_comp.dwUrlPathLength);
    if (url_comp.dwExtraInfoLength > 0) {
        w_path += std::wstring(url_comp.lpszExtraInfo, url_comp.dwExtraInfoLength);
    }
    if (w_path.empty()) w_path = L"/";

    bool is_https = (url_comp.nScheme == INTERNET_SCHEME_HTTPS);
    INTERNET_PORT port = url_comp.nPort;

    HINTERNET h_session = WinHttpOpen(L"Moecher-Hybrid/1.0",
                                      WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                      WINHTTP_NO_PROXY_NAME,
                                      WINHTTP_NO_PROXY_BYPASS, 0);
    if (!h_session) {
        if (out_error_body) *out_error_body = "WinHttpOpen failed";
        return false;
    }

    WinHttpSetTimeouts(h_session, 15000, 15000, 30000, timeout_ms);

    HINTERNET h_connect = WinHttpConnect(h_session, w_host.c_str(), port, 0);
    if (!h_connect) {
        WinHttpCloseHandle(h_session);
        if (out_error_body) *out_error_body = "Failed to connect to host";
        return false;
    }

    DWORD open_flags = is_https ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET h_request = WinHttpOpenRequest(h_connect, L"POST", w_path.c_str(),
                                             NULL, WINHTTP_NO_REFERER,
                                             WINHTTP_DEFAULT_ACCEPT_TYPES, open_flags);
    if (!h_request) {
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);
        if (out_error_body) *out_error_body = "WinHttpOpenRequest failed";
        return false;
    }

    for (const auto& kv : headers) {
        std::string h_str = kv.first + ": " + kv.second + "\r\n";
        int hwlen = MultiByteToWideChar(CP_UTF8, 0, h_str.c_str(), -1, NULL, 0);
        if (hwlen > 0) {
            std::vector<wchar_t> whdr(hwlen);
            MultiByteToWideChar(CP_UTF8, 0, h_str.c_str(), -1, whdr.data(), hwlen);
            WinHttpAddRequestHeaders(h_request, whdr.data(), (DWORD)-1L, WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
        }
    }

    BOOL b_results = WinHttpSendRequest(h_request,
                                        WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                        (LPVOID)body.data(), (DWORD)body.size(),
                                        (DWORD)body.size(), 0);
    if (b_results) {
        b_results = WinHttpReceiveResponse(h_request, NULL);
    }

    if (!b_results) {
        DWORD err = GetLastError();
        if (out_error_body) *out_error_body = "HTTPS request failed (WinHTTP error " + std::to_string(err) + ")";
        WinHttpCloseHandle(h_request);
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);
        return false;
    }

    DWORD status_code = 0;
    DWORD status_size = sizeof(status_code);
    WinHttpQueryHeaders(h_request,
                        WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX,
                        &status_code, &status_size, WINHTTP_NO_HEADER_INDEX);
    if (out_status_code) *out_status_code = (int)status_code;

    std::string line_buf;
    char read_buf[8192];
    DWORD bytes_read = 0;
    bool aborted = false;

    while (WinHttpReadData(h_request, read_buf, sizeof(read_buf), &bytes_read) && bytes_read > 0) {
        if (status_code < 200 || status_code >= 300) {
            if (out_error_body) out_error_body->append(read_buf, bytes_read);
        } else {
            line_buf.append(read_buf, bytes_read);
            size_t nl_pos = 0;
            while ((nl_pos = line_buf.find('\n')) != std::string::npos) {
                std::string line = line_buf.substr(0, nl_pos);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                line_buf.erase(0, nl_pos + 1);
                if (on_line && !on_line(line)) {
                    aborted = true;
                    break;
                }
            }
            if (aborted) break;
        }
    }

    if (!aborted && status_code >= 200 && status_code < 300 && !line_buf.empty()) {
        if (!line_buf.empty() && line_buf.back() == '\r') line_buf.pop_back();
        if (on_line) on_line(line_buf);
    }

    WinHttpCloseHandle(h_request);
    WinHttpCloseHandle(h_connect);
    WinHttpCloseHandle(h_session);
    return (status_code >= 200 && status_code < 300);
#else
    // POSIX fallback via curl streaming
    std::string cmd = "curl -s -S -N -w \"\\n__HTTP_STATUS__:%{http_code}\" -X POST ";
    for (const auto& kv : headers) {
        std::string h = kv.first + ": " + kv.second;
        std::string esc = "'";
        for (char c : h) {
            if (c == '\'') esc += "'\\''";
            else esc += c;
        }
        esc += "'";
        cmd += "-H " + esc + " ";
    }
    // Write body to temp file to avoid shell arg limits
    std::string tmp_body = "/tmp/moecher_req_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
    {
        std::ofstream tf(tmp_body, std::ios::binary);
        tf << body;
    }
    std::string esc_url = "'";
    for (char c : url) {
        if (c == '\'') esc_url += "'\\''";
        else esc_url += c;
    }
    esc_url += "'";
    cmd += "--data-binary @" + tmp_body + " " + esc_url + " 2>&1";

    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::remove(tmp_body.c_str());
        return false;
    }
    char buf[4096];
    std::string line_buf;
    int status_code = 200;
    std::string all_captured;
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        std::string s(buf);
        if (s.rfind("__HTTP_STATUS__:", 0) == 0) {
            status_code = std::atoi(s.substr(16).c_str());
            continue;
        }
        all_captured += s;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (on_line && !on_line(s)) break;
    }
    pclose(pipe);
    std::remove(tmp_body.c_str());
    if (out_status_code) *out_status_code = status_code;
    if (status_code < 200 || status_code >= 300) {
        if (out_error_body) *out_error_body = all_captured;
        return false;
    }
    return true;
#endif
}

inline void extract_msg_text_and_images(
    const json& msg,
    std::string& out_text,
    std::vector<std::pair<std::string, std::string>>& out_images
) {
    out_text.clear();
    out_images.clear();

    if (msg.contains("content")) {
        if (msg["content"].is_string()) {
            out_text = msg["content"].get<std::string>();
        } else if (msg["content"].is_array()) {
            for (const auto& part : msg["content"]) {
                if (!part.is_object()) continue;
                std::string ptype = part.value("type", "");
                if (ptype == "text" && part.contains("text") && part["text"].is_string()) {
                    if (!out_text.empty()) out_text += "\n";
                    out_text += part["text"].get<std::string>();
                } else if (ptype == "image_url" && part.contains("image_url")) {
                    std::string data_url;
                    if (part["image_url"].is_object()) data_url = part["image_url"].value("url", "");
                    else if (part["image_url"].is_string()) data_url = part["image_url"].get<std::string>();
                    if (data_url.rfind("data:", 0) == 0) {
                        size_t semi = data_url.find(";base64,");
                        if (semi != std::string::npos) {
                            std::string mime = data_url.substr(5, semi - 5);
                            std::string b64 = data_url.substr(semi + 8);
                            if (mime.empty()) mime = "image/jpeg";
                            out_images.push_back({mime, b64});
                        }
                    }
                }
            }
        }
    }

    // Serialize assistant tool_calls into canonical <tool_call> tags so multi-turn history
    // works uniformly across Gemini, Claude, OpenAI, and Local models without signature errors.
    if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
        for (const auto& tc : msg["tool_calls"]) {
            std::string fn_name;
            std::string fn_args = "{}";
            if (tc.contains("function") && tc["function"].is_object()) {
                fn_name = tc["function"].value("name", "");
                if (tc["function"].contains("arguments")) {
                    if (tc["function"]["arguments"].is_string()) {
                        fn_args = tc["function"]["arguments"].get<std::string>();
                    } else {
                        fn_args = tc["function"]["arguments"].dump();
                    }
                }
            } else {
                fn_name = tc.value("name", "");
                if (tc.contains("arguments")) {
                    if (tc["arguments"].is_string()) fn_args = tc["arguments"].get<std::string>();
                    else fn_args = tc["arguments"].dump();
                }
            }
            if (!fn_name.empty()) {
                json parsed_args = json::object();
                try { parsed_args = json::parse(fn_args); } catch (...) {}
                json call_obj = {
                    {"name", fn_name},
                    {"arguments", parsed_args}
                };
                if (!out_text.empty() && out_text.back() != '\n') out_text += "\n";
                out_text += "<tool_call>\n" + call_obj.dump() + "\n</tool_call>";
            }
        }
    }
}

inline std::mutex g_gemini_cli_mutex;
#if defined(_WIN32) || defined(_WIN64)
inline HANDLE g_gemini_login_process = NULL;
#endif

inline void ensure_gemini_cli_sandbox_files() {
    namespace fs = std::filesystem;
    try {
        fs::create_directories(".moecher_runtime/home/.gemini");
        fs::create_directories(".moecher_runtime/workdir");

        std::string settings_path = ".moecher_runtime/home/.gemini/settings.json";
        json sj = {
            {"security", {{"auth", {{"selectedType", "oauth-personal"}}}}},
            {"tools", {{"core", json::array()}}}
        };
        if (fs::exists(settings_path)) {
            try {
                std::ifstream rf(settings_path);
                if (rf.is_open()) {
                    json existing = json::parse(rf);
                    if (existing.is_object()) {
                        existing["security"]["auth"]["selectedType"] = "oauth-personal";
                        existing["tools"]["core"] = json::array();
                        sj = existing;
                    }
                }
            } catch (...) {}
        }
        {
            std::ofstream wf(settings_path);
            if (wf.is_open()) wf << sj.dump(2);
        }

        std::string helper_path = ".moecher_runtime/login_helper.mjs";
        if (!fs::exists(helper_path)) {
            std::ofstream hf(helper_path);
            if (hf.is_open()) {
                hf << "import fs from 'node:fs';\n"
                   << "import path from 'node:path';\n"
                   << "import { EventEmitter } from 'node:events';\n"
                   << "import { fileURLToPath, pathToFileURL } from 'node:url';\n\n"
                   << "const __dirname = path.dirname(fileURLToPath(import.meta.url));\n"
                   << "const homeDir = process.env.GEMINI_CLI_HOME || path.join(__dirname, 'home');\n"
                   << "const geminiDir = path.join(homeDir, '.gemini');\n"
                   << "fs.mkdirSync(geminiDir, { recursive: true });\n"
                   << "const pendingUrlFile = path.join(geminiDir, 'pending_auth_url.txt');\n\n"
                   << "process.env.GEMINI_CLI_NO_RELAUNCH = 'true';\n"
                   << "process.stdin.isTTY = true;\n"
                   << "process.stdin.setRawMode = () => process.stdin;\n\n"
                   << "function captureAuthUrl(str) {\n"
                   << "  if (!str || typeof str !== 'string') return;\n"
                   << "  const m = str.match(/https:\\/\\/accounts\\.google\\.com\\/o\\/oauth2\\/[^\\s\"'\\^]+/);\n"
                   << "  if (m) {\n"
                   << "    const cleanUrl = m[0].replace(/\\^&/g, '&');\n"
                   << "    try { fs.writeFileSync(pendingUrlFile, cleanUrl, 'utf8'); } catch {}\n"
                   << "  }\n"
                   << "}\n\n"
                   << "const origEmit = EventEmitter.prototype.emit;\n"
                   << "EventEmitter.prototype.emit = function(event, ...args) {\n"
                   << "  if (args && args[0] && typeof args[0] === 'object' && args[0].message) {\n"
                   << "    captureAuthUrl(String(args[0].message));\n"
                   << "  }\n"
                   << "  return origEmit.apply(this, [event, ...args]);\n"
                   << "};\n\n"
                   << "const origStdoutWrite = process.stdout.write.bind(process.stdout);\n"
                   << "process.stdout.write = (chunk, encoding, cb) => {\n"
                   << "  const s = typeof chunk === 'string' ? chunk : chunk.toString();\n"
                   << "  captureAuthUrl(s);\n"
                   << "  if (s.includes('Do you want to continue?')) {\n"
                   << "    setTimeout(() => { process.stdin.emit('data', Buffer.from('y\\r\\n')); }, 50);\n"
                   << "  }\n"
                   << "  return origStdoutWrite(chunk, encoding, cb);\n"
                   << "};\n\n"
                   << "const origStderrWrite = process.stderr.write.bind(process.stderr);\n"
                   << "process.stderr.write = (chunk, encoding, cb) => {\n"
                   << "  const s = typeof chunk === 'string' ? chunk : chunk.toString();\n"
                   << "  captureAuthUrl(s);\n"
                   << "  return origStderrWrite(chunk, encoding, cb);\n"
                   << "};\n\n"
                   << "const bundleDir = path.join(__dirname, 'gemini-cli', 'node_modules', '@google', 'gemini-cli', 'bundle');\n"
                   << "await import(pathToFileURL(path.join(bundleDir, 'gemini.js')).href);\n";
            }
        }
    } catch (...) {}
}

inline bool bootstrap_gemini_cli_runtime(std::string* out_error = nullptr) {
    if (is_gemini_cli_runtime_installed()) {
        ensure_gemini_cli_sandbox_files();
        return true;
    }
    std::lock_guard<std::mutex> lock(g_gemini_cli_mutex);
    if (is_gemini_cli_runtime_installed()) {
        ensure_gemini_cli_sandbox_files();
        return true;
    }

    namespace fs = std::filesystem;
    try {
        fs::create_directories(".moecher_runtime/agy");
        fs::create_directories(".moecher_runtime/home/.gemini");
        fs::create_directories(".moecher_runtime/workdir");
    } catch (...) {}

#if defined(_WIN32) || defined(_WIN64)
    if (!fs::exists(".moecher_runtime/agy/agy.exe")) {
        std::string ps_agy =
            "powershell -NoProfile -ExecutionPolicy Bypass -Command \""
            "$ErrorActionPreference = 'Stop'; "
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; "
            "$m = Invoke-RestMethod -Uri 'https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/windows_amd64.json'; "
            "Invoke-WebRequest -Uri $m.url -OutFile '.moecher_runtime\\agy\\agy.exe'\"";
        execute_system_command(ps_agy, 180000);
    }
#endif

    ensure_gemini_cli_sandbox_files();
    bool ok = is_gemini_cli_runtime_installed();
    if (!ok && out_error) {
        *out_error = "Failed to download standalone agy.exe into .moecher_runtime/agy/";
    }
    return ok;
}

inline bool start_gemini_cli_oauth_login(std::string* out_auth_url = nullptr, std::string* out_error = nullptr) {
    if (out_auth_url) out_auth_url->clear();
    if (out_error) out_error->clear();

    if (!bootstrap_gemini_cli_runtime(out_error)) {
        return false;
    }

    namespace fs = std::filesystem;
    std::string pending_file = ".moecher_runtime/home/.gemini/pending_auth_url.txt";
    try {
        if (fs::exists(pending_file)) fs::remove(pending_file);
    } catch (...) {}

#if defined(_WIN32) || defined(_WIN64)
    {
        std::lock_guard<std::mutex> lock(g_gemini_cli_mutex);
        if (g_gemini_login_process != NULL) {
            TerminateProcess(g_gemini_login_process, 1);
            CloseHandle(g_gemini_login_process);
            g_gemini_login_process = NULL;
        }

        std::string abs_home = fs::absolute(".moecher_runtime/home").string();
        std::string abs_node = fs::absolute(".moecher_runtime/node/node.exe").string();
        std::string abs_helper = fs::absolute(".moecher_runtime/login_helper.mjs").string();
        std::string abs_workdir = fs::absolute(".moecher_runtime/workdir").string();

        _putenv_s("GEMINI_CLI_HOME", abs_home.c_str());
        _putenv_s("GEMINI_CLI_NO_RELAUNCH", "true");

        std::string cmd_str = "\"" + abs_node + "\" \"" + abs_helper + "\" -p \"Reply READY\" -o stream-json";
        int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd_str.c_str(), -1, NULL, 0);
        std::vector<wchar_t> wcmd(wlen);
        MultiByteToWideChar(CP_UTF8, 0, cmd_str.c_str(), -1, wcmd.data(), wlen);

        int wd_len = MultiByteToWideChar(CP_UTF8, 0, abs_workdir.c_str(), -1, NULL, 0);
        std::vector<wchar_t> wdir(wd_len);
        MultiByteToWideChar(CP_UTF8, 0, abs_workdir.c_str(), -1, wdir.data(), wd_len);

        STARTUPINFOW si;
        ZeroMemory(&si, sizeof(si));
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi;
        ZeroMemory(&pi, sizeof(pi));

        if (!CreateProcessW(NULL, wcmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, wdir.data(), &si, &pi)) {
            if (out_error) *out_error = "Failed to spawn sandboxed node.exe for OAuth login";
            return false;
        }
        CloseHandle(pi.hThread);
        g_gemini_login_process = pi.hProcess;
    }

    // Poll up to 8 seconds for pending_auth_url.txt or existing authentication
    for (int i = 0; i < 50; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        if (fs::exists(pending_file)) {
            try {
                std::ifstream pf(pending_file);
                std::string url_line;
                if (pf.is_open() && std::getline(pf, url_line)) {
                    while (!url_line.empty() && (url_line.back() == '\r' || url_line.back() == '\n' || url_line.back() == ' ')) {
                        url_line.pop_back();
                    }
                    if (!url_line.empty()) {
                        if (out_auth_url) *out_auth_url = url_line;
                        return true;
                    }
                }
            } catch (...) {}
        }
        if (is_gemini_cli_oauth_authenticated()) {
            return true;
        }
    }
    if (out_error) *out_error = "Timed out waiting for OAuth URL from @google/gemini-cli";
    return false;
#else
    if (out_error) *out_error = "Sandboxed gemini-cli OAuth helper currently implemented for Windows";
    return false;
#endif
}

inline void logout_gemini_cli_oauth() {
    namespace fs = std::filesystem;
#if defined(_WIN32) || defined(_WIN64)
    {
        std::lock_guard<std::mutex> lock(g_gemini_cli_mutex);
        if (g_gemini_login_process != NULL) {
            TerminateProcess(g_gemini_login_process, 1);
            CloseHandle(g_gemini_login_process);
            g_gemini_login_process = NULL;
        }
    }
#endif
    try {
        if (fs::exists(".moecher_runtime/home/.gemini/oauth_creds.json")) {
            fs::remove(".moecher_runtime/home/.gemini/oauth_creds.json");
        }
        if (fs::exists(".moecher_runtime/home/.gemini/google_accounts.json")) {
            fs::remove(".moecher_runtime/home/.gemini/google_accounts.json");
        }
        if (fs::exists(".moecher_runtime/home/.gemini/pending_auth_url.txt")) {
            fs::remove(".moecher_runtime/home/.gemini/pending_auth_url.txt");
        }
    } catch (...) {}
}

inline json get_gemini_cli_status_json() {
    load_config_from_disk();
    std::string email;
    bool installed = is_gemini_cli_runtime_installed();
    bool authed = is_gemini_cli_oauth_authenticated(&email);
    std::string pending_url;
    namespace fs = std::filesystem;
    if (!authed && fs::exists(".moecher_runtime/home/.gemini/pending_auth_url.txt")) {
        try {
            std::ifstream pf(".moecher_runtime/home/.gemini/pending_auth_url.txt");
            if (pf.is_open()) {
                std::getline(pf, pending_url);
                while (!pending_url.empty() && (pending_url.back() == '\r' || pending_url.back() == '\n' || pending_url.back() == ' ')) {
                    pending_url.pop_back();
                }
            }
        } catch (...) {}
    }
    std::string auth_mode;
    {
        std::lock_guard<std::mutex> lock(g_config_mutex);
        auth_mode = g_google_auth_mode.empty() ? "api_key" : g_google_auth_mode;
    }
    return json{
        {"status", "ok"},
        {"installed", installed},
        {"authenticated", authed},
        {"email", email},
        {"google_auth_mode", auth_mode},
        {"pending_auth_url", pending_url}
    };
}

inline std::string parse_api_error_message(const std::string& raw_err, int status_code) {
    if (raw_err.empty()) {
        return "HTTP " + std::to_string(status_code);
    }
    try {
        json j = json::parse(raw_err);
        if (j.is_array() && !j.empty() && j[0].is_object() && j[0].contains("error")) {
            j = j[0];
        }
        if (j.contains("error")) {
            if (j["error"].is_object() && j["error"].contains("message") && j["error"]["message"].is_string()) {
                return j["error"]["message"].get<std::string>();
            }
            if (j["error"].is_string()) {
                return j["error"].get<std::string>();
            }
        }
        if (j.contains("message") && j["message"].is_string()) {
            return j["message"].get<std::string>();
        }
    } catch (...) {}
    return (raw_err.size() > 400) ? (raw_err.substr(0, 400) + "...") : raw_err;
}

inline ExternalLLMStats stream_external_llm_chat(
    const std::string& provider,
    const std::string& model_id,
    const json& messages,
    const std::string& tools_system_suffix,
    int max_tokens,
    float temperature,
    bool enable_thinking,
    int thinking_budget,
    std::function<bool(const std::string& text, bool is_reasoning)> on_delta
) {
    load_config_from_disk();
    ExternalLLMStats stats;

    std::string gemini_key, google_auth_mode, claude_key, openai_key, openai_url;
    {
        std::lock_guard<std::mutex> lock(g_config_mutex);
        gemini_key = g_gemini_api_key;
        google_auth_mode = g_google_auth_mode.empty() ? "api_key" : g_google_auth_mode;
        claude_key = g_claude_api_key;
        openai_key = g_openai_api_key;
        openai_url = g_openai_base_url.empty() ? "https://api.openai.com/v1/chat/completions" : g_openai_base_url;
    }

    auto t_start = std::chrono::steady_clock::now();
    auto t_first_token = t_start;
    bool got_first_token = false;

    auto record_first_token = [&]() {
        if (!got_first_token) {
            got_first_token = true;
            t_first_token = std::chrono::steady_clock::now();
        }
    };

    // Extract system prompt & normalize conversation turns
    std::string sys_prompt = "";
    struct NormalizedTurn {
        std::string role; // "user" or "assistant"
        std::string text;
        std::vector<std::pair<std::string, std::string>> images;
    };
    std::vector<NormalizedTurn> turns;

    if (messages.is_array()) {
        for (const auto& msg : messages) {
            std::string role = msg.value("role", "user");
            std::string txt;
            std::vector<std::pair<std::string, std::string>> imgs;
            extract_msg_text_and_images(msg, txt, imgs);

            if (role == "system") {
                if (!sys_prompt.empty() && !txt.empty()) sys_prompt += "\n\n";
                sys_prompt += txt;
                continue;
            }
            if (role == "tool") {
                txt = "<tool_response>\n" + txt + "\n</tool_response>";
                role = "user";
            } else if (role != "assistant") {
                role = "user";
            }

            if (txt.empty() && imgs.empty()) continue;

            if (!turns.empty() && turns.back().role == role) {
                if (!turns.back().text.empty() && !txt.empty()) turns.back().text += "\n\n";
                turns.back().text += txt;
                for (const auto& im : imgs) turns.back().images.push_back(im);
            } else {
                turns.push_back({role, txt, imgs});
            }
        }
    }

    // Ensure system prompt includes canonical <tools> / <tool_call> instructions when tools are active
    if (!tools_system_suffix.empty()) {
        // Strip any existing local model tool section (e.g. DeepSeek ## Tools or # Tools) before appending canonical XML tools prompt
        size_t tpos = sys_prompt.find("\n\n# Tools");
        if (tpos == std::string::npos) tpos = sys_prompt.find("# Tools");
        if (tpos == std::string::npos) tpos = sys_prompt.find("\n\n## Tools");
        if (tpos == std::string::npos) tpos = sys_prompt.find("## Tools");
        if (tpos == std::string::npos) tpos = sys_prompt.find("<tools>");
        if (tpos != std::string::npos) {
            sys_prompt = sys_prompt.substr(0, tpos);
        }
        sys_prompt += tools_system_suffix;
    }

    if (turns.empty()) {
        turns.push_back({"user", "Hello", {}});
    }

    // ── 1. GOOGLE GEMINI API / SANDBOXED GEMINI-CLI OAUTH ───────────────────────
    if (provider == "google" || provider == "gemini") {
        std::string clean_model = model_id;
        if (clean_model.rfind("models/", 0) == 0) clean_model = clean_model.substr(7);
        if (clean_model.empty()) clean_model = "gemini-3.8-flash";

        if (google_auth_mode == "gemini_cli") {
            if (!is_gemini_cli_runtime_installed() || !is_gemini_cli_oauth_authenticated()) {
                stats.error_message = "⚠️ **Google Ultra OAuth Sign-In Required**\n\nPlease click **⚡ Sign in with Google Ultra** in **Settings → Hybrid Cloud APIs** (or switch back to **🔑 AI Studio API Key** mode).";
                if (on_delta) on_delta(stats.error_message, false);
                stats.full_content = stats.error_message;
                return stats;
            }

            ensure_gemini_cli_sandbox_files();

            // Map model identifiers to Antigravity CLI (agy.exe) Google AI Ultra model IDs
            std::string cli_model = clean_model;
            if (clean_model == "gemini-3.8-flash" || clean_model == "gemini-3.5-flash" ||
                clean_model == "gemini-2.5-flash" || clean_model == "gemini-3-flash-preview") {
                cli_model = enable_thinking ? "gemini-3.8-flash-high" : "gemini-3.8-flash-low";
            } else if (clean_model == "gemini-3.8-flash-lite" || clean_model == "gemini-3.5-flash-lite" || clean_model == "gemini-3.1-flash-lite") {
                cli_model = "gemini-3.8-flash-low";
            } else if (clean_model == "gemini-4-argon" || clean_model == "gemini-2.5-pro" ||
                       clean_model == "gemini-3-pro-preview" || clean_model == "gemini-3.8-pro-preview") {
                cli_model = enable_thinking ? "gemini-4-argon-high" : "gemini-4-argon-medium";
            }

            std::string full_stdin =
                "[IMPORTANT RUNTIME RULE: Do NOT invoke any internal CLI tools (such as view_file, list_dir, run_command, search_web, etc.). "
                "Respond directly in plain text/Markdown, or emit <tool_call> XML tags ONLY if explicitly instructed in [System Instructions] below.]\n\n";
            if (!sys_prompt.empty()) {
                full_stdin += "[System Instructions]\n" + sys_prompt + "\n[/System Instructions]\n\n";
            }
            if (turns.size() > 1) {
                full_stdin += "[Conversation History]\n";
                for (size_t i = 0; i + 1 < turns.size(); ++i) {
                    std::string r_label = (turns[i].role == "assistant") ? "Assistant" : "User";
                    full_stdin += "[" + r_label + "]:\n" + turns[i].text + "\n\n";
                }
                full_stdin += "[/Conversation History]\n\n";
            }
            if (!turns.empty()) {
                full_stdin += "[User]:\n" + turns.back().text + "\n";
            }

#if defined(_WIN32) || defined(_WIN64)
            namespace fs = std::filesystem;
            std::string abs_agy = fs::absolute(".moecher_runtime/agy/agy.exe").string();
            std::string abs_workdir = fs::absolute(".moecher_runtime/workdir").string();

            SECURITY_ATTRIBUTES sa;
            ZeroMemory(&sa, sizeof(sa));
            sa.nLength = sizeof(SECURITY_ATTRIBUTES);
            sa.bInheritHandle = TRUE;
            sa.lpSecurityDescriptor = NULL;

            HANDLE hStdinRd = NULL, hStdinWr = NULL;
            HANDLE hStdoutRd = NULL, hStdoutWr = NULL;

            if (!CreatePipe(&hStdinRd, &hStdinWr, &sa, 0) || !SetHandleInformation(hStdinWr, HANDLE_FLAG_INHERIT, 0)) {
                stats.error_message = "⚠️ **Google Ultra Bridge Error:** Failed to create stdin pipe.";
                if (on_delta) on_delta(stats.error_message, false);
                stats.full_content = stats.error_message;
                return stats;
            }
            if (!CreatePipe(&hStdoutRd, &hStdoutWr, &sa, 0) || !SetHandleInformation(hStdoutRd, HANDLE_FLAG_INHERIT, 0)) {
                CloseHandle(hStdinRd);
                CloseHandle(hStdinWr);
                stats.error_message = "⚠️ **Google Ultra Bridge Error:** Failed to create stdout pipe.";
                if (on_delta) on_delta(stats.error_message, false);
                stats.full_content = stats.error_message;
                return stats;
            }

            std::string cmd_str = "\"" + abs_agy + "\" --model " + cli_model + " --input-format stream-json --output-format stream-json --disable-slash-commands --print=\"\"";
            int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd_str.c_str(), -1, NULL, 0);
            std::vector<wchar_t> wcmd(wlen);
            MultiByteToWideChar(CP_UTF8, 0, cmd_str.c_str(), -1, wcmd.data(), wlen);

            int wd_len = MultiByteToWideChar(CP_UTF8, 0, abs_workdir.c_str(), -1, NULL, 0);
            std::vector<wchar_t> wdir(wd_len);
            MultiByteToWideChar(CP_UTF8, 0, abs_workdir.c_str(), -1, wdir.data(), wd_len);

            STARTUPINFOW si;
            ZeroMemory(&si, sizeof(si));
            si.cb = sizeof(si);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdInput = hStdinRd;
            si.hStdOutput = hStdoutWr;
            si.hStdError = hStdoutWr;

            PROCESS_INFORMATION pi;
            ZeroMemory(&pi, sizeof(pi));

            BOOL spawned = CreateProcessW(NULL, wcmd.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, wdir.data(), &si, &pi);
            CloseHandle(hStdinRd);
            CloseHandle(hStdoutWr);

            if (!spawned) {
                CloseHandle(hStdinWr);
                CloseHandle(hStdoutRd);
                stats.error_message = "⚠️ **Google Ultra Bridge Error:** Failed to launch sandboxed agy.exe.";
                if (on_delta) on_delta(stats.error_message, false);
                stats.full_content = stats.error_message;
                return stats;
            }

            json stdin_event = {
                {"event", "user"},
                {"message", {{"content", full_stdin}}}
            };
            std::string stdin_payload = stdin_event.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";

            std::thread writer_thread([hStdinWr, stdin_payload]() {
                size_t total_written = 0;
                while (total_written < stdin_payload.size()) {
                    DWORD chunk = (DWORD)std::min<size_t>(65536, stdin_payload.size() - total_written);
                    DWORD written = 0;
                    if (!WriteFile(hStdinWr, stdin_payload.data() + total_written, chunk, &written, NULL) || written == 0) {
                        break;
                    }
                    total_written += written;
                }
                CloseHandle(hStdinWr);
            });

            std::string line_buf;
            std::string cli_err_msg;
            std::string diag_lines;
            char read_buf[4096];
            DWORD bytes_read = 0;
            bool aborted = false;

            auto process_cli_line = [&](std::string line) -> bool {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line.empty()) return true;
                if (line.front() == '{') {
                    try {
                        json j = json::parse(line);
                        std::string ev_type = j.value("event", j.value("type", ""));
                        if (ev_type == "step_update" && j.contains("step_update") && j["step_update"].is_object()) {
                            const auto& su = j["step_update"];
                            if (su.value("step_type", "") == "agent_response") {
                                if (su.contains("thinking_delta") && su["thinking_delta"].is_string()) {
                                    std::string th = su["thinking_delta"].get<std::string>();
                                    if (!th.empty()) {
                                        record_first_token();
                                        stats.full_reasoning += th;
                                        if (on_delta && !on_delta(th, true)) return false;
                                    }
                                }
                                if (su.contains("text_delta") && su["text_delta"].is_string()) {
                                    std::string txt = su["text_delta"].get<std::string>();
                                    if (!txt.empty()) {
                                        record_first_token();
                                        stats.full_content += txt;
                                        if (on_delta && !on_delta(txt, false)) return false;
                                    }
                                }
                                if (su.contains("usage") && su["usage"].is_object()) {
                                    const auto& u = su["usage"];
                                    stats.prompt_tokens = u.value("input_tokens", stats.prompt_tokens);
                                    stats.completion_tokens = u.value("output_tokens", stats.completion_tokens) + u.value("thinking_tokens", (size_t)0);
                                }
                            }
                        } else if (ev_type == "result" && j.contains("result") && j["result"].is_object()) {
                            const auto& res_obj = j["result"];
                            if (res_obj.contains("usage") && res_obj["usage"].is_object()) {
                                const auto& u = res_obj["usage"];
                                stats.prompt_tokens = u.value("input_tokens", stats.prompt_tokens);
                                stats.completion_tokens = u.value("output_tokens", stats.completion_tokens) + u.value("thinking_tokens", (size_t)0);
                            }
                            if (res_obj.value("status", "") == "ERROR") {
                                cli_err_msg = res_obj.value("error", "Antigravity CLI error");
                            } else if (stats.full_content.empty() && res_obj.contains("response") && res_obj["response"].is_string()) {
                                std::string resp_txt = res_obj["response"].get<std::string>();
                                if (!resp_txt.empty()) {
                                    record_first_token();
                                    stats.full_content = resp_txt;
                                    if (on_delta && !on_delta(resp_txt, false)) return false;
                                }
                            }
                        }
                        return true;
                    } catch (...) {}
                }
                if (diag_lines.size() < 1200) {
                    if (!diag_lines.empty()) diag_lines += "\n";
                    diag_lines += line;
                }
                return true;
            };

            while (ReadFile(hStdoutRd, read_buf, sizeof(read_buf), &bytes_read, NULL) && bytes_read > 0) {
                line_buf.append(read_buf, bytes_read);
                size_t nl_pos = 0;
                while ((nl_pos = line_buf.find('\n')) != std::string::npos) {
                    std::string line = line_buf.substr(0, nl_pos);
                    line_buf.erase(0, nl_pos + 1);
                    if (!process_cli_line(line)) {
                        aborted = true;
                        TerminateProcess(pi.hProcess, 1);
                        break;
                    }
                }
                if (aborted) break;
            }
            if (!aborted && !line_buf.empty()) {
                process_cli_line(line_buf);
            }

            if (writer_thread.joinable()) writer_thread.join();
            WaitForSingleObject(pi.hProcess, 3000);
            CloseHandle(hStdoutRd);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);

            if (stats.full_content.empty() && (!cli_err_msg.empty() || !diag_lines.empty())) {
                std::string msg = "⚠️ **Google Ultra (gemini-cli) Error:** " + (!cli_err_msg.empty() ? cli_err_msg : diag_lines);
                if (on_delta) on_delta(msg, false);
                stats.full_content = msg;
                stats.error_message = msg;
                return stats;
            }
#endif
        } else {
            if (gemini_key.empty()) {
                stats.error_message = "⚠️ **Google Gemini API Key Required**\n\nPlease enter your Google AI Studio API Key in **Settings → Hybrid Cloud APIs** (or switch to **🌐 Google Ultra OAuth** mode).";
                if (on_delta) on_delta(stats.error_message, false);
                stats.full_content = stats.error_message;
                return stats;
            }

            std::string url = "https://generativelanguage.googleapis.com/v1beta/models/" + clean_model + ":streamGenerateContent?alt=sse&key=" + gemini_key;

        auto build_gemini_payload = [&](bool with_thinking_cfg) -> json {
            json payload = json::object();
            if (!sys_prompt.empty()) {
                payload["systemInstruction"] = {
                    {"parts", json::array({{{"text", sys_prompt}}})}
                };
            }
            json contents = json::array();
            for (const auto& t : turns) {
                json parts = json::array();
                for (const auto& im : t.images) {
                    parts.push_back({
                        {"inlineData", {
                            {"mimeType", im.first},
                            {"data", im.second}
                        }}
                    });
                }
                if (!t.text.empty() || parts.empty()) {
                    parts.push_back({{"text", t.text.empty() ? " " : t.text}});
                }
                contents.push_back({
                    {"role", (t.role == "assistant") ? "model" : "user"},
                    {"parts", parts}
                });
            }
            payload["contents"] = contents;

            int eff_max = std::clamp(max_tokens, 256, 65536);
            json gen_cfg = {
                {"temperature", temperature},
                {"maxOutputTokens", eff_max}
            };
            if (with_thinking_cfg) {
                std::string lm = clean_model;
                for (auto& c : lm) c = (char)std::tolower((unsigned char)c);
                bool supports_thinking = (lm.find("2.5") != std::string::npos || lm.find("3.") != std::string::npos ||
                                          lm.find("3-") != std::string::npos || lm.find("4.") != std::string::npos ||
                                          lm.find("4-") != std::string::npos || lm.find("thinking") != std::string::npos);
                if (supports_thinking) {
                    if (enable_thinking) {
                        json t_cfg = {{"includeThoughts", true}};
                        if (thinking_budget >= 128 && thinking_budget <= 24576) {
                            t_cfg["thinkingBudget"] = thinking_budget;
                        }
                        gen_cfg["thinkingConfig"] = t_cfg;
                    } else if (lm.find("pro") == std::string::npos) {
                        // Flash models allow thinkingBudget: 0 when thinking is disabled
                        gen_cfg["thinkingConfig"] = {{"thinkingBudget", 0}};
                    }
                }
            }
            payload["generationConfig"] = gen_cfg;
            return payload;
        };

        auto handle_gemini_sse_line = [&](const std::string& line) -> bool {
            if (line.rfind("data:", 0) != 0) return true;
            std::string data_str = line.substr(5);
            while (!data_str.empty() && data_str.front() == ' ') data_str.erase(0, 1);
            if (data_str.empty() || data_str == "[DONE]") return true;

            try {
                json j = json::parse(data_str);
                if (j.contains("usageMetadata") && j["usageMetadata"].is_object()) {
                    const auto& um = j["usageMetadata"];
                    stats.prompt_tokens = um.value("promptTokenCount", stats.prompt_tokens);
                    size_t cand_tok = um.value("candidatesTokenCount", 0);
                    size_t thought_tok = um.value("thoughtsTokenCount", 0);
                    if (cand_tok + thought_tok > 0) {
                        stats.completion_tokens = cand_tok + thought_tok;
                    }
                }
                if (j.contains("candidates") && j["candidates"].is_array() && !j["candidates"].empty()) {
                    const auto& cand = j["candidates"][0];
                    if (cand.contains("content") && cand["content"].is_object() &&
                        cand["content"].contains("parts") && cand["content"]["parts"].is_array()) {
                        for (const auto& part : cand["content"]["parts"]) {
                            bool is_thought = part.value("thought", false);
                            if (part.contains("text") && part["text"].is_string()) {
                                std::string txt = part["text"].get<std::string>();
                                if (!txt.empty()) {
                                    record_first_token();
                                    if (is_thought) {
                                        stats.full_reasoning += txt;
                                        if (on_delta && !on_delta(txt, true)) return false;
                                    } else {
                                        stats.full_content += txt;
                                        if (on_delta && !on_delta(txt, false)) return false;
                                    }
                                }
                            }
                            if (part.contains("functionCall") && part["functionCall"].is_object()) {
                                record_first_token();
                                std::string fn_name = part["functionCall"].value("name", "");
                                json fn_args = part["functionCall"].value("args", json::object());
                                if (!fn_name.empty()) {
                                    json call_obj = {{"name", fn_name}, {"arguments", fn_args}};
                                    std::string tc_xml = "\n<tool_call>\n" + call_obj.dump() + "\n</tool_call>\n";
                                    stats.full_content += tc_xml;
                                    if (on_delta && !on_delta(tc_xml, false)) return false;
                                }
                            }
                        }
                    }
                }
            } catch (...) {}
            return true;
        };

        int status_code = 0;
        std::string err_body;
        std::vector<std::pair<std::string, std::string>> headers = {
            {"Content-Type", "application/json"}
        };

        json req_payload = build_gemini_payload(true);
        bool ok = stream_https_post(url, headers, req_payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                    handle_gemini_sse_line, &status_code, &err_body);
        if (!ok && status_code == 400 && (err_body.find("thinking") != std::string::npos || err_body.find("Thinking") != std::string::npos)) {
            // Automatic fallback without thinkingConfig if model does not support thinking parameters
            err_body.clear();
            req_payload = build_gemini_payload(false);
            ok = stream_https_post(url, headers, req_payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                   handle_gemini_sse_line, &status_code, &err_body);
        }

        if (!ok) {
            std::string msg = "⚠️ **Google Gemini API Error (" + std::to_string(status_code) + "):** " + parse_api_error_message(err_body, status_code);
            if (on_delta) on_delta(msg, false);
            stats.full_content += msg;
            stats.error_message = msg;
            return stats;
        }
        } // end else (api_key mode)
    }
    // ── 2. ANTHROPIC CLAUDE API ─────────────────────────────────────────────────
    else if (provider == "claude" || provider == "anthropic") {
        if (claude_key.empty()) {
            stats.error_message = "⚠️ **Anthropic Claude API Key Required**\n\nPlease enter your Anthropic API Key (`sk-ant-...`) in **Settings → Hybrid Cloud APIs** (or click the Model Selector dropdown above → **Configure API Keys**).";
            if (on_delta) on_delta(stats.error_message, false);
            stats.full_content = stats.error_message;
            return stats;
        }

        std::string clean_model = model_id.empty() ? "claude-sonnet-4-20250514" : model_id;
        std::string url = "https://api.anthropic.com/v1/messages";

        // Ensure first turn is user role for Anthropic
        if (turns.front().role != "user") {
            turns.insert(turns.begin(), {"user", "Continue.", {}});
        }

        auto build_claude_payload = [&](bool with_thinking_cfg) -> json {
            json payload = json::object();
            payload["model"] = clean_model;
            payload["stream"] = true;
            if (!sys_prompt.empty()) {
                payload["system"] = sys_prompt;
            }
            json claude_msgs = json::array();
            for (const auto& t : turns) {
                if (t.images.empty()) {
                    claude_msgs.push_back({
                        {"role", t.role},
                        {"content", t.text.empty() ? " " : t.text}
                    });
                } else {
                    json content_arr = json::array();
                    for (const auto& im : t.images) {
                        content_arr.push_back({
                            {"type", "image"},
                            {"source", {
                                {"type", "base64"},
                                {"media_type", im.first},
                                {"data", im.second}
                            }}
                        });
                    }
                    if (!t.text.empty()) {
                        content_arr.push_back({
                            {"type", "text"},
                            {"text", t.text}
                        });
                    }
                    claude_msgs.push_back({
                        {"role", t.role},
                        {"content", content_arr}
                    });
                }
            }
            payload["messages"] = claude_msgs;

            int eff_max = std::clamp(max_tokens, 256, 8192);
            if (with_thinking_cfg && enable_thinking && thinking_budget >= 1024 &&
                (clean_model.find("3-7") != std::string::npos || clean_model.find("-4") != std::string::npos)) {
                int b_tok = std::clamp(thinking_budget, 1024, 16384);
                eff_max = std::max(eff_max, b_tok + 4096);
                payload["max_tokens"] = eff_max;
                payload["temperature"] = 1.0f; // Required by Anthropic when extended thinking is enabled
                payload["thinking"] = {
                    {"type", "enabled"},
                    {"budget_tokens", b_tok}
                };
            } else {
                payload["max_tokens"] = eff_max;
                payload["temperature"] = std::clamp(temperature, 0.0f, 1.0f);
            }
            return payload;
        };

        auto handle_claude_sse_line = [&](const std::string& line) -> bool {
            if (line.rfind("data:", 0) != 0) return true;
            std::string data_str = line.substr(5);
            while (!data_str.empty() && data_str.front() == ' ') data_str.erase(0, 1);
            if (data_str.empty() || data_str == "[DONE]") return true;

            try {
                json j = json::parse(data_str);
                std::string ev_type = j.value("type", "");
                if (ev_type == "message_start" && j.contains("message") && j["message"].contains("usage")) {
                    stats.prompt_tokens = j["message"]["usage"].value("input_tokens", stats.prompt_tokens);
                } else if (ev_type == "content_block_delta" && j.contains("delta") && j["delta"].is_object()) {
                    std::string dtype = j["delta"].value("type", "");
                    if (dtype == "thinking_delta" && j["delta"].contains("thinking") && j["delta"]["thinking"].is_string()) {
                        std::string txt = j["delta"]["thinking"].get<std::string>();
                        if (!txt.empty()) {
                            record_first_token();
                            stats.full_reasoning += txt;
                            if (on_delta && !on_delta(txt, true)) return false;
                        }
                    } else if (dtype == "text_delta" && j["delta"].contains("text") && j["delta"]["text"].is_string()) {
                        std::string txt = j["delta"]["text"].get<std::string>();
                        if (!txt.empty()) {
                            record_first_token();
                            stats.full_content += txt;
                            if (on_delta && !on_delta(txt, false)) return false;
                        }
                    }
                } else if (ev_type == "message_delta" && j.contains("usage") && j["usage"].is_object()) {
                    stats.completion_tokens = j["usage"].value("output_tokens", stats.completion_tokens);
                }
            } catch (...) {}
            return true;
        };

        std::vector<std::pair<std::string, std::string>> headers = {
            {"Content-Type", "application/json"},
            {"x-api-key", claude_key},
            {"anthropic-version", "2023-06-01"}
        };

        int status_code = 0;
        std::string err_body;
        json req_payload = build_claude_payload(true);
        bool ok = stream_https_post(url, headers, req_payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                    handle_claude_sse_line, &status_code, &err_body);
        if (!ok && status_code == 400 && err_body.find("thinking") != std::string::npos) {
            err_body.clear();
            req_payload = build_claude_payload(false);
            ok = stream_https_post(url, headers, req_payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                   handle_claude_sse_line, &status_code, &err_body);
        }

        if (!ok) {
            std::string msg = "⚠️ **Anthropic Claude API Error (" + std::to_string(status_code) + "):** " + parse_api_error_message(err_body, status_code);
            if (on_delta) on_delta(msg, false);
            stats.full_content += msg;
            stats.error_message = msg;
            return stats;
        }
    }
    // ── 3. OPENAI (AND OPENAI-COMPATIBLE) API ───────────────────────────────────
    else if (provider == "openai") {
        if (openai_key.empty()) {
            stats.error_message = "⚠️ **OpenAI API Key Required**\n\nPlease enter your OpenAI API Key (`sk-...`) in **Settings → Hybrid Cloud APIs** (or click the Model Selector dropdown above → **Configure API Keys**).";
            if (on_delta) on_delta(stats.error_message, false);
            stats.full_content = stats.error_message;
            return stats;
        }

        std::string clean_model = model_id.empty() ? "gpt-4o" : model_id;
        bool is_o_series = (clean_model == "o1" || clean_model.rfind("o1-", 0) == 0 ||
                            clean_model == "o3" || clean_model.rfind("o3-", 0) == 0 ||
                            clean_model == "o4" || clean_model.rfind("o4-", 0) == 0);

        json oai_msgs = json::array();
        if (!sys_prompt.empty()) {
            oai_msgs.push_back({
                {"role", is_o_series ? "developer" : "system"},
                {"content", sys_prompt}
            });
        }
        for (const auto& t : turns) {
            if (t.images.empty()) {
                oai_msgs.push_back({
                    {"role", t.role},
                    {"content", t.text.empty() ? " " : t.text}
                });
            } else {
                json content_arr = json::array();
                if (!t.text.empty()) {
                    content_arr.push_back({{"type", "text"}, {"text", t.text}});
                }
                for (const auto& im : t.images) {
                    content_arr.push_back({
                        {"type", "image_url"},
                        {"image_url", {{"url", "data:" + im.first + ";base64," + im.second}}}
                    });
                }
                oai_msgs.push_back({
                    {"role", t.role},
                    {"content", content_arr}
                });
            }
        }

        int eff_max = std::clamp(max_tokens, 256, 16384);
        json payload = {
            {"model", clean_model},
            {"messages", oai_msgs},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}}
        };
        if (is_o_series) {
            payload["max_completion_tokens"] = eff_max;
        } else {
            payload["max_tokens"] = eff_max;
            payload["temperature"] = temperature;
        }

        auto handle_openai_sse_line = [&](const std::string& line) -> bool {
            if (line.rfind("data:", 0) != 0) return true;
            std::string data_str = line.substr(5);
            while (!data_str.empty() && data_str.front() == ' ') data_str.erase(0, 1);
            if (data_str.empty() || data_str == "[DONE]") return true;

            try {
                json j = json::parse(data_str);
                if (j.contains("usage") && j["usage"].is_object()) {
                    stats.prompt_tokens = j["usage"].value("prompt_tokens", stats.prompt_tokens);
                    stats.completion_tokens = j["usage"].value("completion_tokens", stats.completion_tokens);
                }
                if (j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
                    const auto& choice = j["choices"][0];
                    if (choice.contains("delta") && choice["delta"].is_object()) {
                        const auto& delta = choice["delta"];
                        if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                            std::string txt = delta["reasoning_content"].get<std::string>();
                            if (!txt.empty()) {
                                record_first_token();
                                stats.full_reasoning += txt;
                                if (on_delta && !on_delta(txt, true)) return false;
                            }
                        }
                        if (delta.contains("content") && delta["content"].is_string()) {
                            std::string txt = delta["content"].get<std::string>();
                            if (!txt.empty()) {
                                record_first_token();
                                stats.full_content += txt;
                                if (on_delta && !on_delta(txt, false)) return false;
                            }
                        }
                    }
                }
            } catch (...) {}
            return true;
        };

        std::vector<std::pair<std::string, std::string>> headers = {
            {"Content-Type", "application/json"},
            {"Authorization", "Bearer " + openai_key}
        };

        int status_code = 0;
        std::string err_body;
        bool ok = stream_https_post(openai_url, headers, payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                    handle_openai_sse_line, &status_code, &err_body);
        if (!ok && status_code == 400 && err_body.find("stream_options") != std::string::npos) {
            err_body.clear();
            payload.erase("stream_options");
            ok = stream_https_post(openai_url, headers, payload.dump(-1, ' ', false, json::error_handler_t::replace),
                                   handle_openai_sse_line, &status_code, &err_body);
        }

        if (!ok) {
            std::string msg = "⚠️ **OpenAI API Error (" + std::to_string(status_code) + "):** " + parse_api_error_message(err_body, status_code);
            if (on_delta) on_delta(msg, false);
            stats.full_content += msg;
            stats.error_message = msg;
            return stats;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    if (!got_first_token) t_first_token = t_end;

    stats.prefill_sec = std::max(0.001, std::chrono::duration<double>(t_first_token - t_start).count());
    stats.decode_sec = std::max(0.001, std::chrono::duration<double>(t_end - t_first_token).count());

    if (stats.prompt_tokens == 0) {
        size_t total_chars = sys_prompt.size();
        for (const auto& t : turns) total_chars += t.text.size();
        stats.prompt_tokens = std::max<size_t>(1, (total_chars + 3) / 4);
    }
    if (stats.completion_tokens == 0) {
        size_t out_chars = stats.full_content.size() + stats.full_reasoning.size();
        stats.completion_tokens = std::max<size_t>(1, (out_chars + 3) / 4);
    }

    stats.prefill_tps = (double)stats.prompt_tokens / stats.prefill_sec;
    stats.decode_tps = (double)stats.completion_tokens / stats.decode_sec;
    stats.ok = true;
    return stats;
}

inline json test_external_llm_provider(const std::string& provider, const std::string& model_id) {
    auto t0 = std::chrono::steady_clock::now();
    json test_msgs = json::array({
        {{"role", "user"}, {"content", "Reply with the single word: READY"}}
    });
    auto stats = stream_external_llm_chat(provider, model_id, test_msgs, "", 32, 0.0f, false, 0, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    int latency_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    return json{
        {"ok", stats.ok},
        {"provider", provider},
        {"model", model_id},
        {"latency_ms", latency_ms},
        {"reply", stats.full_content},
        {"error", stats.error_message}
    };
}

// ════════════════════════════════════════════════════════════════════════════════
//  Deterministic Security Audit Citation & Verbatim Snippet Verifier (Pure C++17)
// ════════════════════════════════════════════════════════════════════════════════

struct AuditVerificationResult {
    bool ok = true;
    bool skipped_no_local_repo = false;
    int checked_citations = 0;
    int checked_snippets = 0;
    std::vector<std::string> errors;
};

inline AuditVerificationResult verify_audit_citations(
    const std::string& markdown_report,
    const std::vector<std::string>& authorized_paths = {})
{
    AuditVerificationResult res;
    if (markdown_report.empty()) return res;

    // 1. Collect candidate repository roots (workspace + immediate workspace subdirs + authorized external dirs)
    std::vector<fs::path> search_roots;
    std::unordered_set<std::string> seen_roots;
    auto add_root = [&](const fs::path& p) {
        std::error_code ec;
        if (p.empty() || !fs::exists(p, ec) || !fs::is_directory(p, ec)) return;
        fs::path abs_p = fs::weakly_canonical(p, ec);
        if (ec) abs_p = p;
        std::string key = abs_p.generic_string();
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (seen_roots.insert(key).second) {
            search_roots.push_back(abs_p);
        }
    };

    std::string ws_str = get_workspace_directory();
    fs::path ws_root = ws_str.empty() ? (fs::current_path() / "workspace") : fs::path(ws_str);
    add_root(ws_root);
    {
        std::error_code ec;
        if (fs::exists(ws_root, ec) && fs::is_directory(ws_root, ec)) {
            for (const auto& entry : fs::directory_iterator(ws_root, ec)) {
                if (ec) { ec.clear(); continue; }
                if (entry.is_directory(ec)) {
                    std::string dn = entry.path().filename().string();
                    if (!dn.empty() && dn[0] != '.') {
                        add_root(entry.path());
                    }
                }
            }
        }
    }
    for (const auto& ap : authorized_paths) {
        if (ap.empty() || ap == "*") continue;
        std::error_code ec;
        fs::path p(ap);
        if (fs::exists(p, ec)) {
            if (fs::is_directory(p, ec)) add_root(p);
            else if (p.has_parent_path()) add_root(p.parent_path());
        }
    }

    // Build fast index of local repository files (up to depth 12, max 25,000 files)
    struct IndexedFile {
        fs::path full_path;
        std::string generic_lower;
        std::string filename_lower;
        std::string display_rel;
    };
    std::vector<IndexedFile> indexed_files;
    indexed_files.reserve(1024);

    {
        std::unordered_set<std::string> seen_files;
        auto index_tree = [&](const fs::path& base_dir) {
            std::error_code ec;
            fs::recursive_directory_iterator it(base_dir, fs::directory_options::skip_permission_denied, ec);
            fs::recursive_directory_iterator end_it;
            for (; it != end_it; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                if (it.depth() > 12) { it.disable_recursion_pending(); continue; }
                std::string dname = it->path().filename().string();
                if (it->is_directory(ec)) {
                    if (dname == ".git" || dname == "node_modules" || dname == "target" ||
                        dname == "build" || dname == "__pycache__" || dname == ".venv" || dname == "dist") {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (!it->is_regular_file(ec)) continue;
                fs::path abs_f = fs::weakly_canonical(it->path(), ec);
                if (ec) abs_f = it->path();
                std::string gen = abs_f.generic_string();
                std::string gen_low = gen;
                std::transform(gen_low.begin(), gen_low.end(), gen_low.begin(), [](unsigned char c) { return (char)std::tolower(c); });
                if (!seen_files.insert(gen_low).second) continue;

                std::string fname_low = dname;
                std::transform(fname_low.begin(), fname_low.end(), fname_low.begin(), [](unsigned char c) { return (char)std::tolower(c); });

                std::error_code rel_ec;
                fs::path rel_ws = fs::relative(abs_f, ws_root, rel_ec);
                std::string disp = (!rel_ec && !rel_ws.empty() && rel_ws.generic_string().rfind("..", 0) != 0)
                                       ? rel_ws.generic_string()
                                       : abs_f.generic_string();

                indexed_files.push_back({abs_f, gen_low, fname_low, disp});
                if (indexed_files.size() >= 25000) break;
            }
        };
        // Index primary roots (ws_root covers its subdirs automatically)
        add_root(ws_root);
        if (fs::exists(ws_root)) index_tree(ws_root);
        for (const auto& ap : authorized_paths) {
            if (ap.empty() || ap == "*") continue;
            fs::path p(ap);
            std::error_code ec;
            if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
                index_tree(p);
            }
        }
    }

    if (indexed_files.empty()) {
        res.skipped_no_local_repo = true;
        return res;
    }

    auto to_lower_copy = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        return s;
    };

    static const std::unordered_set<std::string> kValidCodeExts = {
        ".java", ".py", ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp", ".cu", ".cuh",
        ".go", ".rs", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".cs", ".kt",
        ".scala", ".groovy", ".rb", ".php", ".swift", ".m", ".lua", ".pl", ".r",
        ".yaml", ".yml", ".json", ".xml", ".properties", ".toml", ".ini", ".conf",
        ".cfg", ".env", ".tf", ".hcl", ".rego", ".sql", ".graphql", ".proto",
        ".sh", ".bash", ".zsh", ".bat", ".cmd", ".ps1", ".gradle", ".cmake",
        ".md", ".html", ".htm", ".css", ".scss", ".vue", ".svelte", ".dockerfile"
    };

    auto is_verifiable_path_token = [&](const std::string& raw_p) -> bool {
        if (raw_p.empty() || raw_p.size() > 260) return false;
        std::string low = to_lower_copy(raw_p);
        if (low.find("localhost") != std::string::npos ||
            low.find("127.0.0.1") != std::string::npos ||
            low.find("0.0.0.0") != std::string::npos ||
            low.find("example.com") != std::string::npos) {
            return false;
        }
        fs::path p(raw_p);
        std::string fname_low = to_lower_copy(p.filename().string());
        if (fname_low == "dockerfile" || fname_low == "makefile" || fname_low == "jenkinsfile" || fname_low == "helmfile") {
            return true;
        }
        std::string ext_low = to_lower_copy(p.extension().string());
        return kValidCodeExts.count(ext_low) > 0;
    };

    auto normalize_rel_candidate = [&](std::string p) -> std::string {
        for (char& c : p) {
            if (c == '\\') c = '/';
        }
        if (p.rfind("file:///", 0) == 0) {
            p = p.substr(8);
#if !defined(_WIN32) && !defined(_WIN64)
            p = "/" + p;
#endif
        } else if (p.rfind("file://", 0) == 0) {
            p = p.substr(7);
        }
        // URL-decode %20 if present in markdown link
        size_t pos = 0;
        while ((pos = p.find("%20", pos)) != std::string::npos) {
            p.replace(pos, 3, " ");
            pos += 1;
        }
        while (p.rfind("./", 0) == 0) p = p.substr(2);
        return p;
    };

    std::string report_lower = to_lower_copy(markdown_report);
    auto resolve_repo_candidates = [&](const std::string& raw_rel) -> std::vector<std::pair<fs::path, std::string>> {
        std::vector<std::pair<fs::path, std::string>> out;
        std::unordered_set<std::string> seen;
        auto push_cand = [&](const fs::path& p, const std::string& disp) {
            std::string k = to_lower_copy(p.generic_string());
            if (seen.insert(k).second) {
                out.emplace_back(p, disp);
            }
        };

        std::string norm = normalize_rel_candidate(raw_rel);
        if (norm.empty()) return out;

        // 1a. Direct absolute or exact ws_root-relative lookup (unambiguous single match)
        std::error_code ec;
        fs::path direct_p(norm);
        if (direct_p.is_absolute() && fs::exists(direct_p, ec) && fs::is_regular_file(direct_p, ec)) {
            fs::path rel_ws = fs::relative(direct_p, ws_root, ec);
            std::string d = (!ec && !rel_ws.empty() && rel_ws.generic_string().rfind("..", 0) != 0)
                                ? rel_ws.generic_string()
                                : direct_p.generic_string();
            push_cand(direct_p, d);
            return out;
        }

        std::string clean_rel = norm;
        while (!clean_rel.empty() && clean_rel.front() == '/') clean_rel.erase(0, 1);
        {
            fs::path ws_cand = ws_root / clean_rel;
            if (fs::exists(ws_cand, ec) && fs::is_regular_file(ws_cand, ec)) {
                fs::path rel_ws = fs::relative(ws_cand, ws_root, ec);
                std::string d = (!ec && !rel_ws.empty() && rel_ws.generic_string().rfind("..", 0) != 0)
                                    ? rel_ws.generic_string()
                                    : ws_cand.generic_string();
                push_cand(ws_cand, d);
                return out;
            }
        }

        // 1b. Collect matches across workspace repo subdirectories & authorized roots (prioritizing roots mentioned in the report)
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& root : search_roots) {
                if (root == ws_root) continue;
                std::string rname_low = to_lower_copy(root.filename().string());
                bool mentioned = !rname_low.empty() && (report_lower.find(rname_low) != std::string::npos);
                if ((pass == 0 && !mentioned) || (pass == 1 && mentioned)) continue;

                fs::path cand = root / clean_rel;
                if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
                    fs::path rel_ws = fs::relative(cand, ws_root, ec);
                    std::string d = (!ec && !rel_ws.empty() && rel_ws.generic_string().rfind("..", 0) != 0)
                                        ? rel_ws.generic_string()
                                        : cand.generic_string();
                    push_cand(cand, d);
                }
            }
        }
        if (!out.empty()) return out;

        // 2. Suffix match in indexed files
        std::string suffix_low = "/" + to_lower_copy(clean_rel);
        for (const auto& item : indexed_files) {
            if (item.generic_lower.size() >= suffix_low.size() &&
                item.generic_lower.compare(item.generic_lower.size() - suffix_low.size(), suffix_low.size(), suffix_low) == 0) {
                push_cand(item.full_path, item.display_rel);
            }
        }
        if (!out.empty() && out.size() <= 4) return out;
        out.clear();
        seen.clear();

        // 3. Filename match in indexed files (up to 4 sibling checkouts)
        std::string target_fname_low = to_lower_copy(fs::path(clean_rel).filename().string());
        if (!target_fname_low.empty()) {
            for (const auto& item : indexed_files) {
                if (item.filename_lower == target_fname_low) {
                    push_cand(item.full_path, item.display_rel);
                }
            }
            if (out.size() > 4) out.clear();
        }
        return out;
    };

    std::unordered_map<std::string, std::vector<std::string>> file_lines_cache;
    auto get_file_lines = [&](const fs::path& p) -> const std::vector<std::string>& {
        std::string key = p.generic_string();
        auto it = file_lines_cache.find(key);
        if (it != file_lines_cache.end()) return it->second;

        std::vector<std::string> lines;
        std::ifstream f(p, std::ios::in | std::ios::binary);
        std::string ln;
        while (std::getline(f, ln)) {
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            lines.push_back(std::move(ln));
        }
        return file_lines_cache.emplace(std::move(key), std::move(lines)).first->second;
    };

    std::unordered_set<std::string> seen_errors;
    auto add_error = [&](const std::string& msg) {
        if (res.errors.size() >= 15) return;
        if (seen_errors.insert(msg).second) {
            res.errors.push_back(msg);
        }
    };

    // Split report into lines for line-by-line citation + snippet context inspection
    std::vector<std::string> report_lines;
    {
        std::istringstream rss(markdown_report);
        std::string rline;
        while (std::getline(rss, rline)) {
            if (!rline.empty() && rline.back() == '\r') rline.pop_back();
            report_lines.push_back(std::move(rline));
        }
    }

    // Regex 0 (Upgrade 2): Ban approximate line markers (~L575, ≈L575, ≈575)
    static const std::regex re_approx_line(R"((?:\xe2\x89\x88\s*[Ll]?\d+|~\s*[Ll]\d+|\bapprox\.?\s*[Ll]?\d+))");
    // Regex 1: path/to/File.ext#L64 or #L64-L72 or #L64–72 (also supports file:///E:/...#L64-L72 and UTF-8 en/em dashes)
    static const std::regex re_hash_line(R"(((?:file:///[A-Za-z]:/)?[A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]+)#L(\d+)(?:\s*(?:-|\xe2\x80\x93|\xe2\x80\x94)\s*L?(\d+))?)");
    // Regex 2: path/to/File.ext:64 or path/to/File.ext:64-72
    static const std::regex re_colon_line(R"(([A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]+):(\d+)(?:\s*(?:-|\xe2\x80\x93|\xe2\x80\x94)\s*(\d+))?\b)");
    // Regex 3: Prose citations like `PolicyService.java` (lines 420-443) or `ApiGateway.java` (L575–590) or File.java, line 64
    static const std::regex re_prose_line(R"(([A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]+)[`*'"]*\s*(?:,|\(|-|:)?\s*(?:[Ll]ines?\s+|[Ll])(\d+)(?:\s*(?:-|\xe2\x80\x93|\xe2\x80\x94|\.\.|to)\s*[Ll]?(\d+))?)");
    // Regex 4: Standalone backticked or bolded file mention (e.g. **File:** `PolicyService.java`) to anchor subsequent **Lines:** or code fences
    static const std::regex re_standalone_file(R"(`([A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]+)`)");
    static const std::regex re_lines_only(R"((?:\*\*|-|\(|\b)(?:[Ll]ines?[*\s:]+|[Ll])(\d+)(?:\s*(?:-|\xe2\x80\x93|\xe2\x80\x94|\.\.|to)\s*[Ll]?(\d+))?)");

    auto line_mentions_git_history = [&](size_t line_idx) -> bool {
        size_t start_i = (line_idx >= 2) ? (line_idx - 2) : 0;
        size_t end_i = std::min(report_lines.size() - 1, line_idx + 1);
        for (size_t k = start_i; k <= end_i; ++k) {
            std::string low = to_lower_copy(report_lines[k]);
            if (low.find("git history") != std::string::npos ||
                low.find("commit ") != std::string::npos ||
                low.find("deleted") != std::string::npos ||
                low.find("scrubbed") != std::string::npos ||
                low.find("removed in") != std::string::npos ||
                low.find(".git") != std::string::npos) {
                return true;
            }
        }
        return false;
    };

    auto normalize_ws = [](const std::string& s) -> std::string {
        std::string out;
        out.reserve(s.size());
        bool prev_space = false;
        for (char c : s) {
            if (c == ' ' || c == '\t') {
                if (!out.empty() && !prev_space) {
                    out.push_back(' ');
                    prev_space = true;
                }
            } else {
                out.push_back(c);
                prev_space = false;
            }
        }
        if (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    };

    auto strip_leading_lineno = [](const std::string& s) -> std::string {
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) i++;
        size_t d_start = i;
        while (i < s.size() && std::isdigit((unsigned char)s[i])) i++;
        if (i > d_start && i - d_start <= 6 && i < s.size() && s[i] == ':') {
            i++;
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) i++;
            return s.substr(i);
        }
        return s;
    };

    bool in_code_fence = false;
    std::string fence_lang;
    std::vector<std::string> fence_lines;
    size_t fence_start_line_idx = 0;

    std::vector<std::pair<fs::path, std::string>> last_verified_candidates;
    std::string last_verified_raw;
    size_t last_verified_line_idx = 0;
    int last_verified_lstart = 0;
    int last_verified_lend = 0;
    bool has_last_verified = false;
    bool recent_section_is_remediation_or_poc = false;

    auto check_citation_match = [&](const std::string& raw_path, const std::string& l_start_s, const std::string& l_end_s,
                                    const std::string& full_match_str, size_t match_pos, const std::string& full_line, size_t line_idx) {
        // Skip external http:// or https:// URLs
        if (match_pos >= 8) {
            std::string before = to_lower_copy(full_line.substr(0, match_pos));
            size_t http_pos = before.rfind("http://");
            size_t https_pos = before.rfind("https://");
            size_t url_pos = (http_pos != std::string::npos && https_pos != std::string::npos)
                                 ? std::max(http_pos, https_pos)
                                 : (http_pos != std::string::npos ? http_pos : https_pos);
            if (url_pos != std::string::npos) {
                bool whitespace_between = false;
                for (size_t bi = url_pos; bi < match_pos; ++bi) {
                    if (before[bi] == ' ' || before[bi] == '(' || before[bi] == ')' || before[bi] == ']') {
                        whitespace_between = true;
                        break;
                    }
                }
                if (!whitespace_between) return;
            }
        }

        if (!is_verifiable_path_token(raw_path)) return;

        int l_start = 0, l_end = 0;
        try {
            l_start = std::stoi(l_start_s);
            l_end = l_end_s.empty() ? l_start : std::stoi(l_end_s);
        } catch (...) {
            return;
        }

        res.checked_citations++;
        auto candidates = resolve_repo_candidates(raw_path);
        if (candidates.empty()) {
            if (!line_mentions_git_history(line_idx)) {
                auto suggestions = moecher::audit::suggest_closest_repo_files(raw_path, ws_root.string(), 3);
                std::string hint;
                if (!suggestions.empty()) {
                    hint = " Closest real files: ";
                    for (size_t si = 0; si < suggestions.size(); ++si) {
                        if (si > 0) hint += ", ";
                        hint += "'" + suggestions[si] + "'";
                    }
                    hint += ".";
                }
                add_error("Cited file '" + raw_path + "' (" + full_match_str + ") does not exist in the repository." + hint);
            }
            return;
        }

        std::vector<std::pair<fs::path, std::string>> in_bounds_candidates;
        int primary_total_lines = 0;
        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const auto& lines = get_file_lines(candidates[ci].first);
            int tlines = (int)lines.size();
            if (ci == 0) primary_total_lines = tlines;
            if (l_start >= 1 && l_end >= l_start && l_end <= tlines) {
                in_bounds_candidates.push_back(candidates[ci]);
            }
        }

        std::string trimmed_line = normalize_ws(full_line);
        bool is_markdown_table_row = (!trimmed_line.empty() && trimmed_line.front() == '|');
        if (in_bounds_candidates.empty()) {
            add_error("Invalid line range '" + full_match_str + "': file '" + candidates[0].second + "' has " + std::to_string(primary_total_lines) + " lines.");
            if (!is_markdown_table_row) {
                last_verified_candidates = candidates;
            }
        } else if (!is_markdown_table_row) {
            last_verified_candidates = in_bounds_candidates;
        }

        if (!is_markdown_table_row) {
            last_verified_raw = full_match_str;
            last_verified_line_idx = line_idx;
            last_verified_lstart = l_start;
            last_verified_lend = l_end;
            has_last_verified = true;
        }
    };

    for (size_t idx = 0; idx < report_lines.size(); ++idx) {
        const std::string& rline = report_lines[idx];
        std::string trimmed = normalize_ws(rline);

        if (trimmed.rfind("```", 0) == 0) {
            if (!in_code_fence) {
                in_code_fence = true;
                fence_lang = to_lower_copy(normalize_ws(trimmed.substr(3)));
                fence_lines.clear();
                fence_start_line_idx = idx;
            } else {
                in_code_fence = false;
                // Evaluate snippet verbatim check if applicable
                static const std::unordered_set<std::string> kSkipFenceLangs = {
                    "diff", "patch", "http", "bash", "sh", "shell", "zsh", "powershell", "ps1",
                    "cmd", "bat", "console", "text", "plaintext", "mermaid", "json", "csv"
                };
                bool lang_ok = fence_lang.empty() || (kSkipFenceLangs.count(fence_lang) == 0);
                if (lang_ok && !recent_section_is_remediation_or_poc && has_last_verified && !last_verified_candidates.empty() &&
                    fence_start_line_idx > last_verified_line_idx &&
                    (fence_start_line_idx - last_verified_line_idx) <= 24)
                {
                    std::vector<std::string> substantive_quote_lines;
                    for (const auto& fl : fence_lines) {
                        std::string stripped = normalize_ws(strip_leading_lineno(fl));
                        if (stripped.size() < 15) continue;
                        if (stripped.rfind("//", 0) == 0 || stripped.rfind("#", 0) == 0 ||
                            stripped.rfind("/*", 0) == 0 || stripped.rfind("*", 0) == 0 ||
                            stripped.find("...") != std::string::npos) {
                            continue;
                        }
                        substantive_quote_lines.push_back(stripped);
                    }
                    if (!substantive_quote_lines.empty()) {
                        res.checked_snippets++;
                        bool any_candidate_all_matched = false;
                        std::string first_missing_line;
                        for (const auto& cand : last_verified_candidates) {
                            const auto& actual_lines = get_file_lines(cand.first);
                            // Upgrade 2: Enforce range-bounded verification [l_start - 5 .. l_end + 5] when a line range was cited
                            // so stitched quotes combining distant methods are caught deterministically!
                            size_t win_start = 0;
                            size_t win_end = actual_lines.size();
                            if (last_verified_lstart >= 1 && last_verified_lend >= last_verified_lstart &&
                                (size_t)last_verified_lstart <= actual_lines.size()) {
                                win_start = (last_verified_lstart > 6) ? (size_t)(last_verified_lstart - 6) : 0;
                                win_end = std::min(actual_lines.size(), (size_t)(last_verified_lend + 5));
                            }
                            std::vector<std::string> norm_actual;
                            norm_actual.reserve(win_end - win_start);
                            for (size_t li = win_start; li < win_end; ++li) {
                                norm_actual.push_back(normalize_ws(actual_lines[li]));
                            }
                            bool all_lines_found = true;
                            std::string cand_missing;
                            for (const auto& ql : substantive_quote_lines) {
                                bool found_this_line = false;
                                for (const auto& al : norm_actual) {
                                    if (!al.empty() && al.find(ql) != std::string::npos) {
                                        found_this_line = true;
                                        break;
                                    }
                                }
                                if (!found_this_line) {
                                    all_lines_found = false;
                                    cand_missing = ql;
                                    break;
                                }
                            }
                            if (all_lines_found) {
                                any_candidate_all_matched = true;
                                break;
                            }
                            if (first_missing_line.empty() && !cand_missing.empty()) {
                                first_missing_line = cand_missing;
                            }
                        }
                        if (!any_candidate_all_matched) {
                            const std::string& primary_rel = last_verified_candidates[0].second;
                            if (first_missing_line.size() > 90) first_missing_line = first_missing_line.substr(0, 90) + "...";
                            // Upgrade 2: Auto-inject real numbered disk lines directly into the error so 1 retry fixes it!
                            std::string disk_excerpt;
                            const auto& real_lines = get_file_lines(last_verified_candidates[0].first);
                            if (!real_lines.empty()) {
                                int ex_s = (last_verified_lstart >= 1) ? std::max(1, last_verified_lstart - 3) : 1;
                                int ex_e = (last_verified_lend >= ex_s) ? std::min((int)real_lines.size(), std::min(last_verified_lend + 3, ex_s + 26))
                                                                        : std::min((int)real_lines.size(), 25);
                                if (ex_s <= (int)real_lines.size()) {
                                    std::ostringstream dss;
                                    dss << " Actual disk lines in '" << primary_rel << "' (" << ex_s << "-" << ex_e << "):\n";
                                    for (int ln = ex_s; ln <= ex_e; ++ln) {
                                        dss << "  " << ln << ": " << real_lines[ln - 1] << "\n";
                                    }
                                    disk_excerpt = dss.str();
                                }
                            }
                            add_error("Non-verbatim or out-of-range code in block after '" + last_verified_raw +
                                      "' (line '" + first_missing_line + "' does not match '" + primary_rel + "')." + disk_excerpt);
                        }
                    }
                }
                fence_lines.clear();
            }
            continue;
        }

        if (in_code_fence) {
            fence_lines.push_back(rline);
            continue;
        }

        // Reset file anchor when entering a new top/finding heading (if the heading itself cites a file, the regex pass below immediately re-anchors it)
        if (trimmed.rfind("## ", 0) == 0 || trimmed.rfind("### ", 0) == 0) {
            std::string low_hdr = to_lower_copy(trimmed);
            if (low_hdr.find("vulnerable code") == std::string::npos &&
                low_hdr.find("code snippet") == std::string::npos &&
                low_hdr.find("evidence") == std::string::npos &&
                low_hdr.find("technical mechanic") == std::string::npos &&
                low_hdr.find("affected") == std::string::npos) {
                has_last_verified = false;
                last_verified_candidates.clear();
            }
        }

        // Track section / bullet context to distinguish existing-code evidence from Remediation / Fix / PoC examples
        std::string low_line = to_lower_copy(trimmed);
        if (!low_line.empty() && (low_line[0] == '#' || low_line.rfind("**", 0) == 0 || low_line.rfind("- **", 0) == 0 || low_line.rfind("* **", 0) == 0)) {
            if (low_line.find("remediat") != std::string::npos ||
                low_line.find("recommend") != std::string::npos ||
                low_line.find("mitigat") != std::string::npos ||
                low_line.find("patch") != std::string::npos ||
                low_line.find("fix") != std::string::npos ||
                low_line.find("proposed") != std::string::npos ||
                low_line.find("poc") != std::string::npos ||
                low_line.find("proof of concept") != std::string::npos ||
                low_line.find("exploit") != std::string::npos ||
                low_line.find("example request") != std::string::npos) {
                recent_section_is_remediation_or_poc = true;
            } else if (low_line[0] == '#' ||
                       low_line.find("affected") != std::string::npos ||
                       low_line.find("location") != std::string::npos ||
                       low_line.find("mechanic") != std::string::npos ||
                       low_line.find("evidence") != std::string::npos ||
                       low_line.find("vulnerable") != std::string::npos ||
                       low_line.find("snippet") != std::string::npos ||
                       low_line.find("code:") != std::string::npos ||
                       low_line.find("analysis") != std::string::npos) {
                recent_section_is_remediation_or_poc = false;
            }
        }

        // Upgrade 2: Ban approximate line citations (~L575, ≈L575, approx. L575)
        {
            std::smatch ap_m;
            if (!recent_section_is_remediation_or_poc && std::regex_search(rline, ap_m, re_approx_line)) {
                add_error("Approximate line citations like '" + ap_m[0].str() +
                          "' are forbidden; cite exact verified line ranges using '#Lstart-Lend'.");
            }
        }

        // Extract #L citations on this line
        bool matched_line_citation_here = false;
        std::unordered_set<size_t> covered_positions;
        for (std::sregex_iterator it(rline.begin(), rline.end(), re_hash_line), end_it; it != end_it; ++it) {
            size_t mpos = (size_t)it->position(0);
            covered_positions.insert(mpos);
            matched_line_citation_here = true;
            check_citation_match((*it)[1].str(), (*it)[2].str(), (*it)[3].str(), (*it)[0].str(), mpos, rline, idx);
        }

        // Extract :line citations on this line (skipping any position already matched by #L)
        for (std::sregex_iterator it(rline.begin(), rline.end(), re_colon_line), end_it; it != end_it; ++it) {
            size_t mpos = (size_t)it->position(0);
            if (covered_positions.count(mpos) > 0) continue;
            covered_positions.insert(mpos);
            matched_line_citation_here = true;
            check_citation_match((*it)[1].str(), (*it)[2].str(), (*it)[3].str(), (*it)[0].str(), mpos, rline, idx);
        }

        // Extract prose citations like `File.java` (lines 420-443)
        for (std::sregex_iterator it(rline.begin(), rline.end(), re_prose_line), end_it; it != end_it; ++it) {
            size_t mpos = (size_t)it->position(0);
            if (covered_positions.count(mpos) > 0) continue;
            matched_line_citation_here = true;
            check_citation_match((*it)[1].str(), (*it)[2].str(), (*it)[3].str(), (*it)[0].str(), mpos, rline, idx);
        }

        // Support split two-line citations (e.g. **File:** `PolicyService.java` followed by **Lines:** 420-443 or a code block),
        // as well as ClassName.method() headers (e.g. `AccessGate.authorize() (lines 122-153):`)
        if (!matched_line_citation_here && trimmed.rfind("|", 0) != 0) {
            bool matched_standalone = false;
            std::smatch fmatch;
            if (std::regex_search(rline, fmatch, re_standalone_file)) {
                std::string fcand = fmatch[1].str();
                if (is_verifiable_path_token(fcand)) {
                    auto cands = resolve_repo_candidates(fcand);
                    if (!cands.empty()) {
                        last_verified_candidates = cands;
                        last_verified_raw = fcand;
                        last_verified_line_idx = idx;
                        last_verified_lstart = 0;
                        last_verified_lend = 0;
                        has_last_verified = true;
                        matched_standalone = true;
                    }
                }
            }
            if (!matched_standalone) {
                static const std::regex re_class_method(R"(\b([A-Z][A-Za-z0-9_]{2,})\.[a-z][A-Za-z0-9_]*\s*\()");
                std::smatch cmatch;
                if (std::regex_search(rline, cmatch, re_class_method)) {
                    std::string cls = cmatch[1].str();
                    static const char* kCodeExts[] = {".java", ".kt", ".cs", ".ts", ".tsx", ".js", ".py", ".go", ".rs", ".cpp", ".hpp"};
                    bool resolved_cls = false;
                    for (const char* ext : kCodeExts) {
                        auto cands = resolve_repo_candidates(cls + ext);
                        if (!cands.empty()) {
                            last_verified_candidates = cands;
                            last_verified_raw = cls + ext;
                            last_verified_line_idx = idx;
                            last_verified_lstart = 0;
                            last_verified_lend = 0;
                            has_last_verified = true;
                            resolved_cls = true;
                            break;
                        }
                    }
                    if (!resolved_cls && has_last_verified && !last_verified_candidates.empty()) {
                        std::string prev_stem = fs::path(last_verified_candidates[0].second).stem().string();
                        if (to_lower_copy(prev_stem) != to_lower_copy(cls)) {
                            has_last_verified = false;
                            last_verified_candidates.clear();
                        }
                    }
                }
            }
            std::smatch lmatch;
            if (has_last_verified && !last_verified_candidates.empty() && (idx - last_verified_line_idx) <= 3 &&
                std::regex_search(rline, lmatch, re_lines_only))
            {
                try {
                    int ls = std::stoi(lmatch[1].str());
                    int le = lmatch[2].matched ? std::stoi(lmatch[2].str()) : ls;
                    res.checked_citations++;
                    bool any_ok = false;
                    int prim_tot = 0;
                    for (size_t ci = 0; ci < last_verified_candidates.size(); ++ci) {
                        int tot = (int)get_file_lines(last_verified_candidates[ci].first).size();
                        if (ci == 0) prim_tot = tot;
                        if (ls >= 1 && le >= ls && le <= tot) any_ok = true;
                    }
                    if (!any_ok) {
                        add_error("Invalid line range " + std::to_string(ls) + "-" + std::to_string(le) + " for '" +
                                  last_verified_candidates[0].second + "' (file has " + std::to_string(prim_tot) + " lines).");
                    } else {
                        last_verified_lstart = ls;
                        last_verified_lend = le;
                    }
                } catch (...) {}
            }
        }
    }

    // Upgrade 2: Verify inline CamelCase architecture class/symbol names against indexed repository declarations
    {
        std::vector<std::string> sym_roots;
        for (const auto& r : search_roots) {
            if (r == ws_root && search_roots.size() > 1) continue;
            sym_roots.push_back(r.string());
        }
        if (sym_roots.empty() && !ws_root.empty()) sym_roots.push_back(ws_root.string());
        auto sym_res = moecher::audit::verify_repo_symbols_in_report(markdown_report, sym_roots);
        for (const auto& se : sym_res.errors) {
            add_error(se);
        }
    }

    res.ok = res.errors.empty();
    return res;
}

} // namespace tooling
} // namespace moecher
