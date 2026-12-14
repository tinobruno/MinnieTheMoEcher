#include "agent_browser_memory.hpp"
#include "agent_platform.hpp"
#include "agentic.hpp"
#include "logging.hpp"
#include "tool_exec.hpp"

#include <httplib.h>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#include <wincrypt.h>
#include <winhttp.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>

using json = nlohmann::json;

namespace moecher::p5 {

std::string g_telegram_api_base_override;
std::string g_browser_profile_dir_override;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string trim_copy(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string gen_short_id(const char* prefix) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    static std::mt19937_64 rng(static_cast<uint64_t>(now_ms()) ^ 0x9E3779B97F4A7C15ULL);
    static const char* kChars = "abcdefghijklmnopqrstuvwxyz0123456789";
    std::string suffix;
    for (int i = 0; i < 5; ++i) suffix.push_back(kChars[rng() % 36]);
    return std::string(prefix) + "_" + std::to_string(now_ms()) + "_" + suffix;
}

std::filesystem::path ensure_subdir(const std::string& rel) {
    std::error_code ec;
    std::filesystem::path p(rel);
    std::filesystem::create_directories(p, ec);
    return p;
}

bool load_json_disk(const std::filesystem::path& p, json& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return false;
    try {
        f >> out;
        return true;
    } catch (...) {
        return false;
    }
}

bool save_json_disk_atomic(const std::filesystem::path& p, const json& doc) {
    std::error_code ec;
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::filesystem::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;
        f << doc.dump(2, ' ', false, json::error_handler_t::replace);
        f.flush();
        if (!f.good()) return false;
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::filesystem::copy_file(tmp, p, std::filesystem::copy_options::overwrite_existing, ec);
        std::filesystem::remove(tmp, ec);
    }
    return !ec;
}

std::string b64_encode_bytes(const uint8_t* data, size_t len) {
    static const char* kTbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 0x3F]);
        out.push_back(kTbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTbl[v & 0x3F] : '=');
    }
    return out;
}

std::vector<uint8_t> b64_decode_bytes(const std::string& in) {
    static int8_t lut[256];
    static std::once_flag once;
    std::call_once(once, []() {
        std::memset(lut, -1, sizeof(lut));
        const char* kTbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) lut[static_cast<unsigned char>(kTbl[i])] = static_cast<int8_t>(i);
    });
    std::vector<uint8_t> out;
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = lut[c];
        if (d < 0) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

std::string protect_secret_dpapi(const std::string& plain) {
    if (plain.empty()) return "";
#if defined(_WIN32) || defined(_WIN64)
    DATA_BLOB in_b{};
    in_b.pbData = reinterpret_cast<BYTE*>(const_cast<char*>(plain.data()));
    in_b.cbData = static_cast<DWORD>(plain.size());
    DATA_BLOB out_b{};
    if (CryptProtectData(&in_b, L"MoecherP5Secret", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_b)) {
        std::string enc = "dpapi:" + b64_encode_bytes(out_b.pbData, out_b.cbData);
        LocalFree(out_b.pbData);
        return enc;
    }
#endif
    return "b64:" + b64_encode_bytes(reinterpret_cast<const uint8_t*>(plain.data()), plain.size());
}

std::string unprotect_secret_dpapi(const std::string& stored) {
    if (stored.empty()) return "";
#if defined(_WIN32) || defined(_WIN64)
    if (stored.rfind("dpapi:", 0) == 0) {
        auto raw = b64_decode_bytes(stored.substr(6));
        if (raw.empty()) return "";
        DATA_BLOB in_b{};
        in_b.pbData = raw.data();
        in_b.cbData = static_cast<DWORD>(raw.size());
        DATA_BLOB out_b{};
        if (CryptUnprotectData(&in_b, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_b)) {
            std::string plain(reinterpret_cast<const char*>(out_b.pbData), out_b.cbData);
            LocalFree(out_b.pbData);
            return plain;
        }
        return "";
    }
#endif
    if (stored.rfind("b64:", 0) == 0) {
        auto raw = b64_decode_bytes(stored.substr(4));
        return std::string(reinterpret_cast<const char*>(raw.data()), raw.size());
    }
    return stored;
}

// ── Minimal Pure-C++ RFC 6455 Loopback WebSocket Client for CDP ──────────────
#if defined(_WIN32) || defined(_WIN64)
using SockHandle = SOCKET;
constexpr SockHandle kBadSock = INVALID_SOCKET;
inline void close_sock(SockHandle s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
using SockHandle = int;
constexpr SockHandle kBadSock = -1;
inline void close_sock(SockHandle s) { if (s >= 0) ::close(s); }
#endif

class CdpWsClient {
public:
    ~CdpWsClient() { disconnect(); }

    bool is_connected() const { return sock_ != kBadSock; }

    void disconnect() {
        if (sock_ != kBadSock) {
            close_sock(sock_);
            sock_ = kBadSock;
        }
        rx_buf_.clear();
        ws_url_.clear();
    }

    bool connect_url(const std::string& ws_url, std::string& err_out) {
        if (is_connected() && ws_url_ == ws_url) return true;
        disconnect();

        // Parse ws://127.0.0.1:<port><path>
        std::string u = ws_url;
        if (u.rfind("ws://", 0) != 0) {
            err_out = "Unsupported CDP WebSocket scheme: " + u;
            return false;
        }
        std::string rest = u.substr(5);
        size_t slash = rest.find('/');
        std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0, slash);
        std::string path = (slash == std::string::npos) ? "/" : rest.substr(slash);
        size_t colon = hostport.find(':');
        if (colon == std::string::npos) {
            err_out = "Missing CDP WebSocket port in " + u;
            return false;
        }
        int port = 0;
        try { port = std::stoi(hostport.substr(colon + 1)); } catch (...) { port = 0; }
        if (port <= 0 || port > 65535) {
            err_out = "Invalid CDP WebSocket port";
            return false;
        }

        SockHandle s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == kBadSock) {
            err_out = "Failed to allocate loopback TCP socket for CDP";
            return false;
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); // strictly 127.0.0.1

        if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_sock(s);
            err_out = "Failed to connect to CDP port " + std::to_string(port);
            return false;
        }

        set_socket_timeout(s, 12000);

        uint8_t nonce[16];
        std::mt19937 rng(static_cast<uint32_t>(now_ms()));
        for (int i = 0; i < 16; ++i) nonce[i] = static_cast<uint8_t>(rng() & 0xFF);
        std::string ws_key = b64_encode_bytes(nonce, 16);

        std::ostringstream req;
        req << "GET " << path << " HTTP/1.1\r\n"
            << "Host: 127.0.0.1:" << port << "\r\n"
            << "Upgrade: websocket\r\n"
            << "Connection: Upgrade\r\n"
            << "Origin: http://127.0.0.1:" << port << "\r\n"
            << "Sec-WebSocket-Key: " << ws_key << "\r\n"
            << "Sec-WebSocket-Version: 13\r\n\r\n";

        std::string req_str = req.str();
        if (!send_all(s, reinterpret_cast<const uint8_t*>(req_str.data()), req_str.size())) {
            close_sock(s);
            err_out = "Failed sending CDP WebSocket upgrade handshake";
            return false;
        }

        std::string hdr_acc;
        char tmp[2048];
        size_t hdr_end = std::string::npos;
        while (hdr_acc.size() < 32768) {
            int n = ::recv(s, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            hdr_acc.append(tmp, static_cast<size_t>(n));
            hdr_end = hdr_acc.find("\r\n\r\n");
            if (hdr_end != std::string::npos) break;
        }
        if (hdr_end == std::string::npos || hdr_acc.find(" 101 ") == std::string::npos) {
            close_sock(s);
            err_out = "CDP WebSocket upgrade rejected: " + hdr_acc.substr(0, 140);
            return false;
        }

        sock_ = s;
        ws_url_ = ws_url;
        if (hdr_end + 4 < hdr_acc.size()) {
            rx_buf_.assign(hdr_acc.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4), hdr_acc.end());
        }
        return true;
    }

    bool call(const std::string& method, const json& params, json& result_out, std::string& err_out, int timeout_ms = 12000) {
        if (!is_connected()) {
            err_out = "CDP WebSocket not connected";
            return false;
        }
        set_socket_timeout(sock_, timeout_ms);
        int id = ++next_id_;
        json payload = {
            {"id", id},
            {"method", method},
            {"params", params.is_object() ? params : json::object()}
        };
        std::string text = payload.dump(-1, ' ', false, json::error_handler_t::replace);
        if (!send_frame(0x1, reinterpret_cast<const uint8_t*>(text.data()), text.size())) {
            disconnect();
            err_out = "Failed writing CDP frame for " + method;
            return false;
        }

        int64_t deadline = now_ms() + std::max(500, timeout_ms);
        while (now_ms() < deadline) {
            std::string msg_str;
            if (!read_message(msg_str, err_out)) {
                disconnect();
                return false;
            }
            if (msg_str.empty()) continue;
            try {
                json msg = json::parse(msg_str);
                if (msg.contains("id") && msg["id"].is_number_integer() && msg["id"].get<int>() == id) {
                    if (msg.contains("error") && msg["error"].is_object()) {
                        err_out = msg["error"].value("message", "CDP command error");
                        return false;
                    }
                    result_out = msg.value("result", json::object());
                    return true;
                }
            } catch (...) {
            }
        }
        err_out = "Timed out waiting for CDP response to " + method;
        return false;
    }

private:
    SockHandle sock_ = kBadSock;
    std::string ws_url_;
    std::vector<uint8_t> rx_buf_;
    int next_id_ = 0;

    static void set_socket_timeout(SockHandle s, int ms) {
#if defined(_WIN32) || defined(_WIN64)
        DWORD tv = static_cast<DWORD>(std::max(250, ms));
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        struct timeval tv;
        tv.tv_sec = std::max(1, ms / 1000);
        tv.tv_usec = (ms % 1000) * 1000;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    }

    static bool send_all(SockHandle s, const uint8_t* buf, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = ::send(s, reinterpret_cast<const char*>(buf + sent), static_cast<int>(std::min<size_t>(len - sent, 65536)), 0);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    bool ensure_rx(size_t needed) {
        uint8_t tmp[16384];
        while (rx_buf_.size() < needed) {
            int n = ::recv(sock_, reinterpret_cast<char*>(tmp), sizeof(tmp), 0);
            if (n <= 0) return false;
            rx_buf_.insert(rx_buf_.end(), tmp, tmp + n);
        }
        return true;
    }

    void consume_rx(size_t n) {
        if (n >= rx_buf_.size()) rx_buf_.clear();
        else rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<std::ptrdiff_t>(n));
    }

    bool send_frame(uint8_t opcode, const uint8_t* data, size_t len) {
        std::vector<uint8_t> frame;
        frame.reserve(len + 14);
        frame.push_back(static_cast<uint8_t>(0x80 | (opcode & 0x0F)));
        if (len < 126) {
            frame.push_back(static_cast<uint8_t>(0x80 | len));
        } else if (len <= 65535) {
            frame.push_back(static_cast<uint8_t>(0x80 | 126));
            frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
            frame.push_back(static_cast<uint8_t>(len & 0xFF));
        } else {
            frame.push_back(static_cast<uint8_t>(0x80 | 127));
            uint64_t l64 = static_cast<uint64_t>(len);
            for (int b = 7; b >= 0; --b) {
                frame.push_back(static_cast<uint8_t>((l64 >> (b * 8)) & 0xFF));
            }
        }
        uint32_t mval = static_cast<uint32_t>(now_ms()) ^ 0xA55A3CC3u;
        uint8_t mask[4] = {
            static_cast<uint8_t>(mval & 0xFF),
            static_cast<uint8_t>((mval >> 8) & 0xFF),
            static_cast<uint8_t>((mval >> 16) & 0xFF),
            static_cast<uint8_t>((mval >> 24) & 0xFF)
        };
        frame.insert(frame.end(), mask, mask + 4);
        for (size_t i = 0; i < len; ++i) {
            frame.push_back(data[i] ^ mask[i & 3]);
        }
        return send_all(sock_, frame.data(), frame.size());
    }

    bool read_message(std::string& out_text, std::string& err_out) {
        out_text.clear();
        while (true) {
            if (!ensure_rx(2)) {
                err_out = "CDP WebSocket closed or timed out while reading frame header";
                return false;
            }
            uint8_t b0 = rx_buf_[0];
            uint8_t b1 = rx_buf_[1];
            bool fin = (b0 & 0x80) != 0;
            uint8_t opcode = b0 & 0x0F;
            bool masked = (b1 & 0x80) != 0;
            uint64_t plen = b1 & 0x7F;
            size_t hdr_len = 2;

            if (plen == 126) {
                if (!ensure_rx(4)) { err_out = "CDP short 16-bit length"; return false; }
                plen = (static_cast<uint64_t>(rx_buf_[2]) << 8) | rx_buf_[3];
                hdr_len = 4;
            } else if (plen == 127) {
                if (!ensure_rx(10)) { err_out = "CDP short 64-bit length"; return false; }
                plen = 0;
                for (int i = 0; i < 8; ++i) plen = (plen << 8) | rx_buf_[2 + i];
                hdr_len = 10;
            }
            if (plen > 32ULL * 1024ULL * 1024ULL) {
                err_out = "CDP WebSocket frame exceeds 32MB limit";
                return false;
            }
            size_t mask_bytes = masked ? 4 : 0;
            if (!ensure_rx(hdr_len + mask_bytes + static_cast<size_t>(plen))) {
                err_out = "CDP WebSocket closed while reading frame payload";
                return false;
            }
            uint8_t mask[4] = {0, 0, 0, 0};
            if (masked) {
                for (int i = 0; i < 4; ++i) mask[i] = rx_buf_[hdr_len + i];
            }
            const uint8_t* pdata = rx_buf_.data() + hdr_len + mask_bytes;
            if (opcode == 0x8) {
                consume_rx(hdr_len + mask_bytes + static_cast<size_t>(plen));
                err_out = "CDP WebSocket closed by browser";
                return false;
            }
            if (opcode == 0x9) { // Ping -> Pong
                std::vector<uint8_t> ping_copy(pdata, pdata + plen);
                if (masked) for (size_t i = 0; i < ping_copy.size(); ++i) ping_copy[i] ^= mask[i & 3];
                consume_rx(hdr_len + mask_bytes + static_cast<size_t>(plen));
                send_frame(0xA, ping_copy.data(), ping_copy.size());
                continue;
            }
            if (opcode == 0xA) { // Pong
                consume_rx(hdr_len + mask_bytes + static_cast<size_t>(plen));
                continue;
            }

            size_t old_sz = out_text.size();
            out_text.resize(old_sz + static_cast<size_t>(plen));
            for (size_t i = 0; i < static_cast<size_t>(plen); ++i) {
                out_text[old_sz + i] = static_cast<char>(masked ? (pdata[i] ^ mask[i & 3]) : pdata[i]);
            }
            consume_rx(hdr_len + mask_bytes + static_cast<size_t>(plen));
            if (fin) return true;
        }
    }
};

int pick_free_loopback_port() {
    SockHandle s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kBadSock) return 19222;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int port = 19222;
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
#if defined(_WIN32) || defined(_WIN64)
        int alen = sizeof(addr);
#else
        socklen_t alen = sizeof(addr);
#endif
        if (::getsockname(s, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    close_sock(s);
    return port;
}

std::string find_chromium_binary() {
#if defined(_WIN32) || defined(_WIN64)
    std::vector<std::string> paths = {
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe"
    };
    const char* lad = std::getenv("LOCALAPPDATA");
    if (lad && *lad) {
        paths.push_back(std::string(lad) + "\\Microsoft\\Edge\\Application\\msedge.exe");
        paths.push_back(std::string(lad) + "\\Google\\Chrome\\Application\\chrome.exe");
    }
    for (const auto& p : paths) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) return p;
    }
#elif defined(__APPLE__)
    std::vector<std::string> paths = {
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
    };
    for (const auto& p : paths) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) return p;
    }
#else
    std::vector<std::string> paths = {
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/microsoft-edge",
        "/usr/bin/chromium-browser",
        "/usr/bin/chromium"
    };
    for (const auto& p : paths) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) return p;
    }
#endif
    return "";
}

std::filesystem::path get_persistent_browser_profile_dir() {
    if (!g_browser_profile_dir_override.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(g_browser_profile_dir_override, ec);
        return std::filesystem::path(g_browser_profile_dir_override);
    }
#if defined(_WIN32) || defined(_WIN64)
    const char* lad = std::getenv("LOCALAPPDATA");
    if (lad && *lad) {
        std::filesystem::path p = std::filesystem::path(lad) / "MinnieTheMoEcher" / "agent_browser_profile";
        std::error_code ec;
        std::filesystem::create_directories(p, ec);
        return p;
    }
#else
    const char* home = std::getenv("HOME");
    if (home && *home) {
        std::filesystem::path p = std::filesystem::path(home) / ".local" / "share" / "MinnieTheMoEcher" / "agent_browser_profile";
        std::error_code ec;
        std::filesystem::create_directories(p, ec);
        return p;
    }
#endif
    return ensure_subdir("agent_browser_profile");
}

bool is_outbound_gated_host(const std::string& url) {
    std::string low = to_lower_str(url);
    static const char* kHosts[] = {
        "reddit.com", "teams.microsoft.com", "teams.live.com",
        "web.whatsapp.com", "x.com", "twitter.com", "linkedin.com",
        "discord.com", "slack.com", "mail.google.com", "outlook.office.com",
        "facebook.com", "instagram.com", "youtube.com", "github.com"
    };
    for (const char* h : kHosts) {
        if (low.find(h) != std::string::npos) return true;
    }
    return false;
}

bool is_url_allowed_for_agent(const std::string& url, std::string& reason_out) {
    if (moecher::platform::g_allow_loopback_oauth_for_tests) {
        if (url.rfind("http://127.0.0.1:", 0) == 0 || url.rfind("http://localhost:", 0) == 0) {
            return true;
        }
    }
    return moecher::tooling::validate_outbound_url_not_private(url, &reason_out);
}

// ── 5.1: Persistent Native CDP Agent Browser Manager ─────────────────────────
struct BrowserRefInfo {
    int ref = 0;
    std::string tag;
    std::string role;
    std::string type;
    std::string label;
    double cx = 0.0;
    double cy = 0.0;
    bool is_submit_gate = false;
};

class AgentBrowserManager {
public:
    static AgentBrowserManager& instance() {
        static AgentBrowserManager inst;
        return inst;
    }

    ~AgentBrowserManager() { stop(); }

    json get_status() {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        return {
            {"ok", true},
            {"running", running_},
            {"headless", headless_},
            {"cdp_port", cdp_port_},
            {"browser_binary", browser_exe_},
            {"profile_dir", get_persistent_browser_profile_dir().string()},
            {"url", current_url_},
            {"title", current_title_},
            {"takeover_active", takeover_active_},
            {"takeover_reason", takeover_reason_},
            {"login_detected", last_login_detected_},
            {"verification_gate", last_verification_gate_},
            {"viewport_width", viewport_w_},
            {"viewport_height", viewport_h_},
            {"trusted_self_targets", load_trusted_targets_unlocked()}
        };
    }

    bool start(bool headless, const std::string& initial_url, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        if (running_ && headless_ == headless) {
            if (!initial_url.empty()) {
                return navigate_unlocked(initial_url, err_out);
            }
            return true;
        }
        if (running_) {
            stop_unlocked();
        }
        return launch_unlocked(headless, initial_url, err_out);
    }

    void stop() {
        std::lock_guard<std::mutex> lk(mu_);
        stop_unlocked();
    }

    void set_takeover(bool active, const std::string& reason = "") {
        {
            std::lock_guard<std::mutex> lk(mu_);
            takeover_active_ = active;
            takeover_reason_ = active ? reason : "";
        }
        if (active && !reason.empty()) {
            notify_mobile_gateway_event("browser_takeover", "Minnie Browser Needs Input", reason);
        }
    }

    json get_trusted_targets() {
        std::lock_guard<std::mutex> lk(mu_);
        return load_trusted_targets_unlocked();
    }

    void save_trusted_targets(const json& arr) {
        std::lock_guard<std::mutex> lk(mu_);
        json clean = json::array();
        if (arr.is_array()) {
            for (const auto& v : arr) {
                if (v.is_string() && !trim_copy(v.get<std::string>()).empty()) {
                    clean.push_back(trim_copy(v.get<std::string>()));
                }
            }
        }
        save_json_disk_atomic(ensure_subdir("gateway") / "browser_trusted_targets.json", json{{"targets", clean}});
    }

    bool user_navigate_action(const std::string& action, const std::string& url, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        if (!running_) {
            if (!launch_unlocked(true, action == "goto" ? url : "about:blank", err_out)) return false;
            if (action == "goto") return true;
        }
        if (!ensure_cdp_attached_unlocked(err_out)) return false;

        json res;
        if (action == "reload") {
            return ws_.call("Page.reload", json::object(), res, err_out, 8000);
        }
        if (action == "back" || action == "forward") {
            json hist;
            if (!ws_.call("Page.getNavigationHistory", json::object(), hist, err_out, 5000)) return false;
            int cur_idx = hist.value("currentIndex", 0);
            auto entries = hist.value("entries", json::array());
            int tgt_idx = cur_idx + (action == "back" ? -1 : 1);
            if (tgt_idx >= 0 && tgt_idx < static_cast<int>(entries.size())) {
                int entry_id = entries[tgt_idx].value("id", 0);
                ws_.call("Page.navigateToHistoryEntry", {{"entryId", entry_id}}, res, err_out, 8000);
            }
            return true;
        }
        std::string nav_u = trim_copy(url);
        if (nav_u.empty()) return true;
        if (nav_u.find("://") == std::string::npos && nav_u != "about:blank") {
            nav_u = "https://" + nav_u;
        }
        return navigate_unlocked(nav_u, err_out);
    }

    json capture_live_frame() {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        if (!running_) {
            return {
                {"ok", true},
                {"running", false},
                {"takeover_active", takeover_active_},
                {"takeover_reason", takeover_reason_}
            };
        }
        int64_t t = now_ms();
        if (!cached_jpeg_b64_.empty() && (t - cached_frame_ms_) < 140) {
            return {
                {"ok", true},
                {"running", true},
                {"headless", headless_},
                {"url", current_url_},
                {"title", current_title_},
                {"takeover_active", takeover_active_},
                {"takeover_reason", takeover_reason_},
                {"login_detected", last_login_detected_},
                {"verification_gate", last_verification_gate_},
                {"width", viewport_w_},
                {"height", viewport_h_},
                {"jpeg_base64", cached_jpeg_b64_},
                {"timestamp_ms", cached_frame_ms_}
            };
        }

        std::string err;
        if (!ensure_cdp_attached_unlocked(err)) {
            return {{"ok", false}, {"running", running_}, {"error", err}};
        }

        // Quick lightweight title/url sync
        json eval_res;
        if (ws_.call("Runtime.evaluate", {
                {"expression", "JSON.stringify({u:location.href,t:document.title||''})"},
                {"returnByValue", true}
            }, eval_res, err, 2500)) {
            try {
                std::string s = eval_res.value("result", json::object()).value("value", "");
                if (!s.empty()) {
                    json ut = json::parse(s);
                    current_url_ = ut.value("u", current_url_);
                    current_title_ = ut.value("t", current_title_);
                }
            } catch (...) {}
        }

        json shot_res;
        if (!ws_.call("Page.captureScreenshot", {
                {"format", "jpeg"},
                {"quality", 72},
                {"optimizeForSpeed", true}
            }, shot_res, err, 5000)) {
            return {{"ok", false}, {"running", running_}, {"error", err}};
        }

        cached_jpeg_b64_ = shot_res.value("data", "");
        cached_frame_ms_ = now_ms();
        return {
            {"ok", true},
            {"running", true},
            {"headless", headless_},
            {"url", current_url_},
            {"title", current_title_},
            {"takeover_active", takeover_active_},
            {"takeover_reason", takeover_reason_},
            {"login_detected", last_login_detected_},
            {"verification_gate", last_verification_gate_},
            {"width", viewport_w_},
            {"height", viewport_h_},
            {"jpeg_base64", cached_jpeg_b64_},
            {"timestamp_ms", cached_frame_ms_}
        };
    }

    bool forward_user_input(const json& ev, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        if (!running_ || !ensure_cdp_attached_unlocked(err_out)) {
            if (err_out.empty()) err_out = "Agent Browser is not running.";
            return false;
        }
        cached_frame_ms_ = 0; // Invalidate frame cache for instant visual feedback
        std::string kind = ev.value("kind", "");
        double x = std::clamp(ev.value("x", 0.0), 0.0, static_cast<double>(viewport_w_));
        double y = std::clamp(ev.value("y", 0.0), 0.0, static_cast<double>(viewport_h_));
        json res;

        if (kind == "click") {
            std::string btn = ev.value("button", "left");
            int click_cnt = std::clamp(ev.value("clickCount", 1), 1, 3);
            ws_.call("Input.dispatchMouseEvent", {{"type", "mouseMoved"}, {"x", x}, {"y", y}}, res, err_out, 3000);
            ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", x}, {"y", y}, {"button", btn}, {"clickCount", click_cnt}}, res, err_out, 3000);
            return ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", x}, {"y", y}, {"button", btn}, {"clickCount", click_cnt}}, res, err_out, 3000);
        }
        if (kind == "mousedown" || kind == "mouseup" || kind == "mousemove") {
            std::string cdp_t = (kind == "mousedown") ? "mousePressed" : (kind == "mouseup" ? "mouseReleased" : "mouseMoved");
            std::string btn = (kind == "mousemove") ? "none" : ev.value("button", "left");
            return ws_.call("Input.dispatchMouseEvent", {{"type", cdp_t}, {"x", x}, {"y", y}, {"button", btn}, {"clickCount", 1}}, res, err_out, 3000);
        }
        if (kind == "wheel") {
            double dx = ev.value("deltaX", 0.0);
            double dy = ev.value("deltaY", 120.0);
            return ws_.call("Input.dispatchMouseEvent", {{"type", "mouseWheel"}, {"x", x}, {"y", y}, {"deltaX", dx}, {"deltaY", dy}}, res, err_out, 3000);
        }
        if (kind == "text") {
            std::string txt = ev.value("text", "");
            if (txt.empty()) return true;
            return ws_.call("Input.insertText", {{"text", txt}}, res, err_out, 3000);
        }
        if (kind == "key") {
            std::string key = ev.value("key", "");
            return send_special_key_unlocked(key, err_out);
        }
        err_out = "Unknown browser input kind: " + kind;
        return false;
    }

    std::string run_agent_tool(const json& args, const std::string& run_id, const std::string& agent_id, const std::string& agent_title) {
        std::string action = to_lower_str(trim_copy(args.value("action", "snapshot")));

        if (action == "request_user_takeover" || action == "request_login") {
            std::string reason = trim_copy(args.value("reason", "Please sign in or complete action in Minnie's Browser tab, then click Resume Agent."));
            set_takeover(true, reason);
            return "✋ Paused for user interaction in Minnie's 🌐 Browser tab: \"" + reason +
                   "\". Once the user completes sign-in in the persistent Browser tab, future runs remain authenticated automatically.";
        }

        std::unique_lock<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();

        if (action == "wait") {
            int ms = std::clamp(args.value("amount", args.value("ms", 1500)), 200, 10000);
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            lk.lock();
            if (!running_) return "Waited " + std::to_string(ms) + "ms (Browser not yet started).";
            return build_snapshot_report_unlocked();
        }

        if (action == "navigate" || action == "goto" || action == "open") {
            std::string url = trim_copy(args.value("url", ""));
            if (url.empty()) return "Error: 'url' parameter is required for browser_action(action='navigate').";
            if (url.find("://") == std::string::npos) url = "https://" + url;
            std::string ssrf_err;
            if (!is_url_allowed_for_agent(url, ssrf_err)) {
                return "Error: Navigation blocked by security policy (" + ssrf_err + ").";
            }
            std::string err;
            if (!running_) {
                if (!launch_unlocked(true, url, err)) return "Error launching Agent Browser: " + err;
            } else {
                if (!navigate_unlocked(url, err)) return "Error navigating to " + url + ": " + err;
            }
            cached_frame_ms_ = 0;
            return build_snapshot_report_unlocked();
        }

        if (!running_) {
            std::string err;
            if (!launch_unlocked(true, "about:blank", err)) {
                return "Error launching Agent Browser: " + err;
            }
        }

        std::string cdp_err;
        if (!ensure_cdp_attached_unlocked(cdp_err)) {
            return "Error connecting to Agent Browser CDP: " + cdp_err;
        }

        // Refresh refs snapshot if empty, and strictly enforce anti-CAPTCHA / verification-gate stop rule
        json snap = evaluate_dom_snapshot_unlocked(cdp_err);
        if (snap.value("verification_gate", false)) {
            takeover_active_ = true;
            takeover_reason_ = "Verification challenge detected on " + current_url_ + " — automated interaction stopped.";
            lk.unlock();
            notify_mobile_gateway_event("browser_takeover", "Verification Gate Detected", takeover_reason_);
            return "BLOCKED: Site presented a verification challenge / anti-bot gate on " + current_url_ +
                   ". Automated browser actions are strictly stopped. Ask the user to complete sign-in/verification directly in Minnie's 🌐 Browser tab.";
        }

        if (action == "snapshot" || action == "observe" || action == "read") {
            return format_snapshot_json_unlocked(snap);
        }

        if (action == "scroll") {
            std::string dir = to_lower_str(args.value("direction", "down"));
            int amt = std::clamp(args.value("amount", 520), 80, 3000);
            double dy = (dir == "up") ? -static_cast<double>(amt) : static_cast<double>(amt);
            json r;
            ws_.call("Input.dispatchMouseEvent", {
                {"type", "mouseWheel"},
                {"x", viewport_w_ / 2.0},
                {"y", viewport_h_ / 2.0},
                {"deltaX", 0.0},
                {"deltaY", dy}
            }, r, cdp_err, 4000);
            std::this_thread::sleep_for(std::chrono::milliseconds(350));
            cached_frame_ms_ = 0;
            return build_snapshot_report_unlocked();
        }

        int ref = args.value("ref", 0);
        auto it = last_refs_.find(ref);
        if ((action == "click" || action == "type") && it == last_refs_.end()) {
            return "Error: Element [ref=" + std::to_string(ref) + "] not found in current snapshot. Call browser_action(action='snapshot') first to inspect active element refs.";
        }

        if (action == "click") {
            const BrowserRefInfo target = it->second;
            if (target.is_submit_gate && is_outbound_gated_host(current_url_) && !is_trusted_self_target_unlocked(current_url_, current_title_)) {
                std::string drafted = extract_active_draft_text_unlocked();
                std::string qmsg = moecher::platform::enqueue_outbound_oauth_action({
                    {"provider", "browser_session"},
                    {"action_type", "browser_submit"},
                    {"target_url", current_url_},
                    {"title", current_title_},
                    {"content", drafted.empty() ? ("Click [" + target.label + "] on " + current_url_) : drafted}
                }, run_id, agent_id, agent_title);
                lk.unlock();
                notify_mobile_gateway_event("approval_queued", "Browser Post Awaiting Approval",
                    (current_title_.empty() ? current_url_ : current_title_) + "\n" + drafted.substr(0, 220));
                return "🔒 Outbound Submit Safety Gate: Clicking final submit button [" + target.label + "] on " + current_url_ +
                       " requires user approval. Draft queued cleanly into Approval Queue!\n" + qmsg;
            }

            scroll_ref_and_update_coords_unlocked(ref, cdp_err);
            const BrowserRefInfo& upd = last_refs_[ref];
            json r;
            ws_.call("Input.dispatchMouseEvent", {{"type", "mouseMoved"}, {"x", upd.cx}, {"y", upd.cy}}, r, cdp_err, 3000);
            ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", upd.cx}, {"y", upd.cy}, {"button", "left"}, {"clickCount", 1}}, r, cdp_err, 3000);
            ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", upd.cx}, {"y", upd.cy}, {"button", "left"}, {"clickCount", 1}}, r, cdp_err, 3000);
            std::this_thread::sleep_for(std::chrono::milliseconds(650));
            cached_frame_ms_ = 0;
            return build_snapshot_report_unlocked();
        }

        if (action == "type" || action == "fill") {
            std::string txt = args.value("text", "");
            bool clear_prev = args.value("clear", true);
            bool press_enter = args.value("press_enter", false);

            scroll_ref_and_update_coords_unlocked(ref, cdp_err);
            const BrowserRefInfo& upd = last_refs_[ref];
            json r;
            ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", upd.cx}, {"y", upd.cy}, {"button", "left"}, {"clickCount", 1}}, r, cdp_err, 3000);
            ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", upd.cx}, {"y", upd.cy}, {"button", "left"}, {"clickCount", 1}}, r, cdp_err, 3000);

            if (clear_prev) {
                std::string clear_js =
                    "(function(){ const el=document.querySelector('[data-moecher-ref=\"" + std::to_string(ref) + "\"]');"
                    "if(!el) return; el.focus();"
                    "if('value' in el){ el.value=''; el.dispatchEvent(new Event('input',{bubbles:true})); }"
                    "else if(el.isContentEditable){ document.execCommand('selectAll',false,null); document.execCommand('delete',false,null); } })();";
                ws_.call("Runtime.evaluate", {{"expression", clear_js}}, r, cdp_err, 3000);
            }
            if (!txt.empty()) {
                ws_.call("Input.insertText", {{"text", txt}}, r, cdp_err, 4000);
            }
            if (press_enter) {
                if (is_outbound_gated_host(current_url_) && (upd.role == "textbox" || upd.tag == "textarea" || upd.tag == "div") &&
                    !is_trusted_self_target_unlocked(current_url_, current_title_)) {
                    std::string qmsg = moecher::platform::enqueue_outbound_oauth_action({
                        {"provider", "browser_session"},
                        {"action_type", "browser_submit"},
                        {"target_url", current_url_},
                        {"title", current_title_},
                        {"content", txt}
                    }, run_id, agent_id, agent_title);
                    lk.unlock();
                    notify_mobile_gateway_event("approval_queued", "Browser Message Awaiting Approval",
                        (current_title_.empty() ? current_url_ : current_title_) + "\n" + txt.substr(0, 220));
                    return "🔒 Typed draft into compose box on " + current_url_ +
                           " and queued final Enter/Send into Approval Queue for user confirmation!\n" + qmsg;
                }
                send_special_key_unlocked("Enter", cdp_err);
                std::this_thread::sleep_for(std::chrono::milliseconds(550));
            }
            cached_frame_ms_ = 0;
            return build_snapshot_report_unlocked();
        }

        return "Error: Unsupported browser_action '" + action + "'. Supported: navigate, snapshot, click, type, scroll, wait, request_user_takeover.";
    }

    BrowserCommitOutcome commit_approved_item(const json& qitem) {
        BrowserCommitOutcome out;
        std::string target_url = trim_copy(qitem.value("target_url", ""));
        std::string title = trim_copy(qitem.value("title", ""));
        std::string content = qitem.value("content", "");
        std::string act_type = qitem.value("action_type", "post_comment");

        if (target_url.empty()) {
            out.error = "Target URL is empty — set the target thread/chat URL before posting via Browser.";
            return out;
        }
        if (target_url.find("://") == std::string::npos) target_url = "https://" + target_url;

        std::string ssrf_err;
        if (!is_url_allowed_for_agent(target_url, ssrf_err)) {
            out.error = "Blocked target_url: " + ssrf_err;
            return out;
        }

        std::unique_lock<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        std::string err;
        if (!running_) {
            if (!launch_unlocked(true, target_url, err)) {
                out.error = "Could not launch Agent Browser: " + err;
                return out;
            }
        } else if (current_url_ != target_url) {
            if (!navigate_unlocked(target_url, err)) {
                out.error = "Navigation failed: " + err;
                return out;
            }
        }
        if (!ensure_cdp_attached_unlocked(err)) {
            out.error = "CDP connection failed: " + err;
            return out;
        }

        json snap = evaluate_dom_snapshot_unlocked(err);
        if (snap.value("verification_gate", false) || snap.value("login_detected", false)) {
            takeover_active_ = true;
            takeover_reason_ = "Please sign in to " + target_url + " once inside Minnie's 🌐 Browser tab, then click Approve & Post again.";
            out.needs_login_takeover = true;
            out.error = takeover_reason_;
            return out;
        }

        // Locate primary compose box (textarea / contenteditable / textbox) and submit button
        json fill_arg = {{"title", title}, {"content", content}, {"actType", act_type}};
        std::string fill_js =
            "(function(cfg){"
            "  const vis = (el)=>{ if(!el) return false; const r=el.getBoundingClientRect(); const st=getComputedStyle(el); return r.width>16 && r.height>12 && st.visibility!=='hidden' && st.display!=='none'; };"
            "  if(cfg.actType==='submit_post' && cfg.title){"
            "    const tInps = Array.from(document.querySelectorAll('input[name*=\"title\" i], textarea[name*=\"title\" i], input[placeholder*=\"title\" i], textarea[placeholder*=\"title\" i]')).filter(vis);"
            "    if(tInps[0]){ tInps[0].focus(); tInps[0].value = cfg.title; tInps[0].dispatchEvent(new Event('input',{bubbles:true})); }"
            "  }"
            "  const boxes = Array.from(document.querySelectorAll('textarea, [contenteditable=\"true\"], [role=\"textbox\"], input[type=\"text\"]')).filter(el => {"
            "    if(!vis(el)) return false;"
            "    const ph = ((el.getAttribute('placeholder')||'') + ' ' + (el.getAttribute('aria-label')||'')).toLowerCase();"
            "    if(ph.includes('search') || ph.includes('filter')) return false;"
            "    return true;"
            "  });"
            "  if(!boxes.length) return JSON.stringify({ok:false, reason:'No visible compose input/comment box found on page — open the 🌐 Browser tab to inspect or sign in.'});"
            "  const box = boxes[boxes.length - 1];"
            "  box.scrollIntoView({block:'center'});"
            "  const br = box.getBoundingClientRect();"
            "  return JSON.stringify({ok:true, bx: br.left + br.width/2, by: br.top + br.height/2, isCE: !!box.isContentEditable, existing: (box.value || box.innerText || '').trim()});"
            "})(" + fill_arg.dump() + ");";

        json eval_res;
        if (!ws_.call("Runtime.evaluate", {{"expression", fill_js}, {"returnByValue", true}}, eval_res, err, 6000)) {
            out.error = "Browser compose evaluation failed: " + err;
            return out;
        }
        json box_info;
        try {
            box_info = json::parse(eval_res.value("result", json::object()).value("value", "{}"));
        } catch (...) {}

        if (!box_info.value("ok", false)) {
            takeover_active_ = true;
            takeover_reason_ = box_info.value("reason", "Open 🌐 Browser tab to sign in or focus compose box.");
            out.needs_login_takeover = true;
            out.error = takeover_reason_;
            return out;
        }

        double bx = box_info.value("bx", 400.0);
        double by = box_info.value("by", 400.0);
        json r;
        ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", bx}, {"y", by}, {"button", "left"}, {"clickCount", 1}}, r, err, 3000);
        ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", bx}, {"y", by}, {"button", "left"}, {"clickCount", 1}}, r, err, 3000);

        if (trim_copy(box_info.value("existing", "")) != trim_copy(content)) {
            ws_.call("Runtime.evaluate", {
                {"expression", "(function(){ const a=document.activeElement; if(!a) return; if('value' in a){a.value=''; a.dispatchEvent(new Event('input',{bubbles:true}));} else if(a.isContentEditable){document.execCommand('selectAll',false,null);document.execCommand('delete',false,null);} })();"}
            }, r, err, 3000);
            ws_.call("Input.insertText", {{"text", content}}, r, err, 5000);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));

        // Locate & click Submit/Send/Comment/Post button (or press Enter for WhatsApp/Teams chat inputs)
        std::string sub_js =
            "(function(){"
            "  const vis = (el)=>{ if(!el) return false; const r=el.getBoundingClientRect(); const st=getComputedStyle(el); return r.width>12 && r.height>12 && st.visibility!=='hidden' && st.display!=='none' && !el.disabled; };"
            "  const btns = Array.from(document.querySelectorAll('button, input[type=\"submit\"], [role=\"button\"]')).filter(vis);"
            "  const re = /\\b(post|comment|reply|send|submit|publish|tweet)\\b/i;"
            "  for(const b of btns){"
            "    const lbl = ((b.innerText||'') + ' ' + (b.value||'') + ' ' + (b.getAttribute('aria-label')||'') + ' ' + (b.getAttribute('data-testid')||'')).trim();"
            "    if(re.test(lbl) && !/cancel|discard|close/i.test(lbl)){"
            "      b.scrollIntoView({block:'center'});"
            "      const r = b.getBoundingClientRect();"
            "      return JSON.stringify({found:true, x:r.left+r.width/2, y:r.top+r.height/2, label:lbl});"
            "    }"
            "  }"
            "  return JSON.stringify({found:false});"
            "})();";
        json sub_res;
        bool clicked_btn = false;
        if (ws_.call("Runtime.evaluate", {{"expression", sub_js}, {"returnByValue", true}}, sub_res, err, 4000)) {
            try {
                json sb = json::parse(sub_res.value("result", json::object()).value("value", "{}"));
                if (sb.value("found", false)) {
                    double sx = sb.value("x", 0.0), sy = sb.value("y", 0.0);
                    ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", sx}, {"y", sy}, {"button", "left"}, {"clickCount", 1}}, r, err, 3000);
                    ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", sx}, {"y", sy}, {"button", "left"}, {"clickCount", 1}}, r, err, 3000);
                    clicked_btn = true;
                }
            } catch (...) {}
        }
        if (!clicked_btn && (target_url.find("web.whatsapp.com") != std::string::npos || target_url.find("teams.") != std::string::npos ||
                             target_url.find("discord.com") != std::string::npos || target_url.find("slack.com") != std::string::npos)) {
            send_special_key_unlocked("Enter", err);
            clicked_btn = true;
        }
        cached_frame_ms_ = 0;
        if (!clicked_btn) {
            takeover_active_ = true;
            takeover_reason_ = "Draft filled on " + target_url + " — click Send/Post inside 🌐 Browser tab to confirm.";
            out.needs_login_takeover = true;
            out.error = takeover_reason_;
            return out;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        out.ok = true;
        out.remote_url = current_url_.empty() ? target_url : current_url_;
        return out;
    }

    // Helper for WhatsApp Web outbound alert to user's own allowlisted self-chat / contact
    bool send_whatsapp_web_message(const std::string& allowed_contact, const std::string& text, std::string& err_out) {
        if (trim_copy(allowed_contact).empty()) {
            err_out = "WhatsApp Web allowed self-chat/contact name is not configured.";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        refresh_process_alive_unlocked();
        if (!running_) {
            if (!launch_unlocked(true, "https://web.whatsapp.com/", err_out)) return false;
        } else if (current_url_.find("web.whatsapp.com") == std::string::npos) {
            if (!navigate_unlocked("https://web.whatsapp.com/", err_out)) return false;
        }
        if (!ensure_cdp_attached_unlocked(err_out)) return false;

        json snap = evaluate_dom_snapshot_unlocked(err_out);
        if (snap.value("login_detected", false)) {
            takeover_active_ = true;
            takeover_reason_ = "Scan the WhatsApp Web QR code once inside Minnie's 🌐 Browser tab to link WhatsApp notifications.";
            err_out = takeover_reason_;
            return false;
        }

        json arg = {{"contact", trim_copy(allowed_contact)}};
        std::string find_chat_js =
            "(function(cfg){"
            "  const target = cfg.contact.toLowerCase();"
            "  const spans = Array.from(document.querySelectorAll('span[title], div[role=\"listitem\"] span'));"
            "  for(const sp of spans){"
            "    const t = ((sp.getAttribute('title')||sp.innerText||'')).trim().toLowerCase();"
            "    if(t && (t === target || t.includes(target))){"
            "      const r = sp.getBoundingClientRect();"
            "      if(r.width>8 && r.height>8) return JSON.stringify({found:true, x:r.left+r.width/2, y:r.top+r.height/2});"
            "    }"
            "  }"
            "  return JSON.stringify({found:false});"
            "})(" + arg.dump() + ");";
        json find_res, r;
        if (ws_.call("Runtime.evaluate", {{"expression", find_chat_js}, {"returnByValue", true}}, find_res, err_out, 5000)) {
            try {
                json fc = json::parse(find_res.value("result", json::object()).value("value", "{}"));
                if (fc.value("found", false)) {
                    double cx = fc.value("x", 150.0), cy = fc.value("y", 220.0);
                    ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", cx}, {"y", cy}, {"button", "left"}, {"clickCount", 1}}, r, err_out, 3000);
                    ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", cx}, {"y", cy}, {"button", "left"}, {"clickCount", 1}}, r, err_out, 3000);
                    std::this_thread::sleep_for(std::chrono::milliseconds(450));
                }
            } catch (...) {}
        }

        std::string box_js =
            "(function(){"
            "  const boxes = Array.from(document.querySelectorAll('footer [contenteditable=\"true\"], [data-tab][contenteditable=\"true\"]'));"
            "  if(!boxes.length) return JSON.stringify({ok:false});"
            "  const b = boxes[boxes.length-1]; const r = b.getBoundingClientRect();"
            "  return JSON.stringify({ok:true, x:r.left+r.width/2, y:r.top+r.height/2});"
            "})();";
        json bres;
        if (!ws_.call("Runtime.evaluate", {{"expression", box_js}, {"returnByValue", true}}, bres, err_out, 4000)) return false;
        json bi;
        try { bi = json::parse(bres.value("result", json::object()).value("value", "{}")); } catch (...) {}
        if (!bi.value("ok", false)) {
            err_out = "WhatsApp Web compose input not open — select your '" + allowed_contact + "' chat once in 🌐 Browser.";
            return false;
        }
        double bx = bi.value("x", 600.0), by = bi.value("y", 740.0);
        ws_.call("Input.dispatchMouseEvent", {{"type", "mousePressed"}, {"x", bx}, {"y", by}, {"button", "left"}, {"clickCount", 1}}, r, err_out, 3000);
        ws_.call("Input.dispatchMouseEvent", {{"type", "mouseReleased"}, {"x", bx}, {"y", by}, {"button", "left"}, {"clickCount", 1}}, r, err_out, 3000);
        ws_.call("Input.insertText", {{"text", text}}, r, err_out, 4000);
        send_special_key_unlocked("Enter", err_out);
        cached_frame_ms_ = 0;
        return true;
    }

private:
    std::mutex mu_;
    bool running_ = false;
    bool headless_ = true;
    int cdp_port_ = 0;
    std::string browser_exe_;
    std::string current_url_;
    std::string current_title_;
    bool takeover_active_ = false;
    std::string takeover_reason_;
    bool last_login_detected_ = false;
    bool last_verification_gate_ = false;
    int viewport_w_ = 1280;
    int viewport_h_ = 800;
    std::string cached_jpeg_b64_;
    int64_t cached_frame_ms_ = 0;
    CdpWsClient ws_;
    std::unordered_map<int, BrowserRefInfo> last_refs_;

#if defined(_WIN32) || defined(_WIN64)
    HANDLE proc_handle_ = nullptr;
    DWORD proc_pid_ = 0;
#else
    pid_t proc_pid_ = -1;
#endif

    json load_trusted_targets_unlocked() {
        json doc;
        if (load_json_disk(ensure_subdir("gateway") / "browser_trusted_targets.json", doc) && doc.contains("targets") && doc["targets"].is_array()) {
            return doc["targets"];
        }
        return json::array();
    }

    bool is_trusted_self_target_unlocked(const std::string& url, const std::string& title) {
        json targets = load_trusted_targets_unlocked();
        std::string hay = to_lower_str(url + " " + title);
        for (const auto& t : targets) {
            if (!t.is_string()) continue;
            std::string needle = to_lower_str(trim_copy(t.get<std::string>()));
            if (!needle.empty() && hay.find(needle) != std::string::npos) return true;
        }
        return false;
    }

    void refresh_process_alive_unlocked() {
        if (!running_) return;
#if defined(_WIN32) || defined(_WIN64)
        if (proc_handle_) {
            DWORD code = 0;
            if (GetExitCodeProcess(proc_handle_, &code) && code != STILL_ACTIVE) {
                CloseHandle(proc_handle_);
                proc_handle_ = nullptr;
                proc_pid_ = 0;
                running_ = false;
                ws_.disconnect();
            }
        }
#else
        if (proc_pid_ > 0) {
            int st = 0;
            pid_t w = waitpid(proc_pid_, &st, WNOHANG);
            if (w == proc_pid_) {
                proc_pid_ = -1;
                running_ = false;
                ws_.disconnect();
            }
        }
#endif
    }

    void stop_unlocked() {
        ws_.disconnect();
#if defined(_WIN32) || defined(_WIN64)
        if (proc_handle_) {
            TerminateProcess(proc_handle_, 0);
            WaitForSingleObject(proc_handle_, 1500);
            CloseHandle(proc_handle_);
            proc_handle_ = nullptr;
            proc_pid_ = 0;
        }
#else
        if (proc_pid_ > 0) {
            kill(proc_pid_, SIGTERM);
            usleep(200000);
            waitpid(proc_pid_, nullptr, WNOHANG);
            proc_pid_ = -1;
        }
#endif
        running_ = false;
        cached_jpeg_b64_.clear();
        cached_frame_ms_ = 0;
    }

    bool launch_unlocked(bool headless, const std::string& initial_url, std::string& err_out) {
        browser_exe_ = find_chromium_binary();
        if (browser_exe_.empty()) {
            err_out = "No local Microsoft Edge or Google Chrome installation found.";
            return false;
        }
        cdp_port_ = pick_free_loopback_port();
        std::string prof = get_persistent_browser_profile_dir().string();
        std::string start_u = initial_url.empty() ? "about:blank" : initial_url;

        std::vector<std::string> flags = {
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=" + std::to_string(cdp_port_),
            "--remote-allow-origins=http://127.0.0.1*",
            "--proxy-bypass-list=<-loopback>",
            "--user-data-dir=" + prof,
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-blink-features=AutomationControlled",
            "--disable-infobars",
            "--disable-dev-shm-usage",
            "--window-size=" + std::to_string(viewport_w_) + "," + std::to_string(viewport_h_)
        };
        if (headless) {
            flags.push_back("--headless=new");
            flags.push_back("--disable-gpu");
        }
        flags.push_back("about:blank");

#if defined(_WIN32) || defined(_WIN64)
        std::ostringstream cmd;
        cmd << "\"" << browser_exe_ << "\"";
        for (const auto& f : flags) cmd << " \"" << f << "\"";
        std::string cmd_str = cmd.str();
        std::vector<char> mutable_cmd(cmd_str.begin(), cmd_str.end());
        mutable_cmd.push_back('\0');

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        DWORD cflags = CREATE_NO_WINDOW;
        if (!headless) cflags = 0;
        if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, cflags, nullptr, nullptr, &si, &pi)) {
            err_out = "CreateProcess failed for Edge/Chrome (Win32 error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        CloseHandle(pi.hThread);
        proc_handle_ = pi.hProcess;
        proc_pid_ = pi.dwProcessId;
#else
        pid_t pid = fork();
        if (pid < 0) {
            err_out = "fork() failed launching browser";
            return false;
        }
        if (pid == 0) {
            std::vector<char*> argv_vec;
            argv_vec.push_back(const_cast<char*>(browser_exe_.c_str()));
            for (auto& f : flags) argv_vec.push_back(const_cast<char*>(f.c_str()));
            argv_vec.push_back(nullptr);
            execvp(browser_exe_.c_str(), argv_vec.data());
            _exit(127);
        }
        proc_pid_ = pid;
#endif

        running_ = true;
        headless_ = headless;
        current_url_ = start_u;

        // Wait up to 6.5s for CDP HTTP endpoint to accept connections
        int64_t deadline = now_ms() + 6500;
        bool ready = false;
        while (now_ms() < deadline) {
            httplib::Client cli("127.0.0.1", cdp_port_);
            cli.set_connection_timeout(1, 0);
            cli.set_read_timeout(1, 0);
            if (auto r = cli.Get("/json/list")) {
                if (r->status == 200) { ready = true; break; }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(130));
        }
        if (!ready) {
            stop_unlocked();
            err_out = "Browser launched but CDP port did not respond within 6.5s (check if another instance locked agent_browser_profile).";
            return false;
        }
        if (!ensure_cdp_attached_unlocked(err_out)) return false;
        if (start_u != "about:blank") {
            return navigate_unlocked(start_u, err_out);
        }
        return true;
    }

    bool ensure_cdp_attached_unlocked(std::string& err_out) {
        if (ws_.is_connected()) return true;
        httplib::Client cli("127.0.0.1", cdp_port_);
        cli.set_connection_timeout(2, 0);
        cli.set_read_timeout(3, 0);
        auto res = cli.Get("/json/list");
        if (!res || res->status != 200) {
            err_out = "Could not query CDP /json/list";
            return false;
        }
        std::string ws_url;
        try {
            json targets = json::parse(res->body);
            if (targets.is_array()) {
                for (const auto& t : targets) {
                    if (t.value("type", "") == "page" && t.contains("webSocketDebuggerUrl")) {
                        ws_url = t["webSocketDebuggerUrl"].get<std::string>();
                        current_url_ = t.value("url", current_url_);
                        current_title_ = t.value("title", current_title_);
                        break;
                    }
                }
            }
        } catch (...) {}

        if (ws_url.empty()) {
            if (auto nr = cli.Put("/json/new?about:blank", "", "text/plain")) {
                try {
                    json nt = json::parse(nr->body);
                    ws_url = nt.value("webSocketDebuggerUrl", "");
                } catch (...) {}
            }
        }
        if (ws_url.empty()) {
            err_out = "No debuggable page target returned by CDP";
            return false;
        }
        if (!ws_.connect_url(ws_url, err_out)) return false;

        json r;
        ws_.call("Page.enable", json::object(), r, err_out, 3000);
        ws_.call("Runtime.enable", json::object(), r, err_out, 3000);
        ws_.call("Emulation.setDeviceMetricsOverride", {
            {"width", viewport_w_},
            {"height", viewport_h_},
            {"deviceScaleFactor", 1},
            {"mobile", false}
        }, r, err_out, 3000);
        return true;
    }

    void wait_for_ready_state_unlocked(int max_wait_ms, bool expect_non_blank = false) {
        int64_t deadline = now_ms() + max_wait_ms;
        std::string err;
        while (now_ms() < deadline) {
            json r;
            if (ws_.call("Runtime.evaluate", {
                    {"expression", "JSON.stringify({rs:document.readyState,href:location.href})"},
                    {"returnByValue", true}
                }, r, err, 1500)) {
                try {
                    json st = json::parse(r.value("result", json::object()).value("value", "{}"));
                    std::string rs = st.value("rs", "");
                    std::string href = st.value("href", "");
                    if ((!expect_non_blank || (href != "about:blank" && !href.empty())) &&
                        (rs == "complete" || rs == "interactive")) {
                        break;
                    }
                } catch (...) {}
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(160));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(350));
    }

    bool navigate_unlocked(const std::string& url, std::string& err_out) {
        if (!ensure_cdp_attached_unlocked(err_out)) return false;
        json r;
        if (!ws_.call("Page.navigate", {{"url", url}}, r, err_out, 12000)) return false;
        current_url_ = url;
        wait_for_ready_state_unlocked(5500, url != "about:blank");
        cached_frame_ms_ = 0;
        return true;
    }

    bool send_special_key_unlocked(const std::string& key, std::string& err_out) {
        json r;
        int vk = 0;
        std::string code = key;
        std::string text;
        if (key == "Enter") { vk = 13; text = "\r"; }
        else if (key == "Backspace") { vk = 8; }
        else if (key == "Tab") { vk = 9; }
        else if (key == "Escape") { vk = 27; }
        else if (key == "ArrowDown") { vk = 40; }
        else if (key == "ArrowUp") { vk = 38; }
        else if (key == "ArrowLeft") { vk = 37; }
        else if (key == "ArrowRight") { vk = 39; }
        else if (key == "Delete") { vk = 46; }
        else if (key.size() == 1) {
            return ws_.call("Input.insertText", {{"text", key}}, r, err_out, 3000);
        }

        json kd = {{"type", "keyDown"}, {"key", key}, {"code", code}};
        if (vk > 0) { kd["windowsVirtualKeyCode"] = vk; kd["nativeVirtualKeyCode"] = vk; }
        if (!text.empty()) kd["text"] = text;
        ws_.call("Input.dispatchKeyEvent", kd, r, err_out, 3000);

        json ku = {{"type", "keyUp"}, {"key", key}, {"code", code}};
        if (vk > 0) { ku["windowsVirtualKeyCode"] = vk; ku["nativeVirtualKeyCode"] = vk; }
        return ws_.call("Input.dispatchKeyEvent", ku, r, err_out, 3000);
    }

    void scroll_ref_and_update_coords_unlocked(int ref, std::string& err_out) {
        std::string js =
            "(function(){ const el=document.querySelector('[data-moecher-ref=\"" + std::to_string(ref) + "\"]');"
            "if(!el) return ''; el.scrollIntoView({block:'center',inline:'center'});"
            "const r=el.getBoundingClientRect(); return JSON.stringify({cx:r.left+r.width/2, cy:r.top+r.height/2}); })();";
        json r;
        if (ws_.call("Runtime.evaluate", {{"expression", js}, {"returnByValue", true}}, r, err_out, 3000)) {
            try {
                std::string v = r.value("result", json::object()).value("value", "");
                if (!v.empty()) {
                    json c = json::parse(v);
                    last_refs_[ref].cx = c.value("cx", last_refs_[ref].cx);
                    last_refs_[ref].cy = c.value("cy", last_refs_[ref].cy);
                }
            } catch (...) {}
        }
    }

    std::string extract_active_draft_text_unlocked() {
        std::string js =
            "(function(){"
            "  const boxes = Array.from(document.querySelectorAll('textarea, [contenteditable=\"true\"], [role=\"textbox\"]'));"
            "  let best='';"
            "  for(const b of boxes){"
            "    const v = (b.value || b.innerText || '').trim();"
            "    if(v.length > best.length) best = v;"
            "  }"
            "  return best.slice(0, 6000);"
            "})();";
        json r;
        std::string err;
        if (ws_.call("Runtime.evaluate", {{"expression", js}, {"returnByValue", true}}, r, err, 3000)) {
            return r.value("result", json::object()).value("value", "");
        }
        return "";
    }

    json evaluate_dom_snapshot_unlocked(std::string& err_out) {
        static const char* kSnapJs = R"JS((function(){
            const vis = (el) => {
                if (!el || !el.getBoundingClientRect) return false;
                const r = el.getBoundingClientRect();
                if (r.width < 6 || r.height < 6) return false;
                const st = window.getComputedStyle(el);
                return st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity || '1') > 0.05;
            };
            const gateEl = document.querySelector('iframe[src*="recaptcha" i], iframe[src*="hcaptcha" i], iframe[src*="challenges.cloudflare.com" i], .cf-turnstile, #challenge-running, #cf-challenge-running');
            const bodyTxt = (document.body && document.body.innerText) ? document.body.innerText : '';
            const titleTxt = document.title || '';
            const verificationGate = Boolean(gateEl) || (/just a moment\.\.\.|verify you are human|checking your browser before accessing/i.test(titleTxt + '\n' + bodyTxt.slice(0, 800)) && bodyTxt.length < 1800);

            const pwEl = Array.from(document.querySelectorAll('input[type="password"]')).some(vis);
            const waQr = Boolean(document.querySelector('canvas[aria-label*="Scan" i], [data-testid="qrcode"]'));
            const loginWall = pwEl || waQr || (/sign in to your account|log in to reddit|log in to x|use whatsapp on your computer/i.test(titleTxt + '\n' + bodyTxt.slice(0, 1500)));

            const sel = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], [contenteditable="true"]';
            const nodes = Array.from(document.querySelectorAll(sel));
            const items = [];
            let nextRef = 1;
            const submitRe = /\b(send|post|comment|reply|publish|submit|tweet)\b/i;

            for (const el of nodes) {
                if (nextRef > 75) break;
                if (!vis(el)) continue;
                const r = el.getBoundingClientRect();
                if (r.bottom < -40 || r.top > window.innerHeight + 600) continue;
                const tag = (el.tagName || '').toLowerCase();
                const type = (el.getAttribute('type') || '').toLowerCase();
                if (type === 'hidden') continue;
                const role = (el.getAttribute('role') || (el.isContentEditable ? 'textbox' : '')).toLowerCase();
                let lbl = (el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.innerText || el.value || el.getAttribute('title') || '').replace(/\s+/g, ' ').trim();
                if (lbl.length > 90) lbl = lbl.slice(0, 87) + '...';
                if (!lbl && tag === 'a') lbl = (el.getAttribute('href') || '').slice(0, 70);
                if (!lbl && tag !== 'input' && tag !== 'textarea' && !el.isContentEditable) continue;

                el.setAttribute('data-moecher-ref', String(nextRef));
                const isActionBtn = (tag === 'button' || role === 'button' || type === 'submit');
                const isSubmitGate = isActionBtn && submitRe.test(lbl) && !/search|filter|cancel|close/i.test(lbl);
                items.push({
                    ref: nextRef,
                    tag,
                    type,
                    role,
                    label: lbl,
                    cx: Math.round(r.left + r.width / 2),
                    cy: Math.round(r.top + r.height / 2),
                    is_submit_gate: isSubmitGate
                });
                nextRef++;
            }

            return JSON.stringify({
                url: location.href,
                title: titleTxt,
                login_detected: loginWall,
                verification_gate: verificationGate,
                elements: items,
                text: bodyTxt.replace(/\n{3,}/g, '\n\n').trim().slice(0, 5500)
            });
        })();)JS";

        json eval_res;
        if (!ws_.call("Runtime.evaluate", {{"expression", kSnapJs}, {"returnByValue", true}}, eval_res, err_out, 7000)) {
            return {{"url", current_url_}, {"title", current_title_}, {"error", err_out}};
        }
        try {
            std::string val = eval_res.value("result", json::object()).value("value", "{}");
            json snap = json::parse(val);
            current_url_ = snap.value("url", current_url_);
            current_title_ = snap.value("title", current_title_);
            last_login_detected_ = snap.value("login_detected", false);
            last_verification_gate_ = snap.value("verification_gate", false);
            last_refs_.clear();
            if (snap.contains("elements") && snap["elements"].is_array()) {
                for (const auto& e : snap["elements"]) {
                    BrowserRefInfo info;
                    info.ref = e.value("ref", 0);
                    info.tag = e.value("tag", "");
                    info.type = e.value("type", "");
                    info.role = e.value("role", "");
                    info.label = e.value("label", "");
                    info.cx = e.value("cx", 0.0);
                    info.cy = e.value("cy", 0.0);
                    info.is_submit_gate = e.value("is_submit_gate", false);
                    if (info.ref > 0) last_refs_[info.ref] = info;
                }
            }
            return snap;
        } catch (const std::exception& e) {
            return {{"url", current_url_}, {"title", current_title_}, {"error", e.what()}};
        }
    }

    std::string format_snapshot_json_unlocked(const json& snap) {
        std::ostringstream out;
        out << "URL: " << snap.value("url", current_url_) << "\n"
            << "Title: " << snap.value("title", current_title_) << "\n";
        if (snap.value("login_detected", false)) {
            out << "[AUTH NOTICE: A login / SSO / QR sign-in screen is visible. Call browser_action(action='request_user_takeover', reason='Please sign in once in Minnie\\'s Browser tab') so the user can authenticate directly in the persistent browser profile.]\n";
        }
        out << "\nInteractive Elements (pass `ref` integer to click/type):\n";
        auto els = snap.value("elements", json::array());
        if (!els.is_array() || els.empty()) {
            out << "  (no visible interactive elements in viewport)\n";
        } else {
            for (const auto& e : els) {
                out << "  [" << e.value("ref", 0) << "] <" << e.value("tag", "el");
                std::string tp = e.value("type", "");
                std::string rl = e.value("role", "");
                if (!tp.empty()) out << " type=\"" << tp << "\"";
                if (!rl.empty()) out << " role=\"" << rl << "\"";
                out << "> \"" << e.value("label", "") << "\"";
                if (e.value("is_submit_gate", false)) out << " [APPROVAL-GATED SUBMIT]";
                out << "\n";
            }
        }
        std::string txt = snap.value("text", "");
        if (!txt.empty()) {
            out << "\nVisible Page Text:\n" << txt << "\n";
        }
        return out.str();
    }

    std::string build_snapshot_report_unlocked() {
        std::string err;
        json snap = evaluate_dom_snapshot_unlocked(err);
        if (snap.value("verification_gate", false)) {
            takeover_active_ = true;
            takeover_reason_ = "Verification challenge detected on " + current_url_;
            return "BLOCKED: Site presented a verification challenge on " + current_url_ +
                   ". Automated actions stopped — ask the user to view Minnie's 🌐 Browser tab directly.";
        }
        return format_snapshot_json_unlocked(snap);
    }
};

} // anonymous namespace (Part 1)

namespace {

// ── 5.2 Tier 1: Fast mtime-Cached BM25 Episodic Search over sessions/*.json ───
struct IndexedSessionDoc {
    std::string id;
    std::string title;
    int64_t updated_at = 0;
    std::filesystem::file_time_type mtime{};
    std::string combined_text;
    std::unordered_map<std::string, int> term_freqs;
    int total_terms = 0;
};

std::vector<std::string> tokenize_bm25(const std::string& text) {
    static const std::set<std::string> kStop = {
        "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
        "were", "you", "your", "can", "will", "not", "but", "what", "when", "how",
        "into", "about", "just", "like", "use", "using"
    };
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2 && kStop.find(cur) == kStop.end()) out.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 2 && kStop.find(cur) == kStop.end()) out.push_back(cur);
    return out;
}

std::string extract_session_searchable_text(const json& sdoc, std::string& title_out, int64_t& updated_out) {
    title_out = sdoc.value("title", "Saved Chat");
    updated_out = sdoc.value("updatedAt", sdoc.value("updated_at", int64_t(0)));
    std::ostringstream oss;
    oss << title_out << "\n";
    if (sdoc.contains("chatHistory") && sdoc["chatHistory"].is_array()) {
        for (const auto& m : sdoc["chatHistory"]) {
            if (!m.is_object()) continue;
            std::string role = m.value("role", "");
            if (role != "user" && role != "assistant") continue;
            std::string c;
            if (m.contains("content") && m["content"].is_string()) c = m["content"].get<std::string>();
            if (!c.empty()) oss << "[" << role << "] " << c.substr(0, 6000) << "\n";
        }
    } else if (sdoc.contains("savedTurns") && sdoc["savedTurns"].is_array()) {
        for (const auto& t : sdoc["savedTurns"]) {
            if (!t.is_object()) continue;
            std::string u = t.value("userText", "");
            std::string a = t.value("assistant", json::object()).value("content", "");
            if (!u.empty()) oss << "[user] " << u.substr(0, 4000) << "\n";
            if (!a.empty()) oss << "[assistant] " << a.substr(0, 6000) << "\n";
        }
    }
    return oss.str();
}

class SessionBm25Searcher {
public:
    static SessionBm25Searcher& instance() {
        static SessionBm25Searcher inst;
        return inst;
    }

    json search(const std::string& query, int limit, const std::string& exclude_session_id = "") {
        auto qterms = tokenize_bm25(query);
        if (qterms.empty()) return json::array();

        std::lock_guard<std::mutex> lk(mu_);
        refresh_index_unlocked();
        if (docs_.empty()) return json::array();

        const double N = static_cast<double>(docs_.size());
        double avgdl = 0.0;
        for (const auto& kv : docs_) avgdl += kv.second.total_terms;
        avgdl = std::max(1.0, avgdl / N);

        std::unordered_map<std::string, int> df;
        for (const auto& qt : qterms) {
            int cnt = 0;
            for (const auto& kv : docs_) {
                if (kv.second.term_freqs.count(qt)) cnt++;
            }
            df[qt] = cnt;
        }

        struct Scored {
            double score;
            const IndexedSessionDoc* doc;
        };
        std::vector<Scored> scored;
        const double k1 = 1.5;
        const double b = 0.75;

        for (const auto& kv : docs_) {
            if (!exclude_session_id.empty() && kv.first == exclude_session_id) continue;
            const auto& d = kv.second;
            double s = 0.0;
            for (const auto& qt : qterms) {
                auto it = d.term_freqs.find(qt);
                if (it == d.term_freqs.end()) continue;
                double tf = static_cast<double>(it->second);
                double n_q = static_cast<double>(df[qt]);
                double idf = std::log(1.0 + (N - n_q + 0.5) / (n_q + 0.5));
                double denom = tf + k1 * (1.0 - b + b * (static_cast<double>(d.total_terms) / avgdl));
                s += idf * ((tf * (k1 + 1.0)) / std::max(1e-6, denom));
            }
            // Boost exact substring match in title or text
            std::string low_q = to_lower_str(trim_copy(query));
            if (low_q.size() >= 3) {
                if (to_lower_str(d.title).find(low_q) != std::string::npos) s += 3.5;
                if (to_lower_str(d.combined_text).find(low_q) != std::string::npos) s += 2.0;
            }
            if (s > 0.0) scored.push_back({s, &d});
        }

        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
            if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
            return a.doc->updated_at > b.doc->updated_at;
        });

        int cap = std::clamp(limit, 1, 15);
        json arr = json::array();
        for (int i = 0; i < static_cast<int>(scored.size()) && i < cap; ++i) {
            const auto* d = scored[i].doc;
            arr.push_back({
                {"session_id", d->id},
                {"title", d->title},
                {"updated_at", d->updated_at},
                {"score", std::round(scored[i].score * 100.0) / 100.0},
                {"snippet", build_match_snippet(d->combined_text, qterms)}
            });
        }
        return arr;
    }

private:
    std::mutex mu_;
    std::unordered_map<std::string, IndexedSessionDoc> docs_;

    static std::string build_match_snippet(const std::string& text, const std::vector<std::string>& qterms) {
        std::string low = to_lower_str(text);
        size_t best_pos = std::string::npos;
        for (const auto& qt : qterms) {
            size_t p = low.find(qt);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos == std::string::npos) best_pos = 0;
        size_t start = (best_pos > 160) ? (best_pos - 160) : 0;
        std::string sub = text.substr(start, 460);
        for (char& c : sub) {
            if (c == '\r') c = ' ';
        }
        return (start > 0 ? "..." : "") + trim_copy(sub) + (start + 460 < text.size() ? "..." : "");
    }

    void refresh_index_unlocked() {
        std::error_code ec;
        std::filesystem::path sdir("sessions");
        if (!std::filesystem::exists(sdir, ec)) {
            docs_.clear();
            return;
        }
        std::set<std::string> seen;
        for (const auto& entry : std::filesystem::directory_iterator(sdir, ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            std::string sid = entry.path().stem().string();
            seen.insert(sid);
            auto mt = std::filesystem::last_write_time(entry.path(), ec);
            auto ex = docs_.find(sid);
            if (ex != docs_.end() && ex->second.mtime == mt) continue;

            json sdoc;
            if (!load_json_disk(entry.path(), sdoc) || !sdoc.is_object()) continue;
            IndexedSessionDoc idoc;
            idoc.id = sid;
            idoc.mtime = mt;
            idoc.combined_text = extract_session_searchable_text(sdoc, idoc.title, idoc.updated_at);
            auto toks = tokenize_bm25(idoc.combined_text);
            idoc.total_terms = static_cast<int>(toks.size());
            for (const auto& t : toks) idoc.term_freqs[t]++;
            docs_[sid] = std::move(idoc);
        }
        for (auto it = docs_.begin(); it != docs_.end();) {
            if (seen.find(it->first) == seen.end()) it = docs_.erase(it);
            else ++it;
        }
    }
};

// ── 5.2 Tier 2: Distilled Global Memory Manager ───────────────────────────────
class GlobalMemoryManager {
public:
    static GlobalMemoryManager& instance() {
        static GlobalMemoryManager inst;
        return inst;
    }

    std::filesystem::path memory_file() const {
        return ensure_subdir("memory") / "global_memory.json";
    }

    json get_doc() {
        std::lock_guard<std::mutex> lk(mu_);
        return load_or_default_unlocked();
    }

    json update_config(const json& patch) {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        if (patch.contains("enabled") && patch["enabled"].is_boolean()) doc["enabled"] = patch["enabled"];
        if (patch.contains("auto_distill_idle") && patch["auto_distill_idle"].is_boolean()) doc["auto_distill_idle"] = patch["auto_distill_idle"];
        save_json_disk_atomic(memory_file(), doc);
        return doc;
    }

    json add_fact(const std::string& category, const std::string& fact_txt, bool pinned = false,
                  const std::string& src_id = "", const std::string& src_title = "") {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        std::string clean = trim_copy(fact_txt);
        if (clean.empty()) return doc;
        json item = {
            {"id", gen_short_id("mem")},
            {"category", normalize_cat(category)},
            {"fact", clean},
            {"enabled", true},
            {"pinned", pinned},
            {"source_session_id", src_id},
            {"source_session_title", src_title},
            {"updated_at", now_ms()}
        };
        doc["facts"].push_back(item);
        save_json_disk_atomic(memory_file(), doc);
        return item;
    }

    bool edit_fact(const std::string& id, const json& patch, json& out_item) {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        for (auto& f : doc["facts"]) {
            if (f.value("id", "") == id) {
                if (patch.contains("fact") && patch["fact"].is_string()) f["fact"] = trim_copy(patch["fact"].get<std::string>());
                if (patch.contains("category") && patch["category"].is_string()) f["category"] = normalize_cat(patch["category"].get<std::string>());
                if (patch.contains("enabled") && patch["enabled"].is_boolean()) f["enabled"] = patch["enabled"];
                if (patch.contains("pinned") && patch["pinned"].is_boolean()) f["pinned"] = patch["pinned"];
                f["updated_at"] = now_ms();
                out_item = f;
                save_json_disk_atomic(memory_file(), doc);
                return true;
            }
        }
        return false;
    }

    bool delete_fact(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        auto& arr = doc["facts"];
        for (size_t i = 0; i < arr.size(); ++i) {
            if (arr[i].value("id", "") == id) {
                arr.erase(arr.begin() + static_cast<std::ptrdiff_t>(i));
                save_json_disk_atomic(memory_file(), doc);
                return true;
            }
        }
        return false;
    }

    std::string build_prompt_block() {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        if (!doc.value("enabled", true)) return "";
        const auto& facts = doc["facts"];
        if (!facts.is_array() || facts.empty()) return "";

        std::vector<json> active;
        for (const auto& f : facts) {
            if (f.is_object() && f.value("enabled", true) && !trim_copy(f.value("fact", "")).empty()) {
                active.push_back(f);
            }
        }
        if (active.empty()) return "";

        std::sort(active.begin(), active.end(), [](const json& a, const json& b) {
            bool pa = a.value("pinned", false), pb = b.value("pinned", false);
            if (pa != pb) return pa > pb;
            return a.value("updated_at", int64_t(0)) > b.value("updated_at", int64_t(0));
        });

        std::ostringstream oss;
        oss << "\n\n## Distilled Global Memory (Persistent User & Project Context):\n";
        size_t total_chars = 0;
        for (const auto& f : active) {
            std::string line = "- [" + f.value("category", "general") + "] " + f.value("fact", "") + "\n";
            if (total_chars + line.size() > 1900) break;
            oss << line;
            total_chars += line.size();
        }
        return oss.str();
    }

    int count_undistilled_sessions() {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_or_default_unlocked();
        json dist = doc.value("distilled_sessions", json::object());
        int cnt = 0;
        std::error_code ec;
        if (!std::filesystem::exists("sessions", ec)) return 0;
        for (const auto& entry : std::filesystem::directory_iterator("sessions", ec)) {
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
            std::string sid = entry.path().stem().string();
            int64_t f_ms = static_cast<int64_t>(std::filesystem::last_write_time(entry.path(), ec).time_since_epoch().count());
            if (!dist.contains(sid) || dist[sid].get<int64_t>() != f_ms) cnt++;
        }
        return cnt;
    }

    json distill_from_saved_chats(int server_port, int max_sessions = 5, bool require_idle_gpu = false) {
        if (require_idle_gpu && (moecher::platform::g_engine_any_busy.load() || moecher::platform::g_active_interactive_streams.load() > 0)) {
            return {{"ok", false}, {"skipped_busy", true}, {"error", "GPU is busy"}};
        }

        struct PendingSess {
            std::string id;
            std::string title;
            int64_t stamp = 0;
            int64_t updated_at = 0;
            std::string transcript;
        };
        std::vector<PendingSess> candidates;
        json existing_facts;
        {
            std::lock_guard<std::mutex> lk(mu_);
            json doc = load_or_default_unlocked();
            existing_facts = doc.value("facts", json::array());
            json dist = doc.value("distilled_sessions", json::object());

            std::error_code ec;
            if (std::filesystem::exists("sessions", ec)) {
                for (const auto& entry : std::filesystem::directory_iterator("sessions", ec)) {
                    if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
                    std::string sid = entry.path().stem().string();
                    int64_t f_stamp = static_cast<int64_t>(std::filesystem::last_write_time(entry.path(), ec).time_since_epoch().count());
                    if (dist.contains(sid) && dist[sid].is_number_integer() && dist[sid].get<int64_t>() == f_stamp) continue;

                    json sdoc;
                    if (!load_json_disk(entry.path(), sdoc) || !sdoc.is_object()) continue;
                    if (sdoc.value("status", "completed") == "in_progress") continue;
                    PendingSess ps;
                    ps.id = sid;
                    ps.stamp = f_stamp;
                    ps.transcript = extract_session_searchable_text(sdoc, ps.title, ps.updated_at);
                    if (ps.transcript.size() < 40) continue;
                    candidates.push_back(std::move(ps));
                }
            }
        }

        if (candidates.empty()) {
            return {{"ok", true}, {"processed_sessions", 0}, {"added_facts", 0}, {"note", "All saved chats are already distilled."}};
        }

        std::sort(candidates.begin(), candidates.end(), [](const PendingSess& a, const PendingSess& b) {
            return a.updated_at > b.updated_at;
        });
        if (static_cast<int>(candidates.size()) > max_sessions) {
            candidates.resize(static_cast<size_t>(max_sessions));
        }

        int added_count = 0;
        int processed_count = 0;

        for (const auto& ps : candidates) {
            if (require_idle_gpu && moecher::platform::g_engine_any_busy.load()) break;

            std::vector<std::pair<std::string, std::string>> extracted;
            bool llm_ok = false;

            if (server_port > 0 && !moecher::platform::g_engine_any_busy.load()) {
                std::ostringstream prompt;
                prompt << "Distill 0 to 4 durable, high-value facts about the USER, their hardware/OS, active projects, preferences, or explicit corrections/lessons from this saved chat transcript.\n"
                       << "Rules:\n"
                       << "- Ignore transient one-off questions or generic coding trivia.\n"
                       << "- Output STRICTLY a JSON array of objects: [{\"category\": \"user_profile\"|\"projects\"|\"preferences\"|\"lessons\", \"fact\": \"concise standalone 1-sentence fact\"}].\n"
                       << "- Output `[]` if there are no durable facts worth remembering across future sessions.\n\n"
                       << "Chat Title: " << ps.title << "\n"
                       << "Transcript Excerpt:\n" << ps.transcript.substr(0, 5500);

                httplib::Client cli("127.0.0.1", server_port);
                cli.set_connection_timeout(3, 0);
                cli.set_read_timeout(90, 0);
                httplib::Headers hdrs = {
                    {"X-Moecher-CSRF", moecher::tooling::get_or_init_csrf_token()},
                    {"X-Moecher-Background-Job", "1"},
                    {"Content-Type", "application/json"}
                };
                if (!moecher::tooling::g_server_api_key.empty()) {
                    hdrs.emplace("Authorization", "Bearer " + moecher::tooling::g_server_api_key);
                }
                json req_b = {
                    {"messages", json::array({
                        {{"role", "system"}, {"content", "You are a precise memory-compaction engine that outputs strictly valid JSON arrays."}},
                        {{"role", "user"}, {"content", prompt.str()}}
                    })},
                    {"stream", false},
                    {"enable_thinking", false},
                    {"reasoning_effort", "none"},
                    {"temperature", 0.1},
                    {"max_tokens", 700},
                    {"tools", json::array()}
                };
                if (auto res = cli.Post("/v1/chat/completions", hdrs, req_b.dump(-1, ' ', false, json::error_handler_t::replace), "application/json")) {
                    if (res->status == 200) {
                        try {
                            json rj = json::parse(res->body);
                            std::string content = rj["choices"][0]["message"].value("content", "");
                            size_t lb = content.find('[');
                            size_t rb = content.rfind(']');
                            if (lb != std::string::npos && rb != std::string::npos && rb >= lb) {
                                json arr = json::parse(content.substr(lb, rb - lb + 1));
                                if (arr.is_array()) {
                                    llm_ok = true;
                                    for (const auto& item : arr) {
                                        if (!item.is_object()) continue;
                                        std::string cat = normalize_cat(item.value("category", "projects"));
                                        std::string fct = trim_copy(item.value("fact", ""));
                                        if (fct.size() >= 10) extracted.emplace_back(cat, fct);
                                    }
                                }
                            }
                        } catch (...) {}
                    }
                }
            }

            // Deterministic heuristic fallback when running headless/offline without an active LLM endpoint
            if (!llm_ok) {
                extracted = heuristic_extract_durable_facts(ps.transcript);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                json doc = load_or_default_unlocked();
                for (const auto& kv : extracted) {
                    if (is_duplicate_fact(doc["facts"], kv.second)) continue;
                    doc["facts"].push_back({
                        {"id", gen_short_id("mem")},
                        {"category", kv.first},
                        {"fact", kv.second},
                        {"enabled", true},
                        {"pinned", false},
                        {"source_session_id", ps.id},
                        {"source_session_title", ps.title},
                        {"updated_at", now_ms()}
                    });
                    added_count++;
                }
                doc["distilled_sessions"][ps.id] = ps.stamp;
                doc["last_distilled_at"] = now_ms();
                save_json_disk_atomic(memory_file(), doc);
            }
            processed_count++;
        }

        return {
            {"ok", true},
            {"processed_sessions", processed_count},
            {"added_facts", added_count},
            {"memory", get_doc()}
        };
    }

private:
    std::mutex mu_;

    static std::string normalize_cat(const std::string& c) {
        std::string l = to_lower_str(trim_copy(c));
        if (l == "user_profile" || l == "profile" || l == "user" || l == "hardware") return "user_profile";
        if (l == "preferences" || l == "preference" || l == "style") return "preferences";
        if (l == "lessons" || l == "lesson" || l == "correction" || l == "pitfall") return "lessons";
        return "projects";
    }

    static bool is_duplicate_fact(const json& facts_arr, const std::string& candidate) {
        std::string clow = to_lower_str(trim_copy(candidate));
        for (const auto& f : facts_arr) {
            std::string elow = to_lower_str(trim_copy(f.value("fact", "")));
            if (elow == clow) return true;
            if (clow.size() > 24 && (elow.find(clow) != std::string::npos || clow.find(elow) != std::string::npos)) return true;
        }
        return false;
    }

    static std::vector<std::pair<std::string, std::string>> heuristic_extract_durable_facts(const std::string& transcript) {
        std::vector<std::pair<std::string, std::string>> out;
        std::istringstream iss(transcript);
        std::string line;
        while (std::getline(iss, line) && out.size() < 4) {
            if (line.rfind("[user] ", 0) != 0) continue;
            std::string u = trim_copy(line.substr(7));
            std::string low = to_lower_str(u);
            if (u.size() < 15 || u.size() > 260) continue;
            if (low.find("i prefer ") != std::string::npos || low.find("always use ") != std::string::npos || low.find("never ") != std::string::npos) {
                out.emplace_back("preferences", u);
            } else if (low.find("my gpu") != std::string::npos || low.find("my setup") != std::string::npos ||
                       low.find("i use ") != std::string::npos || low.find("16gb") != std::string::npos || low.find("rtx ") != std::string::npos) {
                out.emplace_back("user_profile", u);
            } else if (low.find("working on ") != std::string::npos || low.find("my repo") != std::string::npos || low.find("my project") != std::string::npos) {
                out.emplace_back("projects", u);
            }
        }
        return out;
    }

    json load_or_default_unlocked() const {
        json doc;
        if (load_json_disk(memory_file(), doc) && doc.is_object()) {
            if (!doc.contains("enabled")) doc["enabled"] = true;
            if (!doc.contains("auto_distill_idle")) doc["auto_distill_idle"] = false;
            if (!doc.contains("facts") || !doc["facts"].is_array()) doc["facts"] = json::array();
            if (!doc.contains("distilled_sessions") || !doc["distilled_sessions"].is_object()) doc["distilled_sessions"] = json::object();
            return doc;
        }
        return {
            {"schema", "moecher.memory.v1"},
            {"enabled", true},
            {"auto_distill_idle", false},
            {"last_distilled_at", 0},
            {"distilled_sessions", json::object()},
            {"facts", json::array()}
        };
    }
};

// ── 5.4: Mobile Notifications & Two-Way Messaging Gateway (WhatsApp/Telegram) ─
class MobileGatewayManager {
public:
    static MobileGatewayManager& instance() {
        static MobileGatewayManager inst;
        return inst;
    }

    std::filesystem::path cfg_file() const {
        return ensure_subdir("gateway") / "gateway_config.json";
    }

    json get_public_config() {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_unlocked();
        std::string tok = unprotect_secret_dpapi(doc["telegram"].value("bot_token_enc", ""));
        doc["telegram"]["has_bot_token"] = !tok.empty();
        doc["telegram"].erase("bot_token_enc");
        return doc;
    }

    json save_config(const json& patch) {
        std::lock_guard<std::mutex> lk(mu_);
        json doc = load_unlocked();
        if (patch.contains("telegram") && patch["telegram"].is_object()) {
            const auto& tp = patch["telegram"];
            if (tp.contains("enabled") && tp["enabled"].is_boolean()) doc["telegram"]["enabled"] = tp["enabled"];
            if (tp.contains("allowed_chat_ids") && tp["allowed_chat_ids"].is_string()) doc["telegram"]["allowed_chat_ids"] = trim_copy(tp["allowed_chat_ids"].get<std::string>());
            if (tp.contains("bot_token") && tp["bot_token"].is_string()) {
                std::string bt = trim_copy(tp["bot_token"].get<std::string>());
                if (!bt.empty()) doc["telegram"]["bot_token_enc"] = protect_secret_dpapi(bt);
            }
            if (tp.value("clear_token", false)) doc["telegram"]["bot_token_enc"] = "";
        }
        if (patch.contains("whatsapp") && patch["whatsapp"].is_object()) {
            const auto& wp = patch["whatsapp"];
            if (wp.contains("enabled") && wp["enabled"].is_boolean()) doc["whatsapp"]["enabled"] = wp["enabled"];
            if (wp.contains("allowed_contact") && wp["allowed_contact"].is_string()) doc["whatsapp"]["allowed_contact"] = trim_copy(wp["allowed_contact"].get<std::string>());
        }
        if (patch.contains("events") && patch["events"].is_object()) {
            const auto& ep = patch["events"];
            for (const char* k : {"on_run_complete", "on_approval_queued", "on_browser_takeover"}) {
                if (ep.contains(k) && ep[k].is_boolean()) doc["events"][k] = ep[k];
            }
        }
        save_json_disk_atomic(cfg_file(), doc);
        json pub = doc;
        pub["telegram"]["has_bot_token"] = !unprotect_secret_dpapi(doc["telegram"].value("bot_token_enc", "")).empty();
        pub["telegram"].erase("bot_token_enc");
        return pub;
    }

    json send_outbound(const std::string& channel, const std::string& title, const std::string& message) {
        std::string full_msg = title.empty() ? message : ("🤖 " + title + "\n\n" + message);
        std::string ch = to_lower_str(trim_copy(channel));
        if (ch.empty()) ch = "auto";

        json doc;
        std::string tg_tok;
        std::vector<std::string> tg_chats;
        bool tg_on = false;
        bool wa_on = false;
        std::string wa_contact;
        {
            std::lock_guard<std::mutex> lk(mu_);
            doc = load_unlocked();
            tg_on = doc["telegram"].value("enabled", false);
            tg_tok = unprotect_secret_dpapi(doc["telegram"].value("bot_token_enc", ""));
            tg_chats = split_csv_ids(doc["telegram"].value("allowed_chat_ids", ""));
            wa_on = doc["whatsapp"].value("enabled", false);
            wa_contact = doc["whatsapp"].value("allowed_contact", "");
        }

        int sent_channels = 0;
        std::vector<std::string> errors;

        if ((ch == "auto" && tg_on) || ch == "telegram") {
            if (tg_tok.empty() || tg_chats.empty()) {
                errors.push_back("Telegram bot token or allowed_chat_ids not configured.");
            } else {
                for (const auto& cid : tg_chats) {
                    std::string err;
                    if (telegram_send_message(tg_tok, cid, full_msg, err)) sent_channels++;
                    else errors.push_back("Telegram (" + cid + "): " + err);
                }
            }
        }

        if ((ch == "auto" && wa_on) || ch == "whatsapp") {
            std::string err;
            if (AgentBrowserManager::instance().send_whatsapp_web_message(wa_contact, full_msg, err)) {
                sent_channels++;
            } else {
                errors.push_back("WhatsApp Web: " + err);
            }
        }

        return {
            {"ok", sent_channels > 0},
            {"sent_count", sent_channels},
            {"errors", errors}
        };
    }

    void maybe_notify_event(const std::string& event_kind, const std::string& title, const std::string& message) {
        bool should = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            json doc = load_unlocked();
            bool any_ch = doc["telegram"].value("enabled", false) || doc["whatsapp"].value("enabled", false);
            if (!any_ch) return;
            if (event_kind == "run_complete") should = doc["events"].value("on_run_complete", true);
            else if (event_kind == "approval_queued") should = doc["events"].value("on_approval_queued", true);
            else if (event_kind == "browser_takeover") should = doc["events"].value("on_browser_takeover", true);
        }
        if (should) {
            send_outbound("auto", title, message);
        }
    }

    void poll_telegram_once(int server_port) {
        std::string tg_tok;
        std::vector<std::string> allowed;
        int64_t offset = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            json doc = load_unlocked();
            if (!doc["telegram"].value("enabled", false)) return;
            tg_tok = unprotect_secret_dpapi(doc["telegram"].value("bot_token_enc", ""));
            allowed = split_csv_ids(doc["telegram"].value("allowed_chat_ids", ""));
            offset = doc["telegram"].value("last_update_id", int64_t(0)) + 1;
        }
        if (tg_tok.empty() || allowed.empty()) return;

        std::string resp_body, err;
        std::string path = "/bot" + tg_tok + "/getUpdates?timeout=1&offset=" + std::to_string(offset);
        if (!telegram_http_call("GET", path, "", resp_body, err)) return;

        json rj;
        try { rj = json::parse(resp_body); } catch (...) { return; }
        if (!rj.value("ok", false) || !rj.contains("result") || !rj["result"].is_array()) return;

        int64_t max_uid = offset - 1;
        for (const auto& upd : rj["result"]) {
            int64_t uid = upd.value("update_id", int64_t(0));
            if (uid > max_uid) max_uid = uid;
            if (!upd.contains("message") || !upd["message"].is_object()) continue;
            const auto& msg = upd["message"];
            std::string chat_id;
            if (msg.contains("chat") && msg["chat"].contains("id")) {
                if (msg["chat"]["id"].is_number_integer()) chat_id = std::to_string(msg["chat"]["id"].get<int64_t>());
                else if (msg["chat"]["id"].is_string()) chat_id = msg["chat"]["id"].get<std::string>();
            }
            // Strict allowlist check — ignore unauthorized senders completely!
            if (chat_id.empty() || std::find(allowed.begin(), allowed.end(), chat_id) == allowed.end()) {
                LOG_WARN("[Gateway] Ignored Telegram message from non-allowlisted chat_id=%s", chat_id.c_str());
                continue;
            }
            std::string text = trim_copy(msg.value("text", ""));
            if (text.empty()) continue;

            std::string reply = handle_inbound_command(text, server_port);
            if (!reply.empty()) {
                std::string send_err;
                telegram_send_message(tg_tok, chat_id, reply, send_err);
            }
        }

        if (max_uid >= offset) {
            std::lock_guard<std::mutex> lk(mu_);
            json doc = load_unlocked();
            doc["telegram"]["last_update_id"] = max_uid;
            save_json_disk_atomic(cfg_file(), doc);
        }
    }

    std::string handle_inbound_command(const std::string& text, int server_port) {
        std::string cmd_line = trim_copy(text);
        std::string low = to_lower_str(cmd_line);

        httplib::Client cli("127.0.0.1", server_port);
        cli.set_connection_timeout(3, 0);
        cli.set_read_timeout(120, 0);
        httplib::Headers hdrs = {
            {"X-Moecher-CSRF", moecher::tooling::get_or_init_csrf_token()},
            {"X-Moecher-Background-Job", "1"},
            {"Content-Type", "application/json"}
        };
        if (!moecher::tooling::g_server_api_key.empty()) {
            hdrs.emplace("Authorization", "Bearer " + moecher::tooling::g_server_api_key);
        }

        if (low == "/start" || low == "/help") {
            return "🤖 Minnie Remote Gateway Commands:\n"
                   "/status — GPU, active runs & Approval Queue summary\n"
                   "/agents — List saved Agents & Multi-Agent Apps\n"
                   "/queue — List pending Approval Queue drafts\n"
                   "/approve <n> — Approve & publish queue item #n\n"
                   "/reject <n> — Reject queue item #n\n"
                   "/run <Agent Name>: <input> — Launch an Agent or App\n"
                   "(Or send any direct message to chat with your local GPU)";
        }

        if (low == "/status") {
            auto r = cli.Get("/api/platform/status", hdrs);
            if (!r || r->status != 200) return "⚠ Could not read platform status.";
            try {
                json st = json::parse(r->body);
                return "🟢 Minnie Local Runtime\n"
                       "• GPU Busy: " + std::string(st.value("gpu_busy", false) ? "Yes" : "Idle") + "\n"
                       "• Saved Agents: " + std::to_string(st.value("agents_count", 0)) +
                       " | Apps: " + std::to_string(st.value("apps_count", 0)) + "\n"
                       "• Active Schedules: " + std::to_string(st.value("active_schedules", 0)) + "\n"
                       "• Pending Approval Queue: " + std::to_string(st.value("oauth_pending_count", 0));
            } catch (...) {
                return "⚠ Status parse error.";
            }
        }

        if (low == "/agents") {
            std::ostringstream oss;
            oss << "🤖 Saved Agents:\n";
            if (auto r = cli.Get("/api/agents", hdrs)) {
                try {
                    json d = json::parse(r->body);
                    for (const auto& ag : d.value("agents", json::array())) {
                        oss << "• " << ag.value("title", "") << " (" << ag.value("id", "") << ")\n";
                    }
                } catch (...) {}
            }
            if (auto r2 = cli.Get("/api/agent-apps", hdrs)) {
                try {
                    json d2 = json::parse(r2->body);
                    auto apps = d2.value("apps", json::array());
                    if (!apps.empty()) {
                        oss << "\n🕸️ Multi-Agent Apps:\n";
                        for (const auto& ap : apps) {
                            oss << "• " << ap.value("title", "") << " (" << ap.value("id", "") << ")\n";
                        }
                    }
                } catch (...) {}
            }
            return oss.str();
        }

        if (low == "/queue") {
            auto r = cli.Get("/api/oauth/queue", hdrs);
            if (!r || r->status != 200) return "⚠ Failed reading Approval Queue.";
            try {
                json d = json::parse(r->body);
                std::vector<json> pend;
                for (const auto& it : d.value("items", json::array())) {
                    std::string st = it.value("status", "");
                    if (st != "committed") pend.push_back(it);
                }
                if (pend.empty()) return "✓ Approval Queue is empty.";
                std::ostringstream oss;
                oss << "📬 Pending Approval Queue (" << pend.size() << "):\n";
                for (size_t i = 0; i < pend.size() && i < 10; ++i) {
                    oss << "#" << (i + 1) << " [" << pend[i].value("provider", "") << "] "
                        << pend[i].value("title", "") << "\n"
                        << "   " << pend[i].value("content", "").substr(0, 140) << "...\n";
                }
                oss << "\nReply `/approve 1` or `/reject 1`.";
                return oss.str();
            } catch (...) {
                return "⚠ Queue parse error.";
            }
        }

        if (low.rfind("/approve ", 0) == 0 || low.rfind("/reject ", 0) == 0) {
            bool is_approve = (low.rfind("/approve ", 0) == 0);
            std::string arg = trim_copy(cmd_line.substr(is_approve ? 9 : 8));
            auto qr = cli.Get("/api/oauth/queue", hdrs);
            if (!qr || qr->status != 200) return "⚠ Failed reading Approval Queue.";
            std::string target_id;
            try {
                json d = json::parse(qr->body);
                std::vector<json> pend;
                for (const auto& it : d.value("items", json::array())) {
                    if (it.value("status", "") != "committed") pend.push_back(it);
                }
                int idx = 0;
                try { idx = std::stoi(arg); } catch (...) { idx = 0; }
                if (idx >= 1 && idx <= static_cast<int>(pend.size())) {
                    target_id = pend[idx - 1].value("id", "");
                } else {
                    for (const auto& it : pend) {
                        if (it.value("id", "") == arg) { target_id = arg; break; }
                    }
                }
            } catch (...) {}

            if (target_id.empty()) return "⚠ Queue item '" + arg + "' not found.";
            if (is_approve) {
                auto cr = cli.Post("/api/oauth/queue/" + target_id + "/commit", hdrs, "{}", "application/json");
                if (!cr) return "⚠ Commit request failed.";
                try {
                    json cd = json::parse(cr->body);
                    if (cd.value("ok", false)) {
                        return "✓ Approved & published item " + target_id +
                               (cd.value("remote_url", "").empty() ? "" : ("\n" + cd.value("remote_url", "")));
                    }
                    return "⚠ Publish error: " + cd.value("error", "Authentication required in Minnie UI");
                } catch (...) { return "⚠ Commit response parse error."; }
            } else {
                cli.Delete("/api/oauth/queue/" + target_id, hdrs);
                return "🗑 Rejected & removed queue item " + target_id + ".";
            }
        }

        if (low.rfind("/run ", 0) == 0) {
            std::string rest = trim_copy(cmd_line.substr(5));
            std::string name_part = rest;
            std::string input_part;
            size_t colon = rest.find(':');
            if (colon != std::string::npos) {
                name_part = trim_copy(rest.substr(0, colon));
                input_part = trim_copy(rest.substr(colon + 1));
            }
            std::string nlow = to_lower_str(name_part);
            std::string launch_path;
            std::string matched_title;

            if (auto r = cli.Get("/api/agents", hdrs)) {
                try {
                    json d = json::parse(r->body);
                    for (const auto& ag : d.value("agents", json::array())) {
                        std::string id = ag.value("id", "");
                        std::string t = ag.value("title", "");
                        if (to_lower_str(id) == nlow || to_lower_str(t).find(nlow) != std::string::npos) {
                            launch_path = "/api/agents/" + id + "/run";
                            matched_title = t;
                            break;
                        }
                    }
                } catch (...) {}
            }
            if (launch_path.empty()) {
                if (auto r2 = cli.Get("/api/agent-apps", hdrs)) {
                    try {
                        json d2 = json::parse(r2->body);
                        for (const auto& ap : d2.value("apps", json::array())) {
                            std::string id = ap.value("id", "");
                            std::string t = ap.value("title", "");
                            if (to_lower_str(id) == nlow || to_lower_str(t).find(nlow) != std::string::npos) {
                                launch_path = "/api/agent-apps/" + id + "/run";
                                matched_title = t;
                                break;
                            }
                        }
                    } catch (...) {}
                }
            }
            if (launch_path.empty()) return "⚠ No saved Agent or App matched '" + name_part + "'. Use /agents to list.";
            json body = {{"input", input_part}};
            auto lr = cli.Post(launch_path, hdrs, body.dump(), "application/json");
            if (lr && lr->status == 200) {
                try {
                    json ld = json::parse(lr->body);
                    return "🚀 Launched \"" + matched_title + "\" (Run " + ld.value("run_id", "") + "). You'll receive a notification when it finishes!";
                } catch (...) {}
            }
            return "⚠ Failed launching '" + matched_title + "'.";
        }

        // Direct mobile chat with local inference engine (wait cleanly if GPU busy)
        int waited = 0;
        while (moecher::platform::g_engine_any_busy.load() && waited < 60000) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            waited += 200;
        }
        json chat_req = {
            {"messages", json::array({
                {{"role", "system"}, {"content", moecher::agentic::g_base_system_prompt + GlobalMemoryManager::instance().build_prompt_block()}},
                {{"role", "user"}, {"content", cmd_line}}
            })},
            {"stream", false},
            {"operational_mode", "chat"},
            {"max_tokens", 1500}
        };
        if (auto cr = cli.Post("/v1/chat/completions", hdrs, chat_req.dump(-1, ' ', false, json::error_handler_t::replace), "application/json")) {
            if (cr->status == 200) {
                try {
                    json cj = json::parse(cr->body);
                    std::string ans = cj["choices"][0]["message"].value("content", "");
                    if (!ans.empty()) return ans.substr(0, 3800);
                } catch (...) {}
            }
        }
        return "⚠ Engine busy or unavailable to answer right now.";
    }

private:
    std::mutex mu_;

    static std::vector<std::string> split_csv_ids(const std::string& raw) {
        std::vector<std::string> out;
        std::stringstream ss(raw);
        std::string item;
        while (std::getline(ss, item, ',')) {
            std::string c = trim_copy(item);
            if (!c.empty()) out.push_back(c);
        }
        return out;
    }

    json load_unlocked() const {
        json doc;
        if (load_json_disk(cfg_file(), doc) && doc.is_object()) {
            if (!doc.contains("telegram") || !doc["telegram"].is_object()) doc["telegram"] = json::object();
            if (!doc.contains("whatsapp") || !doc["whatsapp"].is_object()) doc["whatsapp"] = json::object();
            if (!doc.contains("events") || !doc["events"].is_object()) doc["events"] = json::object();
            return doc;
        }
        return {
            {"schema", "moecher.gateway.v1"},
            {"telegram", {
                {"enabled", false},
                {"bot_token_enc", ""},
                {"allowed_chat_ids", ""},
                {"last_update_id", 0}
            }},
            {"whatsapp", {
                {"enabled", false},
                {"allowed_contact", "Message yourself"}
            }},
            {"events", {
                {"on_run_complete", true},
                {"on_approval_queued", true},
                {"on_browser_takeover", true}
            }}
        };
    }

    static bool telegram_http_call(const std::string& method, const std::string& path, const std::string& json_body,
                                   std::string& resp_out, std::string& err_out) {
        if (!g_telegram_api_base_override.empty()) {
            // Local loopback mock server support for deterministic E2E tests
            std::string base = g_telegram_api_base_override;
            httplib::Client cli(base);
            cli.set_connection_timeout(2, 0);
            cli.set_read_timeout(5, 0);
            auto res = (method == "POST")
                ? cli.Post(path, json_body, "application/json")
                : cli.Get(path);
            if (!res) { err_out = "Loopback Telegram test client connection failed"; return false; }
            resp_out = res->body;
            return res->status >= 200 && res->status < 300;
        }

#if defined(_WIN32) || defined(_WIN64)
        HINTERNET h_sess = WinHttpOpen(L"MinnieGateway/2.10", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!h_sess) { err_out = "WinHttpOpen failed"; return false; }
        WinHttpSetTimeouts(h_sess, 4000, 4000, 5000, 8000);
        HINTERNET h_conn = WinHttpConnect(h_sess, L"api.telegram.org", INTERNET_DEFAULT_HTTPS_PORT, 0);
        if (!h_conn) { WinHttpCloseHandle(h_sess); err_out = "WinHttpConnect failed"; return false; }

        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(std::max(1, wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        std::wstring wmeth = (method == "POST") ? L"POST" : L"GET";

        HINTERNET h_req = WinHttpOpenRequest(h_conn, wmeth.c_str(), wpath.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE);
        if (!h_req) { WinHttpCloseHandle(h_conn); WinHttpCloseHandle(h_sess); err_out = "WinHttpOpenRequest failed"; return false; }

        LPCWSTR hdr = (method == "POST") ? L"Content-Type: application/json\r\n" : WINHTTP_NO_ADDITIONAL_HEADERS;
        BOOL ok = WinHttpSendRequest(h_req, hdr, (method == "POST") ? static_cast<DWORD>(-1L) : 0,
                                     method == "POST" ? const_cast<char*>(json_body.data()) : WINHTTP_NO_REQUEST_DATA,
                                     method == "POST" ? static_cast<DWORD>(json_body.size()) : 0,
                                     method == "POST" ? static_cast<DWORD>(json_body.size()) : 0, 0);
        if (!ok || !WinHttpReceiveResponse(h_req, nullptr)) {
            WinHttpCloseHandle(h_req); WinHttpCloseHandle(h_conn); WinHttpCloseHandle(h_sess);
            err_out = "Telegram HTTPS request failed";
            return false;
        }
        DWORD status = 0, st_sz = sizeof(status);
        WinHttpQueryHeaders(h_req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &st_sz, WINHTTP_NO_HEADER_INDEX);
        resp_out.clear();
        DWORD avail = 0;
        while (WinHttpQueryDataAvailable(h_req, &avail) && avail > 0) {
            std::string chunk(avail, '\0');
            DWORD read_b = 0;
            if (WinHttpReadData(h_req, chunk.data(), avail, &read_b) && read_b > 0) {
                resp_out.append(chunk.data(), read_b);
            } else break;
        }
        WinHttpCloseHandle(h_req);
        WinHttpCloseHandle(h_conn);
        WinHttpCloseHandle(h_sess);
        if (status < 200 || status >= 300) {
            err_out = "HTTP " + std::to_string(status) + ": " + resp_out.substr(0, 180);
            return false;
        }
        return true;
#else
        std::string url = "https://api.telegram.org" + path;
        std::string cmd = "curl -sS --max-time 8";
        if (method == "POST") {
            std::filesystem::path tf = ensure_subdir("gateway") / ".tg_req.json";
            { std::ofstream f(tf, std::ios::binary); f << json_body; }
            cmd += " -X POST -H 'Content-Type: application/json' --data-binary @\"" + tf.string() + "\"";
        }
        cmd += " \"" + url + "\"";
        resp_out = moecher::tooling::execute_system_command(cmd, 9000, 1000000);
        return !resp_out.empty() && resp_out.rfind("[Error", 0) != 0;
#endif
    }

    static bool telegram_send_message(const std::string& tok, const std::string& chat_id, const std::string& text, std::string& err_out) {
        json payload = {
            {"chat_id", chat_id},
            {"text", text.substr(0, 3950)}
        };
        std::string resp;
        return telegram_http_call("POST", "/bot" + tok + "/sendMessage", payload.dump(-1, ' ', false, json::error_handler_t::replace), resp, err_out);
    }
};

// Background runtime thread state for Priority 5
std::atomic<bool> g_p5_running{false};
std::atomic<int> g_active_server_port{8080};
std::thread g_p5_worker;

} // anonymous namespace (Part 2)

// ── Public C++ API Implementations ────────────────────────────────────────────

void start_p5_runtime(int server_port) {
    if (server_port > 0) g_active_server_port.store(server_port);
    bool expected = false;
    if (!g_p5_running.compare_exchange_strong(expected, true)) return;
    g_p5_worker = std::thread([server_port]() {
        int64_t last_idle_distill_ms = now_ms();
        while (g_p5_running.load()) {
            try {
                MobileGatewayManager::instance().poll_telegram_once(server_port);

                // Check idle-GPU Global Memory auto-distillation every ~25s if enabled
                int64_t t = now_ms();
                if (t - last_idle_distill_ms > 25000) {
                    last_idle_distill_ms = t;
                    json mdoc = GlobalMemoryManager::instance().get_doc();
                    if (mdoc.value("auto_distill_idle", false) &&
                        !moecher::platform::g_engine_any_busy.load() &&
                        moecher::platform::g_active_interactive_streams.load() == 0 &&
                        GlobalMemoryManager::instance().count_undistilled_sessions() > 0) {
                        GlobalMemoryManager::instance().distill_from_saved_chats(server_port, 2, true);
                    }
                }
            } catch (...) {}

            for (int i = 0; i < 12 && g_p5_running.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
        }
    });
}

void stop_p5_runtime() {
    g_p5_running.store(false);
    if (g_p5_worker.joinable()) g_p5_worker.join();
    AgentBrowserManager::instance().stop();
}

std::string execute_browser_action_tool(const json& args, const std::string& run_id, const std::string& agent_id, const std::string& agent_title) {
    return AgentBrowserManager::instance().run_agent_tool(args, run_id, agent_id, agent_title);
}

BrowserCommitOutcome commit_browser_session_item(const json& qitem) {
    return AgentBrowserManager::instance().commit_approved_item(qitem);
}

std::string execute_search_past_chats_tool(const json& args, const std::string& exclude_session_id) {
    std::string q = trim_copy(args.value("query", ""));
    if (q.empty()) return "Error: 'query' parameter is required for search_past_chats.";
    int limit = std::clamp(args.value("limit", 5), 1, 10);
    json hits = SessionBm25Searcher::instance().search(q, limit, exclude_session_id);
    if (hits.empty()) {
        return "No matching saved chats found for query: \"" + q + "\".";
    }
    std::ostringstream oss;
    oss << "Found " << hits.size() << " matching saved chat session(s) for \"" << q << "\":\n\n";
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        oss << (i + 1) << ". **" << h.value("title", "Chat") << "** (`" << h.value("session_id", "") << "`, score=" << h.value("score", 0.0) << ")\n"
            << "   " << h.value("snippet", "") << "\n\n";
    }
    return oss.str();
}

std::string build_global_memory_prompt_block() {
    return GlobalMemoryManager::instance().build_prompt_block();
}

std::string build_saved_agents_catalog_prompt_block() {
    std::error_code ec;
    if (!std::filesystem::exists("agents", ec)) return "";
    std::vector<json> items;
    for (const auto& entry : std::filesystem::directory_iterator("agents", ec)) {
        if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
        json ag;
        if (load_json_disk(entry.path(), ag) && ag.is_object() && !ag.value("title", "").empty()) {
            items.push_back(ag);
        }
    }
    if (items.empty()) return "";
    std::ostringstream oss;
    oss << "\n\n## Available Saved Agents & Skills (`invoke_agent`):\n"
        << "You can call `invoke_agent` either with `mode=\"consult_recipe\"` (to load a saved Agent's full distilled prompt/skill instructions) or `mode=\"execute_subagent\"` (to delegate a multi-step sub-task in an isolated child context window so heavy research doesn't fill your context):\n";
    int shown = 0;
    for (const auto& ag : items) {
        if (shown >= 18) break;
        std::string desc = trim_copy(ag.value("description", ""));
        if (desc.empty()) desc = trim_copy(ag.value("master_prompt", "")).substr(0, 110);
        if (desc.size() > 120) desc = desc.substr(0, 117) + "...";
        oss << "- `" << ag.value("id", "") << "` — **" << ag.value("title", "") << "**: " << desc << "\n";
        shown++;
    }
    return oss.str();
}

bool prepare_invoke_agent(const json& args, SubagentSpec& out_spec, std::string& out_immediate_result) {
    std::string mode = to_lower_str(trim_copy(args.value("mode", "execute_subagent")));
    std::string ag_query = trim_copy(args.value("agent_id", ""));
    std::string adhoc = trim_copy(args.value("adhoc_task_prompt", args.value("task", "")));
    std::string input = args.value("input", "");

    json matched_ag;
    if (!ag_query.empty()) {
        std::error_code ec;
        if (std::filesystem::exists("agents", ec)) {
            std::string qlow = to_lower_str(ag_query);
            for (const auto& entry : std::filesystem::directory_iterator("agents", ec)) {
                if (!entry.is_regular_file(ec) || entry.path().extension() != ".json") continue;
                json ag;
                if (!load_json_disk(entry.path(), ag) || !ag.is_object()) continue;
                if (to_lower_str(ag.value("id", "")) == qlow || to_lower_str(ag.value("title", "")) == qlow ||
                    to_lower_str(ag.value("title", "")).find(qlow) != std::string::npos) {
                    matched_ag = ag;
                    break;
                }
            }
        }
        if (matched_ag.is_null() && adhoc.empty()) {
            out_immediate_result = "Error: Saved Agent '" + ag_query + "' not found in My Agents.";
            return true;
        }
    }

    if (mode == "consult_recipe" || mode == "consult" || mode == "skill") {
        if (matched_ag.is_null()) {
            out_immediate_result = "Error: 'agent_id' (ID or title of a saved Agent) is required for mode='consult_recipe'.";
            return true;
        }
        std::ostringstream oss;
        oss << "## Loaded Agent / Skill Recipe: " << matched_ag.value("title", "") << " (`" << matched_ag.value("id", "") << "`)\n";
        if (!matched_ag.value("description", "").empty()) {
            oss << "Description: " << matched_ag.value("description", "") << "\n";
        }
        oss << "\n### Instructions:\n" << matched_ag.value("master_prompt", "") << "\n";
        out_immediate_result = oss.str();
        return true;
    }

    // mode == "execute_subagent"
    out_spec.is_subagent_exec = true;
    json allowed_names = json::array({"read_file", "list_directory", "search_files", "web_search", "fetch_url", "search_past_chats"});
    if (!matched_ag.is_null()) {
        out_spec.title = matched_ag.value("title", "Subagent");
        std::string mp = matched_ag.value("master_prompt", "");
        out_spec.user_prompt = mp + (input.empty() ? "" : ("\n\n## Subagent Input:\n" + input));
        if (matched_ag.contains("tools") && matched_ag["tools"].is_array() && !matched_ag["tools"].empty()) {
            allowed_names = json::array();
            for (const auto& tn : matched_ag["tools"]) {
                if (!tn.is_string()) continue;
                std::string s = tn.get<std::string>();
                if (s == "invoke_agent" || s == "inspect_live_preview" || s == "create_3d_model" || s == "model_3d") continue;
                allowed_names.push_back(s);
            }
        }
        const auto smp = matched_ag.value("sampling", json::object());
        out_spec.max_rounds = std::clamp(smp.value("max_tool_rounds", 8), 1, 12);
        out_spec.temperature = smp.value("temperature", 0.25f);
    } else {
        if (adhoc.empty() && input.empty()) {
            out_immediate_result = "Error: Provide either 'agent_id' or 'adhoc_task_prompt' for invoke_agent.";
            return true;
        }
        out_spec.title = "Ad-Hoc Subagent";
        out_spec.user_prompt = adhoc.empty() ? input : (adhoc + (input.empty() ? "" : ("\n\n## Input Context:\n" + input)));
        out_spec.max_rounds = 8;
        out_spec.temperature = 0.25f;
    }

    out_spec.resolved_tools = moecher::agentic::resolve_canonical_tools(allowed_names);
    const bool had_schema = (moecher::agentic::g_current_system_prompt.find("<tools>") != std::string::npos ||
                             moecher::agentic::g_current_system_prompt.find("Available Tool Schemas") != std::string::npos);
    const bool is_dsml = (moecher::agentic::g_current_system_prompt.find("DSML") != std::string::npos);
    out_spec.system_prompt = moecher::agentic::g_base_system_prompt + build_global_memory_prompt_block();
    if (!out_spec.resolved_tools.empty()) {
        out_spec.system_prompt += moecher::agentic::build_dynamic_tools_prompt(out_spec.resolved_tools, !is_dsml, had_schema);
    }
    return false;
}

std::string execute_invoke_agent_tool_http(const json& args, int server_port) {
    if (server_port <= 0) server_port = g_active_server_port.load();
    SubagentSpec spec;
    std::string immediate;
    if (prepare_invoke_agent(args, spec, immediate)) {
        return immediate;
    }
    httplib::Client cli("127.0.0.1", server_port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(300, 0);
    httplib::Headers hdrs = {
        {"X-Moecher-CSRF", moecher::tooling::get_or_init_csrf_token()},
        {"X-Moecher-Background-Job", "1"},
        {"Content-Type", "application/json"}
    };
    if (!moecher::tooling::g_server_api_key.empty()) {
        hdrs.emplace("Authorization", "Bearer " + moecher::tooling::g_server_api_key);
    }
    json req_b = {
        {"messages", json::array({
            {{"role", "system"}, {"content", spec.system_prompt}},
            {{"role", "user"}, {"content", spec.user_prompt}}
        })},
        {"stream", false},
        {"client_tool_execution", false},
        {"operational_mode", "agentic"},
        {"temperature", spec.temperature},
        {"max_tokens", 8192},
        {"max_tool_rounds", spec.max_rounds},
        {"tools", spec.resolved_tools}
    };
    auto res = cli.Post("/v1/chat/completions", hdrs, req_b.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    if (!res || res->status != 200) {
        return "Error executing subagent '" + spec.title + "': HTTP " + (res ? std::to_string(res->status) : "connection failed");
    }
    try {
        json rj = json::parse(res->body);
        return "[Subagent '" + spec.title + "' Result]\n" + rj["choices"][0]["message"].value("content", "");
    } catch (const std::exception& e) {
        return std::string("Error parsing subagent result: ") + e.what();
    }
}

json parse_skill_md_to_agent(const std::string& skill_md_text, const std::string& fallback_name) {
    std::string raw = skill_md_text;
    // Strip UTF-8 BOM if present
    if (raw.size() >= 3 && static_cast<unsigned char>(raw[0]) == 0xEF &&
        static_cast<unsigned char>(raw[1]) == 0xBB && static_cast<unsigned char>(raw[2]) == 0xBF) {
        raw.erase(0, 3);
    }
    raw.erase(std::remove(raw.begin(), raw.end(), '\r'), raw.end());

    std::string name = trim_copy(fallback_name);
    std::string description;
    std::string version = "1.0.0";
    std::vector<std::string> tags = {"skill-md"};
    std::string body = raw;

    if (raw.rfind("---\n", 0) == 0) {
        size_t close_hr = raw.find("\n---\n", 4);
        if (close_hr != std::string::npos) {
            std::string yaml = raw.substr(4, close_hr - 4);
            body = trim_copy(raw.substr(close_hr + 5));
            std::istringstream yss(yaml);
            std::string ln;
            while (std::getline(yss, ln)) {
                size_t col = ln.find(':');
                if (col == std::string::npos) continue;
                std::string k = to_lower_str(trim_copy(ln.substr(0, col)));
                std::string v = trim_copy(ln.substr(col + 1));
                if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
                    v = v.substr(1, v.size() - 2);
                }
                if (k == "name" && !v.empty()) name = v;
                else if (k == "description" && !v.empty()) description = v;
                else if (k == "version" && !v.empty()) version = v;
                else if (k == "tags" && !v.empty()) {
                    if (v.front() == '[' && v.back() == ']') v = v.substr(1, v.size() - 2);
                    std::stringstream tss(v);
                    std::string ti;
                    while (std::getline(tss, ti, ',')) {
                        std::string tc = trim_copy(ti);
                        if (tc.size() >= 2 && (tc.front() == '"' || tc.front() == '\'')) tc = tc.substr(1, tc.size() - 2);
                        if (!tc.empty() && std::find(tags.begin(), tags.end(), tc) == tags.end()) tags.push_back(tc);
                    }
                }
            }
        }
    }

    if (name.empty()) {
        // Fallback to first Markdown H1 heading if present
        std::istringstream bss(body);
        std::string ln;
        while (std::getline(bss, ln)) {
            std::string t = trim_copy(ln);
            if (t.rfind("# ", 0) == 0) {
                name = trim_copy(t.substr(2));
                break;
            }
        }
        if (name.empty()) name = "Imported Skill Agent";
    }
    if (description.empty()) {
        description = body.substr(0, 150);
        for (char& c : description) if (c == '\n') c = ' ';
        description = trim_copy(description);
    }

    int64_t ts = now_ms();
    return {
        {"schema", "moecher.agent.v1"},
        {"id", gen_short_id("agt")},
        {"title", name},
        {"description", description},
        {"version", version},
        {"author", "skill.md"},
        {"role_type", "worker"},
        {"operational_mode", "agentic"},
        {"master_prompt", body},
        {"tags", tags},
        {"thumbnail", ""},
        {"thumbnail_color", "#10b981"},
        {"thumbnail_icon", "menu_book"},
        {"input_contract", {{"name", "input"}, {"type", "text"}, {"description", "Task context or payload"}, {"default_value", ""}}},
        {"output_contract", {{"name", "output"}, {"type", "text"}, {"description", "Executed skill deliverable"}, {"state_write_key", ""}}},
        {"self_loop", {{"enabled", false}, {"max_iterations", 3}, {"stop_condition_type", "token"}, {"stop_token", "[[AGENT_DONE]]"}, {"feedback_template", ""}}},
        {"oauth_capabilities", {{"enabled", false}, {"providers", json::array()}, {"execution_policy", "queue_for_review"}}},
        {"tools", json::array({"read_file", "list_directory", "search_files", "write_file", "edit_file", "web_search", "fetch_url"})},
        {"sampling", {{"temperature", 0.25}, {"top_p", 0.95}, {"repetition_penalty", 1.0}, {"reasoning_effort", "high"}, {"thinking_enabled", true}, {"max_tool_rounds", 35}}},
        {"created_at", ts},
        {"updated_at", ts}
    };
}

std::string export_agent_to_skill_md(const json& agent_doc) {
    auto scrubbed = moecher::platform::scrub_sensitive_json(agent_doc).scrubbed;
    std::string title = trim_copy(scrubbed.value("title", "minnie-skill"));
    std::string slug;
    for (unsigned char c : title) {
        if (std::isalnum(c)) slug.push_back(static_cast<char>(std::tolower(c)));
        else if (!slug.empty() && slug.back() != '-') slug.push_back('-');
    }
    while (!slug.empty() && slug.back() == '-') slug.pop_back();
    if (slug.empty()) slug = "minnie-agent-skill";

    std::string desc = trim_copy(scrubbed.value("description", ""));
    for (char& c : desc) if (c == '\n' || c == '\r' || c == '"') c = ' ';

    std::ostringstream oss;
    oss << "---\n"
        << "name: " << slug << "\n"
        << "description: \"" << desc << "\"\n"
        << "version: \"" << scrubbed.value("version", "1.0.0") << "\"\n";
    if (scrubbed.contains("tags") && scrubbed["tags"].is_array() && !scrubbed["tags"].empty()) {
        oss << "tags: [";
        for (size_t i = 0; i < scrubbed["tags"].size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "\"" << scrubbed["tags"][i].get<std::string>() << "\"";
        }
        oss << "]\n";
    }
    oss << "---\n\n"
        << "# " << title << "\n\n"
        << scrubbed.value("master_prompt", "") << "\n";
    return oss.str();
}

std::string execute_send_notification_tool(const json& args) {
    std::string ch = args.value("channel", "auto");
    std::string title = args.value("title", "Minnie Notification");
    std::string msg = trim_copy(args.value("message", args.value("content", "")));
    if (msg.empty()) return "Error: 'message' parameter is required for send_notification.";
    json res = MobileGatewayManager::instance().send_outbound(ch, title, msg);
    if (res.value("ok", false)) {
        return "✓ Sent mobile notification across " + std::to_string(res.value("sent_count", 1)) + " channel(s).";
    }
    std::string errs;
    for (const auto& e : res.value("errors", json::array())) {
        if (!errs.empty()) errs += " | ";
        errs += e.get<std::string>();
    }
    return "Notification not delivered (configure Telegram Bot or link WhatsApp Web in Agent Studio -> Mobile Gateway): " + errs;
}

void notify_mobile_gateway_event(const std::string& event_kind, const std::string& title, const std::string& message) {
    MobileGatewayManager::instance().maybe_notify_event(event_kind, title, message);
}

// ── HTTP Route Registration (/api/browser/*, /api/memory/*, /api/gateway/*, SKILL.md) ─
void register_p5_routes(httplib::Server& svr, int server_port) {
    if (server_port > 0) g_active_server_port.store(server_port);
    // 5.1 Live Interactive Agent Browser Routes
    svr.Get("/api/browser/status", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(AgentBrowserManager::instance().get_status().dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/browser/start", [](const httplib::Request& req, httplib::Response& res) {
        bool headless = true;
        std::string url = "https://www.reddit.com";
        try {
            if (!req.body.empty()) {
                json b = json::parse(req.body);
                headless = b.value("headless", true);
                url = b.value("url", url);
            }
        } catch (...) {}
        std::string err;
        bool ok = AgentBrowserManager::instance().start(headless, url, err);
        json out = AgentBrowserManager::instance().get_status();
        out["ok"] = ok;
        if (!ok) out["error"] = err;
        res.status = ok ? 200 : 500;
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/browser/stop", [](const httplib::Request&, httplib::Response& res) {
        AgentBrowserManager::instance().stop();
        res.set_content("{\"ok\":true,\"running\":false}", "application/json");
    });

    svr.Post("/api/browser/navigate", [](const httplib::Request& req, httplib::Response& res) {
        std::string action = "goto";
        std::string url;
        try {
            json b = json::parse(req.body);
            action = b.value("action", "goto");
            url = b.value("url", "");
        } catch (...) {}
        std::string err;
        bool ok = AgentBrowserManager::instance().user_navigate_action(action, url, err);
        json out = AgentBrowserManager::instance().get_status();
        out["ok"] = ok;
        if (!ok) out["error"] = err;
        res.status = ok ? 200 : 400;
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Get("/api/browser/frame", [](const httplib::Request&, httplib::Response& res) {
        json f = AgentBrowserManager::instance().capture_live_frame();
        res.set_content(f.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/browser/input", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json ev = json::parse(req.body);
            std::string err;
            bool ok = AgentBrowserManager::instance().forward_user_input(ev, err);
            res.status = ok ? 200 : 400;
            res.set_content(json({{"ok", ok}, {"error", err}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/api/browser/takeover", [](const httplib::Request& req, httplib::Response& res) {
        bool active = true;
        std::string reason;
        try {
            json b = json::parse(req.body);
            active = b.value("active", true);
            reason = b.value("reason", "");
        } catch (...) {}
        AgentBrowserManager::instance().set_takeover(active, reason);
        res.set_content(AgentBrowserManager::instance().get_status().dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/browser/trusted-targets", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json b = json::parse(req.body);
            AgentBrowserManager::instance().save_trusted_targets(b.value("targets", json::array()));
            res.set_content(json({{"ok", true}, {"targets", AgentBrowserManager::instance().get_trusted_targets()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    // 5.2 Two-Tier Saved-Chat Search & Distilled Global Memory Routes
    svr.Get("/api/memory", [](const httplib::Request&, httplib::Response& res) {
        json doc = GlobalMemoryManager::instance().get_doc();
        doc["ok"] = true;
        doc["undistilled_sessions_count"] = GlobalMemoryManager::instance().count_undistilled_sessions();
        res.set_content(doc.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/memory/config", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json b = json::parse(req.body);
            json doc = GlobalMemoryManager::instance().update_config(b);
            doc["ok"] = true;
            res.set_content(doc.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/api/memory/facts", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json b = json::parse(req.body);
            json item = GlobalMemoryManager::instance().add_fact(
                b.value("category", "projects"),
                b.value("fact", ""),
                b.value("pinned", false));
            res.set_content(json({{"ok", true}, {"item", item}, {"memory", GlobalMemoryManager::instance().get_doc()}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Put(R"(/api/memory/facts/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        try {
            std::string id = req.matches[1].str();
            json b = json::parse(req.body);
            json item;
            if (!GlobalMemoryManager::instance().edit_fact(id, b, item)) {
                res.status = 404;
                res.set_content("{\"ok\":false,\"error\":\"Fact not found\"}", "application/json");
                return;
            }
            res.set_content(json({{"ok", true}, {"item", item}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Delete(R"(/api/memory/facts/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        bool ok = GlobalMemoryManager::instance().delete_fact(id);
        res.set_content(json({{"ok", ok}}).dump(), "application/json");
    });

    svr.Post("/api/memory/distill", [server_port](const httplib::Request& req, httplib::Response& res) {
        int max_s = 6;
        try {
            if (!req.body.empty()) {
                json b = json::parse(req.body);
                max_s = std::clamp(b.value("max_sessions", 6), 1, 25);
            }
        } catch (...) {}
        json out = GlobalMemoryManager::instance().distill_from_saved_chats(server_port, max_s, false);
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Get("/api/memory/search", [](const httplib::Request& req, httplib::Response& res) {
        std::string q = req.has_param("q") ? req.get_param_value("q") : "";
        int lim = 8;
        if (req.has_param("limit")) {
            try { lim = std::stoi(req.get_param_value("limit")); } catch (...) {}
        }
        json hits = SessionBm25Searcher::instance().search(q, lim);
        res.set_content(json({{"ok", true}, {"results", hits}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    // 5.3 Open SKILL.md (agentskills.io) Import & Export Routes
    svr.Post("/api/agents/import-skill-md", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json b = json::parse(req.body);
            if (b.value("scan_skills_dir", false)) {
                std::error_code ec;
                json imported = json::array();
                std::filesystem::path sroot(b.value("dir", "skills"));
                if (std::filesystem::exists(sroot, ec)) {
                    for (const auto& entry : std::filesystem::recursive_directory_iterator(sroot, ec)) {
                        if (!entry.is_regular_file(ec)) continue;
                        std::string fn = to_lower_str(entry.path().filename().string());
                        if (fn != "skill.md") continue;
                        std::ifstream f(entry.path(), std::ios::binary);
                        std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                        if (txt.empty()) continue;
                        std::string fb = entry.path().parent_path().filename().string();
                        json ag = parse_skill_md_to_agent(txt, fb);
                        save_json_disk_atomic(ensure_subdir("agents") / (ag["id"].get<std::string>() + ".json"), ag);
                        imported.push_back(ag);
                    }
                }
                res.set_content(json({{"ok", true}, {"imported_count", imported.size()}, {"agents", imported}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
                return;
            }
            std::string content = b.value("content", "");
            if (trim_copy(content).empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"SKILL.md content is empty\"}", "application/json");
                return;
            }
            json ag = parse_skill_md_to_agent(content, b.value("filename", ""));
            save_json_disk_atomic(ensure_subdir("agents") / (ag["id"].get<std::string>() + ".json"), ag);
            res.set_content(json({{"ok", true}, {"agent", ag}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Get(R"(/api/agents/([A-Za-z0-9_-]{1,80})/export-skill-md)", [](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.matches[1].str();
        json ag;
        if (!load_json_disk(ensure_subdir("agents") / (id + ".json"), ag) || !ag.is_object()) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Agent not found\"}", "application/json");
            return;
        }
        std::string md = export_agent_to_skill_md(ag);
        res.set_content(json({{"ok", true}, {"skill_md", md}, {"title", ag.value("title", "")}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    // 5.4 Mobile Notifications & Two-Way Messaging Gateway Routes
    svr.Get("/api/gateway/config", [](const httplib::Request&, httplib::Response& res) {
        json cfg = MobileGatewayManager::instance().get_public_config();
        cfg["ok"] = true;
        res.set_content(cfg.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/gateway/config", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json b = json::parse(req.body);
            json cfg = MobileGatewayManager::instance().save_config(b);
            cfg["ok"] = true;
            res.set_content(cfg.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/api/gateway/test", [](const httplib::Request& req, httplib::Response& res) {
        std::string ch = "auto";
        std::string msg = "Hello from MinnieTheMoEcher! Your local AI Mobile Gateway is connected.";
        try {
            if (!req.body.empty()) {
                json b = json::parse(req.body);
                ch = b.value("channel", ch);
                msg = b.value("message", msg);
            }
        } catch (...) {}
        json out = MobileGatewayManager::instance().send_outbound(ch, "Gateway Test", msg);
        res.status = out.value("ok", false) ? 200 : 400;
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/gateway/whatsapp/open", [](const httplib::Request&, httplib::Response& res) {
        std::string err;
        bool ok = AgentBrowserManager::instance().start(true, "https://web.whatsapp.com/", err);
        if (ok) {
            AgentBrowserManager::instance().set_takeover(true, "Scan the WhatsApp Web QR code once on the canvas below to link your WhatsApp session.");
        }
        json out = AgentBrowserManager::instance().get_status();
        out["ok"] = ok;
        if (!ok) out["error"] = err;
        res.status = ok ? 200 : 500;
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
}

} // namespace moecher::p5
